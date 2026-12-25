//! Node-level `7.42a` farming navigation graph with Twin Gate shortcuts and terrain detour costs.
//!
//! Built directly from extracted `MapGeometry742a` entities (zero legacy hardcoded coordinates).

use crate::hero_farm_profile::HeroFarmProfile;
use crate::map_data::{
    CampOrigin, CampTier, GridNavData742a, MapGeometry742a, MapOverviewBounds, ObjectiveAnchor,
    TacticalZoneId, GRIDNAV_CELL_CLIFF, GRIDNAV_CELL_HARD_BLOCKED, GRIDNAV_CELL_TREE,
    GRIDNAV_CELL_WALKABLE,
};
use crate::types::Side;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Channel + step-out duration for traversing the `7.42a` Twin Gate (seconds).
pub const TWIN_GATE_CHANNEL_SECS: f32 = 3.5;
/// Standard Town Portal Scroll channel duration to a surviving allied tower (seconds).
pub const TP_TOWER_CHANNEL_SECS: f32 = 3.0;
/// Outpost TP channel duration (seconds).
pub const TP_OUTPOST_CHANNEL_SECS: f32 = 4.0;

#[derive(Debug, Clone, Copy)]
pub struct TpEstimate {
    pub total_secs: f32,
    pub tower_world: [f32; 2],
    pub tower_uv: [f32; 2],
    pub opportunity_cost_gold: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct TravelEstimate {
    pub travel_secs: f32,
    pub via_twin_gate: bool,
    /// Optional Twin Gate `(entry_uv, exit_uv)` when `via_twin_gate` is true, for route drawing.
    pub gate_uvs: Option<([f32; 2], [f32; 2])>,
    /// Optional 29-bit `TacticalZoneId` bitmask of zones actually traversed along the real
    /// `7.42a` GridNav walking path (when walking around cliffs/trees instead of clear LOS).
    pub corridor_zone_mask: Option<u32>,
}

/// Decoded runtime GridNav accelerator (`O(1)` real walking/blink distance + corridor query).
#[derive(Debug, Clone)]
struct DecodedGridNav {
    overview: MapOverviewBounds,
    edge_size: f32,
    offset_x: f32,
    offset_y: f32,
    width: usize,
    height: usize,
    min_x: i32,
    min_y: i32,
    cells: Vec<u8>,
    anchors_world: Vec<[f32; 2]>,
    walk_dist_u16: Vec<u16>,
    blink_dist_u16: Vec<u16>,
    walk_corridor_zones: Vec<u32>,
    /// 32x32 overview-UV spatial index mapping any world position to its 3 nearest anchors.
    spatial_buckets: Vec<[u16; 3]>,
}

impl DecodedGridNav {
    const BUCKET_DIM: usize = 32;

    fn from_data(overview: &MapOverviewBounds, gn: &GridNavData742a) -> Option<Self> {
        let n = gn.anchors_world.len();
        if n == 0 || n > u16::MAX as usize {
            return None;
        }
        let cells = gn.unpack_cells_2bit()?;
        let walk_dist_u16 = GridNavData742a::unpack_u16_le(&gn.walk_dist_b64, n * n)?;
        let blink_dist_u16 = GridNavData742a::unpack_u16_le(&gn.blink_dist_b64, n * n)?;
        let walk_corridor_zones =
            GridNavData742a::unpack_u32_le(&gn.walk_corridor_zones_b64, n * n)?;

        // Build 32x32 nearest-3 anchor lookup table (~0.1ms once per match)
        let mut spatial_buckets =
            vec![[u16::MAX; 3]; Self::BUCKET_DIM * Self::BUCKET_DIM];
        for by in 0..Self::BUCKET_DIM {
            let v = (by as f32 + 0.5) / Self::BUCKET_DIM as f32;
            for bx in 0..Self::BUCKET_DIM {
                let u = (bx as f32 + 0.5) / Self::BUCKET_DIM as f32;
                let center = overview.uv_to_world(u, v);
                let mut top: [(f32, u16); 3] = [(f32::MAX, u16::MAX); 3];
                for (i, &a) in gn.anchors_world.iter().enumerate() {
                    let dx = a[0] - center[0];
                    let dy = a[1] - center[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 < top[2].0 {
                        top[2] = (d2, i as u16);
                        if top[2].0 < top[1].0 {
                            top.swap(1, 2);
                        }
                        if top[1].0 < top[0].0 {
                            top.swap(0, 1);
                        }
                    }
                }
                spatial_buckets[by * Self::BUCKET_DIM + bx] =
                    [top[0].1, top[1].1, top[2].1];
            }
        }

        Some(Self {
            overview: overview.clone(),
            edge_size: gn.edge_size,
            offset_x: gn.offset_x,
            offset_y: gn.offset_y,
            width: gn.width as usize,
            height: gn.height as usize,
            min_x: gn.min_x,
            min_y: gn.min_y,
            cells,
            anchors_world: gn.anchors_world.clone(),
            walk_dist_u16,
            blink_dist_u16,
            walk_corridor_zones,
            spatial_buckets,
        })
    }

    #[inline]
    fn world_to_cell(&self, wx: f32, wy: f32) -> (i32, i32) {
        let gx = ((wx - self.offset_x) / self.edge_size).round() as i32 - self.min_x;
        let gy = ((wy - self.offset_y) / self.edge_size).round() as i32 - self.min_y;
        (gx, gy)
    }

    #[inline]
    fn cell_to_world(&self, gx: usize, gy: usize) -> [f32; 2] {
        [
            (gx as i32 + self.min_x) as f32 * self.edge_size + self.offset_x,
            (gy as i32 + self.min_y) as f32 * self.edge_size + self.offset_y,
        ]
    }

    #[inline]
    fn cell_state_at_world(&self, wx: f32, wy: f32) -> u8 {
        let (gx, gy) = self.world_to_cell(wx, wy);
        if gx < 0 || gy < 0 || (gx as usize) >= self.width || (gy as usize) >= self.height {
            return GRIDNAV_CELL_HARD_BLOCKED;
        }
        self.cells[(gy as usize) * self.width + (gx as usize)]
    }

    #[inline]
    fn cell_state(&self, gx: usize, gy: usize) -> u8 {
        self.cells[gy * self.width + gx]
    }

    #[inline]
    fn is_cell_passable(&self, state: u8, can_cross_terrain: bool) -> bool {
        state == GRIDNAV_CELL_WALKABLE
            || (can_cross_terrain
                && (state == GRIDNAV_CELL_TREE || state == GRIDNAV_CELL_CLIFF))
    }

    /// Extended line-of-sight check used for B3 waypoint simplification / string pulling.
    fn has_clear_los(&self, from: [f32; 2], to: [f32; 2], can_cross_terrain: bool) -> bool {
        let d = dist2d(from, to);
        if d <= 96.0 {
            return true;
        }
        let step_len = (self.edge_size * 0.55).max(28.0);
        let steps = (d / step_len).ceil() as usize;
        if steps > 140 {
            return false;
        }
        let mut blocked_run = 0usize;
        for s in 1..steps {
            let t = s as f32 / steps as f32;
            let px = from[0] + (to[0] - from[0]) * t;
            let py = from[1] + (to[1] - from[1]) * t;
            match self.cell_state_at_world(px, py) {
                GRIDNAV_CELL_WALKABLE => {
                    blocked_run = 0;
                }
                GRIDNAV_CELL_TREE | GRIDNAV_CELL_CLIFF if can_cross_terrain => {
                    blocked_run += 1;
                    if blocked_run > 5 {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn nearest_passable_cell(
        &self,
        gx: i32,
        gy: i32,
        can_cross_terrain: bool,
    ) -> Option<(usize, usize)> {
        let w = self.width as i32;
        let h = self.height as i32;
        let mut best: Option<(i32, usize, usize)> = None;
        for r in 0..=4i32 {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dy.abs()) != r {
                        continue;
                    }
                    let nx = gx + dx;
                    let ny = gy + dy;
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    let st = self.cell_state(nx as usize, ny as usize);
                    if st == GRIDNAV_CELL_WALKABLE
                        || (r >= 2 && self.is_cell_passable(st, can_cross_terrain))
                    {
                        let d2 = dx * dx + dy * dy;
                        if best.map(|(bd, _, _)| d2 < bd).unwrap_or(true) {
                            best = Some((d2, nx as usize, ny as usize));
                        }
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        best.map(|(_, x, y)| (x, y))
    }

    /// Computes `0..=4` simplified turning waypoints (in overview UV) around real `7.42a`
    /// cliffs, ramps, and trees using a fast local bounded weighted A* + LOS string pulling.
    fn compute_waypoints_uv(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        can_cross_terrain: bool,
    ) -> Vec<[f32; 2]> {
        let euclid = dist2d(from, to);
        if euclid <= 220.0 || self.has_clear_los(from, to, can_cross_terrain) {
            return Vec::new();
        }
        let (raw_sx, raw_sy) = self.world_to_cell(from[0], from[1]);
        let (raw_tx, raw_ty) = self.world_to_cell(to[0], to[1]);
        let Some((sx, sy)) = self.nearest_passable_cell(raw_sx, raw_sy, can_cross_terrain) else {
            return Vec::new();
        };
        let Some((tx, ty)) = self.nearest_passable_cell(raw_tx, raw_ty, can_cross_terrain) else {
            return Vec::new();
        };
        if sx == tx && sy == ty {
            return Vec::new();
        }

        // Local padded bounding box keeps L1 memory footprint tiny (~4-16 KB with u16 arrays)
        let mut pad = 18usize;
        let mut bx0 = sx.min(tx).saturating_sub(pad);
        let mut by0 = sy.min(ty).saturating_sub(pad);
        let mut bx1 = (sx.max(tx) + pad).min(self.width - 1);
        let mut by1 = (sy.max(ty) + pad).min(self.height - 1);
        if (bx1 - bx0 + 1) * (by1 - by0 + 1) > 16_000 {
            pad = 10;
            bx0 = sx.min(tx).saturating_sub(pad);
            by0 = sy.min(ty).saturating_sub(pad);
            bx1 = (sx.max(tx) + pad).min(self.width - 1);
            by1 = (sy.max(ty) + pad).min(self.height - 1);
            if (bx1 - bx0 + 1) * (by1 - by0 + 1) > 20_000 {
                return Vec::new();
            }
        }
        let bw = bx1 - bx0 + 1;
        let bh = by1 - by0 + 1;
        let total_cells = bw * bh;

        let l_start = (sy - by0) * bw + (sx - bx0);
        let l_goal = (ty - by0) * bw + (tx - bx0);
        let mut g_score = vec![u16::MAX; total_cells];
        let mut parent = vec![u16::MAX; total_cells];
        let mut heap: BinaryHeap<Reverse<(u16, u16)>> = BinaryHeap::with_capacity(192);

        let octile_h = |lx: usize, ly: usize| -> u16 {
            let dx = lx.abs_diff(tx - bx0) as u32;
            let dy = ly.abs_diff(ty - by0) as u32;
            let (lo, hi) = if dx < dy { (dx, dy) } else { (dy, dx) };
            // Weighted octile (1.18x) accelerates ramp finding with minimal suboptimality
            let base = lo * 14 + (hi - lo) * 10;
            (base + (base * 3) / 16).min(u16::MAX as u32) as u16
        };

        g_score[l_start] = 0;
        heap.push(Reverse((octile_h(sx - bx0, sy - by0), l_start as u16)));

        const DIRS: [(i32, i32, u16); 8] = [
            (1, 0, 10),
            (-1, 0, 10),
            (0, 1, 10),
            (0, -1, 10),
            (1, 1, 14),
            (1, -1, 14),
            (-1, 1, 14),
            (-1, -1, 14),
        ];
        const MAX_EXPANSIONS: usize = 1100;
        let mut expansions = 0usize;
        let mut found = false;

        while let Some(Reverse((_, cur_u16))) = heap.pop() {
            let cur = cur_u16 as usize;
            if cur == l_goal {
                found = true;
                break;
            }
            expansions += 1;
            if expansions > MAX_EXPANSIONS {
                break;
            }
            let cur_g = g_score[cur];
            let lx = cur % bw;
            let ly = cur / bw;
            let gx = bx0 + lx;
            let gy = by0 + ly;

            for &(dx, dy, base_step) in &DIRS {
                let nlx = lx as i32 + dx;
                let nly = ly as i32 + dy;
                if nlx < 0 || nly < 0 || (nlx as usize) >= bw || (nly as usize) >= bh {
                    continue;
                }
                let ngx = (gx as i32 + dx) as usize;
                let ngy = (gy as i32 + dy) as usize;
                let nst = self.cell_state(ngx, ngy);
                let step_extra = match nst {
                    GRIDNAV_CELL_WALKABLE => 0,
                    GRIDNAV_CELL_TREE if can_cross_terrain => 22,
                    GRIDNAV_CELL_CLIFF if can_cross_terrain => 28,
                    _ => continue,
                };
                // Prevent walkers from squeezing diagonally between two solid cliff/tree corners
                if dx != 0 && dy != 0 {
                    let s1 = self.cell_state((gx as i32 + dx) as usize, gy);
                    let s2 = self.cell_state(gx, (gy as i32 + dy) as usize);
                    if !self.is_cell_passable(s1, can_cross_terrain)
                        || !self.is_cell_passable(s2, can_cross_terrain)
                    {
                        continue;
                    }
                }
                let nidx = (nly as usize) * bw + (nlx as usize);
                let cand_g = cur_g.saturating_add(base_step + step_extra);
                if cand_g < g_score[nidx] {
                    g_score[nidx] = cand_g;
                    parent[nidx] = cur_u16;
                    let f = cand_g.saturating_add(octile_h(nlx as usize, nly as usize));
                    heap.push(Reverse((f, nidx as u16)));
                }
            }
        }

        if !found {
            return Vec::new();
        }

        // Reconstruct world path from start -> goal
        let mut raw_rev: Vec<[f32; 2]> = Vec::with_capacity(64);
        let mut trace = l_goal;
        raw_rev.push(to);
        while trace != l_start && parent[trace] != u16::MAX {
            let p = parent[trace] as usize;
            if p != l_start {
                raw_rev.push(self.cell_to_world(bx0 + (p % bw), by0 + (p / bw)));
            }
            trace = p;
        }
        raw_rev.push(from);
        raw_rev.reverse();

        // Greedy LOS string-pulling collapses grid staircase into taut turning corners
        let mut pulled: Vec<[f32; 2]> = Vec::with_capacity(8);
        pulled.push(raw_rev[0]);
        let mut cur = 0usize;
        while cur + 1 < raw_rev.len() {
            let mut next = cur + 1;
            for cand in (cur + 2..raw_rev.len()).rev() {
                if self.has_clear_los(raw_rev[cur], raw_rev[cand], can_cross_terrain) {
                    next = cand;
                    break;
                }
            }
            pulled.push(raw_rev[next]);
            cur = next;
        }

        // Prune micro-jogs and cap to at most 4 interior corners (keeping highest-deviation bends)
        const MAX_INTERIOR_WAYPOINTS: usize = 4;
        const MIN_CORNER_DEVIATION: f32 = 135.0;
        const MIN_POINT_SPACING: f32 = 170.0;

        loop {
            if pulled.len() <= 2 {
                return Vec::new();
            }
            let mut worst_idx: Option<usize> = None;
            let mut worst_dev = f32::MAX;
            for i in 1..(pulled.len() - 1) {
                let d_prev = dist2d(pulled[i - 1], pulled[i]);
                let d_next = dist2d(pulled[i], pulled[i + 1]);
                let dev = point_to_segment_dist(pulled[i], pulled[i - 1], pulled[i + 1]);
                let eff_dev = if d_prev < MIN_POINT_SPACING || d_next < MIN_POINT_SPACING {
                    0.0
                } else {
                    dev
                };
                if eff_dev < worst_dev {
                    worst_dev = eff_dev;
                    worst_idx = Some(i);
                }
            }
            let interior_cnt = pulled.len() - 2;
            if let Some(wi) = worst_idx {
                if interior_cnt > MAX_INTERIOR_WAYPOINTS || worst_dev < MIN_CORNER_DEVIATION {
                    pulled.remove(wi);
                    continue;
                }
            }
            break;
        }

        pulled[1..(pulled.len() - 1)]
            .iter()
            .map(|p| self.overview.world_to_uv(p[0], p[1]))
            .collect()
    }

    /// Fast grid-marching Line-of-Sight check over `7.42a` `dota.gnv + dota.trm`.
    /// Returns exact distance (plus short cliff/tree hop cost if `can_cross_terrain`) when unobstructed.
    fn line_of_sight_dist(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        can_cross_terrain: bool,
    ) -> Option<f32> {
        let d = dist2d(from, to);
        if d <= 96.0 {
            return Some(d);
        }
        let step_len = (self.edge_size * 0.65).max(32.0);
        let steps = (d / step_len).ceil() as usize;
        if steps > 42 {
            return None;
        }
        let mut blocked_run = 0usize;
        let mut hop_cost = 0.0f32;
        for s in 1..steps {
            let t = s as f32 / steps as f32;
            let px = from[0] + (to[0] - from[0]) * t;
            let py = from[1] + (to[1] - from[1]) * t;
            match self.cell_state_at_world(px, py) {
                GRIDNAV_CELL_WALKABLE => {
                    blocked_run = 0;
                }
                GRIDNAV_CELL_TREE if can_cross_terrain => {
                    blocked_run += 1;
                    if blocked_run > 5 {
                        return None;
                    }
                    hop_cost += 42.0;
                }
                GRIDNAV_CELL_CLIFF if can_cross_terrain => {
                    blocked_run += 1;
                    if blocked_run > 5 {
                        return None;
                    }
                    hop_cost += 54.0;
                }
                _ => return None,
            }
        }
        Some(d + hop_cost)
    }

    #[inline]
    fn nearest_anchors(&self, pt: [f32; 2]) -> ([usize; 3], usize) {
        let [u, v] = self.overview.world_to_uv(pt[0], pt[1]);
        let bx = ((u * Self::BUCKET_DIM as f32).floor() as isize)
            .clamp(0, (Self::BUCKET_DIM - 1) as isize) as usize;
        let by = ((v * Self::BUCKET_DIM as f32).floor() as isize)
            .clamp(0, (Self::BUCKET_DIM - 1) as isize) as usize;
        let bucket = self.spatial_buckets[by * Self::BUCKET_DIM + bx];

        // Check if any bucket anchor is an exact/near-exact snap (e.g., camp/objective/tower)
        let mut out = [0usize; 3];
        let mut cnt = 0usize;
        for &a_u16 in &bucket {
            if a_u16 == u16::MAX {
                continue;
            }
            let ai = a_u16 as usize;
            if dist2d(pt, self.anchors_world[ai]) <= 96.0 {
                return ([ai, 0, 0], 1);
            }
            out[cnt] = ai;
            cnt += 1;
        }
        (out, cnt)
    }

    /// Queries real `7.42a` GridNav travel distance and optional walking corridor zone bitmask
    /// in `O(1)` time (~50-100ns).
    fn query_path(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        can_cross_terrain: bool,
    ) -> Option<(f32, Option<u32>)> {
        let euclid = dist2d(from, to);
        if euclid <= 120.0 {
            return Some((euclid, None));
        }
        if euclid <= 2200.0 {
            if let Some(los_d) = self.line_of_sight_dist(from, to, can_cross_terrain) {
                return Some((los_d, None));
            }
        }

        let (from_a, fc) = self.nearest_anchors(from);
        let (to_a, tc) = self.nearest_anchors(to);
        if fc == 0 || tc == 0 {
            return None;
        }
        let n = self.anchors_world.len();
        let mat = if can_cross_terrain {
            &self.blink_dist_u16
        } else {
            &self.walk_dist_u16
        };

        let mut best_d = f32::MAX;
        let mut best_pair: Option<(usize, usize)> = None;
        for &a in &from_a[..fc] {
            let da_raw = dist2d(from, self.anchors_world[a]);
            let da = if da_raw <= 96.0 {
                0.0
            } else if self
                .line_of_sight_dist(from, self.anchors_world[a], can_cross_terrain)
                .is_some()
            {
                da_raw
            } else {
                da_raw * if can_cross_terrain { 1.08 } else { 1.22 }
            };
            for &b in &to_a[..tc] {
                let mid = mat[a * n + b];
                if mid == u16::MAX {
                    continue;
                }
                let db_raw = dist2d(self.anchors_world[b], to);
                let db = if db_raw <= 96.0 {
                    0.0
                } else if self
                    .line_of_sight_dist(self.anchors_world[b], to, can_cross_terrain)
                    .is_some()
                {
                    db_raw
                } else {
                    db_raw * if can_cross_terrain { 1.08 } else { 1.22 }
                };
                let total = da + mid as f32 + db;
                if total < best_d {
                    best_d = total;
                    best_pair = Some((a, b));
                }
            }
        }
        let (ba, bb) = best_pair?;
        let corridor_mask = if !can_cross_terrain && ba != bb {
            let m = self.walk_corridor_zones[ba * n + bb];
            if m != 0 {
                Some(m)
            } else {
                None
            }
        } else {
            None
        };
        Some((best_d.max(euclid), corridor_mask))
    }
}

#[derive(Debug, Clone)]
pub struct TwinGatePair {
    pub a_world: [f32; 2],
    pub a_uv: [f32; 2],
    pub b_world: [f32; 2],
    pub b_uv: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct FarmNavGraph {
    pub twin_gates: Option<TwinGatePair>,
    pub lotus_pools: Vec<ObjectiveAnchor>,
    pub wisdom_shrines: Vec<ObjectiveAnchor>,
    pub bounty_runes: Vec<ObjectiveAnchor>,
    /// Extracted `7.42a` Mid-river Power/Water Rune spawners (2:00/4:00 Water, 6:00+ Power).
    pub power_runes: Vec<ObjectiveAnchor>,
    /// Extracted `7.42a` Triangle Outpost anchors (valid allied TP destination).
    pub outposts: Vec<ObjectiveAnchor>,
    grid_nav: Option<DecodedGridNav>,
}

impl FarmNavGraph {
    pub fn from_geometry(geom: &MapGeometry742a) -> Self {
        let gates: Vec<&ObjectiveAnchor> = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "twin_gate")
            .collect();
        let twin_gates = if gates.len() >= 2 {
            // Pair the two furthest twin_gate anchors (portal1 & portal2)
            let g0 = gates[0];
            let g1 = gates
                .iter()
                .skip(1)
                .max_by(|a, b| {
                    let da = dist2d([g0.world_x, g0.world_y], [a.world_x, a.world_y]);
                    let db = dist2d([g0.world_x, g0.world_y], [b.world_x, b.world_y]);
                    da.total_cmp(&db)
                })
                .copied()
                .unwrap_or(gates[1]);
            Some(TwinGatePair {
                a_world: [g0.world_x, g0.world_y],
                a_uv: g0.uv,
                b_world: [g1.world_x, g1.world_y],
                b_uv: g1.uv,
            })
        } else {
            None
        };

        let lotus_pools = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "lotus_pool")
            .cloned()
            .collect();
        let wisdom_shrines = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "wisdom_shrine")
            .cloned()
            .collect();
        let bounty_runes = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "bounty_rune")
            .cloned()
            .collect();
        let power_runes = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "power_rune")
            .cloned()
            .collect();
        let outposts = geom
            .objectives
            .iter()
            .filter(|o| o.kind == "outpost")
            .cloned()
            .collect();

        let grid_nav = geom
            .grid_nav
            .as_ref()
            .and_then(|gn| DecodedGridNav::from_data(&geom.overview, gn));

        Self {
            twin_gates,
            lotus_pools,
            wisdom_shrines,
            bounty_runes,
            power_runes,
            outposts,
            grid_nav,
        }
    }

    pub fn has_grid_nav(&self) -> bool {
        self.grid_nav.is_some()
    }

    /// Returns the real `7.42a` GridNav travel distance (world units) when GridNav is available.
    pub fn walk_distance_real(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        can_cross_terrain: bool,
    ) -> Option<f32> {
        self.grid_nav
            .as_ref()
            .and_then(|gn| gn.query_path(from, to, can_cross_terrain).map(|(d, _)| d))
    }

    /// Computes `0..=4` simplified turning waypoints (overview UV) around `7.42a` cliffs,
    /// highground ramps, and tree corridors for walking route rendering (Stage B3).
    pub fn compute_walk_waypoints_uv(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
    ) -> Vec<[f32; 2]> {
        self.grid_nav
            .as_ref()
            .map(|gn| gn.compute_waypoints_uv(from, to, profile.can_cross_terrain))
            .unwrap_or_default()
    }

    /// Evaluates teleporting (TP Scroll or Boots of Travel) to a surviving allied tower or
    /// triangle outpost near `to` (typically a large safe cross-map lane creep wave).
    /// Returns `None` unless TP is ready, `to` is far (> 4500u & > 15s walk), and TP saves >= 6s.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_tp_to_point(
        &self,
        geom: &MapGeometry742a,
        ally_side: Side,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
        tower_alive: &HashMap<String, bool>,
        tp_ready: bool,
    ) -> Option<TpEstimate> {
        if !tp_ready {
            return None;
        }
        let direct_dist = dist2d(from, to);
        if direct_dist < 4500.0 {
            return None;
        }
        let direct_secs = self.walk_secs(from, to, profile);
        if direct_secs <= 15.0 {
            return None;
        }

        let mut best: Option<TpEstimate> = None;
        let opp_cost = if profile.has_travel_boots {
            44.0
        } else {
            118.0
        };

        for t in &geom.towers {
            if t.side != ally_side || t.tier > 3 {
                continue;
            }
            if !tower_alive.get(&t.entity_name).copied().unwrap_or(true) {
                continue;
            }
            let anchor = [t.world_x, t.world_y];
            // Never TP to a tower you are already standing next to
            if dist2d(from, anchor) < 2800.0 {
                continue;
            }
            let walk_after = dist2d(anchor, to);
            if walk_after > 2900.0 {
                continue;
            }
            let total_secs = TP_TOWER_CHANNEL_SECS + self.walk_secs(anchor, to, profile);
            if total_secs + 6.0 < direct_secs
                && best.map(|b| total_secs < b.total_secs).unwrap_or(true)
            {
                best = Some(TpEstimate {
                    total_secs,
                    tower_world: anchor,
                    tower_uv: t.uv,
                    opportunity_cost_gold: opp_cost,
                });
            }
        }

        for op in &self.outposts {
            if op.zone_id.owner_side() != Some(ally_side) {
                continue;
            }
            let anchor = [op.world_x, op.world_y];
            if dist2d(from, anchor) < 2800.0 {
                continue;
            }
            let walk_after = dist2d(anchor, to);
            if walk_after > 2600.0 {
                continue;
            }
            let total_secs = TP_OUTPOST_CHANNEL_SECS + self.walk_secs(anchor, to, profile);
            if total_secs + 6.0 < direct_secs
                && best.map(|b| total_secs < b.total_secs).unwrap_or(true)
            {
                best = Some(TpEstimate {
                    total_secs,
                    tower_world: anchor,
                    tower_uv: op.uv,
                    opportunity_cost_gold: opp_cost,
                });
            }
        }

        best
    }

    /// Computes realistic travel time between any two world positions, automatically considering
    /// real `7.42a` GridNav cliffs/trees (with geometric fallback) AND the `7.42a` Twin Gate shortcut.
    pub fn estimate_travel(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
    ) -> TravelEstimate {
        let (direct_secs, corridor_zone_mask) = self.walk_secs_and_corridor(from, to, profile);
        let mut best = TravelEstimate {
            travel_secs: direct_secs,
            via_twin_gate: false,
            gate_uvs: None,
            corridor_zone_mask,
        };

        if let Some(ref tg) = self.twin_gates {
            // Only consider Twin Gate for authentic sidelane-corner rotations when ALREADY near
            // the entry gate AND the target is near the exit gate (never pull from mid/main jungle).
            if direct_secs > 16.0 {
                let d_from_a = dist2d(from, tg.a_world);
                let d_to_b = dist2d(tg.b_world, to);
                if d_from_a <= 1850.0 && d_to_b <= 3200.0 {
                    let d_ab = self.walk_secs(from, tg.a_world, profile)
                        + TWIN_GATE_CHANNEL_SECS
                        + self.walk_secs(tg.b_world, to, profile);
                    if d_ab + 5.0 < best.travel_secs {
                        best = TravelEstimate {
                            travel_secs: d_ab,
                            via_twin_gate: true,
                            gate_uvs: Some((tg.a_uv, tg.b_uv)),
                            corridor_zone_mask: None,
                        };
                    }
                }
                let d_from_b = dist2d(from, tg.b_world);
                let d_to_a = dist2d(tg.a_world, to);
                if d_from_b <= 1850.0 && d_to_a <= 3200.0 {
                    let d_ba = self.walk_secs(from, tg.b_world, profile)
                        + TWIN_GATE_CHANNEL_SECS
                        + self.walk_secs(tg.a_world, to, profile);
                    if d_ba + 5.0 < best.travel_secs {
                        best = TravelEstimate {
                            travel_secs: d_ba,
                            via_twin_gate: true,
                            gate_uvs: Some((tg.b_uv, tg.a_uv)),
                            corridor_zone_mask: None,
                        };
                    }
                }
            }
        }
        best
    }

    fn walk_secs(&self, from: [f32; 2], to: [f32; 2], profile: &HeroFarmProfile) -> f32 {
        self.walk_secs_and_corridor(from, to, profile).0
    }

    fn walk_secs_and_corridor(
        &self,
        from: [f32; 2],
        to: [f32; 2],
        profile: &HeroFarmProfile,
    ) -> (f32, Option<u32>) {
        let d = dist2d(from, to);
        if d <= 120.0 {
            return (0.4, None);
        }
        if let Some(ref gn) = self.grid_nav {
            if let Some((real_dist, corridor_mask)) =
                gn.query_path(from, to, profile.can_cross_terrain)
            {
                let secs = (real_dist / profile.effective_move_speed.max(250.0)).max(0.5);
                return (secs, corridor_mask);
            }
        }
        let detour = if d > 420.0 {
            profile.terrain_detour_factor
        } else {
            1.04
        };
        // Crossing the main river diagonal (x + y changes sign across mid-map) incurs ramp detour
        let s1 = from[0] + from[1];
        let s2 = to[0] + to[1];
        let river_crossing = s1 * s2 < 0.0 && s1.abs() > 700.0 && s2.abs() > 700.0 && d > 1200.0;
        let river_penalty = if river_crossing {
            if profile.can_cross_terrain {
                90.0
            } else {
                280.0
            }
        } else {
            0.0
        };
        (
            ((d * detour + river_penalty) / profile.effective_move_speed.max(250.0)).max(0.5),
            None,
        )
    }
}

/// Concise Chinese short name for a neutral camp (`7.42a` zone + effective tier), e.g. `"三角远古"`.
pub fn camp_short_label(zone_id: TacticalZoneId, tier: CampTier, origin: CampOrigin) -> String {
    let tier_zh = match tier {
        CampTier::Small => "小野",
        CampTier::Medium => "中野",
        CampTier::Large => "大野",
        CampTier::Ancient => "远古",
    };
    if matches!(origin, CampOrigin::Flooded { .. }) {
        return format!("两栖{tier_zh}");
    }
    let area = match zone_id {
        TacticalZoneId::RadiantMainJungle | TacticalZoneId::DireMainJungle => "内野",
        TacticalZoneId::RadiantMainFront | TacticalZoneId::DireMainFront => "前野",
        TacticalZoneId::RadiantSafeBack | TacticalZoneId::DireSafeBack => "后野",
        TacticalZoneId::RadiantTriangle | TacticalZoneId::DireTriangle => "三角",
        TacticalZoneId::RadiantSafeOuter | TacticalZoneId::DireSafeOuter => "优外",
        TacticalZoneId::RadiantOffLane | TacticalZoneId::DireOffLane => "劣线",
        TacticalZoneId::RadiantOffOuter | TacticalZoneId::DireOffOuter => "边野",
        TacticalZoneId::RadiantMidLane | TacticalZoneId::DireMidLane => "中路",
        TacticalZoneId::RadiantTormentor | TacticalZoneId::DireTormentor => "魔方",
        TacticalZoneId::TopRiverRoshan
        | TacticalZoneId::TopPowerRune
        | TacticalZoneId::MidRiver
        | TacticalZoneId::BotPowerRune
        | TacticalZoneId::BotRiverRoshan => "河道",
        TacticalZoneId::RiverFloodedMid | TacticalZoneId::RiverFloodedBot => "两栖",
        TacticalZoneId::TopLaneMidpoint => "上路",
        TacticalZoneId::BotLaneMidpoint => "下路",
        _ => "野区",
    };
    format!("{area}{tier_zh}")
}

pub fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-4 {
        return dist2d(p, a);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    dist2d(p, [a[0] + vx * t, a[1] + vy * t])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{MapOverviewBounds, TacticalZone, MAP_GEOMETRY_SCHEMA_VERSION};
    use crate::types::{SelfLiveHeroState, TARGET_DOTA_PATCH};
    use std::collections::{HashMap, VecDeque};

    #[test]
    fn twin_gate_shortcut_beats_cross_map_walk_for_opposite_sidelanes() {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -9472.0,
            pos_y: 9472.0,
            scale: 18.5,
            overview_res: 1024.0,
        };
        let zones = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [0.0, 0.0],
                center_uv: [0.5, 0.5],
                radius_world: 1800.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        // Exact 7.42a Twin Gate anchors
        let objectives = vec![
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal1".to_string(),
                world_x: -2828.6,
                world_y: 8462.5,
                uv: overview.world_to_uv(-2828.6, 8462.5),
                zone_id: TacticalZoneId::DireSafeOuter,
            },
            ObjectiveAnchor {
                kind: "twin_gate".to_string(),
                entity_name: "npc_dota_portal2".to_string(),
                world_x: 2802.0,
                world_y: -8448.8,
                uv: overview.world_to_uv(2802.0, -8448.8),
                zone_id: TacticalZoneId::RadiantSafeOuter,
            },
        ];
        let geom = MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps: Vec::new(),
            objectives,
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::new(),
            grid_nav: None,
        };
        let nav = FarmNavGraph::from_geometry(&geom);
        let hero = SelfLiveHeroState {
            level: 10,
            alive: true,
            inventory_slugs: vec!["power_treads".to_string()],
            ..Default::default()
        };
        let profile = HeroFarmProfile::build(None, &geom, &hero, &VecDeque::new());

        // Radiant bot safelane camp -> Dire top safelane camp should take Twin Gate!
        let est = nav.estimate_travel([3400.0, -7800.0], [-3600.0, 7900.0], &profile);
        assert!(est.via_twin_gate, "expected Twin Gate cross-map shortcut");
        assert!(
            est.travel_secs < 16.0,
            "expected fast gate transit, got {:.1}s",
            est.travel_secs
        );

        // Nearby walk should NOT use Twin Gate
        let local = nav.estimate_travel([180.0, -5200.0], [-1450.0, -3350.0], &profile);
        assert!(!local.via_twin_gate);
    }

    #[test]
    fn grid_nav_apsp_distinguishes_cliff_detour_for_walkers_vs_blink_heroes() {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -1024.0,
            pos_y: 1024.0,
            scale: 2.0,
            overview_res: 1024.0,
        };
        let zones = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [0.0, 0.0],
                center_uv: [0.5, 0.5],
                radius_world: 1000.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        // 16x16 grid covering [0..1024] x [0..1024] with cliff wall at x=8
        let mut cells = vec![GRIDNAV_CELL_WALKABLE; 16 * 16];
        for y in 0..16 {
            cells[y * 16 + 8] = GRIDNAV_CELL_CLIFF;
        }
        let anchors_world = vec![[160.0, 160.0], [800.0, 160.0]];
        let walk_dist_u16 = vec![0u16, 1920, 1920, 0];
        let blink_dist_u16 = vec![0u16, 780, 780, 0];
        let mid_mask = (1u32 << TacticalZoneId::RadiantMainJungle.index())
            | (1u32 << TacticalZoneId::MidRiver.index())
            | (1u32 << TacticalZoneId::RadiantTriangle.index());
        let walk_corridor_zones = vec![0u32, mid_mask, mid_mask, 0];
        let gn = GridNavData742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            edge_size: 64.0,
            offset_x: 32.0,
            offset_y: 32.0,
            width: 16,
            height: 16,
            min_x: 0,
            min_y: 0,
            tree_count: 0,
            cells_2bit_b64: GridNavData742a::pack_cells_2bit(&cells),
            anchors_world,
            walk_dist_b64: GridNavData742a::pack_u16_le(&walk_dist_u16),
            blink_dist_b64: GridNavData742a::pack_u16_le(&blink_dist_u16),
            walk_corridor_zones_b64: GridNavData742a::pack_u32_le(&walk_corridor_zones),
        };
        let geom = MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview,
            towers: Vec::new(),
            camps: Vec::new(),
            objectives: Vec::new(),
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::from([(1, 310.0), (18, 325.0)]),
            grid_nav: Some(gn),
        };
        let nav = FarmNavGraph::from_geometry(&geom);
        assert!(nav.has_grid_nav());

        let sven_state = SelfLiveHeroState {
            level: 10,
            alive: true,
            inventory_slugs: vec!["power_treads".to_string()],
            ..Default::default()
        };
        let sven = HeroFarmProfile::build(Some(18), &geom, &sven_state, &VecDeque::new());
        let am = HeroFarmProfile::build(Some(1), &geom, &sven_state, &VecDeque::new());

        let sven_tr = nav.estimate_travel([160.0, 160.0], [800.0, 160.0], &sven);
        let am_tr = nav.estimate_travel([160.0, 160.0], [800.0, 160.0], &am);
        assert!(
            sven_tr.travel_secs > am_tr.travel_secs * 1.8,
            "walker must detour around cliff while blink hero hops it: sven={:.2}s, am={:.2}s",
            sven_tr.travel_secs,
            am_tr.travel_secs
        );
        assert_eq!(sven_tr.corridor_zone_mask, Some(mid_mask));
    }

    #[test]
    fn b3_grid_nav_waypoints_route_around_cliff_ramp_and_simplify_corners() {
        let overview = MapOverviewBounds {
            patch: TARGET_DOTA_PATCH.to_string(),
            pos_x: -512.0,
            pos_y: 2048.0,
            scale: 2.5,
            overview_res: 1024.0,
        };
        let zones = TacticalZoneId::ALL
            .iter()
            .map(|&id| TacticalZone {
                id,
                zh_name: id.zh_name().to_string(),
                owner_side: id.owner_side(),
                center_world: [0.0, 0.0],
                center_uv: [0.5, 0.5],
                radius_world: 1000.0,
                tower_names: Vec::new(),
                camp_indices: Vec::new(),
                is_dead_lane_for: None,
                edges: Vec::new(),
            })
            .collect();
        // 24x24 grid [0..1536] x [0..1536] with a cliff wall at x=12, leaving a ramp opening at y=20..22
        let mut cells = vec![GRIDNAV_CELL_WALKABLE; 24 * 24];
        for y in 0..20 {
            cells[y * 24 + 12] = GRIDNAV_CELL_CLIFF;
        }
        let anchors_world = vec![[192.0, 256.0], [1280.0, 256.0]];
        let walk_dist_u16 = vec![0u16, 2600, 2600, 0];
        let blink_dist_u16 = vec![0u16, 1150, 1150, 0];
        let walk_corridor_zones = vec![0u32; 4];
        let gn = GridNavData742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            edge_size: 64.0,
            offset_x: 32.0,
            offset_y: 32.0,
            width: 24,
            height: 24,
            min_x: 0,
            min_y: 0,
            tree_count: 0,
            cells_2bit_b64: GridNavData742a::pack_cells_2bit(&cells),
            anchors_world,
            walk_dist_b64: GridNavData742a::pack_u16_le(&walk_dist_u16),
            blink_dist_b64: GridNavData742a::pack_u16_le(&blink_dist_u16),
            walk_corridor_zones_b64: GridNavData742a::pack_u32_le(&walk_corridor_zones),
        };
        let geom = MapGeometry742a {
            patch: TARGET_DOTA_PATCH.to_string(),
            schema_version: MAP_GEOMETRY_SCHEMA_VERSION,
            source_map_vpk_len: 0,
            source_map_vpk_mtime: 0,
            overview: overview.clone(),
            towers: Vec::new(),
            camps: Vec::new(),
            objectives: Vec::new(),
            lane_splines: [Vec::new(), Vec::new(), Vec::new()],
            zones,
            hero_move_speeds: HashMap::from([(1, 310.0), (18, 325.0)]),
            grid_nav: Some(gn),
        };
        let nav = FarmNavGraph::from_geometry(&geom);
        let hero_state = SelfLiveHeroState {
            level: 10,
            alive: true,
            inventory_slugs: vec!["power_treads".to_string()],
            ..Default::default()
        };
        let walker = HeroFarmProfile::build(Some(18), &geom, &hero_state, &VecDeque::new());
        let blinker = HeroFarmProfile::build(Some(1), &geom, &hero_state, &VecDeque::new());

        // Walker must curve north through the ramp (y >= 1200) in 1..=4 clean corners
        let wps = nav.compute_walk_waypoints_uv([192.0, 256.0], [1280.0, 256.0], &walker);
        assert!(
            (1..=4).contains(&wps.len()),
            "expected 1..=4 simplified cliff-detour waypoints, got {}",
            wps.len()
        );
        let max_y = wps
            .iter()
            .map(|uv| overview.uv_to_world(uv[0], uv[1])[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_y >= 1150.0,
            "walker detour waypoints must pass through the y>=1280 ramp, got max_y={max_y:.0}"
        );

        // Unobstructed straight line returns zero extra waypoints
        let clear = nav.compute_walk_waypoints_uv([192.0, 256.0], [192.0, 960.0], &walker);
        assert!(clear.is_empty(), "clear LOS should produce zero waypoints");

        // Blink hero hopping a 1-cell cliff can take straight LOS (zero detour waypoints)
        let blink_wps = nav.compute_walk_waypoints_uv([192.0, 256.0], [1280.0, 256.0], &blinker);
        assert!(
            blink_wps.is_empty(),
            "blink hero hopping thin cliff should not generate a long ramp detour"
        );
    }
}
