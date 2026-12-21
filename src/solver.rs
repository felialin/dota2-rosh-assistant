use crate::config::Position;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct RolePriorData {
    /// Real Divine-bracket Pos 1..=5 probability distribution per heroId (from STRATZ positions meta).
    /// When present, this is the PRIMARY signal (far more accurate than laneRoles or old role tags).
    pub pos_rates: HashMap<u32, [f32; 5]>,
    /// Live qualification per heroId from STRATZ Rosh (!grayscale(1)) for Pos 1..=5.
    pub stratz_qualified: HashMap<u32, [bool; 5]>,
    /// Empirical lane distribution [safe, mid, off] normalized to sum 1.0 (from OpenDota scenarios).
    pub lane_probs: HashMap<u32, [f32; 3]>,
    /// OpenDota hero role tags (Carry, Support, Initiator, Durable, Nuker, Disabler, Escape, Pusher).
    pub role_tags: HashMap<u32, Vec<String>>,
    /// Optional user role overrides (ordered preferred positions 1..=5).
    pub user_overrides: HashMap<u32, Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignedHero {
    pub hero_id: u32,
    pub position: u8,
    pub confidence: f32,
    pub pinned: bool,
    pub qualified: bool,
    /// Top candidate positions sorted by probability: (pos_id, probability 0..1)
    pub alternatives: Vec<(u8, f32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignmentResult {
    /// Map of position index (0..5 => Pos 1..5) to assigned enemy hero.
    pub slots: [Option<AssignedHero>; 5],
    /// Global score of the best assignment.
    pub total_score: f32,
}

/// Computes utility score for placing `hero_id` in `pos`.
/// Higher is more likely in Divine-bracket matchmaking.
fn hero_pos_score(hero_id: u32, pos: Position, data: &RolePriorData) -> (f32, bool) {
    let idx = pos.index();
    let mut score = 0.0f32;

    // 1. User explicit role override has highest priority (outside hard pins)
    if let Some(pref) = data.user_overrides.get(&hero_id) {
        if let Some(rank) = pref.iter().position(|&p| p == pos.pos_id()) {
            score += 8.0 - rank as f32 * 2.0;
        }
    }

    // 2. STRATZ live Divine-bracket qualification (!grayscale(1))
    let qualified = if let Some(q) = data.stratz_qualified.get(&hero_id) {
        if q[idx] {
            score += 3.2;
            true
        } else {
            score -= 8.0;
            false
        }
    } else {
        true
    };

    // 3. PRIMARY empirical signal: real Divine Pos 1..=5 play-rate distribution P(pos | hero)!
    if let Some(rates) = data.pos_rates.get(&hero_id) {
        let p = rates[idx].clamp(0.004, 0.99);
        score += 2.8 * p.ln();
        return (score, qualified);
    }

    // 4. Fallback when pos_rates isn't cached yet: OpenDota lane distribution + role tags
    if let Some([p_safe, p_mid, p_off]) = data.lane_probs.get(&hero_id) {
        let p_lane = match pos {
            Position::Safe | Position::HardSupport => *p_safe,
            Position::Mid => *p_mid,
            Position::Off | Position::SoftSupport => *p_off,
        };
        let clamped = p_lane.clamp(0.015, 0.99);
        score += 1.65 * clamped.ln();
    }

    // 4. OpenDota role tag tie-breaker (separates Safe Carry Pos1 vs HardSup Pos5 and Off Pos3 vs SoftSup Pos4)
    if let Some(tags) = data.role_tags.get(&hero_id) {
        let has = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
        let is_carry = has("Carry");
        let is_support = has("Support");
        let is_durable = has("Durable");
        let is_initiator = has("Initiator");
        let is_nuker = has("Nuker");
        let is_disabler = has("Disabler");
        let is_escape = has("Escape");

        score += match pos {
            Position::Safe => {
                (if is_carry { 2.1 } else { -1.2 })
                    + (if is_escape { 0.45 } else { 0.0 })
                    + (if is_support { -1.6 } else { 0.0 })
            }
            Position::Mid => {
                (if is_nuker { 0.65 } else { 0.0 })
                    + (if is_escape { 0.45 } else { 0.0 })
                    + (if is_carry { 0.35 } else { 0.0 })
                    + (if is_support { -1.3 } else { 0.0 })
            }
            Position::Off => {
                (if is_durable { 0.95 } else { 0.0 })
                    + (if is_initiator { 0.95 } else { 0.0 })
                    + (if is_support { -1.1 } else { 0.0 })
            }
            Position::SoftSupport => {
                (if is_support { 1.4 } else { -1.0 })
                    + (if is_disabler { 0.65 } else { 0.0 })
                    + (if is_initiator { 0.55 } else { 0.0 })
                    + (if is_carry { -1.5 } else { 0.0 })
            }
            Position::HardSupport => {
                (if is_support { 1.9 } else { -1.4 })
                    + (if is_disabler { 0.45 } else { 0.0 })
                    + (if is_carry { -2.2 } else { 0.0 })
                    + (if is_initiator { -0.25 } else { 0.0 })
            }
        };
    }

    (score, qualified)
}

/// Solves the globally optimal assignment of up to 5 enemy heroes into Positions 1..=5.
/// Respects `pinned` hero -> position overrides strictly and evaluates all injective
/// permutations (at most 5! = 120) to also compute marginal softmax confidence per hero.
pub fn infer_enemy_positions(
    enemy_heroes: &[u32],
    pinned: &HashMap<u32, Position>,
    data: &RolePriorData,
) -> AssignmentResult {
    // Deduplicate while preserving order, cap at 5 heroes.
    let mut heroes: Vec<u32> = Vec::with_capacity(5);
    for &h in enemy_heroes {
        if h != 0 && !heroes.contains(&h) && heroes.len() < 5 {
            heroes.push(h);
        }
    }

    let mut used_slots = [false; 5];
    let mut pinned_assign: Vec<(u32, Position)> = Vec::new();
    let mut free_heroes: Vec<u32> = Vec::new();

    for &h in &heroes {
        if let Some(&p) = pinned.get(&h) {
            if !used_slots[p.index()] {
                used_slots[p.index()] = true;
                pinned_assign.push((h, p));
                continue;
            }
        }
        free_heroes.push(h);
    }

    let free_slots: Vec<Position> = Position::ALL
        .iter()
        .copied()
        .filter(|p| !used_slots[p.index()])
        .collect();

    // Precompute score table for free heroes x free slots
    let score_table: Vec<[f32; 5]> = free_heroes
        .iter()
        .map(|&h| {
            let mut arr = [0.0f32; 5];
            for p in Position::ALL {
                arr[p.index()] = hero_pos_score(h, p, data).0;
            }
            arr
        })
        .collect();

    let qual_table: Vec<[bool; 5]> = free_heroes
        .iter()
        .map(|&h| {
            let mut arr = [true; 5];
            for p in Position::ALL {
                arr[p.index()] = hero_pos_score(h, p, data).1;
            }
            arr
        })
        .collect();

    // Enumerate all injective mappings of free_heroes -> free_slots
    let mut all_assignments: Vec<(f32, Vec<usize>)> = Vec::new();
    let mut current = Vec::with_capacity(free_heroes.len());
    let mut slot_taken = vec![false; free_slots.len()];

    fn dfs(
        depth: usize,
        free_slots: &[Position],
        score_table: &[[f32; 5]],
        slot_taken: &mut [bool],
        current: &mut Vec<usize>,
        running_score: f32,
        out: &mut Vec<(f32, Vec<usize>)>,
    ) {
        if depth == score_table.len() {
            out.push((running_score, current.clone()));
            return;
        }
        for s_idx in 0..free_slots.len() {
            if slot_taken[s_idx] {
                continue;
            }
            slot_taken[s_idx] = true;
            let pos_idx = free_slots[s_idx].index();
            current.push(pos_idx);
            dfs(
                depth + 1,
                free_slots,
                score_table,
                slot_taken,
                current,
                running_score + score_table[depth][pos_idx],
                out,
            );
            current.pop();
            slot_taken[s_idx] = false;
        }
    }

    dfs(
        0,
        &free_slots,
        &score_table,
        &mut slot_taken,
        &mut current,
        0.0,
        &mut all_assignments,
    );

    let mut slots: [Option<AssignedHero>; 5] = Default::default();
    let mut total_score = 0.0f32;

    // Insert pinned heroes first
    for (h, p) in pinned_assign {
        let (s, q) = hero_pos_score(h, p, data);
        total_score += s;
        slots[p.index()] = Some(AssignedHero {
            hero_id: h,
            position: p.pos_id(),
            confidence: 1.0,
            pinned: true,
            qualified: q,
            alternatives: vec![(p.pos_id(), 1.0)],
        });
    }

    if let Some((best_free_score, best_mapping)) =
        all_assignments.iter().max_by(|a, b| a.0.total_cmp(&b.0))
    {
        total_score += *best_free_score;

        // Softmax marginals for each free hero across all feasible assignments
        let temp = 1.65f32;
        let max_s = *best_free_score;
        let weights: Vec<f32> = all_assignments
            .iter()
            .map(|(s, _)| ((s - max_s) / temp).exp())
            .collect();
        let w_sum: f32 = weights.iter().sum::<f32>().max(1e-9);

        for (h_idx, &hero_id) in free_heroes.iter().enumerate() {
            let mut pos_prob = [0.0f32; 5];
            for (a_idx, (_, mapping)) in all_assignments.iter().enumerate() {
                pos_prob[mapping[h_idx]] += weights[a_idx] / w_sum;
            }
            let assigned_pos_idx = best_mapping[h_idx];
            let assigned_pos = Position::from_index(assigned_pos_idx).unwrap();
            let mut alts: Vec<(u8, f32)> = Position::ALL
                .iter()
                .map(|p| (p.pos_id(), pos_prob[p.index()]))
                .filter(|(_, pr)| *pr >= 0.03)
                .collect();
            alts.sort_by(|a, b| b.1.total_cmp(&a.1));
            alts.truncate(3);

            slots[assigned_pos_idx] = Some(AssignedHero {
                hero_id,
                position: assigned_pos.pos_id(),
                confidence: pos_prob[assigned_pos_idx].clamp(0.0, 1.0),
                pinned: false,
                qualified: qual_table[h_idx][assigned_pos_idx],
                alternatives: alts,
            });
        }
    }

    AssignmentResult { slots, total_score }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_flex_support_collision_globally() {
        let mut data = RolePriorData::default();
        // Hero 10 = Lion (qualified Pos 4 & 5)
        data.stratz_qualified
            .insert(10, [false, false, false, true, true]);
        data.role_tags.insert(
            10,
            vec!["Support".into(), "Disabler".into(), "Initiator".into()],
        );
        // Hero 20 = Witch Doctor (qualified Pos 5 only)
        data.stratz_qualified
            .insert(20, [false, false, false, false, true]);
        data.role_tags
            .insert(20, vec!["Support".into(), "Disabler".into()]);

        let res = infer_enemy_positions(&[10, 20], &HashMap::new(), &data);
        assert_eq!(
            res.slots[Position::SoftSupport.index()]
                .as_ref()
                .unwrap()
                .hero_id,
            10
        );
        assert_eq!(
            res.slots[Position::HardSupport.index()]
                .as_ref()
                .unwrap()
                .hero_id,
            20
        );
        assert!(
            res.slots[Position::HardSupport.index()]
                .as_ref()
                .unwrap()
                .confidence
                > 0.9
        );
    }

    #[test]
    fn respects_manual_pin_and_reassigns_rest() {
        let mut data = RolePriorData::default();
        data.stratz_qualified
            .insert(1, [true, false, false, false, false]); // AM
        data.stratz_qualified
            .insert(2, [false, true, true, true, false]); // Flex (e.g. Tiny)

        let mut pinned = HashMap::new();
        pinned.insert(2, Position::Off);

        let res = infer_enemy_positions(&[1, 2], &pinned, &data);
        assert_eq!(
            res.slots[Position::Off.index()].as_ref().unwrap().hero_id,
            2
        );
        assert!(res.slots[Position::Off.index()].as_ref().unwrap().pinned);
        assert_eq!(
            res.slots[Position::Safe.index()].as_ref().unwrap().hero_id,
            1
        );
    }

    #[test]
    fn handles_five_carries_without_dropping_any_hero() {
        let mut data = RolePriorData::default();
        for h in 1..=5 {
            data.stratz_qualified
                .insert(h, [true, false, false, false, false]);
        }
        let res = infer_enemy_positions(&[1, 2, 3, 4, 5], &HashMap::new(), &data);
        let assigned_count = res.slots.iter().filter(|s| s.is_some()).count();
        assert_eq!(assigned_count, 5);
    }
}
