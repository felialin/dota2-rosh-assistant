//! Hero farming speed, mobility, Ancient-camp readiness, and adaptive clear-time model.
//!
//! Works for any hero in Farm mode (no role restriction): combines exact `7.42a` hero base
//! move speed from `MapGeometry742a`, live GSI level / inventory / ability levels / HP%, and
//! online clear-time observations from `CampStateTracker`.

use crate::farm_state::ClearTimeObservation;
use crate::map_data::{CampTier, MapGeometry742a};
use crate::tactical_engine::RiskLevel;
use crate::types::SelfLiveHeroState;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Macro farming role style inferred from hero prior + live `0:00..4:00` lane presence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FarmRoleStyle {
    /// Pos 2 Mid: protect mid waves, contest 2:00/4:00 Water Runes & 6:00+ Power Runes,
    /// and weave nearby mid-jungle / triangle camps between 30s waves.
    MidTempo,
    /// Pos 1 Safelane Carry: maximize safe wave + main/outer/triangle/flooded loops,
    /// stack pulls, Twin Gate & TP-to-safe-wave cross-map rotations.
    #[default]
    SafeCarry,
    /// Pos 3 Offlane/Side Core: balance offlane outer camps, flooded camps, triangle, and shoving.
    OfflaneCore,
}

impl FarmRoleStyle {
    pub fn zh_short(self) -> &'static str {
        match self {
            Self::MidTempo => "中单",
            Self::SafeCarry => "一号位",
            Self::OfflaneCore => "三号位",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HeroFarmProfile {
    /// Effective walking movement speed (world units/sec) including boots and MS items.
    pub effective_move_speed: f32,
    /// Jungle pathing detour multiplier (~1.22 standard walk; ~1.06 blink/terrain-crossing).
    pub terrain_detour_factor: f32,
    /// True if hero has blink / leap / tree-flight mobility that cuts cliff & jungle detours.
    pub can_cross_terrain: bool,
    /// Composite clear-speed multiplier (`1.0` = typical lvl 7 core without farming item).
    pub clear_speed_factor: f32,
    /// Online calibration multiplier for lane wave clear duration (`< 1.0` = clears faster than baseline).
    pub wave_clear_cal_mult: f32,
    /// True when hero can safely & efficiently clear Ancient camps without excessive HP/time loss.
    pub can_farm_ancients: bool,
    /// Low-HP caution penalty `[0.0..=1.0]` (0 = healthy, 1 = critically low HP -> avoid hard camps).
    pub low_hp_caution: f32,
    /// Low-mana caution `[0.0..=1.0]` for spell-reliant farmers (slows camp clear, boosts rune/lotus).
    pub mana_caution: f32,
    /// True if hero relies heavily on spells to waveclear / farm camps.
    pub is_spell_farmer: bool,
    /// True if player owns Hand of Midas (slight bonus on Large creeps for XP/gold burst).
    pub has_midas: bool,
    /// True if player owns Boots of Travel (shorter TP cooldown & lower TP opportunity cost).
    pub has_travel_boots: bool,
    /// True if hero has strong AoE / cleave / illusion clear (makes clearing stacked camps faster).
    pub has_aoe_clear: bool,
    /// Defensive tools & physical death-economics for unified expected net gold (`B1`).
    pub has_bkb: bool,
    pub has_escape: bool,
    pub has_dispel: bool,
    pub tp_ready: bool,
    /// Estimated farming GPM (gold/min), used for respawn downtime opportunity cost `t_respawn * GPM/60`.
    pub estimated_gpm: f32,
    /// `7.42a` hero respawn duration in seconds at current level.
    pub respawn_secs: f32,
    /// Expected unreliable gold lost upon death (`~NetWorth / 40`).
    pub death_gold_loss: f32,
    /// Level-calibrated gold-equivalent weight of 1 XP (`w_xp`).
    pub xp_gold_weight: f32,
    /// Multiplicative survival risk modifier from BKB / escape / dispel / TP / HP% (`[0.42..=2.10]`).
    pub survival_risk_mult: f32,
    /// Active macro role style (auto-inferred from hero prior + `0:00..4:00` lane presence).
    pub role_style: FarmRoleStyle,
}

impl HeroFarmProfile {
    pub fn build(
        hero_id: Option<u32>,
        geom: &MapGeometry742a,
        self_hero: &SelfLiveHeroState,
        observations: &VecDeque<ClearTimeObservation>,
    ) -> Self {
        let base_ms = hero_id
            .and_then(|id| geom.hero_move_speeds.get(&id).copied())
            .unwrap_or(305.0);

        let inv = &self_hero.inventory_slugs;
        let has_item = |slug: &str| inv.iter().any(|s| s == slug);
        let has_any = |slugs: &[&str]| slugs.iter().any(|s| has_item(s));

        // 1. Movement speed model
        let boot_bonus = if has_item("travel_boots_2") {
            110.0
        } else if has_item("travel_boots") {
            90.0
        } else if has_any(&["tranquil_boots", "boots_of_bearing"]) {
            65.0
        } else if has_any(&[
            "power_treads",
            "phase_boots",
            "arcane_boots",
            "guardian_greaves",
            "boots",
        ]) {
            45.0
        } else {
            0.0
        };
        let flat_ms = boot_bonus + if has_item("wind_lace") { 20.0 } else { 0.0 };
        let mut pct_ms = 1.0f32;
        if has_any(&["manta", "sange_and_yasha", "yasha_and_kaya"]) {
            pct_ms += 0.10;
        } else if has_item("yasha") {
            pct_ms += 0.08;
        }
        if has_any(&["cyclone", "wind_waker", "drums_of_endurance"]) {
            pct_ms += 0.06;
        }
        if has_any(&["mask_of_madness", "butterfly", "silver_edge", "invis_sword"]) {
            pct_ms += 0.04;
        }
        let mut effective_move_speed = ((base_ms + flat_ms) * pct_ms).clamp(270.0, 550.0);

        // 2. Terrain-crossing / blink mobility
        // A Force Staff or Hurricane Pike changes the hero's position, but it is not
        // reliable terrain traversal.  Treating either as a blink made the planner
        // underestimate cliff and river crossings, then send low-mobility heroes on
        // routes they could not actually walk.  Only blink variants provide the
        // repeatable cross-terrain shortcut used by the navigation model.
        let has_blink_item =
            has_any(&["blink", "overwhelming_blink", "swift_blink", "arcane_blink"]);
        let innate_mobility = matches!(
            hero_id.unwrap_or(0),
            1 | 9
                | 10
                | 12
                | 13
                | 16
                | 17
                | 39
                | 41
                | 44
                | 53
                | 61
                | 63
                | 65
                | 67
                | 93
                | 98
                | 105
                | 106
                | 110
                | 114
                | 120
                | 123
                | 126
                | 128
                | 135
                | 136
                | 145
        );
        let can_cross_terrain = has_blink_item || innate_mobility;
        let terrain_detour_factor = if can_cross_terrain { 1.06 } else { 1.22 };
        if can_cross_terrain {
            // Blink/leap effectively accelerates camp-to-camp traversal
            effective_move_speed = (effective_move_speed * 1.12).min(580.0);
        }

        // 3. Base hero natural wave/camp clearing archetype (all 128 Dota 2 7.42a heroes)
        let hero_arch_mult = match hero_id.unwrap_or(0) {
            // Top-tier innate flash farmers (cleave / split / bounces / AoE spam / illusions)
            18 | 46 | 48 | 72 | 73 | 82 | 89 | 94 | 109 => 1.38, // Sven, TA, Luna, Gyro, Alch, Meepo, Naga, Medusa, TB
            // Strong AoE / illusion / summon / fast waveclear farmers
            2 | 11 | 12 | 15 | 16 | 17 | 19 | 23 | 25 | 33 | 34 | 35 | 36 | 39 | 42 | 43 | 49
            | 52 | 53 | 55 | 61 | 64 | 65 | 77 | 80 | 90 | 92 | 97 | 98 | 99 | 106 | 113 | 114
            | 120 | 126 | 128 | 137 | 138 | 145 | 150 | 155 => 1.20,
            // Classic single-target carries (scale massively once BF/Maelstrom/Radiance comes online)
            1 | 6 | 8 | 10 | 41 | 44 | 54 | 56 | 59 | 63 | 67 | 70 | 81 | 93 | 95 | 102 => 0.94,
            _ => 1.00,
        };

        let lvl = self_hero.level.max(1) as f32;
        // Level 1 -> ~0.55x, Level 7 -> ~1.00x, Level 15 -> ~1.72x, Level 25 -> ~2.60x
        let level_mult = (0.48 + 0.082 * lvl).clamp(0.55, 2.85);

        // 4. Item farming power multipliers
        let mut item_mult = 1.0f32;
        let mut has_aoe_farm_item = false;
        if has_item("bfury") {
            item_mult *= 1.72;
            has_aoe_farm_item = true;
        }
        if has_item("mjollnir") {
            item_mult *= 1.68;
            has_aoe_farm_item = true;
        } else if has_any(&["maelstrom", "gungir"]) {
            item_mult *= 1.44;
            has_aoe_farm_item = true;
        }
        if has_item("radiance") {
            item_mult *= 1.62;
            has_aoe_farm_item = true;
        }
        if has_item("manta") {
            item_mult *= 1.28;
        }
        if has_item("mask_of_madness") {
            item_mult *= 1.24;
        }
        if has_any(&[
            "armlet",
            "echo_sabre",
            "harpoon",
            "diffusal_blade",
            "disperser",
        ]) {
            item_mult *= 1.16;
        }
        if has_any(&[
            "desolator",
            "greater_crit",
            "butterfly",
            "monkey_king_bar",
            "skadi",
            "bloodthorn",
            "moon_shard",
            "satanic",
        ]) {
            item_mult *= 1.22;
        }
        if has_any(&[
            "kaya",
            "kaya_and_sange",
            "yasha_and_kaya",
            "shivas_guard",
            "octarine_core",
        ]) {
            item_mult *= 1.18;
        }
        if self_hero.aghanims_scepter {
            item_mult *= 1.12;
        }
        if self_hero.aghanims_shard {
            item_mult *= 1.08;
        }

        // Ability-level contribution from GSI learned abilities
        let mut farm_skill_bonus = 1.0f32;
        for (ab_name, &ab_lvl) in &self_hero.ability_levels {
            let lower = ab_name.to_ascii_lowercase();
            let is_farm_skill = lower.contains("cleave")
                || lower.contains("split_shot")
                || lower.contains("glaive")
                || lower.contains("psi_blade")
                || lower.contains("flak")
                || lower.contains("acid_spray")
                || lower.contains("shadowraze")
                || lower.contains("quill")
                || lower.contains("helix")
                || lower.contains("sand_storm")
                || lower.contains("pulse_nova")
                || lower.contains("mirror_image")
                || lower.contains("dragon_slave")
                || lower.contains("shrapnel")
                || lower.contains("firefly")
                || lower.contains("ball_lightning")
                || lower.contains("sleight")
                || lower.contains("blink")
                || lower.contains("illuminate")
                || lower.contains("ion_shell")
                || lower.contains("plasma_field")
                || lower.contains("whirling_death")
                || lower.contains("swashbuckle")
                || lower.contains("scatterblast")
                || lower.contains("acorn_shot")
                || lower.contains("dead_shot")
                || lower.contains("echo_slash")
                || lower.contains("poof")
                || lower.contains("breath_fire")
                || lower.contains("vampiric_spirit")
                || lower.contains("dual_breath")
                || lower.contains("spark_wraith");
            if is_farm_skill {
                farm_skill_bonus += 0.045 * (ab_lvl.min(4) as f32);
            }
        }
        farm_skill_bonus = farm_skill_bonus.min(1.32);

        let raw_speed =
            (hero_arch_mult * level_mult * item_mult * farm_skill_bonus).clamp(0.45, 7.5);

        // 5. Online adaptive calibration + mana-aware spell-farmer clear speed
        let is_spell_farmer = matches!(
            hero_id.unwrap_or(0),
            11 | 13
                | 15
                | 16
                | 17
                | 19
                | 22
                | 23
                | 25
                | 34
                | 36
                | 39
                | 43
                | 48
                | 52
                | 55
                | 64
                | 65
                | 72
                | 74
                | 90
                | 94
                | 98
                | 99
                | 106
                | 120
                | 123
                | 126
                | 128
                | 137
                | 150
        ) || farm_skill_bonus >= 1.13;
        let mp = if self_hero.mana_percent == 0 {
            100
        } else {
            self_hero.mana_percent
        };
        let mana_caution = if !is_spell_farmer || mp >= 45 {
            0.0
        } else if mp <= 15 {
            1.0
        } else {
            (45.0 - mp as f32) / 30.0
        };
        let mana_speed_mult = if is_spell_farmer {
            1.0 - 0.24 * mana_caution
        } else {
            1.0
        };

        let cal_mult = compute_adaptive_calibration(raw_speed, observations);
        let clear_speed_factor = ((raw_speed * mana_speed_mult) / cal_mult).clamp(0.45, 8.0);

        // 6. Ancient camp readiness & low-HP safety guard
        let hp = if self_hero.health_percent == 0 {
            100
        } else {
            self_hero.health_percent
        };
        let low_hp_caution = if hp < 30 {
            1.0
        } else if hp < 50 {
            (50.0 - hp as f32) / 20.0
        } else {
            0.0
        };
        let innate_ancient_farmer = matches!(
            hero_id.unwrap_or(0),
            2 | 12
                | 18
                | 19
                | 42
                | 46
                | 48
                | 49
                | 59
                | 72
                | 73
                | 80
                | 82
                | 89
                | 94
                | 99
                | 109
                | 138
                | 145
        );
        let can_farm_ancients = hp >= 45
            && (self_hero.level >= 11
                || (self_hero.level >= 8 && (has_aoe_farm_item || innate_ancient_farmer))
                || clear_speed_factor >= 1.85);

        // 7. Physical death-economics & defensive survival profile (Stage B1 unified gold dimension)
        let has_bkb = self_hero.has_bkb || has_item("black_king_bar");
        let has_escape = self_hero.has_escape_item
            || can_cross_terrain
            || has_any(&[
                "invis_sword",
                "silver_edge",
                "force_staff",
                "hurricane_pike",
                "glimmer_cape",
                "cyclone",
                "wind_waker",
            ]);
        let has_dispel = self_hero.has_dispel
            || has_any(&[
                "manta",
                "lotus_orb",
                "satanic",
                "disperser",
                "guardian_greaves",
            ]);
        let tp_ready = self_hero.tp_ready;

        let mut survival_risk_mult = 1.0f32;
        if has_bkb {
            survival_risk_mult *= 0.68;
        }
        if has_escape {
            survival_risk_mult *= 0.78;
        }
        if has_dispel {
            survival_risk_mult *= 0.88;
        }
        if tp_ready {
            survival_risk_mult *= 0.88;
        } else {
            survival_risk_mult *= 1.12;
        }
        survival_risk_mult *= 1.0 + 0.85 * low_hp_caution;
        survival_risk_mult = survival_risk_mult.clamp(0.42, 2.10);

        let level_u8 = self_hero.level.max(1);
        let respawn_secs = respawn_secs_for_level(level_u8);
        let estimated_gpm = if self_hero.gpm >= 120 {
            (self_hero.gpm as f32).clamp(250.0, 1200.0)
        } else {
            (280.0 + 24.0 * (level_u8 as f32) * clear_speed_factor.sqrt().clamp(0.75, 1.45))
                .clamp(300.0, 880.0)
        };
        let est_net_worth =
            (900.0 + 750.0 * (level_u8 as f32)) * (estimated_gpm / 500.0).clamp(0.75, 1.50);
        let death_gold_loss = (est_net_worth / 40.0).clamp(45.0, 650.0);
        let xp_gold_weight = xp_gold_weight_for_level(level_u8);
        let has_aoe_clear = has_aoe_farm_item || hero_arch_mult >= 1.18 || farm_skill_bonus >= 1.14;

        Self {
            effective_move_speed,
            terrain_detour_factor,
            can_cross_terrain,
            clear_speed_factor,
            wave_clear_cal_mult: 1.0,
            can_farm_ancients,
            low_hp_caution,
            mana_caution,
            is_spell_farmer,
            has_midas: has_item("hand_of_midas"),
            has_travel_boots: has_any(&["travel_boots", "travel_boots_2"]),
            has_aoe_clear,
            has_bkb,
            has_escape,
            has_dispel,
            tp_ready,
            estimated_gpm,
            respawn_secs,
            death_gold_loss,
            xp_gold_weight,
            survival_risk_mult,
            role_style: FarmRoleStyle::SafeCarry,
        }
    }

    pub fn with_role_style(mut self, role_style: FarmRoleStyle) -> Self {
        self.role_style = role_style;
        self
    }

    /// Incorporates recent measured lane-wave clear durations so fast wave-clear heroes never
    /// suffer idle gaps from overly conservative static clear-time predictions.
    pub fn with_wave_clear_observations(mut self, wave_clear_secs: &VecDeque<f32>) -> Self {
        if wave_clear_secs.is_empty() {
            return self;
        }
        let base = (6.4 / self.clear_speed_factor.max(0.45)).clamp(1.4, 11.5);
        let mut ratios: Vec<f32> = wave_clear_secs
            .iter()
            .map(|&actual| (actual / base).clamp(0.38, 1.50))
            .collect();
        ratios.sort_by(|a, b| a.total_cmp(b));
        let median = ratios[ratios.len() / 2];
        let blend = if ratios.len() == 1 {
            0.55 + 0.45 * median
        } else {
            0.35 + 0.65 * median
        };
        self.wave_clear_cal_mult = blend.clamp(0.42, 1.40);
        self
    }

    /// Estimated seconds to clear a neutral camp of `tier`.
    pub fn clear_secs_for_camp(&self, tier: CampTier) -> f32 {
        base_clear_secs_for_tier(tier, self.clear_speed_factor)
    }

    /// Estimated seconds to clear one lane creep wave.
    pub fn clear_secs_for_lane_wave(&self) -> f32 {
        let base = (6.4 / self.clear_speed_factor.max(0.45)).clamp(1.4, 11.5);
        (base * self.wave_clear_cal_mult).clamp(1.2, 12.0)
    }

    /// Extra HP-loss / inefficiency penalty in gold-equivalent units when clearing tough camps early.
    pub fn camp_sustainability_penalty(&self, tier: CampTier) -> f32 {
        match tier {
            CampTier::Small => self.low_hp_caution * 10.0,
            CampTier::Medium => self.low_hp_caution * 24.0,
            CampTier::Large => self.low_hp_caution * 48.0,
            CampTier::Ancient => {
                if !self.can_farm_ancients {
                    260.0
                } else {
                    self.low_hp_caution * 95.0
                }
            }
        }
    }

    /// Physical death cost in gold: `DeathGoldLoss + t_respawn * (GPM / 60)`.
    #[inline]
    pub fn death_cost_gold(&self) -> f32 {
        self.death_gold_loss + self.respawn_secs * (self.estimated_gpm / 60.0)
    }

    /// TP scroll + cooldown opportunity cost in gold.
    #[inline]
    pub fn tp_opportunity_cost_gold(&self) -> f32 {
        if self.has_travel_boots {
            44.0
        } else {
            118.0
        }
    }

    /// Converts calibrated zone danger, walking corridor risk, global smoke alert, exposure
    /// duration, territory ownership, and hero defensive tools (BKB/escape/dispel/TP/HP) into
    /// a physical probability of dying on this step `p_die in [0.0, 0.92]`.
    pub fn estimate_death_prob(
        &self,
        dest_danger: f32,
        path_risk: f32,
        smoke_risk: RiskLevel,
        travel_secs: f32,
        clear_secs: f32,
        is_enemy_territory: bool,
    ) -> f32 {
        let zd = dest_danger.clamp(0.0, 1.0);
        let pr = path_risk.clamp(0.0, 1.0);
        // Calibrated gank-lethality curve aligned to rosh-core danger thresholds:
        // stays permissive in safe/mild-caution farm (d<=0.35) while ramping sharply
        // across Danger (0.56) and Critical (0.72).
        let zone_p = |d: f32| -> f32 { (0.72 * d.powf(2.25)).clamp(0.0, 0.86) };

        let dwell_scale = (0.55 + 0.45 * (clear_secs / 7.0)).clamp(0.55, 1.45);
        let p_dest = (zone_p(zd) * dwell_scale).min(0.86);

        let transit_scale = (0.65 + 0.35 * (travel_secs / 6.0)).clamp(0.65, 1.45);
        let p_corridor_extra = ((zone_p(pr) - zone_p(zd)).max(0.0) * transit_scale).min(0.86);

        let p_base = 1.0 - (1.0 - p_dest) * (1.0 - p_corridor_extra);

        let eff_d = zd.max(pr);
        let smoke_ramp = ((eff_d - 0.18) / 0.36).clamp(0.0, 1.0).powf(1.25);
        let p_smoke = match smoke_risk {
            RiskLevel::Safe => 0.0,
            RiskLevel::Caution => 0.025 * smoke_ramp,
            RiskLevel::Danger => 0.075 * smoke_ramp,
            RiskLevel::Critical => 0.160 * smoke_ramp,
        };

        let territory_mult = if is_enemy_territory { 1.45 } else { 1.0 };
        ((p_base + p_smoke) * territory_mult * self.survival_risk_mult).clamp(0.0, 0.92)
    }

    /// Unified single-dimension expected net gold (`期望净金币`):
    /// `U = (1 - p_die) * (Gold + w_xp * XP) - p_die * (DeathGoldLoss + t_respawn * GPM/60) - TpOppCost`.
    #[inline]
    pub fn expected_net_gold(&self, gold: f32, xp: f32, p_die: f32, tp_opp_cost: f32) -> f32 {
        let p = p_die.clamp(0.0, 0.95);
        let gross = gold + self.xp_gold_weight * xp;
        (1.0 - p) * gross - p * self.death_cost_gold() - tp_opp_cost
    }
}

/// Standard Dota 2 `7.42a` hero respawn time (seconds) by level `1..=30`.
fn respawn_secs_for_level(level: u8) -> f32 {
    const TABLE: [f32; 25] = [
        12.0, 15.0, 18.0, 21.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0,
        46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 75.0,
    ];
    let lvl = level.max(1) as usize;
    if lvl <= TABLE.len() {
        TABLE[lvl - 1]
    } else {
        (75.0 + 3.0 * (lvl - TABLE.len()) as f32).min(90.0)
    }
}

/// Level-calibrated gold-equivalent weight of 1 XP (`w_xp`), highest before core power spikes
/// and decaying toward late-game level cap.
fn xp_gold_weight_for_level(level: u8) -> f32 {
    if level >= 25 {
        0.08
    } else {
        (0.44 - 0.012 * (level.max(1) as f32 - 1.0)).clamp(0.14, 0.44)
    }
}

fn base_clear_secs_for_tier(tier: CampTier, speed_factor: f32) -> f32 {
    let s = speed_factor.max(0.40);
    match tier {
        CampTier::Small => (5.6 / s).clamp(1.1, 10.5),
        CampTier::Medium => (8.4 / s).clamp(1.5, 14.5),
        CampTier::Large => (12.0 / s).clamp(2.2, 20.0),
        CampTier::Ancient => (19.5 / s).clamp(3.2, 30.0),
    }
}

/// Fast-adapting online calibration ratio (`actual_secs / predicted_secs`), clamped to `[0.42..=1.45]`
/// so high-tempo cores who clear camps much faster than static estimates never face artificial gaps.
fn compute_adaptive_calibration(
    raw_speed: f32,
    observations: &VecDeque<ClearTimeObservation>,
) -> f32 {
    if observations.is_empty() {
        return 1.0;
    }
    let mut ratios: Vec<f32> = observations
        .iter()
        .map(|obs| {
            let pred = base_clear_secs_for_tier(obs.tier, raw_speed).max(1.2);
            (obs.actual_secs / pred).clamp(0.38, 1.65)
        })
        .collect();
    ratios.sort_by(|a, b| a.total_cmp(b));
    let median = ratios[ratios.len() / 2];
    let blend = if ratios.len() == 1 {
        0.55 + 0.45 * median
    } else {
        0.35 + 0.65 * median
    };
    blend.clamp(0.42, 1.45)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map_data::{
        MapOverviewBounds, TacticalZone, TacticalZoneId, MAP_GEOMETRY_SCHEMA_VERSION,
    };
    use crate::types::TARGET_DOTA_PATCH;
    use std::collections::HashMap;

    fn minimal_geom() -> MapGeometry742a {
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
        MapGeometry742a {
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
            hero_move_speeds: HashMap::from([(1, 310.0), (18, 325.0), (94, 275.0)]),
            grid_nav: None,
        }
    }

    #[test]
    fn battlefury_antimage_clears_faster_and_unlocks_ancients_vs_early_antimage() {
        let geom = minimal_geom();
        let obs = VecDeque::new();

        let early_am = SelfLiveHeroState {
            level: 6,
            alive: true,
            health_percent: 90,
            inventory_slugs: vec!["power_treads".to_string()],
            ..Default::default()
        };
        let bf_am = SelfLiveHeroState {
            level: 14,
            alive: true,
            health_percent: 90,
            inventory_slugs: vec![
                "power_treads".to_string(),
                "bfury".to_string(),
                "manta".to_string(),
            ],
            ..Default::default()
        };

        let p_early = HeroFarmProfile::build(Some(1), &geom, &early_am, &obs);
        let p_bf = HeroFarmProfile::build(Some(1), &geom, &bf_am, &obs);

        assert!(!p_early.can_farm_ancients);
        assert!(p_bf.can_farm_ancients);
        assert!(p_bf.can_cross_terrain);
        assert!(
            p_bf.clear_secs_for_camp(CampTier::Large)
                < p_early.clear_secs_for_camp(CampTier::Large) * 0.45
        );
        assert!(p_bf.effective_move_speed > p_early.effective_move_speed);
    }

    #[test]
    fn adaptive_observations_slow_down_or_speed_up_clear_estimates() {
        let geom = minimal_geom();
        let hero = SelfLiveHeroState {
            level: 10,
            alive: true,
            health_percent: 100,
            ..Default::default()
        };
        let empty = VecDeque::new();
        let base_p = HeroFarmProfile::build(Some(94), &geom, &hero, &empty);

        let mut slow_obs = VecDeque::new();
        slow_obs.push_back(ClearTimeObservation {
            tier: CampTier::Large,
            actual_secs: 18.0,
        });
        slow_obs.push_back(ClearTimeObservation {
            tier: CampTier::Large,
            actual_secs: 19.0,
        });
        let slow_p = HeroFarmProfile::build(Some(94), &geom, &hero, &slow_obs);
        assert!(
            slow_p.clear_secs_for_camp(CampTier::Large)
                > base_p.clear_secs_for_camp(CampTier::Large)
        );
    }

    #[test]
    fn b1_survival_and_expected_net_gold_reflect_bkb_escape_tp_hp_and_level() {
        let geom = minimal_geom();
        let empty = VecDeque::new();

        let fragile = SelfLiveHeroState {
            level: 14,
            alive: true,
            health_percent: 32,
            gpm: 600,
            tp_ready: false,
            inventory_slugs: vec!["power_treads".into()],
            ..Default::default()
        };
        let tanky_escape = SelfLiveHeroState {
            level: 14,
            alive: true,
            health_percent: 95,
            gpm: 600,
            has_bkb: true,
            has_escape_item: true,
            has_dispel: true,
            tp_ready: true,
            inventory_slugs: vec![
                "power_treads".into(),
                "black_king_bar".into(),
                "manta".into(),
            ],
            ..Default::default()
        };
        let p_fragile = HeroFarmProfile::build(Some(94), &geom, &fragile, &empty);
        let p_safe = HeroFarmProfile::build(Some(1), &geom, &tanky_escape, &empty);

        // Same danger/corridor/smoke yields strictly lower p_die and higher expected net gold
        // for a healthy BKB+Blink+Manta+TP hero than a 32% HP no-escape no-TP hero.
        let p_die_fragile =
            p_fragile.estimate_death_prob(0.42, 0.42, RiskLevel::Caution, 5.0, 6.0, false);
        let p_die_safe =
            p_safe.estimate_death_prob(0.42, 0.42, RiskLevel::Caution, 5.0, 6.0, false);
        assert!(
            p_die_safe < p_die_fragile * 0.45,
            "BKB+escape+TP+full HP must slash p_die: safe={p_die_safe:.3}, fragile={p_die_fragile:.3}"
        );

        let u_fragile = p_fragile.expected_net_gold(210.0, 290.0, p_die_fragile, 0.0);
        let u_safe = p_safe.expected_net_gold(210.0, 290.0, p_die_safe, 0.0);
        assert!(
            u_safe > u_fragile + 80.0,
            "expected net gold must be higher for safe escape hero: safe={u_safe:.1}, fragile={u_fragile:.1}"
        );

        // Critical danger yields negative expected net gold even for a rich wave.
        let p_die_crit =
            p_fragile.estimate_death_prob(0.75, 0.75, RiskLevel::Critical, 5.0, 6.0, false);
        let u_crit = p_fragile.expected_net_gold(220.0, 300.0, p_die_crit, 0.0);
        assert!(
            u_crit < 0.0,
            "critical danger wave must yield negative expected net gold, got {u_crit:.1}"
        );
    }
}
