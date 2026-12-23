//! Pure enemy item intelligence state machine, D2PT timing priors, component omen tracker,
//! and consumable delta anti-smoke alerts (decoupled from CV icon matching).

use crate::types::Position;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ============================================================================
// Core Item Catalog & Enemy Item Intel State Machine
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyItemCategory {
    CatchAndInitiate,
    DefensiveSave,
    FarmAndGlobal,
    ComponentOmen,
    ConsumableIntel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyItemSpec {
    pub slug: String,
    pub zh_short: String,
    pub category: KeyItemCategory,
    pub catch_threat_mult: f32,
    pub reach_bonus_world: f32,
    #[serde(default)]
    pub builds_into: Vec<String>,
    #[serde(default)]
    pub countered_by_self_dispel: bool,
    #[serde(default)]
    pub countered_by_self_bkb: bool,
    #[serde(default)]
    pub default_timing_sec: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ItemIntelStatus {
    /// Not yet inspected, but within D2PT/signature expected completion window.
    TimingPrior {
        expected_clock: i32,
        prior_prob: f32,
    },
    /// Saw key precursor component(s) during inspection (e.g. Oblivion Staff -> Orchid).
    ComponentOmen {
        component_slugs: Vec<String>,
        seen_at_clock: i32,
    },
    /// Confirmed held by passive query inspection or manual toggle.
    Confirmed { seen_at_clock: i32, manual: bool },
    /// Recently inspected and confirmed NOT owned yet; suppresses false TimingPrior alarms.
    ConfirmedAbsent {
        checked_at_clock: i32,
        suppress_until_clock: i32,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumableSnapshot {
    pub checked_at_clock: i32,
    pub smoke_count: u8,
    pub obs_count: u8,
    pub sentry_count: u8,
    pub has_gem: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConsumableDeltaAlert {
    SmokeUsedSuspected {
        hero_id: u32,
        delta_secs: i32,
        clock_time: i32,
    },
    WardPlacedSuspected {
        hero_id: u32,
        delta_secs: i32,
        clock_time: i32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum InspectPromptReason {
    EnteredKeyItemWindow { item_slug: String },
    StaleIntelReappeared { stale_secs: u32 },
    SupportHadSmoke,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnemyItemIntel {
    pub hero_id: u32,
    pub assigned_pos: Position,
    pub last_inspected_clock: Option<i32>,
    pub key_items: HashMap<String, ItemIntelStatus>,
    pub last_consumables: Option<ConsumableSnapshot>,
    pub needs_inspect: Option<InspectPromptReason>,
    /// Tracks whether the hero died since our previous inspection to prevent false smoke deltas.
    pub died_since_last_inspect: bool,
}

impl EnemyItemIntel {
    fn new(hero_id: u32, assigned_pos: Position) -> Self {
        Self {
            hero_id,
            assigned_pos,
            last_inspected_clock: None,
            key_items: HashMap::new(),
            last_consumables: None,
            needs_inspect: None,
            died_since_last_inspect: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InspectionCommitResult {
    pub hero_id: u32,
    pub matched_slugs: Vec<String>,
    pub newly_confirmed: Vec<String>,
    pub suppressed_priors: Vec<String>,
    pub delta_alerts: Vec<ConsumableDeltaAlert>,
}

/// Manages enemy item states, D2PT timing priors, 75-second false-positive suppression,
/// consumable delta detection, and low-noise `待查` prompting across all 5 enemy heroes.
pub struct EnemyItemStore {
    pub catalog: HashMap<String, KeyItemSpec>,
    pub enemies: HashMap<u32, EnemyItemIntel>,
    pub recent_delta_alerts: Vec<ConsumableDeltaAlert>,
}

impl EnemyItemStore {
    pub fn new(catalog_specs: &[KeyItemSpec]) -> Self {
        let catalog = catalog_specs
            .iter()
            .map(|s| (s.slug.clone(), s.clone()))
            .collect();
        Self {
            catalog,
            enemies: HashMap::new(),
            recent_delta_alerts: Vec::new(),
        }
    }

    pub fn register_enemy(
        &mut self,
        hero_id: u32,
        assigned_pos: Position,
        signature_items: &[String],
        d2pt_timings: &[(String, i32)],
    ) {
        let mut intel = EnemyItemIntel::new(hero_id, assigned_pos);
        let mut seeded: HashSet<String> = HashSet::new();

        // 1. Prefer real D2PT/STRATZ timings when available from draft handoff
        for (slug, expected_sec) in d2pt_timings {
            if let Some(spec) = self.catalog.get(slug) {
                if matches!(
                    spec.category,
                    KeyItemCategory::CatchAndInitiate
                        | KeyItemCategory::DefensiveSave
                        | KeyItemCategory::FarmAndGlobal
                ) && seeded.insert(slug.clone())
                {
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::TimingPrior {
                            expected_clock: (*expected_sec).max(300),
                            prior_prob: 0.0,
                        },
                    );
                }
            }
        }

        // 2. Fallback to curated hero signature spikes
        for slug in signature_items {
            if seeded.contains(slug) {
                continue;
            }
            if let Some(spec) = self.catalog.get(slug) {
                if spec.default_timing_sec > 0 {
                    seeded.insert(slug.clone());
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::TimingPrior {
                            expected_clock: spec.default_timing_sec,
                            prior_prob: 0.0,
                        },
                    );
                }
            }
        }

        self.enemies.insert(hero_id, intel);
    }

    /// Updates logistic probability curves on uninspected `TimingPrior` items and expires
    /// `ConfirmedAbsent` suppression windows once `clock_time >= suppress_until_clock`.
    pub fn tick_timing_windows(&mut self, clock_time: i32) {
        for intel in self.enemies.values_mut() {
            let mut to_restore: Vec<(String, i32)> = Vec::new();
            for (slug, st) in intel.key_items.iter_mut() {
                match st {
                    ItemIntelStatus::TimingPrior {
                        expected_clock,
                        prior_prob,
                    } => {
                        let dt = (clock_time - *expected_clock) as f32;
                        if dt < -120.0 {
                            *prior_prob = 0.0;
                        } else {
                            // Logistic ramp: ~0.15 at -90s, 0.50 at expected, ~0.85 at +120s
                            let prob = 1.0 / (1.0 + (-dt / 65.0).exp());
                            *prior_prob = prob.clamp(0.0, 0.88);
                        }
                    }
                    ItemIntelStatus::ConfirmedAbsent {
                        suppress_until_clock,
                        ..
                    } if clock_time >= *suppress_until_clock => {
                        if let Some(spec) = self.catalog.get(slug) {
                            if spec.default_timing_sec > 0 {
                                to_restore.push((slug.clone(), spec.default_timing_sec));
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (slug, exp_sec) in to_restore {
                let dt = (clock_time - exp_sec) as f32;
                let prob = (1.0 / (1.0 + (-dt / 65.0).exp())).clamp(0.0, 0.82);
                intel.key_items.insert(
                    slug,
                    ItemIntelStatus::TimingPrior {
                        expected_clock: exp_sec,
                        prior_prob: prob,
                    },
                );
            }
        }
        // Expire old delta alerts older than 45 seconds
        self.recent_delta_alerts.retain(|a| {
            let t = match a {
                ConsumableDeltaAlert::SmokeUsedSuspected { clock_time: ct, .. }
                | ConsumableDeltaAlert::WardPlacedSuspected { clock_time: ct, .. } => *ct,
            };
            clock_time - t <= 45
        });
    }

    pub fn on_enemy_died(&mut self, hero_id: u32) {
        if let Some(intel) = self.enemies.get_mut(&hero_id) {
            intel.died_since_last_inspect = true;
            intel.needs_inspect = None;
        }
    }

    /// Evaluates whether a freshly visible enemy should display the lightweight `待查` badge.
    pub fn on_enemy_reappeared(&mut self, hero_id: u32, clock_time: i32) {
        if clock_time < 300 {
            return;
        }
        let Some(intel) = self.enemies.get_mut(&hero_id) else {
            return;
        };
        let is_high_prio_role = matches!(
            intel.assigned_pos,
            Position::Safe | Position::Mid | Position::Off
        );

        // Priority 1: Support or initiator was holding Smoke last inspection
        if let Some(cons) = &intel.last_consumables {
            if cons.smoke_count > 0 && clock_time - cons.checked_at_clock >= 20 {
                intel.needs_inspect = Some(InspectPromptReason::SupportHadSmoke);
                return;
            }
        }

        // Priority 2: Entered key catch/defensive timing window and not confirmed or suppressed
        for (slug, status) in &intel.key_items {
            if let ItemIntelStatus::TimingPrior {
                expected_clock,
                prior_prob,
            } = status
            {
                let is_spike = self
                    .catalog
                    .get(slug)
                    .map(|s| {
                        matches!(
                            s.category,
                            KeyItemCategory::CatchAndInitiate | KeyItemCategory::DefensiveSave
                        )
                    })
                    .unwrap_or(false);
                if is_spike && (*prior_prob >= 0.35 || clock_time >= *expected_clock - 60) {
                    intel.needs_inspect = Some(InspectPromptReason::EnteredKeyItemWindow {
                        item_slug: slug.clone(),
                    });
                    return;
                }
            }
        }

        // Priority 3: Core hero hasn't been inspected for > 90s
        if is_high_prio_role {
            let stale = intel
                .last_inspected_clock
                .map(|c| (clock_time - c).max(0) as u32)
                .unwrap_or(clock_time.max(0) as u32);
            if stale >= 90 {
                intel.needs_inspect =
                    Some(InspectPromptReason::StaleIntelReappeared { stale_secs: stale });
            }
        }
    }

    /// Commits a passive inspection snapshot of `seen_slugs` (from SideQueryPanel 6 slots
    /// or BottomConsole 6+3+1 slots) for `hero_id`.
    pub fn apply_inspection_snapshot(
        &mut self,
        hero_id: u32,
        seen_slugs: &[String],
        clock_time: i32,
    ) -> Option<InspectionCommitResult> {
        let intel = self.enemies.get_mut(&hero_id)?;
        let seen_set: HashSet<&str> = seen_slugs.iter().map(|s| s.as_str()).collect();

        let mut newly_confirmed = Vec::new();
        let mut suppressed_priors = Vec::new();

        // 1. Confirm directly seen completed items & record component omens
        for slug in seen_slugs {
            let Some(spec) = self.catalog.get(slug) else {
                continue;
            };
            match spec.category {
                KeyItemCategory::CatchAndInitiate
                | KeyItemCategory::DefensiveSave
                | KeyItemCategory::FarmAndGlobal => {
                    let was_confirmed = matches!(
                        intel.key_items.get(slug),
                        Some(ItemIntelStatus::Confirmed { .. })
                    );
                    intel.key_items.insert(
                        slug.clone(),
                        ItemIntelStatus::Confirmed {
                            seen_at_clock: clock_time,
                            manual: false,
                        },
                    );
                    if !was_confirmed {
                        newly_confirmed.push(slug.clone());
                    }
                }
                KeyItemCategory::ComponentOmen => {
                    for target_slug in &spec.builds_into {
                        let already_confirmed = matches!(
                            intel.key_items.get(target_slug),
                            Some(ItemIntelStatus::Confirmed { .. })
                        );
                        if !already_confirmed {
                            let entry =
                                intel
                                    .key_items
                                    .entry(target_slug.clone())
                                    .or_insert_with(|| ItemIntelStatus::ComponentOmen {
                                        component_slugs: Vec::new(),
                                        seen_at_clock: clock_time,
                                    });
                            match entry {
                                ItemIntelStatus::ComponentOmen {
                                    component_slugs,
                                    seen_at_clock,
                                } => {
                                    if !component_slugs.contains(slug) {
                                        component_slugs.push(slug.clone());
                                    }
                                    *seen_at_clock = clock_time;
                                }
                                ItemIntelStatus::TimingPrior { .. }
                                | ItemIntelStatus::ConfirmedAbsent { .. } => {
                                    *entry = ItemIntelStatus::ComponentOmen {
                                        component_slugs: vec![slug.clone()],
                                        seen_at_clock: clock_time,
                                    };
                                }
                                ItemIntelStatus::Confirmed { .. } => {}
                            }
                        }
                    }
                }
                KeyItemCategory::ConsumableIntel => {}
            }
        }

        // 2. False-positive suppression: TimingPrior items absent from this inspection enter 75s cooldown
        let prior_slugs: Vec<String> = intel
            .key_items
            .iter()
            .filter_map(|(k, v)| {
                matches!(v, ItemIntelStatus::TimingPrior { .. }).then_some(k.clone())
            })
            .collect();
        for pslug in prior_slugs {
            if !seen_set.contains(pslug.as_str()) {
                // Also don't suppress if we just spotted its upgraded version (e.g., bloodthorn for orchid)
                let upgraded_seen = self
                    .catalog
                    .get(&pslug)
                    .map(|s| s.builds_into.iter().any(|u| seen_set.contains(u.as_str())))
                    .unwrap_or(false);
                if !upgraded_seen {
                    intel.key_items.insert(
                        pslug.clone(),
                        ItemIntelStatus::ConfirmedAbsent {
                            checked_at_clock: clock_time,
                            suppress_until_clock: clock_time + 75,
                        },
                    );
                    suppressed_priors.push(pslug);
                }
            }
        }

        // 3. Consumable delta detection (Smoke / Observer Ward disappearance within 120s without dying)
        let curr_cons = ConsumableSnapshot {
            checked_at_clock: clock_time,
            smoke_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "smoke_of_deceit")
                .count()
                .min(u8::MAX as usize) as u8,
            obs_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "ward_observer" || s.as_str() == "ward_dispenser")
                .count()
                .min(u8::MAX as usize) as u8,
            sentry_count: seen_slugs
                .iter()
                .filter(|s| s.as_str() == "ward_sentry" || s.as_str() == "ward_dispenser")
                .count()
                .min(u8::MAX as usize) as u8,
            has_gem: seen_set.contains("gem"),
        };

        let mut delta_alerts = Vec::new();
        if let Some(prev) = &intel.last_consumables {
            let dt = clock_time - prev.checked_at_clock;
            if dt > 0 && dt <= 120 && !intel.died_since_last_inspect {
                if prev.smoke_count > curr_cons.smoke_count {
                    delta_alerts.push(ConsumableDeltaAlert::SmokeUsedSuspected {
                        hero_id,
                        delta_secs: dt,
                        clock_time,
                    });
                }
                if prev.obs_count > curr_cons.obs_count {
                    delta_alerts.push(ConsumableDeltaAlert::WardPlacedSuspected {
                        hero_id,
                        delta_secs: dt,
                        clock_time,
                    });
                }
            }
        }

        intel.last_consumables = Some(curr_cons);
        intel.last_inspected_clock = Some(clock_time);
        intel.needs_inspect = None;
        intel.died_since_last_inspect = false;

        self.recent_delta_alerts.extend(delta_alerts.clone());

        Some(InspectionCommitResult {
            hero_id,
            matched_slugs: seen_slugs.to_vec(),
            newly_confirmed,
            suppressed_priors,
            delta_alerts,
        })
    }

    /// Manual user toggle (via Ctrl+F6 unlocked overlay click): cycles Confirmed <-> ConfirmedAbsent.
    pub fn manual_toggle_item(&mut self, hero_id: u32, slug: &str, clock_time: i32) {
        let Some(intel) = self.enemies.get_mut(&hero_id) else {
            return;
        };
        let is_confirmed = matches!(
            intel.key_items.get(slug),
            Some(ItemIntelStatus::Confirmed { .. })
        );
        if is_confirmed {
            intel.key_items.insert(
                slug.to_string(),
                ItemIntelStatus::ConfirmedAbsent {
                    checked_at_clock: clock_time,
                    suppress_until_clock: clock_time + 120,
                },
            );
        } else {
            intel.key_items.insert(
                slug.to_string(),
                ItemIntelStatus::Confirmed {
                    seen_at_clock: clock_time,
                    manual: true,
                },
            );
        }
    }
}
