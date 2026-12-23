#!/usr/bin/env python3
"""Offline unit tests for the Dota 2 7.42a static meta snapshot builder."""

import math
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_snapshot as bs


class TestBayesianLogOddsMath(unittest.TestCase):
    def test_zero_sample_shrinks_to_exact_zero(self) -> None:
        th_a = bs.empirical_bayes_base_logit(1000, 540)
        th_b = bs.empirical_bayes_base_logit(1000, 470)
        self.assertEqual(bs.empirical_bayes_synergy_log_odds(th_a, th_b, 0, 0), 0.0)
        self.assertEqual(bs.empirical_bayes_counter_log_odds(th_a, th_b, 0, 0), 0.0)

    def test_synergy_is_strictly_symmetric(self) -> None:
        th_a = bs.empirical_bayes_base_logit(2000, 1080)
        th_b = bs.empirical_bayes_base_logit(2000, 960)
        d_ab = bs.empirical_bayes_synergy_log_odds(th_a, th_b, 120, 74)
        d_ba = bs.empirical_bayes_synergy_log_odds(th_b, th_a, 120, 74)
        self.assertAlmostEqual(d_ab, d_ba, places=12)
        self.assertGreater(d_ab, 0.0)

    def test_counter_is_strictly_antisymmetric(self) -> None:
        th_a = bs.empirical_bayes_base_logit(3000, 1620)  # 54%
        th_b = bs.empirical_bayes_base_logit(3000, 1380)  # 46%
        games = 200
        wins_a = 140
        wins_b = games - wins_a
        d_ab = bs.empirical_bayes_counter_log_odds(th_a, th_b, games, wins_a)
        d_ba = bs.empirical_bayes_counter_log_odds(th_b, th_a, games, wins_b)
        self.assertAlmostEqual(d_ab, -d_ba, places=12)
        self.assertGreater(d_ab, 0.0)

    def test_small_sample_is_strongly_shrunk_vs_large_sample(self) -> None:
        th_a = 0.0
        th_b = 0.0
        small = bs.empirical_bayes_counter_log_odds(th_a, th_b, 2, 2)   # 2-0 (100% raw)
        large = bs.empirical_bayes_counter_log_odds(th_a, th_b, 200, 140)  # 70% on 200 games
        self.assertLess(small, 0.15)
        self.assertGreater(large, small * 3.0)

    def test_weighted_quantiles_monotonic_and_accurate(self) -> None:
        samples = [(10.0, 25.0), (14.0, 50.0), (20.0, 25.0)]
        p25, p50, p75 = bs.weighted_quantiles(samples)
        self.assertLessEqual(p25, p50)
        self.assertLessEqual(p50, p75)
        self.assertAlmostEqual(p50, 14.0, places=3)
        self.assertGreater(p25, 10.0)
        self.assertLess(p75, 20.0)

    def test_upper_triangle_indexing_is_bijective(self) -> None:
        n = 15
        seen = set()
        for i in range(n):
            for j in range(i + 1, n):
                idx = bs.upper_triangle_index(i, j, n)
                self.assertNotIn(idx, seen)
                seen.add(idx)
        self.assertEqual(len(seen), n * (n - 1) // 2)
        self.assertEqual(min(seen), 0)
        self.assertEqual(max(seen), n * (n - 1) // 2 - 1)

    def test_bracket_payload_flips_reversed_vs_pair_correctly(self) -> None:
        hero_ids = [1, 2, 3]
        hg = {1: 500, 2: 500, 3: 500}
        hw = {1: 250, 2: 250, 3: 250}
        pr = {h: [0.2] * 5 for h in hero_ids}
        qm = {h: 0b11111 for h in hero_ids}
        # Hero 3 dominates Hero 1 (80/100 wins) -> stored as (1 vs 3) must be NEGATIVE!
        payload = bs.build_bracket_payload(
            hero_ids, hg, hw, pr, qm,
            with_pairs={(3, 1): (100, 70)},
            vs_pairs={(3, 1): (100, 80)},
            sample_matches=100,
        )
        idx_0_2 = bs.upper_triangle_index(0, 2, 3)
        self.assertGreater(payload["with_ml"][idx_0_2], 0)
        self.assertLess(payload["vs_ml"][idx_0_2], 0)

    def test_validate_snapshot_rejects_wrong_patch_and_bad_quantiles(self) -> None:
        hero_ids = list(range(1, 105))
        n = len(hero_ids)
        tri = n * (n - 1) // 2
        snap = {
            "schema_version": bs.SCHEMA_VERSION,
            "patch": "7.41",  # legacy patch must be rejected!
            "generated_at": 1798000000,
            "source": "opendota_api",
            "sample_matches": 1000,
            "hero_ids": hero_ids,
            "brackets": {
                "DIVINE": {
                    "sample_matches": 1000,
                    "heroes": {str(h): {"g": 100, "w": 50, "l": 0, "p": [200]*5, "q": 31} for h in hero_ids},
                    "with_ml": [0] * tri,
                    "vs_ml": [0] * tri,
                }
            },
            "builds": {
                f"{h}:1": {"m": 10, "wr": 500, "st": [], "it": [{"s": "blink", "b": 500, "p25": 11, "p50": 14, "p75": 17, "wr": 20, "c": True}], "lg": [], "nt": {}, "vs": []}
                for h in hero_ids
            },
        }
        with self.assertRaises(ValueError):
            bs.validate_snapshot(snap, "7.42a")

        snap["patch"] = "7.42a"
        size = bs.validate_snapshot(snap, "7.42a")
        self.assertGreater(size, 0)
        self.assertLess(size, bs.MAX_SNAPSHOT_BYTES)

        # Break quantile monotonicity
        snap["builds"]["1:1"]["it"][0]["p25"] = 19
        with self.assertRaises(ValueError):
            bs.validate_snapshot(snap, "7.42a")

    def test_team_position_classifier_assigns_all_5_unique_slots(self) -> None:
        team = [
            {"hero_id": 1, "lane_role": 1, "gold_per_min": 720},
            {"hero_id": 5, "lane_role": 1, "gold_per_min": 290},
            {"hero_id": 17, "lane_role": 2, "gold_per_min": 640},
            {"hero_id": 29, "lane_role": 3, "gold_per_min": 480},
            {"hero_id": 26, "lane_role": 3, "gold_per_min": 310},
        ]
        assigned = {r["hero_id"]: pos for r, pos in bs._classify_team_positions(team)}
        self.assertEqual(assigned, {1: 1, 17: 2, 29: 3, 26: 4, 5: 5})


if __name__ == "__main__":
    unittest.main()
