import csv
import json
import unittest
from pathlib import Path

import numpy as np

from delta_read import plan, score, summarize
from delta_read.sampling import (
    compute_pps_inclusion_probs,
    estimate_patient_gain,
    monte_carlo_benchmark,
    partition_z_slabs,
    select_slabs,
    systematic_randomized_pps,
)


class TestReader(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.a = rng.random((38, 10, 11))
        self.b = rng.random(self.a.shape) ** 2
        self.ref = rng.random(self.a.shape) > 0.6
        self.sp = (1.4, 0.65, 0.8)
        self.ml = np.prod(self.sp) / 1000
        self.kw = {"spacing": self.sp, "reads": 2, "seed": 46}
        self.rec, self.spans = summarize(self.a, self.b, spacing=self.sp)
        self.rec["y"] = np.array(
            [self.ref[lo:hi].sum() * self.ml for lo, hi in self.spans]
        )

    def label(self, p):
        return {
            s["z"][0]: self.ref[s["z"][0] : s["z"][1]].sum() * self.ml
            for s in p["slabs"]
        }

    def test_full_read_exact(self):
        p = plan(self.a, self.b, spacing=self.sp, reads=len(self.spans), seed=0)
        self.assertAlmostEqual(
            score(p, self.label(p)),
            ((self.a > 0.5).sum() * self.ml - self.ref.sum() * self.ml) ** 2
            - ((self.b > 0.5).sum() * self.ml - self.ref.sum() * self.ml) ** 2,
        )

    def test_json_roundtrip_and_swap(self):
        p = json.loads(json.dumps(plan(self.a, self.b, **self.kw)))
        q = plan(self.b, self.a, **self.kw)
        self.assertEqual([s["z"] for s in p["slabs"]], [s["z"] for s in q["slabs"]])
        self.assertAlmostEqual(score(p, self.label(p)), -score(q, self.label(q)))
        self.assertAlmostEqual(
            score(p, json.loads(json.dumps(self.label(p)))), score(p, self.label(p))
        )

    def test_matches_replay_estimator(self):
        p = plan(self.a, self.b, **self.kw)
        sel, pi = select_slabs("delta_read", self.rec, 2, np.random.default_rng(46))
        self.assertAlmostEqual(
            score(p, self.label(p)), estimate_patient_gain(self.rec, sel, pi)
        )

    def test_no_extra_or_missing_labels(self):
        p = plan(self.a, self.b, **self.kw)
        obs = self.label(p)
        for bad in (
            {},
            {**obs, 999: 1},
            {**obs, next(iter(obs)): float("nan")},
            {**obs, next(iter(obs)): 99},
        ):
            with self.assertRaises(ValueError):
                score(p, bad)

    def test_pps_marginals(self):
        rng = np.random.default_rng(12345)
        p = compute_pps_inclusion_probs(
            np.array([10, 5, 3, 2, 1, 1, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1]), 4, 0.2
        )
        self.assertAlmostEqual(p.sum(), 4)
        self.assertGreater(p.min(), 0)
        count = np.zeros_like(p)
        for _ in range(12000):
            sel = systematic_randomized_pps(p, rng)
            self.assertEqual(len(set(sel)), 4)
            count[sel] += 1
        self.assertLess(np.max(np.abs(p - count / 12000)), 0.02)

    def test_known_one_draw_expectation(self):
        r = self.rec
        _, p = select_slabs("delta_read", r, 1, np.random.default_rng(1))
        est = sum(
            p[i] * estimate_patient_gain(r, np.array([i]), p) for i in range(len(p))
        )
        truth = (r["a"].sum() - r["y"].sum()) ** 2 - (r["b"].sum() - r["y"].sum()) ** 2
        self.assertAlmostEqual(est, truth)

    def test_same_predictions(self):
        p = plan(self.a, self.a, **self.kw)
        self.assertEqual(score(p, self.label(p)), 0)
        p = compute_pps_inclusion_probs(np.zeros(10), 3, 0.2)
        np.testing.assert_allclose(p, 0.3)

    def test_budget_and_grids(self):
        for a, b in (
            (self.a, self.b[1:]),
            (self.a, self.b + 1),
            (self.a[0], self.b[0]),
        ):
            with self.assertRaises(ValueError):
                plan(a, b, **self.kw)
        with self.assertRaises(ValueError):
            plan(self.a, self.b, **{**self.kw, "reads": 0})
        with self.assertRaises(ValueError):
            plan(self.a, self.b, **self.kw, policy="disagreement_only")
        for n in range(1, 90):
            self.assertEqual(
                [j for lo, hi in partition_z_slabs(n) for j in range(lo, hi)],
                list(range(n)),
            )

    def test_replay_is_deterministic(self):
        x = monte_carlo_benchmark([self.rec], (0.5,), 50)
        self.assertEqual(x, monte_carlo_benchmark([self.rec], (0.5,), 50))
        self.assertIsNone(x["by_budget"]["50%"]["disagreement_only"]["vrf_vs_uniform"])

    def test_archived_variance_ratios(self):
        with (
            Path(__file__).resolve().parents[1] / "pilot" / "observed.csv"
        ).open() as f:
            rows = list(csv.DictReader(f))
        variances = {}
        for row in rows:
            key = row["budget_pct"]
            var = float(row["rmse_ml2"]) ** 2 - float(row["bias_ml2"]) ** 2
            if row["policy"] == "uniform":
                variances[key] = var
            if row["vrf_vs_uniform"]:
                self.assertAlmostEqual(
                    variances[key] / var, float(row["vrf_vs_uniform"]), delta=0.0051
                )

    def test_extra_baseline_does_not_change_draws(self):
        x = monte_carlo_benchmark([self.rec], (0.15, 0.5), 30)
        y = monte_carlo_benchmark(
            [self.rec],
            (0.15, 0.5),
            30,
            include_disagreement_pps=True,
            include_systematic_z=True,
            include_proportionator_z=True,
        )
        for table in y["by_budget"].values():
            for extra in ("disagreement_pps", "systematic_z", "proportionator_z"):
                self.assertIn(extra, table)
                del table[extra]
        self.assertEqual(x, y)

    def test_ordered_z_baselines_unbiased(self):
        r = self.rec
        truth = (r["a"].sum() - r["y"].sum()) ** 2 - (r["b"].sum() - r["y"].sum()) ** 2
        for pol in ("systematic_z", "proportionator_z"):
            rng = np.random.default_rng(77)
            counts = np.zeros(r["y"].size)
            pi_ref = None
            for _ in range(4000):
                sel, pi = select_slabs(pol, r, 2, rng)
                pi_ref = pi
                self.assertEqual(len(set(sel)), 2)
                counts[sel] += 1
            np.testing.assert_allclose(pi_ref.sum(), 2.0)
            self.assertLess(np.max(np.abs(pi_ref - counts / 4000)), 0.03)
            _, pi1 = select_slabs(pol, r, 1, np.random.default_rng(9))
            est = sum(
                pi1[i] * estimate_patient_gain(r, np.array([i]), pi1)
                for i in range(len(pi1))
            )
            self.assertAlmostEqual(est, truth)

    def test_multipair_replay_and_csv_export(self):
        from tempfile import TemporaryDirectory
        from delta_read.__main__ import replay_file

        rec_list = [{k: v.tolist() for k, v in self.rec.items()}]
        payload = {
            "models": {
                "resunet_15": {
                    "dice": 0.75,
                    "distal_recall": 0.21,
                    "vol_rmse_ml": 15.2,
                    "ratio_rmse_ml_per_l": 3.0,
                }
            },
            "pairs": {
                "resunet_15__vs__swin_15": rec_list,
                "resunet_100__vs__swin_100": rec_list,
            },
        }
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "slabs.json"
            out_dir = Path(tmp) / "csvs"
            p.write_text(json.dumps(payload), encoding="utf-8")
            res = replay_file(p, write_csvs=out_dir)
            self.assertIn("resunet_15__vs__swin_15", res["pairs"])
            self.assertTrue((out_dir / "models.csv").is_file())
            self.assertTrue((out_dir / "observed.csv").is_file())
            self.assertTrue((out_dir / "pairs.csv").is_file())

    def test_no_correction_for_deterministic_topk(self):
        selected, pi = select_slabs(
            "disagreement_only", self.rec, 2, np.random.default_rng(1)
        )
        with self.assertRaises(ValueError):
            estimate_patient_gain(self.rec, selected, pi)
