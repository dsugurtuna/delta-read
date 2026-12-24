"""The numbers in the README come from the tables in pilot/."""

import csv
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
SLABS = json.loads((REPO / "pilot" / "slabs.json").read_text(encoding="utf-8"))


def table(name):
    with open(REPO / "pilot" / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestReadme(unittest.TestCase):
    def says(self, text):
        self.assertIn(text, README)

    def test_the_four_networks(self):
        rows = {r["model"]: r for r in table("models.csv")}
        for name, start in (("resunet", "| ResUNet | scratch"), ("swin", "| Swin UNETR | self supervised weights")):
            for share in ("15", "100"):
                r = rows[f"{name}_{share}"]
                self.says(
                    f"{start} | {share}% | {float(r['dice']):.3f} | {float(r['volume_rmse_ml']):.1f} mL "
                    f"| {float(r['distal_recall']):.0%} |"
                )
        minutes = sum(m["seconds"] for m in SLABS["models"].values()) / 60
        self.says(f"about {minutes:.0f} minutes on one GPU")

    def test_every_way_of_picking(self):
        for r in table("observed.csv"):
            if r["budget_pct"] != "15":
                continue
            bias = f"{float(r['bias_ml2']):+.2f}".replace("-", "−")
            fair = f"{float(r['vrf_vs_uniform']):.2f}x" if r["vrf_vs_uniform"] else "not fair"
            line = next(x for x in README.splitlines() if f"| `{r['policy']}` |" in x).replace("*", "")
            self.assertTrue(line.endswith(f"| {float(r['rmse_ml2']):.2f} | {bias} | {fair} |"), line)
            self.assertEqual(float(r["sign_pct"]), 100)  # the main pair is an easy call

    def test_all_thirty_settings(self):
        error, right = {}, {}
        for r in table("pairs.csv"):
            error[r["pair"], r["budget_pct"], r["policy"]] = float(r["rmse_ml2"])
            right[r["pair"], r["budget_pct"], r["policy"]] = r["sign_pct"]
        settings = {key[:2] for key in error}
        self.assertEqual(len(settings), 30)

        def wins(one, other):
            return sum(error[s + (one,)] < error[s + (other,)] for s in settings)

        self.assertEqual(wins("proportionator_z", "uniform"), 30)
        self.assertEqual(wins("proportionator_z", "systematic_z"), 30)
        self.says(f"It lost to plain even spacing in {wins('systematic_z', 'delta_read')} of the 30 settings")
        self.says(
            f"won {wins('proportionator_z', 'disagreement_z')} of the 30 settings with it "
            f"and {wins('disagreement_z', 'proportionator_z')} without it"
        )
        closest = ("resunet_15__vs__resunet_100", "30")
        self.says(
            f"random picking names it {right[closest + ('uniform',)]}% of the time "
            f"and the ordered method {right[closest + ('proportionator_z',)]}%"
        )


if __name__ == "__main__":
    unittest.main()
