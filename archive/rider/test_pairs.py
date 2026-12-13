import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from check_cache import verify
from rider_pairs import DATA, Series, make_pairs, measure, read, report, status

headers = [Series(**r) for r in read(DATA / "headers.csv")]
by_uid = {h.series_uid: h for h in headers}
pairs, withheld = make_pairs(headers)


class TestPilot(unittest.TestCase):
    def test_digest(self):
        d = report()
        self.assertEqual(561, len(read(DATA / "inventory.csv")))
        for flag, n in [("full_digest", 15), ("release_2024_only", 8)]:
            self.assertEqual(d[flag]["eligible_patients"], 32)
            self.assertEqual(d[flag]["ambiguous_top_two"], n)
            self.assertEqual(len(d[flag]["always_cross_date"]), 3)
        self.assertEqual(d, json.loads((DATA.parent / "replay.json").read_text()))

    def test_sources(self):
        inv = {r["series_uid"]: r for r in read(DATA / "inventory.csv")}
        self.assertEqual(len(by_uid), 25)
        for h in headers:
            r = inv[h.series_uid]
            self.assertEqual(
                (r["patient"], r["release"], r["images"]),
                (h.patient, h.release, h.images),
            )
            if h.time:
                self.assertEqual(h.time.date().isoformat(), r["study_date"])
        for pid in {s.patient for s in headers}:
            original = [int(r["images"]) for r in inv.values() if r["patient"] == pid]
            chosen = [
                int(by_uid[r["series_uid"]].images)
                for r in read(DATA / "selection.csv")
                if r["patient"] == pid
            ]
            self.assertEqual(chosen, sorted(original, reverse=True)[:2])

    def test_order(self):
        self.assertEqual(make_pairs(reversed(headers)), (pairs, withheld))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(sum(p["comparison"].startswith("kernel") for p in pairs), 4)
        self.assertEqual({p["elapsed_s"] for p in pairs}, {0, 348, 396, 500, 774})

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            make_pairs(headers + [headers[0]])
        s = by_uid[pairs[0]["from_uid"]]
        self.assertEqual(status(s, s), "invalid_identity")
        self.assertEqual(
            status(s, replace(s, series_uid="x", acq_time="")), "missing_time"
        )
        self.assertFalse(any(p["patient"].endswith("4940") for p in pairs))
        self.assertEqual(sum(x == "geometry_mismatch" for x in withheld.values()), 4)

    def test_contrasts(self):
        # Synthetic numbers verify that repeat and kernel contrasts commute.
        v = {
            s.series_uid: (3 if s.time and s.time.minute % 2 else 2)
            + (10 if s.kernel == "LUNG" else 0)
            for s in headers
        }
        result = measure(pairs, v)
        self.assertEqual(result["RIDER-1286684383"]["kernel_first"], 10)
        self.assertEqual(result["RIDER-1344011628"]["interaction"], 0)
        self.assertNotIn("interaction", result["RIDER-1332496276"])
        v[pairs[0]["from_uid"]] = float("nan")
        with self.assertRaises(ValueError):
            measure(pairs, v)

    def test_cache(self):
        slots = {
            r["patient"] + "_" + r["slot"]: r["series_uid"]
            for r in read(DATA / "selection.csv")
        }

        class FakeReader:
            @staticmethod
            def GetGDCMSeriesIDs(folder):
                return [slots[Path(folder).name]]

            @staticmethod
            def GetGDCMSeriesFileNames(folder, uid):
                return list(range(int(by_uid[uid].images)))

        with TemporaryDirectory() as t:
            for name in slots:
                (Path(t) / name).mkdir()
            self.assertEqual(5, len(verify(t, FakeReader)))
            slots["RIDER-1286684383_0"] = next(
                s.series_uid for s in headers if s.series_uid.endswith("95945333")
            )
            self.assertFalse(verify(t, FakeReader)["RIDER-1286684383"][0][2])
            slots["RIDER-1286684383_0"] = "unknown"
            with self.assertRaises(ValueError):
                verify(t, FakeReader)
