"""RIDER Lung CT v3. Separate scan repeats from reconstructions before inference."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from math import isfinite
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


@dataclass(frozen=True)
class Series:
    patient: str
    study_uid: str
    series_uid: str
    release: str
    series_number: str
    images: str
    kernel: str
    thickness_mm: str
    acq_date: str
    acq_time: str
    acq_number: str
    spacing_mm: str
    diameter_mm: str
    first_position_mm: str

    @property
    def time(self):
        if not (self.acq_date and self.acq_time):
            return None
        return datetime.strptime(self.acq_date + self.acq_time, "%Y%m%d%H%M%S")

    @property
    def geometry(self):
        # Both in-plane PixelSpacing entries agree in every reviewed header.
        return (
            self.images,
            self.thickness_mm,
            self.spacing_mm,
            self.diameter_mm,
            self.first_position_mm,
        )


def check_inventory(rows, release=None):
    """Count possible unordered top-two sets, independently of API row order."""
    scans = defaultdict(list)
    for r in rows:
        if (not release or r["release"] == release) and int(r["images"]) >= 120:
            scans[r["patient"]].append(r)
    choices = {}
    cross_date = []
    for patient, items in sorted(scans.items()):
        if len(items) < 2:
            continue
        counts = sorted((int(r["images"]) for r in items), reverse=True)[:2]
        pairs = [
            (a, b)
            for a, b in combinations(items, 2)
            if sorted([int(a["images"]), int(b["images"])], reverse=True) == counts
        ]
        if all(a["study_date"] != b["study_date"] for a, b in pairs):
            cross_date.append(patient)
        choices[patient] = len(pairs)
    return {
        "eligible_patients": len(choices),
        "ambiguous_top_two": sum(n > 1 for n in choices.values()),
        "always_cross_date": cross_date,
        "possible_pairs": choices,
    }


def status(a, b):
    """Classify observed slots. An admission here is only a metadata screen."""
    if a.patient != b.patient or a.series_uid == b.series_uid:
        return "invalid_identity"
    if a.release != b.release:
        if a.kernel == b.kernel and a.geometry == b.geometry:
            return "possible_reissue_check_pixels"
        return "mixed_release"
    if a.time is None or b.time is None:
        return "missing_time"
    if a.acq_date != b.acq_date:
        return "different_recorded_dates"
    if a.thickness_mm != b.thickness_mm or not a.thickness_mm:
        return "thickness_mismatch"
    if {a.kernel, b.kernel} - {"LUNG", "STANDARD"}:
        return "unknown_kernel"
    if a.time == b.time:
        if a.kernel == b.kernel or a.study_uid != b.study_uid:
            return "ambiguous_acquisition"
        return (
            "kernel_candidate"
            if a.geometry == b.geometry and all(a.geometry)
            else "geometry_mismatch"
        )
    if a.kernel != b.kernel:
        return "both_time_and_kernel_changed"
    if abs((b.time - a.time).total_seconds()) > 900:
        return "outside_time_window"
    return "repeat_candidate" if a.time < b.time else "repeat_candidate_reversed"


def make_pairs(headers):
    """Require two timed acquisitions and one series per kernel in this 1.25 mm pilot."""
    by_patient = defaultdict(list)
    seen = set()
    for item in headers:
        if item.series_uid in seen:
            raise ValueError("Duplicate SeriesInstanceUID in input")
        seen.add(item.series_uid)
        if item.release == "2024" and item.thickness_mm == "1.25":
            by_patient[item.patient].append(item)
    accepted, excluded = [], {}
    for patient, scans in sorted(by_patient.items()):
        timepoints = {s.time for s in scans}
        if None in timepoints or len(timepoints) != 2 or len(scans) != 4:
            excluded[patient] = "expected two timed acquisitions with two kernels each"
            continue
        t0, t1 = sorted(timepoints)
        groups = {(s.time, s.kernel): s for s in scans}
        if any((t, k) not in groups for t in (t0, t1) for k in ("STANDARD", "LUNG")):
            excluded[patient] = "missing or ambiguous reconstruction"
            continue
        s0, l0, s1, l1 = [groups[t, k] for t in (t0, t1) for k in ("STANDARD", "LUNG")]
        if any(status(a, b) != "repeat_candidate" for a, b in [(s0, s1), (l0, l1)]):
            excluded[patient] = "no same-day repeat within the time window"
            continue
        for label, a, b in [
            ("repeat_standard", s0, s1),
            ("repeat_lung", l0, l1),
            ("kernel_first", s0, l0),
            ("kernel_second", s1, l1),
        ]:
            reason = status(a, b)
            if reason not in {"repeat_candidate", "kernel_candidate"}:
                excluded[patient + "/" + label] = reason
                continue
            accepted.append(
                {
                    "patient": patient,
                    "comparison": label,
                    "from_uid": a.series_uid,
                    "to_uid": b.series_uid,
                    "elapsed_s": int((b.time - a.time).total_seconds()),
                    "spacing_change": a.spacing_mm != b.spacing_mm,
                }
            )
    return accepted, excluded


def measure(pairs, volumes):
    """Calculate within-person contrasts for one frozen pipeline, in mL."""
    out = defaultdict(dict)
    for row in pairs:
        a, b = [float(volumes[row[key]]) for key in ("from_uid", "to_uid")]
        if any(v < 0 or not isfinite(v) for v in (a, b)):
            raise ValueError("Volumes must be finite and nonnegative")
        out[row["patient"]][row["comparison"]] = b - a
    for values in out.values():
        if "kernel_first" in values and "kernel_second" in values:
            values["interaction"] = values["kernel_second"] - values["kernel_first"]
    return dict(out)


def report():
    inv = read(DATA / "inventory.csv")
    headers = [Series(**r) for r in read(DATA / "headers.csv")]
    index = {s.series_uid: s for s in headers}
    selected = defaultdict(dict)
    for x in read(DATA / "selection.csv"):
        s = index[x["series_uid"]]
        if x["patient"] != s.patient or x["slot"] in selected[s.patient]:
            raise ValueError("Unexpected patient or duplicate slot")
        selected[s.patient][x["slot"]] = s
    pairs, excluded = make_pairs(headers)
    return {
        "full_digest": check_inventory(inv),
        "release_2024_only": check_inventory(inv, "2024"),
        "selection_replay_not_historical_cache": {
            pid: status(v["0"], v["1"]) for pid, v in selected.items()
        },
        "candidates": pairs,
        "withheld": excluded,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--volumes",
        type=Path,
        help="Optional JSON mapping full SeriesInstanceUID to mL for one model",
    )
    args = ap.parse_args()
    doc = report()
    if args.volumes:
        doc["changes_ml"] = measure(
            doc["candidates"], json.loads(args.volumes.read_text())
        )
    print(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
