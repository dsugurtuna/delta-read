"""Plan reads without reference labels. Score with only the requested volumes."""

import math
from numbers import Integral

import numpy as np

from .sampling import partition_z_slabs, select_slabs


def summarize(a, b, *, spacing, slab_slices=8):
    """Aligned foreground probabilities in z,y,x order, spacing in mm."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or a.shape != b.shape or not a.size:
        raise ValueError("provide two nonempty 3D arrays on a common grid")
    if len(spacing) != 3 or not all(math.isfinite(x) and x > 0 for x in spacing):
        raise ValueError("spacing must contain three positive finite values")
    if not isinstance(slab_slices, Integral) or slab_slices <= 0:
        raise ValueError("slab_slices must be a positive integer")
    ml = math.prod(float(x) for x in spacing) / 1000
    spans = partition_z_slabs(a.shape[0], slab_slices)
    rows = []
    for lo, hi in spans:
        pa, pb = (np.asarray(x[lo:hi], dtype=np.float64) for x in (a, b))
        ent = 0.0
        for p in (pa, pb):
            if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise ValueError("invalid foreground probabilities")
            q = np.clip(p, 1e-6, 1 - 1e-6)
            ent -= 0.5 * float(np.mean(q * np.log(q) + (1 - q) * np.log1p(-q)))
        ma, mb = pa > 0.5, pb > 0.5
        rows.append((ma.sum() * ml, mb.sum() * ml, (ma != mb).sum() * ml, ent))
    return dict(zip(("a", "b", "sym", "ent"), np.asarray(rows).T)), spans


def plan(a, b, *, spacing, reads, seed, slab_slices=8, policy="delta_read"):
    """Return a JSON-safe internal plan for one case. Give only spans to the reader."""
    a, b = np.asarray(a), np.asarray(b)
    rec, spans = summarize(a, b, spacing=spacing, slab_slices=slab_slices)
    if not isinstance(reads, Integral) or not 1 <= reads <= len(spans):
        raise ValueError("reads must be between 1 and the slab count")
    if policy not in (
        "delta_read",
        "uniform",
        "entropy",
        "disagreement_pps",
        "disagreement_z",
        "systematic_z",
        "proportionator_z",
    ):
        raise ValueError("use a probability sampling policy")
    selected, pi = select_slabs(policy, rec, reads, np.random.default_rng(seed))
    return {
        "policy": policy,
        "seed": int(seed),
        "a_ml": float(rec["a"].sum()),
        "b_ml": float(rec["b"].sum()),
        "spacing_mm": list(map(float, spacing)),
        "n_slabs": len(spans),
        "n_reads": int(reads),
        "slabs": [
            {
                "z": [int(t) for t in spans[i]],
                "pi": float(pi[i]),
                "mid_ml": float((rec["a"][i] + rec["b"][i]) / 2),
                "max_ml": (spans[i][1] - spans[i][0])
                * int(a.shape[1])
                * int(a.shape[2])
                * math.prod(map(float, spacing))
                / 1000,
            }
            for i in selected
        ],
    }


def score(record, reference_ml):
    """Estimate error(A)^2 - error(B)^2 in mL². Key each reading by start slice."""
    slabs = record["slabs"]
    if not slabs or len(slabs) != record["n_reads"]:
        raise ValueError("incomplete plan")
    values = {str(k): float(v) for k, v in reference_ml.items()}
    keys = {str(s["z"][0]) for s in slabs}
    if (
        len(keys) != len(slabs)
        or keys != values.keys()
        or len(values) != len(reference_ml)
    ):
        raise ValueError("need exactly one reading per selected slab")
    terms = []
    for s in slabs:
        y = values[str(s["z"][0])]
        if not 0 <= y <= s["max_ml"] + 1e-8 or not 0 < s["pi"] <= 1:
            raise ValueError("invalid reading or inclusion probability")
        terms.append((y - s["mid_ml"]) / s["pi"])
    return 2 * (record["b_ml"] - record["a_ml"]) * math.fsum(terms)
