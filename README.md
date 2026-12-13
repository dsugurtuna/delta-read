# DeltaRead

**How big is the difference in squared volume error between two 3D segmentation models?** A reader can estimate it from selected axial slabs without reading every slice. DeltaRead prepares the intervals without ground-truth labels and scores the volumes returned for those intervals.

## Retrospective pilot on AeroPath (9 test cases, simulated reads)

Two cheap pilot predictors trained with 15% slab supervision had nearly identical Dice scores (**0.7479 and 0.7489**), yet their full airway volume RMSEs were 15.245 and 22.345 mL. The full-reference MSE contrast between them was −266.8763 mL².

Across 2,000 simulated draws on those nine held-out AeroPath scans, each policy received a budget of 50 of 338 axial slabs (`1.0 mm` spacing, 8-slice slabs):

| Sampling policy | Contrast RMSE (mL²) | Bias (mL²) | Correct sign |
|---|---:|---:|---:|
| Uniform | 118.59 | +1.34 | 99.7% |
| Entropy | 92.70 | +2.49 | 99.9% |
| DeltaRead | **70.60** | +2.66 | 100.0% |

At that 15% budget, empirical contrast RMSE dropped 40.5% vs. uniform random sampling (2.82x variance reduction) and 23.8% vs. entropy PPS. A deterministic top-disagreement policy always recovered the sign while suffering +111.36 mL² bias from unadjusted selection.

> **Important caveats:** This was a retrospective simulation on fixed pre-computed predictions over nine test cases reused during development. Budgets count annotated slabs, not radiologist reading hours; AeroPath airway reference labels were initialized with BronchiNet and manually corrected by a pulmonologist. Because the two pilot models differed in architecture, pretraining, optimization, and patch exposure (17,280 vs. 2,160 patches), their volume difference is not an architectural benchmark. Full [model metrics](pilot/models.csv), [all five budgets](pilot/observed.csv), and [protocol notes](pilot/README.md) describe those limits.

## Statistical lineage and design

Let $A$ and $B$ be full-scan predicted volumes, $Y$ the full additive reference volume, and $M = (A + B)/2$. Define the per-case MSE contrast as

```math
G=(A-Y)^2-(B-Y)^2=2(B-A)(Y-M).
```

Positive $G$ favours $B$. Notice that $Y^2$ cancels algebraically, leaving an additive functional across slabs. For sampled slabs $S$, reference slab volumes $Y_k$, midpoint volumes $M_k$, and strictly positive inclusion probabilities $\pi_k$:

```math
\widehat G=2(B-A)\sum_{k\in S}\frac{Y_k-M_k}{\pi_k}.
```

This is a design-based **Horvitz–Thompson difference estimator** (Horvitz & Thompson, 1952; Särndal model-assisted survey sampling): model disagreement and entropy shape $\pi_k$ without seeing $Y$, while unbiasedness rests solely on the randomization design (analogous to PROCOVA in clinical trials). Related literature includes the stereological **proportionator** (Gardi, Nyengaard & Gundersen, 2008), low-budget model comparison (Sawade et al., 2012), Active Testing (Kossen et al., 2021), and Active Statistical Inference (Zrnic & Candès, 2024).

* **Why randomized vs. z-ordered sampling:** `delta_read` uses Hartley–Rao systematic PPS on a random slab order (`systematic_randomized_pps`), whereas stereology often preserves anatomical z-order (Cavalieri systematic sampling). Both z-ordered baselines (`systematic_z` and `proportionator_z`) are built into `delta_read.sampling` so any frozen slab table can test whether spatial autocorrelation favours z-ordered Cavalieri sampling over disagreement-weighted PPS.
* **Why compare volume error alongside Dice:** Soft-Dice training can introduce systematic volumetric bias under structural or boundary uncertainty (Bertels et al., *Medical Image Analysis* 67, 2021, 101833).
* **Assumptions:** Unbiasedness holds under fixed predictions, additive reference volumes, and consistent annotation between partial slabs and full scans. Single-case sparse estimates remain noisy; no per-case confidence intervals or clinical equivalence claims are made.

## Run it locally

Python 3.10+ and NumPy are enough for the core package and tests.

```bash
python -m pip install .
python -m delta_read
python -m unittest discover -s tests
python -m unittest discover -s archive/rider
```

The CLI also replays a saved single-pair `records.json` or multi-pair `slabs.json` offline in seconds:

```bash
python -m delta_read --replay path/to/slabs.json --write-csvs pilot
```

## Use your own maps

```python
import numpy as np
from delta_read import plan, score

rng = np.random.default_rng(42)
a = rng.random((96, 32, 32))
b = a**1.2
p = plan(a, b, spacing=(1.0, 0.8, 0.8), reads=4, seed=9)

intervals = [s["z"] for s in p["slabs"]]
readings = {lo: ml for (lo, hi), ml in zip(intervals, [2.2, 2.5, 2.0, 2.4])}
print(score(p, readings))
```

Arrays and spacing follow `z, y, x` order. Use independent seeds across patients and average contrasts with equal patient weight. Keep the internal plan separate from the annotator because it stores both model volumes and inclusion probabilities.

## Archive and negative results

Non-core development scripts and negative or withdrawn experiments live under [archive/](archive/README.md):

* [Model training scripts (`archive/training/`)](archive/training/aeropath.py): GPU training code for the cheap pilot predictors; a negative longitudinal loss ablation (`2.847` vs `1.624 mL`) was halted.
* [RIDER CT pairing audit (`archive/rider/`)](archive/rider/README.md): Shows why naive "two largest series" pairing mixes dates, releases, and reconstruction kernels across 32 subjects. Historical RIDER repeatability figures were withdrawn.

## References

* [AeroPath paper](https://pubmed.ncbi.nlm.nih.gov/39356679/) and [dataset](https://huggingface.co/datasets/andreped/AeroPath).
* Tang et al., [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://doi.org/10.1109/CVPR52688.2022.02007).
* Bertels et al., *Theoretical analysis and experimental validation of volume bias of soft Dice optimized segmentation maps in the context of inherent uncertainty*, Medical Image Analysis, 67 (2021), 101833.
* Horvitz and Thompson, [A generalization of sampling without replacement from a finite universe](https://doi.org/10.1080/01621459.1952.10483446).
* Zhao et al., [RIDER Lung CT v3](https://doi.org/10.7937/k9/tcia.2015.u1x8a5nr).

Research software for method development. Code is distributed under the [MIT License](LICENSE); datasets retain their original licences.
