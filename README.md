# DeltaRead

**How big is the difference in squared volume error between two 3D segmentation models?** A reader can estimate it from selected axial slabs without reading every slice. DeltaRead prepares the intervals without ground-truth labels and scores the volumes returned for those intervals.

## Frozen pilot on AeroPath (9 test cases, 338 slabs, offline replayable)

In the frozen 15%-slab training pair ([`pilot/slabs.json`](pilot/slabs.json), SHA-256 `c778d058278b9ed6`), two cheap pilot predictors (`resunet_15` and `swin_15`) scored **0.7880 and 0.7456** mean Dice with airway volume RMSEs of **7.503 and 23.901 mL** (`G_true = −514.9364 mL²`). Across all 2,000 simulated draws at a 15% slab budget (`50` of `338` 8-slice slabs at `1.0 mm` spacing):

| Sampling policy | Contrast RMSE (mL²) | Bias (mL²) | Correct sign | Variance ratio |
|---|---:|---:|---:|---:|
| Uniform | 194.82 | +1.31 | 100.0% | 1.00x |
| Systematic z (Cavalieri) | 158.99 | −3.51 | 100.0% | 1.50x |
| Entropy PPS | 175.51 | −0.22 | 100.0% | 1.23x |
| DeltaRead (shuffled PPS) | 105.49 | −0.89 | 100.0% | 3.41x |
| Disagreement PPS | 98.23 | +0.26 | 100.0% | 3.93x |
| **Proportionator z (ordered PPS)** | **76.31** | +1.30 | **100.0%** | **6.52x** |
| **Disagreement z (ordered PPS, no entropy)** | **72.02** | +1.72 | **100.0%** | **7.32x** |
| Disagreement only (top-k) | 141.12 | +141.12 | 100.0% | — |

Across all **6 model pairs × 5 budgets (30 exploratory conditions on the same 9 scans and 4 models, not 30 independent validations)** in [`pilot/pairs.csv`](pilot/pairs.csv):

* **Why we tested an adversarial Cavalieri baseline:** Shuffling slab order before systematic sampling (`delta_read`) discards axial ordering, losing to plain Cavalieri (`systematic_z`) in **8 of 30** conditions (for example `swin_15` vs `swin_100` at 10%–30% and `resunet_100` vs `swin_100` at 30%). Preserving natural z-order with weighted PPS beat all unordered/uniform baselines: the primary gain comes from **disagreement-weighted PPS + preserving axial z-order** rather than the entropy term, with `proportionator_z` edging out pure `disagreement_z` in **21/30** conditions while `disagreement_z` wins in **9/30** (including the 15% main pair: `72.02` vs. `76.31 mL²`).
* **Close-pair discrimination:** On the hardest close pair (`resunet_15` vs `resunet_100`, `G_true = +13.4133 mL²`), 30%-budget agreement with this 9-scan panel's full-label sign improves from **77.0%** (`uniform`, RMSE `17.80 mL²`) and **81.8%** (`systematic_z`, `14.12 mL²`) to **87.8%** (`delta_read`, `11.50 mL²`) and **99.4%** (`proportionator_z`, `5.02 mL²`, `12.57x` variance reduction); this measures recovery of the panel's full-label ranking rather than population-level generalization.

> **Important caveats:** This is a retrospective simulation on fixed pre-computed predictions over nine test scans inspected during development. Budgets count annotated slabs, not radiologist reading hours; AeroPath airway reference labels were initialized by BronchiNet, manually corrected by a trained engineer under pulmonologist supervision, and verified by a pulmonologist. Reference masks informed the bounding-box crop used during training of the pilot predictors ([`archive/training/aeropath.py`](archive/training/aeropath.py)); this does not invalidate the sampling comparison on frozen predictions, but the training pipeline is not label-free end to end. Because the four networks differed in architecture, pretraining, optimization, and patch exposure (`7,200` / `17,280` vs. `2,160` patches), their metrics reflect cheap diagnostic predictors rather than an architectural benchmark. Full evidence: [`pilot/slabs.json`](pilot/slabs.json) · [`pilot/models.csv`](pilot/models.csv) · [`pilot/observed.csv`](pilot/observed.csv) · [`pilot/pairs.csv`](pilot/pairs.csv) · [`pilot/README.md`](pilot/README.md).

## Statistical lineage and design

Let $A$ and $B$ be full-scan predicted volumes, $Y$ the full additive reference volume, and $M = (A + B)/2$. Define the per-case MSE contrast as

```math
G=(A-Y)^2-(B-Y)^2=2(B-A)(Y-M).
```

Positive $G$ favours $B$. Notice that $Y^2$ cancels algebraically, leaving an additive functional across slabs. For sampled slabs $S$, reference slab volumes $Y_k$, midpoint volumes $M_k$, and strictly positive inclusion probabilities $\pi_k$:

```math
\widehat G=2(B-A)\sum_{k\in S}\frac{Y_k-M_k}{\pi_k}.
```

This is a design-based **Horvitz–Thompson difference estimator** (Horvitz & Thompson, 1952; Särndal model-assisted survey sampling): model disagreement and entropy shape $\pi_k$ without seeing $Y$, while unbiasedness rests solely on the randomization design (analogous to PROCOVA in clinical trials). Related work includes the stereological **proportionator** (Gardi, Nyengaard & Gundersen, 2008), low-budget model comparison (Sawade et al., 2012), Active Testing (Kossen et al., 2021), and Active Statistical Inference (Zrnic & Candès, 2024).

* **Why compare volume alongside Dice:** Soft-Dice optimization can introduce systematic volumetric bias under structural uncertainty (Bertels et al., *Medical Image Analysis* 67, 2021, 101833).
* **Assumptions:** Unbiasedness holds under fixed predictions, additive reference volumes, and consistent annotation between partial slabs and full scans. Single-case sparse estimates remain noisy; no per-case confidence intervals or clinical equivalence claims are made.

## Reproduce every number locally (no GPU needed)

Python 3.10+ and NumPy are enough to verify the core package, unit tests, and the full 6-pair frozen benchmark in seconds:

```bash
python -m pip install .
python -m delta_read
python -m delta_read --replay pilot/slabs.json --write-csvs pilot
python -m unittest discover -s tests -v
python -m unittest discover -s archive/rider -v
```

## Use your own maps

```python
import numpy as np
from delta_read import plan, score

rng = np.random.default_rng(42)
a = rng.random((96, 32, 32))
b = a**1.2
# Use policy="proportionator_z" when adjacent axial slices correlate smoothly.
p = plan(a, b, spacing=(1.0, 0.8, 0.8), reads=4, seed=9, policy="proportionator_z")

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

Zenodo archive (v0.2.0): https://doi.org/10.5281/zenodo.25154446

Research software for method development. Code is distributed under the [MIT License](LICENSE); datasets retain their original licences.
