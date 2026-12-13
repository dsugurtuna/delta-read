# DeltaRead

**How big is the difference in volume error between two 3D segmentation models?** A reader can estimate it from selected axial slabs. DeltaRead prepares the intervals without labels and scores the volumes returned for those intervals.

## A partial read on AeroPath

Two models trained with sparse supervision had mean Dice scores of **0.7479 and 0.7489**. Yet their total airway volume RMSEs were 15.245 and 22.345 mL. The full reference contrast, defined as mean squared error of A minus mean squared error of B, was −266.8763 mL².

For 2,000 simulated reads on the same nine scans, each policy got a budget of 50 of 338 slabs. The table measures how accurately those readings estimated the size of the full reference contrast.

| Sampling policy | Contrast RMSE (mL²) | Bias (mL²) | Correct sign |
|---|---:|---:|---:|
| Uniform | 118.59 | +1.34 | 99.7% |
| Entropy | 92.70 | +2.49 | 99.9% |
| DeltaRead | **70.60** | +2.66 | 100% |

At that budget the empirical RMSE fell 40.5% relative to uniform sampling and 23.8% relative to entropy. All three methods almost always recovered the sign. The improvement was in estimating the magnitude. A deterministic top-disagreement policy got the sign right every time while its bias was +111.36 mL².

This was a retrospective pilot on fixed predictions. The panel was reused during development. We did not measure reading time or run a prospective reader study. [All five budgets](pilot/observed.csv) · [Model metrics](pilot/models.csv) · [Protocol and limitations](pilot/README.md)

## Run it locally

Python 3.10 or newer and NumPy are enough for the core.

```bash
python -m pip install .
python -m delta_read
python -m unittest discover -s tests
python -m unittest discover -s rider
```

The demo uses a synthetic 3D tube and prints both the partial estimate and the full reference contrast. No data downloads are needed.

## Use your own maps

```python
import numpy as np
from delta_read import plan, score

# Replace these two synthetic arrays with aligned foreground probabilities.
rng = np.random.default_rng(42)
a = rng.random((96, 32, 32))
b = a**1.2
p = plan(a, b, spacing=(1.0, 0.8, 0.8), reads=4, seed=9)

# Show only these half-open z intervals and the CT to the reader.
intervals = [s["z"] for s in p["slabs"]]
print(intervals)

# Replace the illustrative numbers with measured slab volumes in mL.
readings = {lo: ml for (lo, hi), ml in zip(intervals, [2.2, 2.5, 2.0, 2.4])}
print(score(p, readings))
```

Arrays and spacing follow z, y, x order. Check registration, orientation and physical extent first. The package checks shape and probability range. It uses a strict threshold above 0.5. The last short slab can be joined to its neighbour. Use independent seeds across patients and average their contrasts with equal patient weight. Keep the internal plan separate from the reader because it contains both model volumes and sampling probabilities.

## Method

Let A and B be predicted volumes, Y the full reference and M the mean of the two predictions. Define the per-case gain as

```math
G=(A-Y)^2-(B-Y)^2=2(B-A)(Y-M).
```

A positive value favours B. The quadratic reference term cancels. For selected slabs S, reference volumes Yₖ, midpoint predictions Mₖ and inclusion probabilities πₖ, compute

```math
\widehat G=2(B-A)\sum_{k\in S}\frac{Y_k-M_k}{\pi_k}.
```

For fixed predictions and a fixed additive reference, the sampling expectation equals G. This assumes each selected slab is read consistently with the full reference. Context effects or biased annotation can break that assumption. A single sparse estimate can be noisy. The library makes no individual confidence-interval or clinical equivalence claim.

The score combines normalized mask disagreement and half the normalized predictive entropy. It mixes in 20% uniform sampling mass, caps probabilities at one and redistributes the balance. Randomized-order systematic sampling keeps the read count fixed. With a fixed budget per person a patient-wide multiplier cancels. The contribution is a within-scan selection and scoring workflow using established probability sampling and difference estimation.

## Pairing input scans

A volume-change experiment requires correctly paired series. [The RIDER example](rider/README.md) shows why choosing the two largest CT series can mix dates, kernels and release years. It includes a 32-subject inventory and a five-subject header review. Run `python rider/rider_pairs.py` to generate candidate pairs by full series UID. No RIDER values enter the AeroPath result.

## Data and methods

* [AeroPath paper](https://pubmed.ncbi.nlm.nih.gov/39356679/) and [dataset](https://huggingface.co/datasets/andreped/AeroPath).
* Tang et al., [Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis](https://doi.org/10.1109/CVPR52688.2022.02007).
* Horvitz and Thompson, [A generalization of sampling without replacement from a finite universe](https://doi.org/10.1080/01621459.1952.10483446).
* Zhao et al., [RIDER Lung CT v3](https://doi.org/10.7937/k9/tcia.2015.u1x8a5nr). See the [CC BY 4.0 metadata attribution](rider/README.md).

Research software for method development. No images, trained weights or patient-level predictions are included.

Code is distributed under the [MIT License](LICENSE). The data retain their original licences.
