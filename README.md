# DeltaRead

[![Tests](https://github.com/dsugurtuna/delta-read/actions/workflows/tests.yml/badge.svg)](https://github.com/dsugurtuna/delta-read/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25154446.svg)](https://doi.org/10.5281/zenodo.25154446)

Two AI models measure the airways on the same CT scan and give two different volumes. Which one is closer to the truth? To find out, a person has to draw the airways by hand on hundreds of slices.

DeltaRead asks for only a few pieces of each scan. A piece where the two models disagree is more likely to be picked. The picks stay spread from top to bottom. The maths then corrects for the uneven odds, so neither model gets an unfair push.

![Which pieces are picked on one scan, and the error for three ways of picking](figures/which_pieces.png)

## In short

- **With 15% of the pieces drawn, the error of the comparison fell from 195 to 76 mL² against random picking.** That is 6.5 times less variance.
- It beat random picking and even spacing in all 30 settings I tried: six pairs of models, five budgets. All 30 share the same nine scans, so they are not 30 separate proofs.
- I trained the four 3D networks it compares, so the mistakes it has to find are real ones.
- It is a simulation. The nine scans were already drawn in full, which let me check every answer. I had seen them while building the method, and nobody has timed a real reader yet.

## The four networks

I trained them to find airways on [AeroPath](https://huggingface.co/datasets/andreped/AeroPath), a public set of 27 chest CT scans. 18 scans were for training and 9 for testing.

| Network | Starts from | Labels it saw | Dice | Volume error | Thin airways found |
| --- | --- | ---: | ---: | ---: | ---: |
| ResUNet | scratch | 15% | 0.788 | 7.5 mL | 20% |
| ResUNet | scratch | 100% | 0.844 | 6.5 mL | 22% |
| Swin UNETR | self supervised weights | 15% | 0.746 | 23.9 mL | 41% |
| Swin UNETR | self supervised weights | 100% | 0.791 | 15.9 mL | 38% |

The ResUNet has 1.2 million parameters and the Swin UNETR has 62 million. Training all four took about 14 minutes on one GPU.

They are test subjects, not a contest. They differ in size, in starting point and in how many patches they saw. Still, one score does not tell the whole story. On these nine scans the Swin networks found nearly twice as many thin airways, and their volume was off by more than twice as much.

The training code is in [`archive/training/aeropath.py`](archive/training/aeropath.py).

## How it works

Take one scan. Model A says the volume is $A$, model B says $B$, and the truth is $Y$. The question is whose squared error is smaller:

```math
G=(A-Y)^2-(B-Y)^2=2(B-A)(Y-M), \qquad M=\frac{A+B}{2}
```

If $G$ is positive, B is closer. $Y^2$ cancels out, so $G$ is a plain sum over the pieces of the scan. That is why a few pieces are enough to estimate it. If piece $k$ had probability $\pi_k$ of being picked, then

```math
\widehat G=2(B-A)\sum_{k\in S}\frac{Y_k-M_k}{\pi_k}
```

is right on average, whatever the models did. The models only decide where to look. They never decide the answer.

This is the Horvitz Thompson estimator from survey sampling, applied to a difference. Microscopy has a close relative called the proportionator. In machine learning, the nearest ideas are active testing and active statistical inference. The papers are at the end.

## What I tried

The main pair is the two networks that saw 15% of the labels. Each scan is cut into pieces of 8 slices (8 mm), 338 in total, and 50 of them get drawn.

| How the pieces are picked | Name in the code | Error (mL²) | Bias (mL²) | Variance against random |
| --- | --- | ---: | ---: | ---: |
| At random | `uniform` | 194.82 | +1.31 | 1.00x |
| Evenly spaced | `systematic_z` | 158.99 | −3.51 | 1.50x |
| By model uncertainty, shuffled | `entropy` | 175.51 | −0.22 | 1.23x |
| By disagreement and uncertainty, shuffled | `delta_read` | 105.49 | −0.89 | 3.41x |
| By disagreement, shuffled | `disagreement_pps` | 98.23 | +0.26 | 3.93x |
| **By disagreement and uncertainty, in order** | `proportionator_z` | **76.31** | +1.30 | **6.52x** |
| **By disagreement, in order** | `disagreement_z` | **72.02** | +1.72 | **7.32x** |
| Only the pieces with the most disagreement | `disagreement_only` | 141.12 | +141.12 | not fair |

- **Order matters.** My first version shuffled the pieces. It lost to plain even spacing in 8 of the 30 settings. Keeping the order from bottom to top fixed that.
- **Uncertainty adds little.** The ordered method won 21 of the 30 settings with it and 9 without it. The table above is one of the 9.
- **Taking only the biggest disagreements is a trap.** It looks smart and it is wrong by 141 mL² every time.
- **The gain shows on close calls.** On the main pair every method names the right winner. On the closest pair, with 30% of the pieces drawn, random picking names it 77.0% of the time and the ordered method 99.4%.

The method I recommend is `proportionator_z`. The default in the code is still my first version, `delta_read`, so pass the policy by name. All the numbers are in [`pilot/`](pilot/README.md).

## Limits

- Nine scans say little about other patients. The spread between patients is much larger than the error from drawing only some pieces.
- A budget counts pieces, not a reader's time.
- The AeroPath labels started from another model. A trained engineer corrected them and a pulmonologist checked them.
- The training scans were cropped with the help of those labels. That does not touch the comparison of sampling methods.
- This is research, not clinical advice. Do not use it for a patient.

## Run it

You need Python 3.10 or newer and NumPy. No GPU and no scans.

```bash
python -m pip install .
python -m delta_read
```

That runs a small made up example. This works out every table in `pilot/` again, which takes about four minutes:

```bash
python -m delta_read --replay pilot/slabs.json --write-csvs pilot
```

The tests check the method, the tables and the numbers on this page. They run on every push.

```bash
python -m unittest discover -s tests
```

## Use it on your own models

```python
import numpy as np
from delta_read import plan, score

# Probability maps from the two models, in z, y, x order
rng = np.random.default_rng(42)
a = rng.random((96, 32, 32))
b = a**1.2

# Which slices should the reader draw?
p = plan(a, b, spacing=(1.0, 0.8, 0.8), reads=4, seed=9, policy="proportionator_z")
print([s["z"] for s in p["slabs"]])

# What the reader measured in each piece, in mL. A positive score means B is closer.
volumes = [2.2, 2.5, 2.0, 2.4]
print(score(p, {s["z"][0]: ml for s, ml in zip(p["slabs"], volumes)}))
```

Use a new seed for each patient and give every patient the same weight. Don't show the plan to the reader, because it holds both models' volumes.

## Also in this repo

- [`archive/rider/`](archive/rider/README.md) shows why taking the two largest CT series of a person mixes dates, releases and filters. It caught me too, so I withdrew my first repeat scan numbers. The proper study is [rider-airway-audit](https://github.com/dsugurtuna/rider-airway-audit).
- A training loss for repeat visits made things worse (2.85 against 1.62 mL), so I stopped it.

## References

- Støverud et al., [AeroPath: an airway segmentation benchmark dataset](https://doi.org/10.1371/journal.pone.0311416), PLoS One, 2024. The scans and the airway labels.
- Tang et al., [Self-supervised pre-training of Swin Transformers for 3D medical image analysis](https://doi.org/10.1109/CVPR52688.2022.02007), CVPR 2022. The starting weights.
- Horvitz and Thompson, [A generalization of sampling without replacement from a finite universe](https://doi.org/10.1080/01621459.1952.10483446), 1952.
- Gardi, Nyengaard and Gundersen, [The proportionator](https://doi.org/10.1016/j.compbiomed.2007.11.002), Computers in Biology and Medicine, 2008.
- Sawade et al., [Active comparison of prediction models](https://papers.nips.cc/paper/4495-active-comparison-of-prediction-models), NIPS 2012.
- Kossen et al., [Active testing](https://proceedings.mlr.press/v139/kossen21a.html), ICML 2021.
- Zrnic and Candès, [Active statistical inference](https://proceedings.mlr.press/v235/zrnic24a.html), ICML 2024.
- Bertels et al., [Volume bias of soft Dice optimized segmentation maps](https://doi.org/10.1016/j.media.2020.101833), Medical Image Analysis, 2021. Why a network trained on Dice can get the volume wrong.

The code is under the [MIT License](LICENSE). The data keep their own licences: AeroPath is CC BY 4.0, and so are the RIDER excerpts in [`archive/rider/`](archive/rider/README.md).
