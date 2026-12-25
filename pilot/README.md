# AeroPath pilot (frozen offline evidence)

This folder holds the frozen numbers behind the front page: nine test scans, cut into 338 pieces and measured with four trained networks. One command works out every table from them again, on a laptop with no GPU.

[`slabs.json`](slabs.json) (SHA-256 prefix `c778d058278b9ed6`) freezes the slab-level volumes and sampling scores for all four V3 predictors trained on `1.0 mm` isotropic AeroPath HRCTs (`18` training / `9` held-out test cases, every third numeric case ID; `338` 8-slice slabs across the test panel) and all six unordered model pairs.

Recompute [`models.csv`](models.csv), [`observed.csv`](observed.csv), and [`pairs.csv`](pairs.csv) locally on CPU with no GPU:

```bash
python -m delta_read --replay pilot/slabs.json --write-csvs pilot
```

## Important methodological limits

* **Training asymmetry:** Architecture, pretraining, learning rate, and total patch exposure differed across models (`7,200` / `17,280` patches for `resunet_15` / `resunet_100` vs. `2,160` patches for `swin_15` / `swin_100`). Thin-mask recall uses morphological opening residuals rather than calibrated airway branch diameter. The four networks are test predictors, not a controlled architecture comparison.
* **Label provenance & training crop:** AeroPath airway reference labels were initialized by BronchiNet, manually corrected by a trained engineer under pulmonologist supervision, and verified by a pulmonologist. Reference masks also informed the bounding-box crop used during training of the pilot predictors (`archive/training/aeropath.py`); this does not invalidate the sampling comparison on frozen predictions, but the training pipeline is not label-free end to end.
* **Simulated slab budgets:** Budgets (`5%`–`30%`, `50` of `338` slabs at `15%`) measure slab count, not radiologist reading speed or human interaction effects.
* **Shuffled vs. z-ordered sampling and entropy ablation:** Shuffled `delta_read` lost to plain Cavalieri (`systematic_z`) in 8/30 exploratory conditions (`pairs.csv`, same 9 scans and 4 models) where losing axial ordering hurt more than non-uniform weights helped. Preserving z-order with weighted PPS shifts the primary gain to disagreement weighting + axial z-ordering: `proportionator_z` beats `disagreement_z` (z-ordered pure disagreement, no entropy) in 21/30 conditions while `disagreement_z` wins in 9/30 (and beats all unordered/uniform baselines in 29/30).
* **Between-patient variation (`n=9`):** Monte Carlo RMSE quantifies within-patient slab sampling error conditional on the fixed 9 scans, whereas population inference is dominated by between-patient variance (`resunet_15` vs `swin_15`: `G_mean = -514.94 mL²`, between-case SD `895.30 mL²`, `SE(n=9) = 298.43 mL²`; `resunet_15` vs `resunet_100`: `G_mean = +13.41 mL²`, between-case SD `37.81 mL²`, `SE(n=9) = 12.60 mL²`).

## Negative results (moved to archive)

* **Longitudinal loss:** On synthetic paired visits (`delta_rmse = 2.847` vs `1.624 mL` for the frozen model), the added objective worsened accuracy and was halted.
* **RIDER repeatability:** Exploratory RIDER repeatability numbers were withdrawn because naive top-two series selection mixed kernels and dates. See [archive/rider/README.md](../archive/rider/README.md).

## Rerun GPU training from scratch

```bash
python -m pip install '.[pilot]'
python -m unittest archive.training.test_networks -v
python -m archive.training.aeropath /path/to/AeroPath /path/to/model_swinvit.pt runs/pilot
python -m delta_read --replay runs/pilot/slabs.json --write-csvs pilot
```
