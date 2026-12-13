# AeroPath pilot (frozen offline evidence)

[`slabs.json`](slabs.json) (SHA-256 prefix `c778d058278b9ed6`) freezes the slab-level volumes and sampling scores for all four V3 predictors trained on `1.0 mm` isotropic AeroPath HRCTs (`18` training / `9` held-out test cases, every third numeric case ID; `338` 8-slice slabs across the test panel) and all six unordered model pairs.

Recompute [`models.csv`](models.csv), [`observed.csv`](observed.csv), and [`pairs.csv`](pairs.csv) locally on CPU with no GPU:

```bash
python -m delta_read --replay pilot/slabs.json --write-csvs pilot
```

## Important methodological limits

* **Training asymmetry:** Architecture, pretraining, learning rate, and total patch exposure differed across models (`7,200` / `17,280` patches for `resunet_15` / `resunet_100` vs. `2,160` patches for `swin_15` / `swin_100`). Thin-mask recall uses morphological opening residuals rather than calibrated airway branch diameter. The four networks are test predictors, not a controlled architecture comparison.
* **Label provenance:** AeroPath reference masks combine trachea and main bronchi with peripheral airways initialized by BronchiNet and manually corrected by a pulmonologist.
* **Simulated slab budgets:** Budgets (`5%`–`30%`, `50` of `338` slabs at `15%`) measure slab count, not radiologist reading speed or human interaction effects.
* **Shuffled vs. z-ordered sampling:** Shuffled `delta_read` lost to plain Cavalieri (`systematic_z`) in 8/30 conditions (`pairs.csv`) where losing axial ordering hurt more than non-uniform weights helped. Preserving z-order with the same weights (`proportionator_z`) beat all unbiased baselines in 30/30 conditions (`2.14x–34.26x` VRF).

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
