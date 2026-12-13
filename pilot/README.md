# AeroPath pilot

`models.csv` and `observed.csv` record aggregate outputs from a V3 RTX PRO 6000 Blackwell run (SHA-256 prefix `445812c5e9178b06`). This retrospective simulation evaluated the full labelled airway tree after resampling at `1.0 mm` isotropic spacing across 27 AeroPath cases (`18` training / `9` held-out test, every third numeric case ID).

## Important methodological limits

* **Training asymmetry:** Architecture, pretraining, learning rate, and total patch exposure differed across the 15% and 100% runs (`17,280` vs. `2,160` patches). Thin-mask recall uses morphological opening residuals rather than calibrated airway branch diameter. The resulting networks are test predictors, not a controlled architecture comparison.
* **Label provenance:** AeroPath reference masks combine trachea/main bronchi with peripheral airways initialized by BronchiNet and manually corrected by a pulmonologist.
* **Simulated slab budgets:** Budgets (`5%`–`30%`, `50` of `338` 8-slice slabs at `15%`) measure slab count, not radiologist reading speed or human interaction effects.
* **Baseline scope:** `observed.csv` reports the original randomized-order `uniform`, `entropy`, `disagreement_only`, and `delta_read` runs. `delta_read.sampling` also supports deterministic z-order `systematic_z` (Cavalieri) and `proportionator_z` baselines via `python -m delta_read --replay slabs.json --write-csvs pilot` whenever a frozen `slabs.json` is replayed offline.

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
