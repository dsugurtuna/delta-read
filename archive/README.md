# Archive

This directory retains development artifacts that are **not** part of the core `delta_read` sampling estimator:

* `training/` ([aeropath.py](training/aeropath.py), [test_networks.py](training/test_networks.py)): 3D ResUNet and SSL SwinUNETR training code on AeroPath. The models differed in architecture, pretraining, optimization, and patch exposure (`7,200` / `17,280` vs. `2,160` patches); they were cheap test predictors, not an architecture comparison. A negative longitudinal loss experiment (`2.847` vs. `1.624 mL` delta RMSE) was discontinued.
* `rider/` ([README.md](rider/README.md), [rider_pairs.py](rider/rider_pairs.py)): DICOM header screening example explaining why naive "two largest CT series" selection mixes acquisition dates, releases, and reconstruction kernels in RIDER Lung CT v3. Historical RIDER repeatability figures were withdrawn.
