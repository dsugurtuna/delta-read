# AeroPath pilot

The two CSV files transcribe aggregate output from a V3 run on an RTX PRO 6000 Blackwell. The report printed `445812c5e9178b06` as the first 16 hex digits of the result JSON hash. That JSON and the original predictions are absent from this release. The aggregate numbers support internal consistency checks. The original draws cannot be reconstructed from them alone.

The experiment evaluated the full labelled airway tree after resampling at 1 mm isotropic spacing. The 27 cases were sorted by numeric directory name. Every third case formed the nine-case evaluation panel, leaving 18 training cases. The panel was inspected during iterative development. Expert masks were used for crop boundaries and lung context. This is a retrospective simulation.

## Two budgets

* **Training** used 15% of axial slabs for the main pair, sampled uniformly within each training case. See [models.csv](models.csv) for the 100% runs. Architecture, pretraining, optimization and numbers of patch exposures (17,280 versus 2,160) all differed. Thin-mask recall uses a morphological opening residual, which does not establish airway diameter.
* **Evaluation** varied the reference-read budget while holding predictions fixed. The 15% setting used 50 of 338 slabs. Slabs are typically eight slices each. Fractions are rounded within patient. The full labels let us check each simulated read against the known panel contrast. Bias and RMSE in [observed.csv](observed.csv) have units of mL² because the target is a difference of MSEs.

The variance ratio compares Monte Carlo variances against uniform selection. At 15%, the ratio is about 2.82. The deterministic disagreement baseline imputes the model midpoint on all unread slabs. Its variance ratio is omitted because repeated draws do not measure its bias. The probability-weighted disagreement baseline was added after the run and has no historical result.

## Negative results

On synthetic paired visits the extra longitudinal objective produced 2.847 mL change RMSE versus 1.624 mL for the frozen model. This experiment provides no support for training with that objective. The exploratory RIDER repeatability coefficients were withdrawn because the pairing rule mixed comparison types. Neither experiment contributes to the primary result.

## Rerun the main experiment

Obtain [AeroPath](https://huggingface.co/datasets/andreped/AeroPath) and the [MONAI SwinViT checkpoint](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt) separately. The dataset root should contain `data/1/1_CT_HR.nii.gz` and the other case folders. Training expects a high-memory CUDA GPU with BF16 support. Run from the repository root with a new output directory.

```bash
python -m pip install '.[pilot]'
python -m unittest pilot.test_networks
python -m pilot.aeropath /path/to/AeroPath /path/to/model_swinvit.pt runs/pilot
python -m delta_read --replay runs/pilot/records.json
```

The package includes the primary 15% training pair and now saves checkpoints and additive summaries. The additional probability-weighted disagreement control uses an independent random stream. The command-line replay evaluates the four original policies. Initialization, dependency versions and available memory can change results. The packaged training path has CPU smoke tests on a synthetic volume. The GPU experiment predates the refactor.

The primary metric is cross-sectional airway volume. No treatment response or clinical time saving is inferred.
