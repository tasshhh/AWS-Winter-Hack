# Fog Mode · Historical delay predictor

Stage 3B estimates the change in a train’s delay between its latest reported station and a downstream passenger destination. Add that correction to the current delay to obtain the predicted arrival delay in minutes.

## Validation benchmark

The V2.2 training split contains 3,108,366 pairs from 32,033 December 2025 journeys. We compared 33 configurations on 1,518,787 pairs from 15,702 journeys during January 1–15, 2026. The selected configuration reduced mean absolute error by **8.52 minutes (30.15%)** relative to carrying the current delay forward.

| Predictor | MAE | Median absolute error | P90 absolute error | Bias |
|---|---:|---:|---:|---:|
| Carry-forward (M0) | 28.25 | 15.00 | 69.00 | +19.62 |
| Historical (H4_s1_k10) | 19.74 | 9.78 | 48.64 | +4.26 |

All values are minutes. Bias is mean **actual delay minus predicted delay**. Positive bias means the train arrived later than predicted. Selection and scoring used the same validation split (`Jan 1–15, 2026 IST`). Performance varies by train. No test or boundary-quarantine data contributed to these Stage 3B validation results. For the subsequent one-time held-out evaluation of the frozen `H4_s1_k10` and `H6 U1` serving artifacts (`1,679,399` pairs, `17,020` journeys, `1,689` trains, Jan 16–Feb 3, 2026 IST; H4 MAE `19.70` min vs M0 `26.86` min, `-26.66%`), see [docs/evaluation/v2.2/README.md](../../docs/evaluation/v2.2/README.md). Note: the frozen Stage 3B [validation report](results/validation_report.md) is preserved unchanged as generated on 19 Dec 2026; its deferred journey-balanced `H5` note is distinct from the later `H5-A`/`H5-B` weather lookup studies in `models/weather/h5/` (see [research history](../../docs/research-history.md)).

[Validation report](results/validation_report.md) · [Selected configuration](results/selected_config.json) · [Leaderboard](results/leaderboard.csv) · [Subgroups](results/subgroup_metrics.csv) · [Run manifest](results/run_manifest.json)

## How H4 works

For each group, training stores the median of destination delay minus current delay. The predictor starts with a correction of zero and applies each available estimate from broadest to most specific.

| Order | Grouping |
|---|---|
| L5 | Scheduled duration bucket and current delay bucket |
| L4 | L5 plus train type |
| L3 | Directional station pair and delay bucket |
| L2 | Train number and directional station pair |
| L1 | L2 plus delay bucket |

For a group with median change `m` and `n` distinct journeys, update the correction with `(n*m + k*correction)/(n+k)`. Skip groups below the support threshold. With no eligible history, carry forward the current delay. All group statistics use training rows only.

**Pass the selected settings explicitly.** The experiment default uses three journeys. The selected model uses one and k = 10.

```python
from models.historical.inference.predictor import HistoricalPredictor

model = HistoricalPredictor(model_dir="models/historical/artifacts/v1")
# features is a prepared validation feature DataFrame without labels.
predictions = model.predict_batch(features, variant="H4", min_support=1, k=10)
```

## Run from the repository root

Use a dedicated Python environment. The dependency pins match the recorded Python 3.14.6 run. Replace `python` with `py` on Windows if needed.

```sh
python -m pip install -r models/historical/requirements.txt
python -m unittest discover -s models/historical/tests -v
```

Tests use small fixtures. Keep the repository’s V2.2 release code and column policy available for the allowlist integration test.

### Use an existing local copy

If you have transferred the prepared data and fitted tables, check them from the repository root with the command below. No regeneration is needed for inference.

```sh
python -m models.historical.training.validation --data-root models/historical/data
```

The original corrected evaluation is under `evaluation/outputs_corrected/`. Its `comparison.parquet` contains the winning predictions in `selected_predicted_delay_min`. The separate `inference/outputs/H4_s3_k10/` files contain the default experiment. Both locations stay local. A Git pull alone does not sync the data or model. Transfer the ignored folders separately when changing computers.

### Rebuild locally

Start with matching local Parquet partitions under `V2.2/Release/context/{train,validation}/` and `V2.2/Release/targets/{train,validation}/`. Git does not transfer these files between machines. For a fresh build, run the commands below in order. If you already have a verified frozen model, skip preparation and fitting. Use a fresh evaluation output directory to preserve earlier runs.

```sh
python -m models.historical.data_preparation.prepare_datasets
python -m models.historical.data_preparation.validate_datasets
python -m models.historical.data_preparation.support
python -m models.historical.training.validation --data-root models/historical/data
python -m models.historical.training.fit --data-root models/historical/data --output-dir models/historical/artifacts/v1
python -m models.historical.evaluation.run --model-dir models/historical/artifacts/v1 --data-root models/historical/data --output-dir models/historical/evaluation/outputs_new
```

The training preflight checks the release manifest, file inventory, digests and expected counts. Evaluation checks all five support levels. The checked-in `results/` directory is a snapshot of the corrected validation run. The scoped ignore rules keep generated data, fitted tables, working reports and row-level predictions local.

See [preparation](data_preparation/README.md), [training](training/README.md), [inference](inference/README.md) and [evaluation](evaluation/README.md) for component details.
