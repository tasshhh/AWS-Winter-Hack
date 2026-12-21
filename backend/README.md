# transitQ backend

The FastAPI service estimates arrival times, evaluates deadlines and tracks journeys. For a local demo, use the seven simulated trains in fixture mode. This requires no provider keys, AWS account or trained model.

## Run locally

From the backend directory in PowerShell, run the following commands in a fresh terminal.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FOG_DATA_MODE = "fixture"
$env:FOG_STORAGE = "memory"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check [health](http://127.0.0.1:8000/health) for fixture mode, then open the [interactive API](http://127.0.0.1:8000/docs). Try the train inventory and look for 12004. To track a journey from New Delhi to Kanpur, follow the [frontend setup](../frontend/README.md) with the backend fixture selected. Restarting the memory store clears server-side sessions.

## Follow a prediction

- [API routes](app/main.py) receive requests. The [registry](app/registry.py) holds seven fixture demo trains or eight recorded live trains (`app/data/trains.json`), and [schedule lookup](app/discovery.py) can discover additional live schedules within configured number ranges (`FOG_ALLOWED_TRAIN_RANGES`). Finding a train does not guarantee an H4 estimate for every stop.
- [Journey assessment](app/service.py) combines observed progress with the [prediction engine](app/engine.py). Live baseline mode carries the observed delay forward. In `live_ml` mode with a verified model, the backend first checks verified station pairs in `ml_pairs.json` and can also attempt H4 on an intermediate `ml` or `baseline_only` destination when the latest observation is past the origin, the train has a canonical type in `model_metadata.json`, and both stations are in `NR` or `NCR`. Terminals remain carry-forward projections where supported, missing model artifacts fall back to carry-forward, and the response's actual prediction `basis` identifies what was served. Connecting-train support is checked separately in `connection_estimator.py`.
- [H6](app/h6_u1.py) optionally estimates an arrival range and empirical fixed-deadline risk (`calibrated: false`) for eligible fresh `live_ml` H4 predictions, distinct from simulated fixture probabilities and provisional-margin fallbacks (`app/risk.py`). See the [validation results and limitations](../models/uncertainty/results/uncertainty_report.md).
- [Tracking](app/tracking.py) manages session state. [Monitoring](app/monitoring.py) determines when updates end. See the [integration guide](docs/FRONTEND_INTEGRATION.md) for request examples and recovery behavior.

## Deployment and usage

The [AWS guide](infra/DEPLOY.md) covers packaging, the API and the scheduled monitor. Check the deployed settings before relying on background updates. The template disables the monitor by default.

Provider requests consume quota. Coordinate manual calls with the account owner and keep usage records private. Monthly provider limits, reserves and application caps are separate. See [quota handling](app/quota.py), [DynamoDB storage](docs/DYNAMODB.md) and the [H4 packaging guide](docs/MODEL_DEPLOYMENT_HANDOFF.md).
