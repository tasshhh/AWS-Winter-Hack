# transitQ test setup

Run the following from a fresh checkout in clean terminals with no provider credentials. Leave the research archives and test split closed. The manual diagnostics under scripts/manual require explicit live access and are outside the test suite.

## Backend

In PowerShell from the repository root, use the backend Python environment. The test dependency file adds the historical-model libraries required during pytest collection. It is separate from Lambda packaging.

```powershell
Set-Location backend
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
$env:FOG_DATA_MODE = "fixture"
$env:FOG_STORAGE = "memory"
$env:AWS_EC2_METADATA_DISABLED = "true"
.\.venv\Scripts\python.exe -m pytest -q -rs tests
```

Review skipped tests separately (use `-rs`). On a fresh public checkout without local model or research assets, asset-dependent tests (such as 10 local-binary tests in `tests/test_h6.py`, 18 tests in `tests/test_h6_acceptance.py`, and real-artifact checks when `h4_v1.sqlite` or `models/historical/artifacts/v1` is absent) skip explicitly unless `TRANSITQ_REQUIRE_ASSETS=1` is set. The V2.2 research workflow has its own [environment and data requirements](../V2.2/Release/README.md). Synthetic baseline (`models/baseline/tests`) and historical (`models/historical/tests`) unit tests run with the backend test environment; the H6 uncertainty unit tests (`models/uncertainty/tests`) additionally require `scipy` (and `matplotlib` for full reporting).

## Frontend

From frontend/ with Node 24, run `npm.cmd ci`, `npm.cmd test`, `npm.cmd run lint` and `npm.cmd run build`. Install the browser locally with `npx.cmd playwright install chromium`. The standalone test uses a standalone build. The [HTTP fixture tests](../frontend/README.md) need a running local fixture backend.

For H6 and train lookup browser checks, use the following settings in a separate terminal from frontend/. The browser tests intercept requests to the local API origin. No deployed service or provider key is needed.

```powershell
$env:VITE_JOURNEY_MODE = "backend"
$env:VITE_BACKEND_MODE = "live"
$env:VITE_API_BASE = "http://127.0.0.1:8000"
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

From another terminal in frontend/, run `npm.cmd run test:h6` and `npm.cmd run test:lookup`. Screenshots go under test-results/. Stop Vite when done. These mocked tests do not measure deployed model performance.

## Private acceptance

Private acceptance checks require separately provisioned, verified local model assets that are not included in a public checkout; public users cannot reproduce this step without those assets. Only use trusted, verified local assets. The reference kit contains executable Python. Keep it and generated session JSON outside Git. Set absolute paths in the test terminals if overriding defaults.

| Variable | Default | Purpose |
| --- | --- | --- |
| TRANSITQ_H4_SQLITE | backend/dist/h4_v1.sqlite | H4 serving database |
| TRANSITQ_H6_KIT | backend/dist | Directory containing h6_u1_v1.bin and the independent h6_u1.py |
| TRANSITQ_EVIDENCE_DIR | backend/dist/evidence | Shared location for real_h4_h6_tracking.json |

Without `TRANSITQ_REQUIRE_ASSETS=1`, `tests/test_h6_acceptance.py` skips when required local assets are absent. For a required acceptance run set `$env:TRANSITQ_REQUIRE_ASSETS = "1"` in the backend terminal and run `.\.venv\Scripts\python.exe -m pytest -q tests/test_h6_acceptance.py`. This fails if required inputs are absent. After the backend exports the evidence, run `npm.cmd run test:h6:private` against the same local Vite setup. The private browser test requires the serialized result. Keep evidence and traces private.
