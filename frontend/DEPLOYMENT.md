# Frontend deployment readiness

## Existing hosting (read-only verification, 19 December 2026)

| Field | Verified evidence |
| --- | --- |
| Provider | Classic AWS Amplify Hosting, `WEB`, account `102199089037`, region `ap-south-1` |
| App / branch | `dk120pxjdv85j` / `preview`, stage `DEVELOPMENT`, auto-build disabled |
| Preview | https://preview.dk120pxjdv85j.amplifyapp.com/ |
| Production | No production branch or custom domain returned; no separate production URL established |
| Source connection | No repository configured; manual static upload |
| Latest job | `2`, `SUCCEED`; DEPLOY and VERIFY succeeded at 17:02:44 IST |
| AWS commit / environment | No commitId or VITE environment values recorded in app/branch/job metadata |
| Actual effective build | `VITE_JOURNEY_MODE=backend`, `VITE_BACKEND_MODE=fixture`, `VITE_API_BASE=https://mr88plo228.execute-api.ap-south-1.amazonaws.com` |
| Published data source | Configured for AWS API Gateway fixture backend, not standalone sample data |
| Protection | Existing app and branch Basic authentication enabled; unchanged |

A single authenticated static HTML fetch (no JavaScript execution, no API calls)
matched SHA256 `261f81b60e60e0e506e4abc37eb3837d0e8f2878d41a57f3c908675ab7814868`,
1,466,749 bytes. Its embedded VITE values establish the effective configuration.
The matching retained deployment manifest records source
`db74ef040339d91a1b20dbd0eaf537a17c9a8ceb` (frontend unchanged from
`4386230666c9dfd3b129c4d13260ee33097d0379`). This is artifact/manifest provenance,
**not** an AWS-reported commitId. API health/data were not re-probed in this task.
Empty hosting environment fields do not imply standalone mode.

## Build configurations only - no publication

From `frontend`, PowerShell:

```powershell
$env:VITE_API_BASE = "https://mr88plo228.execute-api.ap-south-1.amazonaws.com"
npm.cmd run build:fixture
```

This forces backend-connected **fixture** mode, regardless of stale mode variables.
For a future explicitly approved live release:

```powershell
$env:VITE_API_BASE = "https://mr88plo228.execute-api.ap-south-1.amazonaws.com"
npm.cmd run build:live
```

This forces backend-connected **live** expectation (`live`, not `live_ml`).
It does not switch the backend, upload anything, connect providers or make AWS
changes. The currently published backend is fixture according to owner coordination;
a live-expectation build will reject a fixture inventory. These commands require an
explicit HTTPS API URL, reject localhost/loopback, and reject credentials, queries
and fragments. They create `dist/index.html` locally only. All VITE values are public.

Keep ordinary `npm run build` for standalone/local development. Before any separately
authorized publication, verify artifact mode/API, backend mode, CORS for the exact
frontend origin, HTTPS, and approval. Never publish a local API/demo build by mistake.
Do not include `.env`, credentials, source, dependencies or test evidence in an upload.

## Remaining live gate

The untouched base backend can exceed Lambda29s / HTTP Gateway30s because its
primary railway, weather and connecting-railway waits are not bounded by one overall
deadline. The frontend now allows35s on GET/POST/DELETE but preserves ambiguous
creation keys; this cannot repair server timeouts. Backend owner confirmed the
mismatch and separate budget work. No future backend work is imported here.

SNS was intentionally dropped. “Weather ahead” is intentional geographical copy.
No model diagnostics, fabricated weather or fabricated live predictions are exposed.
Existing deferred completed-key replay behavior remains unchanged.
Also, a lost creation response followed by persistent409 during same-key replay
may hide an existing session handle. The frontend retains the operation and stop
intent; it cannot honestly confirm cancellation or safely replace that journey
until the service supplies a handle or final state. This base-contract limitation
was confirmed by the backend owner and is not bypassed.
This branch is for independent review only: no main merge, live activation or deployment.
