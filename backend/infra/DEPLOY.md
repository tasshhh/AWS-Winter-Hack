# Deploying the transitQ backend to AWS

Region `ap-south-1`, profile `fogmode`. Two CloudFormation stacks, all inside the free tier at this scale:

| Stack | Template | Creates |
|---|---|---|
| `fogmode-data` | `infra/data.yaml` | DynamoDB table `fogmode-state` (10/10 provisioned, TTL on) |
| `fogmode-app` | `infra/app.yaml` | Lambda `fogmode-api` (FastAPI via Mangum) behind an HTTP API (throttled 10 req/s, burst 20), Lambda `fogmode-monitor`, EventBridge rule `rate(10 minutes)`, one IAM role limited to the table + its own logs, two log groups (7-day retention) |

No SNS, email or SMS: the monitor re-assesses active sessions and stores each alert on that passenger's own session;
the app shows it in `alerts.recent` the next time it fetches the session (see FRONTEND_INTEGRATION.md).

## 1. Build the package (reproducible, offline apart from the pinned PyPI wheels)

Run from the repository root. `backend\.venv` must exist.

```powershell
# a) Only when the model must be regenerated (needs pandas/pyarrow/numpy; frozen artifacts stay untouched):
python backend\scripts\convert_h4_to_sqlite.py --source-dir models\historical\artifacts\v1 --output backend\dist\h4_v1.sqlite
#    It prints "sqlite_sha256" and "model_identity" (the manifest SHA-256). Expected identity for H4_s1_k10:
#    fe262467bc763770b7e58019a7baf91f545353b569346d51021af1b66d170428

# b) Build the ZIP. -ModelSha256 / -ModelIdentity are optional but recommended: the build fails if they do not match.
#    Add -H6Path (and optional -H6Sha256) to bundle the approved H6 U1 residual binary as models/h6_u1_v1.bin:
backend\infra\build_lambda.ps1 -ModelPath backend\dist\h4_v1.sqlite `
  -ModelSha256 <sqlite_sha256 from the converter> -ModelIdentity <model_identity from the converter> `
  -H6Path backend\dist\h6_u1_v1.bin
```

(If scripts are blocked: `powershell -NoProfile -ExecutionPolicy Bypass -File backend\infra\build_lambda.ps1 ...`.)

What the build guarantees:

- The model (and optional H6 binary, verified for exact 5,421,960-byte size and SHA-256) are validated **before anything is
  deleted**. A missing or wrong asset aborts the build with nothing changed.
- Source files are only ever **read**. They must NOT live inside the staging folder `backend\dist\package` (which every
  build wipes): the build refuses such a path up front, before deleting anything, and tells you to move the file out.
- Only generated output is cleaned: `backend\dist\package` (staging), the previous `fogmode-lambda.zip` and
  `fogmode-lambda.build.json`. Everything else in `backend\dist` is left alone.
- After zipping, the real ZIP is opened and checked: it contains `models/h4_v1.sqlite` (and `models/h6_u1_v1.bin` when
  `-H6Path` is passed), byte-for-byte identical to the source, and no unexpected `models/*` entries or backslash paths.
  Without `-ModelPath` / `-H6Path` it checks that the ZIP contains no unrequested model assets.
- `backend\dist\fogmode-lambda.build.json` records the ZIP SHA-256, size, model checksum/identity, and H6 checksum/size.
  The ZIP is git-ignored. Lambda's `CodeSha256` is the base64 of the ZIP's SHA-256 (used to prove what is deployed).

## 2. Deploy / update

`app.yaml` contains a placeholder `ZipFile` handler, so **every** `cloudformation deploy` of this stack resets the code
to a 503 stub unless the CODE is uploaded again straight afterwards (this operational warning describes stack-update
behavior and does not imply current downtime on any deployed environment). Always run both steps together and always
pass **all** parameters explicitly (any omitted parameter falls back to its template default):

```powershell
# Set TRANSITQ_FRONTEND_ORIGIN to the exact HTTPS origin of the hosted frontend, without a trailing slash.
$origin = $env:TRANSITQ_FRONTEND_ORIGIN
if ($origin -notmatch '^https://[A-Za-z0-9.-]+(:[0-9]+)?$') { throw "Set TRANSITQ_FRONTEND_ORIGIN first." }
aws cloudformation deploy --stack-name fogmode-app --template-file backend/infra/app.yaml `
  --capabilities CAPABILITY_IAM --profile fogmode --region ap-south-1 --parameter-overrides `
  DataMode=fixture MonitorState=DISABLED ModelPath=/var/task/models/h4_v1.sqlite `
  H6Enabled=0 H6Path=/var/task/models/h6_u1_v1.bin `
  AppRailCallCap=70 AppWeatherCallCap=200 `
  "CorsOrigins=http://localhost:5173,http://127.0.0.1:5173,$origin" `
  "RailRadarApiKey=$rk" "OpenWeatherApiKey=$wk"          # read from backend\.env; never commit or print them
foreach ($fn in 'fogmode-api','fogmode-monitor') {
  aws lambda update-function-code --function-name $fn --zip-file fileb://backend/dist/fogmode-lambda.zip `
    --profile fogmode --region ap-south-1
}
```

H6 U1 configuration (`FOG_H6_ENABLED` via `H6Enabled`, `FOG_H6_PATH` via `H6Path` = `/var/task/models/h6_u1_v1.bin`) is
wired identically to **both** `fogmode-api` and `fogmode-monitor` so background monitor alerts and live API assessments
stay in parity. H6 is OFF by default (`H6Enabled=0`). To roll back H6 without redeploying code, re-deploy parameters with
`H6Enabled=0` (and re-run `update-function-code` for both functions per the placeholder rule above); all responses revert
immediately to H4-only + heuristic risk behavior.

(In practice `cloudformation deploy` with an unchanged template reports "No changes" and leaves the code alone, but do not
rely on that: always follow with `update-function-code`.)

Verify after every deployment, without printing secrets:

```powershell
$fn = aws lambda get-function-configuration --function-name fogmode-api --profile fogmode --region ap-south-1 --output json | ConvertFrom-Json
$fn.CodeSha256   # must equal base64(SHA-256 of backend\dist\fogmode-lambda.zip)
$api = aws cloudformation describe-stacks --stack-name fogmode-app --profile fogmode --region ap-south-1 `
  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue | [0]" --output text
if ($LASTEXITCODE -ne 0 -or $api -notlike 'https://*') { throw "Missing ApiUrl stack output." }
Invoke-RestMethod "$api/health"   # data_mode, model_available
```

`DataMode=fixture` makes zero railway or weather requests. `MonitorState` defaults to `DISABLED`. Switching to `live_ml`
(`DataMode=live_ml`) makes the app spend railway calls on its own, up to `AppRailCallCap`; do that only on the owner's
explicit instruction and expect `/health` to show `"model_available": true`.

## 3. Request time budget

The API Lambda times out at 29 s (API Gateway's own limit is 30 s). One request can need the railway provider, weather,
a connecting train, DynamoDB and cache locks one after another, so the whole request has one budget:

| Setting (env var) | Default | Meaning |
|---|---|---|
| `FOG_REQUEST_BUDGET_S` | 24 | whole request; a hard stop 2 s later answers with JSON `503 request_timeout` instead of a gateway error |
| `FOG_PRIMARY_BUDGET_S` | 18 | primary railway lookup (clean JSON `503 provider_timeout` if exceeded) |
| `FOG_WEATHER_BUDGET_S` | 4 | optional: on timeout/failure the prediction is returned without weather |
| `FOG_CONNECTION_BUDGET_S` | 8 | optional: on timeout the passenger-entered departure time is used |

Also: railway attempt timeout 8 s (one retry on connect errors only), cache lock TTL 20 s / wait 18 s, idempotency wait
15 s (shrunk further to fit the remaining budget), DynamoDB client connect 2 s / read 4 s. Frontend clients should allow
about 30 s for POST /tracking, POST /predictions and GET /tracking/{id} and treat a timeout or non-JSON 5xx as
"temporarily unavailable"; a retry of POST /tracking is safe only with the same `Idempotency-Key`.

## Provider keys (live modes only)

The template has two optional NoEcho parameters, `RailRadarApiKey` and `OpenWeatherApiKey` (empty by default). Pass them from
the local `backend/.env` on the command line; never commit them. Values are stored as Lambda environment variables
(visible to AWS account admins); Secrets Manager was not used because it is not free. The weather key is never written to
logs (httpx request logging is silenced in `app/__init__.py`).

## Cost guardrails

Lambda (1M requests + 400k GB-s/month), HTTP API (1M requests/month for 12 months), DynamoDB (25 RCU/WCU always free),
EventBridge schedules and CloudWatch Logs (5 GB) all cover this: the monitor is ~4,320 invocations/month (about 100 ms each
in fixture mode) when enabled; it is currently disabled.
