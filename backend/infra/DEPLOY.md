# Deploying the Fog Mode backend to AWS (hackathon MVP)

Region `ap-south-1`, profile `fogmode`. Three CloudFormation stacks, all inside the free tier at this scale:

| Stack | Template | Creates |
|---|---|---|
| `fogmode-data` | `infra/data.yaml` | DynamoDB table `fogmode-state` (10/10 provisioned, TTL on) |
| `fogmode-app` | `infra/app.yaml` | Lambda `fogmode-api` (FastAPI via Mangum) behind an HTTP API (throttled 10 req/s, burst 20), Lambda `fogmode-monitor`, EventBridge rule `rate(10 minutes)`, one IAM role limited to the table + its own logs, two log groups (7-day retention) |

No SNS, email or SMS: the monitor re-assesses active sessions and stores each alert on that passenger's own session;
the app shows it in `alerts.recent` the next time it fetches the session (see FRONTEND_INTEGRATION.md).

## Deploy / update

```powershell
backend\infra\build_lambda.ps1                       # builds backend\dist\fogmode-lambda.zip (git-ignored)
aws cloudformation deploy --stack-name fogmode-app --template-file backend/infra/app.yaml `
  --capabilities CAPABILITY_IAM --parameter-overrides DataMode=fixture --profile fogmode --region ap-south-1
foreach ($fn in 'fogmode-api','fogmode-monitor') {
  aws lambda update-function-code --function-name $fn --zip-file fileb://backend/dist/fogmode-lambda.zip --profile fogmode --region ap-south-1
}
```

`DataMode=fixture` (default) makes zero railway requests. Live modes additionally need the railway key and the quota
variables in the Lambda environment; do not switch to a live mode without agreeing the railway quota budget first.
Pause background monitoring with `MonitorState=DISABLED`.

## Cost guardrails

Lambda (1M requests + 400k GB-s/month), HTTP API (1M requests/month for 12 months), DynamoDB (25 RCU/WCU always free),
EventBridge schedules and CloudWatch Logs (5 GB) all cover this: the monitor is ~4,320 invocations/month (about 100 ms each
in fixture mode).
## Provider keys (live modes only)

The template has two optional NoEcho parameters, `RailRadarApiKey` and `OpenWeatherApiKey` (empty by default, so fixture mode carries no keys). At cut-over, pass them from the local `backend/.env` on the command line; never commit them. The monitor stays DISABLED (`MonitorState=DISABLED`) until the owner re-enables it. Values are stored as Lambda environment variables (visible to AWS account admins); Secrets Manager was not used because it is not free.
