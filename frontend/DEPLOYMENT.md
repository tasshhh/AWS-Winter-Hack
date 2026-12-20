# Deploying the transitQ frontend

The frontend is a single HTML file. Choose a build that matches the backend serving the journey.

| Build from the frontend directory | Expected service |
| --- | --- |
| `npm.cmd run build` | Standalone demo with default settings and no local environment overrides |
| `npm.cmd run build:fixture` | Backend in fixture mode |
| `npm.cmd run build:live` | Backend in live baseline or live ML mode |

## Prepare a build

Use Node 24 and run `npm.cmd ci` from the frontend directory. For a connected build, obtain the HTTPS API base from the [backend stack output](../backend/infra/DEPLOY.md). Use the base URL without a health or API route suffix. All Vite settings embedded in the build are public.

```powershell
$env:VITE_API_BASE = Read-Host "HTTPS API base URL"
npm.cmd run build:fixture
```

For a live backend, use `npm.cmd run build:live` in place of the fixture command. The build sets the browser's expected mode. It cannot activate providers, enable H6, change monitoring or deploy the backend.

## Verify before publishing

- Check the API health response, expected mode and exact frontend origin in the backend CORS configuration.
- Serve connected builds over HTTPS. Confirm the journey page shows the intended mode and rejects mismatched inventory.
- Publish only the generated `dist/index.html` at the hosting root. Keep environment files, credentials, source files and test traces out of the upload.
- Check the published page in a signed-out browser. Record the build hash, source commit, access settings and deployment job in the private release log.

For local development and session recovery checks, see the [frontend guide](README.md).
