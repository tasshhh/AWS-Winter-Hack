# Manual provider diagnostics

Run from the repository root. Each script requires an explicit `--live` flag before reading keys or requesting provider data. Without it the command exits with a usage error. These diagnostics bypass application caching, quota accounting and spending caps. Check the provider budget and obtain approval before using a real request.

- Use `python scripts/manual/check_railradar.py --help` to see the train, schedule, station board and between-station modes. It uses the standard library and reads `RAILRADAR_API_KEY`. The response can include raw provider records. Keep it private.
- Use `python scripts/manual/check_openweather.py --help` for the New Delhi weather check. Install `scripts/manual/requirements.txt` in a local Python environment. It reads `OPENWEATHER_API_KEY`.

Set keys in the shell or the ignored repository-root .env file. Avoid logging them. No key is required to run the public tests.
