"""Allow `python -B -m models.weather.common` invocation."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
