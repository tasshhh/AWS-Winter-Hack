"""Manual RailRadar diagnostic."""

import argparse
import json
import os
import re
from pathlib import Path
from datetime import datetime, date, timezone, timedelta
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

IST = timezone(timedelta(hours=5, minutes=30))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def get_api_key():
    key = os.getenv("RAILRADAR_API_KEY", "").strip()

    if not key and Path(".env").is_file():
        for line in Path(".env").read_text(
            encoding="utf-8-sig"
        ).splitlines():
            name, sep, value = line.partition("=")

            if sep and name.strip() == "RAILRADAR_API_KEY":
                key = value.strip().strip('"').strip("'")
                break

    if not key:
        raise SystemExit("RAILRADAR_API_KEY missing from .env")

    return key


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "kind",
        choices=["train", "schedule", "board", "between"]
    )

    parser.add_argument("--train", default="12004")
    parser.add_argument("--station", default="GZB", type=str.upper)
    parser.add_argument("--to", default="CNB", type=str.upper)

    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=datetime.now(IST).date()
    )

    parser.add_argument("--live", action="store_true", help="Allow one provider request")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to spend a provider request")

    if not re.fullmatch(r"[0-9]{5}", args.train):
        parser.error("Invalid train number")

    if not all(
        re.fullmatch(r"[A-Z0-9]{1,8}", station)
        for station in (args.station, args.to)
    ):
        parser.error("Invalid station code")

    day = args.date.isoformat()

    endpoints = {
        "train": f"trains/{args.train}/live?date={day}",
        "schedule": f"trains/{args.train}?haltsOnly=true",
        "board": f"stations/{args.station}/live?hours=4",
        "between": (
            f"trains/between/{args.station}/{args.to}?date={day}"
        )
    }

    url = "https://api.railradar.in/v1/" + endpoints[args.kind]

    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {get_api_key()}",
            "Accept": "application/json"
        }
    )

    try:
        with build_opener(NoRedirect).open(
            request, timeout=15
        ) as response:

            result = json.load(response)

            print("HTTP Status:", response.status)
            print("Fetched at:", datetime.now(IST).isoformat())

            print(
                "Monthly requests remaining:",
                response.headers.get("X-RateLimit-Remaining-Month")
            )

            print(
                "Minute requests remaining:",
                response.headers.get("X-RateLimit-Remaining-Min")
            )

            print("\nAPI RESPONSE\n")
            print(json.dumps(result, indent=4, ensure_ascii=False))

    except HTTPError as error:
        print(f"HTTP Error: {error.code}")

        if error.code == 401:
            print("Invalid or missing API key.")
        elif error.code == 403:
            print("Access restricted.")
        elif error.code == 404:
            print("Train or station not found.")
        elif error.code == 422:
            print("Check train number and journey date.")
        elif error.code == 429:
            print("API rate limit exceeded.")

    except URLError as error:
        print("Connection error:", error.reason)

    except TimeoutError:
        print("Request timed out.")

    except json.JSONDecodeError:
        print("Invalid JSON response.")


if __name__ == "__main__":
    main()