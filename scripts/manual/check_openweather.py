"""Manual OpenWeather diagnostic."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Allow one provider request")
    if not parser.parse_args().live:
        parser.error("Pass --live to spend a provider request")

    import requests
    from dotenv import load_dotenv

    load_dotenv(Path(".env"))

    key = os.getenv("OPENWEATHER_API_KEY")

    if not key:
        raise SystemExit("API key missing from .env")

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": 28.6139,
        "lon": 77.2090,
        "appid": key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=15, allow_redirects=False)
    except requests.RequestException:
        raise SystemExit("Network request failed") from None

    print("Status:", response.status_code)

    if response.status_code == 200:
        data = response.json()
        print("Location:", data["name"])
        print("Temperature:", data["main"]["temp"], "°C")
        print("Humidity:", data["main"]["humidity"], "%")
        print("Visibility:", data.get("visibility"), "metres")
        print("Wind speed:", data["wind"]["speed"], "m/s")
        print("Weather:", data["weather"][0]["description"])
    else:
        print("API request unsuccessful")


if __name__ == "__main__":
    main()
