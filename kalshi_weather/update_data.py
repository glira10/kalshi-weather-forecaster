"""Download (or refresh) daily history for each city into data/<city>.csv.

    python -m kalshi_weather.update_data              # all four cities from NOAA
    python -m kalshi_weather.update_data --cities nyc
    python -m kalshi_weather.update_data --legacy-dir "../Common Task"   # reuse the 2024 CSVs
"""
import argparse
from pathlib import Path

from .cities import get_cities
from .data import DATA_DIR, download_noaa, import_legacy_csv

LEGACY_FILES = {"nyc": "NewYork_NOAA_Data.csv", "mia": "Miami_NOAA_Data.csv",
                "chi": "Chicago_NOAA_Data.csv", "aus": "Austin_NOAA_Data.csv"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--start", default="1940-01-01")
    ap.add_argument("--legacy-dir", help="folder with the original 2024 CSVs (no download)")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for city in get_cities(args.cities):
        if args.legacy_dir:
            df = import_legacy_csv(Path(args.legacy_dir) / LEGACY_FILES[city.key])
            source = "2024 CSV"
        else:
            print(f"Downloading {city.name} ({city.noaa_station}) ...")
            df = download_noaa(city, start=args.start)
            source = city.noaa_station
        df = df.dropna(subset=["tmax"])
        path = DATA_DIR / f"{city.key}.csv"
        df.to_csv(path, index=False)
        print(f"  {city.key}: {len(df):,} days, {df.date.min()} to {df.date.max()} ({source}) -> {path.name}")


if __name__ == "__main__":
    main()
