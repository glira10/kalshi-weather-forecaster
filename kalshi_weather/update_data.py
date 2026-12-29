"""Download (or refresh) daily history for each city into data/.

    python -m kalshi_weather.update_data              # NOAA highs + GFS MOS forecasts, all cities
    python -m kalshi_weather.update_data --cities nyc
    python -m kalshi_weather.update_data --mos-only   # just the forecast archive (about 10 minutes)
    python -m kalshi_weather.update_data --no-mos     # just NOAA
    python -m kalshi_weather.update_data --legacy-dir "../Common Task"   # reuse the 2024 CSVs

data/<city>.csv      observed daily high and low (NOAA, the station Kalshi settles on)
data/<city>_mos.csv  the NWS GFS MOS forecast high for each day, issued the night before
"""
import argparse
from pathlib import Path

from .cities import get_cities
from .data import DATA_DIR, download_mos, download_noaa, import_legacy_csv

LEGACY_FILES = {"nyc": "NewYork_NOAA_Data.csv", "mia": "Miami_NOAA_Data.csv",
                "chi": "Chicago_NOAA_Data.csv", "aus": "Austin_NOAA_Data.csv"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--start", default="1940-01-01")
    ap.add_argument("--mos-start-year", type=int, default=2000, help="the MOS archive starts mid-2000")
    ap.add_argument("--no-mos", action="store_true")
    ap.add_argument("--mos-only", action="store_true")
    ap.add_argument("--legacy-dir", help="folder with the original 2024 CSVs (no download)")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for city in get_cities(args.cities):
        if not args.mos_only:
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

        if not args.no_mos and not args.legacy_dir:
            print(f"Downloading GFS MOS forecasts for {city.nws_station} ...")
            mos = download_mos(city, start_year=args.mos_start_year)
            path = DATA_DIR / f"{city.key}_mos.csv"
            mos.to_csv(path, index=False)
            print(f"  {city.key}: {len(mos):,} forecast days -> {path.name}")


if __name__ == "__main__":
    main()
