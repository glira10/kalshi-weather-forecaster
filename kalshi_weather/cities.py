"""The four Kalshi daily-high markets and the weather stations they settle on."""
from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    key: str            # short id, used in file names
    name: str
    kalshi_series: str  # Kalshi series ticker; events look like KXHIGHNY-26DEC30
    noaa_station: str   # NOAA GHCN-Daily station id (history for training)
    nws_station: str    # NWS observation station (recent highs for live use)
    utc_offset: int     # local *standard* time; NWS climate days ignore daylight saving
    lat: float          # station location, for the NWS forecast
    lon: float


CITIES = {
    "nyc": City("nyc", "New York (Central Park)", "KXHIGHNY", "USW00094728", "KNYC", -5, 40.7789, -73.9692),
    "mia": City("mia", "Miami (Miami International Airport)", "KXHIGHMIA", "USW00012839", "KMIA", -5, 25.7906, -80.3164),
    "chi": City("chi", "Chicago (Midway Airport)", "KXHIGHCHI", "USW00014819", "KMDW", -6, 41.7842, -87.7553),
    "aus": City("aus", "Austin (Bergstrom Airport)", "KXHIGHAUS", "USW00013904", "KAUS", -6, 30.1831, -97.6799),
}


def get_cities(keys=None):
    if not keys or keys == ["all"]:
        return list(CITIES.values())
    unknown = [k for k in keys if k not in CITIES]
    if unknown:
        raise SystemExit(f"Unknown city {unknown}. Choose from: {', '.join(CITIES)}")
    return [CITIES[k] for k in keys]
