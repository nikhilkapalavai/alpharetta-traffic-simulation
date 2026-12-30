"""Shared settings: paths, stations and dates."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DB = ROOT / "data" / "ga400.duckdb"

# Alpharetta, near GA 400 at Old Milton Parkway
LAT, LON = 34.075, -84.27
TZ = "America/New_York"

# US DOT Travel Monitoring Analysis System, hourly volumes (public domain)
TMAS_ITEM = "5a9462b519854ec6a2334b3c0bdfc3c1"
TMAS_URL = f"https://www.arcgis.com/sharing/rest/content/items/{TMAS_ITEM}/data"
GEORGIA_FIPS = "13"
