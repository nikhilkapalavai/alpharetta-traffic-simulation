"""Extract Georgia hourly counts from the US DOT TMAS volume file.

Input : 2025_TMAS_Volume.gdb (public domain, about 1.7 GB unzipped), see config.TMAS_URL
Output: data/raw/tmas_georgia.parquet, one row per station, direction, lane and day
"""
import argparse
import time

import pandas as pd
import pyogrio.raw

from .config import GEORGIA_FIPS, RAW
from .io import save


def extract(gdb: str, layer: str = "TMAS_2025_Volume") -> pd.DataFrame:
    meta, _, _, cols = pyogrio.raw.read(
        gdb, layer=layer, read_geometry=False, where=f"state_code = '{GEORGIA_FIPS}'")
    return pd.DataFrame(dict(zip(meta["fields"], cols)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gdb")
    t = time.time()
    df = extract(p.parse_args().gdb)
    save(df, RAW / "tmas_georgia.parquet")
    print(len(df), "Georgia rows,", df.station_id.nunique(), "stations,", round(time.time() - t), "s")
