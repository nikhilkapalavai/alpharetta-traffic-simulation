"""Turn wide TMAS rows into tidy hourly counts for the stations this project uses."""
import duckdb

from .config import PROCESSED, RAW

# TMAS station id -> (short name, description, role)
STATIONS = {
    "109": ("alpharetta", "GA 400 north of Mansell Rd, Alpharetta (GDOT 121-0458)", "target"),
    "368": ("buckhead", "GA 400 south of Windsor Pkwy, Atlanta (GDOT 121-0456)", "neighbor"),
    "269": ("old_alabama", "Old Alabama Rd west of Nesbit Ferry Rd (GDOT 121-0863)", "neighbor"),
    "230": ("sr92", "SR 92 / Woodstock Rd east of Mabry Rd (GDOT 121-0795)", "neighbor"),
}
DIRECTION = {1: "N", 3: "E", 5: "S", 7: "W"}  # Traffic Monitoring Guide codes


def build() -> int:
    hours = ", ".join(f"hour_{h:02d}" for h in range(24))
    names = " ".join(f"WHEN '{k}' THEN '{v[0]}'" for k, v in STATIONS.items())
    dirs = " ".join(f"WHEN {k} THEN '{v}'" for k, v in DIRECTION.items())
    ids = ", ".join(f"'{k}'" for k in STATIONS)
    out = PROCESSED / "hourly_counts.parquet"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.execute(f"""
        COPY (
          WITH long AS (
            UNPIVOT (SELECT * FROM '{(RAW / 'tmas_georgia.parquet').as_posix()}'
                     WHERE ltrim(station_id, '0') IN ({ids}))
            ON {hours} INTO NAME h VALUE vehicles)
          SELECT CASE ltrim(station_id, '0') {names} END AS station,
                 CASE travel_dir {dirs} END AS direction,
                 travel_lane AS lane,
                 make_timestamp(year_record, month_record, day_record, CAST(right(h, 2) AS INT), 0, 0) AS ts,
                 CAST(vehicles AS INT) AS vehicles
          FROM long ORDER BY station, direction, ts, lane
        ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
        return con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]


if __name__ == "__main__":
    print(build(), "rows")
