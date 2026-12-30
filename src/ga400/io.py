"""Read and write Parquet through DuckDB, so no extra Parquet library is needed."""
from pathlib import Path

import duckdb
import pandas as pd


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("df", df)
    con.execute(f"COPY df TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    con.close()


def load(path: Path) -> pd.DataFrame:
    with duckdb.connect() as con:
        return con.execute(f"SELECT * FROM '{path.as_posix()}'").df()
