"""Run the SQL files. Quality checks must return no rows; the jam query must match the Python label."""
import duckdb

from .config import ROOT
from .jams import label


def statements(name: str) -> list:
    text = (ROOT / "sql" / name).read_text(encoding="utf-8")
    text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("--"))
    return [s for s in text.replace("'data/", f"'{ROOT.as_posix()}/data/").split(";") if s.strip()]


def main() -> None:
    with duckdb.connect() as con:
        for i, q in enumerate(statements("quality_checks.sql"), 1):
            n = len(con.execute(q).fetchall())
            print(f"check {i}: {'ok' if n == 0 else f'{n} problem rows'}")
        j = con.execute(statements("morning_jams.sql")[0]).df().set_index("day").jammed
    py = label().jam
    same = (j.reindex(py.index).astype(int) == py).all()
    print("SQL and Python jam labels agree:", bool(same), "on", len(py), "days")


if __name__ == "__main__":
    main()
