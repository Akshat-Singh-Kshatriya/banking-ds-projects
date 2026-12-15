"""Download the public dataset (if missing), verify it, and build the feature table in SQL.

Run:  python -m churn.data
"""
import hashlib
import urllib.request

import duckdb
import pandas as pd

from churn.config import DATA_MD5, DATA_URL, RAW_CSV, SQL


def md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def ensure_raw() -> None:
    if not RAW_CSV.exists():
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, RAW_CSV)
    if md5(RAW_CSV) != DATA_MD5:
        raise ValueError(f"{RAW_CSV.name}: checksum does not match the Zenodo record")


def connect() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with raw_customers loaded."""
    ensure_raw()
    con = duckdb.connect()
    con.execute("CREATE TABLE raw_customers AS SELECT * FROM read_csv_auto(?, header = true)",
                [str(RAW_CSV)])
    return con


def label_audit(con) -> pd.DataFrame:
    return con.execute((SQL / "01_label_audit.sql").read_text()).df()


def build_features(con) -> pd.DataFrame:
    con.execute((SQL / "02_features.sql").read_text())
    return con.execute("SELECT * FROM features ORDER BY customer_id").df()


if __name__ == "__main__":
    c = connect()
    print(label_audit(c).to_string(index=False))
    f = build_features(c)
    print(f"\nRenewal-due customers: {len(f):,} | lapse rate {f['attrited'].mean():.1%}")
