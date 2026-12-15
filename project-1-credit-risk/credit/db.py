"""PostgreSQL helpers: connection, bulk load with COPY, run .sql files, query into pandas.

Connection string comes from DATABASE_URL, e.g.
    postgresql://postgres:<password>@localhost:5432/bankml
Set PGPASSWORD (or put it in the URL) yourself; nothing is hard-coded.
"""
import os
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR, DATA_DIR = ROOT / "sql", ROOT / "data"
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres@localhost:5433/bankml")
TABLES = ["applicants", "bureau_accounts", "bureau_monthly", "bureau_enquiries", "loan_outcomes"]  # FK order


def connect() -> psycopg.Connection:
    return psycopg.connect(DATABASE_URL, autocommit=True)


def run_sql_file(conn: psycopg.Connection, name: str) -> None:
    conn.execute((SQL_DIR / name).read_text(encoding="utf-8"))


def copy_csv(conn: psycopg.Connection, table: str, path: Path) -> None:
    """COPY is the fastest way to bulk-load Postgres (~1.4M rows in seconds)."""
    with conn.cursor() as cur, cur.copy(f"COPY credit.{table} FROM STDIN WITH (FORMAT csv, HEADER true)") as cp, \
            open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            cp.write(chunk)


def query_df(conn: psycopg.Connection, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def build_database(data_dir: Path = DATA_DIR) -> dict:
    """Create schema, load raw tables, build the feature table. Returns row counts."""
    with connect() as conn:
        run_sql_file(conn, "01_schema.sql")
        for t in TABLES:
            copy_csv(conn, t, data_dir / f"{t}.csv")
        conn.execute("ANALYZE")
        run_sql_file(conn, "02_features.sql")
        return {t: conn.execute(f"SELECT COUNT(*) FROM credit.{t}").fetchone()[0]
                for t in TABLES + ["applicant_features"]}


if __name__ == "__main__":
    for t, n in build_database().items():
        print(f"credit.{t:20s} {n:>10,}")
