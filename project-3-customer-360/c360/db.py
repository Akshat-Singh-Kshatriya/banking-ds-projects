"""PostgreSQL layer: load the customer mart with COPY, build SQL features, run analysis queries.

DATABASE_URL defaults to postgresql://postgres@localhost:5433/bankml; set your own (with password)
via the environment. C360_SCHEMA picks the schema (default c360).
"""
import io
import os
import re
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres@localhost:5433/bankml")
SCHEMA = os.getenv("C360_SCHEMA", "c360")


def connect():
    return psycopg.connect(DATABASE_URL, autocommit=True)


def sql_text(name: str, schema: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", schema):
        raise ValueError("invalid schema name")
    return (SQL_DIR / name).read_text(encoding="utf-8").replace("{schema}", schema)


def query_df(conn, sql: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _copy(conn, table: str, df: pd.DataFrame) -> None:
    buf = io.BytesIO(df.to_csv(index=False).encode())
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(df.columns)}) FROM STDIN WITH (FORMAT csv, HEADER true)") as cp:
        cp.write(buf.getvalue())


def build_sql_features(customers: pd.DataFrame, history: pd.DataFrame, schema: str = SCHEMA) -> pd.DataFrame:
    """Load raw tables, run sql/02_features.sql, return the feature table."""
    with connect() as conn:
        conn.execute(sql_text("01_schema.sql", schema))
        _copy(conn, f"{schema}.customers", customers)
        _copy(conn, f"{schema}.monthly_history", history)
        conn.execute(f"ANALYZE {schema}.customers; ANALYZE {schema}.monthly_history")
        conn.execute(sql_text("02_features.sql", schema))
        f = query_df(conn, f"SELECT * FROM {schema}.customer_features ORDER BY customer_id")
    for c in ["R", "F", "M", "months_net_outflow_6m"]:
        f[c] = f[c].astype(int)
    for c in ["balance_ratio_3v3", "balance_slope_6m", "credit_cv_6m"]:
        f[c] = pd.to_numeric(f[c]).astype(float)
    return f


def named_queries(schema: str = SCHEMA, file: str = "03_analysis.sql") -> dict[str, str]:
    parts = re.split(r"^-- name:\s*(\w+)\s*$", sql_text(file, schema), flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run_query(name: str, schema: str = SCHEMA, file: str = "03_analysis.sql") -> pd.DataFrame:
    with connect() as conn:
        return query_df(conn, named_queries(schema, file)[name])


DIGITAL_TABLES = ["app_users", "app_monthly", "loan_journeys", "loan_journey_events", "experiment_users"]


def load_digital(tables: dict[str, pd.DataFrame], schema: str = SCHEMA) -> None:
    """Create the digital tables (needs {schema}.customers loaded first) and COPY the data in."""
    with connect() as conn:
        conn.execute(sql_text("04_digital_schema.sql", schema))
        for name in DIGITAL_TABLES:
            _copy(conn, f"{schema}.{name}", tables[name])
            conn.execute(f"ANALYZE {schema}.{name}")
