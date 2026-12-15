"""PySpark features must equal the PostgreSQL features (needs Java 17+, JAVA_HOME and the DB)."""
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from credit.db import DATA_DIR

TEXT = {"employment_type", "residence_type", "city_tier", "loan_purpose"}
java = os.environ.get("JAVA_HOME") or shutil.which("java")


def _db_ready():
    try:
        from credit.db import connect
        with connect() as c:
            return c.execute("SELECT to_regclass('credit.applicant_features')").fetchone()[0] is not None
    except Exception:
        return False


@pytest.mark.skipif(not java or not _db_ready(), reason="needs Java + Postgres feature table")
def test_spark_matches_postgres():
    from credit.db import connect, query_df
    from credit.spark_features import build_features, spark_session

    spark = spark_session("parity-test")
    spark.sparkContext.setLogLevel("ERROR")
    try:
        sp = build_features(spark, DATA_DIR).toPandas()
    finally:
        spark.stop()
    with connect() as c:
        pg = query_df(c, "SELECT * FROM credit.applicant_features")

    sp, pg = sp.set_index("applicant_id").sort_index(), pg.set_index("applicant_id").sort_index()
    assert list(sp.index) == list(pg.index)
    assert set(sp.columns) == set(pg.columns)
    for col in pg.columns:
        a, b = pg[col], sp[col]
        if col == "application_date":
            assert (pd.to_datetime(a) == pd.to_datetime(b)).all()
        elif col in TEXT:
            assert (a.fillna("") == b.fillna("")).all(), col
        else:
            a, b = pd.to_numeric(a).astype(float), pd.to_numeric(b).astype(float)
            assert (a.isna() == b.isna()).all(), f"{col}: NULL mismatch"
            assert np.allclose(a.fillna(0), b.fillna(0), rtol=1e-9, atol=1e-9), col
