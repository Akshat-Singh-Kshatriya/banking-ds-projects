"""The same applicant features as sql/02_features.sql, written with the PySpark DataFrame API.

Why both? Postgres is right for the data mart and ad-hoc analysis; Spark is what a
bank uses when the bureau history is billions of rows. tests/test_parity.py proves
the two implementations produce identical features.

Run:  python -m credit.spark_features      (needs Java 17+ and JAVA_HOME set)
"""
import sys
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

DATA = Path(__file__).resolve().parent.parent / "data"


def spark_session(app: str = "credit-features") -> SparkSession:
    return (SparkSession.builder.appName(app).master("local[*]")
            .config("spark.sql.shuffle.partitions", "16")
            .config("spark.driver.memory", "2g")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def read(spark: SparkSession, name: str, data_dir: Path = DATA) -> DataFrame:
    return spark.read.csv(str(data_dir / f"{name}.csv"), header=True, inferSchema=True)


def build_features(spark: SparkSession, data_dir: Path = DATA) -> DataFrame:
    apps = read(spark, "applicants", data_dir)
    acc = read(spark, "bureau_accounts", data_dir).withColumn("is_active", F.col("is_active").cast("boolean"))
    mon = read(spark, "bureau_monthly", data_dir)
    enq = read(spark, "bureau_enquiries", data_dir)
    out = read(spark, "loan_outcomes", data_dir)

    active = F.col("is_active")
    card = active & (F.col("account_type") == "Credit card")
    acct = acc.groupBy("applicant_id").agg(
        F.count("*").alias("n_accounts"),
        F.sum(active.cast("int")).alias("n_active_accounts"),
        F.max("months_since_open").alias("credit_vintage_months"),
        F.sum(F.when(active, F.col("current_balance"))).alias("total_outstanding"),
        F.sum(F.when(active, F.col("emi"))).alias("existing_emi"),
        F.sum(F.when(card, F.col("current_balance"))).alias("cc_balance"),
        F.sum(F.when(card, F.col("sanctioned_amount"))).alias("cc_limit"),
        F.sum((active & F.col("account_type").isin("Personal loan", "Consumer durable")).cast("int"))
         .alias("n_unsecured_active"),
    )

    mob = F.col("months_before_app")
    delinq = mon.groupBy("applicant_id").agg(
        F.max(F.when(mob <= 6, F.col("dpd"))).alias("max_dpd_6m"),
        F.max(F.when(mob <= 12, F.col("dpd"))).alias("max_dpd_12m"),
        F.max("dpd").alias("max_dpd_24m"),
        F.sum(((F.col("dpd") >= 30) & (mob <= 12)).cast("int")).alias("n_30plus_12m"),
        F.min(F.when(F.col("dpd") > 0, mob)).alias("months_since_last_delinq"),
        (F.sum(F.when(mob == 1, F.col("balance"))) / F.sum(F.when(mob == 7, F.col("balance")))).alias("balance_growth_6m"),
    )

    w = Window.partitionBy("account_id").orderBy(F.col("months_before_app").desc())
    roll = (mon.withColumn("prev_dpd", F.lag("dpd").over(w))
               .groupBy("applicant_id")
               .agg(F.sum(((F.col("dpd") > F.col("prev_dpd")) & (mob <= 12)).cast("int")).alias("n_roll_forward_12m")))

    enquiries = enq.groupBy("applicant_id").agg(
        F.sum((F.col("days_before_app") <= 90).cast("int")).alias("enquiries_3m"),
        F.sum((F.col("days_before_app") <= 180).cast("int")).alias("enquiries_6m"),
    )

    df = (apps.join(acct, "applicant_id", "left").join(delinq, "applicant_id", "left")
              .join(roll, "applicant_id", "left").join(enquiries, "applicant_id", "left")
              .join(out, "applicant_id", "inner"))
    z = lambda c: F.coalesce(F.col(c), F.lit(0))
    return df.select(
        "applicant_id", "application_date", "age", "employment_type", "employment_years", "monthly_income",
        "residence_type", "dependents", "city_tier", F.col("existing_customer").cast("boolean").cast("int").alias("existing_customer"),
        "loan_purpose", "loan_amount", "tenure_months", "interest_rate",
        (F.col("loan_amount") / F.col("monthly_income")).alias("loan_to_income"),
        ((z("existing_emi") + F.col("new_emi")) / F.col("monthly_income")).alias("foir"),
        z("n_accounts").alias("n_accounts"), z("n_active_accounts").alias("n_active_accounts"),
        z("n_unsecured_active").alias("n_unsecured_active"), "credit_vintage_months",
        (z("total_outstanding") / F.col("monthly_income")).alias("outstanding_to_income"),
        (F.col("cc_balance") / F.when(F.col("cc_limit") != 0, F.col("cc_limit"))).alias("cc_utilization"),
        z("max_dpd_6m").alias("max_dpd_6m"), z("max_dpd_12m").alias("max_dpd_12m"),
        z("max_dpd_24m").alias("max_dpd_24m"), z("n_30plus_12m").alias("n_30plus_12m"),
        "months_since_last_delinq", "balance_growth_6m",
        z("n_roll_forward_12m").alias("n_roll_forward_12m"),
        z("enquiries_3m").alias("enquiries_3m"), z("enquiries_6m").alias("enquiries_6m"),
        F.col("n_accounts").isNull().cast("int").alias("thin_file"),
        "default_12m",
    )


if __name__ == "__main__":
    t0 = time.time()
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    feats = build_features(spark)
    pdf = feats.toPandas()  # small result (one row per applicant); avoids needing Hadoop winutils on Windows
    pdf.to_parquet(DATA / "features_spark.parquet", index=False)
    print(f"{len(pdf):,} rows x {pdf.shape[1]} features in {time.time() - t0:.1f}s -> data/features_spark.parquet",
          file=sys.stderr)
    spark.stop()
