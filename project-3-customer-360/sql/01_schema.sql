-- Customer 360 data mart. {schema} is replaced at run time (c360 by default, c360_test in tests).
DROP SCHEMA IF EXISTS {schema} CASCADE;
CREATE SCHEMA {schema};

CREATE TABLE {schema}.customers (
    customer_id          int PRIMARY KEY,
    customer_code        text UNIQUE NOT NULL,
    age                  int NOT NULL,
    occupation           text NOT NULL,
    city_tier            text NOT NULL,
    branch               text NOT NULL,
    rm_id                text NOT NULL,
    monthly_income       float8 NOT NULL,
    tenure_months        int NOT NULL,
    salary_credit        boolean NOT NULL,
    avg_balance          float8 NOT NULL,
    balance_trend_3m     float8 NOT NULL,
    last_txn_days        int NOT NULL,
    txn_count_90d        int NOT NULL,
    txn_value_90d        float8 NOT NULL,
    digital_logins_30d   int NOT NULL,
    upi_txn_30d          int NOT NULL,
    card_spend_30d       float8 NOT NULL,
    complaints_90d       int NOT NULL,
    do_not_contact       boolean NOT NULL,
    has_fd               boolean NOT NULL,
    has_credit_card      boolean NOT NULL,
    has_personal_loan    boolean NOT NULL,
    has_home_loan        boolean NOT NULL,
    has_mutual_fund      boolean NOT NULL,
    has_insurance        boolean NOT NULL,
    n_products           int NOT NULL,
    -- outcomes observed in the following quarter (labels)
    y_fd                 boolean NOT NULL,
    y_credit_card        boolean NOT NULL,
    y_personal_loan      boolean NOT NULL,
    y_churn              boolean NOT NULL
);

CREATE TABLE {schema}.monthly_history (
    customer_id   int  NOT NULL REFERENCES {schema}.customers,
    month         text NOT NULL,            -- 'YYYY-MM'
    end_balance   float8 NOT NULL,
    credits       float8 NOT NULL,
    debits        float8 NOT NULL,
    PRIMARY KEY (customer_id, month)
);
