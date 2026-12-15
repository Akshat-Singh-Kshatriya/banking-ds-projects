-- Raw data mart: applications + credit-bureau extract + 12-month performance outcome
DROP SCHEMA IF EXISTS credit CASCADE;
CREATE SCHEMA credit;
SET search_path TO credit;

CREATE TABLE applicants (
    applicant_id        text PRIMARY KEY,
    application_date    date    NOT NULL,
    age                 int     NOT NULL CHECK (age BETWEEN 18 AND 75),
    employment_type     text    NOT NULL,
    employment_years    float8  NOT NULL,
    monthly_income      float8  NOT NULL CHECK (monthly_income > 0),
    residence_type      text    NOT NULL,
    dependents          int     NOT NULL,
    city_tier           text    NOT NULL,
    existing_customer   boolean NOT NULL,
    loan_purpose        text    NOT NULL,
    loan_amount         float8  NOT NULL CHECK (loan_amount > 0),
    tenure_months       int     NOT NULL,
    interest_rate       float8  NOT NULL,
    new_emi             float8  NOT NULL
);

CREATE TABLE bureau_accounts (
    account_id          text PRIMARY KEY,
    applicant_id        text NOT NULL REFERENCES applicants,
    account_type        text NOT NULL,
    months_since_open   int  NOT NULL,
    sanctioned_amount   float8 NOT NULL,
    current_balance     float8 NOT NULL,
    emi                 float8 NOT NULL,
    is_active           boolean NOT NULL
);

-- One row per account per month for the 24 months before the application (1 = most recent)
CREATE TABLE bureau_monthly (
    account_id          text NOT NULL REFERENCES bureau_accounts,
    applicant_id        text NOT NULL,
    months_before_app   int  NOT NULL CHECK (months_before_app BETWEEN 1 AND 24),
    dpd                 int  NOT NULL CHECK (dpd >= 0),
    balance             float8 NOT NULL,
    PRIMARY KEY (account_id, months_before_app)
);

CREATE TABLE bureau_enquiries (
    applicant_id        text NOT NULL REFERENCES applicants,
    days_before_app     int  NOT NULL,
    enquiry_purpose     text NOT NULL
);

-- Target: 90+ days past due within 12 months of disbursal
CREATE TABLE loan_outcomes (
    applicant_id        text PRIMARY KEY REFERENCES applicants,
    default_12m         smallint NOT NULL CHECK (default_12m IN (0, 1))
);

CREATE INDEX ON bureau_accounts (applicant_id);
CREATE INDEX ON bureau_monthly (applicant_id);
CREATE INDEX ON bureau_enquiries (applicant_id);
CREATE INDEX ON applicants (application_date);
