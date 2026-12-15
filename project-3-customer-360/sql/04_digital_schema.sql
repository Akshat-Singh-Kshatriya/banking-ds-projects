-- Digital banking tables (mobile app usage, digital loan journeys, A/B test). Joins to {schema}.customers.
DROP TABLE IF EXISTS {schema}.experiment_users, {schema}.loan_journey_events, {schema}.loan_journeys,
                     {schema}.app_monthly, {schema}.app_users CASCADE;

CREATE TABLE {schema}.app_users (
    customer_id       int PRIMARY KEY REFERENCES {schema}.customers,
    registered        boolean NOT NULL,
    registered_month  text,                       -- 'YYYY-MM', NULL if never registered
    platform          text CHECK (platform IN ('Android', 'iOS'))
);

CREATE TABLE {schema}.app_monthly (
    customer_id  int  NOT NULL REFERENCES {schema}.app_users,
    month        text NOT NULL,
    sessions     int  NOT NULL CHECK (sessions > 0),
    PRIMARY KEY (customer_id, month)
);

CREATE TABLE {schema}.loan_journeys (
    journey_id        text PRIMARY KEY,
    customer_id       int  NOT NULL REFERENCES {schema}.customers,
    started_at        timestamp NOT NULL,
    device            text NOT NULL,              -- Android / iOS / Web
    source            text NOT NULL,              -- App banner / SMS link / Website / RM referral
    requested_amount  float8 NOT NULL
);

CREATE TABLE {schema}.loan_journey_events (
    journey_id  text NOT NULL REFERENCES {schema}.loan_journeys,
    step_no     int  NOT NULL CHECK (step_no BETWEEN 1 AND 6),
    step        text NOT NULL,
    event_ts    timestamp NOT NULL,
    PRIMARY KEY (journey_id, step_no)
);
CREATE INDEX ON {schema}.loan_journey_events (step_no);

CREATE TABLE {schema}.experiment_users (
    user_id      text PRIMARY KEY,
    variant      text NOT NULL CHECK (variant IN ('control', 'treatment')),
    engagement   text NOT NULL,
    city_tier    text NOT NULL,
    age_band     text NOT NULL,
    clicked      boolean NOT NULL,
    disbursed    boolean NOT NULL,
    loan_amount  float8 NOT NULL,
    complained   boolean NOT NULL
);
