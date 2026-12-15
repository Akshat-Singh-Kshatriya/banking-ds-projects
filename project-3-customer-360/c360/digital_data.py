"""Synthetic digital-banking data that joins to the customer base.

  app_users            who registered on the mobile app, when, on which platform
  app_monthly          monthly sessions of each registered user (for MAU and cohort retention)
  loan_journeys        digital personal-loan applications: device, source channel, amount requested
  loan_journey_events  one row per funnel step reached (offer viewed ... disbursed), with timestamps
  experiment_users     A/B test on 40,000 app users: personalised pre-approved loan banner vs generic banner

Built-in stories the analysis should rediscover (as in a real bank's data):
  * Web KYC and Tier-2 cities drop off far more at the KYC step (document upload / video-KYC friction)
  * an app release broke e-sign on iOS for two months (visible only in the month x device trend)
  * an onboarding redesign 6 months ago lifted retention of later app cohorts
  * the personalised banner works, mainly for engaged users; it does not raise complaints
"""
import numpy as np
import pandas as pd

STEPS = ["offer_viewed", "eligibility_checked", "kyc_completed", "offer_accepted", "esign_completed", "disbursed"]
SOURCES = ["App banner", "SMS link", "Website", "RM referral"]


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _logit(p):
    return np.log(p / (1 - p))


def app_usage(cust: pd.DataFrame, months: list[str], rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    n, M = len(cust), len(months)
    age, dig = cust["age"].to_numpy(), cust["digital_logins_30d"].to_numpy()
    sal, inc = cust["salary_credit"].to_numpy().astype(bool), cust["monthly_income"].to_numpy()
    registered = rng.random(n) < _sig(-0.3 + 0.07 * dig - 0.035 * (age - 35) + 0.4 * sal)
    w = np.linspace(1, 1.8, M)
    reg_m = rng.choice(M, n, p=w / w.sum())                                     # adoption is growing
    platform = np.where(rng.random(n) < _sig(-1.6 + 0.9 * np.log(inc / 50_000)), "iOS", "Android")
    engagement = -0.1 + 0.05 * dig - 0.02 * (age - 35) + 0.3 * sal + rng.normal(0, 0.7, n)

    rows = []
    for k in range(M):                                                          # k = months since registration
        live = registered & (reg_m + k < M)
        logit = engagement - 0.6 * np.log1p(k) + 0.6 * (reg_m >= M - 6)          # onboarding redesign 6 months ago
        active = live & ((k == 0) | (rng.random(n) < _sig(logit)))
        i = np.flatnonzero(active)
        rows.append(pd.DataFrame({"customer_id": cust["customer_id"].to_numpy()[i],
                                  "month": np.array(months)[reg_m[i] + k],
                                  "sessions": 1 + rng.poisson(np.clip(3 * np.exp(engagement[i] * 0.6), 0.5, 40))}))
    users = pd.DataFrame({"customer_id": cust["customer_id"], "registered": registered,
                          "registered_month": np.where(registered, np.array(months)[reg_m], None),
                          "platform": np.where(registered, platform, None)})
    return users, pd.concat(rows, ignore_index=True)


def loan_journeys(cust: pd.DataFrame, users: pd.DataFrame, months: list[str], rng, n: int = 6000):
    M = len(months)
    pick = rng.choice(len(cust), n)
    c = cust.iloc[pick].reset_index(drop=True)
    u = users.set_index("customer_id").loc[c["customer_id"]].reset_index()
    m_idx = rng.integers(0, M, n)
    start = (pd.PeriodIndex(np.array(months)[m_idx], freq="M").to_timestamp()
             + pd.to_timedelta(rng.uniform(0, 28 * 24 * 60, n), unit="m"))
    device = np.where(u["registered"].to_numpy(), u["platform"].fillna("Android").to_numpy(), "Web")
    device = np.where(rng.random(n) < 0.15, "Web", device)                       # some app users still use web
    source = rng.choice(SOURCES, n, p=[0.40, 0.25, 0.20, 0.15])
    amount = (c["monthly_income"].to_numpy() * rng.uniform(2, 8, n)).round(-3).clip(50_000, 15_00_000)

    tier, age, inc = c["city_tier"].to_numpy(), c["age"].to_numpy(), c["monthly_income"].to_numpy()
    base = _logit(np.array([0.70, 0.62, 0.80, 0.85, 0.93]))
    adj = np.zeros((n, 5))
    adj[:, 0] += 0.5 * (source == "RM referral") - 0.3 * (source == "SMS link")
    adj[:, 1] += (-1.6 * (inc < 25_000) - 0.9 * (device == "Web") - 0.5 * (tier == "Tier 2")   # eligibility + KYC
                  - 0.5 * (age > 50) + 0.4 * (source == "RM referral"))
    adj[:, 2] += 0.5 * (inc > 80_000) - 0.2 * (source == "SMS link")                          # price sensitivity
    ios_bug = (device == "iOS") & np.isin(m_idx, [M - 5, M - 4])                               # broken release
    adj[:, 3] += -2.2 * ios_bug - 0.3 * (device == "Web")
    adj[:, 4] += -0.3 * (tier == "Tier 2")
    cont = rng.random((n, 5)) < _sig(base + adj)
    reached = 1 + np.cumprod(cont, axis=1).sum(axis=1)                          # number of steps reached (1..6)

    gaps = rng.lognormal(np.log([3, 12, 4, 6, 90]), 0.6, (n, 5))                # minutes between steps
    ts = start.to_numpy()[:, None] + np.concatenate([np.zeros((n, 1)), np.cumsum(gaps, 1)], 1).astype("timedelta64[m]")
    jid = np.array([f"J{i:06d}" for i in range(n)])
    journeys = pd.DataFrame({"journey_id": jid, "customer_id": c["customer_id"], "started_at": start,
                             "device": device, "source": source, "requested_amount": amount})
    ev = [pd.DataFrame({"journey_id": jid[reached > s], "step_no": s + 1, "step": STEPS[s],
                        "event_ts": ts[reached > s, s]}) for s in range(6)]
    events = pd.concat(ev, ignore_index=True).sort_values(["journey_id", "step_no"]).reset_index(drop=True)
    events["event_ts"] = pd.to_datetime(events["event_ts"]).dt.round("s")
    journeys["started_at"] = journeys["started_at"].dt.round("s")
    return journeys, events


def experiment(rng, n: int = 40_000, start: str | None = None) -> pd.DataFrame:
    """A/B test: personalised pre-approved loan banner (treatment) vs generic banner (control), 21 days."""
    engagement = rng.choice(["low", "medium", "high"], n, p=[0.45, 0.35, 0.20])
    tier = rng.choice(["Metro", "Tier 1", "Tier 2"], n, p=[0.55, 0.3, 0.15])
    age_band = rng.choice(["21-30", "31-45", "46-60"], n, p=[0.35, 0.45, 0.20])
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    t = variant == "treatment"
    hi, med = engagement == "high", engagement == "medium"
    p_click = _sig(-2.9 + 0.8 * hi + 0.4 * med + 0.45 * t)
    p_disb = _sig(-4.1 + 0.9 * hi + 0.45 * med - 0.25 * (tier == "Tier 2") + t * (0.05 + 0.3 * med + 0.45 * hi))
    p_complaint = _sig(_logit(0.003) + 0.03 * t)                               # guardrail: no real change
    disbursed = rng.random(n) < p_disb
    return pd.DataFrame({
        "user_id": [f"E{i:06d}" for i in range(n)], "variant": variant, "engagement": engagement,
        "city_tier": tier, "age_band": age_band,
        "clicked": (rng.random(n) < p_click) | disbursed, "disbursed": disbursed,
        "loan_amount": np.where(disbursed, rng.lognormal(np.log(3_00_000), 0.5, n).round(-3), 0.0),
        "complained": rng.random(n) < p_complaint})


def generate_digital(cust: pd.DataFrame, history: pd.DataFrame, seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months = sorted(history["month"].unique())
    users, monthly = app_usage(cust, months, rng)
    journeys, events = loan_journeys(cust, users, months, rng)
    return {"app_users": users, "app_monthly": monthly, "loan_journeys": journeys,
            "loan_journey_events": events,
            "experiment_users": experiment(np.random.default_rng(seed + 2))}  # own stream: independent of the rest
