"""
Synthetic data generator — Global Logistics Freight-Audit Operations.

Generates a fully fictional, privacy-safe dataset that mirrors the *shape* of a
real freight-audit / invoice-encoding operation at a multinational manufacturer,
without containing any real company, carrier, shipper, person, price, or
identifier. Every value is produced by this seeded script.

Simulated mechanics (so the analysis has genuine signal to find):
  1. A daily FIFO work queue per analyst -> encoding backlog emerges naturally
     when month-end volume spikes exceed team capacity.
  2. Analyst learning curves -> error rates, queries, and cycle times improve
     with tenure; one analyst joins mid-period (onboarding curve).
  3. Entity effects -> business units differ in document quality and in
     approval strictness (e.g. one entity adds a compliance review step).
  4. Approval-lag drivers -> transport mode, line-item count, document quality,
     invoice value, and rework (errors) each add days to approval.
  5. Parcel lane economics -> weight-banded pricing, fuel surcharges,
     accessorial charges, and a lane-optimization ("MRS") savings program whose
     adoption grows over the internship.

Usage:
    python src/generate_synthetic_data.py
Outputs land in data/synthetic/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Dimensions (all fictional)
# ---------------------------------------------------------------------------

ENTITIES = pd.DataFrame(
    [
        # entity_id, entity_name,                          region, hub_city,   country,        currency, fx_to_usd, doc_quality, approval_adder_days
        ("MPS-ANZ", "Meridian Power Systems ANZ",          "APAC", "Sydney",    "Australia",    "AUD", 0.66, 0.96, 0.2),
        ("MPS-SEA", "Meridian Power Systems SEA",          "APAC", "Singapore", "Singapore",    "SGD", 0.74, 0.97, 0.0),
        ("MPS-JPN", "Meridian Power Systems Japan",        "APAC", "Osaka",     "Japan",        "JPY", 0.0067, 0.95, 0.3),
        ("MPS-IND", "Meridian Power Systems India",        "APAC", "Pune",      "India",        "INR", 0.012, 0.94, 0.4),
        ("MPS-UKI", "Meridian Power Systems UK & Ireland", "EMEA", "Manchester","United Kingdom","GBP", 1.27, 0.93, 0.5),
        ("MPS-DAC", "Meridian Power Systems DACH",         "EMEA", "Munich",    "Germany",      "EUR", 1.08, 0.92, 1.8),  # strict compliance review
        ("MPS-IBE", "Meridian Power Systems Iberia",       "EMEA", "Valencia",  "Spain",        "EUR", 1.08, 0.82, 0.9),  # scanned/paper-heavy docs
        ("MPS-MEX", "Meridian Power Systems Americas",     "AMER", "Monterrey", "Mexico",       "MXN", 0.055, 0.88, 0.6),
    ],
    columns=["entity_id", "entity_name", "region", "hub_city", "country",
             "currency", "fx_to_usd", "doc_quality", "approval_adder_days"],
)

# Fictional carriers. Any resemblance to real companies is coincidental.
CARRIERS = pd.DataFrame(
    [
        ("CAR-01", "Kestrelway Air Cargo",        "AIR CARGO"),
        ("CAR-02", "Altamar Air & Sea",           "AIR CARGO"),
        ("CAR-03", "Bluewharf Container Lines",   "OCEAN FCL"),
        ("CAR-04", "Tidecrest Ocean Group",       "OCEAN FCL"),
        ("CAR-05", "Harbourlight Consolidators",  "OCEAN LCL"),
        ("CAR-06", "Quayside Freight Services",   "OCEAN LCL"),
        ("CAR-07", "Northgate Road Freight",      "TRUCKLOAD"),
        ("CAR-08", "Ironvale Haulage",            "TRUCKLOAD"),
        ("CAR-09", "Latitude Seven Logistics",    "LTL GROUND"),
        ("CAR-10", "Cobalt Customs Partners",     "CUSTOMS BROKERAGE"),
        ("CAR-11", "Peregrine Trade Brokers",     "CUSTOMS BROKERAGE"),
        ("CAR-12", "Windrose Forwarding Group",   "CUSTOMS BROKERAGE"),
        ("CAR-13", "Meridian 3PL Warehousing",    "WAREHOUSE"),
        ("CAR-14", "Sundial Express Parcel",      "PARCEL EXPRESS"),
        ("CAR-15", "Verdant Parcel Co",           "PARCEL EXPRESS"),
    ],
    columns=["carrier_id", "carrier_name", "primary_mode"],
)

ANALYSTS = pd.DataFrame(
    [
        # analyst_id, name,        start_date,   base_skill, learn_rate, daily_capacity_units
        ("INT-01", "A. Navarro",  "2026-01-05", 0.62, 0.60, 9.6),
        ("INT-02", "B. Salazar",  "2026-01-05", 0.72, 0.35, 8.9),
        ("INT-03", "K. Dimagiba", "2026-02-02", 0.55, 0.65, 9.3),  # joins 4 weeks in
        ("INT-04", "J. Reyes",    "2026-01-05", 0.66, 0.45, 11.2),  # highest volume, more early errors
    ],
    columns=["analyst_id", "analyst_name", "start_date", "base_skill",
             "learn_rate", "capacity"],
)
AUDITORS = ["M. Villanueva", "R. Ocampo"]

MODES = ["CUSTOMS BROKERAGE", "TRUCKLOAD", "OCEAN LCL", "OCEAN FCL",
         "LTL GROUND", "AIR CARGO", "WAREHOUSE"]
MODE_MIX = [0.30, 0.20, 0.14, 0.10, 0.10, 0.10, 0.06]           # invoice volume mix
MODE_DIFF = {  # P(EASY), P(MEDIUM), P(HARD)
    "CUSTOMS BROKERAGE": (0.25, 0.45, 0.30),
    "OCEAN LCL":         (0.40, 0.40, 0.20),
    "OCEAN FCL":         (0.50, 0.35, 0.15),
    "AIR CARGO":         (0.55, 0.30, 0.15),
    "TRUCKLOAD":         (0.70, 0.22, 0.08),
    "LTL GROUND":        (0.75, 0.20, 0.05),
    "WAREHOUSE":         (0.60, 0.30, 0.10),
}
MODE_ITEMS = {  # line-item count ~ 1 + Poisson(lam)
    "CUSTOMS BROKERAGE": 6.5, "OCEAN LCL": 4.5, "OCEAN FCL": 2.5,
    "AIR CARGO": 2.0, "TRUCKLOAD": 1.2, "LTL GROUND": 1.0, "WAREHOUSE": 2.2,
}
MODE_USD_MED = {  # median invoice value (USD), lognormal sigma 0.85
    "CUSTOMS BROKERAGE": 2200, "OCEAN LCL": 1800, "OCEAN FCL": 4500,
    "AIR CARGO": 3200, "TRUCKLOAD": 1400, "LTL GROUND": 600, "WAREHOUSE": 900,
}
MODE_APPROVAL_BASE = {  # base approval lag in business days
    "PARCEL EXPRESS": 1.2, "LTL GROUND": 1.6, "TRUCKLOAD": 1.8, "AIR CARGO": 2.0,
    "WAREHOUSE": 2.2, "OCEAN FCL": 2.6, "OCEAN LCL": 3.0, "CUSTOMS BROKERAGE": 4.2,
}
DIFF_UNITS = {"EASY": 1.0, "MEDIUM": 2.0, "HARD": 3.5}          # work units to encode
QUALITY_LEVELS = ["CLEAN", "BLURRY", "HANDWRITTEN", "MISSING PAGES"]
ERROR_TYPES = ["AMOUNT", "INFORMATION", "DUPLICATE ENTRY", "MISSING FIELD"]
ERROR_TYPE_P = [0.45, 0.40, 0.08, 0.07]
ROOT_CAUSES = ["SOURCE DOC UNCLEAR", "KEY-IN SLIP", "WRONG REFERENCE ROW",
               "RATE TABLE OUTDATED", "DUPLICATE SOURCE FILE"]

# ---------------------------------------------------------------------------
# 2. Calendar
# ---------------------------------------------------------------------------

START, END = "2026-01-05", "2026-06-26"          # operating period (drives fact scheduling)
HOLIDAYS = pd.to_datetime(["2026-04-02", "2026-04-03", "2026-05-01", "2026-06-12"])
BDAYS = pd.bdate_range(START, END, freq="C", holidays=HOLIDAYS)

# The date DIMENSION is deliberately wider than the operating period. Fact dates
# spill outside START..END (an invoice dated a few days before it is received, a
# parcel shipped the week before it is encoded), so the dimension must be a strict
# superset of every fact date or those rows fall into a "(Blank)" member in the
# Power BI model. It also spans FULL calendar years so DAX time-intelligence
# (TOTALYTD, SAMEPERIODLASTYEAR, DATEADD, PREVIOUSMONTH) behaves at the boundaries.
DIM_START, DIM_END = "2025-01-01", "2026-12-31"


def seasonal_factor(d: pd.Timestamp) -> float:
    """Volume multiplier: month-end push, quarter-end surge, holiday-week lull."""
    f = 1.0
    month_bdays = [x for x in BDAYS if x.month == d.month]
    if d in month_bdays[-3:]:
        f *= 1.55
    if d.month in (3, 6) and d in month_bdays[-4:]:
        f *= 1.25                                   # quarter-end on top
    if pd.Timestamp("2026-03-30") <= d <= pd.Timestamp("2026-04-01"):
        f *= 0.75                                   # pre-holiday slowdown
    return f


def add_bdays(d: pd.Timestamp, n: int) -> pd.Timestamp:
    """Date n business days after d (per the ops calendar)."""
    idx = BDAYS.searchsorted(d)
    j = min(idx + n, len(BDAYS) - 1)
    return BDAYS[j]


def tenure_weeks(analyst_row, d: pd.Timestamp) -> float:
    return max(0.0, (d - pd.Timestamp(analyst_row.start_date)).days / 7.0)


def skill(analyst_row, d: pd.Timestamp) -> float:
    """Skill in (0,1): base + gain saturating over ~8 weeks of tenure."""
    t = tenure_weeks(analyst_row, d)
    return min(0.99, analyst_row.base_skill
               + analyst_row.learn_rate * (1 - np.exp(-t / 8.0)) * 0.5)


# ---------------------------------------------------------------------------
# 3. Invoice arrivals + per-analyst FIFO encoding queue
# ---------------------------------------------------------------------------

def gen_invoice_arrivals() -> list[dict]:
    docs = []
    inv_seq = rng.integers(10_000, 99_999)
    for d in BDAYS:
        n = rng.poisson(23 * seasonal_factor(d))
        active = ANALYSTS[pd.to_datetime(ANALYSTS.start_date) <= d]
        for _ in range(n):
            mode = rng.choice(MODES, p=MODE_MIX)
            ent = ENTITIES.sample(1, random_state=rng.integers(1 << 30),
                                  weights=[14, 10, 9, 12, 9, 11, 10, 8]).iloc[0]
            carr_pool = CARRIERS[CARRIERS.primary_mode == mode]
            carr = carr_pool.sample(1, random_state=rng.integers(1 << 30)).iloc[0]
            diff = rng.choice(["EASY", "MEDIUM", "HARD"], p=MODE_DIFF[mode])
            q = ent.doc_quality
            quality = rng.choice(
                QUALITY_LEVELS,
                p=[q, (1 - q) * 0.45, (1 - q) * 0.25, (1 - q) * 0.30])
            analyst = active.sample(
                1, random_state=rng.integers(1 << 30),
                weights=active.capacity).iloc[0]
            inv_seq += rng.integers(1, 9)
            docs.append(dict(
                invoice_id=f"INV-{d:%y%m}-{inv_seq}",
                entity_id=ent.entity_id, carrier_id=carr.carrier_id,
                transport_mode=mode,
                direction=rng.choice(["INBOUND", "OUTBOUND"], p=[0.62, 0.38]),
                invoice_date=(d - pd.Timedelta(days=int(rng.integers(1, 6)))),
                date_received=d,
                analyst_id=analyst.analyst_id,
                difficulty=diff,
                input_quality=quality,
                line_items=1 + rng.poisson(MODE_ITEMS[mode]),
                units=DIFF_UNITS[diff],
            ))
    return docs


def run_encoding_queue(docs: list[dict]) -> None:
    """FIFO queue per analyst; capacity-constrained -> realistic backlog."""
    by_analyst: dict[str, list[dict]] = {a: [] for a in ANALYSTS.analyst_id}
    for doc in docs:
        by_analyst[doc["analyst_id"]].append(doc)
    for aid, queue in by_analyst.items():
        arow = ANALYSTS.set_index("analyst_id").loc[aid]
        queue.sort(key=lambda x: x["date_received"])
        i = 0
        for d in BDAYS:
            if pd.Timestamp(arow.start_date) > d:
                continue
            budget = arow.capacity * (0.62 + 0.62 * skill(arow, d)) \
                * rng.uniform(0.9, 1.1)
            while i < len(queue) and budget > 0:
                doc = queue[i]
                if doc["date_received"] > d:
                    break
                budget -= doc["units"]
                doc["date_encoded"] = d
                i += 1
        for doc in queue[i:]:                       # leftover at period end
            doc["date_encoded"] = pd.NaT


def enrich_invoices(docs: list[dict]) -> pd.DataFrame:
    ent_ix = ENTITIES.set_index("entity_id")
    arows = ANALYSTS.set_index("analyst_id")
    recs = []
    for doc in docs:
        ent = ent_ix.loc[doc["entity_id"]]
        arow = arows.loc[doc["analyst_id"]]
        enc = doc["date_encoded"]
        if pd.isna(enc):
            continue
        sk = skill(arow, enc)
        qmult = {"CLEAN": 1.0, "BLURRY": 1.7,
                 "HANDWRITTEN": 2.1, "MISSING PAGES": 2.6}[doc["input_quality"]]
        dmult = {"EASY": 1.0, "MEDIUM": 1.6, "HARD": 2.4}[doc["difficulty"]]
        p_err = min(0.5, 0.082 * (1.5 - sk) * qmult * dmult
                    * (1.25 if doc["analyst_id"] == "INT-04" else 1.0))
        has_error = rng.random() < p_err
        lam_q = 0.55 * (1.3 - sk) * dmult * (qmult ** 0.5)
        queries = min(int(rng.poisson(lam_q)), 4)

        usd = float(np.round(
            MODE_USD_MED[doc["transport_mode"]]
            * rng.lognormal(0.0, 0.85), 2))
        local = float(np.round(usd / ent.fx_to_usd, 2))

        lag = (MODE_APPROVAL_BASE[doc["transport_mode"]]
               + ent.approval_adder_days
               + 0.12 * (doc["line_items"] - 1)
               + {"CLEAN": 0, "BLURRY": 1.0,
                  "HANDWRITTEN": 1.6, "MISSING PAGES": 2.5}[doc["input_quality"]]
               + (1.2 if usd > 10_000 else 0)
               + (1.3 if usd > 50_000 else 0)
               + (3.5 if has_error else 0)
               + rng.lognormal(0, 0.45) - 1.0)
        lag_bd = max(1, int(np.round(lag)))
        appr = add_bdays(enc, lag_bd)
        if appr >= BDAYS[-1] and enc >= BDAYS[-12]:
            status, appr = "PENDING", pd.NaT
        else:
            status = "APPROVED"

        audited = rng.random() < (0.65 if has_error else 0.42)
        recs.append(dict(
            invoice_id=doc["invoice_id"], entity_id=doc["entity_id"],
            carrier_id=doc["carrier_id"], transport_mode=doc["transport_mode"],
            direction=doc["direction"],
            invoice_date=doc["invoice_date"].date(),
            date_received=doc["date_received"].date(),
            date_encoded=enc.date(),
            analyst_id=doc["analyst_id"],
            difficulty=doc["difficulty"], input_quality=doc["input_quality"],
            line_items=doc["line_items"], queries_raised=queries,
            has_error=int(has_error),
            error_type=rng.choice(ERROR_TYPES, p=ERROR_TYPE_P) if has_error else "N/A",
            amount_local=local, currency=ent.currency, amount_usd=usd,
            approval_status=status,
            date_approved=appr.date() if status == "APPROVED" else pd.NaT,
            audited=int(audited),
            auditor=rng.choice(AUDITORS) if audited else "N/A",
        ))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# 4. Parcels (weekly express-carrier billing files + MRS lane optimization)
# ---------------------------------------------------------------------------

ORIGINS = ["SZX", "PVG", "HKG", "TPE", "ICN", "NRT", "FRA", "MXP", "ORD", "MEM", "DXB"]
SA_NAMES = {"SZX": "SHENZHEN", "PVG": "SHANGHAI", "HKG": "HONG KONG",
            "TPE": "TAIPEI", "ICN": "SEOUL", "NRT": "TOKYO", "FRA": "FRANKFURT",
            "MXP": "MILAN", "ORD": "CHICAGO", "MEM": "MEMPHIS", "DXB": "DUBAI",
            "SYD": "SYDNEY", "SIN": "SINGAPORE", "KIX": "OSAKA", "PNQ": "PUNE",
            "MAN": "MANCHESTER", "MUC": "MUNICH", "VLC": "VALENCIA", "MTY": "MONTERREY"}
HUB_SA = {"MPS-ANZ": "SYD", "MPS-SEA": "SIN", "MPS-JPN": "KIX", "MPS-IND": "PNQ",
          "MPS-UKI": "MAN", "MPS-DAC": "MUC", "MPS-IBE": "VLC", "MPS-MEX": "MTY"}
ACCESSORIALS = ["REMOTE AREA DELIVERY", "ADDRESS CORRECTION", "DUTY TAX PROCESSING",
                "RESIDENTIAL DELIVERY", "OVERWEIGHT PIECE", "EXPORT DECLARATION",
                "DIRECT SIGNATURE", "BONDED STORAGE", "NON-STACKABLE PALLET",
                "SATURDAY DELIVERY", "ELEVATED RISK AREA", "CLEARANCE PAPERWORK"]

SHIPPER_POOL = [
    "Auric Components Mfg", "Trelis Automation Works", "Vantora Electronics",
    "Corvid Precision Tooling", "Helixon Materials", "Bramwell Industrial Supply",
    "Zephyr Thermal Products", "Ostara Battery Systems", "Nimbus Control Panels",
    "Ferrocline Metalworks", "Calder & Voss Instruments", "Aureate Cable Co",
    "Solent Drive Systems", "Pinnora Packaging", "Kite River Plastics",
    "Draymont Compressors", "Veldt Power Modules", "Isarco Switchgear",
    "Quenda Robotics", "Halcyon Test Labs",
]


def gen_parcels() -> pd.DataFrame:
    lane_base_cost, lane_savings = {}, {}
    recs = []
    wb = 500_000
    mondays = pd.date_range(START, END, freq="W-MON")
    for wk_i, monday in enumerate(mondays):
        adoption = 0.20 + 0.50 * (wk_i / max(1, len(mondays) - 1))   # MRS uptake grows
        n = rng.poisson(190 * (1.35 if monday.month in (3, 6) and monday.day >= 22 else 1.0))
        for _ in range(n):
            ent = ENTITIES.sample(1, random_state=rng.integers(1 << 30)).iloc[0]
            inbound = rng.random() < 0.7
            hub = HUB_SA[ent.entity_id]
            far = rng.choice(ORIGINS)
            o_sa, d_sa = (far, hub) if inbound else (hub, far)
            lane = f"{o_sa}-{d_sa}"
            carr = CARRIERS[CARRIERS.primary_mode == "PARCEL EXPRESS"].sample(
                1, random_state=rng.integers(1 << 30)).iloc[0]
            if lane not in lane_base_cost:
                lane_base_cost[lane] = rng.uniform(18, 42)
                lane_savings[lane] = (rng.uniform(0.08, 0.25)
                                      if rng.random() < 0.42 else 0.0)
            w = float(np.round(rng.lognormal(np.log(4.2), 1.05), 1))
            billed_w = float(np.round(max(w, w * rng.uniform(1.0, 1.35)), 1))
            per_kg = (3.4 if carr.carrier_id == "CAR-14" else 3.1) \
                * (0.82 if billed_w > 70 else 1.0)
            freight = float(np.round(lane_base_cost[lane] + per_kg * billed_w, 2))
            fuel = float(np.round(freight * rng.uniform(0.16, 0.22), 2))
            k_acc = rng.poisson(0.5)
            acc_types = list(rng.choice(ACCESSORIALS, size=min(k_acc, 3),
                                        replace=False)) if k_acc else []
            acc_amt = float(np.round(sum(rng.uniform(8, 60)
                                         for _ in acc_types), 2))
            total = float(np.round(freight + fuel + acc_amt, 2))

            has_mrs = lane_savings[lane] > 0
            mrs_est = float(np.round(freight * (1 - lane_savings[lane]), 2)) \
                if has_mrs else np.nan
            rerouted = bool(has_mrs and rng.random() < adoption)
            savings = float(np.round(freight - mrs_est, 2)) if has_mrs else 0.0

            ship = monday - pd.Timedelta(days=int(rng.integers(3, 9)))
            wb += rng.integers(3, 40)
            analyst = ANALYSTS[pd.to_datetime(ANALYSTS.start_date) <= monday]
            arow = analyst.sample(1, random_state=rng.integers(1 << 30),
                                  weights=analyst.capacity).iloc[0]
            enc = add_bdays(monday, int(rng.integers(0, 3)))
            recs.append(dict(
                parcel_id=f"PCL-{monday:%y%W}-{wb}",
                waybill_no=f"WB{wb:09d}",
                billing_entity=ent.entity_id, carrier_id=carr.carrier_id,
                direction="INBOUND" if inbound else "OUTBOUND",
                shipper=rng.choice(SHIPPER_POOL),
                origin_sa=o_sa, origin_sa_name=SA_NAMES[o_sa],
                dest_sa=d_sa, dest_sa_name=SA_NAMES[d_sa], lane=lane,
                ship_date=ship.date(),
                delivery_date=(ship + pd.Timedelta(days=int(rng.integers(2, 7)))).date(),
                billing_week=monday.date(), date_encoded=enc.date(),
                analyst_id=arow.analyst_id,
                actual_weight_kg=w, billed_weight_kg=billed_w,
                weight_band=">70KG" if billed_w > 70 else "<=70KG",
                freight_usd=freight, fuel_surcharge_usd=fuel,
                accessorial_count=len(acc_types),
                accessorial_types="|".join(acc_types) if acc_types else "N/A",
                accessorial_usd=acc_amt, total_billed_usd=total,
                mrs_lane_flag="YES" if has_mrs else "NO",
                mrs_est_cost_usd=mrs_est,
                mrs_potential_savings_usd=savings,
                rerouted_via_mrs=int(rerouted),
                realized_savings_usd=float(np.round(savings if rerouted else 0.0, 2)),
                audit_status=rng.choice(["APPROVED", "APPROVED", "APPROVED",
                                         "FLAGGED"], p=[0.55, 0.25, 0.15, 0.05]),
            ))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# 5. Audit log (QA sampling of encoded invoices)
# ---------------------------------------------------------------------------

def gen_audit_log(inv: pd.DataFrame) -> pd.DataFrame:
    aud = inv[inv.audited == 1].copy()
    recs = []
    for r in aud.itertuples():
        audit_date = add_bdays(pd.Timestamp(r.date_encoded),
                               int(rng.integers(2, 7)))
        caught = bool(r.has_error) and rng.random() < 0.9    # auditors catch 90%
        recs.append(dict(
            audit_id=f"AUD-{len(recs)+1:05d}", doc_type="INVOICE",
            doc_id=r.invoice_id, analyst_id=r.analyst_id, auditor=r.auditor,
            audit_date=audit_date.date(),
            is_accurate=int(not caught),
            error_type=r.error_type if caught else "N/A",
            root_cause=rng.choice(ROOT_CAUSES) if caught else "N/A",
            corrected_within_days=int(rng.integers(1, 4)) if caught else 0,
        ))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# 6. Run
# ---------------------------------------------------------------------------

def main() -> None:
    print("Generating synthetic freight-audit dataset (seed =", SEED, ")")
    docs = gen_invoice_arrivals()
    run_encoding_queue(docs)
    inv = enrich_invoices(docs)
    par = gen_parcels()
    audit = gen_audit_log(inv)

    # Full-calendar-year date dimension: unique, non-null, contiguous daily grain.
    # This is the ONLY table that should be flagged "Mark as Date Table" in Power BI.
    dim_date = pd.DataFrame({"date": pd.date_range(DIM_START, DIM_END, freq="D")})
    dim_date["year"] = dim_date.date.dt.year
    dim_date["quarter"] = "Q" + dim_date.date.dt.quarter.astype(str)
    dim_date["month_num"] = dim_date.date.dt.month          # sort key for month name
    dim_date["month"] = dim_date.date.dt.month_name()
    dim_date["month_year"] = dim_date.date.dt.strftime("%b %Y")
    dim_date["month_year_sort"] = (dim_date.date.dt.year * 100
                                   + dim_date.date.dt.month)  # sort key for month_year
    dim_date["iso_week"] = dim_date.date.dt.isocalendar().week.astype(int)
    dim_date["week_start"] = dim_date.date - pd.to_timedelta(
        dim_date.date.dt.weekday, unit="D")
    dim_date["day_name"] = dim_date.date.dt.day_name()
    dim_date["is_business_day"] = dim_date.date.isin(BDAYS)
    dim_date["is_holiday"] = dim_date.date.isin(HOLIDAYS)

    ENTITIES.drop(columns=["doc_quality", "approval_adder_days"]) \
        .to_csv(OUT / "dim_entity.csv", index=False)
    CARRIERS.to_csv(OUT / "dim_carrier.csv", index=False)
    ANALYSTS[["analyst_id", "analyst_name", "start_date"]] \
        .to_csv(OUT / "dim_analyst.csv", index=False)
    dim_date.to_csv(OUT / "dim_date.csv", index=False)
    inv.to_csv(OUT / "fact_invoices.csv", index=False)
    par.to_csv(OUT / "fact_parcels.csv", index=False)
    audit.to_csv(OUT / "fact_audit_log.csv", index=False)

    print(f"  fact_invoices : {len(inv):>6,} rows")
    print(f"  fact_parcels  : {len(par):>6,} rows")
    print(f"  fact_audit_log: {len(audit):>6,} rows")
    print("Done ->", OUT)


if __name__ == "__main__":
    main()
