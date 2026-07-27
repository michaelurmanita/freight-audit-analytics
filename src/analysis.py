"""
Operations analysis — Global Logistics Freight-Audit (synthetic data).

Reads data/synthetic/, computes the KPI layer, fits an approval-lag driver
model, and writes:
  * reports/figures/*.png   - charts embedded in the README / notebook
  * data/processed/*.csv    - tidy aggregates ready for Power BI / further work
  * reports/summary_kpis.json - headline numbers used in the README

Run:  python src/analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "reports" / "figures"
for p in (PROC, FIGS):
    p.mkdir(parents=True, exist_ok=True)

# -- shared style ------------------------------------------------------------
C = dict(blue="#1f5da8", teal="#1ba39a", amber="#e8a13d", red="#c8503c",
         slate="#5b6470", green="#4c9a52", purple="#7b5ca8", grey="#c9ced6")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.family": "DejaVu Sans",
})

HOLIDAYS = ["2026-04-02", "2026-04-03", "2026-05-01", "2026-06-12"]


def bdays(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Vectorised business-day difference (NaN-safe)."""
    a64 = a.values.astype("datetime64[D]")
    b64 = b.values.astype("datetime64[D]")
    out = np.full(len(a), np.nan)
    ok = ~(pd.isna(a) | pd.isna(b))
    out[ok] = np.busday_count(a64[ok], b64[ok], holidays=HOLIDAYS)
    return out


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
inv = pd.read_csv(DATA / "fact_invoices.csv",
                  parse_dates=["invoice_date", "date_received",
                               "date_encoded", "date_approved"])
par = pd.read_csv(DATA / "fact_parcels.csv",
                  parse_dates=["ship_date", "delivery_date",
                               "billing_week", "date_encoded"])
audit = pd.read_csv(DATA / "fact_audit_log.csv", parse_dates=["audit_date"])
ent = pd.read_csv(DATA / "dim_entity.csv")
car = pd.read_csv(DATA / "dim_carrier.csv")
ana = pd.read_csv(DATA / "dim_analyst.csv")

inv["encode_lag_bd"] = bdays(inv.date_received, inv.date_encoded)
inv["approval_lag_bd"] = bdays(inv.date_encoded, inv.date_approved)
inv["week"] = inv.date_encoded - pd.to_timedelta(inv.date_encoded.dt.weekday, "D")
inv["recv_week"] = inv.date_received - pd.to_timedelta(inv.date_received.dt.weekday, "D")
par["week"] = par.billing_week

ent_name = ent.set_index("entity_id").entity_name.str.replace(
    "Meridian Power Systems ", "MPS ", regex=False)
car_name = car.set_index("carrier_id").carrier_name


# ---------------------------------------------------------------------------
# Fig 1 — weekly throughput vs backlog
# ---------------------------------------------------------------------------
def fig_weekly_volume_backlog() -> pd.DataFrame:
    wk_inv = inv.groupby("week").size().rename("invoices")
    wk_par = par.groupby("week").size().rename("parcels")
    wk = pd.concat([wk_inv, wk_par], axis=1).fillna(0).sort_index()

    days = pd.date_range(inv.date_received.min(), inv.date_encoded.max())
    backlog = pd.Series(
        [( (inv.date_received <= d) & (inv.date_encoded > d) ).sum() for d in days],
        index=days, name="backlog")
    wk_bk = backlog.resample("W-MON", label="left", closed="left").mean()

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.bar(wk.index, wk.invoices, width=5.2, color=C["blue"], label="Invoices encoded")
    ax.bar(wk.index, wk.parcels, width=5.2, bottom=wk.invoices,
           color=C["teal"], label="Parcels encoded")
    ax2 = ax.twinx()
    ax2.plot(wk_bk.index, wk_bk.values, color=C["red"], lw=2,
             marker="o", ms=3, label="Avg open encoding backlog")
    ax2.set_ylabel("Backlog (open invoices)", color=C["red"])
    ax2.tick_params(axis="y", colors=C["red"])
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.set_title("Weekly encoding throughput vs. backlog — Q1 crunch cleared by Q2")
    ax.set_ylabel("Documents encoded / week")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "01_weekly_volume_backlog.png")
    plt.close(fig)
    return wk.join(wk_bk)


# ---------------------------------------------------------------------------
# Fig 2 — analyst learning curves
# ---------------------------------------------------------------------------
def fig_learning_curves() -> pd.DataFrame:
    g = (inv.groupby(["analyst_id", "week"])
            .agg(docs=("invoice_id", "count"),
                 err=("has_error", "mean"),
                 zero_q=("queries_raised", lambda s: (s == 0).mean()))
            .reset_index())
    palette = {"INT-01": C["blue"], "INT-02": C["teal"],
               "INT-03": C["purple"], "INT-04": C["amber"]}
    names = ana.set_index("analyst_id").analyst_name

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for aid, sub in g.groupby("analyst_id"):
        sub = sub.sort_values("week")
        axes[0].plot(sub.week, sub.err.rolling(4, min_periods=2).mean() * 100,
                     color=palette[aid], lw=1.8, label=names[aid])
        axes[1].plot(sub.week, sub.zero_q.rolling(4, min_periods=2).mean() * 100,
                     color=palette[aid], lw=1.8)
    axes[0].set_title("Error rate (4-wk rolling)")
    axes[0].set_ylabel("% of entries with an error")
    axes[1].set_title("Independence — entries needing zero queries")
    axes[1].set_ylabel("% encoded without escalation")
    for ax in axes:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.tick_params(axis="x", rotation=25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Analyst learning curves — quality and autonomy improve with tenure",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "02_learning_curves.png")
    plt.close(fig)
    return g


# ---------------------------------------------------------------------------
# Fig 3 — approval cycle time by entity
# ---------------------------------------------------------------------------
def fig_entity_approval() -> pd.DataFrame:
    ap = inv[inv.approval_status == "APPROVED"]
    g = (ap.groupby("entity_id")
           .agg(avg_days=("approval_lag_bd", "mean"),
                p50=("approval_lag_bd", "median"),
                fast=("approval_lag_bd", lambda s: (s <= 3).mean()),
                n=("invoice_id", "count"))
           .join(ent_name).sort_values("avg_days"))

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bars = ax.barh(g.entity_name, g.avg_days, color=C["blue"], height=0.62)
    bars[-1].set_color(C["red"]); bars[-2].set_color(C["amber"])
    for y, (d, f) in enumerate(zip(g.avg_days, g.fast)):
        ax.text(d + 0.08, y, f"{d:.1f}d   ({f:.0%} \u2264 3d)", va="center", fontsize=8.5)
    ax.set_xlim(0, g.avg_days.max() * 1.32)
    ax.set_xlabel("Mean business days: encoded \u2192 approved")
    ax.set_title("Approval cycle time by business entity — compliance review drives the DACH gap")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGS / "03_entity_approval_cycle.png")
    plt.close(fig)
    return g


# ---------------------------------------------------------------------------
# Fig 4 — what drives approval speed (OLS on business-day lag)
# ---------------------------------------------------------------------------
def fig_approval_drivers() -> pd.DataFrame:
    ap = inv[inv.approval_status == "APPROVED"].copy()
    X = pd.DataFrame({
        "Each extra line item": ap.line_items - 1,
        "Blurry source doc": (ap.input_quality == "BLURRY").astype(int),
        "Handwritten source doc": (ap.input_quality == "HANDWRITTEN").astype(int),
        "Missing pages": (ap.input_quality == "MISSING PAGES").astype(int),
        "Invoice > $10k USD": (ap.amount_usd > 10_000).astype(int),
        "Encoding error (rework loop)": ap.has_error,
        "Customs brokerage entry": (ap.transport_mode == "CUSTOMS BROKERAGE").astype(int),
        "Ocean (FCL/LCL) entry": ap.transport_mode.isin(["OCEAN FCL", "OCEAN LCL"]).astype(int),
        "DACH entity (extra compliance)": (ap.entity_id == "MPS-DAC").astype(int),
    })
    A = np.column_stack([np.ones(len(X)), X.values])
    coef, *_ = np.linalg.lstsq(A, ap.approval_lag_bd.values, rcond=None)
    resid = ap.approval_lag_bd.values - A @ coef
    dof = len(ap) - A.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(A.T @ A)))
    drivers = (pd.DataFrame({"driver": ["Intercept (baseline days)"] + list(X.columns),
                             "days_added": coef, "se": se})
               .iloc[1:].sort_values("days_added"))

    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    colors = [C["teal"] if v < 1 else C["amber"] if v < 2.5 else C["red"]
              for v in drivers.days_added]
    ax.barh(drivers.driver, drivers.days_added, xerr=1.96 * drivers.se,
            color=colors, height=0.62, error_kw=dict(lw=1, ecolor=C["slate"]))
    for y, v in enumerate(drivers.days_added):
        ax.text(v + 0.14, y, f"+{v:.1f}d", va="center", fontsize=8.5)
    ax.set_xlabel("Business days added to approval (OLS coefficient, 95% CI)")
    ax.set_title("What slows an invoice down — rework and document quality dominate")
    fig.tight_layout()
    fig.savefig(FIGS / "04_approval_drivers.png")
    plt.close(fig)
    r2 = 1 - (resid @ resid) / np.sum(
        (ap.approval_lag_bd - ap.approval_lag_bd.mean()) ** 2)
    drivers.attrs["r2"] = float(r2)
    return drivers


# ---------------------------------------------------------------------------
# Fig 5 — approval "survival" curves by transport mode
# ---------------------------------------------------------------------------
def fig_survival() -> None:
    ap = inv[inv.approval_status == "APPROVED"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    modes = ["CUSTOMS BROKERAGE", "OCEAN LCL", "AIR CARGO", "TRUCKLOAD", "LTL GROUND"]
    cols = [C["red"], C["purple"], C["amber"], C["blue"], C["teal"]]
    xs = np.arange(0, 16)
    for m, c in zip(modes, cols):
        lag = ap.loc[ap.transport_mode == m, "approval_lag_bd"]
        surv = [(lag > x).mean() * 100 for x in xs]
        ax.step(xs, surv, where="post", color=c, lw=1.9, label=m.title())
    ax.axhline(50, color=C["grey"], lw=1, ls="--")
    ax.text(15.2, 51, "median", fontsize=8, color=C["slate"], ha="right")
    ax.set_xlabel("Business days since encoding")
    ax.set_ylabel("% still awaiting approval")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Time-to-approval curves — brokerage entries wait 3\u00d7 longer than ground freight")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "05_approval_survival_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 6 — carrier scorecard
# ---------------------------------------------------------------------------
def fig_carrier_scorecard() -> pd.DataFrame:
    ap = inv[inv.approval_status == "APPROVED"]
    g = (ap.groupby("carrier_id")
           .agg(volume=("invoice_id", "count"),
                avg_approval=("approval_lag_bd", "mean"),
                query_rate=("queries_raised", lambda s: (s > 0).mean()),
                error_rate=("has_error", "mean"),
                spend_usd=("amount_usd", "sum"))
           .join(car_name).reset_index())

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    sc = ax.scatter(g.volume, g.avg_approval, s=g.query_rate * 2600 + 40,
                    c=g.error_rate * 100, cmap="RdYlGn_r", vmin=2, vmax=12,
                    edgecolor="white", lw=1.2, zorder=3)
    for i, r in enumerate(g.sort_values("volume").itertuples()):
        dy = 11 if i % 2 == 0 else -15
        ax.annotate(r.carrier_name, (r.volume, r.avg_approval),
                    xytext=(0, dy), textcoords="offset points",
                    ha="center", fontsize=7.2, color=C["slate"])
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Encoding error rate (%)", fontsize=8)
    ax.set_xlabel("Invoice volume (Jan\u2013Jun)")
    ax.set_ylabel("Mean approval lag (business days)")
    ax.set_title("Carrier scorecard — bubble size = share of invoices needing queries")
    fig.tight_layout()
    fig.savefig(FIGS / "06_carrier_scorecard.png")
    plt.close(fig)
    return g


# ---------------------------------------------------------------------------
# Fig 7 — parcel lane economics + MRS savings adoption
# ---------------------------------------------------------------------------
def fig_parcel_lanes() -> tuple[pd.DataFrame, pd.DataFrame]:
    lane = (par.groupby("lane")
              .agg(spend=("total_billed_usd", "sum"),
                   kg=("billed_weight_kg", "sum"),
                   parcels=("parcel_id", "count"))
              .assign(cost_per_kg=lambda d: d.spend / d.kg)
              .sort_values("spend", ascending=False))
    top = lane.head(10).sort_values("cost_per_kg")

    ms = (par.assign(month=par.billing_week.dt.to_period("M").dt.to_timestamp())
             .groupby("month")
             .agg(realized=("realized_savings_usd", "sum"),
                  potential=("mrs_potential_savings_usd", "sum")))
    ms["unrealized"] = ms.potential - ms.realized

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    axes[0].barh(top.index, top.cost_per_kg, color=C["blue"], height=0.6)
    for y, v in enumerate(top.cost_per_kg):
        axes[0].text(v + 0.05, y, f"${v:.2f}", va="center", fontsize=8)
    axes[0].set_xlabel("Fully-landed cost per billed kg (USD)")
    axes[0].set_title("Cost per kg — top 10 parcel lanes by spend")

    axes[1].bar(ms.index, ms.realized, width=20, color=C["green"],
                label="Savings captured")
    axes[1].bar(ms.index, ms.unrealized, width=20, bottom=ms.realized,
                color=C["grey"], label="Identified, not yet captured")
    cap = ms.realized / ms.potential
    for x, (r, p, c_) in zip(ms.index, zip(ms.realized, ms.potential, cap)):
        axes[1].text(x, p + 60, f"{c_:.0%}", ha="center", fontsize=8, color=C["slate"])
    axes[1].set_ylabel("USD / month")
    axes[1].set_title("Lane-optimization savings — capture rate")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGS / "07_parcel_lane_economics.png")
    plt.close(fig)
    return lane, ms


# ---------------------------------------------------------------------------
# Aggregates for BI + headline KPIs
# ---------------------------------------------------------------------------
def export_aggregates(drivers: pd.DataFrame, lane: pd.DataFrame,
                      ms: pd.DataFrame, carrier: pd.DataFrame) -> dict:
    ap = inv[inv.approval_status == "APPROVED"]

    weekly_entity = (inv.groupby(["recv_week", "entity_id"])
                     .agg(invoices=("invoice_id", "count"),
                          spend_usd=("amount_usd", "sum"),
                          avg_encode_lag=("encode_lag_bd", "mean"),
                          avg_approval_lag=("approval_lag_bd", "mean"),
                          error_rate=("has_error", "mean"),
                          fast_approval_share=("approval_lag_bd",
                                               lambda s: (s <= 3).mean()))
                     .round(3).reset_index()
                     .rename(columns={"recv_week": "week"}))
    weekly_entity.to_csv(PROC / "weekly_entity_kpis.csv", index=False)

    weekly_analyst = (inv.groupby(["week", "analyst_id"])
                      .agg(docs=("invoice_id", "count"),
                           line_items=("line_items", "sum"),
                           error_rate=("has_error", "mean"),
                           independence=("queries_raised",
                                         lambda s: (s == 0).mean()))
                      .round(3).reset_index())
    weekly_analyst.to_csv(PROC / "weekly_analyst_kpis.csv", index=False)

    carrier.round(3).to_csv(PROC / "carrier_scorecard.csv", index=False)
    lane.round(3).to_csv(PROC / "lane_economics.csv")
    drivers.round(3).to_csv(PROC / "approval_lag_drivers.csv", index=False)

    audited = audit.shape[0]
    kpis = {
        "period": "2026-01-05 to 2026-06-26",
        "invoices_encoded": int(len(inv)),
        "parcels_encoded": int(len(par)),
        "total_documents": int(len(inv) + len(par)),
        "line_items_processed": int(inv.line_items.sum()),
        "freight_spend_usd": round(float(inv.amount_usd.sum() + par.total_billed_usd.sum())),
        "audited_entries": int(audited),
        "first_pass_accuracy_pct": round(float((1 - inv.has_error.mean()) * 100), 1),
        "accuracy_h1_jan_pct": round(float((1 - inv[inv.date_encoded.dt.month == 1].has_error.mean()) * 100), 1),
        "accuracy_h1_jun_pct": round(float((1 - inv[inv.date_encoded.dt.month == 6].has_error.mean()) * 100), 1),
        "independence_pct": round(float((inv.queries_raised == 0).mean() * 100), 1),
        "median_approval_bd": float(ap.approval_lag_bd.median()),
        "pct_approved_3bd": round(float((ap.approval_lag_bd <= 3).mean() * 100), 1),
        "encode_lag_peak_bd": round(float(inv.groupby("recv_week").encode_lag_bd.mean().max()), 1),
        "encode_lag_jun_bd": round(float(inv[inv.date_received.dt.month == 6].encode_lag_bd.mean()), 1),
        "approval_model_r2": round(drivers.attrs.get("r2", np.nan), 2),
        "mrs_savings_identified_usd": round(float(par.mrs_potential_savings_usd.sum())),
        "mrs_savings_captured_usd": round(float(par.realized_savings_usd.sum())),
        "mrs_capture_rate_final_month_pct": round(float(
            (ms.realized / ms.potential).iloc[-1] * 100), 0),
        "slowest_entity": "MPS DACH (extra compliance step)",
        "fastest_entity": "MPS SEA",
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "summary_kpis.json", "w") as f:
        json.dump(kpis, f, indent=2)
    return kpis


def main() -> None:
    fig_weekly_volume_backlog()
    fig_learning_curves()
    fig_entity_approval()
    drivers = fig_approval_drivers()
    fig_survival()
    carrier = fig_carrier_scorecard()
    lane, ms = fig_parcel_lanes()
    kpis = export_aggregates(drivers, lane, ms, carrier)
    print(json.dumps(kpis, indent=2))
    print("\nFigures ->", FIGS)


if __name__ == "__main__":
    main()
