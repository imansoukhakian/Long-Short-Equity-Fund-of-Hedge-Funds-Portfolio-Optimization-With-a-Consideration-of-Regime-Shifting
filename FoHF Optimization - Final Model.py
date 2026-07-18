import os
import random

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
# environment variable if it is not already set to REPRO_SEED.
# This guarantees hash-randomisation is disabled for this process.
REPRO_SEED = 1
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pandas as pd
import numpy as np
random.seed(REPRO_SEED)
np.random.seed(REPRO_SEED)
from scipy.optimize import LinearConstraint
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from scipy.optimize import minimize, linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.core.problem import Problem
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.termination import get_termination
import warnings as _warnings
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression as _MarkovAR
from collections import Counter as _Counter
from pymoo.core.population import Population
from pymoo.core.evaluator import Evaluator
# ─────────────────────────────────────────────
# CONFIG — adjust these to match your file
# ─────────────────────────────────────────────
FILE_PATH       = r"C:\Users\feriimso\OneDrive - FERI AG\Desktop\Thesis - Data\Raw Data.xlsx"
RETURNS_SHEET   = "MTD Final"
QUAL_SHEET      = "Final List"
FUND_COL        = "Fund Name"
NOT_DISCLOSED   = "Not Disclosed"

CHECK_COLS = [
    "Penalty","Lock-Up Type","Lock up Period","Management Fee(%)","Performance Fee(%)",
    "Redemption Frequency","Redemption Notice Days (Calender day)","Subscription Frequency",
    "Administrator (Known vs. Unknown)","Auditor (Known vs. Unknown)",
    "Prime Broker (Known vs. Unknown)","Hurdle Rate","High Water Mark",
    "Minimum Investment Size"]

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
returns_raw = pd.read_excel(FILE_PATH, sheet_name=RETURNS_SHEET, index_col=0)
qual_raw    = pd.read_excel(FILE_PATH, sheet_name=QUAL_SHEET,    index_col=0)

returns_raw.index.name = FUND_COL
qual_raw.index.name    = FUND_COL

print(f"Returns sheet  : {returns_raw.shape[0]} funds × {returns_raw.shape[1]} periods")
print(f"Qualitative    : {qual_raw.shape[0]}    funds × {qual_raw.shape[1]} factors")

# ─────────────────────────────────────────────
# IDENTIFY & DROP "not disclosed" FUNDS
# ─────────────────────────────────────────────
if CHECK_COLS is None:
    scan_cols = qual_raw.columns.tolist()
    print(f"\nScanning ALL {len(scan_cols)} qualitative columns for '{NOT_DISCLOSED}'")
else:
    missing_cols = [c for c in CHECK_COLS if c not in qual_raw.columns]
    if missing_cols:
        raise ValueError(f"CHECK_COLS references columns not found in sheet: {missing_cols}\n"
                         f"Available columns: {qual_raw.columns.tolist()}")
    scan_cols = CHECK_COLS
    print(f"\nScanning {len(scan_cols)} selected column(s) for '{NOT_DISCLOSED}': {scan_cols}")

qual_str = qual_raw[scan_cols].astype(str).apply(lambda col: col.str.strip())
has_not_disclosed = qual_str.isin([NOT_DISCLOSED]).any(axis=1)

dropped_funds = qual_raw.index[has_not_disclosed].tolist()
print(f"\nFunds dropped (≥1 'not disclosed' factor): {len(dropped_funds)}")
if dropped_funds:
    print("\n".join(f"  · {f}" for f in dropped_funds))

qual_clean    = qual_raw[~has_not_disclosed].copy()
returns_clean = returns_raw.loc[returns_raw.index.isin(qual_clean.index)].copy()

print(f"\nAfter cleaning:")
print(f"  Returns  : {returns_clean.shape[0]} funds × {returns_clean.shape[1]} periods")
print(f"  Qual     : {qual_clean.shape[0]}    funds × {qual_clean.shape[1]} factors")

# ─────────────────────────────────────────────
# ALIGN
# ─────────────────────────────────────────────
common_funds  = returns_clean.index.intersection(qual_clean.index)
returns_clean = returns_clean.loc[common_funds]
qual_clean    = qual_clean.loc[common_funds]

print(f"\nFunds in common after alignment: {len(common_funds)}")

# ─────────────────────────────────────────────
# PARSE RETURN COLUMNS TO DATETIME (month-END)
# ─────────────────────────────────────────────
_parsed = pd.to_datetime(returns_clean.columns, format="%b %Y", errors="coerce")
returns_clean.columns = _parsed + pd.offsets.MonthEnd(0)

bad_cols = returns_clean.columns[returns_clean.columns.isna()]
if len(bad_cols):
    print(f"\nDropping {len(bad_cols)} unparseable date column(s)")
    returns_clean = returns_clean.loc[:, returns_clean.columns.notna()]

returns_clean = returns_clean.sort_index(axis=1)

# ─────────────────────────────────────────────
# CONVERT RETURNS TO NUMERIC
# ─────────────────────────────────────────────
returns_clean = returns_clean.apply(pd.to_numeric, errors="coerce")

# ─────────────────────────────────────────────
# RECORD TRUE INCEPTION DATES BEFORE ANY FILL
# ─────────────────────────────────────────────
inception_dates = returns_clean.apply(lambda row: row.first_valid_index(), axis=1)
print(f"\nInception dates captured for {inception_dates.notna().sum()} funds "
      f"(before any fill)")

# ─────────────────────────────────────────────
# CAPTURE LAST REAL DATE BEFORE ANY FILL
# ─────────────────────────────────────────────
last_real_date_prefill = returns_clean.apply(lambda row: row.last_valid_index(), axis=1)
DATASET_END = returns_clean.columns.max()

# ─────────────────────────────────────────────
# SMART FILL
# ─────────────────────────────────────────────
def smart_fill(row):
    first_valid = inception_dates[row.name]
    last_valid  = last_real_date_prefill[row.name]
    if pd.isna(first_valid) or pd.isna(last_valid):
        return row
    mask = (row.index > first_valid) & (row.index < last_valid) & row.isna()
    row[mask] = 0.0
    return row

returns_clean = returns_clean.apply(smart_fill, axis=1)

# ─────────────────────────────────────────────
# CAPTURE LAST REAL DATE AFTER SMART FILL
# ─────────────────────────────────────────────
last_real_date = returns_clean.apply(lambda row: row.last_valid_index(), axis=1)

n_liquidated_funds = (last_real_date < DATASET_END).sum()
print(f"\nSmart fill complete:")
print(f"  Mid-series NaNs → 0.0 (gaps between real returns)")
print(f"  Trailing NaNs kept as NaN (liquidated funds: {n_liquidated_funds})")

# ─────────────────────────────────────────────
# SUMMARY STATS
# ─────────────────────────────────────────────
RISK_FREE_RATE   = 0.0025          # annual, decimal  (0.25%) 
ROLLING_WINDOW   = 24            
ROLLING_SHARPE_W = 12

ann_return = returns_clean.mean(axis=1) * 12
ann_vol    = returns_clean.std(axis=1)  * np.sqrt(12)
sharpe     = (ann_return - RISK_FREE_RATE) / ann_vol

summary = pd.DataFrame({
    "Ann. Return": ann_return,
    "Ann. Volatility": ann_vol,
    "Sharpe Ratio": sharpe,
    "# Obs": returns_clean.notna().sum(axis=1)})

print("\nTop 10 funds by Sharpe Ratio:")
print(summary.nlargest(10, "Sharpe Ratio").round(4).to_string())

# ─────────────────────────────────────────────
# QUALITATIVE FACTOR SCORING
# ─────────────────────────────────────────────

def score_management_fee(x):
    try: x = float(x)
    except: return np.nan
    if x <= 1:return 1
    elif x <= 1.5:return 2
    elif x <= 2:return 3
    elif x <= 2.5:return 4
    else:return 5

def score_performance_fee(x):
    try: x = float(x)
    except: return np.nan
    if x == 0:return 1
    elif x <= 20:return 2
    elif x <= 25:return 3
    elif x <= 30:return 4
    else:return 5

def score_hurdle_rate(x):
    x = str(x).strip()
    if x == "Yes":return 2
    elif x == "No":return 4
    else:return np.nan

def score_high_water_mark(x):
    x = str(x).strip()
    if x == "Yes":return 2
    elif x == "No":return 5
    else:return np.nan

def score_administrator(x):
    x = str(x).strip()
    if x == "Known": return 2
    elif x == "Unknown":return 3
    elif x == "Not Applicable": return np.nan
    else:return np.nan

def score_prime_broker(x):
    x = str(x).strip()
    if x == "Known":return 2
    elif x == "Unknown":return 3
    elif x == "Not Applicable": return np.nan
    else:return np.nan

def score_auditor(x):
    x = str(x).strip()
    if x == "Known":return 2
    elif x == "Unknown":return 3
    elif x == "Not Applicable": return np.nan
    else:return np.nan

def score_custodian(x):
    x = str(x).strip()
    if x == "Known":return 2
    elif x == "Not Disclosed":return 3
    elif x == "Unknown":return 4
    elif x == "Not Applicable": return np.nan
    else:return np.nan

def score_subscription_freq(x):
    x = str(x).strip()
    mapping = {
        "Daily":1,"Weekly":2,"5 days":2,"3 days":2,"10 days":2,
        "Semi-weekly":1,"Monthly":3,"Semi-monthly":2,
        "Bi-monthly":4,"Quarterly":4,"Semi-annually":5,"Annually":5,
    }
    return mapping.get(x, np.nan)

def score_redemption_freq(x):
    x = str(x).strip()
    mapping = {
        "Daily":1,"5 days":2,"10 days":2,"Semi-monthly":2,"Semi-weekly":1,
        "Bi-monthly":4,"Weekly":2,"Monthly":3,"Quarterly":4,
        "Annually":5,"Semi-annually":5,"1.5 year":5,"3 Years":5,
    }
    return mapping.get(x, np.nan)

def score_redemption_notice(x):
    try: x = float(x)
    except: return np.nan
    if x <= 7:return 1
    elif x <= 14:return 2
    elif x <= 30:return 3
    elif x <= 60:return 4
    else: return 5

def score_lockup_period(x):
    try: x = float(x)
    except: return np.nan
    if x == 0:return 1
    elif x <= 3: return 2
    elif x <= 6: return 3
    elif x <= 12:return 4
    else:return 5

def score_ucits(x):
    x = str(x).strip()
    if x == "Yes": return 1
    elif x == "Not Disclosed":return 2
    elif x == "No":return 3
    else:return np.nan

SCORE_MAP = {
    "Management Fee(%)": score_management_fee,
    "Performance Fee(%)":score_performance_fee,
    "Hurdle Rate":score_hurdle_rate,
    "High Water Mark":score_high_water_mark,
    "Administrator (Known vs. Unknown)":score_administrator,
    "Prime Broker (Known vs. Unknown)":score_prime_broker,
    "Auditor (Known vs. Unknown)":score_auditor,
    "Custodian (Known vs. Unknown)":score_custodian,
    "Subscription Frequency":score_subscription_freq,
    "Redemption Frequency":score_redemption_freq,
    "Redemption Notice Days (Calender day)":score_redemption_notice,
    "Lock up Period":score_lockup_period,
    "UCITS Compliant":score_ucits}

qual_scored = qual_clean.copy()
for col, func in SCORE_MAP.items():
    if col in qual_scored.columns:
        qual_scored[col] = qual_scored[col].apply(func)
    else:
        print(f"  ⚠  Column not found, skipped: '{col}'")

print("\n⚠  Unrecognised values mapped to 'Not Readable' per column:")
for col, func in SCORE_MAP.items():
    if col not in qual_clean.columns:
        continue
    mask = qual_scored[col].isna()
    if mask.any():
        bad_vals = qual_clean.loc[mask, col].unique()
        print(f"  [{col}]  →  {list(bad_vals)}")
        audit_col = col + "__audit"
        qual_scored[audit_col] = ""
        qual_scored.loc[mask, audit_col] = "Not Readable"

scored_cols = [c for c in SCORE_MAP if c in qual_scored.columns]
qual_scored["Total Score"] = qual_scored[scored_cols].mean(axis=1)

print("\nTotal Score distribution:")
print(qual_scored["Total Score"].describe().round(2).to_string())

nan_total = qual_scored[qual_scored["Total Score"].isna()]
print(f"\nFunds with NaN Total Score (≥1 unreadable factor): {len(nan_total)}")
if len(nan_total):
    for fund in nan_total.index:
        bad_cols_list = [c for c in scored_cols if pd.isna(qual_scored.loc[fund, c])]
        print(f"  · {fund}  →  unreadable in: {bad_cols_list}")

qual_scored["Score Rank"] = qual_scored["Total Score"].rank(method="min", ascending=True, na_option="bottom")

print("\nTop 10 funds (lowest total score = most investor-friendly):")
print(qual_scored[["Total Score", "Score Rank"]].dropna(subset=["Total Score"]).nsmallest(10, "Total Score").to_string())

print("\nBottom 10 funds (highest total score = least investor-friendly):")
print(qual_scored[["Total Score", "Score Rank"]].dropna(subset=["Total Score"]).nlargest(10, "Total Score").to_string())

# ─────────────────────────────────────────────
# SCENARIO CONFIG
# ─────────────────────────────────────────────
TOTAL_CAPITAL        = 200000000
REBAL_FREQUENCY      = "QE"   
MIN_TRACK_RECORD     = 24
DEFAULT_SUB_NOTICE   = 10
DEFAULT_RED_NOTICE   = 10
APPLY_SOFT_PENALTY   = True
MIN_INVEST_THRESHOLD = True

COL_MIN_INVEST      = "Minimum Investment Size"
COL_REDEMP_FREQ     = "Redemption Frequency"
COL_REDEMP_NOTICE   = "Redemption Notice Days (Calender day)"
COL_SUB_FREQ        = "Subscription Frequency"
COL_SUB_NOTICE      = "Subscription Notice Days (Calender day)"
COL_LOCKUP_TYPE     = "Lock-Up Type"
COL_LOCKUP_PERIOD   = "Lock up Period"
COL_LOCKUP_PENALTY  = "Penalty"

REBAL_WINDOW_DAYS = {"M": 30, "ME": 30, "Q": 90, "QE": 90, "6M": 180, "YE": 365}

# ─────────────────────────────────────────────
# REGIME SHIFTING CONFIG
# ─────────────────────────────────────────────
REGIME_SWITCH = True     # True  → all optimisations use regime-conditioned estimates
                          # False → standard behaviour (no regime adjustment)

# Implied volatility tickers per region (Bloomberg sheet names)
# Covers all six regions present in the fund data
REGION_VOL_TICKERS = {
    "North America"                  : "VIX Index",
    "Global"                         : "VIX Index",
    "Europe"                         : "V2X Index",    
    "Japan"                          : "VNKY Index",  
    "Asia Pacific Including Japan"   : "VHSI Index",   
    "Asia Pacific Excluding Japan"   : "VHSI Index"}
REGIME_VOL_FALLBACK_TICKER = "VIX Index"   # used when primary sheet unavailable
HMM_MAX_DAILY_OBS     = 2520          
CRISIS_PROB_THRESHOLD = 0.50         
DAYS_PER_MONTH        = 21            
_REGION_ALIASES = {
    "north america"                       : "North America",
    "global"                              : "Global",
    "europe"                              : "Europe",
    "japan"                               : "Japan",
    "asia pacific including japan"        : "Asia Pacific Including Japan",
    "asia pacific incl. japan"            : "Asia Pacific Including Japan",
    "asia pacific incl japan"             : "Asia Pacific Including Japan",
    "asia pacific excl. japan"            : "Asia Pacific Excluding Japan",
    "asia pacific excl japan"             : "Asia Pacific Excluding Japan",
    "asia pacific excluding japan"        : "Asia Pacific Excluding Japan",
    "asia ex japan"                       : "Asia Pacific Excluding Japan",
    "asia ex-japan"                       : "Asia Pacific Excluding Japan"}

FREQ_TO_DAYS = {
    "Daily": 1,"Semi-weekly": 4,"Weekly": 7,"5 days": 5,"10 days": 10,
    "3 days": 3,"Semi-monthly": 15,"Monthly": 30,"Bi-monthly": 60,
    "Quarterly": 90,"Semi-annually": 180,"Annually": 365,
    "1.5 year": 548,"3 Years": 1095,"Not Disclosed": 30}

def freq_to_days(val, default=30):
    if pd.isna(val): return default
    return FREQ_TO_DAYS.get(str(val).strip(), default)

def parse_notice_days(val, default=DEFAULT_RED_NOTICE):
    if pd.isna(val): return default
    s = str(val).strip().lower()
    if s in ("not disclosed", "nd", "", "nan"): return default
    try: return float(val)
    except ValueError: return default

def parse_lockup_period(val):
    if pd.isna(val): return 0.0
    try: return float(val)
    except ValueError: return 0.0

def parse_penalty(val):
    if pd.isna(val): return 0.0
    try: return float(val)
    except ValueError: return 0.0

# ─────────────────────────────────────────────
# BUILD FUND PROFILE
# ─────────────────────────────────────────────
def build_fund_profile(qual_df):
    p = pd.DataFrame(index=qual_df.index)

    # ── REDEMPTION (exit) constraints — affect how much you can SELL ─────
    p["redemp_freq_days"]   = qual_df[COL_REDEMP_FREQ].apply(freq_to_days) \
                                if COL_REDEMP_FREQ in qual_df.columns else DEFAULT_RED_NOTICE
    p["redemp_notice_days"] = qual_df[COL_REDEMP_NOTICE].apply(parse_notice_days) \
                                if COL_REDEMP_NOTICE in qual_df.columns else DEFAULT_RED_NOTICE
    p["total_exit_days"]    = p["redemp_freq_days"] + p["redemp_notice_days"]

    # ── SUBSCRIPTION (entry) constraints — affect how much you can BUY ───
    # NOTE: Lock-up NEVER restricts subscriptions/increases.
    #       Only redemption frequency + notice days limit new purchases.
    p["sub_freq_days"]      = qual_df[COL_SUB_FREQ].apply(freq_to_days) \
                                if COL_SUB_FREQ in qual_df.columns else 30
    p["sub_notice_days"]    = qual_df[COL_SUB_NOTICE].apply(
                                lambda x: parse_notice_days(x, DEFAULT_SUB_NOTICE)
                              ) if (COL_SUB_NOTICE and COL_SUB_NOTICE in qual_df.columns) \
                                else DEFAULT_SUB_NOTICE
    p["total_entry_days"]   = p["sub_freq_days"] + p["sub_notice_days"]

    # ── LOCK-UP fields ────────────────────────────────────────────────────
    p["lockup_type"]        = qual_df[COL_LOCKUP_TYPE].astype(str).str.strip() \
                                if COL_LOCKUP_TYPE in qual_df.columns else "No"
    p["lockup_months"]      = qual_df[COL_LOCKUP_PERIOD].apply(parse_lockup_period) \
                                if COL_LOCKUP_PERIOD in qual_df.columns else 0.0
    p["penalty_decimal"]    = qual_df[COL_LOCKUP_PENALTY].apply(parse_penalty) \
                                if COL_LOCKUP_PENALTY in qual_df.columns else 0.0

    p["min_investment"]     = pd.to_numeric(
                                qual_df[COL_MIN_INVEST], errors="coerce"
                              ) if COL_MIN_INVEST in qual_df.columns else 0.0
    return p

fund_profile = build_fund_profile(qual_clean)

print("\nFund Profile (first 10 funds):")
print(fund_profile.head(10).round(2).to_string())

# ═════════════════════════════════════════════════════════════════════════
lockup_registry = {}   

# Pending dealing requests for discrete liquidity windows
pending_exit_registry = {}
pending_entry_registry = {}


def reset_global_state():
    """Reset path-dependent strategy state before a fresh full simulation run.

    This prevents a partial rerun / notebook rerun from reusing old lock-up
    tranches or pending subscription/redemption notices from a previous run.
    """
    global lockup_registry, pending_exit_registry, pending_entry_registry
    lockup_registry = {}
    pending_exit_registry = {}
    pending_entry_registry = {}

def register_entry(fund, entry_date, profile_df=None, tranche_usd=0.0):
    """
    Record a NEW investment tranche for `fund` starting on `entry_date`.

    A separate lock-up expiry is created for every tranche (initial buy
    AND every top-up).  Each tranche has its own independent expiry:
        expiry = entry_date + lockup_months

    tranche_usd: dollar amount invested in this specific tranche.

    IMPORTANT: Lock-up never blocks subscriptions. This function is called
    on any increase (new entry OR top-up). The lock-up period is about when
    you can later REDEEM this specific tranche.
    """
    if profile_df is None:
        profile_df = fund_profile
    lockup_type   = str(profile_df.loc[fund, "lockup_type"]).strip()
    lockup_months = profile_df.loc[fund, "lockup_months"]
    if fund not in lockup_registry:
        lockup_registry[fund] = []
    if lockup_type in ("Hard", "Soft") and lockup_months > 0:
        expiry = pd.Timestamp(entry_date) + pd.DateOffset(months=int(lockup_months))
        lockup_registry[fund].append({"expiry": expiry, "usd": float(tranche_usd)})

def _active_tranches(fund, as_of_date):
    """Return tranches whose lock-up has NOT yet expired at as_of_date."""
    ts = pd.Timestamp(as_of_date)
    return [t for t in lockup_registry.get(fund, []) if ts < t["expiry"]]

def _expired_tranches(fund, as_of_date):
    """Return tranches whose lock-up HAS expired at as_of_date (freely redeemable)."""
    ts = pd.Timestamp(as_of_date)
    return [t for t in lockup_registry.get(fund, []) if ts >= t["expiry"]]

def grow_tranche_usd(fund, from_date, to_date):
    """
    Grow all tranche USD values for `fund` by the fund's cumulative return
    between from_date (exclusive) and to_date (INCLUSIVE).

    This is called with to_date = rebal_date, and the AUM growth
    loop now also includes the rebal_date month, so both the tranche USD
    numerator and the current_aum denominator are grown over the exact same
    set of months — keeping locked_usd / current_aum accurate.

    If return data is unavailable the tranche USD is left unchanged (conservative).
    """
    if fund not in lockup_registry or not lockup_registry[fund]:
        return
    cols = returns_clean.columns
    period = cols[(cols > from_date) & (cols <= to_date)]
    if len(period) == 0:
        return
    if fund not in returns_clean.index:
        return
    rets = returns_clean.loc[fund, period].fillna(0.0).values
    cum_growth = float(np.prod(1.0 + rets))
    for t in lockup_registry[fund]:
        t["usd"] = t["usd"] * cum_growth


def locked_usd_amount(fund, as_of_date):
    """
    Return total dollar amount still under active lock-up.
    This is summed across ALL still-active tranches independently.
    """
    return sum(t["usd"] for t in _active_tranches(fund, as_of_date))

def locked_weight(fund, as_of_date, current_aum):
    """
    Convert locked_usd_amount to a portfolio weight for use as the optimizer
    lower bound.  The ENFORCEMENT of the hard-lock floor is done in dollar
    terms (locked_usd_amount) everywhere that matters — this function is a
    convenience converter for the scipy bounds interface only.

    For soft-locked funds: this weight CAN be redeemed but triggers penalty.
    For hard-locked funds: this weight CANNOT be redeemed (dollar floor).

    Capped at 1.0 as a safety guard.
    """
    if current_aum <= 0:
        return 0.0
    locked_usd = locked_usd_amount(fund, as_of_date)
    return min(locked_usd / current_aum, 1.0)


def _set_tranches(fund, tranches):
    """Persist non-zero tranches only and drop empty fund entries."""
    cleaned = [
        {"expiry": pd.Timestamp(t["expiry"]), "usd": float(t["usd"])}
        for t in tranches if float(t.get("usd", 0.0)) > 1e-10]
    if cleaned:
        lockup_registry[fund] = cleaned
    else:
        lockup_registry.pop(fund, None)

def consume_free_tranches(fund, as_of_date, sell_usd):
    """
    Consume only EXPIRED/FREE tranches in FIFO expiry order.
    Used for hard-lock redemptions: active locked tranches must never decrease.
    Returns actual USD consumed.
    """
    sell_usd = float(max(sell_usd, 0.0))
    if sell_usd <= 0 or fund not in lockup_registry:
        return 0.0

    ts = pd.Timestamp(as_of_date)
    tranches = list(lockup_registry.get(fund, []))
    expired_idx = [i for i, t in enumerate(tranches) if ts >= pd.Timestamp(t["expiry"])]
    expired_idx.sort(key=lambda i: pd.Timestamp(tranches[i]["expiry"]))

    remaining = sell_usd
    consumed = 0.0
    for i in expired_idx:
        if remaining <= 1e-10:
            break
        available = float(tranches[i]["usd"])
        take = min(available, remaining)
        tranches[i]["usd"] = available - take
        remaining -= take
        consumed += take

    _set_tranches(fund, tranches)
    return consumed

def consume_soft_tranches(fund, as_of_date, sell_usd):
    """
    Consume redemption USD for a soft-locked fund.
    Order: expired/free tranches first, then active locked tranches.
    Returns (actual_consumed_usd, penalised_usd).
    """
    sell_usd = float(max(sell_usd, 0.0))
    if sell_usd <= 0 or fund not in lockup_registry:
        return 0.0, 0.0

    ts = pd.Timestamp(as_of_date)
    tranches = list(lockup_registry.get(fund, []))
    order = sorted(
        range(len(tranches)),
        key=lambda i: (ts < pd.Timestamp(tranches[i]["expiry"]), pd.Timestamp(tranches[i]["expiry"])))

    remaining = sell_usd
    penalised = 0.0
    consumed = 0.0

    for i in order:
        if remaining <= 1e-10:
            break
        available = float(tranches[i]["usd"])
        take = min(available, remaining)
        is_locked = ts < pd.Timestamp(tranches[i]["expiry"])
        tranches[i]["usd"] = available - take
        remaining -= take
        consumed += take
        if is_locked:
            penalised += take

    _set_tranches(fund, tranches)
    return consumed, penalised

def is_hard_locked(fund, as_of_date):
    """
    True if fund has Hard lock-up type AND at least one tranche is still locked.
    Hard lock = cannot reduce position below locked weight. CAN still increase.
    """
    lockup_type = str(fund_profile.loc[fund, "lockup_type"]).strip()
    if lockup_type != "Hard":
        return False
    return len(_active_tranches(fund, as_of_date)) > 0

def is_soft_locked(fund, as_of_date):
    """
    True if fund has Soft lock-up type AND at least one tranche is still locked.
    Soft lock = CAN reduce position but penalty applies to locked portion redeemed.
    CAN still increase freely.
    """
    lockup_type = str(fund_profile.loc[fund, "lockup_type"]).strip()
    if lockup_type != "Soft":
        return False
    return len(_active_tranches(fund, as_of_date)) > 0

def _request_eligible_date(as_of_date, total_days):
    """Eligible dealing date after waiting the required total days."""
    wait_days = int(np.ceil(float(total_days))) if pd.notna(total_days) else 0
    return pd.Timestamp(as_of_date) + pd.Timedelta(days=wait_days)

def exit_request_matured(fund, as_of_date):
    req = pending_exit_registry.get(fund)
    return bool(req) and pd.Timestamp(as_of_date) >= pd.Timestamp(req["eligible_date"])

def entry_request_matured(fund, as_of_date):
    req = pending_entry_registry.get(fund)
    return bool(req) and pd.Timestamp(as_of_date) >= pd.Timestamp(req["eligible_date"])

def submit_pending_liquidity_requests(
    desired_weights,
    current_weights,
    as_of_date,
    profile_df=None,
    rebal_freq=None):
    """
    Submit notice requests for blocked redemptions/subscriptions using the
    unconstrained desired portfolio as the signal. This avoids look-ahead: the
    request is triggered only by information available at the current rebalance,
    then becomes executable only after the required dealing window matures.
    """
    if profile_df is None:
        profile_df = fund_profile
    if rebal_freq is None:
        rebal_freq = REBAL_FREQUENCY
    rebal_window = REBAL_WINDOW_DAYS.get(rebal_freq, 90)

    submitted_exit = []
    submitted_entry = []
    all_funds = sorted(set(current_weights.keys()) | set(desired_weights.keys()))

    for fund in all_funds:
        old_w = float(current_weights.get(fund, 0.0))
        tgt_w = float(desired_weights.get(fund, 0.0))
        if fund not in profile_df.index:
            continue

        total_exit_days  = float(profile_df.loc[fund, "total_exit_days"])  if pd.notna(profile_df.loc[fund, "total_exit_days"])  else 0.0
        total_entry_days = float(profile_df.loc[fund, "total_entry_days"]) if pd.notna(profile_df.loc[fund, "total_entry_days"]) else 0.0

        if tgt_w + 1e-10 < old_w and total_exit_days > rebal_window:
            existing = pending_exit_registry.get(fund)
            if existing is None:
                pending_exit_registry[fund] = {
                    "request_date": pd.Timestamp(as_of_date),
                    "eligible_date": _request_eligible_date(as_of_date, total_exit_days),
                    "kind": "exit",
                }
                submitted_exit.append((fund, pending_exit_registry[fund]["eligible_date"]))

        # Subscription notice: only if the desired portfolio wants to add now.
        # Same logic as exits: do not overwrite a matured notice before it can be used.
        if tgt_w > old_w + 1e-10 and total_entry_days > rebal_window:
            existing = pending_entry_registry.get(fund)
            if existing is None:
                pending_entry_registry[fund] = {
                    "request_date": pd.Timestamp(as_of_date),
                    "eligible_date": _request_eligible_date(as_of_date, total_entry_days),
                    "kind": "entry"}
                submitted_entry.append((fund, pending_entry_registry[fund]["eligible_date"]))

    if submitted_exit:
        print(f"  [Pending redemption notices submitted] {len(submitted_exit)} fund(s)")
        for fund, dt in submitted_exit[:10]:
            print(f"    · {fund}  eligible to redeem from {pd.Timestamp(dt).date()}")
    if submitted_entry:
        print(f"  [Pending subscription notices submitted] {len(submitted_entry)} fund(s)")
        for fund, dt in submitted_entry[:10]:
            print(f"    · {fund}  eligible to subscribe from {pd.Timestamp(dt).date()}")

    return submitted_exit, submitted_entry

def clear_consumed_liquidity_requests(old_weights, executed_weights, as_of_date):
    """Clear matured dealing requests once the related trade has been executed."""
    for fund in sorted(set(old_weights.keys()) | set(executed_weights.keys())):
        old_w = float(old_weights.get(fund, 0.0))
        new_w = float(executed_weights.get(fund, 0.0))

        if new_w + 1e-10 < old_w and exit_request_matured(fund, as_of_date):
            pending_exit_registry.pop(fund, None)
        if new_w > old_w + 1e-10 and entry_request_matured(fund, as_of_date):
            pending_entry_registry.pop(fund, None)

# ─────────────────────────────────────────────
# CONSTRAINT 1: TRACK RECORD ≥ 24 MONTHS
# ─────────────────────────────────────────────
def filter_track_record(returns_df, as_of_date, min_months=MIN_TRACK_RECORD,
                        inception_series=None):
    cols      = returns_df.columns[returns_df.columns < as_of_date]
    sub       = returns_df[cols]
    obs_count = sub.notna().sum(axis=1)
    return obs_count[obs_count >= min_months].index

# ─────────────────────────────────────────────
# CONSTRAINT 2: MINIMUM INVESTMENT
# ─────────────────────────────────────────────
def filter_min_investment(profile_df, current_aum):
    """
    A fund is investable only if its minimum ticket can be met by the
    current portfolio AUM. This is an affordability screen only; the
    actual allocation rule (either 0 or at least the minimum ticket) is
    enforced after optimization.
    """
    affordable = profile_df.index[
        profile_df["min_investment"].isna() |
        (profile_df["min_investment"] <= current_aum)]
    skipped = profile_df.index.difference(affordable)
    if len(skipped):
        print(f"  [Min Investment] skipped {len(skipped)} fund(s) "
              f"(ticket > AUM=${current_aum:,.0f}) — re-enters if AUM recovers")
        for f in skipped:
            print(f"    · {f}  min ticket: ${profile_df.loc[f, 'min_investment']:,.0f}")
    return affordable

# ═════════════════════════════════════════════════════════════════════════
# CONSTRAINT BUILDER
# ═════════════════════════════════════════════════════════════════════════

def build_constraints(
    funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    liq_fracs     = None,
    profile_df    = None):
    """
    Build a ConstraintBundle for `funds` at `as_of_date`.
    """
    if profile_df is None:
        profile_df = fund_profile
    if liq_fracs is None:
        liq_fracs = {}

    as_of_date = pd.Timestamp(as_of_date)
    n = len(funds)

    raw_bounds     = []
    hard_lb_array  = np.zeros(n)

    for i, fund in enumerate(funds):
        old_w      = current_weights.get(fund, 0.0)
        exit_frac  = liq_fracs.get(fund, (1.0, 1.0))[0]
        entry_frac = liq_fracs.get(fund, (1.0, 1.0))[1]

        # ── UPPER BOUND: subscription liquidity (same for all fund types) ──
        ub = old_w + entry_frac * (1.0 - old_w)
        ub = min(ub, 1.0)

        # ── LOWER BOUND: depends on lock-up type ─────────────────────────
        if fund in hard_locked:
            # Hard-lock floor in dollar terms converted to weight.
            locked_usd_val   = locked_usd_amount(fund, as_of_date)
            lk_w             = (locked_usd_val / current_aum) if current_aum > 0 else 0.0
            lk_w             = min(lk_w, 1.0)
            hard_lb_array[i] = lk_w
            liquidity_lb = old_w if exit_frac == 0.0 else lk_w
            lb = max(lk_w, liquidity_lb)
            lb = min(lb, ub)
            raw_bounds.append((lb, ub))

        else:
            exit_lb = old_w * (1.0 - exit_frac)
            lb = max(exit_lb, 0.0)
            lb = min(lb, ub)
            raw_bounds.append((lb, ub))

    # ── Feasibility: ensure sum(lb) <= 1 ──────────────────────────────────
    hard_lb_sum  = sum(raw_bounds[i][0] for i, f in enumerate(funds) if f in hard_locked)
    free_indices = [i for i, f in enumerate(funds) if f not in hard_locked]
    free_lb_sum  = sum(raw_bounds[i][0] for i in free_indices)
    headroom     = max(1.0 - hard_lb_sum, 0.0)

    if free_lb_sum > headroom and free_lb_sum > 0:
        scale = (headroom / free_lb_sum) * 0.99
        bounds = []
        for i, b in enumerate(raw_bounds):
            if funds[i] in hard_locked:
                bounds.append(b)
            else:
                bounds.append((b[0] * scale, b[1]))
        print(f"  ⚠  Lower-bound sum ({free_lb_sum:.3f}) exceeded headroom "
              f"({headroom:.3f}) — scaled to {free_lb_sum*scale:.3f}")
    else:
        bounds = raw_bounds

    lb_array = np.array([b[0] for b in bounds])
    ub_array = np.array([b[1] for b in bounds])

    # ── Soft-lock penalty arrays ───────────────────────────────────────────
    old_w_arr     = np.array([current_weights.get(f, 0.0) for f in funds])
    penalty_rates = np.zeros(n)
    soft_free_w   = np.zeros(n)

    for i, f in enumerate(funds):
        if is_soft_locked(f, as_of_date):
            penalty_rates[i] = float(profile_df.loc[f, "penalty_decimal"]) \
                                if f in profile_df.index else 0.0
            locked_usd   = locked_usd_amount(f, as_of_date)
            held_usd     = old_w_arr[i] * current_aum
            free_usd     = max(held_usd - locked_usd, 0.0)
            soft_free_w[i] = free_usd / current_aum if current_aum > 0 else 0.0

    sum_constraint_linear = LinearConstraint(
        A   = np.ones((1, n)),
        lb  = np.array([1.0]),
        ub  = np.array([1.0]))
    sum_constraint_slsqp = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    return {
        "funds"               : list(funds),
        "n"                   : n,
        "bounds"              : bounds,
        "lb_array"            : lb_array,
        "ub_array"            : ub_array,
        "hard_lb_array"       : hard_lb_array,
        "soft_penalty_rates"  : penalty_rates,
        "soft_free_w"         : soft_free_w,
        "old_w_array"         : old_w_arr,
        "sum_constraint_linear": sum_constraint_linear,
        "sum_constraint_slsqp" : sum_constraint_slsqp,
        "hard_locked"         : list(hard_locked),
        "current_aum"         : current_aum,
        "as_of_date"          : as_of_date}

def warm_start(constraint_bundle):
    """
    Build a feasible warm-start weight vector from the bounded simplex.
    This respects lb/ub and sums to 1.
    """
    lb = np.array(constraint_bundle["lb_array"], dtype=float)
    ub = np.array(constraint_bundle["ub_array"], dtype=float)
    old_w = np.array(constraint_bundle["old_w_array"], dtype=float)
    n = constraint_bundle["n"]

    if n == 0:
        return np.array([])

    w = np.clip(old_w, lb, ub)
    target = 1.0
    for _ in range(max(10, 5 * n)):
        gap = target - w.sum()
        if abs(gap) <= 1e-12:
            break
        if gap > 0:
            free = np.where((ub - w) > 1e-12)[0]
            if len(free) == 0:
                break
            caps = ub[free] - w[free]
            add = min(gap, caps.sum())
            if add <= 1e-12:
                break
            shares = caps / caps.sum()
            w[free] += add * shares
        else:
            free = np.where((w - lb) > 1e-12)[0]
            if len(free) == 0:
                break
            caps = w[free] - lb[free]
            remove = min(-gap, caps.sum())
            if remove <= 1e-12:
                break
            shares = caps / caps.sum()
            w[free] -= remove * shares
        w = np.minimum(np.maximum(w, lb), ub)

    residual = 1.0 - w.sum()
    if abs(residual) > 1e-10:
        if residual > 0:
            free = np.where((ub - w) > 1e-12)[0]
            if len(free):
                idx = free[np.argmax(ub[free] - w[free])]
                w[idx] += min(residual, ub[idx] - w[idx])
        else:
            free = np.where((w - lb) > 1e-12)[0]
            if len(free):
                idx = free[np.argmax(w[free] - lb[free])]
                w[idx] -= min(-residual, w[idx] - lb[idx])

    w = np.minimum(np.maximum(w, lb), ub)
    return w

def enforce_minimum_investment_weights(
    weights,
    funds,
    current_weights,
    current_aum,
    bounds,
    profile_df=None,
    tol=1e-10):
    """
    Enforce the minimum-ticket rule after optimization.
    """
    if profile_df is None:
        profile_df = fund_profile

    target_w = np.array(weights, dtype=float).copy()
    w = target_w.copy()
    old_w = np.array([current_weights.get(f, 0.0) for f in funds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    min_w = np.zeros(len(funds), dtype=float)
    for i, fund in enumerate(funds):
        if fund in profile_df.index:
            mi = profile_df.loc[fund, "min_investment"]
            if pd.notna(mi) and mi > 0 and current_aum > 0:
                min_w[i] = float(mi) / float(current_aum)

    residual = 0.0
    blocked = []

    for i, fund in enumerate(funds):
        if fund not in profile_df.index:
            continue

        mi = profile_df.loc[fund, "min_investment"]
        if pd.isna(mi) or mi <= 0:
            continue

        target_usd = w[i] * current_aum
        if target_usd <= tol:
            continue

        old_usd = old_w[i] * current_aum
        increasing = w[i] > old_w[i] + tol

        invalid_new_entry = (old_w[i] <= tol) and (target_usd < mi)
        invalid_top_up = (old_w[i] > tol) and increasing and (target_usd < mi) and (old_usd < mi)

        if invalid_new_entry:
            residual += w[i]
            blocked.append((fund, "new entry", target_usd, mi))
            w[i] = 0.0
        elif invalid_top_up:
            residual += max(w[i] - old_w[i], 0.0)
            blocked.append((fund, "top-up", target_usd, mi))
            w[i] = old_w[i]

    def _redistribute_to_existing(residual_weight):
        """Redistribute residual to currently positive weights with spare capacity."""
        if residual_weight <= tol:
            return residual_weight

        while residual_weight > tol:
            recipients = [
                i for i, fund in enumerate(funds)
                if w[i] > tol and (ub[i] - w[i]) > tol]
            if not recipients:
                break

            base = np.array([
                max(target_w[i], w[i], old_w[i], tol) for i in recipients
            ], dtype=float)
            shares = base / base.sum()

            allocated = 0.0
            for share, idx in zip(shares, recipients):
                cap = ub[idx] - w[idx]
                add = min(cap, residual_weight * share)
                if add > tol:
                    w[idx] += add
                    allocated += add

            if allocated <= tol:
                break
            residual_weight -= allocated
        return residual_weight

    residual = _redistribute_to_existing(residual)

    while residual > tol:
        new_candidates = []
        for i, fund in enumerate(funds):
            if w[i] > tol:
                continue
            cap = ub[i] - w[i]
            if cap <= tol:
                continue
            required_entry = max(min_w[i], tol)
            if cap + tol >= required_entry and residual + tol >= required_entry:
                priority = max(target_w[i], old_w[i], 0.0)
                new_candidates.append((priority, cap, required_entry, i))
        if not new_candidates:
            break

        new_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, cap, required_entry, idx = new_candidates[0]
        add = min(cap, residual)
        if add + tol < required_entry:
            break
        add = max(add, required_entry)
        add = min(add, cap, residual)
        if add <= tol:
            break

        w[idx] += add
        residual -= add
        residual = _redistribute_to_existing(residual)

    if residual > 1e-8:
        print(f"  ⚠  Residual min-investment weight of {residual:.6f} could not be fully redistributed.")

    total = w.sum()
    if total > 0:
        w = w / total

    for fund, mode, target_usd, mi in blocked:
        print(f"  ⚠  MIN INVEST ADJUST: '{fund}' {mode} target ${target_usd:,.0f} "
              f"was below minimum ${mi:,.0f} — adjusted and redistributed.")

    return dict(zip(funds, w))

# ─────────────────────────────────────────────
# MASTER ELIGIBILITY FUNCTION
# ─────────────────────────────────────────────
def get_investable_universe(
    as_of_date,
    current_weights = None,
    current_aum     = None,
    returns_df      = None,
    qual_df         = None,
    profile_df      = None,
    rebal_freq      = REBAL_FREQUENCY,
    min_months      = MIN_TRACK_RECORD):
    if returns_df      is None: returns_df      = returns_clean
    if qual_df         is None: qual_df         = qual_clean
    if profile_df      is None: profile_df      = fund_profile
    if current_weights is None: current_weights = {}
    if current_aum     is None: current_aum     = TOTAL_CAPITAL

    as_of_date = pd.Timestamp(as_of_date)
    print(f"\n{'─'*60}")
    print(f"Rebalance date : {as_of_date.date()}  |  Freq : {rebal_freq}"
          f"  |  Current AUM : ${current_aum:,.0f}")
    print(f"{'─'*60}")
    print(f"  [Currently invested before rebalance] {len(current_weights)} fund(s)")

    c1 = filter_track_record(returns_df, as_of_date, min_months)
    print(f"  [Track Record ≥{min_months}M]   eligible: {len(c1)}")

    as_ym        = (as_of_date.year, as_of_date.month)
    active_funds = last_real_date[
        last_real_date.apply(
            lambda ts: (ts.year, ts.month) if pd.notna(ts) else (0, 0)) >= as_ym].index
    c1           = c1.intersection(active_funds)
    print(f"  [Active at rebal date]         eligible: {len(c1)}")

    if MIN_INVEST_THRESHOLD:
        c2       = filter_min_investment(profile_df.loc[c1], current_aum)
        eligible = c1.intersection(c2)
        print(f"  [Min Investment]               eligible: {len(eligible)}")
    else:
        eligible = c1
        print(f"  [Min Investment]               SKIPPED (MIN_INVEST_THRESHOLD=False)")

    window = REBAL_WINDOW_DAYS.get(rebal_freq, 90)

    all_held_funds      = sorted(current_weights.keys())
    held_in_profile     = [f for f in all_held_funds if f in profile_df.index]
    active_held_funds   = [
        f for f in held_in_profile
        if (
            f in last_real_date.index and
            pd.notna(last_real_date[f]) and
            (last_real_date[f].year, last_real_date[f].month) >= as_ym)]
    forced_back_in      = [f for f in active_held_funds if f not in eligible]

    if forced_back_in:
        print(f"  [Held-fund override] forcing {len(forced_back_in)} currently held ACTIVE fund(s) back "
              f"into universe (would have been filtered out): {forced_back_in}")
        eligible = eligible.union(pd.Index(forced_back_in))

    liq = profile_df.loc[eligible, ["total_exit_days", "total_entry_days"]].copy()

    def _exit_frac_for_fund(fund):
        total_days = float(liq.loc[fund, "total_exit_days"])
        if total_days <= window:
            return 1.0
        return 1.0 if exit_request_matured(fund, as_of_date) else 0.0

    def _entry_frac_for_fund(fund):
        total_days = float(liq.loc[fund, "total_entry_days"])
        if total_days <= window:
            return 1.0
        return 1.0 if entry_request_matured(fund, as_of_date) else 0.0

    liq["max_exit_frac"]  = [_exit_frac_for_fund(f) for f in liq.index]
    liq["max_entry_frac"] = [_entry_frac_for_fund(f) for f in liq.index]
    illiquid_entry = eligible[liq["max_entry_frac"] < 1.0]
    illiquid_exit  = eligible[liq["max_exit_frac"]  < 1.0]
    print(f"  [Liquidity — discrete window rule with pending notices]")
    print(f"    Funds blocked for new entry/increase this round : {len(illiquid_entry)}")
    print(f"    Funds blocked for redemption this round         : {len(illiquid_exit)}")
    matured_exit  = [f for f in eligible if exit_request_matured(f, as_of_date)]
    matured_entry = [f for f in eligible if entry_request_matured(f, as_of_date)]
    print(f"    Funds with matured redemption notice            : {len(matured_exit)}")
    print(f"    Funds with matured subscription notice          : {len(matured_entry)}")

    hard_locked = [f for f in eligible if is_hard_locked(f, as_of_date)]
    soft_locked = [f for f in eligible if is_soft_locked(f, as_of_date)]
    print(f"  [Hard locked — cannot REDUCE; CAN increase] : {len(hard_locked)}")
    print(f"  [Soft locked — can reduce but penalty applies]: {len(soft_locked)}")

    if len(eligible) == 0:
        print("  ⚠  No eligible funds.")
        return eligible, pd.DataFrame(), {}

    cols       = returns_df.columns[returns_df.columns < as_of_date]
    ret_window = returns_df.loc[eligible, cols].copy()

    liq_fracs = {
        fund: (
            float(liq.loc[fund, "max_exit_frac"])  if fund in liq.index else 1.0,
            float(liq.loc[fund, "max_entry_frac"]) if fund in liq.index else 1.0)
        for fund in eligible}

    result = {
        "funds"          : eligible.tolist(),
        "n_assets"       : len(eligible),
        "returns_window" : ret_window,
        "hard_locked"    : hard_locked,
        "soft_locked"    : soft_locked,
        "liq_fracs"      : liq_fracs,
        "illiquid_entry" : illiquid_entry.tolist(),
        "illiquid_exit"  : illiquid_exit.tolist(),
        "current_aum"    : current_aum,
        "rebal_freq"     : rebal_freq,
        "as_of_date"     : as_of_date}

    return eligible, ret_window, result

# ─────────────────────────────────────────────
# REBALANCE EXECUTION
# ─────────────────────────────────────────────
def execute_rebalance(
    new_weights,
    old_weights,
    portfolio_value,
    as_of_date,
    profile_df  = None,
    liq_fracs   = None):
    """
    Execute the rebalance: apply trades, enforce hard-lock floors, compute
    soft-lock penalties, update lockup_registry, and rebuild weights from
    post-trade dollar holdings after penalties.
    """
    if profile_df is None:
        profile_df = fund_profile
    if liq_fracs is None:
        liq_fracs = {}

    as_of_date = pd.Timestamp(as_of_date)
    total_penalty = 0.0
    trade_log     = []

    working_weights = {f: float(w) for f, w in new_weights.items()}
    old_weights = {f: float(w) for f, w in old_weights.items()}
    all_funds = sorted(set(working_weights.keys()) | set(old_weights.keys()))

    executed_usd = {}

    for fund in all_funds:
        old_w        = float(old_weights.get(fund, 0.0))
        new_w        = float(working_weights.get(fund, 0.0))
        old_usd      = old_w * portfolio_value
        target_usd   = new_w * portfolio_value
        penalty_paid = 0.0
        fund_exit_frac = liq_fracs.get(fund, (1.0, 1.0))[0] if liq_fracs else 1.0

        # Increases: always allowed by lock-up, subject to min investment.
        if target_usd > old_usd + 1e-10:
            mi = profile_df.loc[fund, "min_investment"] if (fund in profile_df.index) else np.nan
            proposed_usd = target_usd
            invalid_new_entry = (old_usd <= 1e-10) and pd.notna(mi) and mi > 0 and proposed_usd < mi
            invalid_top_up    = (old_usd > 1e-10) and pd.notna(mi) and mi > 0 and proposed_usd < mi

            if invalid_new_entry or invalid_top_up:
                print(f"  ⚠  MIN INVEST BLOCKED: '{fund}' requires ${mi:,.0f} but resulting allocation is only ${proposed_usd:,.0f}.")
                target_usd = old_usd
            else:
                register_entry(fund, as_of_date, profile_df, tranche_usd=max(target_usd - old_usd, 0.0))

        elif target_usd + 1e-10 < old_usd:
            if fund_exit_frac == 0.0:
                target_usd = old_usd
                if is_hard_locked(fund, as_of_date):
                    print(f"  ⚠  HARD LOCK + NOTICE NOT MATURED: '{fund}' reduction blocked — no exit notice on file.")
                elif is_soft_locked(fund, as_of_date):
                    print(f"  ⚠  SOFT LOCK + NOTICE NOT MATURED: '{fund}' reduction blocked — no exit notice on file.")
            else:
                requested_sell_usd = max(old_usd - target_usd, 0.0)
                actual_sell_usd = requested_sell_usd

                if is_hard_locked(fund, as_of_date):
                    locked_usd_floor = locked_usd_amount(fund, as_of_date)
                    expired_tracked_usd = sum(t["usd"] for t in _expired_tranches(fund, as_of_date))
                    sellable_usd = max(old_usd - locked_usd_floor, 0.0)
                    allowed_sell = min(requested_sell_usd, sellable_usd)

                    if allowed_sell + 1e-10 < requested_sell_usd:
                        latest_expiry = max(t["expiry"] for t in _active_tranches(fund, as_of_date))
                        blocked_amount = requested_sell_usd - allowed_sell
                        print(
                            f"  ⚠  HARD LOCK BLOCK: '{fund}' active_locked=${locked_usd_floor:,.0f} "
                            f"(last tranche expires {latest_expiry.date()}). "
                            f"Proposed sell ${requested_sell_usd:,.0f} → allowed ${allowed_sell:,.0f} "
                            f"| blocked ${blocked_amount:,.0f}.")
                    consumed_tracked_free = consume_free_tranches(
                        fund, as_of_date, min(allowed_sell, expired_tracked_usd))
                    untracked_free_sell = max(allowed_sell - consumed_tracked_free, 0.0)
                    actual_sell_usd = consumed_tracked_free + untracked_free_sell
                    target_usd = old_usd - actual_sell_usd
                elif APPLY_SOFT_PENALTY and is_soft_locked(fund, as_of_date):
                    actual_sell_usd, penalised_usd = consume_soft_tranches(fund, as_of_date, requested_sell_usd)
                    penalty_pct = profile_df.loc[fund, "penalty_decimal"] if fund in profile_df.index else 0.0
                    penalty_paid = max(penalised_usd, 0.0) * penalty_pct
                    total_penalty += penalty_paid
                    target_usd = old_usd - actual_sell_usd
                else:
                    if fund in lockup_registry:
                        consume_free_tranches(fund, as_of_date, requested_sell_usd)
                    target_usd = max(target_usd, 0.0)

        executed_usd[fund] = max(target_usd, 0.0)
        new_w_final = executed_usd[fund] / portfolio_value if portfolio_value > 0 else 0.0
        old_w_final = old_usd / portfolio_value if portfolio_value > 0 else 0.0
        trade_log.append({
            "fund"        : fund,
            "old_weight"  : old_w_final,
            "new_weight"  : new_w_final,
            "delta_weight": new_w_final - old_w_final,
            "trade_usd"   : executed_usd[fund] - old_usd,
            "penalty_usd" : penalty_paid})

    net_portfolio_value = portfolio_value - total_penalty
    if net_portfolio_value <= 0:
        raise ValueError("Net portfolio value became non-positive after penalties.")

    gross_holdings = sum(max(v, 0.0) for v in executed_usd.values())
    scaling = (net_portfolio_value / gross_holdings) if gross_holdings > 0 else 1.0
    executed_usd = {fund: max(usd, 0.0) * scaling for fund, usd in executed_usd.items()}

    executed_weights = {
        fund: usd / net_portfolio_value
        for fund, usd in executed_usd.items()
        if usd > 1e-12}

    print(f"  Rebalance executed | Penalties: ${total_penalty:,.0f} | Net AUM: ${net_portfolio_value:,.0f}")

    return pd.DataFrame(trade_log), total_penalty, net_portfolio_value, executed_weights


# ─────────────────────────────────────────────
# REBALANCE DATE SCHEDULE
# ─────────────────────────────────────────────
first_date = returns_clean.columns.min()
last_date  = returns_clean.columns.max()

def build_rebal_schedule(rebal_freq=REBAL_FREQUENCY, rolling_window=ROLLING_WINDOW):
    _end = last_date + pd.offsets.MonthEnd(0)
    return pd.date_range(
        start = first_date + pd.DateOffset(months=rolling_window),
        end   = _end,
        freq  = rebal_freq)

# ─────────────────────────────────────────────
# EXPORT: Fund MTD Summary 
# ─────────────────────────────────────────────
mtd_count = returns_clean.notna().sum(axis=1)
all_dates  = returns_clean.columns.sort_values()

def get_liquidation_date(fund):
    lrd = last_real_date[fund]
    if pd.isna(lrd) or lrd >= DATASET_END:
        return pd.NaT
    later = all_dates[all_dates > lrd]
    return later[0] if len(later) > 0 else pd.NaT

def is_liquidation_month(fund, month):
    liq_date = get_liquidation_date(fund)
    return pd.notna(liq_date) and pd.Timestamp(month) == pd.Timestamp(liq_date)

def cleanup_liquidated_fund(fund):
    pending_exit_registry.pop(fund, None)
    pending_entry_registry.pop(fund, None)
    lockup_registry.pop(fund, None)

liquidation_date = pd.Series(
    {fund: get_liquidation_date(fund) for fund in returns_clean.index},
    name="Liquidated Date")

is_liquidated = liquidation_date.notna()
status_label  = is_liquidated.map({True: "Liquidated", False: "Active"})

mtd_summary = pd.DataFrame({
    "Fund Name"       : returns_clean.index,
    "Status"          : status_label.values,
    "MTD Count"       : mtd_count.values,
    "Inception Date"  : inception_dates.values,
    "Last Real MTD"   : last_real_date.values,
    "Liquidated Date" : liquidation_date.values,
}).reset_index(drop=True)

for col in ("Inception Date", "Last Real MTD", "Liquidated Date"):
    mtd_summary[col] = pd.to_datetime(
        mtd_summary[col], errors="coerce"
    ).dt.strftime("%b %Y").fillna("—")

n_active_funds = (mtd_summary["Status"] == "Active").sum()
n_liq_funds    = (mtd_summary["Status"] == "Liquidated").sum()

print(f"\nMTD Export Summary:")
print(f"  Total funds  : {len(mtd_summary)}")
print(f"  Active       : {n_active_funds}")
print(f"  Liquidated   : {n_liq_funds}")
print(f"  Dataset range: {DATASET_END - pd.DateOffset(months=len(all_dates)-1):%b %Y} "
      f"→ {DATASET_END:%b %Y}")

OUTPUT_PATH = r"C:\Users\feriimso\OneDrive - FERI AG\Desktop\Thesis - Data\MTD Summary.xlsx"

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "MTD Summary"

HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=11)
HEADER_FILL = PatternFill("solid", start_color="1F3864")
ALT_FILL    = PatternFill("solid", start_color="DCE6F1")
NO_FILL     = PatternFill("solid", start_color="FFFFFF")
LIQ_FILL    = PatternFill("solid", start_color="FCE4D6")
TOTAL_FILL  = PatternFill("solid", start_color="F2F2F2")
BODY_FONT   = Font(name="Arial", size=10)
BOLD_FONT   = Font(name="Arial", bold=True, size=10)
LIQ_FONT    = Font(name="Arial", size=10, color="C00000")
CENTER      = Alignment(horizontal="center", vertical="center")
LEFT        = Alignment(horizontal="left",   vertical="center")
THIN        = Border(
    left   = Side(style="thin", color="BFBFBF"),
    right  = Side(style="thin", color="BFBFBF"),
    top    = Side(style="thin", color="BFBFBF"),
    bottom = Side(style="thin", color="BFBFBF"))

headers    = ["#", "Fund Name", "Status", "MTD Count", "Inception Date", "Last Real MTD", "Liquidated Date"]
col_widths = [5,55,14,12,16,16,18]

for col_idx, (header, width) in enumerate(zip(headers, col_widths), start=1):
    cell           = ws.cell(row=1, column=col_idx, value=header)
    cell.font      = HEADER_FONT
    cell.fill      = HEADER_FILL
    cell.alignment = CENTER
    cell.border    = THIN
    ws.column_dimensions[get_column_letter(col_idx)].width = width

ws.row_dimensions[1].height = 20

for row_idx, row in mtd_summary.iterrows():
    excel_row  = row_idx + 2
    liquidated = row["Status"] == "Liquidated"
    row_fill   = LIQ_FILL if liquidated else (ALT_FILL if row_idx % 2 == 0 else NO_FILL)

    values = [
        row_idx + 1,
        row["Fund Name"],
        row["Status"],
        row["MTD Count"],
        row["Inception Date"],
        row["Last Real MTD"],
        row["Liquidated Date"]]
    aligns = [CENTER, LEFT, CENTER, CENTER, CENTER, CENTER, CENTER]

    for col_idx, (val, align) in enumerate(zip(values, aligns), start=1):
        cell           = ws.cell(row=excel_row, column=col_idx, value=val)
        cell.fill      = row_fill
        cell.alignment = align
        cell.border    = THIN
        cell.font      = LIQ_FONT if (liquidated and col_idx in (2, 3)) else BODY_FONT

ws.freeze_panes = "A2"
ws.auto_filter.ref = f"A1:G{len(mtd_summary) + 1}"

summary_row  = len(mtd_summary) + 2
summary_data = [
    (1, "TOTAL",  CENTER),
    (2, f"{len(mtd_summary)} funds  ({n_active_funds} active / {n_liq_funds} liquidated)", LEFT),
    (3, "",       CENTER),
    (4, f"=SUM(D2:D{summary_row - 1})", CENTER),
    (5, "",       CENTER),
    (6, "",       CENTER),
    (7, "",       CENTER)]
for col_idx, val, align in summary_data:
    cell           = ws.cell(row=summary_row, column=col_idx, value=val)
    cell.font      = BOLD_FONT
    cell.fill      = TOTAL_FILL
    cell.alignment = align
    cell.border    = THIN

wb.save(OUTPUT_PATH)
print(f"\n✅  MTD summary saved → {OUTPUT_PATH}")

# REGIME ENGINE
class RegimeFitResult:
    """Container for a fitted 2-state HMM-AR(1) on a regional vol index."""
    __slots__ = (
        "region", "as_of_date", "crisis_regime", "P",
        "E_duration_normal", "E_duration_crisis",
        "last_filtered_probs", "fitted_smoothed_probs",
        "realized_vol_history", "source")
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

_HMM_CACHE: dict = {}   

def _normalise_region(raw: str) -> str:
    return _REGION_ALIASES.get(raw.lower().strip(), "Global")

def build_fund_region_map(qual_df, region_col: str = "Region") -> dict:
    """Return {fund_name: canonical_region_string} from qual data."""
    if region_col not in qual_df.columns:
        _warnings.warn("[RegimeModule] 'Region' column not found — all funds → 'Global'.")
        return {f: "Global" for f in qual_df.index}
    return {f: _normalise_region(str(qual_df.at[f, region_col]))
            for f in qual_df.index}

def build_vol_index_cache(excel_path: str = None) -> dict:
    if excel_path is None:
        excel_path = FILE_PATH          

    unique_tickers = set(REGION_VOL_TICKERS.values()) | {REGIME_VOL_FALLBACK_TICKER}
    cache = {}

    for ticker in unique_tickers:
        try:
            df = pd.read_excel(excel_path, sheet_name=ticker)
            # Expect columns: Date, <ticker value>
            date_col = df.columns[0]
            val_col  = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
            df = df.dropna(subset=[date_col, val_col])
            df = df.sort_values(date_col)
            s = pd.Series(
                df[val_col].values,
                index=pd.DatetimeIndex(df[date_col].values),
                name=ticker,
                dtype=float)
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            # Infer frequency to suppress statsmodels warning
            s.index.freq = pd.infer_freq(s.index)
            cache[ticker] = s
            print(f"  [RegimeModule] Loaded {ticker}: {len(s)} obs "
                  f"({s.index[0].date()} → {s.index[-1].date()})")
        except Exception as exc:
            _warnings.warn(f"[RegimeModule] Could not load sheet '{ticker}': {exc} "
                           f"— will use realized-vol fallback for affected regions.")
            cache[ticker] = pd.Series(dtype=float, name=ticker)
    return cache

def get_vol_series_for_region(region: str, vol_cache: dict) -> pd.Series:
    ticker = REGION_VOL_TICKERS.get(region, REGIME_VOL_FALLBACK_TICKER)
    s = vol_cache.get(ticker, pd.Series(dtype=float))
    if len(s) < 252:
        s = vol_cache.get(REGIME_VOL_FALLBACK_TICKER, pd.Series(dtype=float))
    return s

def _fallback_regime_result(region, as_of_date, vol_series) -> RegimeFitResult:
    """Realized-vol threshold fallback when HMM fitting fails."""
    if len(vol_series) < 2:
        P = np.array([[0.95, 0.05], [0.20, 0.80]])
        return RegimeFitResult(
            region=region, as_of_date=as_of_date, crisis_regime=1, P=P,
            E_duration_normal=20.0, E_duration_crisis=5.0,
            last_filtered_probs=np.array([0.5, 0.5]),
            fitted_smoothed_probs=pd.DataFrame(),
            realized_vol_history=vol_series, source="fallback")
    rolling_75 = vol_series.rolling(252, min_periods=60).quantile(0.75)
    crisis_flag = (vol_series > rolling_75).astype(int)
    trans = np.zeros((2, 2))
    flags = crisis_flag.values
    for i in range(len(flags) - 1):
        trans[int(flags[i]), int(flags[i+1])] += 1
    for r in range(2):
        rs = trans[r].sum()
        trans[r] = trans[r] / rs if rs > 0 else ([0.95, 0.05] if r == 0 else [0.20, 0.80])
    p_crisis_now = float(crisis_flag.iloc[-5:].mean()) if len(crisis_flag) >= 5 else 0.5
    alpha_T = np.array([1.0 - p_crisis_now, p_crisis_now])
    E_normal = 1.0 / max(1.0 - trans[0, 0], 1e-6)
    E_crisis = 1.0 / max(1.0 - trans[1, 1], 1e-6)
    return RegimeFitResult(
        region=region, as_of_date=as_of_date, crisis_regime=1, P=trans,
        E_duration_normal=E_normal, E_duration_crisis=E_crisis,
        last_filtered_probs=alpha_T, fitted_smoothed_probs=pd.DataFrame(),
        realized_vol_history=vol_series, source="realized_vol_only")

def get_or_fit_regime(region: str, as_of_date, vol_cache: dict) -> RegimeFitResult:
    """
    Return a cached (or freshly fitted) RegimeFitResult for (region, as_of_date).
    Historical regime identification uses HMM-AR(1) on daily log-returns of the
    regional implied-vol index up to as_of_date (no look-ahead).
    Falls back to realized-vol threshold on any failure.
    """
    as_of_date = pd.Timestamp(as_of_date).tz_localize(None)  # always tz-naive
    cache_key  = (region, as_of_date.strftime("%Y-%m"))
    if cache_key in _HMM_CACHE:
        return _HMM_CACHE[cache_key]

    vol_series = get_vol_series_for_region(region, vol_cache)
    # Strip timezone from vol index so comparison with tz-naive as_of_date works
    if isinstance(vol_series.index, pd.DatetimeIndex) and vol_series.index.tz is not None:
        vol_series = vol_series.copy()
        vol_series.index = vol_series.index.tz_localize(None)
    # Only filter if index is DatetimeIndex (empty fallback Series has RangeIndex)
    if isinstance(vol_series.index, pd.DatetimeIndex):
        vol_series = vol_series[vol_series.index <= as_of_date]

    # Need at least ~2 years of daily data for stable HMM estimation.
    if len(vol_series) < 504:
        result = _fallback_regime_result(region, as_of_date, vol_series)
        _HMM_CACHE[cache_key] = result
        return result

    log_ret = np.log(vol_series / vol_series.shift(1)).dropna()
    if len(log_ret) > HMM_MAX_DAILY_OBS:
        log_ret = log_ret.iloc[-HMM_MAX_DAILY_OBS:]

    try:
        log_ret_plain = pd.Series(log_ret.values, name=log_ret.name)
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            mod = _MarkovAR(log_ret_plain, k_regimes=2, order=1, trend="c",
                            switching_ar=True, switching_variance=True)
            res = mod.fit(search_reps=20, em_iter=20, disp=False)
        # Re-attach DatetimeIndex so _monthly_crisis_probs can map to months.
        # AR(1) drops the first observation, so the index is log_ret.index[1:].
        _idx = log_ret.index[1:]
        try:
            if len(_idx) == len(res.smoothed_marginal_probabilities):
                res.smoothed_marginal_probabilities = pd.DataFrame(
                    res.smoothed_marginal_probabilities.values,
                    index=_idx)
                res.filtered_marginal_probabilities = pd.DataFrame(
                    res.filtered_marginal_probabilities.values,
                    index=_idx)
        except Exception:
            pass   

        probs_np = res.smoothed_marginal_probabilities.to_numpy()
        y = res.model.endog
        var_regimes = []
        for k in range(2):
            w = probs_np[:, k]
            mu_k = np.sum(w * y) / (np.sum(w) + 1e-12)
            var_regimes.append(np.sum(w * (y - mu_k)**2) / (np.sum(w) + 1e-12))
        crisis_regime = int(np.argmax(var_regimes))

        P = res.regime_transition
        if P.ndim == 3: P = P[:, :, 0]
        if not np.allclose(P.sum(axis=1), 1.0, atol=1e-4): P = P.T
        p_nn = P[1 - crisis_regime, 1 - crisis_regime]
        p_cc = P[crisis_regime, crisis_regime]

        fit_result = RegimeFitResult(
            region=region, as_of_date=as_of_date,
            crisis_regime=crisis_regime, P=P,
            E_duration_normal=1.0 / max(1.0 - p_nn, 1e-6),
            E_duration_crisis=1.0 / max(1.0 - p_cc, 1e-6),
            last_filtered_probs=res.filtered_marginal_probabilities.iloc[-1].values,
            fitted_smoothed_probs=res.smoothed_marginal_probabilities,
            realized_vol_history=vol_series, source="hmm")
    except Exception as exc:
        _warnings.warn(f"[RegimeModule] HMM failed for {region} at {as_of_date.date()}: {exc}")
        fit_result = _fallback_regime_result(region, as_of_date, vol_series)

    _HMM_CACHE[cache_key] = fit_result
    return fit_result

def _rebal_horizon_months(rebal_freq: str = "QE") -> int:
    return {"M": 1, "ME": 1, "Q": 3, "QE": 3, "6M": 6, "YE": 12}.get(rebal_freq, 3)

def regime_probs_at_horizon(fit_result: RegimeFitResult, months_ahead: int) -> dict:
    """P(state at T + months_ahead) = alpha_T @ P^(months_ahead * DAYS_PER_MONTH)."""
    h = months_ahead * DAYS_PER_MONTH
    P_h = np.linalg.matrix_power(fit_result.P, h)
    alpha_h = fit_result.last_filtered_probs @ P_h
    p_crisis = float(np.clip(alpha_h[fit_result.crisis_regime], 0.0, 1.0))
    return {"p_normal": 1.0 - p_crisis, "p_crisis": p_crisis}

def _monthly_crisis_probs(fit_result: RegimeFitResult,
                           monthly_dates: pd.DatetimeIndex) -> pd.Series:
    """Map daily HMM smoothed probs (or fallback vol) to monthly crisis probabilities."""
    if not fit_result.fitted_smoothed_probs.empty and fit_result.source == "hmm":
        daily_crisis = fit_result.fitted_smoothed_probs.iloc[:, fit_result.crisis_regime].copy()
        daily_crisis.index = pd.to_datetime(daily_crisis.index)
        # Strip timezone if present
        if daily_crisis.index.tz is not None:
            daily_crisis.index = daily_crisis.index.tz_localize(None)
    else:
        vol = fit_result.realized_vol_history.copy()
        if vol.index.tz is not None:
            vol.index = vol.index.tz_localize(None)
        if len(vol) == 0:
            return pd.Series(0.5, index=monthly_dates)
        rolling_75 = vol.rolling(252, min_periods=60).quantile(0.75)
        daily_crisis = (vol > rolling_75).astype(float)

    # Ensure monthly_dates is also tz-naive
    monthly_dates_naive = monthly_dates.tz_localize(None) if monthly_dates.tz is not None else monthly_dates

    result = []
    for d in monthly_dates_naive:
        month_start = d - pd.offsets.MonthBegin(1)
        mask = (daily_crisis.index > month_start) & (daily_crisis.index <= d)
        vals = daily_crisis[mask]
        if len(vals) == 0:
            prior = daily_crisis[daily_crisis.index <= d]
            prob = float(prior.iloc[-1]) if len(prior) > 0 else 0.5
        else:
            prob = float(vals.mean())
        result.append(prob)
    return pd.Series(result, index=monthly_dates)

def get_regime_estimates(
    funds: list,
    hist_cols,
    returns_df,
    as_of_date,
    fund_region_map: dict,
    vol_cache: dict,
    rebal_freq: str = "QE",
    need_matrix: bool = False) -> dict:
    """
    Compute regime-conditioned mean vector, covariance matrix, and (optionally)
    regime-weighted returns matrix for a list of funds.

    Each fund's mu is computed using its own region's HMM regime classification.
    The covariance is computed using the dominant region's regime classification
    applied jointly across all funds (law of total variance decomposition).

    Returns dict with keys: mu_hat, cov_hat, R_hat (if need_matrix),
    p_normal_by_fund, p_crisis_by_fund, regime_label.
    """
    as_of_date     = pd.Timestamp(as_of_date)
    horizon_months = _rebal_horizon_months(rebal_freq)
    n              = len(funds)

    regions = [fund_region_map.get(f, "Global") for f in funds]

    # Fit / retrieve HMM for each unique region; compute forward probs
    unique_regions = list(set(regions))
    fit_results = {r: get_or_fit_regime(r, as_of_date, vol_cache) for r in unique_regions}
    fwd_probs   = {r: regime_probs_at_horizon(fit_results[r], horizon_months)
                   for r in unique_regions}

    p_normals = np.array([fwd_probs[r]["p_normal"] for r in regions])
    p_crises  = np.array([fwd_probs[r]["p_crisis"]  for r in regions])
    labels    = ["Crisis" if pc >= CRISIS_PROB_THRESHOLD else "Normal" for pc in p_crises]

    R = np.nan_to_num(returns_df.loc[funds, hist_cols].values, nan=0.0)  # (n, T)

    # Pre-compute monthly crisis probs per region (avoid redundant calls)
    mcp_by_region = {r: _monthly_crisis_probs(fit_results[r], hist_cols)
                     for r in unique_regions}

    # ── Per-fund regime-conditioned means ────────────────────────────────
    mu_normals = np.zeros(n)
    mu_crises  = np.zeros(n)
    for i, (fund, region) in enumerate(zip(funds, regions)):
        mcp         = mcp_by_region[region]
        is_crisis_t = (mcp.values >= CRISIS_PROB_THRESHOLD)
        is_normal_t = ~is_crisis_t
        r_i = R[i, :]
        mu_normals[i] = float(r_i[is_normal_t].mean() * 12) if is_normal_t.sum() >= 6 else float(r_i.mean() * 12)
        mu_crises[i]  = float(r_i[is_crisis_t].mean() * 12) if is_crisis_t.sum() >= 6 else float(r_i.mean() * 12)
    mu_hat = p_normals * mu_normals + p_crises * mu_crises

    _T = len(hist_cols)

    is_crisis_by_region = {
        r: (mcp_by_region[r].values >= CRISIS_PROB_THRESHOLD)
        for r in unique_regions}
    is_normal_by_region = {r: ~v for r, v in is_crisis_by_region.items()}

    # Per-region sample covariance matrices (normal and crisis)
    full_cov = np.cov(R, ddof=1) * 12 + np.eye(n) * 1e-6

    def _masked_cov(mask):
        if mask.sum() < 6:
            return full_cov
        R_sub = R[:, mask]
        return (np.cov(R_sub, ddof=1) * 12
                if R_sub.shape[1] > 1 else np.eye(n) * 1e-4) + np.eye(n) * 1e-6

    cov_normal_by_region = {r: _masked_cov(is_normal_by_region[r]) for r in unique_regions}
    cov_crisis_by_region = {r: _masked_cov(is_crisis_by_region[r]) for r in unique_regions}

    # Pairwise-blended covariance matrix
    cov_hat = np.zeros((n, n))
    diff_vec = mu_normals - mu_crises   

    for i in range(n):
        r_i   = regions[i]
        pc_i  = p_crises[i]
        pn_i  = p_normals[i]
        for j in range(i, n):
            r_j   = regions[j]
            pc_j  = p_crises[j]
            pn_j  = p_normals[j]

            # Pairwise blend weights
            pc_ij = (pc_i + pc_j) / 2.0
            pn_ij = 1.0 - pc_ij

            # Use the average of the two region-specific cov matrices
            cov_n_ij = (cov_normal_by_region[r_i][i, j] +
                        cov_normal_by_region[r_j][i, j]) / 2.0
            cov_c_ij = (cov_crisis_by_region[r_i][i, j] +
                        cov_crisis_by_region[r_j][i, j]) / 2.0

            # Law of total covariance
            val = (pn_ij * cov_n_ij
                   + pc_ij * cov_c_ij
                   + pn_ij * pc_ij * diff_vec[i] * diff_vec[j])

            cov_hat[i, j] = val
            cov_hat[j, i] = val

    # Symmetrise and ensure positive definiteness
    cov_hat = (cov_hat + cov_hat.T) / 2.0
    eigmin  = np.linalg.eigvalsh(cov_hat).min()
    if eigmin < 1e-8:
        cov_hat += np.eye(n) * (abs(eigmin) + 1e-6)

    # Diagnostic print
    avg_pc = float(p_crises.mean())
    avg_pn = float(p_normals.mean())
    # Report per-region split for information
    region_summary = " | ".join(
        f"{r[:8]}:n{is_normal_by_region[r].sum()}/c{is_crisis_by_region[r].sum()}"
        for r in sorted(unique_regions))
    print(f"  [Regime] {as_of_date.date()} | {region_summary} | "
          f"avg P(crisis fwd)={avg_pc:.2f} | src={fit_results[list(unique_regions)[0]].source}")

    result = {
        "mu_hat"           : mu_hat,
        "cov_hat"          : cov_hat,
        "p_normal_by_fund" : list(p_normals),
        "p_crisis_by_fund" : list(p_crises),
        "regime_label"     : labels}

    if need_matrix:
        # Regime-weighted returns matrix: each month weighted by how well it
        # matches the expected forward regime mix, averaged across all funds.
        avg_mcp = np.mean(
            np.stack([mcp_by_region[r].values for r in regions], axis=0),
            axis=0).clip(0, 1)
        weights  = avg_pn * (1 - avg_mcp) + avg_pc * avg_mcp
        weights /= (weights.sum() + 1e-12)
        T        = len(hist_cols)
        result["R_hat"] = R * (weights * T)[None, :]
    return result

def build_regime_forecast_table_all_regions(
    vol_cache: dict, as_of_date, months_list=(1, 3, 6, 9, 12), rebal_freq="QE") -> pd.DataFrame:
    """Forecast crisis/normal probabilities for all regions. Useful for Excel output."""
    as_of_date = pd.Timestamp(as_of_date)
    rows = []
    for region in REGION_VOL_TICKERS:
        fit = get_or_fit_regime(region, as_of_date, vol_cache)
        for m in months_list:
            fwd = regime_probs_at_horizon(fit, m)
            rows.append({"Region": region, "Last_Obs_Date": as_of_date.date(),
                         "Months_Ahead": m, "Horizon_Days": m * DAYS_PER_MONTH,
                         "P_Normal": round(fwd["p_normal"], 4),
                         "P_Crisis": round(fwd["p_crisis"], 4),
                         "HMM_Source": fit.source})
    return pd.DataFrame(rows)

# ── One-time initialisation (runs before the simulation loops) ────────────
fund_region_map = build_fund_region_map(qual_clean, region_col="Region")
print(f"\n[RegimeModule] Fund-region map built for {len(fund_region_map)} funds.")
_region_counts = _Counter(fund_region_map.values())
for _r, _c in sorted(_region_counts.items()):
    print(f"    {_r:<42}: {_c} funds")

if REGIME_SWITCH:
    print("\n[RegimeModule] REGIME_SWITCH=True — loading vol indices from Excel ...")
    vol_cache = build_vol_index_cache(excel_path=FILE_PATH)
    print("[RegimeModule] Vol index cache ready.\n")
else:
    vol_cache = {}
    print("\n[RegimeModule] REGIME_SWITCH=False — no vol data downloaded.\n")

# ═════════════════════════════════════════════════════════════════════════
# MAX-SHARPE OPTIMIZER
# ═════════════════════════════════════════════════════════════════════════

def max_sharpe_weights(
    eligible_funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    soft_locked    = None,
    liq_fracs      = None,
    profile_df     = None,
    rf             = RISK_FREE_RATE,
    window         = ROLLING_WINDOW,
    regime_switch  = False,
    fund_region_map = None,
    vol_cache       = None):
    """
    Maximise Sharpe ratio subject to:
      · weights sum to 1
      · long-only within [lb, ub] bounds from build_constraints()
      · hard-locked funds: lb = locked_weight (cannot sell below floor)
        but CAN increase (ub = old_w + entry_frac * headroom)
      · soft-locked funds: penalty drag on locked portion redeemed
      · no look-ahead: returns strictly < as_of_date
      · regime_switch=True → mu and cov are regime-conditioned weighted estimates
    Returns dict {fund: weight}.
    """
    if profile_df is None:
        profile_df = fund_profile

    as_of_date = pd.Timestamp(as_of_date)

    hist_cols = returns_clean.columns[returns_clean.columns < as_of_date]
    if len(hist_cols) > window:
        hist_cols = hist_cols[-window:]

    ret = returns_clean.loc[eligible_funds, hist_cols].copy()
    ret = ret.dropna(axis=0, how="all")

    funds = ret.index.tolist()
    n     = len(funds)

    if n == 0:
        return {}

    if regime_switch and fund_region_map is not None and vol_cache is not None:
        _reg = get_regime_estimates(
            funds=funds, hist_cols=hist_cols, returns_df=returns_clean,
            as_of_date=as_of_date, fund_region_map=fund_region_map,
            vol_cache=vol_cache, rebal_freq=REBAL_FREQUENCY, need_matrix=False)
        mu  = _reg["mu_hat"]
        cov = _reg["cov_hat"]
    else:
        mu  = np.nanmean(ret.values, axis=1) * 12
        cov = ret.T.cov().fillna(0.0).values * 12
        cov += np.eye(n) * 1e-6

    if soft_locked is None: soft_locked = []
    if liq_fracs   is None: liq_fracs   = {}

    bundle = build_constraints(
        funds           = funds,
        as_of_date      = as_of_date,
        current_weights = current_weights,
        current_aum     = current_aum,
        hard_locked     = hard_locked,
        liq_fracs       = liq_fracs,
        profile_df      = profile_df)

    bounds        = bundle["bounds"]
    old_w_arr     = bundle["old_w_array"]
    penalty_rates = bundle["soft_penalty_rates"]
    free_w_arr    = bundle["soft_free_w"]
    constraints   = bundle["sum_constraint_slsqp"]

    w0 = warm_start(bundle)

    def neg_sharpe_with_grad(w):
        port_ret = float(np.dot(w, mu))
        port_var = float(w @ cov @ w)
        port_std = np.sqrt(max(port_var, 1e-12))

        total_reductions  = np.maximum(old_w_arr - w, 0.0)
        free_reductions   = np.minimum(total_reductions, free_w_arr)
        locked_reductions = total_reductions - free_reductions
        penalty_drag      = float(np.dot(penalty_rates, locked_reductions))

        excess = (port_ret - penalty_drag) - rf
        obj    = -excess / port_std

        locked_threshold = old_w_arr - free_w_arr
        penalty_grad     = np.where(w < locked_threshold, penalty_rates, 0.0)
        d_excess         = mu + penalty_grad
        d_std            = (cov @ w) / port_std
        grad             = -(d_excess * port_std - excess * d_std) / (port_std ** 2)
        return obj, grad
    acceptable_messages = (
        "optimization terminated successfully",
        "positive directional derivative")

    _date_seed = int(as_of_date.value // 10**9) & 0xFFFFFFFF   # 32-bit UNIX timestamp
    _rng_ms = np.random.default_rng(seed=_date_seed)
    lb_arr  = bundle["lb_array"]
    ub_arr  = bundle["ub_array"]

    N_STARTS = 8          # increased from 5 for better coverage of local optima
    random_starts = []
    for _ in range(N_STARTS - 1):
        raw  = _rng_ms.dirichlet(np.ones(n))
        cand = np.clip(raw, lb_arr, ub_arr)
        s    = cand.sum()
        if s > 1e-12:
            cand = cand / s
        cand = np.clip(cand, lb_arr, ub_arr)
        random_starts.append(cand)

    starts     = [w0] + random_starts   # warm-start first, then pre-generated draws
    best_obj   = np.inf
    best_result = None

    for start in starts:
        res = minimize(
            neg_sharpe_with_grad,
            start,
            method      = "SLSQP",
            jac         = True,
            bounds      = bounds,
            constraints = constraints,
            options     = {"ftol": 1e-9, "maxiter": 3000})
        ok = res.success or any(msg in res.message.lower() for msg in acceptable_messages)
        if ok and res.fun < best_obj:
            best_obj    = res.fun
            best_result = res
    result = best_result
    converged = result is not None

    if not converged:
        print(f"  ⚠  Optimizer did not converge on any start — "
              f"falling back to equal weight.")
        w_out     = {}
        pinned_sum_out = 0.0
        for i, f in enumerate(funds):
            if f in hard_locked:
                w_out[f] = old_w_arr[i]
                pinned_sum_out += old_w_arr[i]

        free_funds = [f for f in funds if f not in hard_locked]
        if free_funds:
            eq = (1.0 - pinned_sum_out) / len(free_funds)
            for j, f in enumerate(free_funds):
                idx = funds.index(f)
                w_out[f] = max(eq, lb_arr[idx])
            total_out = sum(w_out.values())
            if total_out > 0:
                w_out = {f: v / total_out for f, v in w_out.items()}
        return w_out

    weights_arr = np.array(result.x, dtype=float)
    weights_arr = np.where(weights_arr > 1e-4, weights_arr, 0.0)
    total = weights_arr.sum()
    if total > 0:
        weights_arr = weights_arr / total

    weights = enforce_minimum_investment_weights(
        weights         = weights_arr,
        funds           = funds,
        current_weights = current_weights,
        current_aum     = current_aum,
        bounds          = bounds,
        profile_df      = profile_df)
    return weights

CVAR_ALPHA = 0.05   # 5% tail → 95% CVaR (change if you prefer 99%)

# ═════════════════════════════════════════════════════════════════════════
# MIN-VARIANCE OPTIMIZER
# ═════════════════════════════════════════════════════════════════════════

def min_variance_weights(
    eligible_funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    soft_locked    = None,
    liq_fracs      = None,
    profile_df     = None,
    rf             = RISK_FREE_RATE,
    window         = ROLLING_WINDOW,
    regime_switch  = False,
    fund_region_map = None,
    vol_cache       = None):
    """
    Minimise portfolio variance subject to:
      · weights sum to 1
      · long-only within [lb, ub] bounds from build_constraints()
      · hard-locked funds: lb = locked_weight (cannot sell below floor)
      · soft-locked funds: (no penalty enters the variance objective, but
        the same bounds are applied for fairness and comparability)
      · no look-ahead: returns strictly < as_of_date
      · regime_switch=True → cov is regime-conditioned weighted estimate
    Returns dict {fund: weight}.
    """
    if profile_df is None:
        profile_df = fund_profile

    as_of_date = pd.Timestamp(as_of_date)

    hist_cols = returns_clean.columns[returns_clean.columns < as_of_date]
    if len(hist_cols) > window:
        hist_cols = hist_cols[-window:]

    ret = returns_clean.loc[eligible_funds, hist_cols].copy()
    ret = ret.dropna(axis=0, how="all")

    funds = ret.index.tolist()
    n     = len(funds)

    if n == 0:
        return {}

    if regime_switch and fund_region_map is not None and vol_cache is not None:
        _reg = get_regime_estimates(
            funds=funds, hist_cols=hist_cols, returns_df=returns_clean,
            as_of_date=as_of_date, fund_region_map=fund_region_map,
            vol_cache=vol_cache, rebal_freq=REBAL_FREQUENCY, need_matrix=False,
        )
        cov = _reg["cov_hat"]
    else:
        cov = ret.T.cov().fillna(0.0).values * 12     
        cov += np.eye(n) * 1e-6                         # ridge regularisation

    if soft_locked is None: soft_locked = []
    if liq_fracs   is None: liq_fracs   = {}

    bundle = build_constraints(
        funds           = funds,
        as_of_date      = as_of_date,
        current_weights = current_weights,
        current_aum     = current_aum,
        hard_locked     = hard_locked,
        liq_fracs       = liq_fracs,
        profile_df      = profile_df)

    bounds      = bundle["bounds"]
    constraints = bundle["sum_constraint_slsqp"]
    lb_arr      = bundle["lb_array"]
    ub_arr      = bundle["ub_array"]

    w0 = warm_start(bundle)
    def portfolio_variance_with_grad(w):
        var  = float(w @ cov @ w)
        grad = 2.0 * (cov @ w)
        return var, grad

    acceptable_messages = (
        "optimization terminated successfully",
        "positive directional derivative")

    _date_seed = (int(as_of_date.value // 10**9) + 0x11223344) & 0xFFFFFFFF
    _rng_mv    = np.random.default_rng(seed=_date_seed)

    N_STARTS = 8
    random_starts = []
    for _ in range(N_STARTS - 1):
        raw  = _rng_mv.dirichlet(np.ones(n))
        cand = np.clip(raw, lb_arr, ub_arr)
        s    = cand.sum()
        if s > 1e-12:
            cand = cand / s
        cand = np.clip(cand, lb_arr, ub_arr)
        random_starts.append(cand)

    starts      = [w0] + random_starts
    best_obj    = np.inf
    best_result = None

    for start in starts:
        res = minimize(
            portfolio_variance_with_grad,
            start,
            method      = "SLSQP",
            jac         = True,
            bounds      = bounds,
            constraints = constraints,
            options     = {"ftol": 1e-9, "maxiter": 3000})
        ok = res.success or any(msg in res.message.lower() for msg in acceptable_messages)
        if ok and res.fun < best_obj:
            best_obj    = res.fun
            best_result = res
    if best_result is None:
        print(f"  ⚠  Min-Variance optimizer did not converge on any start — "
              f"falling back to equal weight.")
        pinned_sum = 0.0
        w_out = {}
        for i, f in enumerate(funds):
            if f in hard_locked:
                w_out[f] = bundle["old_w_array"][i]
                pinned_sum += bundle["old_w_array"][i]
        free_funds = [f for f in funds if f not in hard_locked]
        if free_funds:
            eq = (1.0 - pinned_sum) / len(free_funds)
            for f in free_funds:
                idx = funds.index(f)
                w_out[f] = max(eq, lb_arr[idx])
            total_out = sum(w_out.values())
            if total_out > 0:
                w_out = {f: v / total_out for f, v in w_out.items()}
        return w_out

    weights_arr = np.array(best_result.x, dtype=float)
    weights_arr = np.where(weights_arr > 1e-4, weights_arr, 0.0)
    total = weights_arr.sum()
    if total > 0:
        weights_arr = weights_arr / total

    weights = enforce_minimum_investment_weights(
        weights         = weights_arr,
        funds           = funds,
        current_weights = current_weights,
        current_aum     = current_aum,
        bounds          = bounds,
        profile_df      = profile_df)
    return weights
# ═════════════════════════════════════════════════════════════════════════
# MIN-CVAR OPTIMIZER
# ═════════════════════════════════════════════════════════════════════════

def min_cvar_weights(
    eligible_funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    soft_locked    = None,
    liq_fracs      = None,
    profile_df     = None,
    rf             = RISK_FREE_RATE,
    window         = ROLLING_WINDOW,
    alpha          = CVAR_ALPHA,
    regime_switch  = False,
    fund_region_map = None,
    vol_cache       = None):

    if profile_df is None:
        profile_df = fund_profile

    as_of_date = pd.Timestamp(as_of_date)

    hist_cols = returns_clean.columns[returns_clean.columns < as_of_date]
    if len(hist_cols) > window:
        hist_cols = hist_cols[-window:]

    ret = returns_clean.loc[eligible_funds, hist_cols].copy()
    ret = ret.dropna(axis=0, how="all")

    funds = ret.index.tolist()
    n     = len(funds)

    if n == 0:
        return {}

    if regime_switch and fund_region_map is not None and vol_cache is not None:
        _reg = get_regime_estimates(
            funds=funds, hist_cols=hist_cols, returns_df=returns_clean,
            as_of_date=as_of_date, fund_region_map=fund_region_map,
            vol_cache=vol_cache, rebal_freq=REBAL_FREQUENCY, need_matrix=True)
        R = _reg["R_hat"]
    else:
        R = np.nan_to_num(ret.values, nan=0.0)   # (n, T)
    T = R.shape[1]

    if soft_locked is None: soft_locked = []
    if liq_fracs   is None: liq_fracs   = {}

    bundle = build_constraints(
        funds           = funds,
        as_of_date      = as_of_date,
        current_weights = current_weights,
        current_aum     = current_aum,
        hard_locked     = hard_locked,
        liq_fracs       = liq_fracs,
        profile_df      = profile_df)

    bounds      = bundle["bounds"]
    constraints = bundle["sum_constraint_slsqp"]
    lb_arr      = bundle["lb_array"]
    ub_arr      = bundle["ub_array"]

    eff_tail = alpha * T
    if eff_tail < 5:
        _warnings.warn(
            f"Min-CVaR: effective tail alpha*T ≈ {eff_tail:.1f} (< 5 observations) "
            f"with alpha={alpha} over a {T}-month window. The Rockafellar–Uryasev "
            f"LP still solves to optimality, but the CVaR estimate rests on very "
            f"few tail months — note this as a limitation.",
            RuntimeWarning)

    n_var = n + 1 + T
    c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1.0 / (alpha * T))])

    # Inequality:  -R[:,t]·w - z - u_t <= 0   for every month t  (T rows)
    A_ub = np.zeros((T, n_var))
    A_ub[:, :n]      = -R.T            # -R[:,t]·w
    A_ub[:, n]       = -1.0            # -z
    A_ub[:, n + 1:]  = -np.eye(T)      # -u_t
    b_ub = np.zeros(T)

    # Equality:  Σ w = 1
    A_eq = np.zeros((1, n_var))
    A_eq[0, :n] = 1.0
    b_eq = np.array([1.0])

    lp_bounds = (
        [(float(lb_arr[i]), float(ub_arr[i])) for i in range(n)] + [(None, None)] + [(0.0, None)] * T)

    lp = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                 bounds=lp_bounds, method="highs")

    if not lp.success:
        print(f"  ⚠  Min-CVaR LP did not solve on {as_of_date.date()} "
              f"({lp.message.strip()}) — falling back to equal weight.")
        pinned_sum = 0.0
        w_out = {}
        for i, f in enumerate(funds):
            if f in hard_locked:
                w_out[f] = bundle["old_w_array"][i]
                pinned_sum += bundle["old_w_array"][i]
        free_funds = [f for f in funds if f not in hard_locked]
        if free_funds:
            eq = (1.0 - pinned_sum) / len(free_funds)
            for f in free_funds:
                idx = funds.index(f)
                w_out[f] = max(eq, lb_arr[idx])
            total_out = sum(w_out.values())
            if total_out > 0:
                w_out = {f: v / total_out for f, v in w_out.items()}
        return w_out

    weights_arr = np.array(lp.x[:n], dtype=float)
    weights_arr = np.clip(weights_arr, 0.0, None)         # kill tiny negatives
    weights_arr = np.where(weights_arr > 1e-4, weights_arr, 0.0)
    total = weights_arr.sum()
    if total > 0:
        weights_arr = weights_arr / total

    weights = enforce_minimum_investment_weights(
        weights         = weights_arr,
        funds           = funds,
        current_weights = current_weights,
        current_aum     = current_aum,
        bounds          = bounds,
        profile_df      = profile_df)
    return weights

def _port_monthly_returns(w_arr, ret_matrix):
    """
    w_arr      : (n,) weight vector
    ret_matrix : (n, T) numpy array of monthly returns (NaN → 0 for calculation)
    Returns    : (T,) array of portfolio monthly returns.
    """
    r = np.nan_to_num(ret_matrix, nan=0.0)   
    return r.T @ w_arr                        

def _sharpe_from_returns(port_rets, rf=RISK_FREE_RATE):
    ann_r = port_rets.mean() * 12
    ann_v = port_rets.std()  * np.sqrt(12)
    if ann_v < 1e-12:
        return 0.0
    return (ann_r - rf) / ann_v

def _max_drawdown(port_rets):
    """Maximum drawdown (positive number, e.g. 0.15 = 15%)."""
    cum = np.cumprod(1.0 + port_rets)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / np.where(peak > 0, peak, 1.0)
    return float(-dd.min())           # positive value

def _cvar(port_rets, alpha=CVAR_ALPHA):
    """
    Historical CVaR at confidence level (1-alpha).
    Returns a positive number (loss magnitude).
    alpha=0.05 → 95% CVaR.
    """
    sorted_r = np.sort(port_rets)
    cutoff   = int(np.floor(alpha * len(sorted_r)))
    cutoff   = max(cutoff, 1)
    tail     = sorted_r[:cutoff]
    return float(-tail.mean())        

def _qual_score(w_arr, funds, qual_df):
    """
    Weighted average qualitative score of the portfolio.
    qual_df must have a "Total Score" column indexed by fund name.
    Lower = better (investor-friendly), so we MINIMISE this.
    """
    scores = np.array([
        float(qual_df.loc[f, "Total Score"])
        if (f in qual_df.index and pd.notna(qual_df.loc[f, "Total Score"]))
        else 3.0          # neutral fallback if score missing
        for f in funds])
    return float(w_arr @ scores)

# ─────────────────────────────────────────────────────────────────────────
# pymoo Problem wrapper
# ─────────────────────────────────────────────────────────────────────────

class NSGAPortfolioProblem(Problem):
    """
    4-objective portfolio problem for pymoo / NSGA-III.

    All objectives are stated as MINIMISATION (pymoo convention):
      f1 = -Expected Return   (maximise expected return  → minimise negative)
      f2 =  Variance          (minimise variance directly)
      f3 = -Skewness          (maximise skewness → minimise negative skewness)
      f4 =  Kurtosis          (minimise kurtosis — lower = thinner tails)
    Constraints (pymoo calls them g; feasible when g <= 0):
      g1 = sum(w) - 1 - eps   (sum ≤ 1 + eps, combined with g2 forces sum=1)
      g2 = 1 - eps - sum(w)   (sum ≥ 1 - eps)
    """
    def __init__(
        self,
        funds,
        ret_matrix,     # (n, T) numpy array, NaN-safe
        lb_array,       # (n,) lower bounds from build_constraints()
        ub_array,       # (n,) upper bounds from build_constraints()
        old_w_array,    # (n,) current weights (for soft-lock drag)
        penalty_rates,  # (n,) soft-lock penalty rates
        soft_free_w,    # (n,) free (un-locked) portion per fund
        qual_df,        # DataFrame with "Total Score" column
        rf=RISK_FREE_RATE,
        cvar_alpha=CVAR_ALPHA):
        n = len(funds)
        super().__init__(
            n_var=n,
            n_obj=4,
            n_ieq_constr=2,
            xl=lb_array.astype(float),
            xu=ub_array.astype(float))
        self.funds        = funds
        self.ret_matrix   = ret_matrix
        self.old_w_array  = old_w_array
        self.penalty_rates = penalty_rates
        self.soft_free_w  = soft_free_w
        self.qual_df      = qual_df
        self.rf           = rf
        self.alpha        = cvar_alpha

    def _evaluate(self, X, out, *args, **kwargs):
        """
        X : (pop_size, n_var) — each row is one candidate weight vector.
        Fully vectorised: no Python loop over individuals.

        Objectives (all minimisation):
          f1 = -Expected Return   (annualised, net of soft-lock penalty drag)
          f2 =  Variance          (annualised portfolio variance)
          f3 = -Skewness          (monthly portfolio return skewness)
          f4 =  Kurtosis          (excess kurtosis of monthly portfolio returns)
        """
        pop_size = X.shape[0]
        total_reductions  = np.maximum(self.old_w_array[None, :] - X, 0.0)   # (pop, n)
        free_reductions   = np.minimum(total_reductions, self.soft_free_w[None, :])
        locked_reductions = total_reductions - free_reductions
        penalty_drag      = locked_reductions @ self.penalty_rates             # (pop,)

        # ── Portfolio monthly returns — (pop, T) ─────────────────────────────
        R = np.nan_to_num(self.ret_matrix, nan=0.0)   
        port_rets = X @ R                             

        # ── f1: Negative Expected Return (annualised, net of penalty drag) ───
        ann_r = port_rets.mean(axis=1) * 12 - penalty_drag   
        neg_exp_return = -ann_r                                

        # ── f2: Variance (annualised) ─────────────────────────────────────────
        ann_variance = port_rets.var(axis=1, ddof=1) * 12     

        # ── f3: Negative Skewness ─────────────────────────────────────────────
        # skewness = E[(r - mu)^3] / sigma^3  
        mu       = port_rets.mean(axis=1, keepdims=True)       
        sigma    = port_rets.std(axis=1, ddof=1, keepdims=True) 
        demeaned = port_rets - mu                                
        skew = np.where(
            sigma.squeeze() > 1e-12,
            (demeaned ** 3).mean(axis=1) / (sigma.squeeze() ** 3),
            0.0)                                                       
        neg_skew = -skew                                        
        # ── f4: Excess Kurtosis ───────────────────────────────────────────────
        # excess kurtosis = E[(r - mu)^4] / sigma^4 - 3
        kurt = np.where(
            sigma.squeeze() > 1e-12,
            (demeaned ** 4).mean(axis=1) / (sigma.squeeze() ** 4) - 3.0,
            0.0)                                                      

        # ── Constraints ──────────────────────────────────────────────────────
        s = X.sum(axis=1)                                           

        out["F"] = np.column_stack([neg_exp_return,   # f1: -E[r]       (minimise)
                                    ann_variance,      # f2: Variance    (minimise)
                                    neg_skew,          # f3: -Skewness   (minimise)
                                    kurt])             # f4: Ex-Kurtosis (minimise)
        out["G"] = np.column_stack([
            s - 1.0 - 1e-4,   
            1.0 - 1e-4 - s])                                                             

# ─────────────────────────────────────────────────────────────────────────
# NSGA-III CONFIG  
# ─────────────────────────────────────────────────────────────────────────

NSGA3_POP_SIZE   = 300  # population per generation — must be ≥ n_ref_dirs.
                          # With 4 objectives and N_DIV=10: C(13,3)=286 ref dirs,
                          # pymoo rounds up pop_size automatically, so 300 is safe.
NSGA3_N_GEN      = 150    # number of generations
NSGA3_N_DIV      = 10     # reference-direction divisions (controls front density)
                          # 4 objectives, 10 divs → C(13,3)=286 ref dirs
NSGA3_SELECTION  = "knee"  # Options: "best_return" | "best_variance" | "best_skewness" | "best_kurtosis" | "knee"
# NSGA-III remains evolutionary, but its population and operators are seeded date-by-date.

def nsga3_weights(
    eligible_funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    soft_locked    = None,
    liq_fracs      = None,
    profile_df     = None,
    rf             = RISK_FREE_RATE,
    window         = ROLLING_WINDOW,
    qual_df        = None,
    selection      = "best_return",
    regime_switch  = False,
    fund_region_map = None,
    vol_cache       = None):
    """
    NSGA-III multi-objective portfolio optimiser.

    Objectives: maximise expected return, minimise variance,
                maximise skewness, minimise (excess) kurtosis.
    Respects ALL constraints from build_constraints() — lock-up floors,
    liquidity windows, soft-lock penalty drag — identical to max_sharpe_weights().
    regime_switch=True → ret_matrix is regime-weighted (forward-regime-conditioned).
    Parameters
    ----------
    selection : str
        Which Pareto-optimal portfolio to return as the single executed portfolio.
        "best_return"   → highest expected return  (f1 minimised, so lowest -E[r])
        "best_variance" → lowest variance
        "best_skewness" → highest skewness          (f3 minimised, so lowest -Skew)
        "best_kurtosis" → lowest excess kurtosis
        "knee"          → knee-point of the Pareto front (balanced trade-off)
    Returns
    -------
    dict  {fund: weight}  — same format as max_sharpe_weights()
    Also prints a summary of the full Pareto front.
    """
    if profile_df is None:
        profile_df = fund_profile
    if qual_df    is None:
        qual_df    = qual_scored      
    if soft_locked is None:
        soft_locked = []
    if liq_fracs   is None:
        liq_fracs   = {}
    as_of_date = pd.Timestamp(as_of_date)
    # ── Historical returns window (no look-ahead) ─────────────────────
    hist_cols = returns_clean.columns[returns_clean.columns < as_of_date]
    if len(hist_cols) > window:
        hist_cols = hist_cols[-window:]

    ret_df = returns_clean.loc[eligible_funds, hist_cols].copy()
    ret_df = ret_df.dropna(axis=0, how="all")

    funds = ret_df.index.tolist()
    n     = len(funds)

    if n == 0:
        return {}

    if regime_switch and fund_region_map is not None and vol_cache is not None:
        _reg = get_regime_estimates(
            funds=funds, hist_cols=hist_cols, returns_df=returns_clean,
            as_of_date=as_of_date, fund_region_map=fund_region_map,
            vol_cache=vol_cache, rebal_freq=REBAL_FREQUENCY, need_matrix=True)
        ret_matrix = _reg["R_hat"]
    else:
        ret_matrix = ret_df.values.astype(float)   # (n, T)

    # ── Constraints (identical to max_sharpe_weights) ─────────────────
    bundle = build_constraints(
        funds           = funds,
        as_of_date      = as_of_date,
        current_weights = current_weights,
        current_aum     = current_aum,
        hard_locked     = hard_locked,
        liq_fracs       = liq_fracs,
        profile_df      = profile_df)

    lb_array      = bundle["lb_array"]
    ub_array      = bundle["ub_array"]
    old_w_arr     = bundle["old_w_array"]
    penalty_rates = bundle["soft_penalty_rates"]
    free_w_arr    = bundle["soft_free_w"]

    # ── Warm-start the initial population around the feasible warm-start ─
    w0 = warm_start(bundle)                         # feasible starting point

    # ── Build the pymoo problem ────────────────────────────────────────
    problem = NSGAPortfolioProblem(
        funds         = funds,
        ret_matrix    = ret_matrix,
        lb_array      = lb_array,
        ub_array      = ub_array,
        old_w_array   = old_w_arr,
        penalty_rates = penalty_rates,
        soft_free_w   = free_w_arr,
        qual_df       = qual_df,
        rf            = rf)

    ref_dirs = get_reference_directions(
        "das-dennis", 4, n_partitions=NSGA3_N_DIV)

    _date_seed = int(as_of_date.value // 10**9) & 0xFFFFFFFF
    _n3_seed   = (_date_seed + 0xABCD1234) & 0xFFFFFFFF
    rng        = np.random.default_rng(seed=_n3_seed)
    pop_matrix = np.tile(w0, (NSGA3_POP_SIZE, 1))

    for k in range(1, NSGA3_POP_SIZE):
        noise = rng.normal(0.0, 0.05, size=n)
        cand  = np.clip(pop_matrix[k] + noise, lb_array, ub_array)
        s     = cand.sum()
        if s > 1e-12:
            cand = cand / s                     
        cand  = np.clip(cand, lb_array, ub_array)
        pop_matrix[k] = cand
    sampling_pop = Population.new("X", pop_matrix)

    _saved_rng_state = np.random.get_state()
    np.random.seed(_n3_seed)                                       
    try:
        algorithm = NSGA3(
            pop_size = NSGA3_POP_SIZE,
            ref_dirs = ref_dirs,
            sampling = sampling_pop)

        termination = get_termination("n_gen", NSGA3_N_GEN)

        res = pymoo_minimize(
            problem,
            algorithm,
            termination,
            seed        = _n3_seed,
            verbose     = False)
    finally:
        np.random.set_state(_saved_rng_state)   

    if res.X is None or len(res.X) == 0:
        print(f"  ⚠  NSGA-III: no Pareto solutions found at {as_of_date.date()} "
              f"— falling back to equal weight.")
        ew = 1.0 / n
        return {f: ew for f in funds}

    pareto_X = res.X       
    pareto_F = res.F       

    # ── Print Pareto front summary ─────────────────────────────────────
    n_pareto = len(pareto_X)
    print(f"\n  [NSGA-III] {n_pareto} Pareto-optimal portfolios found "
          f"at {as_of_date.date()}")
    print(f"  {'E[r]%':>8}  {'Variance':>10}  {'Skewness':>10}  {'Ex-Kurt':>10}")
    for k in range(min(n_pareto, 10)):          # print up to 10
        f1, f2, f3, f4 = pareto_F[k]
        print(f"  {-f1*100:>8.2f}  {f2:>10.5f}  {-f3:>10.3f}  {f4:>10.3f}")
    if n_pareto > 10:
        print(f"  ... ({n_pareto - 10} more not shown)")

    if selection == "best_return" or selection == "best_sharpe":
        idx = int(np.argmin(pareto_F[:, 0]))       

    elif selection == "best_variance" or selection == "best_drawdown":
        # "best_drawdown" kept as alias
        idx = int(np.argmin(pareto_F[:, 1]))        

    elif selection == "best_skewness" or selection == "best_cvar":
        # "best_cvar" kept as alias
        idx = int(np.argmin(pareto_F[:, 2]))        

    elif selection == "best_kurtosis" or selection == "best_qual":
        # "best_qual" kept as alias
        idx = int(np.argmin(pareto_F[:, 3]))        

    elif selection == "knee":
        # Normalise objectives to [0,1] then pick min-distance from utopia point (0,0,0,0)
        F_norm = pareto_F - pareto_F.min(axis=0)
        rng_F  = pareto_F.max(axis=0) - pareto_F.min(axis=0)
        rng_F  = np.where(rng_F < 1e-12, 1.0, rng_F)
        F_norm = F_norm / rng_F
        dists  = np.linalg.norm(F_norm, axis=1)
        idx    = int(np.argmin(dists))

    else:
        raise ValueError(f"Unknown selection='{selection}'. "
                         "Choose: 'best_return', 'best_variance', 'best_skewness', "
                         "'best_kurtosis', 'knee'.")

    chosen_w = pareto_X[idx]
    # Renormalise to exactly 1.0 — the 1e-4 feasibility tolerance means
    _s = chosen_w.sum()
    if _s > 1e-12:
        chosen_w = chosen_w / _s
    f1, f2, f3, f4 = pareto_F[idx]
    print(f"\n  [NSGA-III selected — {selection}]"
          f"  E[r]={-f1*100:.2f}%  Variance={f2:.5f}  "
          f"Skewness={-f3:.3f}  Ex-Kurtosis={f4:.3f}")

    # ── Clean tiny weights + renormalise ──────────────────────────────
    chosen_w = np.where(chosen_w > 1e-4, chosen_w, 0.0)
    total    = chosen_w.sum()
    if total > 0:
        chosen_w = chosen_w / total

    # ── Enforce minimum investment 
    weights = enforce_minimum_investment_weights(
        weights         = chosen_w,
        funds           = funds,
        current_weights = current_weights,
        current_aum     = current_aum,
        bounds          = bundle["bounds"],
        profile_df      = profile_df)

    return weights

# ════════════════════════════════════════════════════════════════════════
# SIMULATION LOOP
# ═════════════════════════════════════════════════════════════════════════
reset_global_state()

rebal_schedule = build_rebal_schedule(REBAL_FREQUENCY, ROLLING_WINDOW)

all_months = returns_clean.columns.sort_values()

_first_rebal      = rebal_schedule[0]
_target_deploy    = first_date + pd.offsets.MonthEnd(ROLLING_WINDOW)
# Snap to the closest available month in the data that is <= first rebal date
_candidates       = all_months[(all_months >= _target_deploy) & (all_months < _first_rebal)]
DEPLOY_DATE       = _candidates[0] if len(_candidates) > 0 else _target_deploy

# We invest at the BEGINNING of Jan 2002, so Jan's return belongs to us.
# The growth loop uses (all_months > prev_rebal), so to include Jan we set
# prev_rebal one month before DEPLOY_DATE.
_DEPLOY_PREV      = DEPLOY_DATE - pd.offsets.MonthEnd(1)

print(f"\n{'='*60}")
print(f"SIMULATION START")
print(f"  Rebal freq     : {REBAL_FREQUENCY}")
print(f"  Rolling window : {ROLLING_WINDOW} months")
print(f"  Risk-free rate : {RISK_FREE_RATE*100:.1f}%")
print(f"  Data start     : {first_date.date()}")
print(f"  Deployment date: {DEPLOY_DATE.date()}  <- initial investment (optimizer per strategy)")
print(f"  First rebal    : {_first_rebal.date()}  <- first optimizer rebalance")
print(f"  Rebal dates    : {len(rebal_schedule)} "
      f"({rebal_schedule[0].date()} -> {rebal_schedule[-1].date()})")
print(f"{'='*60}")


def _initial_deploy(deploy_date, total_capital, reg_lockup, reg_exit, reg_entry,
                    optimizer="max_sharpe", label=""):
    """
    Deploy total_capital at deploy_date using the chosen optimizer.

    optimizer : "max_sharpe"   → Max-Sharpe SLSQP (used by Max-Sharpe strategy)
                "nsga3"        → NSGA-III multi-objective (used by NSGA-III strategy)
                "equal_weight" → plain equal-weight (used by EW benchmark only)

    Subscription notice / liquidity windows are intentionally SKIPPED:
    this is a fresh first investment with no prior portfolio and no pending
    notices — every fund that passes fundamental eligibility is freely
    subscribable on day 1.

    All other constraints ARE applied: track record, active-fund filter,
    minimum investment size, hard/soft lock-up registration.

    Lock-up tranches ARE registered via execute_rebalance → register_entry,
    so subsequent rebalances correctly enforce hard/soft lock floors.

    Returns (weights_dict, net_aum, values_dict).
    """
    global lockup_registry, pending_exit_registry, pending_entry_registry
    _outer_lockup = lockup_registry
    _outer_exit   = pending_exit_registry
    _outer_entry  = pending_entry_registry

    # Point the globals at the strategy-specific registries for this deployment.
    lockup_registry        = reg_lockup
    pending_exit_registry  = reg_exit
    pending_entry_registry = reg_entry

    # ── Eligibility: fundamental filters only, NO liquidity-window check ────
    c1 = filter_track_record(returns_clean, deploy_date, MIN_TRACK_RECORD)

    deploy_ym    = (deploy_date.year, deploy_date.month)
    active_funds = last_real_date[
        last_real_date.apply(
            lambda ts: (ts.year, ts.month) if pd.notna(ts) else (0, 0)) >= deploy_ym].index
    c1 = c1.intersection(active_funds)

    if MIN_INVEST_THRESHOLD:
        c2         = filter_min_investment(fund_profile.loc[c1], total_capital)
        eligible_d = c1.intersection(c2)
    else:
        eligible_d = c1

    print(f"\n  [{label}] Initial deployment on {deploy_date.date()} "
          f"using {optimizer.replace('_', '-')} optimizer")
    print(f"    Funds passing track-record + active + min-invest : {len(eligible_d)}")
    print(f"    (Subscription notice / liquidity windows skipped for day-1 investment)")

    init_values = {}

    if len(eligible_d) == 0:
        print(f"    No eligible funds — capital stays in cash.")
        init_weights = {}
        init_aum     = total_capital
    else:
        # liq_fracs all (1.0, 1.0) — no subscription restrictions on day 1
        open_fracs = {f: (1.0, 1.0) for f in eligible_d}

        if optimizer == "equal_weight":
            ew       = 1.0 / len(eligible_d)
            target_w = {f: ew for f in eligible_d}

        elif optimizer == "max_sharpe":
            # No hard-locks, no soft-locks, no liquidity fractions at t=0
            target_w = max_sharpe_weights(
                eligible_funds  = eligible_d,
                as_of_date      = deploy_date,
                current_weights = {},
                current_aum     = total_capital,
                hard_locked     = [],
                soft_locked     = [],
                liq_fracs       = open_fracs)
            if not target_w:
                raise RuntimeError(
                    f"[{label}] Max-Sharpe optimizer returned empty weights on "
                    f"{deploy_date.date()} and no fallback is permitted for the "
                    f"initial deployment.  Check data quality / eligible universe.")

        elif optimizer == "nsga3":
            target_w = nsga3_weights(
                eligible_funds  = eligible_d,
                as_of_date      = deploy_date,
                current_weights = {},
                current_aum     = total_capital,
                hard_locked     = [],
                soft_locked     = [],
                liq_fracs       = open_fracs,
                selection       = NSGA3_SELECTION)
            if not target_w:
                raise RuntimeError(
                    f"[{label}] NSGA-III optimizer returned empty weights on "
                    f"{deploy_date.date()} and no fallback is permitted for the "
                    f"initial deployment.  Check data quality / eligible universe.")

        elif optimizer == "min_variance":
            target_w = min_variance_weights(
                eligible_funds  = eligible_d,
                as_of_date      = deploy_date,
                current_weights = {},
                current_aum     = total_capital,
                hard_locked     = [],
                soft_locked     = [],
                liq_fracs       = open_fracs)
            if not target_w:
                raise RuntimeError(
                    f"[{label}] Min-Variance optimizer returned empty weights on "
                    f"{deploy_date.date()} and no fallback is permitted for the "
                    f"initial deployment.  Check data quality / eligible universe.")

        elif optimizer == "min_cvar":
            target_w = min_cvar_weights(
                eligible_funds  = eligible_d,
                as_of_date      = deploy_date,
                current_weights = {},
                current_aum     = total_capital,
                hard_locked     = [],
                soft_locked     = [],
                liq_fracs       = open_fracs)
            if not target_w:
                raise RuntimeError(
                    f"[{label}] Min-CVaR optimizer returned empty weights on "
                    f"{deploy_date.date()} and no fallback is permitted for the "
                    f"initial deployment.  Check data quality / eligible universe.")

        else:
            raise ValueError(f"Unknown optimizer '{optimizer}'. "
                             "Choose: 'max_sharpe', 'nsga3', 'min_variance', "
                             "'min_cvar', 'equal_weight'.")

        _, _, net_aum_d, executed_w = execute_rebalance(
            new_weights     = target_w,
            old_weights     = {},
            portfolio_value = total_capital,
            as_of_date      = deploy_date,
            liq_fracs       = open_fracs)
        init_weights = {f: w for f, w in executed_w.items() if w > 1e-6}
        init_aum     = net_aum_d
        print(f"    Deployed ${total_capital:,.0f} across {len(init_weights)} funds. "
              f"Net AUM: ${init_aum:,.0f}")

    init_values[deploy_date] = init_aum
    lockup_registry        = _outer_lockup
    pending_exit_registry  = _outer_exit
    pending_entry_registry = _outer_entry
    return init_weights, init_aum, init_values

# ── Deploy Max-Sharpe capital ─────────────────────────────────────────────
current_weights, current_aum, portfolio_values = _initial_deploy(
    DEPLOY_DATE, TOTAL_CAPITAL,
    lockup_registry, pending_exit_registry, pending_entry_registry,
    optimizer="max_sharpe", label="Max-Sharpe")
portfolio_weights_log = []

for i, rebal_date in enumerate(rebal_schedule):

    if i == 0:
        prev_rebal   = _DEPLOY_PREV
    else:
        prev_rebal   = rebal_schedule[i - 1]

    inter_months = all_months[
        (all_months > prev_rebal) & (all_months <= rebal_date)]
    growth_aum = current_aum
    for month in inter_months:
        if not current_weights:
            break
        month_ret = 0.0
        liquidated_this_month = []

        for fund, w in list(current_weights.items()):
            if is_liquidation_month(fund, month):
                r = 0.0
                liquidated_this_month.append(fund)
            else:
                r = returns_clean.at[fund, month] \
                    if (fund in returns_clean.index and month in returns_clean.columns) \
                    else np.nan
                if pd.isna(r):
                    print(f"  ⚠  Mid-period NaN: '{fund}' held at w={w:.4f} "
                          f"returned NaN on {month.date()} — contribution set to 0.0.")
                    r = 0.0
            month_ret += w * r

        growth_aum *= (1.0 + month_ret)
        portfolio_values[month] = growth_aum

        if liquidated_this_month:
            for fund in liquidated_this_month:
                current_weights.pop(fund, None)
                cleanup_liquidated_fund(fund)
            print(f"  [Liquidation processed at month-end {month.date()}] "
                  f"{len(liquidated_this_month)} fund(s) removed from holdings: {liquidated_this_month}")

    for fund in list(lockup_registry.keys()):
        grow_tranche_usd(fund, from_date=prev_rebal, to_date=rebal_date)

    # ── Build eligible universe ──────────────────────────────────
    eligible, _, universe_info = get_investable_universe(
        as_of_date      = rebal_date,
        current_weights = current_weights,
        current_aum     = growth_aum,
        rebal_freq      = REBAL_FREQUENCY)

    if len(eligible) == 0:
        print(f"  ⚠  No eligible funds at {rebal_date.date()} — skipping rebalance.")
        portfolio_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    desired_weights = max_sharpe_weights(
        eligible_funds  = eligible,
        as_of_date      = rebal_date,
        current_weights = current_weights,
        current_aum     = growth_aum,
        hard_locked     = [],                        
        soft_locked     = [],
        liq_fracs       = {f: (1.0, 1.0) for f in eligible},
        regime_switch   = REGIME_SWITCH,
        fund_region_map = fund_region_map,
        vol_cache       = vol_cache)
    submit_pending_liquidity_requests(
        desired_weights = desired_weights,
        current_weights = current_weights,
        as_of_date      = rebal_date,
        rebal_freq      = REBAL_FREQUENCY)

    # Rebuild liquidity after any newly submitted notices.
    eligible, _, universe_info = get_investable_universe(
        as_of_date      = rebal_date,
        current_weights = current_weights,
        current_aum     = growth_aum,
        rebal_freq      = REBAL_FREQUENCY)
    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    # ── Step 4b: optimise with real executable constraints ───────────────
    new_weights = max_sharpe_weights(
        eligible_funds  = eligible,
        as_of_date      = rebal_date,
        current_weights = current_weights,
        current_aum     = growth_aum,
        hard_locked     = hard_locked,
        soft_locked     = soft_locked,
        liq_fracs       = liq_fracs,
        regime_switch   = REGIME_SWITCH,
        fund_region_map = fund_region_map,
        vol_cache       = vol_cache)

    # ── Step 5: execute rebalance ─────────────────────────────────────────
    trade_log, penalties, net_aum, executed_weights = execute_rebalance(
        new_weights     = new_weights,
        old_weights     = current_weights,
        portfolio_value = growth_aum,
        as_of_date      = rebal_date,
        liq_fracs       = liq_fracs)
    actual_sum_w = sum(executed_weights.values())
    print(f" {rebal_date.date()} actual sum(weights) = {actual_sum_w:.12f}")

    if not np.isclose(actual_sum_w, 1.0, atol=1e-8):
        print(f"  ⚠ WARNING: actual weights do NOT sum to 1 on {rebal_date.date()}")
    clear_consumed_liquidity_requests(
        old_weights      = current_weights,
        executed_weights = executed_weights,
        as_of_date       = rebal_date)

    portfolio_values[rebal_date] = net_aum
    current_weights = {f: w for f, w in executed_weights.items() if w > 1e-6}
    current_aum     = net_aum

    print(f"  [Invested after rebalance] {len(current_weights)} fund(s)")

    portfolio_weights_log.append({
        "date"    : rebal_date,
        "weights" : current_weights.copy(),
        "n_funds" : len(current_weights),
        "aum"     : net_aum})

# ── Fill remaining months after last rebalance ───────────────────────────
last_rebal = rebal_schedule[-1]
trailing   = all_months[all_months > last_rebal]
trail_aum  = current_aum
for month in trailing:
    if not current_weights:
        portfolio_values[month] = trail_aum
        continue

    month_ret = 0.0
    liquidated_this_month = []

    for fund, w in list(current_weights.items()):
        if is_liquidation_month(fund, month):
            r = 0.0
            liquidated_this_month.append(fund)
        else:
            r = returns_clean.at[fund, month]                 if (fund in returns_clean.index and month in returns_clean.columns)                 else np.nan
            if pd.isna(r):
                r = 0.0
        month_ret += w * r

    trail_aum *= (1.0 + month_ret)
    portfolio_values[month] = trail_aum

    if liquidated_this_month:
        for fund in liquidated_this_month:
            current_weights.pop(fund, None)
            cleanup_liquidated_fund(fund)
        print(f"  [Liquidation processed at month-end {month.date()}] "
              f"{len(liquidated_this_month)} fund(s) removed from holdings: {liquidated_this_month}")

# ── Build monthly portfolio return series ────────────────────────────────
port_values = pd.Series(portfolio_values).sort_index()
port_values = pd.concat([pd.Series({DEPLOY_DATE: TOTAL_CAPITAL}), port_values])
port_values = port_values[~port_values.index.duplicated(keep="last")].sort_index()
port_returns = port_values.pct_change().dropna()

print(f"\n{'═'*60}")
print(f"SIMULATION COMPLETE")
print(f"  Months simulated : {len(port_returns)}")
print(f"  Final AUM        : ${port_values.iloc[-1]:,.0f}")
total_ret = (port_values.iloc[-1] / TOTAL_CAPITAL - 1) * 100
print(f"  Total return     : {total_ret:.1f}%")
print(f"{'═'*60}")

# ═════════════════════════════════════════════════════════════════════════
# CONSTRAINED EQUAL-WEIGHT BENCHMARK
# Applies the SAME investability rules as the max-Sharpe portfolio:
#   · track record
#   · active/liquidated handling
#   · minimum investment
#   · liquidity windows + pending notices
#   · hard lock / soft lock
#   · execution penalties
# This is a true apples-to-apples benchmark.
# ═════════════════════════════════════════════════════════════════════════

def equal_weight_target(
    eligible_funds,
    as_of_date,
    current_weights,
    current_aum,
    hard_locked,
    liq_fracs=None,
    profile_df=None):
    """
    Build a feasible equal-weight target over the currently eligible funds,
    respecting the same bounds used by the optimizer.
    """
    if profile_df is None:
        profile_df = fund_profile
    if liq_fracs is None:
        liq_fracs = {}

    funds = list(eligible_funds)
    n = len(funds)
    if n == 0:
        return {}

    bundle = build_constraints(
        funds=funds,
        as_of_date=as_of_date,
        current_weights=current_weights,
        current_aum=current_aum,
        hard_locked=hard_locked,
        liq_fracs=liq_fracs,
        profile_df=profile_df)

    lb = np.array(bundle["lb_array"], dtype=float)
    ub = np.array(bundle["ub_array"], dtype=float)
    bounds = bundle["bounds"]

    # Start from naive equal weight and project to bounded simplex.
    w = np.full(n, 1.0 / n, dtype=float)
    w = np.clip(w, lb, ub)

    for _ in range(max(10, 5 * n)):
        gap = 1.0 - w.sum()
        if abs(gap) <= 1e-12:
            break

        if gap > 0:
            free = np.where((ub - w) > 1e-12)[0]
            if len(free) == 0:
                break
            caps = ub[free] - w[free]
            add = min(gap, caps.sum())
            if add <= 1e-12:
                break
            shares = np.ones(len(free)) / len(free)
            w[free] += add * shares
        else:
            free = np.where((w - lb) > 1e-12)[0]
            if len(free) == 0:
                break
            caps = w[free] - lb[free]
            remove = min(-gap, caps.sum())
            if remove <= 1e-12:
                break
            shares = np.ones(len(free)) / len(free)
            w[free] -= remove * shares

        w = np.minimum(np.maximum(w, lb), ub)

    residual = 1.0 - w.sum()
    if abs(residual) > 1e-10:
        if residual > 0:
            free = np.where((ub - w) > 1e-12)[0]
            if len(free):
                idx = free[np.argmax(ub[free] - w[free])]
                w[idx] += min(residual, ub[idx] - w[idx])
        else:
            free = np.where((w - lb) > 1e-12)[0]
            if len(free):
                idx = free[np.argmax(w[free] - lb[free])]
                w[idx] -= min(-residual, w[idx] - lb[idx])

    w = np.minimum(np.maximum(w, lb), ub)

    weights = enforce_minimum_investment_weights(
        weights=w,
        funds=funds,
        current_weights=current_weights,
        current_aum=current_aum,
        bounds=bounds,
        profile_df=profile_df)
    return weights
# Isolate benchmark state from the main strategy state.
main_current_weights_backup = current_weights.copy()
main_current_aum_backup = current_aum
main_lockup_registry_backup = {k: [dict(x) for x in v] for k, v in lockup_registry.items()}
main_pending_exit_backup = {k: dict(v) for k, v in pending_exit_registry.items()}
main_pending_entry_backup = {k: dict(v) for k, v in pending_entry_registry.items()}

# Fresh registries for EW benchmark
ew_lockup_reg = {}
ew_exit_reg   = {}
ew_entry_reg  = {}
current_weights, current_aum, ew_values = _initial_deploy(
    DEPLOY_DATE, TOTAL_CAPITAL,
    ew_lockup_reg, ew_exit_reg, ew_entry_reg,
    optimizer="equal_weight", label="Equal-Weight")

lockup_registry        = ew_lockup_reg
pending_exit_registry  = ew_exit_reg
pending_entry_registry = ew_entry_reg

ew_weights_log = []

for i, rebal_date in enumerate(rebal_schedule):

    if i == 0:
        prev_rebal = _DEPLOY_PREV
    else:
        prev_rebal = rebal_schedule[i - 1]

    inter_months = all_months[
        (all_months > prev_rebal) & (all_months <= rebal_date)]
    growth_aum = current_aum

    for month in inter_months:
        if not current_weights:
            break

        month_ret = 0.0
        liquidated_this_month = []

        for fund, w in list(current_weights.items()):
            if is_liquidation_month(fund, month):
                r = 0.0
                liquidated_this_month.append(fund)
            else:
                r = returns_clean.at[fund, month] \
                    if (fund in returns_clean.index and month in returns_clean.columns) \
                    else np.nan
                if pd.isna(r):
                    r = 0.0
            month_ret += w * r
        growth_aum *= (1.0 + month_ret)
        ew_values[month] = growth_aum

        if liquidated_this_month:
            for fund in liquidated_this_month:
                current_weights.pop(fund, None)
                cleanup_liquidated_fund(fund)

    for fund in list(lockup_registry.keys()):
        grow_tranche_usd(fund, from_date=prev_rebal, to_date=rebal_date)

    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date,
        current_weights=current_weights,
        current_aum=growth_aum,
        rebal_freq=REBAL_FREQUENCY)

    if len(eligible) == 0:
        ew_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    liq_fracs = universe_info.get("liq_fracs", {})

    desired_eq = {f: 1.0 / len(eligible) for f in eligible}
    submit_pending_liquidity_requests(
        desired_weights=desired_eq,
        current_weights=current_weights,
        as_of_date=rebal_date,
        rebal_freq=REBAL_FREQUENCY)

    # Refresh universe after new notices are submitted.
    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date,
        current_weights=current_weights,
        current_aum=growth_aum,
        rebal_freq=REBAL_FREQUENCY)

    if len(eligible) == 0:
        ew_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    liq_fracs = universe_info.get("liq_fracs", {})

    # Step 4b: executable equal-weight target under the same constraints.
    new_weights = equal_weight_target(
        eligible_funds=eligible,
        as_of_date=rebal_date,
        current_weights=current_weights,
        current_aum=growth_aum,
        hard_locked=hard_locked,
        liq_fracs=liq_fracs,
        profile_df=fund_profile)

    trade_log, penalties, net_aum, executed_weights = execute_rebalance(
        new_weights=new_weights,
        old_weights=current_weights,
        portfolio_value=growth_aum,
        as_of_date=rebal_date,
        liq_fracs=liq_fracs,)
    
    clear_consumed_liquidity_requests(
        old_weights=current_weights,
        executed_weights=executed_weights,
        as_of_date=rebal_date)

    ew_values[rebal_date] = net_aum
    current_weights = {f: w for f, w in executed_weights.items() if w > 1e-6}
    current_aum = net_aum

    ew_weights_log.append({
        "date": rebal_date,
        "weights": current_weights.copy(),
        "n_funds": len(current_weights),
        "aum": net_aum})

# Fill remaining months after the final rebalance.
last_rebal = rebal_schedule[-1]
trailing = all_months[all_months > last_rebal]
trail_aum = current_aum

for month in trailing:
    if not current_weights:
        ew_values[month] = trail_aum
        continue

    month_ret = 0.0
    liquidated_this_month = []

    for fund, w in list(current_weights.items()):
        if is_liquidation_month(fund, month):
            r = 0.0
            liquidated_this_month.append(fund)
        else:
            r = returns_clean.at[fund, month] \
                if (fund in returns_clean.index and month in returns_clean.columns) \
                else np.nan
            if pd.isna(r):
                r = 0.0
        month_ret += w * r

    trail_aum *= (1.0 + month_ret)
    ew_values[month] = trail_aum

    if liquidated_this_month:
        for fund in liquidated_this_month:
            current_weights.pop(fund, None)
            cleanup_liquidated_fund(fund)

ew_series = pd.Series(ew_values).sort_index()
ew_series = pd.concat([pd.Series({DEPLOY_DATE: TOTAL_CAPITAL}), ew_series])
ew_series = ew_series[~ew_series.index.duplicated(keep="last")].sort_index()
ew_returns = ew_series.pct_change().dropna()

print(f"\n{'═'*60}")
print("CONSTRAINED EQUAL-WEIGHT BENCHMARK COMPLETE")
print(f"  Months simulated : {len(ew_returns)}")
print(f"  Final AUM        : ${ew_series.iloc[-1]:,.0f}")
print(f"  Total return     : {(ew_series.iloc[-1] / TOTAL_CAPITAL - 1) * 100:.1f}%")
print(f"{'═'*60}")

# Restore main strategy state.
current_weights = main_current_weights_backup
current_aum = main_current_aum_backup
lockup_registry = main_lockup_registry_backup
pending_exit_registry = main_pending_exit_backup
pending_entry_registry = main_pending_entry_backup

# ═════════════════════════════════════════════════════════════════════════
# PERFORMANCE METRICS HELPER
# ═════════════════════════════════════════════════════════════════════════
def performance_metrics(monthly_returns, label="Portfolio", rf=RISK_FREE_RATE,
                        var_alpha=0.05, cvar_conf=CVAR_ALPHA):
    """
    Compute and print a comprehensive set of portfolio performance metrics.
    Metrics returned (all annualised where applicable):
      cum        – total cumulative return
      ann_r      – annualised return
      ann_v      – annualised volatility
      sharpe     – Sharpe ratio  (excess return / ann. vol)
      sortino    – Sortino ratio (excess return / ann. downside deviation)
      var_norm   – Parametric (Normal) VaR at (1-var_alpha) confidence, monthly, positive = loss
      var_hist   – Historical VaR at (1-var_alpha) confidence, monthly, positive = loss
      cvar_hist  – Historical CVaR / Expected Shortfall at (1-cvar_conf) confidence, positive = loss
      max_dd     – maximum drawdown (positive, e.g. 0.15 = −15% peak-to-trough)
      calmar     – Calmar ratio  (ann. return / max drawdown)
    """
    from scipy.stats import norm as _norm
    r      = monthly_returns.dropna()
    n      = len(r)
    if n == 0:
        return {}

    cum    = (1 + r).prod() - 1
    ann_r  = r.mean() * 12
    ann_v  = r.std()  * np.sqrt(12)
    sharpe = (ann_r - rf) / ann_v if ann_v > 0 else np.nan

    # ── Sortino ratio ────────────────────────────────────────────────────────
    rf_monthly        = rf / 12
    downside_returns  = r[r < rf_monthly] - rf_monthly          # negative excess only
    downside_dev_ann  = downside_returns.std() * np.sqrt(12) if len(downside_returns) > 1 else np.nan
    sortino           = (ann_r - rf) / downside_dev_ann if (downside_dev_ann and downside_dev_ann > 0) else np.nan

    # ── VaR – monthly, at (1 - var_alpha) confidence ─────────────────────────
    # Parametric (Normal) VaR: assumes returns ~ N(μ, σ²) at monthly frequency
    mu_m   = r.mean()
    sig_m  = r.std()
    var_norm = float(-(_norm.ppf(var_alpha) * sig_m + mu_m))   # positive = loss

    # Historical VaR: empirical quantile (no distributional assumption)
    var_hist = float(-np.percentile(r.values, var_alpha * 100))  # positive = loss

    # ── Historical CVaR (Expected Shortfall) ────────────────────────────────
    sorted_r   = np.sort(r.values)
    cutoff_idx = max(int(np.floor(cvar_conf * n)), 1)
    cvar_hist  = float(-sorted_r[:cutoff_idx].mean())            # positive = loss

    # ── Max Drawdown & Calmar ────────────────────────────────────────────────
    cum_curve   = (1 + r).cumprod()
    rolling_max = cum_curve.cummax()
    dd          = (cum_curve - rolling_max) / rolling_max
    max_dd      = float(dd.min())

    calmar = ann_r / abs(max_dd) if max_dd != 0 else np.nan

    # ── Skewness & Excess Kurtosis (monthly returns) ─────────────────────────
    # Sample-corrected (bias=False).  Skewness < 0 → left tail (loss-heavy);
    # excess kurtosis > 0 → fatter tails than a normal distribution.
    from scipy.stats import skew as _skew, kurtosis as _kurt
    skew_val = float(_skew(r.values, bias=False))               if n > 2 else np.nan
    kurt_val = float(_kurt(r.values, fisher=True, bias=False))  if n > 3 else np.nan

    conf_pct = int(round((1 - var_alpha) * 100))
    print(f"\n{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  Months              : {n}")
    print(f"  Total Return        : {cum*100:.2f}%")
    print(f"  Ann. Return         : {ann_r*100:.2f}%")
    print(f"  Ann. Volatility     : {ann_v*100:.2f}%")
    print(f"  Sharpe Ratio        : {sharpe:.3f}")
    print(f"  Sortino Ratio       : {sortino:.3f}")
    print(f"  Skewness            : {skew_val:.3f}")
    print(f"  Excess Kurtosis     : {kurt_val:.3f}")
    print(f"  VaR ({conf_pct}%, Normal)   : {var_norm*100:.2f}%  (monthly loss)")
    print(f"  VaR ({conf_pct}%, Hist.)    : {var_hist*100:.2f}%  (monthly loss)")
    print(f"  CVaR ({int(round((1-cvar_conf)*100))}%, Hist.)    : {cvar_hist*100:.2f}%  (monthly loss)")
    print(f"  Max Drawdown        : {max_dd*100:.2f}%")
    print(f"  Calmar Ratio        : {calmar:.3f}")

    return dict(
        cum=cum, ann_r=ann_r, ann_v=ann_v,
        sharpe=sharpe, sortino=sortino,
        skew=skew_val, kurt=kurt_val,
        var_norm=var_norm, var_hist=var_hist, cvar_hist=cvar_hist,
        max_dd=max_dd, calmar=calmar,
        # keep old keys for backward-compat with any downstream code
        ann_return=ann_r, ann_vol=ann_v)

# ═════════════════════════════════════════════════════════════════════════
# MIN-VARIANCE SIMULATION LOOP
# Identical mechanics to Max-Sharpe; only the optimizer differs.
# ═════════════════════════════════════════════════════════════════════════

mv_lockup_reg = {}
mv_exit_reg   = {}
mv_entry_reg  = {}

current_weights, current_aum, mv_values = _initial_deploy(
    DEPLOY_DATE, TOTAL_CAPITAL,
    mv_lockup_reg, mv_exit_reg, mv_entry_reg,
    optimizer="min_variance", label="Min-Variance")

lockup_registry        = mv_lockup_reg
pending_exit_registry  = mv_exit_reg
pending_entry_registry = mv_entry_reg

mv_weights_log = []

for i, rebal_date in enumerate(rebal_schedule):

    if i == 0:
        prev_rebal = _DEPLOY_PREV
    else:
        prev_rebal = rebal_schedule[i - 1]

    inter_months = all_months[(all_months > prev_rebal) & (all_months <= rebal_date)]
    growth_aum = current_aum

    for month in inter_months:
        if not current_weights:
            break
        month_ret = 0.0
        liquidated_this_month = []
        for fund, w in list(current_weights.items()):
            if is_liquidation_month(fund, month):
                r = 0.0
                liquidated_this_month.append(fund)
            else:
                r = returns_clean.at[fund, month] \
                    if (fund in returns_clean.index and month in returns_clean.columns) else np.nan
                if pd.isna(r):
                    r = 0.0
            month_ret += w * r
        growth_aum *= (1.0 + month_ret)
        mv_values[month] = growth_aum
        if liquidated_this_month:
            for fund in liquidated_this_month:
                current_weights.pop(fund, None)
                cleanup_liquidated_fund(fund)

    for fund in list(lockup_registry.keys()):
        grow_tranche_usd(fund, from_date=prev_rebal, to_date=rebal_date)

    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date, current_weights=current_weights,
        current_aum=growth_aum, rebal_freq=REBAL_FREQUENCY)
    if len(eligible) == 0:
        mv_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    desired_weights = min_variance_weights(
        eligible_funds=eligible, as_of_date=rebal_date,
        current_weights=current_weights, current_aum=growth_aum,
        hard_locked=[], soft_locked=[],
        liq_fracs={f: (1.0, 1.0) for f in eligible},
        regime_switch=REGIME_SWITCH, fund_region_map=fund_region_map, vol_cache=vol_cache)
    submit_pending_liquidity_requests(
        desired_weights=desired_weights, current_weights=current_weights,
        as_of_date=rebal_date, rebal_freq=REBAL_FREQUENCY)

    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date, current_weights=current_weights,
        current_aum=growth_aum, rebal_freq=REBAL_FREQUENCY)
    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    new_weights = min_variance_weights(
        eligible_funds=eligible, as_of_date=rebal_date,
        current_weights=current_weights, current_aum=growth_aum,
        hard_locked=hard_locked, soft_locked=soft_locked, liq_fracs=liq_fracs,
        regime_switch=REGIME_SWITCH, fund_region_map=fund_region_map, vol_cache=vol_cache)

    trade_log, penalties, net_aum, executed_weights = execute_rebalance(
        new_weights=new_weights, old_weights=current_weights,
        portfolio_value=growth_aum, as_of_date=rebal_date, liq_fracs=liq_fracs)
    actual_sum_w = sum(executed_weights.values())
    print(f" {rebal_date.date()} [MV] actual sum(weights) = {actual_sum_w:.12f}")
    if not np.isclose(actual_sum_w, 1.0, atol=1e-8):
        print(f"  ⚠ WARNING: MV weights do NOT sum to 1 on {rebal_date.date()}")

    clear_consumed_liquidity_requests(
        old_weights=current_weights, executed_weights=executed_weights,
        as_of_date=rebal_date)

    mv_values[rebal_date] = net_aum
    current_weights = {f: w for f, w in executed_weights.items() if w > 1e-6}
    current_aum     = net_aum
    print(f"  [Min-Var invested after rebalance] {len(current_weights)} fund(s)")
    mv_weights_log.append({"date": rebal_date, "weights": current_weights.copy(),
                            "n_funds": len(current_weights), "aum": net_aum})

# Fill trailing months
last_rebal_mv = rebal_schedule[-1]
trail_aum_mv  = current_aum
for month in all_months[all_months > last_rebal_mv]:
    if not current_weights:
        mv_values[month] = trail_aum_mv
        continue
    month_ret = 0.0
    liquidated_this_month = []
    for fund, w in list(current_weights.items()):
        if is_liquidation_month(fund, month):
            r = 0.0
            liquidated_this_month.append(fund)
        else:
            r = returns_clean.at[fund, month] \
                if (fund in returns_clean.index and month in returns_clean.columns) else np.nan
            if pd.isna(r): r = 0.0
        month_ret += w * r
    trail_aum_mv *= (1.0 + month_ret)
    mv_values[month] = trail_aum_mv
    if liquidated_this_month:
        for fund in liquidated_this_month:
            current_weights.pop(fund, None)
            cleanup_liquidated_fund(fund)

mv_series  = pd.Series(mv_values).sort_index()
mv_series  = pd.concat([pd.Series({DEPLOY_DATE: TOTAL_CAPITAL}), mv_series])
mv_series  = mv_series[~mv_series.index.duplicated(keep="last")].sort_index()
mv_returns = mv_series.pct_change().dropna()

print(f"\n{'═'*60}")
print(f"MIN-VARIANCE SIMULATION COMPLETE")
print(f"  Months simulated : {len(mv_returns)}")
print(f"  Final AUM        : ${mv_series.iloc[-1]:,.0f}")
print(f"  Total return     : {(mv_series.iloc[-1]/TOTAL_CAPITAL-1)*100:.1f}%")
print(f"{'═'*60}")

# Restore registries before Min-CVaR
lockup_registry        = main_lockup_registry_backup
pending_exit_registry  = main_pending_exit_backup
pending_entry_registry = main_pending_entry_backup
current_weights        = main_current_weights_backup
current_aum            = main_current_aum_backup

# ═════════════════════════════════════════════════════════════════════════
# MIN-CVAR SIMULATION LOOP
# Identical mechanics to Max-Sharpe; only the optimizer differs.
# ═════════════════════════════════════════════════════════════════════════

cvar_lockup_reg = {}
cvar_exit_reg   = {}
cvar_entry_reg  = {}

current_weights, current_aum, cvar_values = _initial_deploy(
    DEPLOY_DATE, TOTAL_CAPITAL,
    cvar_lockup_reg, cvar_exit_reg, cvar_entry_reg,
    optimizer="min_cvar", label="Min-CVaR")

lockup_registry        = cvar_lockup_reg
pending_exit_registry  = cvar_exit_reg
pending_entry_registry = cvar_entry_reg

cvar_weights_log = []

for i, rebal_date in enumerate(rebal_schedule):

    if i == 0:
        prev_rebal = _DEPLOY_PREV
    else:
        prev_rebal = rebal_schedule[i - 1]

    inter_months = all_months[(all_months > prev_rebal) & (all_months <= rebal_date)]
    growth_aum = current_aum

    for month in inter_months:
        if not current_weights:
            break
        month_ret = 0.0
        liquidated_this_month = []
        for fund, w in list(current_weights.items()):
            if is_liquidation_month(fund, month):
                r = 0.0
                liquidated_this_month.append(fund)
            else:
                r = returns_clean.at[fund, month] \
                    if (fund in returns_clean.index and month in returns_clean.columns) else np.nan
                if pd.isna(r):
                    r = 0.0
            month_ret += w * r
        growth_aum *= (1.0 + month_ret)
        cvar_values[month] = growth_aum
        if liquidated_this_month:
            for fund in liquidated_this_month:
                current_weights.pop(fund, None)
                cleanup_liquidated_fund(fund)

    for fund in list(lockup_registry.keys()):
        grow_tranche_usd(fund, from_date=prev_rebal, to_date=rebal_date)

    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date, current_weights=current_weights,
        current_aum=growth_aum, rebal_freq=REBAL_FREQUENCY)
    if len(eligible) == 0:
        cvar_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    desired_weights = min_cvar_weights(
        eligible_funds=eligible, as_of_date=rebal_date,
        current_weights=current_weights, current_aum=growth_aum,
        hard_locked=[], soft_locked=[],
        liq_fracs={f: (1.0, 1.0) for f in eligible},
        regime_switch=REGIME_SWITCH, fund_region_map=fund_region_map, vol_cache=vol_cache)
    submit_pending_liquidity_requests(
        desired_weights=desired_weights, current_weights=current_weights,
        as_of_date=rebal_date, rebal_freq=REBAL_FREQUENCY)

    eligible, _, universe_info = get_investable_universe(
        as_of_date=rebal_date, current_weights=current_weights,
        current_aum=growth_aum, rebal_freq=REBAL_FREQUENCY)
    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    new_weights = min_cvar_weights(
        eligible_funds=eligible, as_of_date=rebal_date,
        current_weights=current_weights, current_aum=growth_aum,
        hard_locked=hard_locked, soft_locked=soft_locked, liq_fracs=liq_fracs,
        regime_switch=REGIME_SWITCH, fund_region_map=fund_region_map, vol_cache=vol_cache)

    trade_log, penalties, net_aum, executed_weights = execute_rebalance(
        new_weights=new_weights, old_weights=current_weights,
        portfolio_value=growth_aum, as_of_date=rebal_date, liq_fracs=liq_fracs)
    actual_sum_w = sum(executed_weights.values())
    print(f" {rebal_date.date()} [CVaR] actual sum(weights) = {actual_sum_w:.12f}")
    if not np.isclose(actual_sum_w, 1.0, atol=1e-8):
        print(f"  ⚠ WARNING: CVaR weights do NOT sum to 1 on {rebal_date.date()}")

    clear_consumed_liquidity_requests(
        old_weights=current_weights, executed_weights=executed_weights,
        as_of_date=rebal_date)

    cvar_values[rebal_date] = net_aum
    current_weights = {f: w for f, w in executed_weights.items() if w > 1e-6}
    current_aum     = net_aum
    print(f"  [Min-CVaR invested after rebalance] {len(current_weights)} fund(s)")
    cvar_weights_log.append({"date": rebal_date, "weights": current_weights.copy(),
                              "n_funds": len(current_weights), "aum": net_aum})

# Fill trailing months
last_rebal_cv = rebal_schedule[-1]
trail_aum_cv  = current_aum
for month in all_months[all_months > last_rebal_cv]:
    if not current_weights:
        cvar_values[month] = trail_aum_cv
        continue
    month_ret = 0.0
    liquidated_this_month = []
    for fund, w in list(current_weights.items()):
        if is_liquidation_month(fund, month):
            r = 0.0
            liquidated_this_month.append(fund)
        else:
            r = returns_clean.at[fund, month] \
                if (fund in returns_clean.index and month in returns_clean.columns) else np.nan
            if pd.isna(r): r = 0.0
        month_ret += w * r
    trail_aum_cv *= (1.0 + month_ret)
    cvar_values[month] = trail_aum_cv
    if liquidated_this_month:
        for fund in liquidated_this_month:
            current_weights.pop(fund, None)
            cleanup_liquidated_fund(fund)

cvar_series   = pd.Series(cvar_values).sort_index()
cvar_series   = pd.concat([pd.Series({DEPLOY_DATE: TOTAL_CAPITAL}), cvar_series])
cvar_series   = cvar_series[~cvar_series.index.duplicated(keep="last")].sort_index()
cvar_returns  = cvar_series.pct_change().dropna()

print(f"\n{'═'*60}")
print(f"MIN-CVAR SIMULATION COMPLETE")
print(f"  Months simulated : {len(cvar_returns)}")
print(f"  Final AUM        : ${cvar_series.iloc[-1]:,.0f}")
print(f"  Total return     : {(cvar_series.iloc[-1]/TOTAL_CAPITAL-1)*100:.1f}%")
print(f"{'═'*60}")

# Restore state before subsequent code
lockup_registry        = main_lockup_registry_backup
pending_exit_registry  = main_pending_exit_backup
pending_entry_registry = main_pending_entry_backup
current_weights        = main_current_weights_backup
current_aum            = main_current_aum_backup

# ─────────────────────────────────────────────────────────────────────────
# PERFORMANCE METRICS — all five strategies
# ─────────────────────────────────────────────────────────────────────────
metrics_port = performance_metrics(port_returns,  "Max-Sharpe Portfolio")
metrics_ew   = performance_metrics(ew_returns,    "Equal-Weight Benchmark")
metrics_mv   = performance_metrics(mv_returns,    "Min-Variance Portfolio")
metrics_cvar = performance_metrics(cvar_returns,  "Min-CVaR Portfolio")


# ═════════════════════════════════════════════════════════════════════════
# SHARED PLOT HELPERS
# The per-strategy charts (cumulative return, drawdown, rolling Sharpe) are
# produced together in the unified dashboard at the END of the script.
# ═════════════════════════════════════════════════════════════════════════
BLUE   = "#1F3864"
ORANGE = "#C0504D"
LGRAY  = "#AAAAAA"

def drawdown_series(r):
    c   = (1 + r).cumprod()
    mx  = c.cummax()
    return (c - mx) / mx

def rolling_sharpe(r, window=ROLLING_SHARPE_W, rf=RISK_FREE_RATE):
    rf_m = rf / 12
    exc  = r - rf_m
    rs   = exc.rolling(window).mean() / r.rolling(window).std()
    return rs * np.sqrt(12)

print(f"\n{'═'*60}")
print(f"NSGA-III SIMULATION START  (selection='{NSGA3_SELECTION}')")
print(f"  Objectives : max Sharpe | min MaxDrawdown | min CVaR | min Qual Score")
print(f"  Pop size   : {NSGA3_POP_SIZE}   |  Generations : {NSGA3_N_GEN}")
print(f"{'═'*60}")

# Fresh state — does NOT touch the Max-Sharpe registries
nsga3_lockup_registry        = {}
nsga3_pending_exit_registry  = {}
nsga3_pending_entry_registry = {}

# Back up and swap in clean registries for the NSGA-III run
_main_lockup   = {k: [dict(t) for t in v] for k, v in lockup_registry.items()}
_main_exit     = {k: dict(v) for k, v in pending_exit_registry.items()}
_main_entry    = {k: dict(v) for k, v in pending_entry_registry.items()}

nsga3_current_weights, nsga3_current_aum, nsga3_portfolio_values = _initial_deploy(
    DEPLOY_DATE, TOTAL_CAPITAL,
    nsga3_lockup_registry, nsga3_pending_exit_registry, nsga3_pending_entry_registry,
    optimizer="nsga3", label="NSGA-III")

lockup_registry        = nsga3_lockup_registry
pending_exit_registry  = nsga3_pending_exit_registry
pending_entry_registry = nsga3_pending_entry_registry

nsga3_weights_log = []

for i, rebal_date in enumerate(rebal_schedule):
    if i == 0:
        prev_rebal = _DEPLOY_PREV
    else:
        prev_rebal = rebal_schedule[i - 1]

    inter_months = all_months[
        (all_months > prev_rebal) & (all_months <= rebal_date)]
    growth_aum = nsga3_current_aum
    for month in inter_months:
        if not nsga3_current_weights:
            break
        month_ret = 0.0
        liquidated_this_month = []
        for fund, w in list(nsga3_current_weights.items()):
            if is_liquidation_month(fund, month):
                r = 0.0
                liquidated_this_month.append(fund)
            else:
                r = returns_clean.at[fund, month] \
                    if (fund in returns_clean.index and month in returns_clean.columns) \
                    else np.nan
                if pd.isna(r):
                    r = 0.0
            month_ret += w * r
        growth_aum *= (1.0 + month_ret)
        nsga3_portfolio_values[month] = growth_aum
        if liquidated_this_month:
            for fund in liquidated_this_month:
                nsga3_current_weights.pop(fund, None)
                cleanup_liquidated_fund(fund)
            print(f"  [Liquidation processed at month-end {month.date()}] "
                  f"{len(liquidated_this_month)} fund(s) removed from holdings: {liquidated_this_month}")

    for fund in list(lockup_registry.keys()):
        grow_tranche_usd(fund, from_date=prev_rebal, to_date=rebal_date)

    eligible, _, universe_info = get_investable_universe(
        as_of_date      = rebal_date,
        current_weights = nsga3_current_weights,
        current_aum     = growth_aum,
        rebal_freq      = REBAL_FREQUENCY)

    if len(eligible) == 0:
        print(f"  ⚠  No eligible funds at {rebal_date.date()} — skipping rebalance.")
        nsga3_portfolio_values[rebal_date] = growth_aum
        continue

    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    desired_weights = nsga3_weights(
        eligible_funds  = eligible,
        as_of_date      = rebal_date,
        current_weights = nsga3_current_weights,
        current_aum     = growth_aum,
        hard_locked     = [],
        soft_locked     = [],
        liq_fracs       = {f: (1.0, 1.0) for f in eligible},
        selection       = NSGA3_SELECTION,
        regime_switch   = REGIME_SWITCH,
        fund_region_map = fund_region_map,
        vol_cache       = vol_cache)
    submit_pending_liquidity_requests(
        desired_weights = desired_weights,
        current_weights = nsga3_current_weights,
        as_of_date      = rebal_date,
        rebal_freq      = REBAL_FREQUENCY)

    eligible, _, universe_info = get_investable_universe(
        as_of_date      = rebal_date,
        current_weights = nsga3_current_weights,
        current_aum     = growth_aum,
        rebal_freq      = REBAL_FREQUENCY)
    hard_locked = universe_info.get("hard_locked", [])
    soft_locked = universe_info.get("soft_locked", [])
    liq_fracs   = universe_info.get("liq_fracs",   {})

    new_weights = nsga3_weights(
        eligible_funds  = eligible,
        as_of_date      = rebal_date,
        current_weights = nsga3_current_weights,
        current_aum     = growth_aum,
        hard_locked     = hard_locked,
        soft_locked     = soft_locked,
        liq_fracs       = liq_fracs,
        selection       = NSGA3_SELECTION,
        regime_switch   = REGIME_SWITCH,
        fund_region_map = fund_region_map,
        vol_cache       = vol_cache)

    trade_log, penalties, net_aum, executed_weights = execute_rebalance(
        new_weights     = new_weights,
        old_weights     = nsga3_current_weights,
        portfolio_value = growth_aum,
        as_of_date      = rebal_date,
        liq_fracs       = liq_fracs)

    actual_sum_w = sum(executed_weights.values())
    print(f" {rebal_date.date()} actual sum(weights) = {actual_sum_w:.12f}")

    if not np.isclose(actual_sum_w, 1.0, atol=1e-8):
        print(f"  ⚠ WARNING: actual weights do NOT sum to 1 on {rebal_date.date()}")
        
    clear_consumed_liquidity_requests(
        old_weights      = nsga3_current_weights,
        executed_weights = executed_weights,
        as_of_date       = rebal_date)

    nsga3_portfolio_values[rebal_date] = net_aum
    nsga3_current_weights = {f: w for f, w in executed_weights.items() if w > 1e-6}
    nsga3_current_aum     = net_aum

    print(f"  [NSGA-III invested after rebalance] {len(nsga3_current_weights)} fund(s)")
    nsga3_weights_log.append({
        "date"    : rebal_date,
        "weights" : nsga3_current_weights.copy(),
        "n_funds" : len(nsga3_current_weights),
        "aum"     : net_aum})

# ── Fill trailing months ──────────────────────────────────────────────────
last_rebal_n3 = rebal_schedule[-1]
trailing_n3   = all_months[all_months > last_rebal_n3]
trail_aum_n3  = nsga3_current_aum

for month in trailing_n3:
    if not nsga3_current_weights:
        nsga3_portfolio_values[month] = trail_aum_n3
        continue
    month_ret = 0.0
    liquidated_this_month = []
    for fund, w in list(nsga3_current_weights.items()):
        if is_liquidation_month(fund, month):
            r = 0.0
            liquidated_this_month.append(fund)
        else:
            r = returns_clean.at[fund, month] \
                if (fund in returns_clean.index and month in returns_clean.columns) \
                else np.nan
            if pd.isna(r):
                r = 0.0
        month_ret += w * r
    trail_aum_n3 *= (1.0 + month_ret)
    nsga3_portfolio_values[month] = trail_aum_n3
    if liquidated_this_month:
        for fund in liquidated_this_month:
            nsga3_current_weights.pop(fund, None)
            cleanup_liquidated_fund(fund)
        print(f"  [Liquidation processed at month-end {month.date()}] "
              f"{len(liquidated_this_month)} fund(s) removed from holdings: {liquidated_this_month}")

# ── Restore original registries ───────────────────────────────────────────
lockup_registry        = _main_lockup
pending_exit_registry  = _main_exit
pending_entry_registry = _main_entry

# ── Build NSGA-III return series ──────────────────────────────────────────
nsga3_values  = pd.Series(nsga3_portfolio_values).sort_index()
nsga3_values  = pd.concat([pd.Series({DEPLOY_DATE: TOTAL_CAPITAL}), nsga3_values])
nsga3_values  = nsga3_values[~nsga3_values.index.duplicated(keep="last")].sort_index()
nsga3_returns = nsga3_values.pct_change().dropna()

print(f"\n{'═'*60}")
print(f"NSGA-III SIMULATION COMPLETE")
print(f"  Months simulated : {len(nsga3_returns)}")
print(f"  Final AUM        : ${nsga3_values.iloc[-1]:,.0f}")
print(f"  Total return     : {(nsga3_values.iloc[-1]/TOTAL_CAPITAL-1)*100:.1f}%")
print(f"{'═'*60}")

metrics_nsga3 = performance_metrics(nsga3_returns, "NSGA-III Portfolio")

# ── Comprehensive comparative summary — all 5 strategies ─────────────────
_W = 12   # column width for each strategy
print(f"\n{'═'*90}")
print("COMPREHENSIVE COMPARATIVE PERFORMANCE SUMMARY")
print(f"{'─'*90}")
_hdr = f"{'Metric':<26} {'Max-Sharpe':>{_W}} {'Min-Var':>{_W}} {'Min-CVaR':>{_W}} {'NSGA-III':>{_W}} {'Equal-Wt':>{_W}}"
print(_hdr)
print(f"{'─'*90}")

_all_metrics = [metrics_port, metrics_mv, metrics_cvar, metrics_nsga3, metrics_ew]

for _label, _key, _scale, _fmt in [
    ("Ann. Return (%)",          "ann_r",    100, ".2f"),
    ("Ann. Volatility (%)",      "ann_v",    100, ".2f"),
    ("Sharpe Ratio",             "sharpe",     1, ".3f"),
    ("Sortino Ratio",            "sortino",    1, ".3f"),
    ("Skewness",                 "skew",       1, ".3f"),
    ("Excess Kurtosis",          "kurt",       1, ".3f"),
    ("VaR 95% Normal (%/mo)",    "var_norm", 100, ".2f"),
    ("VaR 95% Hist. (%/mo)",     "var_hist", 100, ".2f"),
    ("CVaR 95% Hist. (%/mo)",    "cvar_hist",100, ".2f"),
    ("Max Drawdown (%)",         "max_dd",   100, ".2f"),
    ("Calmar Ratio",             "calmar",     1, ".3f")]:
    vals = [m.get(_key, float("nan")) * _scale for m in _all_metrics]
    row  = f"  {_label:<24}"
    for v in vals:
        cell = f"{v:{_fmt}}" if not np.isnan(v) else "   n/a"
        row += f" {cell:>{_W}}"
    print(row)
print(f"{'═'*90}")
NSGA3_PLOT_PATH = r"C:\Users\feriimso\OneDrive - FERI AG\Desktop\Thesis - Data\portfolio_performance_NSA.png"
GREEN  = "#217346"
PURPLE = "#7030A0"
TEAL   = "#0070C0"

common_start3 = max(
    port_returns.index[0], ew_returns.index[0],
    nsga3_returns.index[0], mv_returns.index[0], cvar_returns.index[0])
pr3   = port_returns[port_returns.index     >= common_start3]
ewr3  = ew_returns[ew_returns.index         >= common_start3]
n3r   = nsga3_returns[nsga3_returns.index   >= common_start3]
mvr3  = mv_returns[mv_returns.index         >= common_start3]
cvrr3 = cvar_returns[cvar_returns.index     >= common_start3]
cum_port3  = (1 + pr3).cumprod()
cum_ew3    = (1 + ewr3).cumprod()
cum_nsga3  = (1 + n3r).cumprod()
cum_mv3    = (1 + mvr3).cumprod()
cum_cvar3  = (1 + cvrr3).cumprod()

# ─────────────────────────────────────────────────────────────────────────
# UNIFIED PERFORMANCE DASHBOARD — all five strategies in one figure
# ─────────────────────────────────────────────────────────────────────────
strategies = [
    ("Max-Sharpe",                    pr3,   cum_port3,  metrics_port,  BLUE,   "-"),
    ("Min-Variance",                  mvr3,  cum_mv3,    metrics_mv,    PURPLE, (0, (5, 2))),
    ("Min-CVaR",                      cvrr3, cum_cvar3,  metrics_cvar,  TEAL,   (0, (3, 1, 1, 1))),
    (f"NSGA-III ({NSGA3_SELECTION})", n3r,   cum_nsga3,  metrics_nsga3, GREEN,  "-."),
    ("Equal-Weight",                  ewr3,  cum_ew3,    metrics_ew,    ORANGE, "--")]
short_names = ["Max-Sharpe", "Min-Var", "Min-CVaR", "NSGA-III", "Equal-Wt"]

fig2 = plt.figure(figsize=(14, 18))
fig2.patch.set_facecolor("#F7F9FC")
gs2 = GridSpec(4, 2, figure=fig2, hspace=0.42, wspace=0.22,
               height_ratios=[1.15, 0.9, 0.9, 0.85])

axC = fig2.add_subplot(gs2[0, :])   # cumulative return
axD = fig2.add_subplot(gs2[1, :])   # drawdown
axR = fig2.add_subplot(gs2[2, :])   # rolling sharpe
axS = fig2.add_subplot(gs2[3, 0])   # skewness bars
axK = fig2.add_subplot(gs2[3, 1])   # excess kurtosis bars

_date_fmt2 = mdates.DateFormatter("%b '%y")

# ── Cumulative return ───────────────────────────────────────────
axC.set_facecolor("#F7F9FC")
for name, _ret, cum, _m, col, ls in strategies:
    axC.plot(cum.index, cum.values, color=col, lw=1.8, linestyle=ls, label=name)
    axC.annotate(f"{cum.iloc[-1]:.2f}×",
                 xy=(cum.index[-1], cum.iloc[-1]),
                 xytext=(6, 0), textcoords="offset points",
                 fontsize=7.5, color=col, va="center")
axC.axhline(1.0, color=LGRAY, lw=0.8, linestyle=":")
axC.set_title("Cumulative Return — Five Strategies", fontsize=12, fontweight="bold",
              color="#222222", pad=8)
axC.set_ylabel("Growth of $1", fontsize=10)
axC.legend(fontsize=9, framealpha=0.7, ncol=2)
axC.xaxis.set_major_formatter(_date_fmt2)
axC.tick_params(axis="x", rotation=30, labelsize=8)
axC.grid(axis="y", linestyle=":", linewidth=0.6, color=LGRAY, alpha=0.7)
axC.spines[["top", "right"]].set_visible(False)

# ── Drawdown ────────────────────────────────────────────────────
axD.set_facecolor("#F7F9FC")
for name, ret, _cum, _m, col, ls in strategies:
    dd = drawdown_series(ret) * 100
    axD.plot(dd.index, dd.values, color=col, lw=1.4, linestyle=ls, label=name)
axD.axhline(0.0, color=LGRAY, lw=0.8, linestyle=":")
axD.set_title("Drawdown (%) — Five Strategies", fontsize=12, fontweight="bold",
              color="#222222", pad=8)
axD.set_ylabel("Drawdown (%)", fontsize=10)
axD.legend(fontsize=8, framealpha=0.7, ncol=2)
axD.xaxis.set_major_formatter(_date_fmt2)
axD.tick_params(axis="x", rotation=30, labelsize=8)
axD.grid(axis="y", linestyle=":", linewidth=0.6, color=LGRAY, alpha=0.7)
axD.spines[["top", "right"]].set_visible(False)

# ── Rolling Sharpe ──────────────────────────────────────────────
axR.set_facecolor("#F7F9FC")
for name, ret, _cum, _m, col, ls in strategies:
    rs = rolling_sharpe(ret)
    axR.plot(rs.index, rs.values, color=col, lw=1.4, linestyle=ls, label=name)
axR.axhline(0.0, color=LGRAY, lw=0.8, linestyle=":")
axR.set_title(f"Rolling {ROLLING_SHARPE_W}-Month Sharpe Ratio (ann.) — Five Strategies",
              fontsize=12, fontweight="bold", color="#222222", pad=8)
axR.set_ylabel("Sharpe Ratio", fontsize=10)
axR.legend(fontsize=8, framealpha=0.7, ncol=2)
axR.xaxis.set_major_formatter(_date_fmt2)
axR.tick_params(axis="x", rotation=30, labelsize=8)
axR.grid(axis="y", linestyle=":", linewidth=0.6, color=LGRAY, alpha=0.7)
axR.spines[["top", "right"]].set_visible(False)

# ── 4 & 5: Skewness and Excess Kurtosis bar charts ────────────────
_colors = [s[4] for s in strategies]
_skews  = [s[3].get("skew", float("nan")) for s in strategies]
_kurts  = [s[3].get("kurt", float("nan")) for s in strategies]
_xpos   = np.arange(len(strategies))

def _bar_panel(ax, vals, title):
    ax.set_facecolor("#F7F9FC")
    bars = ax.bar(_xpos, vals, color=_colors, alpha=0.85, edgecolor="white", linewidth=0.6)
    ax.axhline(0.0, color="#444444", lw=0.9)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#222222", pad=8)
    ax.set_xticks(_xpos)
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color=LGRAY, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, v in zip(bars, vals):
        if np.isnan(v):
            continue
        off = 3 if v >= 0 else -12
        ax.annotate(f"{v:.2f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, off), textcoords="offset points",
                    ha="center", fontsize=8, color="#222222")

_bar_panel(axS, _skews, "Skewness (monthly returns)")
_bar_panel(axK, _kurts, "Excess Kurtosis (monthly returns)")

fig2.suptitle("Comparative Performance Dashboard — Five Strategies",
              fontsize=14, fontweight="bold", color=BLUE, y=0.995)

plt.savefig(NSGA3_PLOT_PATH, dpi=150, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close()
print(f"\n✅  Unified 5-strategy dashboard saved → {NSGA3_PLOT_PATH}")