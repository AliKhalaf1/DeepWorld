"""Build the leakage-safe economic feature table: one row of indicators per (day, country).

For every dataset day d and indicator, the value used is the most recent observation whose
*availability date* is on or before d (see configs/indicators.yaml for the timing rules):
  - WDI yearly value for year y:     usable from (Jan 1 of y+1) + lag_months
  - IMF monthly value for month m:   usable from (1st of month m+1) + lag_months
  - WEO edition (as published):      Spring edition from Apr 30, Fall edition from Oct 31 of its year;
                                     the value used is that edition's estimate for the calendar year of d.
Values are transformed (log / signed log), standardised with mean and std computed ONLY on the
training days, and clipped to [-5, 5]. Missing values become 0 with a separate 'missing' flag = 1.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

# start date, dataset time units per day, time value of the first day
# (checked against known events: ICEWS18 Trump-Kim summit peak on 2018-06-12; ICEWS05-15 has
#  exactly 4017 consecutive days = 2005-01-01..2015-12-31 and Obama peaks the day after the
#  2008 election and the 2009 inauguration)
DATASET_CALENDARS = {
    "ICEWS18": (dt.date(2018, 1, 1), 24, 0),
    "ICEWS05-15": (dt.date(2005, 1, 1), 1, 0),
    "ICEWS14s": (dt.date(2014, 1, 1), 1, 1),
}


def time_to_date(dataset, t):
    start, unit, offset = DATASET_CALENDARS[dataset]
    return start + dt.timedelta(days=(int(t) - offset) // unit)


def _add_months(d, months):
    m = d.month - 1 + months
    return dt.date(d.year + m // 12, m % 12 + 1, 1)


def _transform(x, kind):
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "log":
            return np.where(x > 0, np.log(x), np.nan)
        if kind == "slog":
            return np.sign(x) * np.log1p(np.abs(x))
    return x


# ---------------------------------------------------------------- raw readers -> (iso, period, value)
def read_wdi(raw_dir, code):
    rows = json.loads((Path(raw_dir) / "wdi" / f"{code}.json").read_text(encoding="utf-8"))
    df = pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows],
                      columns=["iso", "year", "value"]).dropna()
    return df[df.iso.str.len() == 3]


def read_imf(raw_dir, flow, key, yoy):
    df = pd.read_csv(Path(raw_dir) / "imf" / f"{flow}_{key}.csv", usecols=["COUNTRY", "TIME_PERIOD", "OBS_VALUE"])
    df = df.rename(columns={"COUNTRY": "iso", "OBS_VALUE": "value"}).dropna()
    period = df.TIME_PERIOD.str.extract(r"^(\d{4})-M(\d{2})$").astype(int)
    df["midx"] = period[0] * 12 + (period[1] - 1)  # months since year 0
    df = df[["iso", "midx", "value"]].drop_duplicates(["iso", "midx"])
    if yoy:  # level -> year-over-year % change
        prev = df.assign(midx=df.midx + 12).rename(columns={"value": "prev"})
        df = df.merge(prev, on=["iso", "midx"], how="inner")
        df = df[df.prev != 0]
        df["value"] = 100.0 * (df.value / df.prev - 1.0)
        df = df[["iso", "midx", "value"]]
    return df


def read_weo(raw_dir, var):
    """Returns {(season, edition_year): DataFrame(iso, year, value)}; season 'S' (spring) or 'F' (fall)."""
    sheet = pd.read_excel(Path(raw_dir) / "weo" / "weohistorical.xlsx", sheet_name=var, dtype={"ISOAlpha_3Code": str})
    sheet = sheet[(sheet.ISOAlpha_3Code.fillna("").str.len() == 3) & sheet.year.notna()]
    editions = {}
    for col in sheet.columns:
        if col.endswith(var) and col[0] in "SF" and col[1:5].isdigit():
            vals = pd.to_numeric(sheet[col], errors="coerce")  # '.' (missing) -> NaN
            editions[(col[0], int(col[1:5]))] = pd.DataFrame(
                {"iso": sheet.ISOAlpha_3Code.values, "year": sheet.year.astype(int).values, "value": vals.values}).dropna()
    return editions


# ---------------------------------------------------------------- per-indicator day x country matrix
def _periodic_matrix(df, period_col, periods, country_index, available_from, max_stale, dates):
    """Latest observation available on each date, as long as it is at most `max_stale` periods old."""
    P, C = len(periods), len(country_index) + 1  # column 0 = unknown country, stays empty
    pos = {p: i for i, p in enumerate(periods)}
    V = np.full((P, C), np.nan)
    for iso, p, v in zip(df.iso, df[period_col], df.value):
        if iso in country_index and p in pos:
            V[pos[p], country_index[iso]] = v
    # index of the last valid period <= p, per country
    idx = np.where(~np.isnan(V), np.arange(P)[:, None], -1)
    last_valid = np.maximum.accumulate(idx, axis=0)
    avail = np.array([available_from(p) for p in periods])
    avail_ord = np.array([a.toordinal() for a in avail])
    assert np.all(np.diff(avail_ord) > 0), "availability dates must increase"
    out = np.full((len(dates), C), np.nan)
    used_period = np.full((len(dates), C), -1)
    for di, d in enumerate(dates):
        a = np.searchsorted(avail_ord, d.toordinal(), side="right") - 1  # newest period available on d
        if a < 0:
            continue
        lv = last_valid[a]
        ok = (lv >= 0) & (a - lv <= max_stale)
        out[di, ok] = V[lv[ok], np.flatnonzero(ok)]
        used_period[di, ok] = lv[ok]
    return out, used_period, avail


def build_indicator(spec, raw_dir, country_index, dates):
    """Returns (day x country values, audit info)."""
    src = spec["source"]
    if src == "wdi":
        df = read_wdi(raw_dir, spec["code"])
        years = list(range(df.year.min(), df.year.max() + 1))
        lag = spec["lag_months"]
        values, used, avail = _periodic_matrix(df, "year", years, country_index,
                                               lambda y: _add_months(dt.date(y + 1, 1, 1), lag), spec["max_stale"], dates)
        period_end = np.array([dt.date(y, 12, 31) for y in years])
    elif src == "imf":
        df = read_imf(raw_dir, spec["dataflow"], spec["key"], spec["yoy"])
        months = list(range(df.midx.min(), df.midx.max() + 1))
        lag = spec["lag_months"]
        first = lambda m: dt.date(m // 12, m % 12 + 1, 1)
        values, used, avail = _periodic_matrix(df, "midx", months, country_index,
                                               lambda m: _add_months(first(m), 1 + lag), spec["max_stale"], dates)
        period_end = np.array([_add_months(first(m), 1) - dt.timedelta(days=1) for m in months])
    elif src == "weo":
        editions = read_weo(raw_dir, spec["code"])
        release = {k: dt.date(k[1], 4, 30) if k[0] == "S" else dt.date(k[1], 10, 31) for k in editions}
        order = sorted(editions, key=lambda k: release[k])
        rel_dates = np.array([release[k] for k in order])
        rel_ord = np.array([r.toordinal() for r in rel_dates])
        assert np.all(np.diff(rel_ord) > 0), "edition release dates must increase"
        lookup = {k: {(i, y): v for i, y, v in zip(e.iso, e.year, e.value)} for k, e in editions.items()}
        values = np.full((len(dates), len(country_index) + 1), np.nan)
        used = np.full((len(dates), len(country_index) + 1), -1)
        for di, d in enumerate(dates):
            e = np.searchsorted(rel_ord, d.toordinal(), side="right") - 1
            if e < 0:
                continue
            table = lookup[order[e]]
            for iso, ci in country_index.items():
                v = table.get((iso, d.year))
                if v is not None:
                    values[di, ci] = v
                    used[di, ci] = e
        avail, period_end = rel_dates, rel_dates
    else:
        raise ValueError(src)
    return values, {"used_period": used, "available_from": avail, "period_end": period_end}


def leakage_audit(dates, audit):
    """Smallest (use date - availability date) in days over all cells that hold a value; must be >= 0."""
    used = audit["used_period"]
    rows, cols = np.nonzero(used >= 0)
    if len(rows) == 0:
        return None
    day = np.array([d.toordinal() for d in dates])[rows]
    avail = np.array([a.toordinal() for a in audit["available_from"]])[used[rows, cols]]
    end = np.array([p.toordinal() for p in audit["period_end"]])[used[rows, cols]]
    return {"min_days_after_availability": int((day - avail).min()),
            "median_days_since_period_end": float(np.median(day - end))}


def build_econ_table(dataset_name, times, train_last_time, countries, catalogue, raw_dir):
    """times: sorted dataset time values (all splits). countries: CountryMap.countries (index 0 = unknown).
    Returns dict with 'values' (days, C, F) float32 standardised, 'missing' (days, C, F), metadata."""
    dates = [time_to_date(dataset_name, t) for t in times]
    country_index = {iso: i for i, iso in enumerate(countries) if i > 0}
    names = list(catalogue)
    C, F = len(countries), len(names)
    raw = np.full((len(times), C, F), np.nan, dtype=np.float64)
    audits, stats = {}, {}
    train_rows = np.array(times) <= train_last_time
    for f, name in enumerate(names):
        spec = catalogue[name]
        values, audit = build_indicator(spec, raw_dir, country_index, dates)
        x = _transform(values, spec.get("transform", "none"))
        train_vals = x[train_rows][:, 1:]
        train_vals = train_vals[~np.isnan(train_vals)]
        mean, std = float(train_vals.mean()), float(train_vals.std() or 1.0)
        raw[:, :, f] = np.clip((x - mean) / std, -5, 5)
        audits[name] = leakage_audit(dates, audit)
        has = ~np.isnan(x[:, 1:])
        stats[name] = {"mean_train": mean, "std_train": std,
                       "coverage_train": float(has[train_rows].mean()), "coverage_test": float(has[~train_rows].mean())}
    missing = np.isnan(raw)
    return {
        "values": np.nan_to_num(raw, nan=0.0).astype(np.float32),
        "missing": missing.astype(np.float32),
        "times": np.array(times), "dates": [d.isoformat() for d in dates],
        "indicators": names, "countries": countries, "audit": audits, "stats": stats,
    }


def save_table(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, values=table["values"], missing=table["missing"], times=table["times"])
    meta = {k: table[k] for k in ("dates", "indicators", "countries", "audit", "stats")}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load_table(path):
    path = Path(path)
    arrays = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {"values": arrays["values"], "missing": arrays["missing"], "times": arrays["times"], **meta}
