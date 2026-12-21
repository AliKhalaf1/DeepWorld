"""Build annual ICEWS country-pair features from CEPII, OECD and World Bank releases."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/econ/bilateral"
FEATURES = ROOT / "datasets/features/ICEWS05-15"
YEARS = np.arange(2002, 2014)
SOURCES = {
    "gravity.zip": "https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip",
    "aid.csv": "https://sdmx.oecd.org/public/rest/data/OECD.DCD.FSD,DSD_DAC2@DF_DAC2A,1.1/"
               "..206.USD.V?startPeriod=2002&endPeriod=2013&format=csvfile",
    "prices.xlsx": "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/"
                   "related/CMO-Historical-Data-Annual.xlsx",
}
BASKETS = {"FUEL": "Energy", "FOOD": "Food", "MMTL": "Metals  & Minerals"}
for code in BASKETS:
    SOURCES[code + ".json"] = (f"https://api.worldbank.org/v2/country/all/indicator/TX.VAL.{code}.ZS.UN"
                               "?format=json&date=2002:2013&per_page=20000")


def inputs(download):
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        path = RAW / name
        if not path.exists() and download:
            import requests
            print(f"Fetching {name}", flush=True)
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                temp = path.with_suffix(".part")
                with temp.open("wb") as f:
                    for piece in r.iter_content(1 << 20):
                        f.write(piece)
            temp.replace(path)
        with path.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        manifest[name] = {"url": url, "sha256": checksum}
    return manifest


def read_flows(codes):
    cols = ["year", "iso3_o", "iso3_d", "tradeflow_baci", "gdp_o", "country_exists_o", "country_exists_d"]
    with ZipFile(RAW / "gravity.zip") as archive, archive.open("Gravity_V202211.csv") as f:
        chunks = pd.read_csv(f, usecols=cols, chunksize=100_000, low_memory=False)
        gravity = pd.concat([c.loc[c.year.isin(YEARS) & (c.country_exists_o == 1)
                                   & (c.country_exists_d == 1) & c.iso3_o.isin(codes)
                                   & c.iso3_d.isin(codes)] for c in chunks], ignore_index=True)
    if set(gravity.year) != set(YEARS):
        raise ValueError("Missing gravity observations")
    aid = pd.read_csv(RAW / "aid.csv")
    if not ((aid.MEASURE == 206) & (aid.UNIT_MEASURE == "USD") & (aid.PRICE_BASE == "V")
            & (aid.UNIT_MULT == 6)).all():
        raise ValueError("Expected DAC2A disbursements in millions of current USD")
    return gravity, aid[aid.DONOR.isin(codes) & aid.RECIPIENT.isin(codes)]


def price_exposure(codes):
    # Export share in y-1 times the global log price movement in y.
    sheet = pd.read_excel(RAW / "prices.xlsx", sheet_name="Annual Indices (Nominal)", header=None)
    prices = sheet[sheet[0].isin(YEARS)].set_index(0).reindex(YEARS)
    out = np.zeros((len(YEARS), len(codes), len(BASKETS)), np.float32)
    for i, (code, label) in enumerate(BASKETS.items()):
        col, = sheet.columns[sheet.iloc[5:8].eq(label).any(axis=0)]
        changes = np.diff(np.log(prices[col].astype(float)))
        _, rows = json.loads((RAW / f"{code}.json").read_text(encoding="utf-8"))
        for row in rows:
            year = int(row["date"]) + 1
            country = codes.get(row["countryiso3code"])
            if not country or year not in YEARS or row["value"] is None:
                continue
            j = year - YEARS[0]
            out[j, country, i] = changes[j - 1] * row["value"] / 100
    return out


def shares(flow):
    flow = np.maximum(0, np.nan_to_num(flow))
    np.fill_diagonal(flow, 0)
    exports = flow / np.maximum(flow.sum(1, keepdims=True), 1e-12)
    imports = flow / np.maximum(flow.sum(0, keepdims=True), 1e-12)
    return exports, imports


def build(countries):
    codes = {code: i for i, code in enumerate(countries)}
    gravity, aid = read_flows(codes)
    shocks = price_exposure(codes)
    matrices, coverage = [], {}
    for j, year in enumerate(YEARS):
        g = gravity[gravity.year == year]
        a = aid[aid.TIME_PERIOD == year]

        def matrix(data, origin, dest, amount):
            table = data.pivot_table(index=origin, columns=dest, values=amount, aggfunc="sum")
            return table.reindex(index=countries, columns=countries).to_numpy(dtype=float)

        out, incoming = shares(matrix(g, "iso3_o", "iso3_d", "tradeflow_baci"))
        donor, recipient = shares(matrix(a, "DONOR", "RECIPIENT", "OBS_VALUE"))
        if out.sum() < 100 or donor.sum() < 5:
            raise ValueError(f"Insufficient partner coverage in {year}")
        fields = {}
        for name, values in (("exports", out), ("imports", incoming),
                             ("aid_budget", donor), ("aid_received", recipient)):
            fields[name] = np.log1p(100 * values)
            fields[name + "_reverse"] = fields[name].T
        # Concentration of the partner distribution (Herfindahl index).
        for name, index in (("export_hhi", (out**2).sum(1)), ("import_hhi", (incoming**2).sum(0))):
            fields[name] = np.broadcast_to(index[:, None], out.shape)
            fields[name + "_reverse"] = fields[name].T
        gdp = g.groupby("iso3_o").gdp_o.first().reindex(countries).to_numpy(float)
        log_gdp = np.log(np.where(gdp > 0, gdp, np.nan))
        fields["relative_gdp"] = np.nan_to_num(log_gdp[:, None] - log_gdp[None, :]) / 4
        for k, code in enumerate(BASKETS):
            shock = shocks[j, :, k]
            overlap = np.minimum(np.abs(shock[:, None]), np.abs(shock[None, :]))
            fields["shared_" + code] = 10 * np.sign(shock[:, None]) * overlap
        values = np.stack(list(fields.values()), axis=2).astype(np.float32)
        values[0] = 0
        values[:, 0] = 0
        values[np.arange(len(countries)), np.arange(len(countries))] = 0
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite pair features in {year}")
        matrices.append(values)
        coverage[str(year)] = dict(trade_pairs=int((out > 0).sum()), aid_pairs=int((donor > 0).sum()),
                                   gdp_countries=int(np.isfinite(log_gdp).sum()),
                                   commodity_countries=int((shocks[j] != 0).any(1).sum()))
    return np.stack(matrices), list(fields), coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public inputs")
    sources = inputs(parser.parse_args().download)
    countries = json.loads((FEATURES / "econ_table.json").read_text())["countries"]
    values, names, coverage = build(countries)
    np.savez_compressed(FEATURES / "bilateral.npz", values=values, years=YEARS,
                        names=names, countries=countries)
    manifest = dict(sources=sources, features=names, coverage=coverage)
    (ROOT / "reports/bilateral_sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(values.shape, coverage)
