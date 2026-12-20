"""Download the raw economic data listed in configs/indicators.yaml into datasets/econ/raw/.

Only small slices are fetched (the chosen indicators, all countries, 2000-2018).
Files that already exist are skipped, so the script can be re-run after a dropped connection.

  python scripts/download_econ.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

RAW = ROOT / "datasets" / "econ" / "raw"
FIRST_YEAR, LAST_YEAR = 2000, 2018
WEO_URL = "https://www.imf.org/external/pubs/ft/weo/data/weohistorical.xlsx"
IMF_URL = ("https://api.imf.org/external/sdmx/2.1/data/IMF.STA,{flow}/.{key}"
           "?startPeriod={y0}-01&endPeriod={y1}-12&detail=dataonly")
WDI_URL = ("https://api.worldbank.org/v2/country/all/indicator/{code}"
           "?format=json&date={y0}:{y1}&per_page=20000")


def fetch(url, headers=None, tries=6):
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "deepworld-research", **(headers or {})})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # network hiccups: retry with backoff
            print(f"    attempt {attempt} failed: {e}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {url}")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)  # only complete files get the final name


def main():
    catalogue = yaml.safe_load((ROOT / "configs" / "indicators.yaml").read_text(encoding="utf-8"))
    for name, spec in catalogue.items():
        if spec["source"] == "wdi":
            path = RAW / "wdi" / f"{spec['code']}.json"
            if path.exists():
                continue
            print(f"WDI {spec['code']} ({name})")
            data = json.loads(fetch(WDI_URL.format(code=spec["code"], y0=FIRST_YEAR, y1=LAST_YEAR)))
            meta, rows = data[0], data[1]
            assert meta["pages"] == 1, f"{spec['code']}: more than one page ({meta})"
            save(path, json.dumps(rows).encode("utf-8"))
        elif spec["source"] == "imf":
            path = RAW / "imf" / f"{spec['dataflow']}_{spec['key']}.csv"
            if path.exists():
                continue
            print(f"IMF {spec['dataflow']} {spec['key']} ({name})")
            url = IMF_URL.format(flow=spec["dataflow"], key=spec["key"], y0=FIRST_YEAR - 1, y1=LAST_YEAR)
            save(path, fetch(url, {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}))
        elif spec["source"] == "weo":
            path = RAW / "weo" / "weohistorical.xlsx"
            if not path.exists():
                print("WEO historical forecasts")
                save(path, fetch(WEO_URL))
    print("done:", sorted(str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
