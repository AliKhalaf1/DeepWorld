"""Map each ICEWS entity to an ISO-3166 alpha-3 country code (or 'unknown').

Rules, in order (the rule used is recorded per entity in `source`):
  1. Bracket form 'X (Y)': Y is the country if Y is a country name         -> source 'bracket'
     e.g. 'Police (Philippines)' -> PHL
  2. Otherwise Y is looked up in the ICEWS actor dictionary              -> 'bracket_dictionary'
     e.g. 'Member (Bulgarian Socialist Party)' -> BGR
  3. Plain name that is itself a country name                            -> 'name'
     e.g. 'North Korea' -> PRK
  4. Plain name looked up in the ICEWS actor dictionary (name, then alias) -> 'dictionary'
     e.g. 'Xi Jinping' -> CHN, 'Philippine National Police' -> PHL
Unknown (index 0) when:
  - the name is a generic ICEWS role ('Parliament', 'Police', ...)        -> 'generic'
  - the dictionary gives several countries for the name (namesakes)       -> 'ambiguous'
  - the dictionary country is not a country (IGOs, NGOs, regions, ...)    -> 'not_a_country'
  - nothing matches                                                       -> 'not_found'
Country names are converted with country_converter, but ONLY for names known to be countries
(dictionary country values + the reviewed list below); the library is never applied to arbitrary text.

Source: ICEWS Dictionaries, Harvard Dataverse doi:10.7910/DVN/28118
(icews.actors.20181119.tab, icews.agents.20140112.csv).
"""
import csv
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = 0

# Country names that appear in ICEWS but are not dictionary country values, or are misspelled
# there; reviewed by hand. Regions ('Africa', 'Middle East', 'Persian Gulf', ...) are deliberately absent.
MANUAL_COUNTRY_NAMES = {
    "russia": "RUS",
    "palestinian territory, occupied": "PSE",
    "holy see vatican city state": "VAT",
    "holy see (vatican city state)": "VAT",
    "solomon islands": "SLB",
    "cook islands": "COK",
    "falkland islands malvinas": "FLK",
    "falkland islands (malvinas)": "FLK",
    "malvinas": "FLK",
    "virgin islands, u.s.": "VIR",
    "virgin islands, british": "VGB",
    "saint helena": "SHN",
    "saint helen": "SHN",      # dictionary spelling
    "kiribati": "KIR",
    "kirabati": "KIR",         # dictionary spelling
    "wallis and futuna": "WLF",
    "xinjianguyghur": "CHN",   # ICEWS05-15 spelling of the Xinjiang Uyghur region of China
}

# Dictionary 'Country' values that are not countries (or are no longer one).
NOT_COUNTRIES = {
    "international", "international government organizations", "international militarized groups",
    "multi-national corporations", "non-governmental organizations", "latin america", "north america",
    "netherlands antilles", "virgin island",
}


def _norm(text):
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().lower()


def bracket_target(name):
    """Text of the last balanced (...) group at the end of the name, else None.
    'Citizen (Holy See (Vatican City State))' -> 'Holy See (Vatican City State)'."""
    name = name.replace("_", " ").strip()
    if not name.endswith(")"):
        return None
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        if name[i] == ")":
            depth += 1
        elif name[i] == "(":
            depth -= 1
            if depth == 0:
                return name[i + 1:-1].strip()
    return None


class ActorDictionary:
    def __init__(self, folder):
        folder = Path(folder)
        actors = pd.read_csv(folder / "icews.actors.20181119.tab", dtype=str, keep_default_na=False)
        agents = pd.read_csv(folder / "icews.agents.20140112.csv", dtype=str, keep_default_na=False)

        self.name_to_countries = defaultdict(set)
        self.alias_to_countries = defaultdict(set)
        for country, name, aliases in zip(actors["Country"], actors["Actor Name"], actors["Aliases"]):
            self.name_to_countries[_norm(name)].add(country)
            for alias in aliases.split("||"):
                if alias.strip():
                    self.alias_to_countries[_norm(alias)].add(country)

        self.generic = set()
        for name, aliases in zip(agents["Agent Name"], agents["Aliases"]):
            self.generic.add(_norm(name))
            self.generic.update(_norm(a) for a in aliases.split("||") if a.strip())

        import country_converter as coco
        logging.getLogger("country_converter").setLevel(logging.ERROR)
        converter = coco.CountryConverter()
        valid = set(converter.data["ISO3"])
        self.country_iso = dict(MANUAL_COUNTRY_NAMES)
        for country in sorted(set(actors["Country"])):
            key = _norm(country)
            if key in NOT_COUNTRIES or key in self.country_iso:
                continue
            iso = converter.convert(country, to="ISO3", not_found=None)
            if iso not in valid:
                raise ValueError(f"Unreviewed dictionary country without ISO code: {country!r}")
            self.country_iso[key] = iso

    def country_name_to_iso(self, text):
        return self.country_iso.get(_norm(text))

    def lookup_actor(self, text):
        """Returns (iso or None, reason)."""
        key = _norm(text)
        countries = self.name_to_countries.get(key) or self.alias_to_countries.get(key)
        if not countries:
            return None, "not_found"
        if len(countries) > 1:
            return None, "ambiguous"
        iso = self.country_name_to_iso(next(iter(countries)))
        return (iso, "ok") if iso else (None, "not_a_country")


@dataclass
class CountryMap:
    countries: list             # index 0 = '<unknown>', then ISO codes sorted
    entity_country: np.ndarray  # (num_entities,) index into `countries`
    entity_iso: list            # ISO code or '' per entity
    source: list                # rule used per entity

    def coverage(self):
        known = int((self.entity_country != UNKNOWN).sum())
        return {"entities": len(self.entity_country), "mapped": known,
                "mapped_share": known / len(self.entity_country), "countries": len(self.countries) - 1,
                "by_source": dict(Counter(self.source))}

    def event_coverage(self, quads):
        """Share of events whose subject / object / either has a country."""
        known = self.entity_country != UNKNOWN
        s, o = known[quads[:, 0]], known[quads[:, 2]]
        return {"subject": float(s.mean()), "object": float(o.mean()), "either": float((s | o).mean()),
                "both": float((s & o).mean())}

    def top_countries(self, n=10):
        counts = Counter(i for i in self.entity_iso if i)
        return counts.most_common(n)

    def save_csv(self, path, entity_names):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["entity_id", "entity_name", "iso3", "source"])
            for eid, (name, iso, src) in enumerate(zip(entity_names, self.entity_iso, self.source)):
                w.writerow([eid, name, iso, src])


def build_country_map(entity_names, dictionary_dir):
    d = ActorDictionary(dictionary_dir)
    isos, sources = [], []
    for name in entity_names:
        target = bracket_target(name)
        if target is not None:
            iso = d.country_name_to_iso(target)
            if iso:
                src = "bracket"
            elif _norm(target) in d.generic:
                src = "generic"
            else:
                iso, reason = d.lookup_actor(target)
                src = "bracket_dictionary" if iso else reason
        else:
            iso = d.country_name_to_iso(name)
            if iso:
                src = "name"
            elif _norm(name) in d.generic:
                src = "generic"
            else:
                iso, reason = d.lookup_actor(name)
                src = "dictionary" if iso else reason
        isos.append(iso or "")
        sources.append(src)

    countries = ["<unknown>"] + sorted({i for i in isos if i})
    index = {c: k for k, c in enumerate(countries)}
    entity_country = np.array([index[i] if i else UNKNOWN for i in isos], dtype=np.int64)
    return CountryMap(countries, entity_country, isos, sources)
