"""Economic features as of one forecast origin, shared across all target dates."""
import csv
import re
from datetime import date

import numpy as np
import torch

from .econ_table import load_table
from ..models.fusion import derangement

# Coarse roles from the actor label, excluding country suffixes. Named individuals
# with no role in the label still have their own learned graph representation.
ROLES = [
    r"protest|demonstrat|activist|dissident|striker|labor union",
    r"military|armed forces|army|troops|navy|soldier|defen[cs]e",
    r"police|security forces|law enforcement",
    r"central bank|bank|financial|treasury",
    r"business|company|corporat|industr|trade union|employer",
    r"government|minister|president|parliament|legislat|official",
    r"humanitarian|red cross|united nations|world fund|ngo",
    r"citizen|civilian|resident|student|worker|refugee",
    r"rebel|militia|insurgent|terrorist|guerrilla",
    r"journalist|newspaper|media|reporter",
]


def role(name):
    label = name.split("(")[0].replace("_", " ").lower()
    return next((i for i, pattern in enumerate(ROLES, 1) if re.search(pattern, label)), 0)


def month_rows(dates, origin, months=12):
    """Current published row and preceding month-ends, oldest first."""
    current = date.fromisoformat(dates[origin])
    index = current.year * 12 + current.month - 1
    starts = [date(m // 12, m % 12 + 1, 1).isoformat() for m in range(index - months + 2, index + 1)]
    rows = np.searchsorted(dates[:origin + 1], starts) - 1
    if len(rows) and rows[0] < 0:
        raise ValueError("Insufficient history for the requested window")
    return np.append(rows, origin)


def snapshot(table, bilateral, origin):
    dates = table["dates"]
    rows = month_rows(dates, origin)
    values, missing = (table[k][rows] for k in ("values", "missing"))
    change = np.zeros_like(values)
    change[1:] = np.diff(values, axis=0) * (1 - missing[1:]) * (1 - missing[:-1])
    history = np.concatenate([values, missing, change], axis=2)
    history[:, 0] = 0
    # Full calendar year y is eligible only from January of y+2.
    year = int(dates[origin][:4]) - 2
    idx = np.searchsorted(bilateral["years"], year, side="right") - 1
    if idx < 0:
        raise ValueError("No released bilateral observations")
    return history, bilateral["values"][idx], int(bilateral["years"][idx])


class EconomicInputs:
    def __init__(self, folder, data, device):
        self.table = load_table(folder / "econ_table.npz")
        with np.load(folder / "bilateral.npz") as a:
            self.bilateral = dict(a)
        codes = self.table["countries"]
        if self.bilateral["countries"].tolist() != codes:
            raise ValueError("Economic tables use different country indices")
        with (folder / "entity_country.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if [r["entity_name"] for r in rows] != data.entity_names:
            raise ValueError("Actor order differs from the economic lookup")
        index = {code: i for i, code in enumerate(codes)}
        self.country = torch.tensor([index.get(r["iso3"], 0) for r in rows], device=device)
        self.roles = torch.tensor([role(name) for name in data.entity_names], device=device)
        self.permutation = torch.tensor([0, *derangement(len(codes) - 1, 12345)], device=device)
        self.names = self.bilateral["names"].tolist()
        self.cache = {}

    def at(self, day):
        if day not in self.cache:
            i = int(np.searchsorted(self.table["times"], day, side="right")) - 1
            if i < 0 or self.table["times"][i] != day:
                raise ValueError(f"No economic table for origin {day}")
            history, pairs, year = snapshot(self.table, self.bilateral, i)
            self.cache[day] = (torch.as_tensor(history, device=self.country.device),
                               torch.as_tensor(pairs, device=self.country.device), year)
        return self.cache[day]
