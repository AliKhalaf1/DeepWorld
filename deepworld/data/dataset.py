"""Load a temporal knowledge graph in the RE-GCN file format.

Each dataset folder holds:
  entity2id.txt, relation2id.txt   name <TAB> id
  train.txt, valid.txt, test.txt   subject <TAB> relation <TAB> object <TAB> time [<TAB> unused]
  e-w-graph.txt                    static entity-word graph (built here if missing)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TKGDataset:
    name: str
    entity_names: list
    relation_names: list
    train: np.ndarray  # (N, 4): subject, relation, object, time
    valid: np.ndarray
    test: np.ndarray
    static_triples: np.ndarray  # (M, 3): entity, static relation, word
    num_words: int
    num_static_rels: int

    @property
    def num_entities(self):
        return len(self.entity_names)

    @property
    def num_relations(self):
        return len(self.relation_names)


def _read_vocab(path):
    names = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            name, idx = line.strip().split("\t")
            names[int(idx)] = name
    return [names[i] for i in range(len(names))]


def _read_quads(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            rows.append([int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])])
    return np.array(rows, dtype=np.int64)


def _split_name(name):
    """'Police (Australia)' -> ('Police', 'Australia'); 'North Korea' -> None."""
    if "(" in name and ")" in name:
        return name[: name.find("(")].strip(), name[name.find("(") + 1 : name.find(")")]
    return None


def build_word_graph(entity_names):
    """Same rule as RE-GCN's ent2word.py, but with a deterministic word order.

    relation 0: entity isA <type word>, 1: entity belongs to <country word>, 2: entity is its own word.
    """
    words = set()
    for name in entity_names:
        parts = _split_name(name)
        words.update(parts if parts else [name])
    word2id = {w: i for i, w in enumerate(sorted(words))}
    triples = []
    for eid, name in enumerate(entity_names):
        parts = _split_name(name)
        if parts:
            triples.append([eid, 0, word2id[parts[0]]])
            triples.append([eid, 1, word2id[parts[1]]])
        else:
            triples.append([eid, 2, word2id[name]])
    return np.array(triples, dtype=np.int64)


def load_dataset(data_dir, name):
    folder = Path(data_dir) / name
    entity_names = _read_vocab(folder / "entity2id.txt")
    relation_names = _read_vocab(folder / "relation2id.txt")

    static_path = folder / "e-w-graph.txt"
    if static_path.exists():  # reuse the file RE-GCN's ent2word.py wrote (keeps results comparable)
        static = np.loadtxt(static_path, dtype=np.int64, delimiter="\t", ndmin=2)
    else:
        static = build_word_graph(entity_names)

    return TKGDataset(
        name=name,
        entity_names=entity_names,
        relation_names=relation_names,
        train=_read_quads(folder / "train.txt"),
        valid=_read_quads(folder / "valid.txt"),
        test=_read_quads(folder / "test.txt"),
        static_triples=static,
        num_words=len(np.unique(static[:, 2])),
        num_static_rels=len(np.unique(static[:, 1])),
    )


def split_by_time(quads):
    """Group events into days (snapshots). Returns a list of (time, array of (subject, relation, object))."""
    snapshots = []
    times = quads[:, 3]
    boundaries = np.flatnonzero(np.diff(times)) + 1  # files are sorted by time
    for chunk in np.split(quads, boundaries):
        snapshots.append((int(chunk[0, 3]), chunk[:, :3].copy()))
    return snapshots
