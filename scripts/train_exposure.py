"""Fit economic decoders on a frozen, ten-epoch ICEWS05-15 RE-GCN."""
import argparse
import copy
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from deepworld.config import load_config, resolve_path
from deepworld.data.dataset import load_dataset
from deepworld.data.graphs import add_inverse, build_static_graph
from deepworld.evaluate import FILTERED_OUT, rank_of, summarize
from deepworld.features.exposure import EconomicInputs
from deepworld.models.exposure import EconomicDecoder, VARIANTS
from deepworld.utils import save_json, set_seed
from scripts.train_memory import (DEFAULT_CONFIG, evaluation_queries, find_run, graph_window,
                                  load_frozen, training_windows)

BATCH = 512
EPOCHS = 5
PATIENCE = 2


class Window:
    """One fixed graph state. All labels and rank filters stay outside the decoder."""

    @torch.no_grad()
    def __init__(self, model, data, static, prefix, target, evaluation=False):
        self.day = int(prefix[-1, 3])
        if self.day >= target[:, 3].min():
            raise ValueError("Overlapping prefix and targets")
        device = static.src.device
        history = graph_window(prefix, data, device, 10)
        states, _, self.rel = model(history, static)
        self.ent = model._norm(states[-1])
        self.candidates = self.ent.tanh()
        if evaluation:
            triples, _, (rows, cols) = evaluation_queries(target, data)
            self.filters = []
            for start in range(0, len(triples), BATCH):
                i, j = np.searchsorted(rows.numpy(), (start, start + BATCH))
                self.filters.append(((rows[i:j] - start).to(device), cols[i:j].to(device)))
        else:
            triples = add_inverse(torch.as_tensor(target[:, :3]).long(), data.num_relations)
        self.queries = triples[:, :2].to(device)
        self.labels = triples[:, 2].to(device)
        unique, ix = np.unique(triples[:, :2].numpy(), axis=0, return_inverse=True)
        self.inverse = torch.from_numpy(ix.reshape(-1)).to(device)
        self.encoded = torch.cat([
            model.entity_decoder._encode(self.candidates[q[:, 0]], self.rel[q[:, 1]], always_bn2=True)
            for q in torch.from_numpy(unique).to(device).split(BATCH)
        ])

    def scores(self, idx, net, inputs, features):
        base = self.encoded[self.inverse[idx]] @ self.candidates.T
        if net is None:
            return base
        return base + net(self.ent, self.rel, self.queries[idx], inputs, features)


@torch.no_grad()
def evaluate(window, inputs, first, net=None, groups=None, *, filtered=True):
    features = None
    if net is not None:
        net.eval()
        features = net.prepare(inputs, window.day, first)
    ranks = []
    for i, (rows, cols) in enumerate(window.filters):
        idx = slice(i * BATCH, (i + 1) * BATCH)
        y = window.scores(idx, net, inputs, features)
        if filtered:
            y[rows, cols] = FILTERED_OUT
        labels = window.labels[idx]
        # Count strictly higher scores during validation. Test uses the
        # repository evaluator's sort, including its treatment of ties.
        if groups is None:
            ranks.append(1 + (y > y.gather(1, labels[:, None])).sum(1))
        else:
            ranks.append(rank_of(y, labels))
    ranks = torch.cat(ranks)
    if groups is None:
        return summarize(ranks)["mrr"]
    return {name: dict(queries=len(ranks[mask]), **summarize(ranks[mask]))
            for name, mask in groups.items()}


def groups_for_test(test, inputs, prefix, relations):
    known = add_inverse(torch.as_tensor(prefix[:, :3]).long(), relations)
    actors = len(inputs.country)

    def key(sub, rel, obj):
        return (sub * (2 * relations) + rel) * actors + obj

    s, r = test.queries.T
    repeated = np.isin(key(s, r, test.labels).cpu().numpy(), key(*known.T).numpy())
    repeated = torch.from_numpy(repeated).to(s.device)
    a, b = inputs.country[s], inputs.country[test.labels]
    mapped = (a > 0) & (b > 0)
    return dict(all=slice(None), repeated=repeated, unseen=~repeated,
                domestic=mapped & (a == b), international=mapped & (a != b), unmapped=~mapped)


def fit(variant, train, valid, inputs, seed):
    set_seed(seed)
    net = EconomicDecoder(variant, inputs).to(inputs.country.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-5)
    first = train[0].day
    features = [net.prepare(inputs, w.day, first) for w in train]
    best, history, selected = -1, [], None
    # All variants see the same example order regardless of parameter count.
    rng = np.random.default_rng(seed)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for i in rng.permutation(len(train)):
            w = train[i]
            indices = torch.from_numpy(rng.permutation(len(w.labels))).to(w.labels.device)
            for idx in indices.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                logits = w.scores(idx, net, inputs, features[i])
                loss = F.cross_entropy(logits, w.labels[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
        score = evaluate(valid, inputs, first, net)
        history.append(score)
        print(seed, variant, epoch, "validation", round(100 * score, 4), flush=True)
        if not np.isfinite(score):
            raise ValueError("Non-finite validation score")
        if score > best:
            best, best_epoch, selected = score, epoch, copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(selected)
    return net, history, best_epoch


def run(seed, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt = load_config(resolve_path(DEFAULT_CONFIG))
    opt.seed = seed
    tag = f"ablation_ICEWS05-15_his10_lr0.001_econ-off_seed{seed}"
    folder, cfg, saved = find_run(args.backbones / tag, "off")
    if cfg.seed != seed or [e["steps"] for e in saved["history"]] != [3242] * 10:
        raise ValueError("Expected a matched ten-epoch backbone")
    with (folder / "checkpoint.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    data = load_dataset(resolve_path(cfg.data_dir), cfg.dataset)
    inputs = EconomicInputs(resolve_path(cfg.econ.features_dir) / cfg.dataset, data, device)
    static = build_static_graph(data).to(device)
    model = load_frozen(folder, cfg, saved, data, device)
    train = [Window(model, data, static, p, t) for p, t in training_windows(data.train, opt)]
    valid = Window(model, data, static, data.train, data.valid, True)
    prefix = np.concatenate([data.train, data.valid])
    test = Window(model, data, static, prefix, data.test, True)
    groups = groups_for_test(test, inputs, prefix, data.num_relations)
    first = train[0].day
    for variant in (args.variants if args.skip_baseline else ["baseline", *args.variants]):
        out = args.out / f"{variant}_seed{seed}"
        if (out / "results.json").exists():
            raise FileExistsError(f"Choose a fresh --out to protect {out}")
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        if variant == "baseline":
            net, scores, epoch = None, [evaluate(valid, inputs, first)], 0
        else:
            net, scores, epoch = fit(variant, train, valid, inputs, seed)
            torch.save(net.state_dict(), out / "decoder.pt")
        metrics = evaluate(test, inputs, first, net, groups)
        report = dict(seed=seed, variant=variant, backbone=tag, checkpoint_sha256=digest,
                      origins=[w.day for w in train], train_examples=sum(len(w.labels) for w in train),
                      valid_origin=valid.day, test_origin=test.day,
                      feature_origin=first if net and net.spec.control == "static" else test.day,
                      national_origin=first if net and net.spec.control in ("static", "national_fixed") else test.day,
                      bilateral_origin=first if net and net.spec.control in ("static", "bilateral_fixed") else test.day,
                      best_epoch=epoch, validation_mrr=scores, test=metrics,
                      parameters=sum(p.numel() for p in net.parameters()) if net else 0,
                      seconds=round(time.perf_counter() - start, 2), torch=str(torch.__version__),
                      device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu")
        save_json(report, out / "results.json")
        print(seed, variant, "test", round(100 * metrics["all"]["mrr"], 4),
              report["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--skip-baseline", action="store_true", help="Add variants to a directory with a baseline")
    parser.add_argument("--backbones", type=Path, default=resolve_path("runs"))
    parser.add_argument("--out", type=Path, default=resolve_path("runs/exposure"))
    args = parser.parse_args()
    for seed in args.seeds:
        run(seed, args)
