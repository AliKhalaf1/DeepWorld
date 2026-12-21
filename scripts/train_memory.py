"""Train an optional frozen-backbone residual. Run with python -X utf8 scripts/train_memory.py."""
import argparse
import json
import sys
import time
from pathlib import Path

SCRIPT_START = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from deepworld.config import _wrap, load_config, resolve_path, to_dict
from deepworld.data.dataset import load_dataset, split_by_time
from deepworld.data.graphs import add_inverse, build_graph, build_static_graph
from deepworld.evaluate import FILTERED_OUT, evaluate, prepare_days, rank_of, summarize
from deepworld.models.global_memory import Events, GlobalMemory, HistoricalIndex, economic_similarity
from deepworld.train import build_model, selected_indicators
from deepworld.utils import get_logger, make_run_dir, save_json, set_seed


DEFAULT_CONFIG = "configs/icews0515_global_memory.yaml"
GIB = 2**30
MIB = 2**20


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_run(preferred, mode=None):
    """A named ablation must use its own checkpoint, even if another run exists."""
    fallback = sorted(resolve_path("runs").glob("*ICEWS05-15*")) if mode is None else []
    for path in dict.fromkeys([preferred, *fallback]):
        metadata = "backbone.json" if (path / "backbone.json").is_file() else "results.json"
        if not all((path / f).is_file() for f in ("checkpoint.pt", "config.json", metadata)):
            continue
        cfg = _wrap(read_json(path / "config.json"))
        saved = read_json(path / metadata)
        if (cfg.dataset == "ICEWS05-15" and cfg.econ.mode == (mode or "on")
                and cfg.train.history_len == cfg.eval.history_len == 10 and cfg.eval.topk == 0
                and not cfg.eval.get("recurrence_fusion") and saved["config"] == cfg
                and (mode == "off" or saved["indicators"] == selected_indicators(cfg))):
            return path, cfg, saved
    raise FileNotFoundError(f"No compatible ICEWS05-15 checkpoint for {preferred} (econ={mode or 'on'})")


def load_frozen(path, cfg, saved, data, device):
    ckpt = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
    if ckpt["epoch"] != saved["best_epoch"]:
        raise ValueError("Checkpoint epoch differs from the completed run")
    model = build_model(cfg, data)
    expected = model.state_dict()
    for key in ("fusion.entity_country", "fusion.table", "fusion.country_perm"):
        if model.fusion is not None and not torch.equal(expected[key], ckpt["model"][key]):
            raise ValueError(f"Dataset/economic features do not match checkpoint: {key}")
    model.load_state_dict(ckpt["model"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def graph_window(prefix, data, device, length):
    return [build_graph(triples, data.num_entities, data.num_relations, time=t).to(device)
            for t, triples in split_by_time(prefix)[-length:]]


def evaluation_queries(targets, data):
    """Combine daily queries, translating filter indices to rows of the full split."""
    days = prepare_days(split_by_time(targets), data.num_entities, data.num_relations, "cpu")
    queries, times, rows, cols = [], [], [], []
    offset = 0
    for day in days:
        queries.append(day.queries)
        times.append(torch.full((len(day.queries),), day.time))
        row, col = day.ent_filter
        rows.append(row + offset)
        cols.append(col)
        offset += len(day.queries)
    return torch.cat(queries), torch.cat(times), (torch.cat(rows), torch.cat(cols))


class Cache:
    """Store one backbone state and one decoder vector per unique (subject, relation)."""

    @torch.no_grad()
    def __init__(self, model, data, static, prefix, targets, cfg, opt, device, evaluation=False):
        origin = int(prefix[-1, 3])
        if targets[:, 3].min() <= origin or np.any(np.diff(targets[:, 3]) < 0):
            raise ValueError("Targets must be chronological and strictly after history")
        window = graph_window(prefix, data, device, cfg.eval.history_len)
        states, _, self.rel = model(window, static)
        self.ent = model._norm(states[-1])
        self.candidates = self.ent.tanh()
        # scoring-time economic module of the backbone (pair_fusion.py / delta_fusion.py), if any: its bonus is
        # part of the frozen scores, as in model.predict; it reads the economy of the last history day (origin)
        self.pair, self.origin = getattr(model, "pair", None), origin
        self.econ = None
        fusion = model.fusion
        if fusion is not None and not fusion.country_only and opt.get("memory_econ", True):
            countries = fusion.country_perm[fusion.entity_country]
            self.econ = (countries, economic_similarity(fusion, origin))
        if evaluation:
            triples, times, self.filters = evaluation_queries(targets, data)
        else:
            triples = add_inverse(torch.from_numpy(targets[:, :3]).long(), data.num_relations)
            times = torch.from_numpy(targets[:, 3]).repeat(2)

        self.triples = triples
        self.horizon = times - origin
        unique, inverse = np.unique(triples[:, :2].numpy(), axis=0, return_inverse=True)
        self.inverse = torch.from_numpy(inverse.reshape(-1))
        self.queries = torch.from_numpy(unique)
        index = HistoricalIndex(prefix, origin + 1, data.num_entities, data.num_relations)
        self.events = index.retrieve(unique, opt.events)
        if evaluation:
            self.repeated = torch.from_numpy(index.repeated(triples.numpy()))

        decoder = model.entity_decoder
        # A one-row cache chunk still needs the same batch norm as a full day.
        self.encoded = torch.cat([
            decoder._encode(self.candidates[q[:, 0]], self.rel[q[:, 1]], always_bn2=True)
            for q in self.queries.to(device).split(opt.batch_size)
        ])

    def move(self, device):
        self.device = torch.device(device)
        for name in ("ent", "rel", "candidates", "encoded", "queries", "inverse", "horizon"):
            setattr(self, name, getattr(self, name).to(device))
        self.events = Events(*(x.to(device) for x in self.events))
        if self.econ is not None:
            self.econ = tuple(x.to(device) for x in self.econ)
        self.labels = self.triples[:, 2].to(device)
        return self

    def scores(self, rows, memory=None):
        idx = self.inverse[rows]
        base = self.encoded[idx] @ self.candidates.T
        if self.pair is not None:
            with torch.no_grad():
                base = base + self.pair(self.queries[idx], self.origin)
        if memory is None:
            return base
        with torch.autocast("cuda", enabled=memory.training and base.is_cuda):
            return memory(base, self.ent, self.rel, self.queries[idx], self.horizon[rows],
                          self.events.select(idx), self.econ)


@torch.no_grad()
def measure(cache, batch, memory=None, frequency=None, *, filtered=True, alpha=0.3):
    """Rank all entities, optionally excluding other correct answers on the same day."""
    if memory is not None:
        memory.eval()
    ranks = []
    if filtered:
        rows, cols = cache.filters
    for start in range(0, len(cache.triples), batch):
        sl = slice(start, start + batch)
        scores = cache.scores(sl, memory)
        if frequency is not None:
            model, counts = frequency
            weights = model._get_recurrence_weights(counts, cache.triples[sl], scores)
            scores = model._fuse_scores(scores, weights, alpha)
        if filtered:
            left, right = np.searchsorted(rows.numpy(), [start, start + batch])
            scores[rows[left:right] - start, cols[left:right]] = FILTERED_OUT
        ranks.append(rank_of(scores, cache.labels[sl]))
    ranks = torch.cat(ranks).cpu()
    result = {}
    for name, part in (("all", ranks), ("repeated", ranks[cache.repeated]), ("unseen", ranks[~cache.repeated])):
        result[name] = {"queries": len(part), **(summarize(part) if len(part) else {})}
    return result


def training_windows(train, opt):
    rng = np.random.default_rng(opt.seed)
    last_cutoff = int(train[-1, 3]) + 1 - opt.horizon_days
    for cutoff in np.linspace(last_cutoff // 3, last_cutoff, opt.cutoffs, dtype=int):
        i, j = np.searchsorted(train[:, 3], [cutoff, cutoff + opt.horizon_days])
        n = min(j - i, opt.examples_per_cutoff // 2)
        sample = rng.choice(j - i, n, replace=False) + i
        yield train[:i], train[np.sort(sample)]


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def peak():
    return torch.cuda.max_memory_allocated() / MIB if torch.cuda.is_available() else 0


def training_batches(caches, device, batch_size):
    """Shuffle cutoffs and queries, keeping at most one offloaded cache on the GPU."""
    for i in np.random.permutation(len(caches)):
        cache = caches[i]
        previous = cache.device
        if previous != device:
            cache.move(device)
        try:
            order = torch.randperm(len(cache.labels), device=device)
            for rows in order.split(batch_size):
                yield cache, rows
        finally:
            if previous != device:
                cache.move(previous)


def fit(caches, valid, memory, opt, folder, report, log, deadline):
    """Fit until patience runs out or the time reserved for testing begins."""
    optimizer = torch.optim.AdamW(memory.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=valid.ent.is_cuda)
    checkpoint = folder / "memory.pt"
    best, best_epoch = -1, 0
    batch_limit = None
    validation_time = 2 * report["valid_baseline_seconds"]

    for epoch in range(1, opt.epochs + 1):
        memory.train()
        start = now()
        loss_sum = 0
        batches = training_batches(caches, valid.device, opt.batch_size)
        for step, (cache, rows) in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(cache.scores(rows, memory), cache.labels[rows])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(memory.parameters(), opt.grad_norm)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()

            if epoch == 1 and step == 5:
                elapsed = now() - start
                report["first_five_seconds"] = elapsed
                log.info("First five batches %.3fs, peak %.1f MiB", elapsed, peak())
                # Leave room for two epochs and their validation passes.
                per_epoch = (deadline - now()) / 2 - validation_time
                batch_limit = max(step, int(per_epoch * step / elapsed))
            if step == batch_limit or (step % 25 == 0 and now() + validation_time >= deadline):
                break
        batches.close()

        trained = now()
        metrics = measure(valid, opt.batch_size, memory)
        finished = now()
        score = metrics["all"]["mrr"]
        if score > best:
            best, best_epoch = score, epoch
            torch.save({"memory": memory.state_dict(), "epoch": epoch, "settings": to_dict(opt),
                        "backbone": report["backbone"]}, checkpoint)

        row = dict(epoch=epoch, batches=step, loss=float(loss_sum / step), valid=metrics,
                   train_seconds=trained - start, eval_seconds=finished - trained, peak_mib=peak())
        report["epochs"].append(row)
        duration = finished - start
        log.info("Epoch %d, filtered validation MRR %.4f, %.1fs, peak %.1f MiB",
                 epoch, 100 * score, duration, peak())
        if epoch - best_epoch >= opt.patience or finished + 1.2 * duration > deadline:
            break

    report["best_epoch"] = best_epoch
    report["train_seconds"] = sum(row["train_seconds"] for row in report["epochs"])
    report["validation_seconds"] = sum(row["eval_seconds"] for row in report["epochs"])
    report["valid_memory"] = report["epochs"][best_epoch - 1]["valid"]
    saved = torch.load(checkpoint, map_location=valid.device, weights_only=True)
    memory.load_state_dict(saved["memory"])
    memory.eval()


def compare(metrics, baseline):
    delta = metrics["all"]["mrr"] - baseline["all"]["mrr"]
    metrics.update(delta_points=100 * delta, relative_percent=100 * delta / baseline["all"]["mrr"])


def run(opt, backbone, started):
    deadline = started + opt.budget_seconds
    set_seed(opt.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    free, total = torch.cuda.mem_get_info() if device.type == "cuda" else (0, 0)
    gpu = torch.cuda.get_device_name() if total else "CPU"
    print(f"{gpu}, {free / MIB:.0f} of {total / MIB:.0f} MiB free", flush=True)
    path, cfg, saved = find_run(resolve_path(backbone), opt.get("backbone_mode"))
    max_batch = 256 if free >= 3 * GIB else 128 if free >= GIB else 64
    opt.batch_size = min(opt.batch_size, max_batch)
    data = load_dataset(resolve_path(cfg.data_dir), cfg.dataset)
    model = load_frozen(path, cfg, saved, data, device)
    static = build_static_graph(data).to(device) if cfg.model.use_static else None
    memory = GlobalMemory(cfg.model.dim, **opt.attention).to(device)
    tag = "global_memory" if opt.get("memory_econ", True) else "graph_memory"
    folder = make_run_dir(resolve_path(opt.get("runs_dir", cfg.runs_dir)),
                          opt.get("output_name", f"{tag}_{path.name}"))
    opt.backbone = str(path)
    log = get_logger(folder)
    log.info("Frozen run %s epoch %d, output %s", path, saved["best_epoch"], folder)
    params = sum(p.numel() for p in memory.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters())
    report = dict(backbone=str(path), backbone_epoch=saved["best_epoch"], config=to_dict(cfg),
                  settings=to_dict(opt), gpu=gpu,
                  free_mib=free / MIB, total_mib=total / MIB, torch=str(torch.__version__),
                  frozen=frozen, trainable=params, increase_percent=100 * params / frozen,
                  epochs=[], cpu_cache=free < 3 * GIB, cutoffs=[])

    def cache(history, targets, evaluation=False):
        return Cache(model, data, static, history, targets, cfg, opt, device, evaluation)

    def timed(name, split, **kwargs):
        start = now()
        report[name] = measure(split, opt.batch_size, **kwargs)
        report[name + "_seconds"] = now() - start
        log.info("%s MRR %.4f in %.2fs, %.1fs elapsed, peak %.1f MiB", name,
                 100 * report[name]["all"]["mrr"], report[name + "_seconds"], now() - started, peak())

    def save(status):
        report.update(status=status, elapsed_seconds=now() - started, peak_mib=peak())
        save_json(report, folder / "results.json")
        log.info("%s, %.1fs elapsed, peak %.1f MiB", status, report["elapsed_seconds"], peak())

    valid = cache(data.train, data.valid, True).move(device)
    timed("valid_baseline", valid)
    memory.eval()
    with torch.no_grad():
        sl = slice(0, opt.batch_size)
        torch.testing.assert_close(valid.scores(sl, memory), valid.scores(sl), rtol=0, atol=0)
    reserve = max(90, 6 * report["valid_baseline_seconds"] + (now() - started))
    train_until = deadline - reserve
    caches = []
    start = now()
    for prefix, targets in training_windows(data.train, opt):
        caches.append(cache(prefix, targets).move("cpu" if report["cpu_cache"] else device))
        report["cutoffs"].append(dict(origin=int(prefix[-1, 3]), queries=len(caches[-1].triples)))
        elapsed = now() - start
        if now() + 3 * elapsed >= train_until:
            break
    report["train_cache_seconds"] = now() - start
    log.info("Cached %d training origins, %.1fs elapsed, peak %.1f MiB", len(caches), now() - started, peak())
    if now() >= train_until:
        return save("Preliminary validation baseline only")
    fit(caches, valid, memory, opt, folder, report, log, train_until)
    compare(report["valid_memory"], report["valid_baseline"])
    save("Preliminary validation only")
    del caches, valid
    if now() > train_until:
        return

    # No test observations or test performance enter fitting or model selection.
    history = np.concatenate((data.train, data.valid))
    if "test" in saved:
        expected = saved["test"]["multi_step"]["ent_filter_mrr"]
    else:
        # Independently verify a fresh checkpoint with the unmodified day-by-day evaluator.
        start = now()
        window = graph_window(history, data, device, cfg.eval.history_len)
        days = prepare_days(split_by_time(data.test), data.num_entities, data.num_relations, device)
        original = evaluate(model, window, days, static, cfg.eval.history_len, data.num_entities,
                            data.num_relations, multi_step=True, topk=0)
        report["original_test"] = original
        report["original_seconds"] = now() - start
        expected = original["ent_filter_mrr"]
        log.info("Original evaluator MRR %.4f in %.2fs", 100 * expected, report["original_seconds"])
        del days, window
    test = cache(history, data.test, True).move(device)
    timed("test_baseline", test)
    report["baseline_error_points"] = 100 * abs(expected - report["test_baseline"]["all"]["mrr"])
    if report["baseline_error_points"] > 0.01:
        save("Baseline mismatch, comparison invalid")
        raise RuntimeError("Disabled-memory MRR differs from reference by over 0.01 points")
    timed("test_memory", test, memory=memory)
    compare(report["test_memory"], report["test_baseline"])
    timed("test_baseline_raw", test, filtered=False)
    timed("test_memory_raw", test, memory=memory, filtered=False)
    compare(report["test_memory_raw"], report["test_baseline_raw"])
    save("Complete baseline and memory")
    if opt.compare_frequency and now() < train_until:
        start = now()
        graphs = (build_graph(tr, data.num_entities, data.num_relations, with_pairs=False, time=t)
                  for t, tr in split_by_time(history))
        counts, _ = model.build_recurrence_index(graphs, data.num_relations)
        report["frequency_index_seconds"] = now() - start
        timed("test_frequency", test, frequency=(model, counts))
        compare(report["test_frequency"], report["test_baseline"])
    save("Complete")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--backbone", help="Directory with checkpoint.pt and run metadata")
    parser.add_argument("--budget-seconds", type=int)
    args = parser.parse_args()
    opt = load_config(resolve_path(args.config))
    if args.budget_seconds is not None:
        opt.budget_seconds = args.budget_seconds
    run(opt, args.backbone or opt.backbone, SCRIPT_START)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        sys.exit(str(exc))
