"""Train RE-GCN (optionally with economic features), keep the best checkpoint, then test it."""
import csv
import random
import time

import numpy as np
import torch
import yaml

from .config import resolve_path, to_dict
from .data.dataset import load_dataset, split_by_time
from .data.graphs import build_graph, build_static_graph
from .evaluate import evaluate, format_metrics, prepare_days
from .features.econ_table import load_table
from .models.fusion import EconFusion, derangement
from .models.pair_fusion import PairEconScorer
from .models.regcn import REGCN
from .utils import get_device, get_logger, make_run_dir, save_json, set_seed


ECON_MODES = ("off", "on", "shuffled")
# where the economy enters: entity = fusion.py inside the encoder (the original design, default);
# decoder = pair_fusion.py at the scoring step; both = the two together
ECON_WHERE = ("entity", "decoder", "both")
SHUFFLE_SEED = 12345  # fixed, so every seed / run uses the same country swap


def econ_where(cfg):
    where = cfg.econ.get("where") or "entity"  # configs and old runs without the key = original design
    if where not in ECON_WHERE:
        raise ValueError(f"econ.where must be one of {ECON_WHERE}")
    return where


def pair_same(cfg):
    """Whether pair_fusion.py gets the same-country flag (econ.pair_same, default true)."""
    same = cfg.econ.get("pair_same")
    return True if same is None else bool(same)


def selected_indicators(cfg):
    """Indicator names chosen by econ.indicators (explicit list) or econ.groups (e.g. [slow, fast])."""
    catalogue = yaml.safe_load(resolve_path(cfg.econ.catalogue).read_text(encoding="utf-8"))
    if cfg.econ.get("indicators"):
        unknown = [n for n in cfg.econ.indicators if n not in catalogue]
        if unknown:
            raise ValueError(f"Unknown indicators {unknown}; choose from {list(catalogue)}")
        return list(cfg.econ.indicators)
    groups = cfg.econ.get("groups") or ["slow", "fast"]
    names = [n for n, s in catalogue.items() if s["group"] in groups]
    if not names:
        raise ValueError(f"No indicators in groups {groups}")
    return names


def econ_tag(cfg):
    if cfg.econ.mode == "off":
        return "econ-off"
    where = econ_where(cfg)
    suffix = "" if where == "entity" else f"-{where}"  # original design keeps its old run names
    if where != "entity" and not pair_same(cfg):
        suffix += "-nosame"
    if cfg.econ.get("indicators"):
        return f"econ-{cfg.econ.mode}-{len(cfg.econ.indicators)}ind{suffix}"
    return f"econ-{cfg.econ.mode}-" + "+".join(cfg.econ.get("groups") or ["slow", "fast"]) + suffix


def run_name(cfg):
    rec = "_recfuse" if cfg.eval.get("recurrence_fusion") else ""
    return f"{cfg.name}_{cfg.dataset}_his{cfg.train.history_len}_lr{cfg.train.lr}_{econ_tag(cfg)}{rec}_seed{cfg.seed}"


def build_econ(cfg, data):
    """(EconFusion, PairEconScorer) for the selected indicators, each None where econ.where does not use it;
    (None, None) when econ.mode is 'off'."""
    if cfg.econ.mode not in ECON_MODES:
        raise ValueError(f"econ.mode must be one of {ECON_MODES}")
    if cfg.econ.mode == "off":
        return None, None
    where = econ_where(cfg)
    folder = resolve_path(cfg.econ.features_dir) / data.name
    table = load_table(folder / "econ_table.npz")
    names = selected_indicators(cfg)
    cols = [table["indicators"].index(n) for n in names]
    with open(folder / "entity_country.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["entity_name"] for r in rows] == data.entity_names, "entity_country.csv does not match the dataset"
    index = {iso: i for i, iso in enumerate(table["countries"])}
    entity_country = np.array([index[r["iso3"]] if r["iso3"] else 0 for r in rows])
    values, missing = table["values"][:, :, cols], table["missing"][:, :, cols]
    fusion = pair = None
    if where in ("entity", "both"):
        fusion = EconFusion(values, missing, entity_country, table["times"], cfg.model.dim, hidden=cfg.econ.hidden)
    if where in ("decoder", "both"):
        pair = PairEconScorer(values, missing, entity_country, table["times"], data.num_relations,
                              hidden=cfg.econ.get("pair_hidden") or 32, use_same=pair_same(cfg))
    if cfg.econ.mode == "shuffled":
        perm = derangement(len(table["countries"]) - 1, SHUFFLE_SEED)
        for module in (fusion, pair):
            if module is not None:
                module.set_country_permutation(perm)
    return fusion, pair


def econ_modules(model):
    """The model's economic modules that are in use (old fusion and/or decoder-side pair scorer)."""
    return [m for m in (model.fusion, getattr(model, "pair", None)) if m is not None]


def set_econ_permutation(model, perm):
    """Swap the countries' economic rows in every economic module (None = restore the true rows)."""
    for module in econ_modules(model):
        module.set_country_permutation(perm)


def shuffle_at_test(model):
    """Apply the fixed derangement used for the shuffle-at-test check."""
    n = len(econ_modules(model)[0].country_perm) - 1
    set_econ_permutation(model, derangement(n, SHUFFLE_SEED))


def build_model(cfg, data):
    m = cfg.model
    fusion, pair = build_econ(cfg, data)
    return REGCN(data.num_entities, data.num_relations, data.num_words, data.num_static_rels,
                 dim=m.dim, num_layers=m.num_layers, dropout=m.dropout, input_dropout=m.input_dropout,
                 hidden_dropout=m.hidden_dropout, feat_dropout=m.feat_dropout, self_loop=m.self_loop,
                 layer_norm=m.layer_norm, use_static=m.use_static, num_bases=m.num_bases,
                 static_weight=m.static_weight, angle=m.angle, discount=m.discount,
                 fusion=fusion, pair=pair)


def load_everything(cfg, device):
    """Dataset, daily graphs and evaluation days for all three splits."""
    data = load_dataset(resolve_path(cfg.data_dir), cfg.dataset)
    splits = {name: split_by_time(getattr(data, name)) for name in ("train", "valid", "test")}
    E, R = data.num_entities, data.num_relations
    train_graphs = [build_graph(tr, E, R, time=t).to(device) for t, tr in splits["train"]]
    valid_days = prepare_days(splits["valid"], E, R, device)
    test_days = prepare_days(splits["test"], E, R, device)
    static_graph = build_static_graph(data).to(device) if cfg.model.use_static else None
    return data, splits, train_graphs, valid_days, test_days, static_graph


def test_both_modes(model, cfg, data, history_graphs, test_days, static_graph):
    """Test in single- and multi-step mode. For econ 'on' models, also with the countries' features
    swapped at test time (same trained weights): a drop shows the model uses the right country's data.
    With recurrence fusion on, also test without it (same weights): the fusion ablation for free."""
    fused = bool(cfg.eval.get("recurrence_fusion"))
    common = dict(history_len=cfg.eval.history_len, num_entities=data.num_entities, num_rels=data.num_relations)

    def run(recurrence_fusion=fused):
        kw = dict(common, recurrence_fusion=recurrence_fusion)
        return {
            "single_step": evaluate(model, history_graphs, test_days, static_graph, **kw),
            "multi_step": evaluate(model, history_graphs, test_days, static_graph, multi_step=True,
                                   topk=cfg.eval.topk, **kw),
        }

    results = run()
    if fused:
        results.update({f"{k}_no_recurrence": v for k, v in run(recurrence_fusion=False).items()})
    if econ_modules(model) and cfg.econ.mode == "on":
        shuffle_at_test(model)
        results.update({f"{k}_shuffled_at_test": v for k, v in run().items()})
        set_econ_permutation(model, None)
    return results


def train(cfg):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    run_dir = resolve_path(cfg.runs_dir) / run_name(cfg)
    resume = cfg.train.get("resume") and (run_dir / "last.pt").exists()
    if not resume:
        run_dir = make_run_dir(resolve_path(cfg.runs_dir), run_name(cfg))
    log = get_logger(run_dir)
    save_json(to_dict(cfg), run_dir / "config.json")
    log.info(f"Run folder: {run_dir}" + (" (resuming)" if resume else ""))

    data, splits, train_graphs, valid_days, test_days, static_graph = load_everything(cfg, device)
    log.info(f"{data.name}: {data.num_entities} entities, {data.num_relations} relations, "
             f"days train/valid/test = {len(splits['train'])}/{len(splits['valid'])}/{len(splits['test'])}")

    model = build_model(cfg, data).to(device)
    t = cfg.train
    optimizer = torch.optim.Adam(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    train_targets = [torch.from_numpy(tr).long().to(device) for _, tr in splits["train"]]
    eval_args = dict(history_len=cfg.eval.history_len, num_entities=data.num_entities,
                     num_rels=data.num_relations, recurrence_fusion=bool(cfg.eval.get("recurrence_fusion")))

    best, best_epoch, history, start_epoch = -1.0, -1, [], 0
    ckpt_path, last_path = run_dir / "checkpoint.pt", run_dir / "last.pt"
    if resume:
        # ponytail: RNG states are not restored, so a resumed run is not bit-identical to an uninterrupted one
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best, best_epoch, history, start_epoch = state["best"], state["best_epoch"], state["history"], state["epoch"] + 1
        log.info(f"resumed after epoch {state['epoch']} (best {best:.4f} @ {best_epoch})")
    run_start = time.time()
    for epoch in range(start_epoch, t.epochs):
        model.train()
        start = time.time()
        if model.fusion is not None:
            model.fusion.reset_gate_stats()
        if model.pair is not None:
            model.pair.reset_stats()
        sums = {"total": 0.0, "ent": 0.0, "rel": 0.0, "static": 0.0}
        order = list(range(1, len(train_graphs)))  # day 0 has no history
        random.shuffle(order)
        for i in order:
            hist = train_graphs[max(0, i - t.history_len):i]
            parts = model.loss(hist, train_targets[i], static_graph)
            loss = t.task_weight * parts["ent"] + (1 - t.task_weight) * parts["rel"] + parts["static"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_norm)
            optimizer.step()
            sums["total"] += loss.item()
            for k in ("ent", "rel", "static"):
                sums[k] += parts[k].item()
        avg = {k: v / len(order) for k, v in sums.items()}

        row = {"epoch": epoch, "seconds": round(time.time() - start, 1), **{f"loss_{k}": v for k, v in avg.items()}}
        gate_txt = ""
        if model.fusion is not None:
            row["gate_mean"] = model.fusion.gate_mean()
            gate_txt = f" | econ gate {row['gate_mean']:.3f}"
        if model.pair is not None:
            row["pair_bonus_abs"] = model.pair.bonus_abs_mean()
            row["pair_gate_mean"] = float(model.pair.relation_gates().mean())
            gate_txt += f" | pair |bonus| {row['pair_bonus_abs']:.3f} gate {row['pair_gate_mean']:.3f}"
        if epoch % t.evaluate_every == 0:
            val = evaluate(model, train_graphs, valid_days, static_graph, **eval_args)
            row.update({f"valid_{k}": v for k, v in val.items()})
            score = val[t.select_metric]
            if score >= best:
                best, best_epoch = score, epoch
                torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
        history.append(row)
        log.info(f"epoch {epoch:3d} | loss {avg['total']:.4f} (ent {avg['ent']:.3f} rel {avg['rel']:.3f} "
                 f"static {avg['static']:.4f}) | valid {t.select_metric} {row.get(f'valid_{t.select_metric}', float('nan')):.4f} "
                 f"| best {best:.4f} @ {best_epoch}{gate_txt} | {row['seconds']}s")
        save_json(history, run_dir / "history.json")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "history": history}, last_path)
        patience = t.get("patience")
        if patience and epoch - best_epoch >= patience:
            log.info(f"early stop: no validation improvement for {patience} epochs")
            break
        max_hours = t.get("max_hours")
        hours = (time.time() - run_start) / 3600
        if max_hours and epoch + 1 < t.epochs and hours * (1 + 1 / (epoch + 1 - start_epoch)) > max_hours:
            log.info(f"time budget: stopping after epoch {epoch} ({hours:.1f} h); rerun with train.resume=true")
            return {"run": run_dir.name, "stopped_after_epoch": epoch}

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    test = test_both_modes(model, cfg, data, train_graphs + [d.graph for d in valid_days], test_days, static_graph)
    for mode, metrics in test.items():
        log.info(f"TEST ({mode}, best epoch {best_epoch}):\n{format_metrics(metrics)}")

    results = {"run": run_dir.name, "best_epoch": best_epoch, f"best_valid_{t.select_metric}": best,
               "test": test, "config": to_dict(cfg)}
    if econ_modules(model):
        results["indicators"] = selected_indicators(cfg)
    if model.pair is not None:  # which event types lean on the economy most (inverse relations marked)
        names = list(data.relation_names) + [f"inverse {n}" for n in data.relation_names]
        gates = model.pair.relation_gates()
        order = torch.argsort(gates, descending=True).tolist()
        results["pair_relation_gates"] = {names[i]: round(float(gates[i]), 4) for i in order}
    save_json(results, run_dir / "results.json")
    return results
