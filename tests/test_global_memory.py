"""Functional checks on tiny synthetic graphs. No pretrained weights required."""
import logging
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from deepworld.config import Config
from deepworld.data.graphs import build_graph
from deepworld.evaluate import evaluate, prepare_days
from deepworld.models.fusion import EconFusion
from deepworld.models.global_memory import GlobalMemory, HistoricalIndex
from deepworld.models.regcn import REGCN
from scripts.train_memory import Cache, fit, measure, training_windows


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.past = np.array([[0, 0, 1, 0], [0, 1, 2, 1], [0, 0, 1, 2], [0, 1, 1, 3]])
        self.future = np.array([[0, 0, 2, 4], [0, 0, 1, 4], [3, 0, 0, 5]])

    def test_prefix_and_inverse(self):
        queries = np.array([[0, 0], [1, 2], [3, 0]])
        a = HistoricalIndex(self.past, 4, 4, 2)
        b = HistoricalIndex(np.vstack([self.past, self.future]), 4, 4, 2)
        events = a.retrieve(queries, 3)
        for x, y in zip(events, b.retrieve(queries, 3)):
            torch.testing.assert_close(x, y)
        self.assertEqual(events.mask.sum(1).tolist(), [2, 1, 0])
        self.assertEqual(events.objects[0, :2].tolist(), [1, 2])
        self.assertEqual(events.relations[0, :2].tolist(), [0, 1])
        self.assertEqual(events.relations[1, 0].item(), 2)
        self.assertEqual(events.objects[1, 0].item(), 0)
        np.testing.assert_allclose(events.features[0, 0, :5], [1, np.log(3), np.log(2), np.log(4), 0])
        self.assertEqual(a.repeated(self.future[:, :3]).tolist(), [False, True, False])
        self.assertFalse(HistoricalIndex(self.past, 0, 4, 2).retrieve(queries).mask.any())

    def test_cutoff_sampling(self):
        train = np.array([[0, 0, 1, i] for i in range(100)])
        opt = Config(horizon_days=20, cutoffs=8, seed=42, examples_per_cutoff=32)
        for prefix, target in training_windows(train, opt):
            self.assertGreater(target[:, 3].min(), prefix[-1, 3])
            self.assertLessEqual(target[:, 3].max(), prefix[-1, 3] + 20)
            self.assertEqual(len(target), 16)

    def test_truncation(self):
        facts = np.array([[0, 0, i, i] for i in range(1, 46)])
        index = HistoricalIndex(facts, 46, 46, 1)
        events = index.retrieve(np.array([[0, 0]]))
        self.assertEqual(events.objects[0].tolist(), list(range(45, 13, -1)))
        large = index.retrieve(np.array([[0, 0]]), 64)
        self.assertEqual(int(large.mask.sum()), 45)
        self.assertEqual(large.objects[0, :45].tolist(), list(range(45, 0, -1)))
        self.assertTrue(index.repeated(facts[:, :3]).all())

    def _model(self):
        values = np.arange(48, dtype=np.float32).reshape(6, 4, 2) / 48
        fusion = EconFusion(values, np.zeros_like(values), np.arange(4), range(6), 16)
        model = REGCN(4, 2, dim=16, use_static=False, fusion=fusion)
        return model.to(self.device).eval().requires_grad_(False)

    def _cache(self, model, training=False, memory_econ=True):
        data = Config(num_entities=4, num_relations=2)
        opt = Config(events=3, batch_size=4, memory_econ=memory_econ)
        cfg = Config(eval=Config(history_len=2))
        prefix, targets = (self.past[:2], self.past[2:]) if training else (self.past, self.future)
        cache = Cache(model, data, None, prefix, targets, cfg, opt, self.device, evaluation=not training)
        return cache.move("cpu" if training else self.device)

    def test_economic_controls(self):
        model = self._model()
        model.fusion.set_country_permutation([2, 0, 1])
        shuffled = self._cache(model)
        self.assertEqual(shuffled.econ[0].tolist(), [0, 3, 1, 2])
        graph = self._cache(model, memory_econ=False)
        self.assertIsNone(graph.econ)
        torch.testing.assert_close(graph.scores(slice(None)), shuffled.scores(slice(None)))
        model.fusion = None
        self.assertIsNone(self._cache(model).econ)

    def test_country_control_is_time_invariant(self):
        values = np.zeros((6, 4, 0), dtype=np.float32)
        fusion = EconFusion(values, values, np.arange(4), range(6), 16, country_only=True)
        state = torch.zeros(4, 16)
        torch.testing.assert_close(fusion(state, 0), fusion(state, 5))
        self.assertFalse(torch.equal(fusion(state, 0)[1], fusion(state, 0)[2]))
        model = self._model()
        model.fusion = fusion.to(self.device)
        self.assertIsNone(self._cache(model).econ)

    def test_joint_country_economics(self):
        values = np.zeros((2, 3, 2), dtype=np.float32)
        values[1, 1, 0] = 1
        args = (values, np.zeros_like(values), np.arange(3), range(2), 16)
        torch.manual_seed(42)
        control = EconFusion(*args, country_only=True)
        control_rng = torch.get_rng_state()
        torch.manual_seed(42)
        joint = EconFusion(*args, country_econ=True)
        self.assertTrue(torch.equal(control_rng, torch.get_rng_state()))
        h = torch.zeros(3, 16)
        torch.testing.assert_close(joint(h, 1), control(h, 1), rtol=0, atol=0)
        joint(h, 1).sum().backward()
        self.assertGreater(joint.econ_weight.grad[:, 0].abs().sum().item(), 0)
        with torch.no_grad():
            joint.econ_weight[:, 0].fill_(1)
        torch.testing.assert_close(joint(h, 0), control(h, 0))
        torch.testing.assert_close(joint(h, 1)[[0, 2]], control(h, 1)[[0, 2]])
        self.assertFalse(torch.equal(joint(h, 1)[1], control(h, 1)[1]))

    def test_residual_ablation(self):
        cache = self._cache(self._model())
        rows = slice(None)
        base = cache.scores(rows)
        full = GlobalMemory(16).to(self.device).eval()
        with torch.no_grad():
            full.local[-1].bias.fill_(1)
            full.global_out.weight.fill_(0.05)
        parts = []
        for branch in ("local", "global"):
            memory = GlobalMemory(16, residual=branch).to(self.device).eval()
            memory.load_state_dict(full.state_dict())
            parts.append(cache.scores(rows, memory) - base)
            self.assertTrue(parts[-1].abs().max() > 0)
        torch.testing.assert_close(base + parts[0] + parts[1], cache.scores(rows, full))

    def test_cached_scores_and_filtering(self):
        model = self._model()
        cache = self._cache(model)
        history = [build_graph(row[None, :3], 4, 2, time=int(row[3])).to(self.device) for row in self.past]
        days = prepare_days([(4, self.future[:2, :3]), (5, self.future[2:, :3])], 4, 2, self.device)
        expected = torch.cat([model.predict(history[-2:], d.queries)[0] for d in days])
        torch.testing.assert_close(cache.scores(slice(None)), expected, atol=1e-5, rtol=1e-5)

        counts, _ = model.build_recurrence_index(history, 2)
        for frequency in (None, (model, counts)):
            reference = evaluate(model, history, days, None, 2, 4, 2, multi_step=True,
                                 recurrence_fusion=frequency is not None)
            for filtered, prefix in [(True, "ent_filter_"), (False, "ent_raw_")]:
                metrics = measure(cache, 3, frequency=frequency, filtered=filtered)["all"]
                self.assertEqual(metrics.pop("queries"), 6)
                for key, value in metrics.items():
                    self.assertAlmostEqual(value, reference[prefix + key], places=6)

    def test_future_economic_rows_are_ignored(self):
        model = self._model()
        cache = self._cache(model)
        model.fusion.table[4:].fill_(float("nan"))
        altered = self._cache(model)
        torch.testing.assert_close(altered.econ[1], cache.econ[1])
        torch.testing.assert_close(altered.scores(slice(None)), cache.scores(slice(None)))

    def test_only_memory_changes_during_training(self):
        model = self._model()
        cache = self._cache(model)
        training = self._cache(model, training=True)
        memory = GlobalMemory(16).to(self.device)
        base = cache.scores(slice(None))
        self.assertTrue(torch.equal(base, cache.scores(slice(None), memory)))

        report = dict(backbone="synthetic", epochs=[], valid_baseline_seconds=1)
        settings = Config(batch_size=2, lr=0.001, grad_norm=1, epochs=3, weight_decay=1e-5, patience=3)
        with tempfile.TemporaryDirectory() as folder:
            deadline = time.perf_counter() + 90
            fit([training], cache, memory, settings, Path(folder), report, logging.getLogger(), deadline)
            saved = torch.load(Path(folder) / "memory.pt", weights_only=True)
            self.assertEqual(saved["epoch"], report["best_epoch"])
            torch.testing.assert_close(saved["memory"], memory.state_dict())

        updated = cache.scores(slice(None), memory)
        self.assertTrue(torch.isfinite(updated).all())
        self.assertFalse(torch.equal(base, updated))
        self.assertTrue(torch.equal(base[4], updated[4]))  # subject 3 has no history
        self.assertEqual(training.device.type, "cpu")
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(not m.training for m in model.modules()))


if __name__ == "__main__":
    unittest.main()
