import unittest
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import torch

from deepworld.features.exposure import month_rows, role, snapshot
from deepworld.models.exposure import EconomicDecoder, VARIANTS
from scripts.build_bilateral import shares


class ExposureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)
        self.h = torch.randn(6, 8)
        self.r = torch.randn(3, 8)
        self.q = torch.tensor([[1, 0], [2, 1]])
        self.x = torch.randn(12, 4, 45)
        self.pairs = torch.randn(4, 4, 3)
        self.pairs[:, 0] = self.pairs[0] = 0
        self.inputs = SimpleNamespace(
            roles=torch.tensor([0, 1, 2, 3, 2, 1]), country=torch.tensor([0, 1, 1, 2, 3, 3]),
            names=["exports", "aid_budget", "relative_gdp"], permutation=torch.tensor([0, 2, 3, 1]),
            at=lambda t: (self.x * t, self.pairs * t, 2005))

    def test_all_decoders_start_neutral_and_learn(self):
        for name in VARIANTS:
            with self.subTest(name=name):
                model = EconomicDecoder(name, self.inputs, dim=8)
                f = model.prepare(self.inputs, 2, 1)
                output = model(self.h, self.r, self.q, self.inputs, f)
                torch.testing.assert_close(output, torch.zeros(2, 6))
                loss = torch.nn.functional.cross_entropy(output, torch.tensor([3, 4]))
                loss.backward()
                self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters()), 0)
                torch.optim.SGD(model.parameters(), lr=0.1).step()
                trained = model(self.h, self.r, self.q, self.inputs, f)
                self.assertTrue(torch.isfinite(trained).all())
                self.assertGreater(trained.abs().sum().item(), 0)
                torch.testing.assert_close(trained[:, 0], torch.zeros(2))

    def test_actor_gate_distinguishes_actors_in_same_country(self):
        model = EconomicDecoder("exposure", self.inputs, dim=8)
        actors = model.actor_states(self.h, self.inputs, self.x)
        self.assertFalse(torch.equal(actors[1], actors[2]))
        shared = EconomicDecoder("trajectory", self.inputs, dim=8)
        vectors = shared.actor_states(self.h, self.inputs, self.x)
        torch.testing.assert_close(vectors[1], vectors[2])
        self.assertNotEqual(role("Military_(India)"), role("Government_(India)"))

    def test_static_and_permutation_controls(self):
        model = EconomicDecoder("country_static", self.inputs, dim=8)
        h, p = model.prepare(self.inputs, 3, 1)
        torch.testing.assert_close(h, self.x)
        torch.testing.assert_close(p, self.pairs)
        model = EconomicDecoder("country_shuffled", self.inputs, dim=8)
        h, p = model.prepare(self.inputs, 1, 1)
        torch.testing.assert_close(h[:, 1], self.x[:, 2])
        torch.testing.assert_close(p[1, 2], self.pairs[2, 3])
        torch.testing.assert_close(self.inputs.country, torch.tensor([0, 1, 1, 2, 3, 3]))
        model = EconomicDecoder("national_fixed", self.inputs, dim=8)
        h, p = model.prepare(self.inputs, 3, 1)
        torch.testing.assert_close(h, self.x)
        torch.testing.assert_close(p, 3 * self.pairs)
        model = EconomicDecoder("bilateral_fixed", self.inputs, dim=8)
        h, p = model.prepare(self.inputs, 3, 1)
        torch.testing.assert_close(h, 3 * self.x)
        torch.testing.assert_close(p, self.pairs)

    def test_origin_and_annual_release(self):
        dates = [(date(2005, 1, 1) + timedelta(days=i)).isoformat() for i in range(740)]
        national = dict(dates=dates, values=np.ones((740, 2, 1)), missing=np.zeros((740, 2, 1)))
        annual = dict(years=np.array([2004, 2005]), values=np.arange(2))
        rows = month_rows(dates, 729)
        self.assertEqual([dates[i] for i in rows[[0, -1]]], ["2006-01-31", "2006-12-31"])
        before, _, year = snapshot(national, annual, 729)
        self.assertEqual(year, 2004)
        national["values"][730:] = 999
        after, _, year = snapshot(national, annual, 729)
        np.testing.assert_equal(before, after)
        self.assertEqual(snapshot(national, annual, 730)[2], 2005)
        national["missing"][729] = 1
        self.assertEqual(snapshot(national, annual, 729)[0][-1, 1, -1], 0)

    def test_directional_dependence(self):
        out, incoming = shares(np.array([[0., 3., 1.], [0., 0., 0.], [0., 2., 0.]]))
        self.assertEqual(out[0, 1], 0.75)
        self.assertEqual(incoming[0, 1], 0.6)
        self.assertEqual(out[1, 0], 0)
        self.assertTrue(np.isfinite(incoming).all())
