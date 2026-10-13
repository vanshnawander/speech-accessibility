"""Verify duration mixing, complete coverage, token weighting, and schedule boundaries."""
import unittest
import copy
from scripts.training.moonshine_refinement_utils import update_plan, duration_bin, token_weights, learning_rate


class MixedUpdatesTests(unittest.TestCase):
    """Check sampler invariants that prevent omitted data or oversized batches."""
    def test_coverage_bounds_and_reproducibility(self):
        """Every row appears once and all variable-length batch limits hold."""
        rows = [{'duration': .5 + index % 120 / 2, 'tokens': [1] * (index % 17 + 1)} for index in range(800)]
        plan = update_plan(rows, 7)
        self.assertEqual(plan, update_plan(rows, 7))
        self.assertNotEqual(plan, update_plan(rows, 8))
        indices = [i for update in plan for batch in update for i in batch]
        self.assertEqual(sorted(indices), list(range(len(rows))))
        for update in plan:
            self.assertLessEqual(len(update), 4)
            for batch in update:
                length = max(rows[i]['duration'] for i in batch)
                self.assertLessEqual(len(batch), 96)
                self.assertLessEqual(len(batch) * length, 768)
                self.assertLessEqual(len(batch) * length ** 2, 9000)
        self.assertTrue(any(len({duration_bin(rows[i]['duration']) for batch in update for i in batch}) > 1
                            for update in plan))

    def test_rare_short_batches_are_spread_through_the_epoch(self):
        """Short ranges must not be exhausted in the first few accumulated updates."""
        rows = [{'duration': 1., 'tokens': [1]} for _ in range(6000)]
        rows += [{'duration': 50., 'tokens': [1]} for _ in range(6000)]
        plan = update_plan(rows, 7)
        positions = [index for index, update in enumerate(plan)
                     if any(rows[i]['duration'] == 1. for batch in update for i in batch)]
        self.assertLess(min(positions), len(plan) * .2)
        self.assertGreater(max(positions), len(plan) * .8)

    def test_token_weighting_is_not_example_weighting(self):
        """A long target contributes proportionally to true cross-entropy normalization."""
        rows = [{'tokens': [1]}, {'tokens': [1] * 9}]
        self.assertEqual(token_weights([[0], [1]], rows), [.1, .9])

    def test_bad_duration_cannot_silently_make_oversized_singleton(self):
        """Reject nonfinite lengths and a singleton beyond the attention budget."""
        for duration in (0, float('nan'), 100):
            with self.assertRaises(ValueError):
                update_plan([{'duration': duration}], 1)

    def test_schedule_endpoints(self):
        """Warmup rises and cosine reaches the specified nonzero floor."""
        self.assertLess(learning_rate(1, 1000), learning_rate(100, 1000))
        self.assertAlmostEqual(learning_rate(1000, 1000), 5e-7)


class SoapRecoveryTests(unittest.TestCase):
    """Exercise real preconditioner state through convergence and restoration."""

    def test_quadratic_fit_and_exact_resume(self):
        """A restored optimizer follows the same updates, including basis refreshes."""
        import torch
        from external.soap_optimizer.soap import SOAP
        torch.set_num_threads(1)
        parameter = torch.nn.Parameter(torch.tensor([[2., -1.], [.5, 3.]]))
        target = torch.tensor([[.1, .2], [.3, .4]])
        optimizer = SOAP([parameter], lr=.03, betas=(.9, .98),
                         precondition_frequency=5, weight_decay=0.)

        def advance(p, opt, steps):
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                ((p - target).square().mean()).backward()
                opt.step()

        initial = float((parameter.detach() - target).square().mean())
        advance(parameter, optimizer, 21)
        restored = torch.nn.Parameter(parameter.detach().clone())
        recovered = SOAP([restored], lr=.03)
        recovered.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        advance(parameter, optimizer, 100)
        advance(restored, recovered, 100)
        torch.testing.assert_close(parameter, restored, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(parameter).all())
        self.assertLess(float((parameter.detach() - target).square().mean()), initial * .02)


if __name__ == '__main__':
    unittest.main()
