"""Check TDT sampler coverage, joint-memory bounds, and accumulation weighting."""
import unittest
from functools import lru_cache
from scripts.training.parakeet_refinement_utils import update_plan, record_weights


class ParakeetPlanTests(unittest.TestCase):
    """Catch silent changes in sample coverage and loss normalization."""
    def test_complete_coverage_and_joint_bound(self):
        rows = [{'duration': .5+i%120/2, 'tokens': [1]*(i%200+1)} for i in range(800)]
        plan = update_plan(rows, 7)
        self.assertEqual(plan, update_plan(rows, 7))
        indices = [i for update in plan for batch in update for i in batch]
        self.assertEqual(sorted(indices), list(range(len(rows))))
        for update in plan:
            self.assertLessEqual(len(update), 4)
            for batch in update:
                seconds = max(rows[i]['duration'] for i in batch)
                width = max(len(rows[i]['tokens'])+1 for i in batch)
                self.assertLessEqual(len(batch), 32)
                self.assertLessEqual(len(batch)*seconds, 320)
                self.assertLessEqual(len(batch)*seconds**2, 6000)
                if len(batch) > 1:
                    self.assertLessEqual(len(batch)*seconds*width, 8000)

    def test_record_weighting_matches_native_mean(self):
        rows = [{'tokens': [1]}, {'tokens': [1]*9}, {'tokens': [1]*100}]
        self.assertEqual(record_weights([[0], [1, 2]], rows), [1/3, 2/3])

    def test_invalid_singleton_is_rejected(self):
        for seconds in (0, float('nan'), 100):
            with self.assertRaises(ValueError):
                update_plan([{'duration': seconds, 'tokens': [1]}], 7)

    def test_short_records_are_not_exhausted_first(self):
        rows = [{'duration': 1., 'tokens': [1]} for _ in range(3000)]
        rows += [{'duration': 50., 'tokens': [1]*90} for _ in range(3000)]
        plan = update_plan(rows, 7)
        positions = [n for n, update in enumerate(plan) if any(rows[i]['duration'] == 1 for batch in update for i in batch)]
        self.assertGreater(max(positions), .8*len(plan))


class AlignmentTests(unittest.TestCase):
    """Compare batched alignment values and gradients with independent path enumeration."""
    def test_variable_lengths_value_and_derivatives(self):
        import torch
        from scripts.training.parakeet_tdt_dp import batched_tdt_loss
        torch.manual_seed(7)
        blank = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
        label = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
        duration = torch.randn(2, 4, 4, 3, dtype=torch.double, requires_grad=True)
        lengths, targets, values = [3, 4], [2, 3], [0, 1, 2]

        def reference(blanks, labels, durations):
            losses = []
            for record, (frames, width) in enumerate(zip(lengths, targets)):
                @lru_cache(None)
                def paths(t, u):
                    arcs = []
                    for i, delta in enumerate(values):
                        if delta > 0 and t+delta <= frames:
                            score = blanks[record,t,u]+durations[record,t,u,i]
                            if t+delta == frames:
                                if u == width:
                                    arcs.append(score)
                            else:
                                arcs.append(score+paths(t+delta,u))
                        if u < width and t+delta < frames:
                            arcs.append(labels[record,t,u]+durations[record,t,u,i]+paths(t+delta,u+1))
                    return torch.logsumexp(torch.stack(arcs), dim=0)
                losses.append(-paths(0,0)/width)
            return torch.stack(losses).mean()

        actual = batched_tdt_loss(blank,label,duration,lengths,targets,values)
        expected = reference(blank,label,duration)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        with torch.no_grad():
            forward_only = batched_tdt_loss(blank,label,duration,lengths,targets,values)
        self.assertFalse(forward_only.requires_grad)
        torch.testing.assert_close(forward_only,actual.detach(),rtol=1e-10,atol=1e-10)
        actual_grad = torch.autograd.grad(actual, (blank,label,duration))
        expected_grad = torch.autograd.grad(expected, (blank,label,duration))
        for actual, expected in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
        self.assertTrue(torch.autograd.gradcheck(
            lambda b,l,d: batched_tdt_loss(b,l,d,lengths,targets,values),
            (blank,label,duration), eps=1e-6, atol=1e-5, rtol=1e-4))


if __name__ == '__main__':
    unittest.main()
