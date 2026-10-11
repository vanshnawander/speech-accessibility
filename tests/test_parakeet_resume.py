"""Recovery checks for interrupted training logs, without allocating a GPU."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.training.finetune_parakeet import cosine_learning_rate, reconcile_resume_log


class ResumeLogTests(unittest.TestCase):
    def test_archives_uncommitted_updates_and_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            log = run / "train_log.jsonl"
            committed = ''.join(json.dumps({"step":step}) + '\n' for step in range(1, 4))
            tail = json.dumps({"step":4}) + '\n' + '{"step":5'
            log.write_text(committed + tail)
            self.assertEqual(reconcile_resume_log(run, 3), 2)
            self.assertEqual(log.read_text(), committed)
            self.assertEqual(next(run.glob("interrupted_tail_*")).read_text(), tail)
            self.assertEqual(reconcile_resume_log(run, 3), 0)
            self.assertEqual(len(list(run.glob("interrupted_tail_*"))), 1)

    def test_rejects_incomplete_committed_history_without_rewriting(self):
        for steps, checkpoint in [([1, 3], 3), ([1, 2], 3), ([1, 1], 2)]:
            with self.subTest(steps=steps), tempfile.TemporaryDirectory() as directory:
                run = Path(directory)
                log = run / "train_log.jsonl"
                original = ''.join(json.dumps({"step":step}) + '\n' for step in steps)
                log.write_text(original)
                with self.assertRaises(ValueError):
                    reconcile_resume_log(run, checkpoint)
                self.assertEqual(log.read_text(), original)

    def test_schedule_continues_at_saved_step(self):
        lr = lambda step: cosine_learning_rate(step, 1e-4, 50, 9000, 0.1)
        self.assertEqual(lr(507), 9.942225380461884e-05)
        self.assertGreater(lr(500), lr(501))
        self.assertGreater(lr(501), lr(9000))
        self.assertAlmostEqual(lr(9000), 1e-5)


if __name__ == "__main__":
    unittest.main()
