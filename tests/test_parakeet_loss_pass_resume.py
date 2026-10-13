"""Check exact sample coverage and weighting across an interrupted full-Train loss pass."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


class LossPassTests(unittest.TestCase):
    """Exercise the actual helper on CPU without importing the GPU worker environment."""
    def test_full_train_audit_is_final_only_including_resumed_epoch_boundary(self):
        source = Path(__file__).resolve().parents[1]/'scripts/training/parakeet_refinement_worker.py'
        tree = ast.parse(source.read_text())
        selected = ast.Module(body=[node for node in tree.body
                                   if getattr(node,'name',None) == 'full_train_audit_due'],type_ignores=[])
        namespace = {}
        exec(compile(selected,str(source),'exec'),namespace)
        due = namespace['full_train_audit_due']
        for epoch in (2,4,6):
            self.assertFalse(due(False,epoch,8,epoch*6000,50000,0))
        self.assertTrue(due(False,8,8,50000,50000,0))
        self.assertFalse(due(True,8,8,50000,50000,0))
        self.assertFalse(due(False,2,8,12565,50238,4))

    def helper(self, calls, clock):
        import torch
        source = Path(__file__).resolve().parents[1]/'scripts/training/parakeet_refinement_worker.py'
        tree = ast.parse(source.read_text())
        names = {'atomic_json','LossPassTimeSlice','loss_score'}
        selected = ast.Module(body=[node for node in tree.body if getattr(node,'name',None) in names],type_ignores=[])
        def score(model, processor, rows, pool, checkpoint):
            calls.extend(row['value'] for row in rows)
            return torch.tensor(sum(row['value'] for row in rows)/len(rows))
        namespace = {'json':json,'Path':Path,'os':__import__('os'),'SEED':7,
                     'time':SimpleNamespace(monotonic=clock),
                     'backend':SimpleNamespace(batch_loss=score),
                     'update_plan':lambda rows,seed,**kwargs:[[[0,1]],[[2]],[[3,4]]]}
        exec(compile(selected,str(source),'exec'),namespace)
        return namespace

    def test_resume_preserves_record_mean_and_does_not_repeat_committed_records(self):
        calls = []
        clock = Mock(side_effect=[0.,2.])
        functions = self.helper(calls,clock)
        rows = [{'value':float(i)} for i in range(1,6)]
        model = SimpleNamespace(eval=lambda:None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'progress.json'
            commit = Mock()
            with self.assertRaises(functions['LossPassTimeSlice']):
                functions['loss_score'](model,None,rows,None,progress_file=path,
                                        checkpoint_step=50,deadline=1.,commit=commit)
            self.assertEqual(calls,[1.,2.])
            self.assertEqual(json.loads(path.read_text())['records_done'],2)
            value = functions['loss_score'](model,None,rows,None,progress_file=path,
                                            checkpoint_step=50,commit=commit)
            self.assertAlmostEqual(value,3.)
            self.assertEqual(calls,[1.,2.,3.,4.,5.])
            self.assertEqual(json.loads(path.read_text())['records_done'],5)
            self.assertAlmostEqual(functions['loss_score'](model,None,rows,None,
                                   progress_file=path,checkpoint_step=50),3.)
            self.assertEqual(len(calls),5)
            with self.assertRaises(RuntimeError):
                functions['loss_score'](model,None,rows,None,progress_file=path,checkpoint_step=51)


if __name__ == '__main__':
    unittest.main()
