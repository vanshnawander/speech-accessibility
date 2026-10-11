import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.training.qwen_training_controls import (latest_complete_checkpoint, make_controls,
                                    retained_checkpoints, validate_resume_config)


class RetentionTests(unittest.TestCase):
    def test_resume_accepts_gpu_and_reporting_change_only(self):
        previous={"gpu":"RTX PRO 6000", "dev_every":500, "lr":2e-5,
                  "microbatch":8,"accumulation":4,"manifest_sha256":{"train":"original"}}
        current={**previous,"gpu":"L40S","dev_every":100}
        validate_resume_config(previous,current)
        for key,value in (("lr",1e-4),("microbatch",4),
                          ("manifest_sha256",{"train":"changed"})):
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                validate_resume_config(previous,{**current,key:value})

    def test_latest_complete_skips_interrupted_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for step in (100,200):
                path=root/f'checkpoint-{step}';path.mkdir()
                for name in ('optimizer.pt','scheduler.pt','rng_state.pth','config.json'):
                    (path/name).write_bytes(b'present')
                (path/'trainer_state.json').write_text(json.dumps({'global_step':step}))
                (path/'model.safetensors.index.json').write_text(json.dumps({
                    'weight_map':{'weight':'model-00001-of-00001.safetensors'}}))
                (path/'model-00001-of-00001.safetensors').write_bytes(b'weights')
            (root/'checkpoint-100'/'monitor_state.json').write_text(json.dumps({'step':100}))
            self.assertEqual(latest_complete_checkpoint(root).name,'checkpoint-100')
            (root/'checkpoint-200'/'monitor_state.json').write_text(json.dumps({'step':200}))
            self.assertEqual(latest_complete_checkpoint(root).name,'checkpoint-200')
            (root/'checkpoint-200'/'model-00001-of-00001.safetensors').unlink()
            self.assertEqual(latest_complete_checkpoint(root).name,'checkpoint-100')

    def test_retains_five_best_and_latest(self):
        entries = [{"step":i*100, "loss":loss} for i,loss in
                   enumerate((.9, .8, .7, .6, .5, .4, .95), 1)]
        self.assertEqual(retained_checkpoints(entries), {200,300,400,500,600,700})

    def test_first_checkpoints_and_ties(self):
        self.assertEqual(retained_checkpoints([]), set())
        self.assertEqual(retained_checkpoints([{"step":100,"loss":.9}]), {100})
        entries = [{"step":i, "loss":.5} for i in range(1,8)]
        self.assertEqual(retained_checkpoints(entries), {3,4,5,6,7})

    def test_rejects_invalid_scores(self):
        for value in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                retained_checkpoints([{"step":100,"loss":value}])

    def test_rotation_preserves_best_model_and_latest_optimizer(self):
        class StubTrainer:
            pass
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for i,loss in enumerate((.9, .8, .7, .6, .5, .4, .95),1):
                path=root/f'checkpoint-{i*100}';path.mkdir()
                (path/'trainer_state.json').write_text(json.dumps({
                    'log_history':[{'step':i*100,'eval_loss':loss}]}))
                (path/'optimizer.pt').write_bytes(b'optimizer-state')
            with patch.dict('sys.modules',{'transformers':SimpleNamespace(TrainerCallback=object)}):
                cls,_=make_controls(StubTrainer,None,root,0,lambda:None)
            trainer=cls();trainer.args=SimpleNamespace(output_dir=str(root))
            trainer._rotate_checkpoints()
            self.assertFalse((root/'checkpoint-100').exists())
            self.assertTrue((root/'checkpoint-600'/'optimizer.pt').is_file())
            self.assertTrue((root/'checkpoint-700'/'optimizer.pt').is_file())
            report=json.loads((root/'checkpoint_retention.json').read_text())
            self.assertEqual(report['latest_step'],700)
            self.assertEqual(len(report['retained']),6)


if __name__=='__main__':
    unittest.main()
