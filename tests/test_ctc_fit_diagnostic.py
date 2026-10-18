"""Diagnostic controls must isolate regularization and never mix subset IDs."""
import importlib.util
from pathlib import Path

import pytest
import torch

spec=importlib.util.spec_from_file_location('ctc_fit_diagnostic',Path(__file__).parents[1]/'scripts/training/ctc_fit_diagnostic.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.spec_augmentation=torch.nn.Identity()
        self.dropout=torch.nn.Dropout(.1);self.projection=torch.nn.Linear(4,4);self.dropout_rate=.1


def test_clean_policy_removes_both_sdpa_and_module_dropout_without_touching_weights():
    model=FakeModel();before={k:v.clone() for k,v in model.state_dict().items()}
    policy=worker.fitting_policy(model,'clean_joint')
    assert model.spec_augmentation is None and model.dropout.p==0 and model.dropout_rate==0
    assert policy['native_kl_weight']==.1 and policy['cohere_weight']==.2
    for key,value in model.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)


def test_original_control_retains_regularization_and_gold_control_changes_only_named_objective():
    model=FakeModel();worker.fitting_policy(model,'original_joint')
    assert model.spec_augmentation is not None and model.dropout.p==.1 and model.dropout_rate==.1
    policy=worker.fitting_policy(model,'clean_human')
    assert policy['human_weight']==1 and policy['native_kl_weight']==policy['cohere_weight']==0
    with pytest.raises(ValueError):worker.fitting_policy(model,'typo')


def test_subset_selection_is_deterministic_disjoint_and_uses_complete_recordings():
    rows=[{'id':str(i),'duration':duration,'text':'two words'}
          for i,duration in enumerate([2.]*50+[4.]*50+[5.]*50+[7.]*50)]
    train,control=worker.choose_rows(rows)
    assert len(train)==128 and len(control)==32
    assert not {r['id'] for r in train}&{r['id'] for r in control}
    assert worker.choose_rows(list(reversed(rows)))==(train,control)
    assert sum(r['duration']==2. for r in train)==32
