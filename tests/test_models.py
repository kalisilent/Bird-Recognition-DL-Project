"""Parity against the source notebook on synthetic features, plus gradient checks."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from birdclef.models.v3.prototype import ProtoHead
from birdclef.models.v3.bird_slots import SlotClassifier


@pytest.fixture
def cfg():
    return SimpleNamespace(J=2,adapter_dim=4,se_reduction=4,n_bg_slots=3,slot_dim=8,
        slot_iters=2,gate_tau=.05,ortho_lambda=1.,div_lambda=1.,n_slots_cls=3,rec_lambda=1.)


def original(cfg):
    notebook=json.loads((Path(__file__).parents[1]/'notebooks/original/v3.ipynb').read_text(encoding='utf-8'))
    tree=ast.parse(''.join(notebook['cells'][13]['source']))
    definitions=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
    namespace=dict(torch=torch,nn=nn,F=F,CFG=cfg,C=4)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),'<source-models>','exec'),namespace)
    return namespace


@pytest.mark.parametrize('kind',['se','bgs','slot'])
def test_source_parity_and_gradients(cfg,kind):
    ref=original(cfg);init=torch.randn(8,16);feat=torch.randn(3,16,2,3)
    if kind=='slot':
        a=ref['SlotClassifier'](16);b=SlotClassifier(16,cfg=cfg,n_classes=4)
    else:
        opts=dict(se=kind=='se',adapter=kind=='bgs',bg='slots' if kind=='bgs' else 'none')
        a=ref['ProtoHead'](16,init,**opts);b=ProtoHead(16,init,**opts,cfg=cfg,n_classes=4)
    b.load_state_dict(a.state_dict());a.eval();b.eval()
    torch.testing.assert_close(a(feat),b(feat))
    y=F.one_hot(torch.tensor([0,1,2]),4).float();m=torch.ones_like(y)
    if kind=='slot':
        torch.testing.assert_close(a.train_loss(feat,y,m),b.train_loss(feat,y,m))
        loss=b.train_loss(feat,y,m)
    else:
        loss=F.binary_cross_entropy_with_logits(b(feat),y)+b.extra_loss()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in b.parameters())
