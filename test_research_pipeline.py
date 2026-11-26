"""CPU tests; synthetic arrays are unit fixtures, never benchmark evidence."""
import json
from pathlib import Path
import pytest
import torch
import yaml
import numpy as np
from paper_research_pipeline import (make_plan,write_plan,model_config,cfg_values,DEFAULTS,PAPER_MODELS,SWEEP_COUNT,ABLATIONS,PROPOSAL_MODEL)
from ultralytics.nn.modules.block import MR_SJPA

torch.set_num_threads(2)

def test_plan(tmp_path):
    jobs=make_plan(); assert len(jobs)==153 and len({j.id for j in jobs})==153
    assert write_plan(jobs,tmp_path/'plan.json')['counts']=={'total_training':153,'sweep':45,'final':45,'ablation':63}
    assert len(PAPER_MODELS)==5 and len(ABLATIONS)==7 and SWEEP_COUNT==15
    for j in make_plan(['vedai']):
        if j.method in PAPER_MODELS[1:]:continue
        cfg=model_config(Path(PROPOSAL_MODEL),tmp_path/(j.id+'.yaml'),['car','bus'],cfg_values(j),j.ablation)
        x=yaml.safe_load(cfg.read_text()); layer=next(l for l in x['backbone'] if l[2]=='MR_SJPA')
        assert x['nc']==2 and layer[3][-2]==j.ablation and layer[3][-1]==cfg_values(j)['anchor_margin']

@pytest.mark.parametrize('ablation',range(8))
def test_ablation(ablation):
    torch.manual_seed(42); r=torch.randn(2,8,12,12,requires_grad=True); i=torch.randn_like(r,requires_grad=True)
    model=MR_SJPA(8,groups=2,stat_grid=8,ablation=ablation)
    raw=torch.cat((r,i),1); y,diag=model.forward_with_diagnostics((r,i)); assert torch.equal(y,raw)
    y.square().mean().backward(retain_graph=True)
    with torch.no_grad():model.rgb_residual_weight.fill_(1.5);model.ir_residual_weight.fill_(1.5)
    y,diag=model.forward_with_diagnostics((r,i)); assert y.shape==raw.shape and torch.isfinite(y).all()
    if ablation!=4:assert torch.all((y-raw).flatten(1).norm(dim=1)<=.25*raw.flatten(1).norm(dim=1)+1e-4)
    if ablation==1:assert not diag['offset'].any()
    if ablation==6:assert torch.equal(y,raw)
    y.square().mean().backward();assert torch.isfinite(r.grad).all() and torch.isfinite(i.grad).all()
    for p in model.parameters():assert p.grad is None or torch.isfinite(p.grad).all()


def test_anchored_polar_and_covariance():
    torch.manual_seed(3); m=MR_SJPA(8,groups=2,stat_grid=8,max_shift=0)
    r=torch.randn(2,8,8,8);i=torch.randn_like(r)
    _,d=m.forward_with_diagnostics((r,i));q=d['q'];cross=d['cross'];eye=torch.eye(4)
    assert torch.allclose(q.transpose(-1,-2)@q,eye.expand_as(q),atol=2e-5)
    gamma=1+m.anchor_margin
    assert torch.linalg.svdvals(cross+gamma*eye).amin()>=m.anchor_margin-1e-5
    # The implemented symmetric midpoint maps have the same exact ridge metric.
    for c,a in [(d['rgb_cov'],d['rgb_transform']),(d['ir_cov'],d['ir_transform'])]:
        reg=c+m.eps*eye
        assert torch.allclose(a.transpose(-1,-2)@reg@a,reg,atol=3e-5,rtol=3e-5)
        error=(a.transpose(-1,-2)@c@a-c).flatten(-2).norm(dim=-1)
        bound=m.eps*(4**.5)*(1+torch.linalg.cond(reg))
        assert torch.all(error<=bound+1e-4)
    # Direct objective check against a set of random orthogonal matrices.
    def objective(q):return (q*cross).sum((-2,-1))-gamma/2*(q-eye).square().sum((-2,-1))
    for _ in range(5):
        random_q=torch.linalg.qr(torch.randn_like(q)).Q
        assert torch.all(objective(q)>=objective(random_q)-1e-4)


def test_known_translation_and_missing_modality():
    torch.manual_seed(7);r=torch.randn(1,8,20,20);i=torch.zeros_like(r);i[...,1:,1:]=r[...,:-1,:-1]
    m=MR_SJPA(8,groups=2,stat_grid=20,shift_penalty=.001,shift_margin=.001)
    with torch.no_grad():m.rgb_residual_weight.fill_(1.);m.ir_residual_weight.fill_(1.)
    y,d=m.forward_with_diagnostics((r,i));assert d['offset'].tolist()==[[-1,-1]]
    y,d=m.forward_with_diagnostics((r,torch.zeros_like(i)));assert torch.equal(y,torch.cat((r,torch.zeros_like(i)),1));assert torch.equal(d['gate'],torch.zeros_like(d['gate']))
    assert torch.isfinite(y).all()


def test_batch_independence():
    torch.manual_seed(6);r=torch.randn(2,8,12,12);i=torch.randn_like(r);m=MR_SJPA(8,groups=2,stat_grid=8)
    with torch.no_grad():m.rgb_residual_weight.fill_(.4);m.ir_residual_weight.fill_(.4)
    whole=m((r,i));one=m((r[:1],i[:1]));assert torch.allclose(whole[:1],one,atol=2e-5,rtol=2e-5)


def test_real_model_build_and_forward():
    from ultralytics import YOLO
    m=YOLO(PROPOSAL_MODEL,task='obb').model.eval()
    assert sum(isinstance(x,MR_SJPA) for x in m.modules())==1
    with torch.no_grad():m(torch.randn(1,6,64,64))


def test_baseline_registry_and_view(tmp_path):
    from paper_mmrotate_runner import METHODS,dataset_view
    from PIL import Image
    from paper_c2former_convert import convert
    import pickle
    registry=json.loads(Path('PAPER_BASELINE_PROVENANCE.json').read_text());assert len(registry['paper_baselines'])==4
    assert set(METHODS)==set(PAPER_MODELS[2:])
    src=tmp_path/'src';cfg={'path':str(src),'names':['car']}
    for split in ('train','val','test'):
        for modality in ('rgb','ir'):
            d=src/modality/split;d.mkdir(parents=True);Image.new('RGB',(16,16),(50,60,70)).save(d/(split+'.jpg'))
        d=src/'labels'/split;d.mkdir(parents=True);(d/(split+'.txt')).write_text('0 .1 .1 .8 .1 .8 .8 .1 .8\n')
        cfg.update({split:'rgb/'+split,split+'_ir':'ir/'+split,split+'_labels':'labels/'+split})
    data=src/'data.yaml';data.write_text(yaml.safe_dump(cfg))
    for paired in (True,False):
        view=tmp_path/str(paired);meta=dataset_view(data,view,paired);assert meta['paired']==paired
        assert len(list((view/'test'/'images').glob('*.jpg')))==(2 if paired else 1)
        assert dataset_view(data,view,paired)==meta
        rows=[x for x in meta['rows'] if x['split']=='test'];pkl=tmp_path/'pred.pkl';pkl.write_bytes(pickle.dumps([[np.array([[8.,8.,6.,6.,0.,.9]])]]));mapping=tmp_path/'mapping.json';mapping.write_text(json.dumps(rows));out=tmp_path/'pred.json'
        assert convert(pkl,mapping,out,num_classes=1)==1 and json.loads(out.read_text())[0]['image_id']=='test'


def test_robustness_conditions():
    from paper_robustness import conditions
    c=conditions();assert len(c)==22 and {x['severity'] for x in c if x['kind']=='shift'}=={4,8,16}


def test_checkpoint_count(tmp_path):
    from paper_benchmark_runner import check_completed
    (tmp_path/'weights').mkdir();(tmp_path/'weights/best.pt').write_bytes(b'fixture')
    (tmp_path/'results.csv').write_text('epoch,x\n1,0\n2,0\n');assert not check_completed(tmp_path,3)
    (tmp_path/'results.csv').write_text('epoch,x\n1,0\n2,0\n3,0\n');assert check_completed(tmp_path,3)
