"""Train/evaluate real published OBB architectures from isolated upstream checkouts.
No substitute architectures. C2Former is paired; S2A-Net and Oriented R-CNN are RGB-only.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, hashlib
from pathlib import Path
from official_baseline_datasets import _items, _dota, _image
from paper_benchmark_eval import evaluate
from paper_c2former_convert import convert

METHODS={
 'c2former_obb':('https://github.com/yuanmaoxun/C2Former.git','', 'configs/s2anet/s2anet_c2former_fpn_1x_dota_le135.py'),
 's2anet_rgb':('https://github.com/open-mmlab/mmrotate.git','v0.3.4','configs/s2anet/s2anet_r50_fpn_1x_dota_le135.py'),
 'oriented_rcnn_rgb':('https://github.com/open-mmlab/mmrotate.git','v0.3.4','configs/oriented_rcnn/oriented_rcnn_r50_fpn_1x_dota_le90.py'),
}
def call(cmd, cwd=None, log=None, env=None):
    from paper_research_pipeline import execute
    execute(cmd,cwd=cwd,log=log,env=env)
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
def source_for(method,root,pin=''):
    url,tag,config=METHODS[method]; repo=Path(root)/('C2Former' if method=='c2former_obb' else 'MMRotate-0.3.4')
    if not (repo/'.git').is_dir():
        repo.parent.mkdir(parents=True,exist_ok=True)
        call(['git','clone','--depth','1',*(['--branch',tag] if tag else []),url,repo])
    if git(repo,'remote','get-url','origin').removesuffix('.git').lower()!=url.removesuffix('.git').lower():raise RuntimeError('Wrong upstream source')
    if pin and git(repo,'rev-parse','HEAD')!=pin:
        call(['git','fetch','--depth','1','origin',pin],cwd=repo); call(['git','checkout','--detach','FETCH_HEAD'],cwd=repo)
    if tag and git(repo,'rev-parse','HEAD')!=git(repo,'rev-list','-n','1',tag):raise RuntimeError('Wrong MMRotate release')
    if not (repo/config).is_file():raise FileNotFoundError(repo/config)
    return repo,git(repo,'rev-parse','HEAD'),repo/config

def dataset_view(data,view,paired):
    names,items=_items(data)
    # Content hash includes all source split bytes, not only YAML or names.
    from paper_benchmark_dataset import digest
    h=hashlib.sha256(Path(data).read_bytes())
    for split,rel,rgb,ir,lab,lines,size in items:
        h.update((split+'/'+rel.as_posix()+digest(rgb)+digest(ir)+digest(lab)).encode())
    fingerprint=h.hexdigest(); manifest=view/'view.json'
    if manifest.is_file():
        old=json.loads(manifest.read_text())
        if old['digest']!=fingerprint or old['paired']!=paired:raise RuntimeError('Stale upstream dataset view')
        return old
    if view.exists():shutil.rmtree(view)
    rows=[]
    for idx,(split,rel,rgb,ir,lab,lines,size) in enumerate(items,1):
        key=f'{idx:08d}'; images=view/split/'images'; anns=view/split/'annfiles'
        _image(rgb,images/f'{key}.jpg'); anns.mkdir(parents=True,exist_ok=True)
        if paired:_image(ir,images/f'{key}_tir.jpg')
        (anns/(key+('_tir' if paired else '')+'.txt')).write_text('\n'.join(_dota(l,names,size) for l in lines)+('\n' if lines else ''))
        rows.append({'split':split,'id':key,'source_rel':rel.as_posix(),'width':size[0],'height':size[1]})
    result={'digest':fingerprint,'paired':paired,'classes':names,'rows':rows}
    manifest.write_text(json.dumps(result,indent=2));return result

# Run under the actual legacy interpreter so config inheritance and dataset ordering
# are resolved by the upstream code, not guessed from directory iteration order.
LEGACY_HELPER=r'''
import sys,json,os
from pathlib import Path
import mmcv, torch, mmrotate
from mmrotate.datasets import build_dataset
from mmcv import Config
mode,base,output,view,method,epochs,imgsz,batch=sys.argv[1:9]
assert mmrotate.__version__.startswith('0.3.'), mmrotate.__version__
assert torch.cuda.is_available(), 'Legacy CUDA environment not ready'
cfg=Config.fromfile(base); view=Path(view); meta=json.loads((view/'view.json').read_text()); names=tuple(meta['classes'])
paired=method=='c2former_obb'
def patch_classes(x):
    if isinstance(x,dict):
        for k,v in x.items():
            if k=='num_classes':x[k]=len(names)
            else:patch_classes(v)
    elif isinstance(x,(list,tuple)):
        for v in x:patch_classes(v)
def patch_size(x):
    if isinstance(x,dict):
        for k,v in x.items():
            if k=='img_scale':x[k]=(int(imgsz),int(imgsz))
            else:patch_size(v)
    elif isinstance(x,(list,tuple)):
        for v in x:patch_size(v)
patch_classes(cfg.model)
if paired:
    cfg.model.backbone.pretrained=None
    cfg.model.backbone.fmap_size=(int(imgsz)//4,int(imgsz)//4)
else:
    if 'pretrained' in cfg.model.backbone:cfg.model.backbone.pretrained=None
    if 'init_cfg' in cfg.model.backbone:cfg.model.backbone.init_cfg=None
cfg.load_from=None
for split in ('train','val','test'):
    d=cfg.data[split]
    d.type='DroneVehicleDataset' if paired else 'DOTADataset'
    d.classes=names;d.ann_file=str(view/split/'annfiles');d.img_prefix=str(view/split/'images')
    if 'data_root' in d:d.data_root=None
    if split != 'train':d.filter_empty_gt=False
    patch_size(d.pipeline)
# Same score floor and max detections; keep the published model-specific NMS.
head=cfg.model.test_cfg.get('rcnn',cfg.model.test_cfg)
head.score_thr=.001;head.max_per_img=300
cfg.data.samples_per_gpu=1 if paired else int(batch);cfg.data.workers_per_gpu=0
if 'train_dataloader' in cfg.data:cfg.data.train_dataloader.samples_per_gpu=cfg.data.samples_per_gpu
old_epochs=int(cfg.runner.max_epochs)
cfg.runner.max_epochs=int(epochs)
cfg.checkpoint_config.interval=1
# Rescale upstream step schedule to new epoch budget, preserving schedule shape.
if cfg.get('lr_config') and isinstance(cfg.lr_config.get('step'),(list,tuple)):
    cfg.lr_config.step=sorted(set(max(1,min(int(epochs)-1,round(int(epochs)*x/old_epochs))) for x in cfg.lr_config.step))
cfg.evaluation.interval=1
if 'save_best' in cfg.evaluation:cfg.evaluation.pop('save_best')
cfg.dump(output)
test=cfg.data.test.copy();test.test_mode=True;ds=build_dataset(test)
ids=[]
for row in ds.data_infos:
    name=row.get('filename',row.get('file_name',row.get('id','')))
    if isinstance(name,(list,tuple)):name=name[0]
    if not name:raise RuntimeError('Cannot obtain actual upstream dataset image ID')
    ids.append(Path(str(name)).stem.split('_')[0])
lookup={r['id']:r for r in meta['rows'] if r['split']=='test'}
assert len(ids)==len(lookup) and len(set(ids))==len(ids) and set(ids)==set(lookup), 'Upstream dataset order/membership mismatch'
Path(output+'.mapping.json').write_text(json.dumps([lookup[x] for x in ids]))
'''

LEGACY_PREDICT=r"""
import sys,json
from pathlib import Path
import torch,mmcv
from mmcv import Config
from mmcv.runner import load_checkpoint,wrap_fp16_model
from mmcv.parallel import MMDataParallel
from mmdet.apis import single_gpu_test
from mmdet.datasets import build_dataloader
from mmrotate.datasets import build_dataset
from mmrotate.models import build_detector
cfg_path,ckpt,out,view,mapping=sys.argv[1:]
cfg=Config.fromfile(cfg_path); cfg.data.test.test_mode=True
meta=json.loads((Path(view)/'view.json').read_text()); lookup={r['id']:r for r in meta['rows'] if r['split']=='test'}
ds=build_dataset(cfg.data.test); ids=[Path(str(r['filename'])).stem.split('_')[0] for r in ds.data_infos]
assert len(ids)==len(lookup) and set(ids)==set(lookup) and len(set(ids))==len(ids)
loader=build_dataloader(ds,samples_per_gpu=1,workers_per_gpu=0,dist=False,shuffle=False)
cfg.model.train_cfg=None; cfg.model.pretrained=None
model=build_detector(cfg.model,test_cfg=cfg.get('test_cfg'))
if cfg.get('fp16') is not None:wrap_fp16_model(model)
load_checkpoint(model,ckpt,map_location='cpu',strict=True); model.CLASSES=ds.CLASSES
model=MMDataParallel(model.cuda(0),device_ids=[0]); results=single_gpu_test(model,loader)
assert len(results)==len(ids)
mmcv.dump(results,out); Path(mapping).write_text(json.dumps([lookup[x] for x in ids]))
"""

def run_job(method,seed,*,python,data,workspace,jobdir,epochs,batch,imgsz,source_pin='',eval_only=False,condition='clean',checkpoint=None):
    python=Path(python).resolve();data=Path(data).resolve();workspace=Path(workspace).resolve();jobdir=Path(jobdir).resolve()
    if not python.is_file():raise FileNotFoundError('Provide compatible MMRotate 0.3.x interpreter')
    repo,sha,base=source_for(method,workspace/'sources',source_pin)
    jobdir.mkdir(parents=True,exist_ok=True)
    view=workspace/'views'/('paired' if method=='c2former_obb' else 'rgb')/condition
    meta=dataset_view(data,view,method=='c2former_obb')
    env={**os.environ,'PYTHONPATH':str(repo),'WANDB_MODE':'disabled','PYTHONHASHSEED':str(seed)}
    config=jobdir/'upstream_config.py'; helper=jobdir/'prepare_config.py';helper.write_text(LEGACY_HELPER)
    call([python,helper,'config',base,config,view,method,epochs,imgsz,batch],cwd=repo,env=env,log=jobdir/'config.log')
    intent={'method':method,'seed':seed,'source_commit':sha,'data_digest':meta['digest'],'common_data_digest':__import__('paper_research_pipeline').dataset_identity(data),'epochs':epochs,'batch':batch,'imgsz':imgsz,'config_sha256':hashlib.sha256(config.read_bytes()).hexdigest()}
    intentpath=jobdir/'job_intent.json'
    if intentpath.exists() and json.loads(intentpath.read_text())!=intent:raise RuntimeError('Conflicting legacy job settings')
    intentpath.write_text(json.dumps(intent,indent=2))
    train=jobdir/'train';train.mkdir(exist_ok=True)
    ckpt=Path(checkpoint) if eval_only else train/'latest.pth'
    def epoch():
        if not ckpt.is_file():return 0
        return int(subprocess.check_output([str(python),'-c',"import torch,sys; print(int(torch.load(sys.argv[1],map_location='cpu')['meta']['epoch']))",str(ckpt)],cwd=repo,env=env,text=True).strip().splitlines()[-1])
    if not eval_only and epoch()<epochs:
        cmd=[python,'tools/train.py',config,'--work-dir',train,'--seed',seed,'--deterministic']
        if ckpt.is_file():cmd+=['--resume-from',ckpt]
        call(cmd,cwd=repo,env=env,log=jobdir/'train.log')
    if epoch()<epochs:raise RuntimeError('Incomplete official checkpoint')
    pred=jobdir/'predictions.pkl'; out=jobdir/'predictions.json'; receipt=jobdir/'common_obb_receipt.json'
    from paper_benchmark_dataset import digest
    stamp={'checkpoint':digest(ckpt),'config':intent['config_sha256'],'dataset':meta['digest'],'source':sha}
    witness=jobdir/'prediction_intent.json'
    if not pred.is_file() or not Path(str(config)+'.actual_mapping.json').is_file() or not witness.is_file() or json.loads(witness.read_text())!=stamp:
        pred.unlink(missing_ok=True); predictor=jobdir/'predict_upstream.py';predictor.write_text(LEGACY_PREDICT)
        call([python,predictor,config,ckpt,pred,view,Path(str(config)+'.actual_mapping.json')],cwd=repo,env=env,log=jobdir/'test.log');witness.write_text(json.dumps(stamp))
    convert(pred,Path(str(config)+'.actual_mapping.json'),out,num_classes=len(meta['classes']))
    return evaluate(data,out,ckpt,method,seed,sha,receipt)
