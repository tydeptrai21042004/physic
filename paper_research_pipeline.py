"""Single-proposal research queue with four published OBB baselines and a common evaluator."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

DATASETS = ('vedai', 'dronevehicle', 'm3fd')
SEEDS = (0, 1, 2)
PAPER_MODELS = ('mr_sjpa_proposal', 'etfnet_official_paper', 'c2former_obb', 's2anet_rgb', 'oriented_rcnn_rgb')
LEGACY_MODELS = PAPER_MODELS[2:]
METHOD_NAMES = dict(zip(PAPER_MODELS, ('Proposal method', 'ETFNet', 'C2Former', 'S2A-Net (RGB)', 'Oriented R-CNN (RGB)')))
ABLATIONS = {
    'no_spatial': 1,
    'no_procrustes_spatial_only': 2,
    'no_reliability_gate': 3,
    'no_trust_projection': 4,
    'ir_residual_only': 5,
    'raw_concat_control': 6,
    'no_identity_anchor': 7,
}
PROPOSAL_MODEL = 'ultralytics/cfg/models/etfnet/proposal.yaml'
PAPER_MODEL = 'ultralytics/cfg/models/etfnet/etfnet_P2_CAFEM_TGF.yaml'
DEFAULTS = {'trust_radius': 0.25, 'coherence_tau': 0.30, 'groups': 32,
            'stat_grid': 16, 'shift_penalty': 0.01, 'shift_margin': 0.01, 'anchor_margin': 0.10}
VALUES = {'trust_radius': (0.10, 0.25, 0.50),
          'coherence_tau': (0.20, 0.30, 0.40),
          'groups': (16, 32, 64),
          'stat_grid': (8, 16, 24),
          'shift_penalty': (0.00, 0.01, 0.03),
          'shift_margin': (0.00, 0.01, 0.03),
          'anchor_margin': (0.02, 0.10, 0.50)}
SWEEP_COUNT = 1 + sum(sum(v != DEFAULTS[k] for v in vals) for k,vals in VALUES.items())

@dataclass(frozen=True)
class Job:
    id: str
    dataset: str
    stage: str
    method: str
    seed: int
    epochs: int
    change: str = ''
    value: float | int | None = None
    ablation: int = 0


def make_plan(datasets=DATASETS, *, sweep_epochs=30, full_epochs=100):
    if sweep_epochs < 1 or full_epochs < 1:raise ValueError('Epoch budgets must be positive')
    if not datasets or len(datasets)!=len(set(datasets)) or any(x not in DATASETS for x in datasets):
        raise ValueError('Datasets must be unique supported names')
    result=[]
    for ds in datasets:
        result.append(Job(f'{ds}__sweep__default',ds,'sweep','mr_sjpa_proposal',0,sweep_epochs))
        for k, vals in VALUES.items():
            for v in vals:
                if v == DEFAULTS[k]:continue
                token=str(v).replace('.','p')
                result.append(Job(f'{ds}__sweep__{k}_{token}',ds,'sweep','mr_sjpa_proposal',0,sweep_epochs,k,v))
        for method in PAPER_MODELS:
            for seed in SEEDS:
                result.append(Job(f'{ds}__final__{method}__s{seed}',ds,'final',method,seed,full_epochs))
        for name,idx in ABLATIONS.items():
            for seed in SEEDS:
                result.append(Job(f'{ds}__ablation__{name}__s{seed}',ds,'ablation',f'ablation_{name}',seed,full_epochs,ablation=idx))
    return result


def write_plan(jobs,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data={'protocol':'MR-SJPA-Anchored-Joint-v3', 'datasets':sorted({j.dataset for j in jobs}),
          'seeds':list(SEEDS),'models':[m for m in PAPER_MODELS if any(j.method==m for j in jobs)],
          'jobs':[asdict(j) for j in jobs], 'counts':{
              'total_training':len(jobs), 'sweep':sum(j.stage=='sweep' for j in jobs),
              'final':sum(j.stage=='final' for j in jobs),
              'ablation':sum(j.stage=='ablation' for j in jobs)},
          'scope':'Two paired published baselines and two RGB-only published OBB reference detectors; local component variants only in ablation table',
          'note':'Training jobs only; clean and corruption evaluations reuse checkpoints.'}
    path.write_text(json.dumps(data,indent=2)+'\n')
    return data


def checksum(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def execute(cmd,*,cwd=None,env=None,log=None):
    cmd=list(map(str,cmd));print('$',' '.join(cmd),flush=True)
    if log:
        log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as fd:
            r=subprocess.run(cmd,cwd=cwd,env=env,stdout=fd,stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError('Command failed: '+' '.join(cmd)+'\n'+log.read_text(errors='replace')[-3500:])
    else:subprocess.run(cmd,cwd=cwd,env=env,check=True)


def load_validation_best(results_csv):
    """Only the VALIDATION mAP from the training log is used in sweep selection."""
    with Path(results_csv).open(newline='') as f: rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No training metrics in '+str(results_csv))
    keys=list(rows[0]); valid=[k for k in keys if 'map50-95' in k.lower().replace(' ','') and ('metrics' in k.lower() or 'val' in k.lower())]
    if len(valid)!=1:raise ValueError('Missing/ambiguous validation mAP50-95 in '+str(keys))
    vals=[float(r[valid[0]]) for r in rows if r.get(valid[0], '').strip()]
    if not vals or not all(0<=x<=1 for x in vals):raise ValueError('Bad validation metrics')
    return max(vals)


def cfg_values(job, winner=None):
    d=dict(DEFAULTS if winner is None else winner)
    if job.stage=='sweep' and job.change:d[job.change]=job.value
    if job.ablation not in range(8):raise ValueError('Invalid ablation')
    return d


def model_config(template, output, names, values, ablation=0):
    import yaml
    output=Path(output)
    original=yaml.safe_load(Path(template).read_text())
    if not isinstance(original,dict) or not original.get('backbone'):raise ValueError('Invalid model YAML')
    matches=[l for l in original['backbone'] if isinstance(l,list) and len(l)>=4 and l[2]=='MR_SJPA']
    if len(matches)!=1:raise ValueError('Expected exactly one proposed MR_SJPA layer')
    l=matches[0]
    # Parsed layer prepends feature channels internally. The original YAML has
    # nine base args, ablation ID, and identity-anchor margin.
    l[3]=[int(values['groups']),int(values['stat_grid']),0.001,
          float(values['coherence_tau']),10.0,float(values['trust_radius']),
          1,float(values['shift_penalty']),float(values['shift_margin']),int(ablation),float(values['anchor_margin'])]
    original['nc']=len(names)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(yaml.safe_dump(original,sort_keys=False))
    return output


def dataset_names(data_yaml):
    import yaml
    x=yaml.safe_load(Path(data_yaml).read_text())['names']
    if isinstance(x,dict):x=[x[k] for k in sorted(x,key=lambda k:int(k))]
    if not x or len(set(x))!=len(x):raise ValueError('Invalid class order')
    return x


def prepare_dataset(repo,work,dataset,accept_license,split_seed,test_fraction):
    if not accept_license:raise PermissionError('Review dataset license and pass --accept-license')
    from paper_three_datasets import run
    root=work/'datasets'
    run([dataset],output=root,accept_license=True,split_seed=split_seed,test_fraction=test_fraction,
        validation_fingerprint='sha256')
    yamlpath=root/dataset/'paper_heldout/data.yaml'
    if not yamlpath.is_file():raise RuntimeError('No held-out dataset created')
    return yamlpath


def _source_path(repo,work,method,etfnet_sha):
    if method.startswith('ablation_') or method=='mr_sjpa_proposal':return repo
    if method=='etfnet_official_paper':
        from paper_benchmark_runner import official_source
        official_source(work/'ETFNet_official_author',etfnet_sha)
        return work/'ETFNet_official_author'
    raise ValueError('C2Former requires the separate authors MMRotate workflow')


def train_and_maybe_test(job,*,repo,work,data_yaml,config,source,seed_results,device,batch,imgsz,validation_only=False,source_commit=''):
    """Run a real training/validation and optionally one held-out test.

    Completeness requires an actual checkpoint, final results.csv epoch, and,
    for tests, actual predictions.json and a common OBB receipt.
    """
    from paper_benchmark_runner import check_completed
    jobdir=seed_results/job.id;jobdir.mkdir(parents=True,exist_ok=True)
    cfg=Path(config).resolve();data_yaml=Path(data_yaml).resolve();source=Path(source).resolve()
    intent={'job':asdict(job),'data_yaml_sha256':checksum(data_yaml),
            'config_sha256':checksum(cfg),'source_path':str(source),'source_commit':source_commit,'dataset_content_digest':dataset_identity(data_yaml),'imgsz':imgsz,'batch':batch}
    intent_path=jobdir/'job_intent.json'
    if intent_path.exists() and json.loads(intent_path.read_text())!=intent:
        raise RuntimeError('Conflicting resumed job settings: '+job.id)
    intent_path.write_text(json.dumps(intent,indent=2)+'\n')
    env=os.environ.copy();env['PYTHONPATH']=str(source)
    env.update(WANDB_MODE='disabled',PYTHONHASHSEED=str(job.seed),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    imported=subprocess.check_output([sys.executable,'-c','import ultralytics;print(ultralytics.__file__)'],cwd=source,env=env,text=True).strip()
    if not Path(imported).resolve().is_relative_to(source):raise RuntimeError('Wrong official source: '+imported)
    worker=repo/'paper_benchmark_worker.py'
    train=jobdir/'train'
    if not check_completed(train,job.epochs):
        resume=next((train/x for x in ('weights/last-resume.pt','weights/last.pt') if (train/x).exists()),None)
        cmd=[sys.executable,worker,'--phase','train','--source',source,'--model',cfg,'--data',data_yaml,
             '--project',jobdir,'--name','train','--seed',job.seed,'--epochs',job.epochs,
             '--batch',batch,'--imgsz',imgsz,'--device',device]
        if resume:cmd+=['--resume',resume]
        execute(cmd,cwd=source,env=env,log=jobdir/'train.log')
    if not check_completed(train,job.epochs):raise RuntimeError('Incomplete training: '+job.id)
    best=train/'weights/best.pt'
    if not best.is_file():raise RuntimeError('Missing checkpoint')
    output={'id':job.id,'method':job.method,'dataset':job.dataset,'seed':job.seed,
            'best_checkpoint':str(best),'checkpoint_sha256':checksum(best),
            'val_best_map50_95':load_validation_best(train/'results.csv'),
            'status':'trained','source_commit':source_commit,'job_intent_sha256':checksum(intent_path)}
    (jobdir/'training_receipt.json').write_text(json.dumps(output,indent=2)+'\n')
    if validation_only:return output
    return test_trained(job,repo,jobdir,source,data_yaml,best,batch,imgsz,device,source_commit)


def test_trained(job,repo,jobdir,source,data_yaml,best,batch,imgsz,device,source_commit):
    env=os.environ.copy();env['PYTHONPATH']=str(source);env['WANDB_MODE']='disabled'
    pred=jobdir/'test_eval/predictions.json';metrics=jobdir/'test_worker.json';receipt=jobdir/'common_obb_receipt.json'
    stamp={'checkpoint':checksum(best),'data':dataset_identity(data_yaml),'source':source_commit,'batch':batch,'imgsz':imgsz}
    witness_file=jobdir/'prediction_intent.json'
    if not pred.is_file() or not metrics.is_file() or not witness_file.is_file() or json.loads(witness_file.read_text())!=stamp:
        pred.unlink(missing_ok=True);metrics.unlink(missing_ok=True)
        execute([sys.executable,repo/'paper_benchmark_worker.py','--phase','test',
                 '--source',source,'--model',best,'--data',data_yaml,'--project',jobdir,'--name','test_eval',
                 '--seed',job.seed,'--epochs',job.epochs,'--batch',batch,'--imgsz',imgsz,
                 '--device',device,'--metrics-path',metrics],
                cwd=source,env=env,log=jobdir/'test.log')
        witness_file.write_text(json.dumps(stamp,indent=2))
    witness=json.loads(metrics.read_text())
    if witness.get('status')!='completed' or witness.get('split')!='test' or not pred.exists():
        raise RuntimeError('No trustworthy test evidence: '+job.id)
    if witness.get('predictions_sha256') and witness['predictions_sha256']!=checksum(pred):
        raise RuntimeError('Predictions changed since validation')
    execute([sys.executable,repo/'paper_benchmark_eval.py','--data',data_yaml,'--pred',pred,
             '--checkpoint',best,'--method',job.method,'--seed',job.seed,
             '--source-commit',source_commit or 'proposal_local_source','--out',receipt],
            cwd=repo,log=jobdir/'common_eval.log')
    data=json.loads(receipt.read_text())
    if data.get('status')!='completed':raise RuntimeError('Incomplete OBB evaluation')
    return data


def choose_winner(ds, jobs, root):
    rows=[]
    for j in jobs:
        if j.dataset!=ds or j.stage!='sweep':continue
        path=root/j.id/'training_receipt.json'
        if not path.is_file():raise RuntimeError('Complete all proposal sweeps before selecting hyperparameters: '+j.id)
        r=json.loads(path.read_text())
        if r.get('status')!='trained' or not receipt_valid(path,training=True):raise RuntimeError('Sweep not completed: '+j.id)
        rows.append((float(r['val_best_map50_95']),j))
    if len(rows)!=SWEEP_COUNT:raise RuntimeError(f'Sweep needs {SWEEP_COUNT} completed trials')
    score,job=sorted(rows,key=lambda t:(-t[0],t[1].id))[0]
    vals=cfg_values(job)
    return {'dataset':ds,'winning_job':job.id,'validation_map50_95':score,
            'parameters':vals,'selection_seed':0,'selection_epochs':job.epochs,
            'evidence':'best validation metric only; test split not used'}


def report_results(ds,jobs,job_root,output):
    from paper_benchmark_stats import generate,_stats,_paired
    output.mkdir(parents=True,exist_ok=True)
    selected=[j for j in jobs if j.dataset==ds and j.stage in ('final','ablation')]
    rows={}
    for j in selected:
        receipt=job_root/j.id/'common_obb_receipt.json'
        if not receipt.is_file():raise RuntimeError('Cannot report without actual test predictions: '+j.id)
        r=json.loads(receipt.read_text())
        if r.get('method')!=j.method or r.get('seed')!=j.seed or not receipt_valid(receipt):raise RuntimeError('Invalid receipt '+j.id)
        rows[j.id]=r
    main=[rows[j.id] for j in selected if j.stage=='final']
    generate(main,output/'paper_comparison',dataset_name=ds,required_methods=PAPER_MODELS)
    from paper_benchmark_stats import _stats
    perclass_rows=[]
    for method in sorted({r['method'] for r in main}):
        group=sorted((r for r in main if r['method']==method),key=lambda r:r['seed'])
        common_classes=set.intersection(*(set(r.get('per_class',{})) for r in group))
        for classname in sorted(common_classes):
            x=_stats([float(r['per_class'][classname]['ap50']) for r in group])
            y=_stats([float(r['per_class'][classname]['map50_95']) for r in group])
            perclass_rows.append([method,classname,x['mean'],x['sd'],y['mean'],y['sd']])
    with (output/'per_class_test_AP.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','class','ap50_mean','ap50_sd','map50_95_mean','map50_95_sd'])
        w.writerows(perclass_rows)
    # Ensure every ablation follows exactly the same held-out evaluation contract.
    keys=('dataset_digest','split_digest','class_order','iou_thresholds','evaluator_id','eval_geometry','eval_split')
    anchor=main[0]
    for r in rows.values():
        if any(r[k]!=anchor[k] for k in keys):raise ValueError('Mismatch between ablation and full reference')
    full={j.seed:rows[j.id] for j in selected if j.method=='mr_sjpa_proposal'}
    table=[{'ablation':'full_proposal',**{m:_stats([full[s][m] for s in SEEDS]) for m in ('map50','map50_95')}}];paired={}
    for name in ABLATIONS:
        items=[rows[j.id] for j in selected if j.method=='ablation_'+name]
        items=sorted(items,key=lambda r:r['seed'])
        if len(items)!=3 or set(r['seed'] for r in items)!=set(SEEDS):raise RuntimeError('Missing ablation seed')
        metrics={m:_stats([r[m] for r in items]) for m in ('map50','map50_95')}
        paired[name]={m:_paired([full[s][m] for s in SEEDS],[items[s][m] for s in SEEDS])
                      for m in ('map50','map50_95')}
        table.append({'ablation':name,'map50':metrics['map50'],'map50_95':metrics['map50_95']})
    (output/'ablation_stats.json').write_text(json.dumps({'per_method':table,'paired_vs_full':paired},indent=2)+'\n')
    with (output/'ablation_table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['Ablation','mAP50 mean','mAP50 SD','mAP50-95 mean','mAP50-95 SD'])
        for x in table:w.writerow([x['ablation'],x['map50']['mean'],x['map50']['sd'],x['map50_95']['mean'],x['map50_95']['sd']])
    lines=['\\begin{tabular}{lcc}','\\toprule','MR-SJPA component removal & mAP@0.5 & mAP@0.5:0.95 \\\\','\\midrule']
    for x in table:
        a=x['map50'];b=x['map50_95'];lines.append(f"{x['ablation'].replace('_',' ')} & {100*a['mean']:.2f} $\\pm$ {100*a['sd']:.2f} & {100*b['mean']:.2f} $\\pm$ {100*b['sd']:.2f} \\\\")
    lines+=['\\bottomrule','\\end{tabular}']
    (output/'ablation_table.tex').write_text('\n'.join(lines)+'\n')
    (output/'results_status.json').write_text(json.dumps({'dataset':ds,'completed':True,'n_training_jobs':len([j for j in jobs if j.dataset==ds]),
         'paper_baselines':list(PAPER_MODELS[1:]),
         'dataset_geometry':'converted_HBB_not_native_OBB' if ds=='m3fd' else 'native_OBB',
         'note':'3 seeds have insufficient exact sign-flip power for p<0.05'},indent=2)+'\n')


def dataset_identity(data_yaml):
    """Digest the immutable dataset manifest; generated corruption views have separate manifests."""
    from functools import lru_cache
    return _dataset_identity(str(Path(data_yaml).resolve()))

from functools import lru_cache
@lru_cache(maxsize=128)
def _dataset_identity(data_yaml):
    import yaml
    p=Path(data_yaml); cfg=yaml.safe_load(p.read_text()); root=Path(cfg.get('path',p.parent))
    if not root.is_absolute():root=(p.parent/root).resolve()
    h=hashlib.sha256(p.read_bytes())
    for split in ('train','val','test'):
        for key in (split,split+'_ir',split+'_labels'):
            folder=root/cfg[key]
            for f in sorted(x for x in folder.rglob('*') if x.is_file() and x.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.txt')):
                h.update((key+'/'+f.relative_to(folder).as_posix()+'\0'+checksum(f)).encode())
    return h.hexdigest()


def source_identity(repo):
    h=hashlib.sha256((repo/'LAYOUT_MANIFEST.json').read_bytes())
    for p in sorted(repo.glob('*.py')):
        h.update(p.name.encode()+p.read_bytes())
    return h.hexdigest()


def receipt_valid(path,training=False):
    path=Path(path)
    if not path.is_file():return False
    try:
        r=json.loads(path.read_text()); ck=Path(r['best_checkpoint' if training else 'checkpoint'])
        if not ck.is_file() or checksum(ck)!=r['checkpoint_sha256']:return False
        if training:return r.get('status')=='trained' and (path.parent/'job_intent.json').is_file() and checksum(path.parent/'job_intent.json')==r['job_intent_sha256']
        pred=Path(r['prediction_source'])
        return r.get('status')=='completed' and pred.is_file() and checksum(pred)==r['prediction_sha256']
    except (ValueError,KeyError,OSError):return False


def legacy_job(args,repo,work,j,data_yaml,jobdir,*,eval_only=False,condition='clean',checkpoint=None):
    from paper_mmrotate_runner import run_job
    python=args.c2former_python if j.method=='c2former_obb' else (args.mmrotate_python or args.c2former_python)
    if not python:raise RuntimeError('Set --c2former-python and/or --mmrotate-python to a compatible MMRotate 0.3.x CUDA environment')
    return run_job(j.method,j.seed,python=python,data=data_yaml,workspace=work/'upstream'/j.dataset,
        jobdir=jobdir,epochs=j.epochs,batch=args.batch,imgsz=args.imgsz,
        source_pin=args.c2former_sha if j.method=='c2former_obb' else '',eval_only=eval_only,condition=condition,checkpoint=checkpoint)


def robustness_stage(args,repo,work,ds,jobs,*,budget):
    from paper_robustness import conditions,make_view,aggregate
    original=work/'datasets'/ds/'paper_heldout/data.yaml'
    if not original.is_file():raise FileNotFoundError('Prepare datasets first')
    base=work/'research'/'runs'/ds; robustness=work/'research'/'robustness'/ds
    rows=[]
    for cond in conditions():
        name=cond['id']; view=original if name=='clean' else make_view(original,robustness/'views'/name,cond)
        for j in (x for x in jobs if x.dataset==ds and x.stage=='final'):
            prior=base/j.id/'common_obb_receipt.json'
            if not receipt_valid(prior):raise RuntimeError('Missing completed final job '+j.id)
            clean=json.loads(prior.read_text()); ckpt=Path(clean['checkpoint'])
            if name=='clean':rows.append((name,j.method,clean));continue
            out=robustness/'predictions'/name/j.method/f'seed{j.seed}';out.mkdir(parents=True,exist_ok=True)
            path=out/'common_obb_receipt.json'
            if not receipt_valid(path) or json.loads(path.read_text())['checkpoint_sha256']!=clean['checkpoint_sha256']:
                if budget[0]<=0:return False
                if j.method in LEGACY_MODELS:legacy_job(args,repo,work,j,view,out,eval_only=True,condition=name,checkpoint=ckpt)
                else:
                    source=_source_path(repo,work,j.method,args.etfnet_sha)
                    sha=source_identity(repo) if source==repo else subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
                    if sha!=clean['source_commit']:raise RuntimeError('Source changed since training')
                    test_trained(j,repo,out,source,view,ckpt,args.batch,args.imgsz,args.device,sha)
                budget[0]-=1
            rows.append((name,j.method,json.loads(path.read_text())))
    aggregate(rows,work/'research'/'reports'/ds/'robustness')
    return True


def stage_for_dataset(args,repo,work,ds,jobs,budget):
    dsroot=work/'research'/'runs'/ds;dsroot.mkdir(parents=True,exist_ok=True)
    output=work/'research'/'reports'/ds
    if args.stage=='robustness':return robustness_stage(args,repo,work,ds,jobs,budget=args.evaluation_budget)
    if args.stage=='report':
        report_results(ds,jobs,dsroot,output)
        from paper_research_reports import export_sweep,export_figures
        choose_winner(ds,jobs,dsroot)
        export_sweep(ds,jobs,dsroot,output);export_figures(output);return True
    data_yaml=prepare_dataset(repo,work,ds,args.accept_license,args.split_seed,args.test_fraction)
    names=dataset_names(data_yaml); data_sha=dataset_identity(data_yaml); source_sha=source_identity(repo)
    def assert_intent(j,path,config,sha):
        intent=path.parent/'job_intent.json'
        if not intent.is_file():return False
        t=json.loads(intent.read_text())
        return t.get('job')==asdict(j) and t.get('source_commit')==sha and t.get('dataset_content_digest')==data_sha and t.get('config_sha256')==checksum(config) and t.get('batch')==args.batch and t.get('imgsz')==args.imgsz
    if args.stage in ('all','sweep'):
        for j in (x for x in jobs if x.dataset==ds and x.stage=='sweep'):
            cfg=model_config(repo/PROPOSAL_MODEL,work/'research'/'configs'/ds/(j.id+'.yaml'),names,cfg_values(j))
            receipt=dsroot/j.id/'training_receipt.json'
            if receipt_valid(receipt,training=True) and assert_intent(j,receipt,cfg,source_sha):continue
            if budget[0]<=0:return False
            train_and_maybe_test(j,repo=repo,work=work,data_yaml=data_yaml,config=cfg,source=repo,seed_results=dsroot,
                device=args.device,batch=args.batch,imgsz=args.imgsz,validation_only=True,source_commit=source_sha)
            budget[0]-=1
    if args.stage=='sweep':return True
    # Hyperparameters are selected ONLY from completed validation runs.
    winner=choose_winner(ds,jobs,dsroot);output.mkdir(parents=True,exist_ok=True)
    for j in (x for x in jobs if x.dataset==ds and x.stage=='sweep'):
        cfg=model_config(repo/PROPOSAL_MODEL,work/'research'/'configs'/ds/(j.id+'.yaml'),names,cfg_values(j))
        if not assert_intent(j,dsroot/j.id/'training_receipt.json',cfg,source_sha):raise RuntimeError('Sweep provenance changed: '+j.id)
    (output/'sweep_winner_validation_only.json').write_text(json.dumps(winner,indent=2)+'\n')
    from paper_research_reports import export_sweep,export_figures
    export_sweep(ds,jobs,dsroot,output)
    for j in (x for x in jobs if x.dataset==ds and x.stage in ('final','ablation')):
        if args.stage in ('final','ablation') and args.stage!=j.stage:continue
        receipt=dsroot/j.id/'common_obb_receipt.json'
        if j.method in LEGACY_MODELS:
            # Check persisted job settings before skipping; never substitute a local detector.
            intent=receipt.parent/'job_intent.json'
            if receipt_valid(receipt) and intent.is_file():
                t=json.loads(intent.read_text())
                if all(t.get(k)==v for k,v in {'method':j.method,'seed':j.seed,'epochs':j.epochs,'batch':args.batch,'imgsz':args.imgsz,'common_data_digest':data_sha}.items()) and (j.method!='c2former_obb' or not args.c2former_sha or t.get('source_commit')==args.c2former_sha):continue
                raise RuntimeError('Legacy job settings changed: '+j.id)
            if budget[0]<=0:return False
            legacy_job(args,repo,work,j,data_yaml,receipt.parent);budget[0]-=1;continue
        source=_source_path(repo,work,j.method,args.etfnet_sha)
        cfg=model_config(repo/PROPOSAL_MODEL,work/'research'/'configs'/ds/(j.id+'.yaml'),names,winner['parameters'],j.ablation) if source==repo else source/PAPER_MODEL
        sha=source_sha if source==repo else subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
        if receipt_valid(receipt) and assert_intent(j,receipt,cfg,sha):continue
        if budget[0]<=0:return False
        train_and_maybe_test(j,repo=repo,work=work,data_yaml=data_yaml,config=cfg,source=source,seed_results=dsroot,device=args.device,batch=args.batch,imgsz=args.imgsz,source_commit=sha)
        budget[0]-=1
    if args.stage=='all':report_results(ds,jobs,dsroot,output);export_figures(output)
    return True


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--work',type=Path,default=Path('/kaggle/working'))
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--stage',choices=['plan','all','sweep','final','ablation','robustness','report'],default='plan')
    p.add_argument('--c2former-python',type=Path);p.add_argument('--mmrotate-python',type=Path)
    p.add_argument('--etfnet-sha',default='');p.add_argument('--c2former-sha',default='')
    p.add_argument('--accept-license',action='store_true')
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--sweep-epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--imgsz',type=int,default=512)
    p.add_argument('--device',default='0');p.add_argument('--split-seed',type=int,default=991);p.add_argument('--test-fraction',type=float,default=.2)
    p.add_argument('--max-new-evaluations',type=int,default=999999);p.add_argument('--max-new-training-jobs',type=int,default=999999)
    args=p.parse_args(argv)
    if min(args.max_new_training_jobs,args.max_new_evaluations)<0 or args.batch<1 or args.imgsz<32:raise ValueError('Invalid options')
    repo=args.repo.resolve();work=args.work.resolve();work.mkdir(parents=True,exist_ok=True)
    jobs=make_plan(args.datasets,sweep_epochs=args.sweep_epochs,full_epochs=args.epochs)
    plan=write_plan(jobs,work/'research'/'experiment_plan.json');print('Training plan:',plan['counts'],flush=True)
    if args.stage=='plan':return 0
    if args.stage not in ('report','robustness') and not args.accept_license:raise PermissionError('Review dataset licenses first; then pass --accept-license')
    execute([sys.executable,repo/'layout_manager.py','restore'],cwd=repo)
    budget=[args.max_new_training_jobs];args.evaluation_budget=[args.max_new_evaluations]
    for ds in args.datasets:
        if not stage_for_dataset(args,repo,work,ds,jobs,budget):
            print('Session job budget reached; persist research folder and rerun identical settings.');return 0
    if args.stage in ('all','report'):
        from paper_research_reports import export_cross_dataset
        root=work/'research'/'reports';export_cross_dataset(root,args.datasets,root/'combined')
        shutil.make_archive(str(work/'Final_Paper_Results'),'zip',root)
    print('Completed requested stage:',args.stage);return 0

if __name__=='__main__':sys.exit(main())
