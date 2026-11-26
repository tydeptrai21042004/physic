"""ETFNet official-source acquisition and shared checkpoint checks."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path

METHODS={'etfnet_official_paper':'ultralytics/cfg/models/etfnet/etfnet_P2_CAFEM_TGF.yaml'}
AUTHOR='https://github.com/lansimtech/ETFNet.git'


def run(cmd,*,cwd=None,env=None,log=None):
    cmd=[str(x) for x in cmd]
    print('$',' '.join(cmd),flush=True)
    if log:
        log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as f:
            result=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            tail=log.read_text(errors='replace')[-5000:]
            raise RuntimeError(f'Command failed ({result.returncode}): {cmd}\n{tail}\nFull log: {log}')
    else:subprocess.run(cmd,cwd=cwd,env=env,check=True)


def get_source_from_uploaded_zip(zip_path,destination):
    if destination.exists() and (destination/'layout_manager.py').exists():return destination
    with zipfile.ZipFile(zip_path) as z:
        paths=[p for p in z.namelist() if p.endswith('layout_manager.py')]
        if len(paths)!=1:raise RuntimeError('ZIP does not contain exactly one expected source root')
        prefix=paths[0][:-len('layout_manager.py')]
        if any(name.startswith('/') or '..' in Path(name).parts for name in z.namelist()):
            raise ValueError('Unsafe ZIP path')
        destination.mkdir(parents=True,exist_ok=True)
        for entry in z.infolist():
            if not entry.filename.startswith(prefix) or entry.is_dir():continue
            rel=entry.filename[len(prefix):]
            if not rel:continue
            target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(entry) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
    return destination


def official_source(path,pin=''):
    if not (path/'.git').exists():
        run(['git','clone','--depth','1',AUTHOR,path])
    if pin:
        run(['git','fetch','--depth','1','origin',pin],cwd=path)
        run(['git','checkout','--detach','FETCH_HEAD'],cwd=path)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
    origin=subprocess.check_output(['git','remote','get-url','origin'],cwd=path,text=True).strip()
    if origin.rstrip('/').removesuffix('.git').lower()!=AUTHOR.rstrip('/').removesuffix('.git').lower():
        raise RuntimeError('Not the ETFNet authors official repository: '+origin)
    expected=path/METHODS['etfnet_official_paper']
    if not expected.is_file():
        raise FileNotFoundError('Author source does not provide intended paper architecture: '+str(expected))
    return sha


def check_completed(run_path,epochs):
    best=run_path/'weights/best.pt';csv_file=run_path/'results.csv'
    if not best.is_file() or not csv_file.is_file():return False
    with csv_file.open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows:return False
    last=rows[-1];epoch=next((v for k,v in last.items() if k.strip().lower()=='epoch'),None)
    if epoch is None:return False
    return len(rows)>=epochs and float(epoch)>=epochs-1


