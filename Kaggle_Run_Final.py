"""Kaggle cell/script: bounded session, explicit licenses, no substitute models."""
import os, sys, time, shutil, subprocess, signal, zipfile
from pathlib import Path

START = time.monotonic()
DEADLINE = START + 12 * 3600
BASE = Path(os.environ.get('KAGGLE_WORK_ROOT', '/kaggle/working'))
REPO = BASE / 'Ty_Linh_Final_Research'
WORK = BASE / 'ty_linh_research_work'
STAGE = os.environ.get('RESEARCH_STAGE', 'all')

def run(cmd, cwd=None):
    left = DEADLINE - time.monotonic() - 25
    if left <= 0:
        raise TimeoutError('Session budget exhausted; preserve work directory.')
    proc = subprocess.Popen([str(x) for x in cmd], cwd=cwd, start_new_session=True)
    try:
        code = proc.wait(timeout=left)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise TimeoutError('12-hour session cap reached; current epoch may be incomplete.')
    if code:
        raise subprocess.CalledProcessError(code, cmd)

def main():
    if STAGE not in {'plan','all','sweep','final','ablation','robustness','report'}:
        raise ValueError('Unknown RESEARCH_STAGE')
    BASE.mkdir(parents=True, exist_ok=True)
    if not (REPO/'LAYOUT_MANIFEST.json').exists():
        archives = sorted(Path('/kaggle/input').rglob('Ty_Linh_Final_Research.zip'))
        if len(archives) != 1:
            raise RuntimeError('Upload exactly one Ty_Linh_Final_Research.zip as Kaggle input.')
        with zipfile.ZipFile(archives[0]) as z:
            for member in z.infolist():
                if not (BASE/member.filename).resolve().is_relative_to(REPO.resolve()):
                    raise ValueError('Unexpected archive path: '+member.filename)
            z.extractall(BASE)
    prior = os.environ.get('PREVIOUS_RESEARCH_DATASET_DIR')
    if prior:
        prior = Path(prior)
        if (prior/'ty_linh_research_work').is_dir(): prior=prior/'ty_linh_research_work'
        if not prior.is_dir(): raise FileNotFoundError(prior)
        if not (prior/'research').is_dir(): raise RuntimeError('Previous output has no research directory')
        for name in ('research','datasets','upstream','ETFNet_official_author'):
            if (prior/name).is_dir() and not (WORK/name).exists():
                shutil.copytree(prior/name, WORK/name)
    run([sys.executable,'layout_manager.py','check'], REPO)
    run([sys.executable,'layout_manager.py','restore'], REPO)
    if STAGE != 'plan':
        run([sys.executable,'-m','pip','install','-e','.'], REPO)
        run([sys.executable,'-m','pip','install','-r','requirements-data.txt'], REPO)
    args=[sys.executable,'paper_research_pipeline.py','--work',WORK,'--stage',STAGE,
          '--max-new-training-jobs',os.environ.get('MAX_NEW_TRAINING_JOBS','8'),
          '--max-new-evaluations',os.environ.get('MAX_NEW_EVALUATIONS','63')]
    if os.environ.get('ACCEPT_DATASET_LICENSES') == '1': args += ['--accept-license']
    for key, opt in [('C2FORMER_PYTHON','--c2former-python'),('MMROTATE_PYTHON','--mmrotate-python'),('ETFNET_SHA','--etfnet-sha'),('C2FORMER_SHA','--c2former-sha')]:
        if os.environ.get(key): args += [opt,os.environ[key]]
    run(args,REPO)

if __name__ == '__main__':
    try:
        main()
    except TimeoutError as e:
        print(str(e),file=sys.stderr)
        print(f'Preserve {WORK} for subsequent sessions.',file=sys.stderr)
        sys.exit(124)
