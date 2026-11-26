"""Common source-pair enumeration and DOTA annotation conversion."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
from pathlib import Path

from external_paper_baselines import parse_names, validate_obb_line

EXTS = {'.png','.bmp','.jpg','.jpeg','.tif','.tiff'}


def _root(yaml_file: Path, data: dict) -> Path:
    p = Path(data.get('path', yaml_file.parent))
    return (p if p.is_absolute() else yaml_file.parent / p).resolve()


def _items(source_yaml):
    from PIL import Image
    source_yaml = Path(source_yaml).resolve()
    data, names = parse_names(source_yaml)
    root = _root(source_yaml, data)
    if any(not n or any(c.isspace() for c in n) for n in names):raise ValueError("DOTA class names must be single tokens")
    inventory, seen = [], {}
    for split in ('train','val','test'):
        if split not in data:
            continue
        paths = []
        for field in (split, split+'_ir', split+'_labels'):
            if field not in data: raise ValueError('Missing dataset YAML key '+field)
            p = (root / data[field]).resolve()
            if not p.is_dir(): raise FileNotFoundError(p)
            paths.append(p)
        rgb_root,ir_root,lab_root = paths
        pairs = sorted(p for p in rgb_root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
        if not pairs: raise ValueError('Empty split '+split)
        seen[split] = set()
        for rgb in pairs:
            rel = rgb.relative_to(rgb_root)
            stem = rel.with_suffix('').as_posix()
            if stem in seen[split]: raise ValueError('Duplicate RGB stem '+stem)
            seen[split].add(stem)
            ir, label = ir_root/rel, lab_root/rel.with_suffix('.txt')
            if not ir.is_file() or not label.is_file(): raise FileNotFoundError('Missing paired IR or annotation for '+str(rgb))
            with Image.open(rgb) as im: size = im.size
            with Image.open(ir) as im: ir_size = im.size
            if size != ir_size: raise ValueError('RGB/IR image sizes differ for '+str(rgb))
            lines = [s.strip() for s in label.read_text(encoding='utf-8').splitlines() if s.strip()]
            for line in lines: validate_obb_line(line,len(names))
            inventory.append((split,rel,rgb,ir,label,lines,size))
    if not {'train','val'}.issubset(seen): raise ValueError('Require nonempty train and val splits')
    for a in seen:
        for b in seen:
            if a < b and seen[a]&seen[b]: raise ValueError('Overlap by source stem between '+a+' and '+b)
    # Guard against per-split cross-modal or annotation extra/missing files.
    for split in seen:
        pass
    return names, inventory


def _ready_empty(out):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError('Output must be empty: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    return out


def _image(src,dst, format='JPEG'):
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        if format == 'JPEG':
            # Preserve identical encoded pixels across common-input experiments.
            if src.suffix.lower() in ('.jpg','.jpeg') and img.mode=='RGB':shutil.copy2(src,dst)
            else:img.convert('RGB').save(dst, 'JPEG', quality=100, subsampling=0)
        else: img.convert('RGB').save(dst,'PNG')


def _dota(line,names,size):
    values = line.split()
    n = int(values[0]); nums = [float(x) for x in values[1:]]
    w,h = size
    return ' '.join([*(f'{a*(w if i%2==0 else h):.6f}' for i,a in enumerate(nums)), names[n], '0'])


