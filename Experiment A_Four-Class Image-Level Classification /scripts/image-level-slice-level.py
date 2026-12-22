#!/usr/bin/env python
# coding: utf-8

# Experiment A — four-class image-level OASIS
# 
# Purpose for the Brain Informatics revision: reproduce the method of the original novel.py image-level 70/15/15 stratified splitting, audit the real analysis partitions, measure pairwise participant overlap, and train VGG-19, ResNet-50 and ViT-B/16 on exactly the same split using two NVIDIA T4 GPUs.
# 
# Scientific warning: This is a deliberately leakage-prone image-level evaluation. The reconstructed split is not participant-independent. A corrected four-class image-level baseline must not be described as independent clinical validation. In addition, because the original code enumerated files through unsorted os.listdir, a new sorted manifest may not reproduce the exact historical image assignments. It reconstructs the procedure, not a guaranteed historical run. We already completed three-class grouped study remains the appropriate participant-independent comparison.
# 
# We created a new file for this so we do not mix this output folder with the three-class participant-grouped experiment.

# Dependencies and environment: Turn on GPU T4 ×2 and Internet (needed for ImageNet weights). Attach the OASIS Kaggle dataset. The next cell prints both GPUs.

# In[2]:


get_ipython().run_line_magic('pip', '-q install timm seaborn')
import sys, subprocess
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], check=False)
print('Python:', sys.version.split()[0])


# Locating the attached OASIS dataset: The previous user session mounted it at /kaggle/input/datasets. This cell detects a folder containing all four class directories and validates that source image files exist. It does not assume the Kaggle mount folder is named imagesoasis.

# In[3]:


from pathlib import Path
import re
INPUT = Path('/kaggle/input')
assert INPUT.is_dir(), 'This code must run inside a Kaggle Notebook.'
print('Kaggle attachments:', [p.name for p in INPUT.iterdir()])
classes = {'milddementia','moderatedementia','nondemented','verymilddementia'}
def norm(s): return re.sub(r'[^a-z]', '', re.sub(r'^\d+[_ -]*', '', s.lower()))
roots = []
for candidate in INPUT.iterdir():
    if not candidate.is_dir(): continue
    present = {norm(d.name) for d in candidate.rglob('*') if d.is_dir()}
    if classes.issubset(present): roots.append(candidate)
print('Matching dataset roots:', [str(p) for p in roots])
assert len(roots) == 1, 'Attach exactly one OASIS dataset, or set DATA_ROOT explicitly.'
DATA_ROOT = roots[0]
print('Using:', DATA_ROOT)
print('JPG source images:', sum(1 for _ in DATA_ROOT.rglob('*.jpg')))


# Output location and training options: This four-class baseline has a different output folder from the participant-grouped experiment. All models use the same fixed split seed 42.

# In[4]:


from pathlib import Path
OUTPUT = Path('/kaggle/working/oasis_imagelevel_baseline_results')
SCRIPT_PATH = Path('/kaggle/working/kaggle_oasis_imagelevel_4class_ddp.py')
SPLIT_SEED = 42
TRAINING_SEEDS = [42]
EPOCHS = 12
HEAD_EPOCHS = 1
PATIENCE = 5
BATCH_PER_GPU = 8
MODELS = ['vgg19','resnet50','vit_base_patch16_224']
OUTPUT.mkdir(parents=True, exist_ok=True)
print('Results:', OUTPUT)


# Building a self-contained GPU training script

# In[6]:


SCRIPT_PARTS = []
print("Initialized script parts.")


# In[7]:


SCRIPT_PARTS.append(r'''
"""OASIS four-class RECONSTRUCTED IMAGE-LEVEL baseline (Kaggle T4 x2).

Run in Kaggle notebook after attaching ninadaithal/imagesoasis and enabling Internet:
  !pip -q install timm
  !torchrun --standalone --nproc_per_node=2 /kaggle/working/kaggle_oasis_participant_ddp.py --seeds 42 43 44

IMPORTANT: image-level partitions are leakage-prone and are NOT participant-independent.
This recreates the original splitting algorithm using a canonical sorted image list,
which may NOT reproduce the precise historical assignments when original os.listdir
ordering was not recorded. Keep separate from the participant-grouped 3-class study.
"""

import argparse

import csv

import hashlib

import json

import os

import random

import re

import sys

import time

import traceback

from collections import Counter, defaultdict

from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

import numpy as np

import pandas as pd

from PIL import Image, ImageFile

from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)

from sklearn.model_selection import train_test_split

import torch

import torch.distributed as dist

import torch.nn as nn

from torch.nn.parallel import DistributedDataParallel as DDP

from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torchvision import transforms

from tqdm.auto import tqdm

try:
    import timm
except ImportError as exc:
    raise RuntimeError('Install timm in Kaggle: !pip -q install timm (Internet ON)') from exc

ImageFile.LOAD_TRUNCATED_IMAGES = False

CLASSES = ('Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very mild Dementia')

ALL_CLASSES = ('Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very mild Dementia')

MODEL_NAMES = ('vgg19', 'resnet50', 'vit_base_patch16_224')

PATIENT_RE = re.compile(r'(OAS1_\d{4,})', re.IGNORECASE)

MEAN = (0.485, 0.456, 0.406)

STD = (0.229, 0.224, 0.225)

SUFFIXES = {'.jpg', '.jpeg', '.png'}

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, default='/kaggle/input/datasets')
    p.add_argument('--output', type=str, default='/kaggle/working/oasis_imagelevel_baseline_results')
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--head-epochs', type=int, default=1)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--batch-per-gpu', type=int, default=8)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--head-lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--bootstrap-reps', type=int, default=1000)
    p.add_argument('--integrity-workers', type=int, default=8)
    p.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--reuse-audit', action='store_true', help='Reuse previously created and verified manifest from --output')
    p.add_argument('--skip-hashes', action='store_true', help='NOT recommended for submission: disables content-duplicate audit.')
    return p.parse_args()

def setup():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world > 1:
        if not torch.cuda.is_available():
            raise RuntimeError('torchrun multi-GPU mode requires CUDA.')
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl')
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if rank == 0:
        print(f'PyTorch {torch.__version__}, timm {timm.__version__}; WORLD_SIZE={world}; device={device}', flush=True)
        for i in range(torch.cuda.device_count()):
            print(f'GPU {i}: {torch.cuda.get_device_name(i)}', flush=True)
    return world, rank, local_rank, device

def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
''')


# In[8]:


SCRIPT_PARTS.append(r'''
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

def normalize_class(s):
    s = re.sub(r'^\d+[\s_\-]*', '', s.lower().strip())
    s = re.sub(r'[^a-z]', '', s)
    mapping = {'milddementia': 'Mild Dementia',
               'moderatedementia': 'Moderate Dementia',
               'nondemented': 'Non Demented',
               'nondementia': 'Non Demented',
               'verymilddementia': 'Very mild Dementia',
               'verymilddemented': 'Very mild Dementia'}
    return mapping.get(s)

def class_from_path(path):
    # Prefer nearest named class parent. Do not infer class from filename.
    for parent in list(path.parents)[:6]:
        label = normalize_class(parent.name)
        if label:
            return label
    return None

def locate_files(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f'Input root does not exist: {root}')
    paths = []
    for current, dirs, files in os.walk(root):
        # When --data-root is /kaggle/input, avoid paths from unrelated Kaggle attachments
        for name in files:
            p = Path(current) / name
            if p.suffix.lower() in SUFFIXES and class_from_path(p):
                paths.append(p)
    paths.sort()
    if not paths:
        raise RuntimeError('No class-labelled images found. Attach imagesoasis in Kaggle Add Input, '
                           'then set --data-root to its root folder under /kaggle/input.')
    return paths

def validate_one(p, hash_images):
    p = Path(p)
    label = class_from_path(p)
    match = PATIENT_RE.search(p.name)
    patient = match.group(1).upper() if match else ''
    row = {'path': str(p), 'filename': p.name, 'participant_id': patient,
           'label': label, 'status': 'valid', 'sha256': '', 'error': ''}
    if not patient:
        row['status'] = 'missing_participant_id'
        return row
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
            if im.width < 16 or im.height < 16:
                raise ValueError('implausibly small image')
        if hash_images:
            h = hashlib.sha256()
            with p.open('rb') as fin:
                for block in iter(lambda: fin.read(1024 * 1024), b''):
                    h.update(block)
            row['sha256'] = h.hexdigest()
    except Exception as e:
        row['status'] = 'invalid_image'
        row['error'] = f'{type(e).__name__}: {e}'[:250]
    return row
''')


# In[9]:


SCRIPT_PARTS.append(r'''
def audit_and_split(a):
    """Reconstruct the ORIGINAL image-level stratified 70/15/15 design.

    IMPORTANT: sorting makes this repeatable, but historical os.listdir order
    was not saved, so this is a reconstruction, not exact original assignment.
    """
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    paths = locate_files(a.data_root)
    print(f'Found {len(paths):,} candidate images. Auditing actual source files...', flush=True)
    with ThreadPoolExecutor(max_workers=a.integrity_workers) as pool:
        rows = list(tqdm(pool.map(lambda p: validate_one(p, not a.skip_hashes), paths),
                         total=len(paths), desc='Image integrity audit'))
    raw = pd.DataFrame(rows)
    raw.to_csv(out / 'source_image_integrity_audit.csv', index=False)
    if (raw.status == 'missing_participant_id').any():
        raise RuntimeError('Unresolved participant IDs. See source_image_integrity_audit.csv')
    clean = raw[raw.status == 'valid'].copy()
    bad = int((raw.status != 'valid').sum())
    print(f'Unreadable/invalid images excluded: {bad}', flush=True)
    if not a.skip_hashes:
        groups = clean.groupby('sha256').participant_id.nunique()
        cross_hashes = set(groups[groups > 1].index)
        dup = clean.duplicated(['participant_id','sha256'], keep='first')
        if cross_hashes:
            raise RuntimeError(f'{len(cross_hashes)} identical-image hashes across participant IDs; resolve before baseline.')
        if dup.any():
            print(f'WARNING: {int(dup.sum())} within-participant byte-identical images removed.', flush=True)
            clean = clean.loc[~dup].copy()
    conflicts = clean.groupby('participant_id').label.nunique()
    if (conflicts > 1).any():
        conflicting = clean[clean.participant_id.isin(conflicts[conflicts > 1].index)]
        conflicting.to_csv(out / 'conflicting_participant_labels.csv', index=False)
        raise RuntimeError('Participant with conflicting labels. Resolve before training.')
    clean = clean.sort_values(['label','path']).reset_index(drop=True)
    # Follows novel.py logic: split individual images stratified by class.
    all_idx = np.arange(len(clean))
    train_idx, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=clean.label.to_numpy(),
        random_state=a.split_seed)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50,
        stratify=clean.iloc[temp_idx].label.to_numpy(),
        random_state=a.split_seed)
    split_assign = np.full(len(clean), '', dtype=object)
    split_assign[train_idx] = 'train'
    split_assign[val_idx] = 'val'
    split_assign[test_idx] = 'test'
    clean['split'] = split_assign
    clean['target'] = clean.label.map({name:i for i,name in enumerate(CLASSES)}).astype(int)
    assert clean.split.isin(['train','val','test']).all()
    assert clean.path.is_unique
    manifest = clean.sort_values(['split','label','participant_id','path']).reset_index(drop=True)
    manifest.to_csv(out / 'image_level_split_manifest.csv', index=False)
    # Main script's trainer expects this filename: do not mix it with 3-class manifest.
    manifest.to_csv(out / 'participant_grouped_primary_manifest.csv', index=False)
    by_class = clean.groupby('label').agg(images=('path','size'), participants=('participant_id','nunique'))
    by_class.reindex(CLASSES).to_csv(out/'source_population_by_class.csv')
    tab = manifest.groupby(['split','label']).agg(images=('path','size'),
        participants=('participant_id','nunique')).reset_index()
    tab.to_csv(out/'split_class_counts.csv', index=False)
    id_sets = {s:set(manifest.loc[manifest.split==s, 'participant_id']) for s in ('train','val','test')}
    overlaps = {}
    overlap_rows = []
    for x,y in [('train','val'),('train','test'),('val','test')]:
        common = sorted(id_sets[x] & id_sets[y])
        overlaps[f'{x}_vs_{y}'] = len(common)
        overlap_rows.extend({'split_a':x,'split_b':y,'participant_id':pid} for pid in common)
    pd.DataFrame(overlap_rows, columns=['split_a','split_b','participant_id']).to_csv(
        out/'image_level_overlap_participants.csv', index=False)
    summary = {
        'design':'RECONSTRUCTED IMAGE-LEVEL baseline; not participant-independent',
        'not_exact_historical_reconstruction':True,
        'reconstruction_reason':'Original unsorted os.listdir file enumeration was not retained',
        'source_root':a.data_root,'split_seed':a.split_seed,
        'classes':list(CLASSES),'candidate_images':len(paths),
        'invalid_image_exclusions':bad,'final_images':len(clean),
        'split_images':{s:int((manifest.split==s).sum()) for s in id_sets},
        'split_participants':{s:len(id_sets[s]) for s in id_sets},
        'unique_source_participants':int(manifest.participant_id.nunique()),
        'pairwise_participant_overlaps':overlaps,
        'labels':{str(i):name for i,name in enumerate(CLASSES)},
        'content_hash_audit_enabled':not a.skip_hashes,
        'image_level_data_leakage_detected':any(v>0 for v in overlaps.values()),
        'conclusion_warning':'Test metrics from this split are not independent participant-level generalization.'
    }
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2))
    print('\nIMAGE-LEVEL SPLITS (actual manifest):\n'+tab.to_string(index=False),flush=True)
    print('\nPARTICIPANT COUNTS:',summary['split_participants'],flush=True)
    print('PAIRWISE OVERLAPS:',overlaps,flush=True)
    print('WARNING: Leakage-prone image-level evaluation. Do not use as independent test evidence.',flush=True)
    return summary
''')


# In[10]:


SCRIPT_PARTS.append(r'''
class OasisDataset(Dataset):
    def __init__(self, frame, train=False):
        self.df = frame.reset_index(drop=True)
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((224,224)),
                transforms.RandomRotation(8),
                transforms.RandomAffine(0, translate=(0.03,0.03)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD)
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((224,224)), transforms.ToTensor(),
                transforms.Normalize(MEAN, STD)
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        with Image.open(r.path) as im:
            img = im.convert('RGB')
        return self.tf(img), int(r.target), int(idx)

def make_loader(df, training, a, world, rank):
    ds = OasisDataset(df, train=training)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=training,
                                 drop_last=False) if world > 1 and training else None
    # Eval uses no sampler so every process may evaluate full validation; only rank0 evaluates.
    loader = DataLoader(ds, batch_size=a.batch_per_gpu, sampler=sampler,
                        shuffle=(training and sampler is None),
                        num_workers=a.workers, pin_memory=torch.cuda.is_available(),
                        persistent_workers=a.workers > 0, drop_last=False)
    return loader, sampler

def build_model(name, num_classes):
    try:
        m = timm.create_model(name, pretrained=True, num_classes=num_classes)
    except Exception as exc:
        raise RuntimeError(f'Cannot load ImageNet pretrained weights for {name}. '
                           'Enable Kaggle notebook Internet, install timm, or attach valid '
                           'compatible pretrained weights before rerunning. '
                           'Do NOT silently train from scratch and call it transfer learning.') from exc
    return m

def toggle_backbone(model, name, train_backbone):
    for p in model.parameters():
        p.requires_grad_(train_backbone)
    # timm head names for these three architectures: verify model.named_parameters() if version changes
    head_patterns = ('head.', 'fc.', 'classifier.')
    head_count = 0
    for n,p in model.named_parameters():
        if n.startswith(head_patterns) or '.head.' in n:
            p.requires_grad_(True)
            head_count += 1
    if not head_count:
        raise RuntimeError(f'No recognized trainable classifier head for {name}; inspect timm model.')

def unwrapped(model):
    return model.module if isinstance(model, DDP) else model

def evaluate(model, loader, device):
    model.eval()
    ys, ps, ix, probs = [], [], [], []
    with torch.inference_mode():
        for images, targets, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda', dtype=torch.float16):
                logits = model(images)
            prob = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            ys.extend(targets.numpy().tolist()); ps.extend(prob.argmax(axis=1).tolist())
            ix.extend(indices.numpy().tolist()); probs.extend(prob.tolist())
    return np.asarray(ys), np.asarray(ps), np.asarray(ix), np.asarray(probs)

def calculate_metrics(y, pred):
    return {'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',labels=range(len(CLASSES)),zero_division=0)),
            'weighted_f1':float(f1_score(y,pred,average='weighted',labels=range(len(CLASSES)),zero_division=0))}
''')


# In[11]:


SCRIPT_PARTS.append(r'''
def bootstrap_by_participant(df, predictions, reps, seed):
    # Resample participants (not correlated slices) with replacement.
    rng = np.random.default_rng(seed)
    arr = df.reset_index(drop=True)
    by_part = arr.groupby('participant_id').indices
    ids = np.asarray(sorted(by_part))
    labels_by_subject = arr.groupby('participant_id').target.first().to_dict()
    ids_by_class = {label:np.asarray([pid for pid in ids if labels_by_subject[pid]==label])
                    for label in range(len(CLASSES))}
    if any(len(v)==0 for v in ids_by_class.values()):
        raise RuntimeError('Test cohort is missing a diagnostic class')
    if len(ids) < 2:
        raise RuntimeError('Need multiple test participants for uncertainty estimation')
    records = []
    for _ in range(reps):
        sampled = np.concatenate([rng.choice(group, size=len(group), replace=True)
                                  for group in ids_by_class.values()])
        indices = np.concatenate([by_part[p] for p in sampled])
        y = arr.iloc[indices].target.to_numpy()
        p = predictions[indices]
        # For rare-class bootstrap samples, macro F1 is defined over all 3 classes.
        records.append(calculate_metrics(y, p))
    boot = pd.DataFrame(records)
    return {f'{c}_ci95': [float(boot[c].quantile(.025)), float(boot[c].quantile(.975))]
            for c in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']}
''')


# In[12]:


SCRIPT_PARTS.append(r'''
def train_one(name, seed, a, train_df, val_df, test_df, device, world, rank, local_rank):
    seed_everything(seed)
    out = Path(a.output) / name / f'seed_{seed}'
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    barrier()
    train_loader, train_sampler = make_loader(train_df, True, a, world, rank)
    # Only rank 0 performs full validation/test after barriers; no redundant all-process eval.
    if rank == 0:
        val_loader, _ = make_loader(val_df, False, a, 1, 0)
        test_loader, _ = make_loader(test_df, False, a, 1, 0)
    base = build_model(name, len(CLASSES)).to(device)
    toggle_backbone(base, name, False)
    if world > 1:
        model = DDP(base, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)
    else:
        model = base
    n_counts = train_df.target.value_counts().reindex(range(len(CLASSES)), fill_value=0).to_numpy()
    if (n_counts == 0).any():
        raise RuntimeError('Missing a class in participant-grouped train partition')
    weights = torch.tensor(len(train_df)/(len(CLASSES)*n_counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    best_loss = float('inf')
    no_improve = 0
    log = []
    start = time.time()
    best_file = out / 'best_weights.pt'
    for epoch in range(a.epochs):
        head_only = epoch < a.head_epochs
        # Switch backbone trainability on boundary, rebuild optimizer once at transition.
        if epoch == 0 or epoch == a.head_epochs:
            # DDP captures trainable parameters at construction. Rebuild when unfreezing.
            if epoch == a.head_epochs and world > 1:
                base = model.module
                del model
                toggle_backbone(base, name, True)
                model = DDP(base, device_ids=[local_rank], output_device=local_rank,
                            find_unused_parameters=False)
            elif epoch == a.head_epochs:
                toggle_backbone(unwrapped(model), name, True)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                          lr=(a.head_lr if head_only else a.lr),
                                          weight_decay=a.weight_decay)
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(seed * 1000 + epoch)
        loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=device.type=='cuda', dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits,targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += torch.tensor([float(loss.detach())*len(targets),len(targets)],
                                     device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        train_loss = float(loss_sum[0]/loss_sum[1])
        barrier()
        if rank == 0:
            v_y, v_pred, v_idx, v_probs = evaluate(unwrapped(model), val_loader, device)
            # Match evaluation indices precisely to the manifest.
            vorder = np.argsort(v_idx)
            assert np.array_equal(v_idx[vorder], np.arange(len(val_df)))
            v_y, v_pred, v_probs = v_y[vorder], v_pred[vorder], v_probs[vorder]
            assert np.array_equal(v_y, val_df.target.to_numpy())
            val_loss = float(nn.functional.nll_loss(
                torch.tensor(np.log(np.clip(v_probs,1e-8,1.0)),dtype=torch.float32),
                torch.tensor(v_y), weight=weights.detach().cpu()).item())
            val_macro_f1 = calculate_metrics(v_y, v_pred)['macro_f1']
            log.append({'epoch':epoch+1,'phase':'head_only' if head_only else 'full_finetune',
                        'train_loss':train_loss, 'val_loss':val_loss,
                        'val_macro_f1':val_macro_f1})
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                no_improve = 0
                torch.save({'model':unwrapped(model).state_dict(), 'model_name':name,
                            'seed':seed, 'class_order':CLASSES, 'epoch':epoch+1}, best_file)
            else:
                no_improve += 1
            print(f'{name} seed={seed} epoch={epoch+1}/{a.epochs} '
                  f'train_loss={train_loss:.4f} val_loss={val_loss:.4f} '
                  f'val_macro_f1={val_macro_f1:.4f}', flush=True)
            stop = (no_improve >= a.patience and epoch + 1 >= a.head_epochs + 1)
        else:
            stop = False
        stop_t = torch.tensor(int(stop),dtype=torch.int,device=device)
        if world > 1:
            dist.broadcast(stop_t, src=0)
        barrier()
        if stop_t.item():
            break
    if rank == 0:
        pd.DataFrame(log).to_csv(out / 'training_history.csv', index=False)
        checkpoint = torch.load(best_file, map_location=device, weights_only=True)
        unwrapped(model).load_state_dict(checkpoint['model'])
        y, pred, ix, prob = evaluate(unwrapped(model), test_loader, device)
        ordering = np.argsort(ix)
        y, pred, ix, prob = y[ordering],pred[ordering],ix[ordering],prob[ordering]
        assert np.array_equal(ix, np.arange(len(test_df)))
        assert np.array_equal(y, test_df.target.to_numpy())
        prediction_file = test_df[['path','participant_id','label','target']].copy().reset_index(drop=True)
        prediction_file['prediction'] = pred
        prediction_file['predicted_class'] = [CLASSES[p] for p in pred]
        for i,c in enumerate(CLASSES):
            prediction_file[f'prob_{c.replace(" ", "_")}'] = prob[:,i]
        prediction_file.to_csv(out / 'test_slice_predictions.csv', index=False)
        metrics = calculate_metrics(y,pred)
        # No participant-independent CI is defensible for a leaking image-level test set.
        metrics.update({'model':name, 'seed':seed, 'test_images':len(test_df),
                        'test_participants':test_df.participant_id.nunique(),
                        'best_epoch':checkpoint['epoch'], 'runtime_seconds':time.time()-start,
                        'training_budget_epochs':a.epochs,
                        'head_epochs':a.head_epochs,'batch_per_gpu':a.batch_per_gpu,
                        'world_size':world,'head_lr':a.head_lr,'full_lr':a.lr,
                        'validation_selection':'minimum validation weighted cross-entropy',
                        'architecture_comparison':'four-class image-level pipelines, common resolution and training budget',
                        'evaluation_warning':'LEAKAGE-PRONE image-level split; NOT participant-independent'})
        (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2))
        pd.DataFrame(confusion_matrix(y,pred,labels=range(len(CLASSES))),
                     index=CLASSES, columns=CLASSES).to_csv(out/'confusion_matrix.csv')
        (out/'classification_report.txt').write_text(classification_report(
            y,pred, labels=range(len(CLASSES)), target_names=CLASSES,zero_division=0,digits=4))
        print(f'FINAL {name} seed={seed}: {metrics}',flush=True)
    barrier()
    del model, base
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
''')


# In[13]:


SCRIPT_PARTS.append(r'''
def summarize(a):
    out = Path(a.output)
    metrics = []
    for name in a.models:
        for s in a.seeds:
            p = out/name/f'seed_{s}'/'test_metrics.json'
            if not p.exists():
                raise RuntimeError(f'Missing completed run: {p}')
            metrics.append(json.loads(p.read_text()))
    frame = pd.DataFrame(metrics)
    frame.to_csv(out/'all_run_metrics.csv', index=False)
    summaries = frame.groupby('model',sort=False).agg(
        n_runs=('seed','size'), accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
        balanced_accuracy_mean=('balanced_accuracy','mean'),
        balanced_accuracy_sd=('balanced_accuracy','std'),
        macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
        test_images=('test_images','first'),test_participants=('test_participants','first')
    )
    summaries.to_csv(out/'model_comparison_summary.csv')
    print('\nMODEL COMPARISON (RECONSTRUCTED LEAKAGE-PRONE IMAGE SPLIT):\n',summaries.to_string(),flush=True)
    print('\nWARNING: images may share participants between train and test; no participant-independent '
          'generalization or clinical validity may be inferred.', flush=True)

def main():
    a = arguments()
    if a.head_epochs >= a.epochs or a.epochs <= 0:
        raise ValueError('Require 0 <= --head-epochs < --epochs')
    if a.batch_per_gpu < 1 or a.bootstrap_reps < 1:
        raise ValueError('Invalid batch size or bootstrap reps')
    world,rank,local_rank,device = setup()
    try:
        if rank == 0:
            audit_file = Path(a.output) / 'audit_summary.json'
            manifest_file = Path(a.output) / 'participant_grouped_primary_manifest.csv'
            if a.reuse_audit:
                if not (audit_file.exists() and manifest_file.exists()):
                    raise FileNotFoundError('--reuse-audit requires prior audit files in --output')
                saved = json.loads(audit_file.read_text())
                if saved['source_root'] != a.data_root or saved['split_seed'] != a.split_seed:
                    raise RuntimeError('Cannot reuse manifest with changed source root or split seed')
                print('Reusing image-level baseline manifest:', manifest_file, flush=True)
            else:
                audit_and_split(a)
        barrier()
        if a.audit_only:
            if rank == 0:
                print(f'Audit complete: {a.output}',flush=True)
            return
        manifest = pd.read_csv(Path(a.output)/'participant_grouped_primary_manifest.csv')
        for s in ['train','val','test']:
            if (manifest.split==s).sum()==0:
                raise RuntimeError(f'Empty split: {s}')
        sets = {s:set(manifest.loc[manifest.split==s,'participant_id']) for s in ['train','val','test']}
        # Deliberately permit and REPORT participant overlap in this image-level baseline.
        assert manifest.path.is_unique
        assert set(manifest.label.unique()) == set(CLASSES), 'Expected four diagnostic categories'
        train_df = manifest[manifest.split=='train'].reset_index(drop=True)
        val_df = manifest[manifest.split=='val'].reset_index(drop=True)
        test_df = manifest[manifest.split=='test'].reset_index(drop=True)
        if rank == 0:
            (Path(a.output)/'run_configuration.json').write_text(json.dumps(vars(a),indent=2))
        for name in a.models:
            for seed in a.seeds:
                train_one(name,seed,a,train_df,val_df,test_df,device,world,rank,local_rank)
        if rank == 0:
            summarize(a)
    finally:
        if world > 1:
            dist.destroy_process_group()

if __name__ == '__main__':
    main()
''')


# Assembling and syntax-checking the worker: This creates the actual .py file used by the audit and all three model runs. Any missing segment causes a hard error.

# In[14]:


import ast
assert len(SCRIPT_PARTS) == 7, f'Expected 7 script segments; got {len(SCRIPT_PARTS)}'
full_script = '\n\n'.join(SCRIPT_PARTS)
ast.parse(full_script)
SCRIPT_PATH.write_text(full_script, encoding='utf-8')
print('Syntax OK:', SCRIPT_PATH)
print('Lines:', len(full_script.splitlines()))


# Running the IMAGE-LEVEL audit first: Reads and validates the images, extracts OASIS participant IDs from the actual file paths, creates the four-class 70/15/15 image-level split, and saves actual participant counts and pairwise overlaps. SHA-256 auditing may take several minutes. This audit is expected to show leakage.

# In[15]:


import subprocess, sys
cmd = [sys.executable, str(SCRIPT_PATH), '--data-root', str(DATA_ROOT),
       '--output', str(OUTPUT), '--split-seed', str(SPLIT_SEED), '--audit-only']
print('Running:', ' '.join(cmd), flush=True)
audit_result = subprocess.run(cmd)
print('Audit exit code:', audit_result.returncode)
if audit_result.returncode != 0:
    raise RuntimeError('Audit failed. Do not train until errors are resolved.')


# Reading the actual image-level overlap audit: The three overlap counts must not be replaced by zeroes. Participant overlap is an observed property of this reconstructed image-level split.

# In[16]:


import json, pandas as pd
summary = json.loads((OUTPUT/'audit_summary.json').read_text())
print('Design:', summary['design'])
print('Source participants:', summary['unique_source_participants'])
print('Image counts:', summary['split_images'])
print('Participant counts:', summary['split_participants'])
print('Pairwise overlaps:', summary['pairwise_participant_overlaps'])
print('Leakage detected:', summary['image_level_data_leakage_detected'])
display(pd.read_csv(OUTPUT/'split_class_counts.csv'))
display(pd.read_csv(OUTPUT/'source_population_by_class.csv'))
print('Detailed overlapping IDs:', OUTPUT/'image_level_overlap_participants.csv')


# Checking the exact image-level manifest: The same fixed manifest will be reused for VGG-19, ResNet-50 and ViT-B/16. Note that a 70/15/15 image split is not a participant split.

# In[17]:


manifest = pd.read_csv(OUTPUT/'image_level_split_manifest.csv')
assert manifest.path.is_unique
assert len(manifest) == summary['final_images']
assert set(manifest.split) == {'train','val','test'}
assert set(manifest.label) == {'Mild Dementia','Moderate Dementia','Non Demented','Very mild Dementia'}
print(manifest.groupby('split').agg(images=('path','size'), participants=('participant_id','nunique')))
print('Verified manifest:', len(manifest), 'images')


# Training VGG-19 — two GPUs: Uses the audited image-level manifest and outputs epoch-by-epoch training loss, validation loss and macro-F1. Pretrained weights require an internet connection. Complete the cell before proceeding. This experiment is a pipeline baseline, not a proof of VGG-19 architecture superiority.

# In[18]:


import subprocess, shutil, os
TORCHRUN = shutil.which('torchrun')
assert TORCHRUN, 'torchrun not available'
def train_model(model_name):
    args = [TORCHRUN, '--standalone', '--nproc_per_node=2', str(SCRIPT_PATH),
            '--data-root', str(DATA_ROOT), '--output', str(OUTPUT),
            '--split-seed', str(SPLIT_SEED), '--reuse-audit',
            '--seeds', *map(str, TRAINING_SEEDS), '--epochs', str(EPOCHS),
            '--head-epochs', str(HEAD_EPOCHS), '--patience', str(PATIENCE),
            '--batch-per-gpu', str(BATCH_PER_GPU), '--models', model_name]
    print('TRAINING:', model_name, 'seeds=', TRAINING_SEEDS, flush=True)
    env = os.environ.copy(); env['PYTHONUNBUFFERED']='1'
    log_path = OUTPUT/f'training_{model_name}.log'
    with log_path.open('w', encoding='utf-8') as fh:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env=env)
        for line in p.stdout:
            print(line, end='', flush=True)
            fh.write(line);fh.flush()
        code = p.wait()
    print('Log:', log_path, 'Exit:', code)
    if code != 0: raise RuntimeError(f'Training failed for {model_name}; read {log_path}')
train_model('vgg19')


# Training ResNet-50 — two GPUs: Uses the same reconstructed image-level manifest and tuning budget. Outputs separate checkpoint, predictions and full training history.

# In[19]:


train_model('resnet50')


# Training ViT-B/16 — two GPUs: Uses the same reconstructed image-level test images and labels; larger or smaller accuracy cannot be interpreted as independent unseen-patient performance.

# In[20]:


train_model('vit_base_patch16_224')


# Verifying that every model was evaluated on identical test images: This is necessary to address the editor’s concern about an inconsistent test count. It checks the actual path identity across all three prediction CSV files.

# In[21]:


import pandas as pd
predictions = {}
for name in MODELS:
    path = OUTPUT/name/f'seed_{TRAINING_SEEDS[0]}'/'test_slice_predictions.csv'
    if not path.exists(): raise FileNotFoundError(f'Missing completed prediction output: {path}')
    d = pd.read_csv(path)
    assert d.path.is_unique
    predictions[name] = d
    print(name, 'test images:', len(d), 'unique test participants:', d.participant_id.nunique())
reference = predictions[MODELS[0]][['path','target']].reset_index(drop=True)
for name, pred in predictions.items():
    assert pred[['path','target']].reset_index(drop=True).equals(reference), name
print('PASS: identical test image paths and targets across all three models.')


# Comparison table and confusion matrices: These are four-class, slice-level scores from leakage-prone image-level partitions. All figures explicitly state this; we do not present them as patient-level or clinically independent validation.

# In[22]:


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
FIGURES = OUTPUT/'figures';FIGURES.mkdir(exist_ok=True)
CLASS_NAMES=['Mild Dementia','Moderate Dementia','Non Demented','Very mild Dementia']
result_rows=[]
for name, d in predictions.items():
    data=json.loads((OUTPUT/name/f'seed_{TRAINING_SEEDS[0]}'/'test_metrics.json').read_text())
    result_rows.append({'Model':name, 'Seed':TRAINING_SEEDS[0], 'Accuracy (%)':data['accuracy']*100,
                        'Balanced accuracy (%)':data['balanced_accuracy']*100,
                        'Macro-F1 (%)':data['macro_f1']*100})
    cm = confusion_matrix(d.target, d.prediction, labels=list(range(4)),normalize='true')*100
    plt.figure(figsize=(8.5,6))
    sns.heatmap(cm, annot=True, fmt='.1f', cmap='Blues', vmin=0, vmax=100,
                xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,
                cbar_kws={'label':'Row-normalized (%)'})
    plt.title(f'{name} — IMAGE-LEVEL baseline (possible participant leakage)')
    plt.xlabel('Predicted label');plt.ylabel('True label')
    plt.xticks(rotation=25, ha='right');plt.yticks(rotation=0);plt.tight_layout()
    plt.savefig(FIGURES/f'{name}_normalized_cm_seed_{TRAINING_SEEDS[0]}.png',dpi=300,bbox_inches='tight')
    plt.show()
results_df=pd.DataFrame(result_rows)
results_df.to_csv(OUTPUT/'fourclass_imagelevel_model_comparison.csv',index=False)
display(results_df.round(2))


# Training curves: Plots the saved per-epoch losses and validation macro-F1. Comparing loss trends is useful; scores remain leakage-prone.

# In[23]:


for name in MODELS:
    hpath=OUTPUT/name/f'seed_{TRAINING_SEEDS[0]}'/'training_history.csv'
    hist=pd.read_csv(hpath)
    fig, ax=plt.subplots(figsize=(7,4))
    ax.plot(hist.epoch,hist.train_loss,marker='o',label='Train loss')
    ax.plot(hist.epoch,hist.val_loss,marker='s',label='Validation loss')
    ax.set_title(f'{name}: image-level baseline | seed {TRAINING_SEEDS[0]}')
    ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.legend();ax.grid(alpha=0.2)
    fig.tight_layout();fig.savefig(FIGURES/f'{name}_loss_curve.png',dpi=300)
    plt.show()


# Exporting evidence for manuscript supplementary materials: The ZIP contains data-integrity logs, full split manifest, participant-overlap IDs, model histories and predictions, and visualizations. Back up this archive before ending the Kaggle session.

# In[24]:


import shutil
from IPython.display import FileLink, display
archive=shutil.make_archive('/kaggle/working/OASIS_4class_IMAGELEVEL_BASELINE',
                            'zip',root_dir=OUTPUT)
print('Saved:',archive)
display(FileLink(archive))


# Four-Class Image-Level LIME (Kaggle)
# 
# Purpose: explain completed VGG-19, ResNet-50 and ViT-B/16 classifiers from the original-style image-level split. These partitions may have overlapping participants. LIME results from this notebook must not be described as independent clinical evidence.

# Installing LIME (no training)

# In[25]:


get_ipython().run_line_magic('pip', '-q install lime timm scikit-image')


# Configuring paths and selecting a saved model

# In[26]:


from pathlib import Path
import os, json, random
import numpy as np
import pandas as pd
import torch, timm
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
from skimage.segmentation import slic, mark_boundaries
from lime import lime_image

ROOT = Path('/kaggle/working/oasis_imagelevel_baseline_results')
MODEL = 'vit_base_patch16_224'  # alternatives: 'resnet50', 'vgg19'
TRAINING_SEED = 42             # change only if you trained another seed in Experiment A
CLASSES = ('Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very mild Dementia')
CHECKPOINT = ROOT / MODEL / f'seed_{TRAINING_SEED}' / 'best_weights.pt'
PREDICTIONS = ROOT / MODEL / f'seed_{TRAINING_SEED}' / 'test_slice_predictions.csv'
MANIFEST = ROOT / 'image_level_split_manifest.csv'
OUT = ROOT / 'lime_imagelevel' / MODEL / f'seed_{TRAINING_SEED}'
OUT.mkdir(parents=True, exist_ok=True)
for name, p in [('checkpoint', CHECKPOINT), ('test predictions', PREDICTIONS), ('image-level manifest', MANIFEST)]:
    print(f'{name}: {p} | exists={p.exists()}')
    if not p.exists(): raise FileNotFoundError(f'Missing {name}: {p}. Restore previous Kaggle outputs; do not retrain automatically.')
print('CUDA:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')


# Loading checkpoint and verifying the same test-image manifest

# In[27]:


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
assert ckpt.get('model_name') == MODEL, 'Checkpoint architecture mismatch'
assert tuple(ckpt.get('class_order', [])) == CLASSES, 'Checkpoint class-order mismatch'
net = timm.create_model(MODEL, pretrained=False, num_classes=len(CLASSES))
net.load_state_dict(ckpt['model'], strict=True)
net = net.to(device).eval()
print('Loaded:', MODEL, 'trained seed:', TRAINING_SEED, 'best epoch:', ckpt.get('epoch'))
preds = pd.read_csv(PREDICTIONS)
manifest = pd.read_csv(MANIFEST)
test_paths = set(manifest.loc[manifest['split'] == 'test', 'path'])
assert len(preds) == len(test_paths), 'Predictions vs test manifest count mismatch'
assert set(preds.path) == test_paths, 'Predictions do not match the audited image-level test set'
assert tuple(CLASSES) == tuple(CLASSES[int(i)] for i in range(4))
assert all(Path(p).is_file() for p in preds.path), 'An MRI file is missing from the mounted input dataset'
print('Verified predictions on', len(preds), 'test images; distinct test participants:', preds.participant_id.nunique())
print('WARNING: image-level partition may include participants also present in training.')


# Selecting reproducible qualitative examples and a small reliability sample
# 
# Selecting one slice from each sampled test participant. Selection is random with a fixed seed and independent of prediction correctness, confidence, and explanation appearance. For this leakage-prone baseline, this does not establish independent test sampling.

# In[28]:


# Start small. Raise these values only after confirming the pipeline works.
PARTICIPANTS_PER_CLASS = 2
LIME_SEEDS = [101, 202, 303]
SAMPLE_SIZES = [500, 1000]
SUPERPIXELS = 40
TOP_K = 8
SAMPLE_SELECTION_SEED = 2026

rng = np.random.default_rng(SAMPLE_SELECTION_SEED)
selected = []
for k, class_name in enumerate(CLASSES):
    group = preds[preds['target'] == k]
    unique_ids = sorted(group['participant_id'].unique())
    chosen_ids = rng.choice(unique_ids, size=min(PARTICIPANTS_PER_CLASS, len(unique_ids)), replace=False)
    for pid in chosen_ids:
        choices = group.loc[group['participant_id'] == pid].sort_values('path')
        selected.append(choices.iloc[int(rng.integers(len(choices)))].to_dict())
examples = pd.DataFrame(selected)
assert len(examples) > 0
examples.to_csv(OUT / 'selected_images.csv', index=False)
print('Images:', len(examples), '| LIME explanations scheduled:',len(examples)*len(LIME_SEEDS)*len(SAMPLE_SIZES))
display(examples[['participant_id','label','path','prediction']])


# Defining model inference and deterministic superpixel segmentation
# 
# Preprocessing matches Experiment A evaluation: direct resize to 224 × 224, conversion to RGB, ImageNet normalization. The same segmentation is used across repeated LIME runs for valid mask comparisons.

# In[29]:


from torchvision import transforms
TF = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
])

def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((224,224)), dtype=np.uint8)

def predict_fn(rgb_images, batch_size=16):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(rgb_images), batch_size):
            x = torch.stack([TF(Image.fromarray(np.asarray(im, dtype=np.uint8))) for im in rgb_images[start:start+batch_size]]).to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device.type=='cuda'):
                logits = net(x)
            outputs.append(logits.float().softmax(dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)

def segment_fn(rgb):
    return slic(rgb, n_segments=SUPERPIXELS, compactness=8, sigma=1, start_label=0, channel_axis=-1)

def positive_mask(explanation, label, segments):
    ranked = [int(feature) for feature, weight in explanation.local_exp[label] if weight > 0]
    return np.isin(segments, ranked[:TOP_K])

def mask_jaccard(a,b):
    union = np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else np.nan

print('Prediction check:', predict_fn([load_rgb(examples.iloc[0].path)])[0].round(4))


# Running repeated LIME explanations and saving transparent quantitative outputs
# 
# For a fixed model and image, LIME uses different random seeds and perturbation sample sizes. We measure top-positive-region overlap and a matched random-superpixel deletion control. Deletion is an occlusion proxy, not anatomical or clinical validation.

# In[31]:


from itertools import combinations
rows, stability_rows, size_rows = [], [], []
for row_id, row in tqdm(examples.reset_index(drop=True).iterrows(), total=len(examples), desc='MRI examples'):
    rgb = load_rgb(row['path'])
    probs = predict_fn([rgb])[0]
    target_class = int(np.argmax(probs))  # explain fixed model prediction, not ground truth
    base_p = float(probs[target_class])
    segmentation = segment_fn(rgb)
    masks = {}
    region_ids = np.unique(segmentation)
    for samples in SAMPLE_SIZES:
        for lime_seed in LIME_SEEDS:
            explainer = lime_image.LimeImageExplainer(random_state=lime_seed)
            explanation = explainer.explain_instance(
                rgb, classifier_fn=predict_fn, labels=(target_class,),
                num_samples=samples, hide_color=0, segmentation_fn=segment_fn
            )
            mask = positive_mask(explanation, target_class, segmentation)
            masks[(samples, lime_seed)] = mask
            chosen_ids = np.unique(segmentation[mask])
            if len(chosen_ids):
                occluded = rgb.copy(); occluded[mask] = 0
                deletion_p = float(predict_fn([occluded])[0, target_class])
                local_rng = np.random.default_rng(9000+row_id*10000+samples+lime_seed)
                random_ids = local_rng.choice(region_ids, size=len(chosen_ids), replace=False)
                random_mask = np.isin(segmentation,random_ids)
                random_occluded = rgb.copy(); random_occluded[random_mask] = 0
                random_p = float(predict_fn([random_occluded])[0, target_class])
                deletion_drop = base_p - deletion_p
                random_drop = base_p - random_p
            else:
                deletion_drop = np.nan; random_drop = np.nan
            # A near-black background proxy, not an anatomical brain segmentation.
            near_black = rgb.mean(axis=2) < 12
            bg_share = float(np.logical_and(mask, near_black).sum()/mask.sum()) if mask.any() else np.nan
            rows.append(dict(image_index=row_id, path=row['path'], participant_id=row['participant_id'],
                true_class=CLASSES[int(row['target'])], predicted_class=CLASSES[target_class],
                model=MODEL, training_seed=TRAINING_SEED, lime_seed=lime_seed,
                num_samples=samples, base_probability=base_p,
                selected_superpixels=len(chosen_ids), selected_pixel_fraction=float(mask.mean()),
                top_region_deletion_drop=deletion_drop, random_region_deletion_drop=random_drop,
                deletion_advantage=deletion_drop-random_drop,
                near_black_selected_fraction=bg_share))
            if samples == SAMPLE_SIZES[-1] and lime_seed == LIME_SEEDS[0]:
                fig, axs = plt.subplots(1,3,figsize=(12,4))
                axs[0].imshow(rgb); axs[0].set_title('MRI slice')
                axs[1].imshow(mark_boundaries(rgb,segmentation)); axs[1].set_title('Fixed superpixels')
                axs[2].imshow(rgb); axs[2].imshow(np.ma.masked_where(~mask, mask),cmap='Greens',alpha=.5,vmin=0,vmax=1)
                axs[2].set_title(f'LIME: {CLASSES[target_class]}')
                for a in axs: a.axis('off')
                fig.suptitle(f'{MODEL} seed {TRAINING_SEED} | LIME {lime_seed} | n={samples}\nImage-level baseline (leakage-prone)',fontsize=10)
                fig.tight_layout(); fig.savefig(OUT/f'lime_example_{row_id:03d}.png',dpi=250,bbox_inches='tight')
                plt.show(); plt.close(fig)
    for samples in SAMPLE_SIZES:
        for s1,s2 in combinations(LIME_SEEDS,2):
            stability_rows.append(dict(image_index=row_id, participant_id=row['participant_id'],
                samples=samples, lime_seed_a=s1, lime_seed_b=s2,
                jaccard=mask_jaccard(masks[(samples,s1)],masks[(samples,s2)])))
    for lime_seed in LIME_SEEDS:
        for n1,n2 in combinations(SAMPLE_SIZES,2):
            size_rows.append(dict(image_index=row_id, participant_id=row['participant_id'],
                lime_seed=lime_seed, samples_a=n1, samples_b=n2,
                jaccard=mask_jaccard(masks[(n1,lime_seed)],masks[(n2,lime_seed)])))

runs_df=pd.DataFrame(rows)
stability_df=pd.DataFrame(stability_rows)
size_df=pd.DataFrame(size_rows)
runs_df.to_csv(OUT/'lime_explanation_metrics.csv',index=False)
stability_df.to_csv(OUT/'lime_seed_stability.csv',index=False)
size_df.to_csv(OUT/'lime_sample_size_stability.csv',index=False)
print('Saved outputs to',OUT)
display(runs_df.head())


# Summary metrics and visualizations
# 
# These summaries are descriptive for the leakage-prone four-class baseline. Slices are correlated; do not treat these numbers as patient-level confidence intervals.

# In[32]:


summary = runs_df.groupby('num_samples',as_index=False).agg(
    images=('image_index','nunique'), explanations=('image_index','size'),
    mean_deletion_drop=('top_region_deletion_drop','mean'),
    mean_random_drop=('random_region_deletion_drop','mean'),
    mean_deletion_advantage=('deletion_advantage','mean'),
    mean_background_proxy=('near_black_selected_fraction','mean')
)
seed_summary = stability_df.groupby('samples',as_index=False)['jaccard'].agg(['mean','std','count']).reset_index()
size_summary = size_df.groupby(['samples_a','samples_b'],as_index=False)['jaccard'].agg(['mean','std','count'])
summary.to_csv(OUT/'lime_summary.csv',index=False)
seed_summary.to_csv(OUT/'lime_seed_stability_summary.csv',index=False)
size_summary.to_csv(OUT/'lime_sample_size_stability_summary.csv',index=False)
print('Explanations and occlusion proxy:');display(summary.round(3))
print('Across-LIME-seed Jaccard:');display(seed_summary.round(3))
print('Across-sample-size Jaccard:');display(size_summary.round(3))
fig,ax=plt.subplots(figsize=(6,4))
ax.bar(seed_summary['samples'].astype(str),seed_summary['mean'])
ax.set_ylim(0,1);ax.set_xlabel('LIME perturbation sample count');ax.set_ylabel('Mean mask Jaccard')
ax.set_title('Explanation stability across LIME seeds\nImage-level baseline (leakage-prone)')
fig.tight_layout();fig.savefig(OUT/'lime_seed_stability_chart.png',dpi=300,bbox_inches='tight');plt.show()


# Saving a ZIP of only the LIME outputs

# In[33]:


import shutil
from IPython.display import FileLink,display
archive = shutil.make_archive(str(OUT.parent/f'{MODEL}_seed_{TRAINING_SEED}_LIME'), 'zip', root_dir=OUT)
print('ZIP:', archive)
display(FileLink(archive))

