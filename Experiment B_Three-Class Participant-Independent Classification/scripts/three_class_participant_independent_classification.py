#!/usr/bin/env python
# coding: utf-8

# Confirming Kaggle GPU configuration
# This checks that Kaggle assigned two GPUs. The audit can run on CPU; model training requires GPU access.

# In[2]:


import os, sys, subprocess
import torch
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'GPU {i}:', torch.cuda.get_device_name(i))
if torch.cuda.device_count() != 2:
    print('WARNING: For T4 ×2 training, select GPU T4 ×2 in Kaggle settings.')


# Installing a required library
# 

# In[3]:


get_ipython().run_line_magic('pip', '-q install timm')
import timm
print('timm version:', timm.__version__)


# Locating the uploaded OASIS dataset: We inspect Kaggle inputs and locate the class folders. We do not assume a path that does not exist.
# 

# In[4]:


from pathlib import Path

INPUT = Path("/kaggle/input")

# Find folders containing OASIS class-labelled MRI images
class_names = {
    "milddementia",
    "moderatedementia",
    "nondemented",
    "verymilddementia"
}

def normalize(name):
    return "".join(c for c in name.lower() if c.isalpha())

matches = []

for folder in INPUT.iterdir():
    if not folder.is_dir():
        continue

    found = set()
    for subfolder in folder.rglob("*"):
        if subfolder.is_dir():
            if normalize(subfolder.name) in class_names:
                found.add(normalize(subfolder.name))
                if len(found) == 4:
                    break

    if len(found) == 4:
        matches.append(folder)

if len(matches) == 1:
    DATA_ROOT = matches[0]
    print("Dataset found:", DATA_ROOT)
elif len(matches) > 1:
    print("Multiple candidate datasets:", matches)
    DATA_ROOT = matches[0]
    print("Selected:", DATA_ROOT)
else:
    raise FileNotFoundError(
        "No OASIS dataset with four class folders found. "
        "Please attach ninadaithal/imagesoasis."
    )


# Verifying that MRI images are accessible

# In[5]:


images = list(DATA_ROOT.rglob("*.jpg"))

print("Dataset path:", DATA_ROOT)
print("Total JPG images:", len(images))
print("First five images:")

for image in images[:5]:
    print(image)


# Preparing the verified training/auditing program: The next short cells assemble the full training/auditing Python script.

# In[6]:


SCRIPT_PARTS = []


# Different Script parts: define an audit part, model evaluation, or multi-GPU training implementation. 

# Script piece 1/12

# In[7]:


SCRIPT_PARTS.append(r'''#!/usr/bin/env python3
"""OASIS Kaggle participant-independent 3-class MRI benchmarking (Kaggle T4 x2).

Run in Kaggle notebook after attaching ninadaithal/imagesoasis and enabling Internet:
  !pip -q install timm
  !torchrun --standalone --nproc_per_node=2 /kaggle/working/kaggle_oasis_participant_ddp.py --seeds 42 43 44

This is NEW participant-level evaluation. It does not reproduce the old image-level
four-class result, and cannot establish four-class held-out performance with only
2 Moderate Dementia participants. The program fails rather than making that claim.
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
CLASSES = ('Mild Dementia', 'Non Demented', 'Very mild Dementia')
ALL_CLASSES = ('Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very mild Dementia')
MODEL_NAMES = ('vgg19', 'resnet50', 'vit_base_patch16_224')
PATIENT_RE = re.compile(r'(OAS1_\d{4,})', re.IGNORECASE)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SUFFIXES = {'.jpg', '.jpeg', '.png'}


''')


# Script piece 2/12

# In[8]:


SCRIPT_PARTS.append(r'''def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, default='/kaggle/input/imagesoasis')
    p.add_argument('--output', type=str, default='/kaggle/working/oasis_revision_results')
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
''')


# Script piece 3/12

# In[9]:


SCRIPT_PARTS.append(r'''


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
''')


# Script piece 4/12

# In[10]:


SCRIPT_PARTS.append(r'''        with Image.open(p) as im:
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


def audit_and_split(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    paths = locate_files(a.data_root)
    print(f'Found {len(paths):,} candidate images. Verifying files and participant IDs...', flush=True)
    # Map preserves order; bounded by thread pool, not by GPU memory.
    with ThreadPoolExecutor(max_workers=a.integrity_workers) as pool:
        rows = list(tqdm(pool.map(lambda p: validate_one(p, not a.skip_hashes), paths),
                         total=len(paths), desc='Integrity audit'))
    raw = pd.DataFrame(rows)
    raw.to_csv(out / 'raw_image_integrity_audit.csv', index=False)
    if (raw.status == 'missing_participant_id').any():
        raise RuntimeError('Unresolved participant IDs exist: see raw_image_integrity_audit.csv. '
                           'Do not claim participant independence until these are resolved.')
    clean = raw[raw.status == 'valid'].copy()
    bad_count = int((raw.status != 'valid').sum())
    print(f'Unreadable/invalid exclusions: {bad_count}', flush=True)
    # A participant must not change diagnosis within this dataset without an explicit protocol.
    class_per_id = clean.groupby('participant_id').label.nunique()
    conflicts = class_per_id[class_per_id > 1]
    if len(conflicts):
        conflicting_rows = clean[clean.participant_id.isin(conflicts.index)]
        conflicting_rows.to_csv(out / 'conflicting_participant_labels.csv', index=False)
        raise RuntimeError(f'{len(conflicts)} participants occur under multiple classes. '
                           'Resolve the source labels/scan dates first. See conflicting_participant_labels.csv')
    cross_participant_duplicate_hashes = 0
    within_participant_duplicate_images = 0
    if not a.skip_hashes:
        hash_subject_count = clean.groupby('sha256').participant_id.nunique()
        cross = set(hash_subject_count[hash_subject_count > 1].index)
        cross_participant_duplicate_hashes = len(cross)
        is_cross = clean.sha256.isin(cross)
        if is_cross.any():
            clean.loc[is_cross, 'status'] = 'cross_participant_exact_duplicate'
        print(f'Cross-participant duplicate hashes: {len(cross)}; removing every implicated image.', flush=True)
        clean = clean[~is_cross].copy()
        # Remove exact duplicate files within one participant (keep one reproducibly).
        dup = clean.duplicated(subset=['participant_id', 'sha256'], keep='first')
        within_participant_duplicate_images = int(dup.sum())
''')


# Script piece 5/12

# In[11]:


SCRIPT_PARTS.append(r'''        clean.loc[dup, 'status'] = 'within_participant_exact_duplicate'
        clean = clean[~dup].copy()
    # Document all exclusions including exact duplicates.
    selected_paths = set(clean.path)
    raw.loc[(raw.status == 'valid') & ~raw.path.isin(selected_paths), 'status'] = 'exact_duplicate_excluded'
    raw.to_csv(out / 'full_integrity_and_exclusion_manifest.csv', index=False)
    patients = clean.groupby('participant_id').agg(label=('label', 'first'),
                                                    images=('path', 'size')).reset_index()
    audit_table = patients.groupby('label').agg(participants=('participant_id', 'nunique'),
                                                images=('images', 'sum')).reindex(ALL_CLASSES, fill_value=0)
    audit_table.to_csv(out / 'source_population_by_class.csv')
    print('\nVerified source cohort by class:\n' + audit_table.to_string(), flush=True)
    if (audit_table.loc[list(CLASSES), 'participants'] < 7).any():
        raise RuntimeError('Insufficient participants for stratified three-way splitting. Review cohort.')
    # Primary task drops Moderate Dementia entirely: only 2 participants are reported there.
    primary_subjects = patients[patients.label.isin(CLASSES)].copy()
    p_train, p_temp = train_test_split(primary_subjects, test_size=0.30,
                                      stratify=primary_subjects.label,
                                      random_state=a.split_seed)
    p_val, p_test = train_test_split(p_temp, test_size=0.50,
                                   stratify=p_temp.label, random_state=a.split_seed)
    mapping = {}
    for split, part in [('train', p_train), ('val', p_val), ('test', p_test)]:
        for pid in part.participant_id:
            if pid in mapping:
                raise AssertionError(f'Participant appears twice: {pid}')
            mapping[pid] = split
    primary = clean[clean.label.isin(CLASSES)].copy()
    primary['split'] = primary.participant_id.map(mapping)
    primary['target'] = primary.label.map({c: i for i, c in enumerate(CLASSES)})
    assert primary.split.notna().all() and primary.target.notna().all()
    primary['target'] = primary.target.astype(int)
    primary.sort_values(['split','label','participant_id','path'], inplace=True)
    primary.to_csv(out / 'participant_grouped_primary_manifest.csv', index=False)
    subject_rows = patients.copy()
    subject_rows['split'] = subject_rows.participant_id.map(mapping).fillna('excluded_from_primary_task')
    subject_rows.to_csv(out / 'subject_partition_assignments.csv', index=False)
    overlap = {}
    sets = {s: set(primary.loc[primary.split == s, 'participant_id']) for s in ('train','val','test')}
    for x,y in [('train','val'), ('train','test'), ('val','test')]:
        overlap[f'{x}_vs_{y}'] = len(sets[x] & sets[y])
    if any(overlap.values()):
        raise AssertionError(f'Participant-overlap audit FAILED: {overlap}')
    # Recheck files and unique path assignment for exact test membership.
    assert primary.path.is_unique
    split_tab = primary.groupby(['split','label']).agg(images=('path','size'),
             participants=('participant_id','nunique')).reset_index()
    split_tab.to_csv(out / 'split_class_counts.csv', index=False)
    summary = {
        'source_root': a.data_root, 'split_seed': a.split_seed,
        'primary_classes': list(CLASSES), 'excluded_primary_class': 'Moderate Dementia',
        'excluded_primary_reason': 'Participant sample too small for three-way grouped evaluation',
        'candidate_images': len(paths), 'invalid_image_exclusions': bad_count,
        'cross_participant_duplicate_hashes': cross_participant_duplicate_hashes,
        'within_participant_duplicate_image_exclusions': within_participant_duplicate_images,
''')


# Script piece 6/12

# In[12]:


SCRIPT_PARTS.append(r'''        'content_hash_audit_enabled': not a.skip_hashes,
        'final_primary_images': len(primary),
        'participants_in_primary': primary.participant_id.nunique(),
        'split_images': {s:int((primary.split==s).sum()) for s in sets},
        'split_participants': {s:len(sets[s]) for s in sets},
        'pairwise_participant_overlaps': overlap,
        'labels': {str(i):c for i,c in enumerate(CLASSES)},
    }
    (out / 'audit_summary.json').write_text(json.dumps(summary, indent=2))
    print('\nGROUPED PARTITIONS:\n' + split_tab.to_string(index=False), flush=True)
    print('Verified participant overlaps:', overlap, flush=True)
    return summary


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
''')


# Script piece 7/12

# In[13]:


SCRIPT_PARTS.append(r'''        m = timm.create_model(name, pretrained=True, num_classes=num_classes)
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


def bootstrap_by_participant(df, predictions, reps, seed):
    # Resample participants (not correlated slices) with replacement.
    rng = np.random.default_rng(seed)
    arr = df.reset_index(drop=True)
    by_part = arr.groupby('participant_id').indices
    ids = np.asarray(sorted(by_part))
    labels_by_subject = arr.groupby('participant_id').target.first().to_dict()
''')


# Script piece 8/12

# In[14]:


SCRIPT_PARTS.append(r'''    ids_by_class = {label:np.asarray([pid for pid in ids if labels_by_subject[pid]==label])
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
''')


# Script piece 9/12

# In[15]:


SCRIPT_PARTS.append(r'''                base = model.module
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
''')


# Script piece 10/12

# In[16]:


SCRIPT_PARTS.append(r'''        else:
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
        metrics.update(bootstrap_by_participant(test_df,pred,a.bootstrap_reps,seed))
        metrics.update({'model':name, 'seed':seed, 'test_images':len(test_df),
                        'test_participants':test_df.participant_id.nunique(),
                        'best_epoch':checkpoint['epoch'], 'runtime_seconds':time.time()-start,
                        'training_budget_epochs':a.epochs,
                        'head_epochs':a.head_epochs,'batch_per_gpu':a.batch_per_gpu,
                        'world_size':world,'head_lr':a.head_lr,'full_lr':a.lr,
                        'validation_selection':'minimum validation weighted cross-entropy',
                        'architecture_comparison':'complete pipelines with shared common resolution and budget'})
        (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2))
        pd.DataFrame(confusion_matrix(y,pred,labels=range(len(CLASSES))),
                     index=CLASSES, columns=CLASSES).to_csv(out/'confusion_matrix.csv')
        (out/'classification_report.txt').write_text(classification_report(
            y,pred, labels=range(len(CLASSES)), target_names=CLASSES,zero_division=0,digits=4))
        print(f'FINAL {name} seed={seed}: {metrics}',flush=True)
    barrier()
    del model, base
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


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
''')


# Script piece 11/12

# In[17]:


SCRIPT_PARTS.append(r'''    summaries = frame.groupby('model',sort=False).agg(
        n_runs=('seed','size'), accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
        balanced_accuracy_mean=('balanced_accuracy','mean'),
        balanced_accuracy_sd=('balanced_accuracy','std'),
        macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
        test_images=('test_images','first'),test_participants=('test_participants','first')
    )
    summaries.to_csv(out/'model_comparison_summary.csv')
    print('\nMODEL COMPARISON (subject-grouped independent test):\n',summaries.to_string(),flush=True)
    print('\nFindings are slice-level metrics on held-out participants. '
          'Bootstrap 95% intervals are in each test_metrics.json. '
          'No clinical validation or architectural superiority is implied.', flush=True)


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
                print('Reusing audited participant manifest:', manifest_file, flush=True)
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
        assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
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
''')


# Script piece 12/12

# In[18]:


SCRIPT_PARTS.append(r'''    finally:
        if world > 1:
            dist.destroy_process_group()

if __name__ == '__main__':
    main()
''')


# Writing the script and verifying Python syntax: This creates kaggle_oasis_participant_ddp.py in /kaggle/working/. It also prints the first lines and verifies the script compiles before attempting the dataset audit.

# In[19]:


import ast
SCRIPT_PATH = Path('/kaggle/working/kaggle_oasis_participant_ddp.py')
full_script = ''.join(SCRIPT_PARTS)
ast.parse(full_script)  # raises an error if assembly failed
SCRIPT_PATH.write_text(full_script, encoding='utf-8')
print('Script created:', SCRIPT_PATH)
print('Script lines:', len(full_script.splitlines()))
print('Script bytes:', SCRIPT_PATH.stat().st_size)
assert SCRIPT_PATH.exists() and SCRIPT_PATH.stat().st_size > 10000


# Running only the image-integrity and participant-split audit: This is the crucial first experiment. It reads images, checks for corruption and exact duplicates, extracts participant IDs, creates grouped splits, and writes audit files. It does not train neural networks. The full integrity audit will take some time. 

# In[20]:


OUTPUT = Path('/kaggle/working/oasis_revision_results')
cmd = [sys.executable, str(SCRIPT_PATH), '--data-root', str(DATA_ROOT),
       '--output', str(OUTPUT), '--audit-only']
print('Running:', ' '.join(cmd))
result = subprocess.run(cmd)
print('Exit code:', result.returncode)
if result.returncode != 0:
    raise RuntimeError('Audit failed. Inspect the error immediately above; do not train yet.')


# Reading the real audit results: Show participant counts, exact dataset exclusions and pairwise overlaps computed from the actual files. A zero-overlap figure is only meaningful if all three partitions have participants.

# In[21]:


import json, pandas as pd
summary = json.loads((OUTPUT / 'audit_summary.json').read_text())
print(json.dumps(summary, indent=2))
print('Participants and images by diagnostic class:')
display(pd.read_csv(OUTPUT / 'source_population_by_class.csv'))
print('Class counts in final grouped splits:')
display(pd.read_csv(OUTPUT / 'split_class_counts.csv'))
assert all(v == 0 for v in summary['pairwise_participant_overlaps'].values())
assert all(v > 0 for v in summary['split_participants'].values())
print('PASS: non-empty participant-disjoint partitions.')


# Inspecting participant assignments and final test manifest: This confirms that the same identified test slices will be used for every architecture. Review counts carefully, especially the number of held-out participants in Mild Dementia.

# In[22]:


manifest = pd.read_csv(OUTPUT / 'participant_grouped_primary_manifest.csv')
print('Manifest rows:', len(manifest))
print('Participants:', manifest.participant_id.nunique())
display(manifest.groupby(['split','label']).agg(
    slices=('path','size'), participants=('participant_id','nunique')).reset_index())
print('Example test rows:')
display(manifest[manifest.split.eq('test')][['participant_id','filename','label']].head(8))


# Choosing training settings: For the first full run, use one seed (42) so any GPU issues are caught before attempting more expensive repetitions. With two T4s, batch size 8 is per GPU (global batch approximately 16). These settings are provisional training choices, not evidence that tuning is optimal.

# In[23]:


SEEDS = [43,44]              # Later use [42, 43, 44] for repeated experiments
EPOCHS = 12               # Maximum epochs; early stopping may finish earlier
HEAD_EPOCHS = 1           # Warm up classifier head before fine-tuning backbone
PATIENCE = 5
BATCH_PER_GPU = 8
MODELS = ['vgg19', 'resnet50', 'vit_base_patch16_224']
print('Models:', MODELS, '| seeds:', SEEDS, '| GPUs:', torch.cuda.device_count())
assert torch.cuda.device_count() == 2, 'Select Kaggle accelerator GPU T4 ×2 before training.'


# Training and evaluating with both T4 GPUs: Runs PyTorch torchrun --nproc_per_node=2, which starts one worker per GPU. All models use the exact same participant-grouped manifest and test samples. Results are saved after each completed model/seed. This is the GPU-intensive cell.

# In[24]:


import shutil
TORCHRUN = shutil.which('torchrun')
if TORCHRUN is None:
    raise RuntimeError('torchrun not found; check PyTorch installation.')
command = [TORCHRUN, '--standalone', '--nproc_per_node=2', str(SCRIPT_PATH),
           '--data-root', str(DATA_ROOT), '--output', str(OUTPUT),
           '--reuse-audit', '--seeds', *map(str, SEEDS),
           '--epochs', str(EPOCHS), '--head-epochs', str(HEAD_EPOCHS),
           '--patience', str(PATIENCE), '--batch-per-gpu', str(BATCH_PER_GPU),
           '--models', *MODELS]
print('Launching DDP with 2 GPU workers...')
result = subprocess.run(command)
print('Training exit code:', result.returncode)
if result.returncode != 0:
    raise RuntimeError('Training failed. Examine the error log above; existing audit data is preserved.')


# Displaying the real model comparison: Read the generated CSV tables. No fabricated model metrics are included.

# In[34]:


comparison_path = OUTPUT / 'model_comparison_summary.csv'
metrics_path = OUTPUT / 'all_run_metrics.csv'
if not comparison_path.exists():
    raise FileNotFoundError('No model summary yet.')
print('Model comparison:')
display(pd.read_csv(comparison_path))
print('Per-model, per-seed measurements:')
display(pd.read_csv(metrics_path))


# Confirming every pipeline used the same test images: The benchmark already shares a common manifest; this is an independent output-level check of the saved predictions.

# In[43]:


expected = set(manifest.loc[manifest.split.eq('test'), 'path'])
for name in MODELS:
    for seed in SEEDS:
        p = OUTPUT / name / f'seed_{seed}' / 'test_slice_predictions.csv'
        results = pd.read_csv(p)
        paths = list(results['path'])
        assert len(paths) == len(expected) and set(paths) == expected
        assert results['path'].is_unique
        print(f'PASS {name}, seed {seed}: {len(paths)} identical test slices')


# In[45]:


from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

RESULTS = Path("/kaggle/working/oasis_revision_results")
FIGURES = RESULTS / "publication_figures"
FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = {
    "vgg19": "VGG-19",
    "resnet50": "ResNet-50",
    "vit_base_patch16_224": "ViT-B/16"
}

SEEDS_ALL = [42, 43, 44]

CLASS_NAMES = [
    "Mild Dementia",
    "Non Demented",
    "Very mild Dementia"
]

available_runs = [
    (model, seed)
    for model in MODELS
    for seed in SEEDS_ALL
    if (RESULTS / model / f"seed_{seed}" / "test_metrics.json").exists()
]

print("Completed experiments:")
for model, seed in available_runs:
    print(f"{MODELS[model]} | Seed {seed}")

print(f"\nTotal completed runs: {len(available_runs)}")


# Confusion matrices for all three models: This generates a separate confusion matrix for each model using seed 42. The rows represent actual diagnostic classes; columns represent predicted classes.

# In[47]:


from sklearn.metrics import confusion_matrix

for model, label in MODELS.items():
    pred_file = RESULTS / model / "seed_43" / "test_slice_predictions.csv"

    if not pred_file.exists():
        print(f"Skipping {label}: predictions not found")
        continue

    df = pd.read_csv(pred_file)

    cm = confusion_matrix(
        df["target"],
        df["prediction"],
        labels=[0, 1, 2]
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title(f"{label} — Confusion Matrix (Seed 42)")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{model}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# In[48]:


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

SEEDS = [43, 44]

for seed in SEEDS:
    for model, label in MODELS.items():

        pred_file = (
            RESULTS / model /
            f"seed_{seed}" /
            "test_slice_predictions.csv"
        )

        if not pred_file.exists():
            print(f"Skipping {label}, Seed {seed}: file not found")
            continue

        df = pd.read_csv(pred_file)

        cm = confusion_matrix(
            df["target"],
            df["prediction"],
            labels=[0, 1, 2]
        )

        plt.figure(figsize=(8, 6))

        ax = sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5
        )

        ax.set_title(
            f"{label} — Confusion Matrix (Seed {seed})",
            fontsize=14
        )
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = (
            FIGURES /
            f"{model}_seed_{seed}_confusion_matrix.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

        print(f"Saved: {save_path}")


# Normalized confusion matrices: Because this dataset is strongly imbalanced, the normalized confusion matrix is particularly important. It shows the percentage of images correctly or incorrectly classified within each true class.

# In[40]:


for model, label in MODELS.items():
    pred_file = RESULTS / model / "seed_42" / "test_slice_predictions.csv"

    if not pred_file.exists():
        continue

    df = pd.read_csv(pred_file)

    cm = confusion_matrix(
        df["target"],
        df["prediction"],
        labels=[0, 1, 2],
        normalize="true"
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"label": "Percentage (%)"}
    )

    plt.title(f"{label} — Normalized Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{model}_normalized_confusion.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# In[ ]:





# Training and validation loss curves: This helps to identify convergence, overfitting, and differences between training procedures.

# In[50]:


from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

SEEDS = [43, 44]

for seed in SEEDS:
    for model, label in MODELS.items():

        pred_file = (
            RESULTS / model /
            f"seed_{seed}" /
            "test_slice_predictions.csv"
        )

        if not pred_file.exists():
            print(f"Skipping {label}, Seed {seed}: file not found")
            continue

        df = pd.read_csv(pred_file)

        cm = confusion_matrix(
            df["target"],
            df["prediction"],
            labels=[0, 1, 2],
            normalize="true"
        ) * 100

        plt.figure(figsize=(8, 6))

        ax = sns.heatmap(
            cm,
            annot=True,
            fmt=".1f",
            vmin=0,
            vmax=100,
            cbar_kws={"label": "Percentage (%)"},
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5
        )

        ax.set_title(
            f"{label} — Confusion Matrix (Seed {seed})",
            fontsize=14
        )
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = (
            FIGURES /
            f"{model}_seed_{seed}_confusion_matrix.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

        print(f"Saved: {save_path}")


# Model performance comparison across seeds: This chart compares the three models using their completed test runs.

# In[51]:


records = []

for model, seed in available_runs:
    metrics_file = RESULTS / model / f"seed_{seed}" / "test_metrics.json"

    with open(metrics_file) as f:
        data = json.load(f)

    records.append({
        "Model": MODELS[model],
        "Seed": seed,
        "Accuracy": data["accuracy"],
        "Balanced Accuracy": data["balanced_accuracy"],
        "Macro-F1": data["macro_f1"]
    })

metrics_df = pd.DataFrame(records)

if metrics_df.empty:
    raise RuntimeError("No completed model results found.")

long_df = metrics_df.melt(
    id_vars=["Model", "Seed"],
    value_vars=["Accuracy", "Balanced Accuracy", "Macro-F1"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=long_df,
    x="Model",
    y="Score",
    hue="Metric",
    errorbar=None
)

plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Comparison of Participant-Independent MRI Classification")
plt.legend(title="Metric")
plt.tight_layout()

plt.savefig(
    FIGURES / "model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

display(metrics_df)


# In[53]:


import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

SEEDS = [43, 44]

records = []

# Load results for both seeds and all three models
for model, label in MODELS.items():
    for seed in SEEDS:
        metrics_file = (
            RESULTS / model / f"seed_{seed}" / "test_metrics.json"
        )

        if not metrics_file.exists():
            print(f"Missing: {label}, Seed {seed}")
            continue

        with open(metrics_file) as f:
            data = json.load(f)

        records.append({
            "Model": label,
            "Seed": seed,
            "Accuracy": data["accuracy"] * 100,
            "Balanced Accuracy": data["balanced_accuracy"] * 100,
            "Macro-F1": data["macro_f1"] * 100
        })

metrics_df = pd.DataFrame(records)

if metrics_df.empty:
    raise RuntimeError("No completed results found.")

# Save and display the numerical results
metrics_df.to_csv(
    FIGURES / "model_comparison_seeds_43_44.csv",
    index=False
)

print("Model performance for seeds 43 and 44 (%)")
display(metrics_df.round(2))

# Convert to long format for plotting
long_df = metrics_df.melt(
    id_vars=["Model", "Seed"],
    value_vars=["Accuracy", "Balanced Accuracy", "Macro-F1"],
    var_name="Metric",
    value_name="Score"
)

# Plot 1: Separate results for every model and seed
long_df["Model / Seed"] = (
    long_df["Model"] + "\nSeed " +
    long_df["Seed"].astype(str)
)

plt.figure(figsize=(14, 6))

ax = sns.barplot(
    data=long_df,
    x="Model / Seed",
    y="Score",
    hue="Metric",
    errorbar=None
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=8
    )

ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_ylabel("Performance (%)")
ax.set_xlabel("Model and Random Seed")
ax.set_title(
    "Participant-Independent MRI Classification — Seeds 43 and 44"
)
ax.legend(title="Evaluation Metric")
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    FIGURES / "model_comparison_seeds_43_44.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Calculate mean and SD across the two seeds
summary = metrics_df.groupby("Model")[
    ["Accuracy", "Balanced Accuracy", "Macro-F1"]
].agg(["mean", "std"])

print("\nMean ± SD across seeds 43 and 44 (%)")
display(summary.round(2))

# Plot 2: Mean performance across seeds
mean_df = (
    metrics_df.groupby("Model")[
        ["Accuracy", "Balanced Accuracy", "Macro-F1"]
    ]
    .mean()
    .reset_index()
)

mean_long = mean_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    data=mean_long,
    x="Model",
    y="Score",
    hue="Metric",
    errorbar=None
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.set_ylabel("Mean Performance (%)")
ax.set_xlabel("Model")
ax.set_title(
    "Mean Classification Performance Across Seeds 43 and 44"
)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    FIGURES / "model_mean_comparison_seeds_43_44.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# Class-wise precision, recall and F1-score: This is especially relevant because the Moderate Dementia class was excluded, and the remaining Mild Dementia class has only three independent test participants.
# 
# 
# * The y-axis displays 0%–100%.
# * Each bar has its percentage label, such as 85.4%.
# * Precision, recall and F1-score appear side by side for each diagnostic class.
# * A numerical percentage table appears below each figure.
# * Each plot is saved at 300 DPI, suitable for manuscript preparation.
# 
# These percentages represent slice-level performance evaluated on independent test participants. They should not be presented as participant-level diagnostic accuracy.

# In[ ]:


from sklearn.metrics import classification_report
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import pandas as pd

for model, label in MODELS.items():
    pred_file = RESULTS / model / "seed_42" / "test_slice_predictions.csv"

    if not pred_file.exists():
        print(f"Skipping {label}: predictions not found.")
        continue

    df = pd.read_csv(pred_file)

    report = classification_report(
        df["target"],
        df["prediction"],
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    class_df = pd.DataFrame(report).T.loc[
        CLASS_NAMES,
        ["precision", "recall", "f1-score"]
    ]

    # Convert scores to percentages
    class_df = class_df * 100

    ax = class_df.plot(
        kind="bar",
        figsize=(11, 6),
        rot=15,
        width=0.75
    )

    # Add percentage labels above every bar
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%",
            padding=3,
            fontsize=9
        )

    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylabel("Performance (%)", fontsize=12)
    ax.set_xlabel("Diagnostic Class", fontsize=12)
    ax.set_title(
        f"{label} — Class-wise Classification Performance (Seed 42)",
        fontsize=14
    )

    ax.legend(
        ["Precision", "Recall", "F1-score"],
        loc="upper right"
    )

    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{model}_classwise_performance_percent.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Display corresponding percentage table
    print(f"\n{label} — Class-wise Performance (%)")
    display(class_df.round(2))


# In[54]:


from sklearn.metrics import classification_report
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt
import pandas as pd

SEEDS = [43, 44]

for seed in SEEDS:
    for model, label in MODELS.items():

        pred_file = (
            RESULTS / model /
            f"seed_{seed}" /
            "test_slice_predictions.csv"
        )

        if not pred_file.exists():
            print(f"Skipping {label}, Seed {seed}: predictions not found.")
            continue

        df = pd.read_csv(pred_file)

        report = classification_report(
            df["target"],
            df["prediction"],
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        class_df = pd.DataFrame(report).T.loc[
            CLASS_NAMES,
            ["precision", "recall", "f1-score"]
        ] * 100

        ax = class_df.plot(
            kind="bar",
            figsize=(11, 6),
            rot=15,
            width=0.75
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.1f%%",
                padding=3,
                fontsize=9
            )

        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

        ax.set_ylabel("Performance (%)", fontsize=12)
        ax.set_xlabel("Diagnostic Class", fontsize=12)

        ax.set_title(
            f"{label} — Class-wise Performance (Seed {seed})",
            fontsize=14
        )

        ax.legend(
            ["Precision", "Recall", "F1-score"],
            loc="upper right"
        )

        ax.grid(axis="y", alpha=0.2)
        plt.tight_layout()

        save_path = (
            FIGURES /
            f"{model}_seed_{seed}_classwise_performance_percent.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

        print(f"\n{label} — Seed {seed} — Class-wise Performance (%)")
        display(class_df.round(2))

        # Save numerical results separately
        class_df.to_csv(
            FIGURES /
            f"{model}_seed_{seed}_classwise_performance.csv"
        )

print("\nAll available class-wise figures and tables saved.")


# Download a ZIP of all outputs: The ZIP contains audit files, split manifests, run histories, checkpoints and result CSVs. Its size may be large because it includes model weights. If Kaggle notebook outputs are not visible in the file sidebar, use the link below.

# In[55]:


import shutil
from IPython.display import FileLink, display
archive = shutil.make_archive('/kaggle/working/OASIS_Revision_Results', 'zip', root_dir=OUTPUT)
print('Created:', archive, '| size MB:', round(Path(archive).stat().st_size/1e6, 1))
display(FileLink(archive))


# LIME for the participant-independent OASIS MRI experiment: Kaggle / 2 × T4: LIME inference runs on one T4. No retraining. Uses the audited test manifest and completed ViT-B/16 checkpoint.
# 

# Installing LIME and checking outputs

# In[58]:


get_ipython().run_line_magic('pip', '-q install lime scikit-image timm')
from pathlib import Path
import numpy as np, pandas as pd, torch, timm, matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from lime import lime_image
from skimage.segmentation import slic, mark_boundaries
from itertools import combinations
from IPython.display import display

ROOT = Path('/kaggle/working/oasis_revision_results')
OUT = ROOT / 'lime_reliability_visuals'
OUT.mkdir(parents=True, exist_ok=True)
MODEL = 'vit_base_patch16_224'   # can change to 'vgg19' or 'resnet50'
TRAINING_SEED = 44               # selected completed ViT-B/16 training run
CLASSES = ('Mild Dementia', 'Non Demented', 'Very mild Dementia')
checkpoint = ROOT / MODEL / f'seed_{TRAINING_SEED}' / 'best_weights.pt'
manifest_path = ROOT / 'participant_grouped_primary_manifest.csv'
for p in (checkpoint, manifest_path):
    if not p.is_file(): raise FileNotFoundError(f'Missing: {p}')
print('Checkpoint:', checkpoint)
print('Selected training seed:', TRAINING_SEED)
print('Manifest:', manifest_path)
print('Available GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')


# Loading ViT-B/16 checkpoint from training seed 44 (no retraining)

# In[59]:


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
if tuple(ck['class_order']) != CLASSES:
    raise ValueError(f'Checkpoint class order is {ck["class_order"]}; expected {CLASSES}')
net = timm.create_model(MODEL, pretrained=False, num_classes=len(CLASSES))
net.load_state_dict(ck['model'], strict=True)
net.to(device).eval()
tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

def predict_proba(images, batch_size=24):
    result = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([tf(Image.fromarray(np.asarray(z,dtype=np.uint8)).convert('RGB'))
                                 for z in images[start:start+batch_size]]).to(device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device.type=='cuda')):
                logits = net(batch)
            result.append(torch.softmax(logits.float(),dim=1).cpu().numpy())
    return np.concatenate(result,axis=0)
print('Loaded', MODEL, 'training seed', TRAINING_SEED)


# Selecting one deterministic test image per held-out participant: The primary demonstration selects one participant from each class. The audit can use more participants; only three Mild Dementia test participants exist, so do not claim large independent-sample evidence for that class.

# In[60]:


manifest = pd.read_csv(manifest_path)
test = manifest.loc[manifest['split'].eq('test')].copy()
assert test['participant_id'].notna().all()
assert test['label'].isin(CLASSES).all()
# Fixed, reproducible selection: take the alphabetically middle filename for each participant.
rows=[]
for (label, pid), g in test.groupby(['label','participant_id']):
    g=g.sort_values('path')
    rows.append(g.iloc[len(g)//2])
selected = pd.DataFrame(rows).reset_index(drop=True)
print('Held-out participants per class:')
print(selected.groupby('label').participant_id.nunique().reindex(CLASSES))
# Representative demo: one test participant from each class, deterministic order.
demo = pd.concat([selected[selected.label==c].head(1) for c in CLASSES],ignore_index=True)
display(demo[['participant_id','label','path']])


# Generating and saving qualitative LIME explanations: The same superpixel segmentation is used throughout the stability experiment. Green boundaries indicate the 8 highest positively weighted superpixels for the model-predicted class; this is not a clinically verified brain-region map.

# In[61]:


from skimage.segmentation import mark_boundaries

def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((224,224)))

def one_lime(image, lime_seed=101, num_samples=1000):
    segments = slic(image,n_segments=40,compactness=10,sigma=1,
                    start_label=0,channel_axis=-1)
    pred = predict_proba([image])[0]
    class_idx = int(pred.argmax())
    explainer=lime_image.LimeImageExplainer(random_state=lime_seed)
    explanation=explainer.explain_instance(
        image, classifier_fn=predict_proba, labels=(class_idx,),
        num_samples=num_samples, hide_color=0,
        segmentation_fn=lambda _: segments)
    weights=explanation.local_exp[class_idx]
    positive=[seg for seg,weight in weights if weight > 0][:8]
    mask=np.isin(segments,positive)
    return pred,class_idx,mask,segments

for row in demo.itertuples(index=False):
    img=read_rgb(row.path)
    prob,idx,mask,segments=one_lime(img,101,1000)
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    ax[0].imshow(img);ax[0].set_title('Original MRI slice')
    ax[1].imshow(mark_boundaries(img,mask));ax[1].set_title('LIME selected superpixels')
    ax[2].imshow(img);ax[2].imshow(mask,alpha=.40,cmap='Greens');ax[2].set_title('Attribution overlay')
    for a in ax:a.axis('off')
    fig.suptitle(f'{row.label} | Pred: {CLASSES[idx]} ({prob[idx]:.1%}) | {row.participant_id}')
    fig.tight_layout()
    save=OUT/f'{MODEL}_trainseed{TRAINING_SEED}_{row.participant_id}_LIME.png'
    fig.savefig(save,dpi=300,bbox_inches='tight')
    plt.show()
    print('Saved',save)


# Quantitative explanation stability and occlusion sensitivity: For an initial check, use up to 3 participants per class, 2 LIME seeds, and 2 perturbation sample sizes. We can later increase LIME_SEEDS and SAMPLE_SIZES. These are explanation seeds, not model-training seeds. LIME masks are compared using Jaccard overlap; deletion of highlighted pixels is compared with an equal-area random-pixel control. This is only an occlusion sensitivity proxy, not definitive faithfulness or clinical validity.

# In[62]:


# Initial reliability audit for the seed-44 checkpoint.
# Expand to LIME_SEEDS = [101,202,303] and SAMPLE_SIZES = [500,1000,2000]
# after confirming this run succeeds. No model retraining is needed.
PARTICIPANTS_PER_CLASS = 3
LIME_SEEDS = [101,202]
SAMPLE_SIZES = [500,1000]

audit = pd.concat([selected[selected.label==c].head(PARTICIPANTS_PER_CLASS)
                   for c in CLASSES],ignore_index=True)
print('Audit size:',len(audit),'independent participants')
print('Total explanations:',len(audit)*len(LIME_SEEDS)*len(SAMPLE_SIZES))

def jaccard(x,y):
    union=np.logical_or(x,y).sum()
    return float(np.logical_and(x,y).sum()/union) if union else np.nan

results=[];stability=[]
for i,row in audit.iterrows():
    img=read_rgb(row.path)
    baseline=predict_proba([img])[0]
    target=int(baseline.argmax())
    masks={}
    # Fixed, simple background proxy (near-black), NOT a brain segmentation.
    background=(img.max(axis=2)<=10)
    for ns in SAMPLE_SIZES:
        for ls in LIME_SEEDS:
            _, idx, mask, segments=one_lime(img,lime_seed=ls,num_samples=ns)
            assert idx==target
            masks[(ns,ls)]=mask
            deleted=img.copy(); deleted[mask]=0
            rng=np.random.default_rng(2000+i*100+ns+ls)
            random_mask=np.zeros(mask.size,dtype=bool)
            if mask.any():
                random_mask[rng.choice(mask.size,size=int(mask.sum()),replace=False)]=True
            random_mask=random_mask.reshape(mask.shape)
            random_deleted=img.copy();random_deleted[random_mask]=0
            p_top=float(predict_proba([deleted])[0,target])
            p_rand=float(predict_proba([random_deleted])[0,target])
            results.append({'participant_id':row.participant_id,'true_label':row.label,
                'predicted_label':CLASSES[target],'samples':ns,'lime_seed':ls,
                'mask_area_fraction':float(mask.mean()),
                'selected_background_fraction':float((mask&background).sum()/max(1,mask.sum())),
                'original_prob':float(baseline[target]),
                'top_region_deletion_drop':float(baseline[target])-p_top,
                'equal_area_random_deletion_drop':float(baseline[target])-p_rand})
    for (config1,m1),(config2,m2) in combinations(masks.items(),2):
        stability.append({'participant_id':row.participant_id,
            'samples_1':config1[0],'seed_1':config1[1],
            'samples_2':config2[0],'seed_2':config2[1],
            'same_sample_size':config1[0]==config2[0],
            'jaccard_iou':jaccard(m1,m2)})
    print(f'Completed {i+1}/{len(audit)}: {row.participant_id}',flush=True)

results_df=pd.DataFrame(results);stability_df=pd.DataFrame(stability)
results_df.to_csv(OUT/f'{MODEL}_trainseed{TRAINING_SEED}_lime_occlusion.csv',index=False)
stability_df.to_csv(OUT/f'{MODEL}_trainseed{TRAINING_SEED}_lime_stability.csv',index=False)
audit.to_csv(OUT/f'{MODEL}_trainseed{TRAINING_SEED}_selected_test_participants.csv',index=False)
print('Mean explanation Jaccard:',round(stability_df.jaccard_iou.mean(),3))
print('Mean top-region deletion drop:',round(results_df.top_region_deletion_drop.mean(),3))
print('Mean random-control deletion drop:',round(results_df.equal_area_random_deletion_drop.mean(),3))
display(results_df.groupby('true_label')[['top_region_deletion_drop','equal_area_random_deletion_drop',
             'selected_background_fraction']].mean().round(3))


# Stability plot and ZIP export

# In[63]:


import shutil
fig,ax=plt.subplots(figsize=(7,4))
stability_df.boxplot(column='jaccard_iou',by='same_sample_size',ax=ax)
plt.suptitle('');ax.set_title('LIME mask overlap across perturbation configurations')
ax.set_ylabel('Jaccard overlap (0–1)');ax.set_xlabel('Same perturbation sample size')
fig.tight_layout();fig.savefig(OUT/'lime_stability_boxplot.png',dpi=300,bbox_inches='tight')
plt.show()
zip_path=shutil.make_archive('/kaggle/working/LIME_Revision_Results','zip',root_dir=OUT)
print('Download:',zip_path)

