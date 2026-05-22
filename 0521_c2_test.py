"""
test30-qp (CIFAR10): QP-F / QP-B vs Baseline
==============================================
Phase 1: Warmup (auto EMA 기반 종료)
Phase 2 — 동일 warmup snapshot 에서 2개 모델 interleaved:
  [QPF]  Freeze q-only  : sort=(1-q), tier=all-alive (BN 만 후순위)
  [BL]   Baseline       : plain Adam, freeze 없음

q persistence score (갈래 2):
  u_{p,t} = 1{r_t > 0} * 1{r_t <= alpha_tau}
  q_{p,t} = beta_q * q_{p,t-1} + (1-beta_q) * u_{p,t}   beta_q=0.7
  alpha_tau = 매 step 살아있는(r_t>0) 위치의 동적 30번째 백분위수

출력:
  compare_curves.png
  u_fraction.png
  sign_flip_*.png
  *_train_losses_all_seeds.pkl
"""

import os

# ========================================
# GPU 설정
# ========================================
GPU_IDS = [0, 1, 2, 3]
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(g) for g in GPU_IDS)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONHASHSEED'] = '82'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import copy
import pickle
import random

# ========================================
# Random Seed 고정
# ========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import multiprocessing as _mp
if _mp.current_process().name == 'MainProcess':
    print(f'Using device: {device}')
    print(f'GPU IDs: {GPU_IDS}')

os.makedirs('results', exist_ok=True)

# ========================================
# Configuration
# ========================================
DATASET = 'CIFAR10'
WARMUP_EPOCHS = 5       # AUTO_WARMUP=False 일 때 사용

AUTO_WARMUP = True
WARMUP_LOSS_EMA_BETA = 0.9
WARMUP_RATE_EMA_BETA = 0.9
WARMUP_RATE_EMA_INIT = 0.1
WARMUP_RATE_THRESHOLD = 0.065
MAX_TOTAL_EPOCHS = 70
MAX_WARMUP_EPOCHS = 50
MIN_WARMUP_EPOCHS = 2

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MOMENTUM_BETA = 0.3

BATCH_SIZE = 256

USE_PRETRAINED = False

RANDOM_SEEDS = [100]

# ========================================
# Warmup 체크포인트 설정
# ========================================
WARMUP_SAVE = True
WARMUP_SKIP = True
EXPERIMENT_TAG = 'test30_q_cifar10'
WARMUP_CKPT_DIR = f'results/warmup_ckpts_{EXPERIMENT_TAG}'
WARMUP_CKPT_SEARCH_DIRS = [
    WARMUP_CKPT_DIR,
    'results/warmup_ckpts_test29_r_ema_cifar10',
    'results/warmup_ckpts_test28_param_stability_cifar10',
    'results/warmup_ckpts_test27_cifar10',
    'results/warmup_ckpts_test26_cifar10',
]
WARMUP_CKPT_FILENAME_TAGS = (
    'test30_q_cifar10',
    'test29_r_ema_cifar10',
    'test28_param_stability_cifar10',
    'test27_cifar10',
    'test26_cifar10',
    'test24_cifar10',
)
WARMUP_META_EXPERIMENT_TAGS_OK = frozenset({
    'test30_q_cifar10',
    'test29_r_ema_cifar10',
    'test28_param_stability_cifar10',
    'test27_cifar10',
    'test26_cifar10',
    'test24_cifar10',
})

# ========================================
# Freeze / q 하이퍼파라미터
# ========================================
SKIP_BN_FREEZE = True
FREEZE_TARGET_FRACTION = 0.3

RT_EMA_BETA = 0.7          # beta_q
ALPHA_TAU_MODE = 'dynamic_pct'
ALPHA_TAU_DYNAMIC_PCT = 30.0
ALPHA_TAU_FIXED = 0.5

# ========================================
# 콘솔 로그 파일 저장
# ========================================
SAVE_CONSOLE_LOG = True
CONSOLE_LOG_DIR = f'results/logs_{EXPERIMENT_TAG}'
CONSOLE_LOG_FILENAME = f'{EXPERIMENT_TAG}_run.log'


# ========================================
# Model — ResNet-18 for CIFAR
# ========================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, self.expansion * out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, num_classes=10, input_channels=3, num_blocks=[2, 2, 2, 2]):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(input_channels, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(BasicBlock, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(x.view(x.size(0), -1))


def get_model_config(dataset):
    configs = {
        'CIFAR10':  {'num_classes': 10,  'input_channels': 3},
        'CIFAR100': {'num_classes': 100, 'input_channels': 3},
    }
    if dataset not in configs:
        raise ValueError(f"Unknown dataset: {dataset}.")
    return configs[dataset]


# ========================================
# Dataset — 로컬 data/ 사용 (download=False)
# ========================================
def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_dataset(dataset_name, batch_size=128, seed=82):
    if dataset_name == 'CIFAR10':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_dataset = datasets.CIFAR10(root='data', train=True, download=False,
                                          transform=train_transform)
    elif dataset_name == 'CIFAR100':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        train_dataset = datasets.CIFAR100(root='data', train=True, download=False,
                                           transform=train_transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}.")

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True,
                              worker_init_fn=_seed_worker, generator=g)
    print(f"{dataset_name} dataset loaded: Train={len(train_dataset)}")
    return train_loader


def compute_loss(model, x, y):
    return F.cross_entropy(model(x), y)


# ========================================
# Training — Warmup
# ========================================
def train_warmup_epoch(model, optimizer, train_loader, epoch,
                       momentum_dict=None, prev_momentum_dict=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    if momentum_dict is None:
        momentum_dict = {}
    if prev_momentum_dict is None:
        prev_momentum_dict = {}

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        for pname, param in model.named_parameters():
            if param.grad is not None:
                g = param.grad.detach()
                if pname in momentum_dict:
                    prev_momentum_dict[pname] = momentum_dict[pname].clone()
                    momentum_dict[pname] = MOMENTUM_BETA * momentum_dict[pname] + g
                else:
                    momentum_dict[pname] = g.clone()
                    prev_momentum_dict[pname] = g.clone()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
        with torch.no_grad():
            _, predicted = model(inputs).max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100. * correct / total if total > 0 else 0.0
    return running_loss / len(train_loader), acc, momentum_dict, prev_momentum_dict


# ========================================
# Training — Baseline (plain Adam)
# ========================================
def train_plain_epoch(model, optimizer, train_loader, epoch, step_losses=None,
                       sign_tracker=None, u_fraction_step=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()
        if sign_tracker is not None:
            sign_tracker.update(model, optimizer)
        if u_fraction_step is not None:
            r_t = compute_r_t_flat(model, optimizer)
            a_tau = compute_alpha_tau(r_t)
            u_frac = ((r_t > 0) & torch.isfinite(r_t) & (r_t <= a_tau)).float().mean().item()
            u_fraction_step.append(u_frac)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step_losses is not None:
            step_losses.append(loss.item())
        running_loss += loss.item()
        with torch.no_grad():
            _, predicted = model(inputs).max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100. * correct / total if total > 0 else 0.0
    return running_loss / len(train_loader), acc


# ========================================
# Warmup Checkpoint
# ========================================
def warmup_ckpt_path(ckpt_dir, dataset, seed, use_pretrained, tag=None):
    os.makedirs(ckpt_dir, exist_ok=True)
    init_type = 'pretrained' if use_pretrained else 'random'
    t = EXPERIMENT_TAG if tag is None else tag
    return os.path.join(ckpt_dir,
                        f'warmup_{dataset.lower()}_{init_type}_seed{seed}_{t}.pt')


def find_existing_warmup_ckpt(dataset, seed, use_pretrained):
    init_type = 'pretrained' if use_pretrained else 'random'
    for d in WARMUP_CKPT_SEARCH_DIRS:
        os.makedirs(d, exist_ok=True)
        for tag in WARMUP_CKPT_FILENAME_TAGS:
            p = os.path.join(d,
                    f'warmup_{dataset.lower()}_{init_type}_seed{seed}_{tag}.pt')
            if os.path.exists(p):
                return p
    return None


def save_warmup_checkpoint(path, *, model, optimizer, train_loader,
                            actual_warmup_epochs, warmup_losses,
                            L_ema, r_ema, seed, dataset, use_pretrained):
    ckpt = {
        'model_state':     copy.deepcopy(model.state_dict()),
        'optimizer_state': copy.deepcopy(optimizer.state_dict()),
        'rng_torch':       torch.get_rng_state(),
        'rng_torch_cuda':  (torch.cuda.get_rng_state_all()
                            if torch.cuda.is_available() else None),
        'rng_numpy':  np.random.get_state(),
        'rng_python': random.getstate(),
        'rng_loader_g': (train_loader.generator.get_state()
                         if getattr(train_loader, 'generator', None) is not None
                         else None),
        'actual_warmup_epochs': int(actual_warmup_epochs),
        'warmup_losses': list(warmup_losses),
        'L_ema': float(L_ema) if L_ema is not None else None,
        'r_ema': float(r_ema) if r_ema is not None else None,
        'meta': {
            'seed': int(seed),
            'dataset': str(dataset),
            'use_pretrained': bool(use_pretrained),
            'batch_size': int(BATCH_SIZE),
            'learning_rate': float(LEARNING_RATE),
            'weight_decay': float(WEIGHT_DECAY),
            'auto_warmup': bool(AUTO_WARMUP),
            'warmup_rate_threshold': float(WARMUP_RATE_THRESHOLD),
            'experiment_tag': str(EXPERIMENT_TAG),
            # 이전 test26 ckpt 와의 호환성용 더미
            'anti_freeze_top_rt_fraction': 0.0,
            'anti_freeze_exclude_bn': True,
            'anti_rt_grad_abs_eps': 0.0,
            'freeze_target_fractions': [FREEZE_TARGET_FRACTION],
            'skip_bn_freeze': bool(SKIP_BN_FREEZE),
        },
    }
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(ckpt, path)
    print(f"  [WARMUP-SAVE] -> {path}  (warmup_epochs={actual_warmup_epochs})")


def load_warmup_checkpoint(path, *, expected_seed, expected_dataset,
                            expected_use_pretrained):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    meta = ckpt.get('meta', {})
    mismatches = []
    if int(meta.get('seed', -1)) != int(expected_seed):
        mismatches.append(f"seed (ckpt={meta.get('seed')}, expected={expected_seed})")
    if str(meta.get('dataset', '')) != str(expected_dataset):
        mismatches.append(f"dataset (ckpt={meta.get('dataset')}, expected={expected_dataset})")
    if bool(meta.get('use_pretrained', None)) != bool(expected_use_pretrained):
        mismatches.append(
            f"use_pretrained (ckpt={meta.get('use_pretrained')}, "
            f"expected={expected_use_pretrained})")
    et = meta.get('experiment_tag')
    if et is not None and str(et) not in WARMUP_META_EXPERIMENT_TAGS_OK:
        ok = ', '.join(sorted(WARMUP_META_EXPERIMENT_TAGS_OK))
        mismatches.append(f"experiment_tag (ckpt={et}, allowed: {ok})")
    if mismatches:
        raise RuntimeError(
            "Warmup checkpoint meta mismatch:\n  - "
            + "\n  - ".join(mismatches) + f"\n(path={path})")
    return ckpt


def restore_from_warmup_ckpt(ckpt, *, model, optimizer, train_loader):
    model.load_state_dict(copy.deepcopy(ckpt['model_state']))
    optimizer.load_state_dict(copy.deepcopy(ckpt['optimizer_state']))
    torch.set_rng_state(ckpt['rng_torch'])
    if ckpt.get('rng_torch_cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt['rng_torch_cuda'])
    np.random.set_state(ckpt['rng_numpy'])
    random.setstate(ckpt['rng_python'])
    if (ckpt.get('rng_loader_g') is not None
            and getattr(train_loader, 'generator', None) is not None):
        train_loader.generator.set_state(ckpt['rng_loader_g'])


# ========================================
# r_t / Freeze mask 유틸
# ========================================
_R_TIER_OFFSET = 1.0e30
_R_INF_REPLACE = 1.0e29


def _flatten_param_info(model, optimizer):
    """모든 파라미터를 글로벌 1D r_t 벡터로 평탄화."""
    r_chunks, bn_chunks, offsets, param_list = [], [], [0], []
    target_device = next(model.parameters()).device

    for pname, p in model.named_parameters():
        n = p.numel()
        param_list.append((pname, p))
        is_bn = ('bn' in pname.lower())
        if p.grad is None:
            r = torch.full((n,), float('inf'), dtype=torch.float32, device=target_device)
        else:
            g = p.grad
            state = optimizer.state.get(p, {})
            exp_avg = state.get('exp_avg')
            m = exp_avg if exp_avg is not None else g.detach()
            r = (g.abs() / m.abs().clamp(min=1e-30)).detach().float().view(-1)
        r_chunks.append(r)
        bn_chunks.append(torch.full((n,), is_bn, dtype=torch.bool, device=target_device))
        offsets.append(offsets[-1] + n)

    r_flat = torch.cat(r_chunks)
    is_bn  = torch.cat(bn_chunks)
    offsets_cpu = torch.tensor(offsets, dtype=torch.int64, device='cpu')
    return r_flat, is_bn, offsets_cpu, param_list


def build_freeze_masks_budget(model, optimizer, target_fraction, skip_bn_first,
                               sort_key_override=None, tier_source_override=None):
    """전체 numel 의 round(fraction×N) 개 동결 마스크 반환."""
    r_flat, is_bn, offsets_cpu, param_list = _flatten_param_info(model, optimizer)
    N = int(r_flat.numel())
    K = max(0, min(N, int(round(float(target_fraction) * N))))

    sort_src = r_flat if sort_key_override  is None else sort_key_override
    tier_src = r_flat if tier_source_override is None else tier_source_override

    is_inf_tier = torch.isposinf(tier_src)
    nz_nonbn_pos = int(((~is_bn) & ((tier_src > 0) | is_inf_tier)).sum().item())

    if K == 0:
        empty = [torch.empty(0, dtype=torch.int64, device=r_flat.device)
                 for _ in param_list]
        return empty, K, N, nz_nonbn_pos, torch.empty(0, dtype=torch.int64,
                                                        device=r_flat.device)

    # 정렬 키 구성 (+∞ → 1e29 치환 후 티어 가산)
    r_key = torch.where(torch.isposinf(sort_src),
                        torch.full_like(sort_src, _R_INF_REPLACE), sort_src)
    r_key = torch.nan_to_num(r_key, nan=0.0, posinf=_R_INF_REPLACE, neginf=0.0)

    is_zero_like = (tier_src == 0) | torch.isnan(tier_src)
    key = r_key.clone()
    if skip_bn_first:
        key = key + (
            (is_zero_like & (~is_bn)).to(key.dtype) * _R_TIER_OFFSET
            + is_bn.to(key.dtype) * (2.0 * _R_TIER_OFFSET)
        )
    else:
        key = key + is_zero_like.to(key.dtype) * _R_TIER_OFFSET

    _, idx_global = torch.topk(key, K, largest=False, sorted=False)
    offsets_dev = offsets_cpu.to(idx_global.device)
    layer_id = torch.bucketize(idx_global, offsets_dev[1:-1], right=True)
    local_idx = idx_global - offsets_dev[layer_id]

    per_layer_idx = [local_idx[layer_id == li] for li in range(len(param_list))]
    return per_layer_idx, K, N, nz_nonbn_pos, idx_global


def compute_r_t_flat(model, optimizer):
    r_flat, _, _, _ = _flatten_param_info(model, optimizer)
    return r_flat


# ========================================
# q persistence score
# ========================================
def compute_alpha_tau(r_t):
    if ALPHA_TAU_MODE == 'fixed':
        return float(ALPHA_TAU_FIXED)
    finite = r_t[torch.isfinite(r_t) & (r_t > 0)]
    if finite.numel() == 0:
        return float('inf')
    return float(torch.quantile(finite, q=ALPHA_TAU_DYNAMIC_PCT / 100.0).item())


def update_q(q, r_t, alpha_tau, beta=RT_EMA_BETA):
    alive = (r_t > 0) & torch.isfinite(r_t)
    u = alive & (r_t <= alpha_tau)
    q.mul_(beta).add_(u.to(q.dtype), alpha=(1.0 - beta))
    return q




# ========================================
# Sign Flip Tracker
# ========================================
class SignFlipTracker:
    """매 step 부호 전환 파라미터 수 추적.

    cond1: g_{t-1} * g_t    < 0
    cond2: m_{t-1} * m_t    < 0   (m_t = beta1*m_{t-1} + (1-beta1)*g_t)
    cond3: m_{t-1} * g_t    < 0

    update()는 backward() 직후, optimizer.step() 직전에 호출.
    """

    def __init__(self, name='?'):
        self.name = name
        self.prev_g = None   # (N,) float32, GPU
        self.cond1 = []
        self.cond2 = []
        self.cond3 = []

    def update(self, model, optimizer):
        beta1 = float(optimizer.param_groups[0]['betas'][0])
        dev = next(model.parameters()).device

        g_parts, m_parts = [], []
        for p in model.parameters():
            n = p.numel()
            if p.grad is not None:
                g_parts.append(p.grad.detach().float().view(-1))
            else:
                g_parts.append(torch.zeros(n, dtype=torch.float32, device=dev))
            state = optimizer.state.get(p, {})
            exp_avg = state.get('exp_avg')
            if exp_avg is not None:
                m_parts.append(exp_avg.detach().float().view(-1))
            else:
                m_parts.append(torch.zeros(n, dtype=torch.float32, device=dev))

        g_t = torch.cat(g_parts)       # (N,)
        m_prev = torch.cat(m_parts)    # (N,)  — m_{t-1}
        m_t = beta1 * m_prev + (1.0 - beta1) * g_t   # predicted m_t

        # cond1: g_{t-1} * g_t < 0
        if self.prev_g is not None:
            self.cond1.append(int(((self.prev_g * g_t) < 0).sum().item()))
        else:
            self.cond1.append(0)

        # cond2: m_{t-1} * m_t < 0
        self.cond2.append(int(((m_prev * m_t) < 0).sum().item()))

        # cond3: m_{t-1} * g_t < 0
        self.cond3.append(int(((m_prev * g_t) < 0).sum().item()))

        self.prev_g = g_t.detach()


# ========================================
# Training — QP-F (q-only freeze, backup→step→restore)
# ========================================
def train_qp_freeze_epoch(model, optimizer, train_loader,
                           q_state,
                           step_losses=None, freeze_ratio_step=None,
                           nz_freeze_ratio_step=None, alpha_tau_log=None,
                           sign_tracker=None, u_fraction_step=None):
    """[QPF] q-only freeze: sort=(1-q), tier=all-alive (BN 만 후순위)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        if sign_tracker is not None:
            sign_tracker.update(model, optimizer)
        r_t_now = compute_r_t_flat(model, optimizer)
        if q_state['q'] is None:
            q_state['q'] = torch.zeros_like(r_t_now)

        sort_override = 1.0 - q_state['q']
        tier_override = torch.ones_like(r_t_now)  # 모두 alive → dead tier 없음

        per_layer_idx, K, N_total, nz, _ = build_freeze_masks_budget(
            model, optimizer, FREEZE_TARGET_FRACTION,
            skip_bn_first=SKIP_BN_FREEZE,
            sort_key_override=sort_override,
            tier_source_override=tier_override,
        )

        # backup → step → restore
        saved = []
        fr_frozen = 0
        for (pname, p), idx_local in zip(model.named_parameters(), per_layer_idx):
            n = int(idx_local.numel())
            fr_frozen += n
            if n > 0:
                idx_dev = idx_local.to(p.device, non_blocking=True)
                saved.append((p, idx_dev, p.data.view(-1)[idx_dev].clone()))

        if freeze_ratio_step is not None:
            freeze_ratio_step.append(fr_frozen / N_total * 100 if N_total > 0 else 0.0)
        if nz_freeze_ratio_step is not None:
            nz_freeze_ratio_step.append(fr_frozen / nz * 100 if nz > 0 else 0.0)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        with torch.no_grad():
            for p, idx_dev, saved_vals in saved:
                p.data.view(-1)[idx_dev] = saved_vals

        # q 갱신
        a_tau = compute_alpha_tau(r_t_now)
        if alpha_tau_log is not None:
            alpha_tau_log.append(a_tau)
        update_q(q_state['q'], r_t_now, a_tau)
        if u_fraction_step is not None:
            u_frac = ((r_t_now > 0) & torch.isfinite(r_t_now) & (r_t_now <= a_tau)).float().mean().item()
            u_fraction_step.append(u_frac)

        if step_losses is not None:
            step_losses.append(loss.item())
        running_loss += loss.item()
        with torch.no_grad():
            _, pr = model(inputs).max(1)
            correct += pr.eq(targets).sum().item()
            total += targets.size(0)

    acc = 100. * correct / total if total > 0 else 0.0
    return running_loss / len(train_loader), acc



# ========================================
# Plotting
# ========================================
def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def _setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        import matplotlib.font_manager as fm
        installed = {f.name for f in fm.fontManager.ttflist}
        for name in ('NanumGothic', 'Noto Sans CJK KR', 'Noto Sans CJK'):
            if name in installed:
                plt.rcParams['font.family'] = name
                plt.rcParams['axes.unicode_minus'] = False
                return plt
    except Exception:
        pass
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def plot_train_loss_compare(warmup_losses, qpf_losses, bl_losses,
                             out_path, freeze_fraction=None):
    plt = _setup_matplotlib()
    n_w = len(warmup_losses)
    n_p = max(len(qpf_losses), len(bl_losses))
    if n_w + n_p == 0:
        return
    epochs_all = np.arange(1, n_w + n_p + 1)
    ft = freeze_fraction if freeze_fraction is not None else FREEZE_TARGET_FRACTION

    def _cat(p): return list(warmup_losses) + list(p)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(epochs_all[:n_w + len(bl_losses)],  _cat(bl_losses),
            color='#1f77b4', label='[BL]  Baseline', linewidth=1.8)
    ax.plot(epochs_all[:n_w + len(qpf_losses)], _cat(qpf_losses),
            color='#2ca02c', label=f'[QP-F] q-only freeze ({ft*100:.0f}%)',
            linewidth=1.8, linestyle='--')
    if n_w > 0:
        ax.axvline(n_w, color='gray', linestyle=':', alpha=0.6,
                   label=f'Warmup end (ep{n_w})')
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Train Loss')
    ax.set_title(f'test30-qp  —  QP-F vs Baseline  (CIFAR10, freeze {ft*100:.0f}%)')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)
    last_qpf = qpf_losses[-1] if qpf_losses else float('nan')
    last_bl  = bl_losses[-1]  if bl_losses  else float('nan')
    fig.suptitle(f'Same warmup ckpt, Adam lr fixed  |  '
                 f'Last: QP-F={last_qpf:.4f}  BL={last_bl:.4f}')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_u_fraction(qpf_u_step, bl_u_step, out_path, seed):
    plt = _setup_matplotlib()
    if not qpf_u_step and not bl_u_step:
        return
    fig, ax = plt.subplots(figsize=(12, 4.5))
    if qpf_u_step:
        ys = np.asarray(qpf_u_step, dtype=np.float64)
        ax.plot(np.arange(1, len(ys) + 1), ys * 100,
                color='#2ca02c', linewidth=0.8, alpha=0.85,
                label=f'QP-F   mean={ys.mean()*100:.2f}%')
    if bl_u_step:
        ys = np.asarray(bl_u_step, dtype=np.float64)
        ax.plot(np.arange(1, len(ys) + 1), ys * 100,
                color='#1f77b4', linewidth=0.8, alpha=0.85,
                label=f'BL     mean={ys.mean()*100:.2f}%')
    ax.set_xlabel('Phase-2 step')
    ax.set_ylabel(r'$u_{p,t}=1$ 비율 (%)')
    ax.set_title(f'조건 만족 파라미터 비율  (r_t>0 & r_t≤α_τ)  — seed {seed}')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  u_fraction plot saved -> {out_path}")


# ========================================
# Sign-flip condition plots (3개)
# ========================================
_COND_META = [
    ('cond1', r'$g_{t-1} \cdot g_t < 0$',   'grad sign flip'),
    ('cond2', r'$m_{t-1} \cdot m_t < 0$',   'momentum sign flip'),
    ('cond3', r'$m_{t-1} \cdot g_t < 0$',   'momentum vs grad sign mismatch'),
]


def plot_sign_flip_conditions(sf_qpf, sf_bl, out_dir, seed, n_params=1):
    plt = _setup_matplotlib()
    _ensure_dir(out_dir)

    for attr, math_label, short in _COND_META:
        qpf_vals = np.asarray(getattr(sf_qpf, attr), dtype=np.float64) / n_params * 100
        bl_vals  = np.asarray(getattr(sf_bl,  attr), dtype=np.float64) / n_params * 100

        n = max(len(qpf_vals), len(bl_vals))
        if n == 0:
            continue
        xs_qpf = np.arange(1, len(qpf_vals) + 1)
        xs_bl  = np.arange(1, len(bl_vals)  + 1)

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(xs_qpf, qpf_vals, color='#2ca02c', linewidth=0.8, alpha=0.85,
                label=f'QP-F (freeze)   mean={qpf_vals.mean():.2f}%')
        ax.plot(xs_bl,  bl_vals,  color='#1f77b4', linewidth=0.8, alpha=0.85,
                label=f'Baseline        mean={bl_vals.mean():.2f}%')
        ax.set_xlabel('Phase-2 step')
        ax.set_ylabel('파라미터 비율 (%)')
        ax.set_title(f'{math_label}  ({short})  —  seed {seed}')
        ax.legend(loc='best', fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fname = os.path.join(out_dir, f'sign_flip_{attr}_seed{seed}.png')
        fig.savefig(fname, dpi=130)
        plt.close(fig)
        print(f"  sign_flip plot saved -> {fname}")


# ========================================
# Console Tee
# ========================================
class _TeeStdout:
    def __init__(self, stream, file_handle):
        self._stream = stream
        self._file = file_handle

    def write(self, data):
        self._stream.write(data)
        try:
            self._file.write(data)
            self._file.flush()
        except Exception:
            pass

    def flush(self):
        for s in (self._stream, self._file):
            try:
                s.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


# ========================================
# Main
# ========================================
if __name__ == '__main__':
    import sys as _sys
    if SAVE_CONSOLE_LOG:
        os.makedirs(CONSOLE_LOG_DIR, exist_ok=True)
        _log_path = os.path.join(CONSOLE_LOG_DIR, CONSOLE_LOG_FILENAME)
        _log_fh = open(_log_path, 'w', encoding='utf-8', buffering=1)
        _sys.stdout = _TeeStdout(_sys.stdout, _log_fh)
        _sys.stderr = _TeeStdout(_sys.stderr, _log_fh)
        print(f"[LOG] -> {_log_path}")

    pct_tag = int(round(FREEZE_TARGET_FRACTION * 100))
    print("=" * 80)
    print(f"test30-qp ({EXPERIMENT_TAG})")
    print(f"  Dataset={DATASET},  Adam lr={LEARNING_RATE},  "
          f"freeze K=round({FREEZE_TARGET_FRACTION}×N)={pct_tag}%")
    print(f"  [QPF] q-only freeze  |  [BL] Baseline")
    print(f"  beta_q={RT_EMA_BETA},  alpha_tau_mode={ALPHA_TAU_MODE},  "
          f"dynamic_pct={ALPHA_TAU_DYNAMIC_PCT},  SKIP_BN={SKIP_BN_FREEZE}")
    print(f"  Seeds: {RANDOM_SEEDS}  |  Max epochs: {MAX_TOTAL_EPOCHS}")
    print(f"  Warmup: save={WARMUP_SAVE}, skip={WARMUP_SKIP}")
    print("=" * 80)

    all_train_results = []

    for seed_idx, random_seed in enumerate(RANDOM_SEEDS):
        print(f"\n{'='*80}")
        print(f"Seed {seed_idx+1}/{len(RANDOM_SEEDS)}: {random_seed}")
        print('='*80)

        os.environ['PYTHONHASHSEED'] = str(random_seed)
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

        train_loader = load_dataset(DATASET, batch_size=BATCH_SIZE, seed=random_seed)
        model_config = get_model_config(DATASET)

        model = ResNet(num_classes=model_config['num_classes'],
                       input_channels=model_config['input_channels'],
                       num_blocks=[2, 2, 2, 2]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                               weight_decay=WEIGHT_DECAY)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ResNet-18 (random init)  params={total_params:,}")

        # ── Phase 1: Warmup ──
        ckpt_save_path = warmup_ckpt_path(WARMUP_CKPT_DIR, DATASET, random_seed,
                                          USE_PRETRAINED)
        ckpt_load_path = find_existing_warmup_ckpt(DATASET, random_seed, USE_PRETRAINED)

        warmup_losses = []
        actual_warmup_epochs = WARMUP_EPOCHS
        L_ema = None
        r_ema_warm = WARMUP_RATE_EMA_INIT
        loaded_from_ckpt = False

        if WARMUP_SKIP and ckpt_load_path is not None:
            print(f"\nPhase 1: SKIPPED -- loading {ckpt_load_path}")
            ckpt = load_warmup_checkpoint(ckpt_load_path,
                                          expected_seed=random_seed,
                                          expected_dataset=DATASET,
                                          expected_use_pretrained=USE_PRETRAINED)
            restore_from_warmup_ckpt(ckpt, model=model, optimizer=optimizer,
                                     train_loader=train_loader)
            warmup_losses = list(ckpt.get('warmup_losses', []))
            actual_warmup_epochs = int(ckpt.get('actual_warmup_epochs',
                                                  len(warmup_losses)))
            L_ema = ckpt.get('L_ema')
            r_ema_warm = (ckpt.get('r_ema') if ckpt.get('r_ema') is not None
                          else WARMUP_RATE_EMA_INIT)
            loaded_from_ckpt = True
            print(f"  warmup_epochs={actual_warmup_epochs},  "
                  f"last loss={warmup_losses[-1] if warmup_losses else float('nan'):.4f}")
        else:
            if WARMUP_SKIP and ckpt_load_path is None:
                print(f"\n  [WARMUP-SKIP] no ckpt found -> running from scratch.")
            warmup_limit = MAX_WARMUP_EPOCHS if AUTO_WARMUP else WARMUP_EPOCHS
            print(f"\nPhase 1: Warmup ({'AUTO EMA' if AUTO_WARMUP else f'{WARMUP_EPOCHS} ep fixed'})")

            wmom, wpmom = {}, {}
            for epoch in range(warmup_limit):
                print(f"\n[*] Epoch {epoch+1}/{warmup_limit} [WARM-UP]")
                loss, _, wmom, wpmom = train_warmup_epoch(
                    model, optimizer, train_loader, epoch,
                    momentum_dict=wmom, prev_momentum_dict=wpmom)
                warmup_losses.append(loss)
                print(f"  Loss: {loss:.4f}")
                if AUTO_WARMUP:
                    if L_ema is None:
                        L_ema = loss
                    else:
                        L_ema_prev = L_ema
                        L_ema = (WARMUP_LOSS_EMA_BETA * L_ema
                                 + (1 - WARMUP_LOSS_EMA_BETA) * loss)
                        r_t_warm = ((L_ema_prev - L_ema) / L_ema_prev
                                    if L_ema_prev != 0 else 0.0)
                        r_ema_warm = (WARMUP_RATE_EMA_BETA * r_ema_warm
                                      + (1 - WARMUP_RATE_EMA_BETA) * r_t_warm)
                        print(f"  L_ema={L_ema:.6f} | r_ema={r_ema_warm:.6f} "
                              f"(tau={WARMUP_RATE_THRESHOLD})")
                        if (r_ema_warm < WARMUP_RATE_THRESHOLD
                                and (epoch + 1) >= MIN_WARMUP_EPOCHS):
                            actual_warmup_epochs = epoch + 1
                            print(f"  [AUTO] warmup 종료 at epoch {actual_warmup_epochs}")
                            break
            else:
                actual_warmup_epochs = warmup_limit

            if WARMUP_SAVE:
                save_warmup_checkpoint(
                    ckpt_save_path, model=model, optimizer=optimizer,
                    train_loader=train_loader,
                    actual_warmup_epochs=actual_warmup_epochs,
                    warmup_losses=warmup_losses, L_ema=L_ema, r_ema=r_ema_warm,
                    seed=random_seed, dataset=DATASET, use_pretrained=USE_PRETRAINED)

        current_warmup_epochs = actual_warmup_epochs
        print(f"\nWarmup complete ({current_warmup_epochs} epochs"
              f"{', from ckpt' if loaded_from_ckpt else ''})")

        # ── Snapshot ──
        warmup_model_snapshot = copy.deepcopy(model.state_dict())
        warmup_optim_snapshot = copy.deepcopy(optimizer.state_dict())
        post_warmup_rng = {
            'torch':      torch.get_rng_state(),
            'torch_cuda': (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
            'numpy':      np.random.get_state(),
            'python':     random.getstate(),
            'loader_g':   (train_loader.generator.get_state()
                           if getattr(train_loader, 'generator', None) is not None
                           else None),
        }
        steps_per_epoch = len(train_loader)
        phase2_epochs = MAX_TOTAL_EPOCHS - current_warmup_epochs
        if phase2_epochs <= 0:
            print(f"[WARN] phase2_epochs={phase2_epochs}; skipping.")
            continue

        # ── 3개 모델 초기화 ──
        def _make_fresh():
            m = ResNet(num_classes=model_config['num_classes'],
                       input_channels=model_config['input_channels'],
                       num_blocks=[2, 2, 2, 2]).to(device)
            m.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            o = optim.Adam(m.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            o.load_state_dict(copy.deepcopy(warmup_optim_snapshot))
            return m, o

        model_QPF, opt_QPF = _make_fresh()
        model_BL,  opt_BL  = _make_fresh()

        q_state_QPF = {'q': None}
        sf_QPF = SignFlipTracker(name='QPF')
        sf_BL  = SignFlipTracker(name='BL')

        N_total = sum(p.numel() for p in model_QPF.parameters())
        K_total = int(round(FREEZE_TARGET_FRACTION * N_total))
        print(f"\n  N={N_total:,}  K={K_total:,}")

        # ── Phase 2 ──
        print(f"\n{'='*80}")
        print(f"Phase 2: QPF / BL  interleaved  ({phase2_epochs} epochs)")
        print('='*80)

        qpf_losses, bl_losses = [], []
        qpf_step,   bl_step   = [], []
        qpf_fr_step, qpf_nz_step = [], []
        alpha_tau_QPF_log = []
        qpf_u_step, bl_u_step = [], []

        cur_loader_g = post_warmup_rng['loader_g']

        def _restore_g(state):
            if (state is not None
                    and getattr(train_loader, 'generator', None) is not None):
                train_loader.generator.set_state(state)

        for ep_idx in range(phase2_epochs):
            global_epoch = current_warmup_epochs + ep_idx
            print(f"\n{'-'*78}")
            print(f"[Phase 2] ep {ep_idx+1}/{phase2_epochs}  "
                  f"(global {global_epoch+1}/{MAX_TOTAL_EPOCHS})")
            print(f"{'-'*78}")

            next_loader_g = [None]
            def _capture_g():
                if next_loader_g[0] is None and getattr(train_loader, 'generator', None) is not None:
                    next_loader_g[0] = train_loader.generator.get_state()

            # [QPF]
            _restore_g(cur_loader_g)
            print("[QPF] q-only freeze")
            qpf_loss, _ = train_qp_freeze_epoch(
                model_QPF, opt_QPF, train_loader,
                q_state=q_state_QPF,
                step_losses=qpf_step,
                freeze_ratio_step=qpf_fr_step,
                nz_freeze_ratio_step=qpf_nz_step,
                alpha_tau_log=alpha_tau_QPF_log,
                sign_tracker=sf_QPF,
                u_fraction_step=qpf_u_step,
            )
            _capture_g()
            qpf_losses.append(qpf_loss)
            at_tail = alpha_tau_QPF_log[-steps_per_epoch:]
            u_tail_qpf = qpf_u_step[-steps_per_epoch:]
            print(f"  Loss={qpf_loss:.4f}  "
                  f"freeze/total={np.mean(qpf_fr_step[-steps_per_epoch:]):.2f}%  "
                  f"α·τ(mean)={np.mean(at_tail) if at_tail else float('nan'):.4g}  "
                  f"u_frac={np.mean(u_tail_qpf)*100 if u_tail_qpf else float('nan'):.2f}%")

            # [BL]
            _restore_g(cur_loader_g)
            print("[BL]  Baseline")
            bl_loss, _ = train_plain_epoch(
                model_BL, opt_BL, train_loader, global_epoch,
                step_losses=bl_step,
                sign_tracker=sf_BL,
                u_fraction_step=bl_u_step,
            )
            _capture_g()
            bl_losses.append(bl_loss)
            u_tail_bl = bl_u_step[-steps_per_epoch:]
            print(f"  Loss={bl_loss:.4f}  "
                  f"u_frac={np.mean(u_tail_bl)*100 if u_tail_bl else float('nan'):.2f}%")

            cur_loader_g = next_loader_g[0]

        # ── 결과 저장 ──
        init_type = 'pretrained' if USE_PRETRAINED else 'random'
        out_dir = (f"results/{EXPERIMENT_TAG}_qp_adam_{init_type}_"
                   f"{DATASET.lower()}_freeze{pct_tag}pct_seed{random_seed}")
        _ensure_dir(out_dir)

        def _per_epoch(step_list):
            return [float(np.mean(step_list[ei*steps_per_epoch:(ei+1)*steps_per_epoch]))
                    if step_list[ei*steps_per_epoch:(ei+1)*steps_per_epoch] else 0.0
                    for ei in range(phase2_epochs)]

        train_seed = {
            'random_seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'learning_rate': LEARNING_RATE,
            'freeze_target_fraction': FREEZE_TARGET_FRACTION,
            'skip_bn_freeze': SKIP_BN_FREEZE,
            'rt_ema_beta': RT_EMA_BETA,
            'alpha_tau_mode': ALPHA_TAU_MODE,
            'alpha_tau_dynamic_pct': ALPHA_TAU_DYNAMIC_PCT,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'steps_per_epoch': steps_per_epoch,
            'warmup_losses': warmup_losses,
            'QPF': {
                'losses_per_epoch':          qpf_losses,
                'losses_per_step':           qpf_step,
                'freeze_ratio_step':         qpf_fr_step,
                'nz_freeze_ratio_step':      qpf_nz_step,
                'freeze_ratio_per_epoch':    _per_epoch(qpf_fr_step),
                'nz_freeze_ratio_per_epoch': _per_epoch(qpf_nz_step),
                'alpha_tau_per_step':        list(alpha_tau_QPF_log),
                'alpha_tau_per_epoch':       _per_epoch(alpha_tau_QPF_log),
                'u_fraction_per_step':       list(qpf_u_step),
                'u_fraction_per_epoch':      _per_epoch(qpf_u_step),
            },
            'BL': {
                'losses_per_epoch':     bl_losses,
                'losses_per_step':      bl_step,
                'u_fraction_per_step':  list(bl_u_step),
                'u_fraction_per_epoch': _per_epoch(bl_u_step),
            },
        }
        all_train_results.append(train_seed)

        print(f"\n  Saving plots -> {out_dir}/")
        plot_train_loss_compare(
            warmup_losses, qpf_losses, bl_losses,
            os.path.join(out_dir, 'compare_curves.png'),
            freeze_fraction=FREEZE_TARGET_FRACTION,
        )
        plot_u_fraction(qpf_u_step, bl_u_step,
                        os.path.join(out_dir, 'u_fraction.png'),
                        seed=random_seed)
        plot_sign_flip_conditions(sf_QPF, sf_BL, out_dir, seed=random_seed,
                                  n_params=N_total)

        # 요약
        print(f"\n{'='*80}")
        print(f"Seed {random_seed} summary  (freeze {pct_tag}%)")
        print('-'*80)
        last_qpf = qpf_losses[-1] if qpf_losses else float('nan')
        last_bl  = bl_losses[-1]  if bl_losses  else float('nan')
        print(f"  [QPF] last={last_qpf:.4f}  (Δ vs BL = {last_qpf-last_bl:+.4f})")
        print(f"  [BL]  last={last_bl:.4f}")
        if qpf_u_step:
            print(f"  [QPF] u_frac mean={np.mean(qpf_u_step)*100:.2f}%  "
                  f"last100={np.mean(qpf_u_step[-100:])*100:.2f}%")
        if bl_u_step:
            print(f"  [BL]  u_frac mean={np.mean(bl_u_step)*100:.2f}%  "
                  f"last100={np.mean(bl_u_step[-100:])*100:.2f}%")
        print('='*80)

        del model_QPF, model_BL
        torch.cuda.empty_cache()

    # ── 전체 결과 pkl 저장 ──
    init_type = 'pretrained' if USE_PRETRAINED else 'random'
    train_pkl = (f'results/{EXPERIMENT_TAG}_qp_adam_{init_type}_'
                 f'{DATASET.lower()}_freeze{pct_tag}pct_train_losses_all_seeds.pkl')
    with open(train_pkl, 'wb') as f:
        pickle.dump({'seeds': RANDOM_SEEDS, 'dataset': DATASET,
                     'experiment_tag': EXPERIMENT_TAG,
                     'results_per_seed': all_train_results}, f)

    print(f"\nTrain losses pkl -> {train_pkl}")
    print("\n" + "="*80)
    print("test30-qp complete.")
    print("="*80)
