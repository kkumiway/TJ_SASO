"""
test31-set-freeze (CIFAR10): Set-based freeze comparison
=========================================================
Phase 1: Warmup (auto EMA 기반 종료)
Phase 2 — 동일 warmup snapshot에서 7개 모델:

Sets (per step, per model):
  C1       : q score 상위 K개  (K = round(freeze_fraction * N))
  C2_gg    : g_{t-1} * g_t < 0
  C2_mg    : m_{t-1} * g_t < 0
  x        : min(|C1∩C2_gg|, |C1∩C2_mg|)

Graph 1 (GG — grad sign flip 기반):
  [GG_C1C2]   : C1∩C2_gg   에서 x개 freeze
  [GG_C1nC2]  : C1∩~C2_gg  에서 x개 freeze
  [GG_nC1nC2] : ~C1∩~C2_gg 에서 x개 freeze

Graph 2 (MG — momentum-grad mismatch 기반):
  [MG_C1C2]   : C1∩C2_mg   에서 x개 freeze
  [MG_C1nC2]  : C1∩~C2_mg  에서 x개 freeze
  [MG_nC1nC2] : ~C1∩~C2_mg 에서 x개 freeze

[BL] Baseline: plain Adam, freeze 없음

출력:
  graph1_gg_loss_acc.png
  graph2_mg_loss_acc.png
  *_results_all_seeds.pkl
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

AUTO_WARMUP = False
WARMUP_LOSS_EMA_BETA = 0.9
WARMUP_RATE_EMA_BETA = 0.9
WARMUP_RATE_EMA_INIT = 0.1
WARMUP_RATE_THRESHOLD = 0.065
MAX_TOTAL_EPOCHS = 60
MAX_WARMUP_EPOCHS = 50
MIN_WARMUP_EPOCHS = 2
WARMUP_EPOCHS = 9

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MOMENTUM_BETA = 0.3

BATCH_SIZE = 256
TEST_BATCH_SIZE = 512

USE_PRETRAINED = False
RANDOM_SEEDS = [82]

# ========================================
# Warmup 체크포인트 설정
# ========================================
WARMUP_SAVE = True
WARMUP_SKIP = False
EXPERIMENT_TAG = 'test31_setfreeze_cifar10'
WARMUP_CKPT_DIR = f'results/warmup_ckpts_{EXPERIMENT_TAG}'
WARMUP_CKPT_SEARCH_DIRS = [
    WARMUP_CKPT_DIR,
    'results/warmup_ckpts_test30_q_cifar10',
    'results/warmup_ckpts_test29_r_ema_cifar10',
    'results/warmup_ckpts_test28_param_stability_cifar10',
    'results/warmup_ckpts_test27_cifar10',
    'results/warmup_ckpts_test26_cifar10',
]
WARMUP_CKPT_FILENAME_TAGS = (
    'test31_setfreeze_cifar10',
    'test30_q_cifar10',
    'test29_r_ema_cifar10',
    'test28_param_stability_cifar10',
    'test27_cifar10',
    'test26_cifar10',
    'test24_cifar10',
)
WARMUP_META_EXPERIMENT_TAGS_OK = frozenset({
    'test31_setfreeze_cifar10',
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

RT_EMA_BETA = 0.7
ALPHA_TAU_MODE = 'dynamic_pct'
ALPHA_TAU_DYNAMIC_PCT = 30.0
ALPHA_TAU_FIXED = 0.5

# ========================================
# Arm 설정
# ========================================
ARM_NAMES_GG = ['GG_C1C2', 'GG_C1nC2', 'GG_nC1nC2']
ARM_NAMES_MG = ['MG_C1C2', 'MG_C1nC2', 'MG_nC1nC2']
ALL_ARM_NAMES = ARM_NAMES_GG + ARM_NAMES_MG

ARM_PLOT_INFO = {
    'GG_C1C2':    {'label': r'C1$\cap$C2_gg',    'color': '#d62728', 'ls': '-'},
    'GG_C1nC2':   {'label': r'C1$\cap\neg$C2_gg', 'color': '#ff7f0e', 'ls': '--'},
    'GG_nC1nC2':  {'label': r'$\neg$C1$\cap\neg$C2_gg', 'color': '#8c564b', 'ls': ':'},
    'MG_C1C2':    {'label': r'C1$\cap$C2_mg',    'color': '#9467bd', 'ls': '-'},
    'MG_C1nC2':   {'label': r'C1$\cap\neg$C2_mg', 'color': '#17becf', 'ls': '--'},
    'MG_nC1nC2':  {'label': r'$\neg$C1$\cap\neg$C2_mg', 'color': '#7f7f7f', 'ls': ':'},
}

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
# Dataset
# ========================================
def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_train_loader(dataset_name, batch_size=128, seed=82):
    if dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        dataset = datasets.CIFAR10(root='data', train=True, download=False, transform=transform)
    elif dataset_name == 'CIFAR100':
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        dataset = datasets.CIFAR100(root='data', train=True, download=False, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}.")
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True,
                        worker_init_fn=_seed_worker, generator=g)
    print(f"{dataset_name} train dataset loaded: {len(dataset)}")
    return loader


def load_test_loader(dataset_name, batch_size=512):
    if dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        dataset = datasets.CIFAR10(root='data', train=False, download=False, transform=transform)
    elif dataset_name == 'CIFAR100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        dataset = datasets.CIFAR100(root='data', train=False, download=False, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)
    print(f"{dataset_name} test dataset loaded: {len(dataset)}")
    return loader


def compute_loss(model, x, y):
    return F.cross_entropy(model(x), y)


@torch.no_grad()
def eval_test_acc(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += F.cross_entropy(out, y, reduction='sum').item()
        _, pred = out.max(1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)
    model.train()
    return 100.0 * correct / max(1, total), loss_sum / max(1, total)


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
# Warmup Checkpoint
# ========================================
def warmup_ckpt_path(ckpt_dir, dataset, seed, use_pretrained, tag=None):
    os.makedirs(ckpt_dir, exist_ok=True)
    init_type = 'pretrained' if use_pretrained else 'random'
    t = EXPERIMENT_TAG if tag is None else tag
    return os.path.join(ckpt_dir, f'warmup_{dataset.lower()}_{init_type}_seed{seed}_{t}.pt')


def find_existing_warmup_ckpt(dataset, seed, use_pretrained):
    init_type = 'pretrained' if use_pretrained else 'random'
    for d in WARMUP_CKPT_SEARCH_DIRS:
        os.makedirs(d, exist_ok=True)
        for tag in WARMUP_CKPT_FILENAME_TAGS:
            p = os.path.join(d, f'warmup_{dataset.lower()}_{init_type}_seed{seed}_{tag}.pt')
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


def load_warmup_checkpoint(path, *, expected_seed, expected_dataset, expected_use_pretrained):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    meta = ckpt.get('meta', {})
    mismatches = []
    if int(meta.get('seed', -1)) != int(expected_seed):
        mismatches.append(f"seed (ckpt={meta.get('seed')}, expected={expected_seed})")
    if str(meta.get('dataset', '')) != str(expected_dataset):
        mismatches.append(f"dataset (ckpt={meta.get('dataset')}, expected={expected_dataset})")
    if bool(meta.get('use_pretrained', None)) != bool(expected_use_pretrained):
        mismatches.append(f"use_pretrained (ckpt={meta.get('use_pretrained')}, expected={expected_use_pretrained})")
    et = meta.get('experiment_tag')
    if et is not None and str(et) not in WARMUP_META_EXPERIMENT_TAGS_OK:
        ok = ', '.join(sorted(WARMUP_META_EXPERIMENT_TAGS_OK))
        mismatches.append(f"experiment_tag (ckpt={et}, allowed: {ok})")
    if mismatches:
        raise RuntimeError("Warmup checkpoint meta mismatch:\n  - "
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
# r_t / q 유틸
# ========================================
def _flatten_param_info(model, optimizer):
    r_chunks, offsets, param_list = [], [0], []
    target_device = next(model.parameters()).device
    for pname, p in model.named_parameters():
        n = p.numel()
        param_list.append((pname, p))
        if p.grad is None:
            r = torch.full((n,), float('inf'), dtype=torch.float32, device=target_device)
        else:
            g = p.grad
            state = optimizer.state.get(p, {})
            exp_avg = state.get('exp_avg')
            m = exp_avg if exp_avg is not None else g.detach()
            r = (g.abs() / m.abs().clamp(min=1e-30)).detach().float().view(-1)
        r_chunks.append(r)
        offsets.append(offsets[-1] + n)
    r_flat = torch.cat(r_chunks)
    offsets_cpu = torch.tensor(offsets, dtype=torch.int64, device='cpu')
    return r_flat, offsets_cpu, param_list


def compute_r_t_flat(model, optimizer):
    r_flat, _, _ = _flatten_param_info(model, optimizer)
    return r_flat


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
# Set-based freeze 유틸
# ========================================
def compute_flat_g_and_m(model, optimizer):
    """backward() 직후 flat g_t, m_{t-1} 반환."""
    dev = next(model.parameters()).device
    g_parts, m_parts = [], []
    for p in model.parameters():
        n = p.numel()
        g_parts.append(p.grad.detach().float().view(-1) if p.grad is not None
                        else torch.zeros(n, dtype=torch.float32, device=dev))
        state = optimizer.state.get(p, {})
        exp_avg = state.get('exp_avg')
        m_parts.append(exp_avg.detach().float().view(-1) if exp_avg is not None
                       else torch.zeros(n, dtype=torch.float32, device=dev))
    return torch.cat(g_parts), torch.cat(m_parts)


def compute_set_masks_and_x(q_flat, g_t, m_prev, prev_g, K):
    """
    C1    : top-K by q score
    C2_gg : g_{t-1} * g_t < 0   (None prev_g → all False)
    C2_mg : m_{t-1} * g_t < 0
    x     : min(|C1∩C2_gg|, |C1∩C2_mg|)
    """
    N = q_flat.numel()
    dev = q_flat.device

    if K > 0 and N > 0:
        actual_K = min(K, N)
        _, top_idx = torch.topk(q_flat, actual_K, largest=True, sorted=False)
        C1 = torch.zeros(N, dtype=torch.bool, device=dev)
        C1[top_idx] = True
    else:
        C1 = torch.zeros(N, dtype=torch.bool, device=dev)

    if prev_g is not None:
        C2_gg = (prev_g.to(dev) * g_t) < 0
    else:
        C2_gg = torch.zeros(N, dtype=torch.bool, device=dev)

    C2_mg = (m_prev * g_t) < 0

    n = int((C1 & C2_gg).sum().item())
    m = int((C1 & C2_mg).sum().item())
    x = min(n, m)

    return C1, C2_gg, C2_mg, x


def get_freeze_per_layer(q_flat, subset_mask, x, param_list, offsets_cpu):
    """
    subset_mask 안에서 q score 상위 x개 선택 → per_layer local idx 반환.
    x보다 subset이 작으면 있는 만큼만 freezes.
    """
    dev = q_flat.device
    empty = [torch.empty(0, dtype=torch.int64, device=dev) for _ in param_list]

    avail = int(subset_mask.sum().item())
    if x == 0 or avail == 0:
        return empty, 0

    actual_x = min(x, avail)
    score = q_flat.clone()
    score[~subset_mask] = -1e30
    _, idx_global = torch.topk(score, actual_x, largest=True, sorted=False)

    offsets_dev = offsets_cpu.to(dev)
    layer_id = torch.bucketize(idx_global, offsets_dev[1:-1], right=True)
    local_idx = idx_global - offsets_dev[layer_id]
    per_layer = [local_idx[layer_id == li] for li in range(len(param_list))]
    return per_layer, actual_x


# ========================================
# Training — Set-freeze (6 arms 공용)
# ========================================
def train_set_freeze_epoch(model, optimizer, train_loader,
                            q_state, arm_state, subset_name,
                            step_losses=None, x_per_step=None):
    """
    arm_state: {'prev_g': None}  — step 간 gradient 상태 유지
    subset_name: GG_C1C2 | GG_C1nC2 | GG_nC1nC2 | MG_C1C2 | MG_C1nC2 | MG_nC1nC2
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    N_total = sum(p.numel() for p in model.parameters())
    K = int(round(FREEZE_TARGET_FRACTION * N_total))

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        g_t, m_prev = compute_flat_g_and_m(model, optimizer)
        r_t, offsets_cpu, param_list = _flatten_param_info(model, optimizer)

        if q_state['q'] is None:
            q_state['q'] = torch.zeros_like(r_t)

        C1, C2_gg, C2_mg, x = compute_set_masks_and_x(
            q_state['q'], g_t, m_prev, arm_state['prev_g'], K)

        # subset 결정
        if subset_name == 'GG_C1C2':
            subset = C1 & C2_gg
        elif subset_name == 'GG_C1nC2':
            subset = C1 & ~C2_gg
        elif subset_name == 'GG_nC1nC2':
            subset = ~C1 & ~C2_gg
        elif subset_name == 'MG_C1C2':
            subset = C1 & C2_mg
        elif subset_name == 'MG_C1nC2':
            subset = C1 & ~C2_mg
        elif subset_name == 'MG_nC1nC2':
            subset = ~C1 & ~C2_mg
        else:
            raise ValueError(f"Unknown subset_name: {subset_name}")

        # BN 파라미터 후순위 (SKIP_BN_FREEZE)
        if SKIP_BN_FREEZE:
            is_bn = torch.zeros(N_total, dtype=torch.bool, device=r_t.device)
            off = 0
            for pname, p in model.named_parameters():
                n = p.numel()
                if 'bn' in pname.lower():
                    is_bn[off:off + n] = True
                off += n
            subset = subset & ~is_bn

        per_layer, actual_x = get_freeze_per_layer(
            q_state['q'], subset, x, param_list, offsets_cpu)

        if x_per_step is not None:
            x_per_step.append(actual_x)

        # backup → step → restore
        saved = []
        for (pname, p), idx_local in zip(model.named_parameters(), per_layer):
            if idx_local.numel() > 0:
                idx_dev = idx_local.to(p.device, non_blocking=True)
                saved.append((p, idx_dev, p.data.view(-1)[idx_dev].clone()))

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        with torch.no_grad():
            for p, idx_dev, saved_vals in saved:
                p.data.view(-1)[idx_dev] = saved_vals

        # q 갱신
        a_tau = compute_alpha_tau(r_t)
        update_q(q_state['q'], r_t, a_tau)

        # prev_g 갱신
        arm_state['prev_g'] = g_t.detach()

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


def _plot_group(arm_names, group_label, condition_label,
                warmup_losses, arm_train_loss, arm_test_acc,
                n_warm, out_path, seed, freeze_fraction):
    plt = _setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    pct = int(round(freeze_fraction * 100))

    xs_warm = np.arange(1, n_warm + 1)
    ref_len = max((len(arm_train_loss.get(a, [])) for a in arm_names), default=0)
    xs_p2   = np.arange(n_warm + 1, n_warm + 1 + ref_len)

    for ax_idx, (ax, metric, ylabel) in enumerate(zip(
        axes,
        [arm_train_loss, arm_test_acc],
        ['Train Loss', 'Test Accuracy (%)'],
    )):
        if ax_idx == 0 and warmup_losses:
            ax.plot(xs_warm, warmup_losses, color='#aaaaaa', linewidth=1.2,
                    linestyle=':', label='Warmup')
            ax.axvline(n_warm, color='gray', linestyle=':', alpha=0.5)

        for arm in arm_names:
            vals = metric.get(arm, [])
            if not vals:
                continue
            info = ARM_PLOT_INFO[arm]
            ys = np.asarray(vals, dtype=np.float64)
            fmt = '.2f' if ax_idx == 1 else '.4f'
            ax.plot(xs_p2[:len(ys)], ys,
                    color=info['color'], linestyle=info['ls'],
                    linewidth=1.6, marker='o', markersize=2.5,
                    label=f"{info['label']}  last={ys[-1]:{fmt}}")

        ax.set_xlabel('Epoch (global)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{group_label} — {ylabel}  ({condition_label}, seed {seed})')
        ax.legend(loc='best', fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f'{EXPERIMENT_TAG}  |  CIFAR10  |  freeze_frac={pct}%', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  plot saved -> {out_path}")


def plot_graph1(warmup_losses, arm_train_loss, arm_test_acc, n_warm, out_path, seed):
    _plot_group(
        ARM_NAMES_GG, 'Graph 1 (GG)', r'g_{t-1}·g_t < 0',
        warmup_losses, arm_train_loss, arm_test_acc,
        n_warm, out_path, seed, FREEZE_TARGET_FRACTION)


def plot_graph2(warmup_losses, arm_train_loss, arm_test_acc, n_warm, out_path, seed):
    _plot_group(
        ARM_NAMES_MG, 'Graph 2 (MG)', r'm_{t-1}·g_t < 0',
        warmup_losses, arm_train_loss, arm_test_acc,
        n_warm, out_path, seed, FREEZE_TARGET_FRACTION)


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
    print(f"{EXPERIMENT_TAG}")
    print(f"  Dataset={DATASET},  lr={LEARNING_RATE},  freeze_frac={FREEZE_TARGET_FRACTION}")
    print(f"  beta_q={RT_EMA_BETA},  alpha_tau={ALPHA_TAU_MODE}({ALPHA_TAU_DYNAMIC_PCT}th pct)")
    print(f"  Seeds: {RANDOM_SEEDS}  |  Max epochs: {MAX_TOTAL_EPOCHS}")
    print(f"  Warmup: save={WARMUP_SAVE}, skip={WARMUP_SKIP}")
    print("=" * 80)

    all_results = []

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

        train_loader = load_train_loader(DATASET, batch_size=BATCH_SIZE, seed=random_seed)
        test_loader  = load_test_loader(DATASET, batch_size=TEST_BATCH_SIZE)
        model_config = get_model_config(DATASET)

        model = ResNet(num_classes=model_config['num_classes'],
                       input_channels=model_config['input_channels'],
                       num_blocks=[2, 2, 2, 2]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                               weight_decay=WEIGHT_DECAY)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ResNet-18 (random init)  params={total_params:,}")

        # ── Phase 1: Warmup ──
        ckpt_save_path = warmup_ckpt_path(WARMUP_CKPT_DIR, DATASET, random_seed, USE_PRETRAINED)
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
            actual_warmup_epochs = int(ckpt.get('actual_warmup_epochs', len(warmup_losses)))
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
                        L_ema = WARMUP_LOSS_EMA_BETA * L_ema + (1 - WARMUP_LOSS_EMA_BETA) * loss
                        r_t_warm = ((L_ema_prev - L_ema) / L_ema_prev if L_ema_prev != 0 else 0.0)
                        r_ema_warm = WARMUP_RATE_EMA_BETA * r_ema_warm + (1 - WARMUP_RATE_EMA_BETA) * r_t_warm
                        print(f"  L_ema={L_ema:.6f} | r_ema={r_ema_warm:.6f} (tau={WARMUP_RATE_THRESHOLD})")
                        if r_ema_warm < WARMUP_RATE_THRESHOLD and (epoch + 1) >= MIN_WARMUP_EPOCHS:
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

        # ── 모델 초기화 ──
        def _make_fresh():
            m = ResNet(num_classes=model_config['num_classes'],
                       input_channels=model_config['input_channels'],
                       num_blocks=[2, 2, 2, 2]).to(device)
            m.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            o = optim.Adam(m.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            o.load_state_dict(copy.deepcopy(warmup_optim_snapshot))
            return m, o

        arm_models = {}
        arm_opts   = {}
        for arm in ALL_ARM_NAMES:
            arm_models[arm], arm_opts[arm] = _make_fresh()

        arm_q_states = {arm: {'q': None} for arm in ARM_NAMES_GG + ARM_NAMES_MG}
        arm_states   = {arm: {'prev_g': None} for arm in ARM_NAMES_GG + ARM_NAMES_MG}

        N_total = sum(p.numel() for p in arm_models[ALL_ARM_NAMES[0]].parameters())
        K_total = int(round(FREEZE_TARGET_FRACTION * N_total))
        print(f"\n  N={N_total:,}  K(C1)={K_total:,}")

        # ── Phase 2 ──
        print(f"\n{'='*80}")
        print(f"Phase 2: 6 arms interleaved  ({phase2_epochs} epochs)")
        print('='*80)

        arm_train_loss_ep  = {arm: [] for arm in ALL_ARM_NAMES}
        arm_test_acc_ep    = {arm: [] for arm in ALL_ARM_NAMES}
        arm_test_loss_ep   = {arm: [] for arm in ALL_ARM_NAMES}
        arm_step_losses    = {arm: [] for arm in ALL_ARM_NAMES}
        arm_x_per_step     = {arm: [] for arm in ALL_ARM_NAMES}

        cur_loader_g = post_warmup_rng['loader_g']

        def _restore_g(state):
            if state is not None and getattr(train_loader, 'generator', None) is not None:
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

            for arm in ALL_ARM_NAMES:
                _restore_g(cur_loader_g)
                loss_avg, _ = train_set_freeze_epoch(
                    arm_models[arm], arm_opts[arm], train_loader,
                    q_state=arm_q_states[arm],
                    arm_state=arm_states[arm],
                    subset_name=arm,
                    step_losses=arm_step_losses[arm],
                    x_per_step=arm_x_per_step[arm],
                )
                _capture_g()
                arm_train_loss_ep[arm].append(loss_avg)
                test_acc, test_loss = eval_test_acc(arm_models[arm], test_loader)
                arm_test_acc_ep[arm].append(test_acc)
                arm_test_loss_ep[arm].append(test_loss)
                x_tail = arm_x_per_step[arm][-steps_per_epoch:]
                print(f"  [{arm}]  train={loss_avg:.4f}  test={test_acc:.2f}%  "
                      f"x(mean)={np.mean(x_tail):.1f}")

            cur_loader_g = next_loader_g[0]

        # ── 결과 저장 ──
        init_type = 'pretrained' if USE_PRETRAINED else 'random'
        out_dir = (f"results/{EXPERIMENT_TAG}_setfreeze_{init_type}_"
                   f"{DATASET.lower()}_freeze{pct_tag}pct_seed{random_seed}")
        _ensure_dir(out_dir)

        def _per_epoch(step_list):
            return [float(np.mean(step_list[ei*steps_per_epoch:(ei+1)*steps_per_epoch]))
                    if step_list[ei*steps_per_epoch:(ei+1)*steps_per_epoch] else 0.0
                    for ei in range(phase2_epochs)]

        seed_result = {
            'random_seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'learning_rate': LEARNING_RATE,
            'freeze_target_fraction': FREEZE_TARGET_FRACTION,
            'rt_ema_beta': RT_EMA_BETA,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'steps_per_epoch': steps_per_epoch,
            'warmup_losses': warmup_losses,
            'arms': {
                arm: {
                    'train_loss_per_epoch': arm_train_loss_ep[arm],
                    'test_acc_per_epoch':   arm_test_acc_ep[arm],
                    'test_loss_per_epoch':  arm_test_loss_ep[arm],
                    'step_losses':          arm_step_losses[arm],
                    'x_per_step':           arm_x_per_step[arm],
                    'x_per_epoch':          _per_epoch(arm_x_per_step[arm]),
                }
                for arm in ALL_ARM_NAMES
            },
        }
        all_results.append(seed_result)

        # ── 플롯 ──
        print(f"\n  Saving plots -> {out_dir}/")
        plot_graph1(
            warmup_losses,
            arm_train_loss_ep, arm_test_acc_ep,
            current_warmup_epochs,
            os.path.join(out_dir, 'graph1_gg_loss_acc.png'),
            seed=random_seed,
        )
        plot_graph2(
            warmup_losses,
            arm_train_loss_ep, arm_test_acc_ep,
            current_warmup_epochs,
            os.path.join(out_dir, 'graph2_mg_loss_acc.png'),
            seed=random_seed,
        )

        # ── 요약 ──
        print(f"\n{'='*80}")
        print(f"Seed {random_seed} summary  (freeze {pct_tag}%)")
        print('-'*80)
        for arm in ALL_ARM_NAMES:
            tl = arm_train_loss_ep[arm][-1] if arm_train_loss_ep[arm] else float('nan')
            ta = arm_test_acc_ep[arm][-1]   if arm_test_acc_ep[arm]   else float('nan')
            x_mean = np.mean(arm_x_per_step[arm]) if arm_x_per_step[arm] else 0.0
            print(f"  [{arm}]  train={tl:.4f}  test={ta:.2f}%  x_mean={x_mean:.1f}")
        print('='*80)

        for arm in ALL_ARM_NAMES:
            del arm_models[arm]
        torch.cuda.empty_cache()

    # ── 전체 결과 pkl 저장 ──
    init_type = 'pretrained' if USE_PRETRAINED else 'random'
    pkl_path = (f'results/{EXPERIMENT_TAG}_setfreeze_{init_type}_'
                f'{DATASET.lower()}_freeze{pct_tag}pct_all_seeds.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump({'seeds': RANDOM_SEEDS, 'dataset': DATASET,
                     'experiment_tag': EXPERIMENT_TAG,
                     'results_per_seed': all_results}, f)

    print(f"\nResults pkl -> {pkl_path}")
    print("\n" + "="*80)
    print(f"{EXPERIMENT_TAG} complete.")
    print("="*80)
