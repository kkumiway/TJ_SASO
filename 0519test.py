"""
test26 (CIFAR10 변형): 3-way comparison — Freeze (예산) / Baseline / Anti-Freeze (top r_t)
===========================================================================================
옵티마이저: Adam(lr 고정). Phase 1 Warmup 공통 후, Phase 2 에서 세 방법 비교.

  [A] Freeze: 매 step 전체 파라미터의 FREEZE_TARGET_FRACTION 만큼(반올림) 원소를 동결
      (backup → Adam step → restore). 후보 선정:
      (1) SKIP_BN_FREEZE=True 이면 우선 **비-BN** 에서 r_t=|g|/|m| 가 **양수(+∞ 포함)**
          인 원소만 모아 **r_t 오름차순**으로 채움.
      (2) 부족하면 같은 step에서 **비-BN & r_t==0**.
      (3) 그래도 부족하면 **BN** 원소를 r_t 오름차순으로 채움.
      SKIP_BN_FREEZE=False 이면 (1)(2)에서 BN·비-BN을 구분하지 않음.

  [B] Baseline: 일반 Adam, 동결 없음.

  [C] Anti-Freeze: 비-BN 풀에서 r_t 상위 k = round(ANTI_FREEZE_TOP_RT_FRACTION × N) 만
      backup → step → restore (grad None·|g|≤eps → +∞).

  FREEZE_TARGET_FRACTIONS: Phase 2 를 각 fraction 에 대해 반복 (동일 warmup 스냅샷).

Phase 2 순서: [Freeze ep N] → [Anti-Freeze ep N] → [Baseline ep N] → 반복.
동일 epoch 안에서는 같은 batch 순서(loader_g 복원). 다음 epoch 커서는 [A] 한 번 소모 후 상태 사용.

저장 경로·warmup ckpt 는 EXPERIMENT_TAG 로 분리.
"""

import os

# ========================================
# GPU 설정 - 사용할 GPU ID 리스트
# ========================================
GPU_IDS = [0,1,2,3]  # 예: [0], [1], [2,3], [0,1,2,3]
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(g) for g in GPU_IDS)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONHASHSEED'] = '82'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.models as models
import numpy as np
import copy
import pickle
import random
from collections import defaultdict

# Toronto.edu 서버가 자주 503을 반환해서 PyTorch 공식 AWS 미러로 교체
datasets.CIFAR10.url = "https://ossci-datasets.s3.amazonaws.com/cifar-10-python.tar.gz"
datasets.CIFAR100.url = "https://ossci-datasets.s3.amazonaws.com/cifar-100-python.tar.gz"

# ========================================
# Random Seed 고정 (재현성을 위해)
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

# GPU Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import multiprocessing as _mp
if _mp.current_process().name == 'MainProcess':
    print(f'Using device: {device}')
    print(f'GPU IDs: {GPU_IDS}')

# Directory Creation
os.makedirs('results', exist_ok=True)

# ========================================
# Configuration - 사용자 수정 가능
# ========================================
DATASET = 'CIFAR10'  # 'CIFAR10' or 'CIFAR100'
WARMUP_EPOCHS = 5       # AUTO_WARMUP=False일 때 사용되는 고정 warmup 에폭 수

# ========================================
# 자동 Warmup 종료 설정 (Loss EMA 기반)
# ========================================
AUTO_WARMUP = True
WARMUP_LOSS_EMA_BETA = 0.9    # β_L: Loss EMA 평활 계수
WARMUP_RATE_EMA_BETA = 0.9    # β_r: 변화율 EMA 평활 계수
WARMUP_RATE_EMA_INIT = 0.1    # r_ema 초기값
WARMUP_RATE_THRESHOLD = 0.065  # Warmup(Phase 1)용 τ
MAX_TOTAL_EPOCHS = 70    # 전체 에폭 상한 (Warmup + Phase 2 합산)
MAX_WARMUP_EPOCHS = 50   # Warmup 최대 에폭
MIN_WARMUP_EPOCHS = 2    # Warmup 최소 에폭 (r(t) 계산에 최소 2에폭 필요)

# Adam 학습률 (학습 전 구간 고정, step LR 없음)
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MOMENTUM_BETA = 0.3       # warmup용 보조 momentum 계수 (사용 안 됨 / 호환성 유지)

BATCH_SIZE = 256
LOSS_FUNCTION = 'CE'  # Cross Entropy

# Pretrained 모델 사용 여부
USE_PRETRAINED = False  # True: ImageNet pretrained, False: 랜덤 초기화

# Random Seed 리스트
RANDOM_SEEDS = [82]

# ========================================
# Warmup 체크포인트 저장 / 스킵
# ========================================
# 실험 반복 시 Phase 1 (warmup) 이 매번 동일하게 진행되어 시간이 낭비되는 문제 해결.
#   WARMUP_SAVE  = True 면 warmup 종료 직후 model / optimizer / RNG / loader_g 상태와
#                  warmup 히스토리(loss/acc) 등을 .pt 로 저장.
#   WARMUP_SKIP  = True 면 Phase 1 자체를 건너뛰고 저장된 .pt 를 로드해 Phase 2 부터 시작.
#                  파일이 없으면 안전하게 새로 warmup 을 돌리고, WARMUP_SAVE=True 면 저장.
# 체크포인트 경로는 (dataset, seed, pretrained 여부) 별로 분리되므로
# 동일 조건에서만 재사용됨.
WARMUP_SAVE = True
WARMUP_SKIP = False
EXPERIMENT_TAG = 'test26_cifar10'
WARMUP_CKPT_DIR = f'results/warmup_ckpts_{EXPERIMENT_TAG}'
# WARMUP_SKIP 시: 아래 폴더·파일명 태그 순으로 기존 .pt 탐색 (test24 태그로 저장된 파일도 동일 폴더에서 허용)
WARMUP_CKPT_SEARCH_DIRS = [
    WARMUP_CKPT_DIR,
]
WARMUP_CKPT_FILENAME_TAGS = ('test26_cifar10', 'test24_cifar10')
WARMUP_META_EXPERIMENT_TAGS_OK = frozenset({'test26_cifar10', 'test24_cifar10'})

# [C] Anti-Freeze: BN 제외 풀에서 r_t = |g|/|m|, grad None·|g|≤eps → +∞ 후 상위 k만 복원
ANTI_FREEZE_TOP_RT_FRACTION = 0.6   # k = round(fraction * N_non_bn)
ANTI_FREEZE_EXCLUDE_BN = True
# grad 가 있을 때 |g| 이 값 이하이면 r_t = +∞ (상위 후보; 0 이면 정확히 0 그래드만)
ANTI_RT_GRAD_ABS_EPS = 0.0

# [A] 예산형 동결: 전체 numel 대비 FREEZE_TARGET_FRACTION (아래 리스트 각각 실행)
SKIP_BN_FREEZE = True
FREEZE_TARGET_FRACTIONS = [0.2]


# ========================================
# Model Definition - ResNet-18 for CIFAR
# ========================================
class BasicBlock(nn.Module):
    """ResNet Basic Block - 논문 표준 구조"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, self.expansion * out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """표준 ResNet 모델 - CIFAR용 ResNet-18"""
    def __init__(self, num_classes=10, input_channels=3, num_blocks=[2, 2, 2, 2]):
        super(ResNet, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(BasicBlock, 64, num_blocks[0], stride=1)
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
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def get_model_config(dataset):
    """데이터셋에 맞는 모델 설정 반환"""
    configs = {
        'CIFAR10': {'num_classes': 10, 'input_channels': 3},
        'CIFAR100': {'num_classes': 100, 'input_channels': 3},
    }
    if dataset not in configs:
        raise ValueError(f"Unknown dataset: {dataset}. Use 'CIFAR10' or 'CIFAR100'.")
    return configs[dataset]


def load_pretrained_resnet18(num_classes=10):
    """ImageNet pretrained ResNet-18을 CIFAR용으로 수정"""
    print(f"  Loading ImageNet pretrained ResNet-18...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, num_classes)
    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    nn.init.kaiming_normal_(model.fc.weight, mode='fan_out', nonlinearity='relu')
    nn.init.constant_(model.fc.bias, 0)
    print(f"  Pretrained model loaded and modified for CIFAR (num_classes={num_classes})")
    return model


# ========================================
# Dataset Loading
# ========================================
def _seed_worker(worker_id):
    """DataLoader worker별 시드 고정 (재현성 보장)"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_dataset(dataset_name, batch_size=128, seed=82):
    """CIFAR10/CIFAR100 데이터셋 로드 함수 (재현성 보장 포함)"""
    if dataset_name == 'CIFAR10':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        train_dataset = datasets.CIFAR10(root='../data', train=True, download=True, transform=train_transform)

    elif dataset_name == 'CIFAR100':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        train_dataset = datasets.CIFAR100(root='../data', train=True, download=True, transform=train_transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'CIFAR10' or 'CIFAR100'.")

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True,
                              worker_init_fn=_seed_worker, generator=g)

    print(f"{dataset_name} dataset loaded: Train={len(train_dataset)} (test set unused)")
    return train_loader


# ========================================
# Loss
# ========================================
def compute_loss(model, x, y):
    """Cross Entropy Loss 계산"""
    output = model(x)
    return F.cross_entropy(output, y)


# ========================================
# Training Functions
# ========================================
def train_warmup_epoch(model, optimizer, train_loader, epoch,
                       momentum_dict=None, prev_momentum_dict=None):
    """Warmup epoch 학습 (동결 없음) + momentum 수집"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    if momentum_dict is None:
        momentum_dict = {}
    if prev_momentum_dict is None:
        prev_momentum_dict = {}

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        for param_name, param in model.named_parameters():
            if param.grad is not None:
                g = param.grad.detach()
                if param_name in momentum_dict:
                    prev_momentum_dict[param_name] = momentum_dict[param_name].clone()
                    momentum_dict[param_name] = MOMENTUM_BETA * momentum_dict[param_name] + g
                else:
                    momentum_dict[param_name] = g.clone()
                    prev_momentum_dict[param_name] = g.clone()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        with torch.no_grad():
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    train_acc = 100. * correct / total if total > 0 else 0.0
    return running_loss / len(train_loader), train_acc, momentum_dict, prev_momentum_dict


def train_plain_epoch(model, optimizer, train_loader, epoch, step_losses=None):
    """Plain Adam 학습 - freeze 없음, 추적 없음. Baseline (No-freeze) 비교군용."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step_losses is not None:
            step_losses.append(loss.item())
        running_loss += loss.item()

        with torch.no_grad():
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    train_acc = 100. * correct / total if total > 0 else 0.0
    return running_loss / len(train_loader), train_acc


def warmup_ckpt_path(ckpt_dir, dataset, seed, use_pretrained, tag=None):
    """Warmup 체크포인트 경로 (dataset/seed/pretrained 별로 분리)."""
    os.makedirs(ckpt_dir, exist_ok=True)
    init_type = 'pretrained' if use_pretrained else 'random'
    t = EXPERIMENT_TAG if tag is None else tag
    return os.path.join(
        ckpt_dir,
        f'warmup_{dataset.lower()}_{init_type}_seed{seed}_{t}.pt'
    )


def find_existing_warmup_ckpt(dataset, seed, use_pretrained):
    """저장된 warmup.pt 탐색: warmup_ckpts_test26_cifar10 등에서 파일명 태그 순."""
    init_type = 'pretrained' if use_pretrained else 'random'
    base_fn_tpl = 'warmup_{}_{}_seed{}_{}.pt'
    for d in WARMUP_CKPT_SEARCH_DIRS:
        os.makedirs(d, exist_ok=True)
        for tag in WARMUP_CKPT_FILENAME_TAGS:
            fn = base_fn_tpl.format(
                dataset.lower(), init_type, seed, tag)
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return p
    return None


def save_warmup_checkpoint(path, *, model, optimizer, train_loader,
                            actual_warmup_epochs,
                            warmup_losses,
                            L_ema, r_ema,
                            seed, dataset, use_pretrained,
                            anti_freeze_top_rt_fraction,
                            anti_freeze_exclude_bn,
                            anti_rt_grad_abs_eps):
    """Warmup 종료 직후 model/optimizer/RNG/loader_g + 히스토리를 .pt 로 저장.

    이 체크포인트로부터 Phase 2 (Baseline / Freeze / Anti-Freeze) 가 정확히
    동일한 batch 순서로 출발할 수 있도록 모든 RNG state 를 함께 보존한다.
    """
    ckpt = {
        # 학습 가중치 & 옵티마이저 상태
        'model_state': copy.deepcopy(model.state_dict()),
        'optimizer_state': copy.deepcopy(optimizer.state_dict()),
        # warmup 종료 시점 RNG state (Phase 2 가 동일 batch 순서로 출발하려면 필수)
        'rng_torch': torch.get_rng_state(),
        'rng_torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'rng_numpy': np.random.get_state(),
        'rng_python': random.getstate(),
        'rng_loader_g': (
            train_loader.generator.get_state()
            if getattr(train_loader, 'generator', None) is not None else None
        ),
        # warmup 히스토리 (시각화/리포트용)
        'actual_warmup_epochs': int(actual_warmup_epochs),
        'warmup_losses': list(warmup_losses),
        'L_ema': float(L_ema) if L_ema is not None else None,
        'r_ema': float(r_ema) if r_ema is not None else None,
        # 호환성 메타 (체크포인트가 의도한 조건에서만 재사용되도록)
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
            'anti_freeze_top_rt_fraction': float(anti_freeze_top_rt_fraction),
            'anti_freeze_exclude_bn': bool(anti_freeze_exclude_bn),
            'anti_rt_grad_abs_eps': float(anti_rt_grad_abs_eps),
            'freeze_target_fractions': list(FREEZE_TARGET_FRACTIONS),
            'skip_bn_freeze': bool(SKIP_BN_FREEZE),
        },
    }
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(ckpt, path)
    print(f"  [WARMUP-SAVE] checkpoint saved → {path} "
          f"(warmup_epochs={actual_warmup_epochs})")


def load_warmup_checkpoint(path, *, expected_seed, expected_dataset,
                            expected_use_pretrained):
    """Warmup 체크포인트 로드. (seed/dataset/pretrained 메타 검증 포함)

    Returns:
      ckpt dict (위 save_warmup_checkpoint 와 동일 구조).
      메타가 불일치하면 RuntimeError.
    """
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
            f"expected={expected_use_pretrained})"
        )
    et = meta.get('experiment_tag')
    if et is not None and str(et) not in WARMUP_META_EXPERIMENT_TAGS_OK:
        ok = ', '.join(sorted(WARMUP_META_EXPERIMENT_TAGS_OK))
        mismatches.append(f"experiment_tag (ckpt={et}, allowed: {ok})")
    if mismatches:
        raise RuntimeError(
            "Warmup checkpoint meta mismatch:\n  - " + "\n  - ".join(mismatches)
            + f"\n(path={path})"
        )
    return ckpt


def restore_from_warmup_ckpt(ckpt, *, model, optimizer, train_loader):
    """Warmup 체크포인트를 model/optimizer/RNG/loader_g 에 적용."""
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
# Phase 2 [A]: 전체 numel 예산 + r_t 낮은 순 (부족 시 r_t=0·BN)
# ── GPU 텐서 + topk 기반 (파이썬 sort/set 제거 버전)
# ========================================
# 티어 라벨 (정렬 키에 더해서 우선순위 강제):
#   tier1 = 비-BN ∧ r_t>0(+∞ 포함) → 가산 0
#   tier2 = 비-BN ∧ r_t==0/NaN     → 가산 1e30
#   tier3 = BN                     → 가산 2e30 (SKIP_BN_FREEZE=True 일 때만 따로)
# +∞ 는 1e30/2e30 더해도 +∞ 라 라벨이 안 먹히므로, 키 계산 시 R_INF_REPLACE(=1e29)로 치환.
_R_TIER_OFFSET = 1.0e30
_R_INF_REPLACE = 1.0e29


def _flatten_param_info(model, optimizer):
    """모델 파라미터를 글로벌 1D 벡터(`r_t`, `is_bn`)와 레이어 메타로 평탄화.

    Returns:
      r_flat:  (N,) float32, GPU 위 (모델 device 따라감). grad None → +∞.
      is_bn:   (N,) bool,    GPU.
      offsets: (L+1,) int64 CPU, 레이어 시작 누적 인덱스.
      param_list: [(pname, p)] 순서 (offsets 와 동일 순서).
    """
    r_chunks = []
    bn_chunks = []
    offsets = [0]
    param_list = []
    target_device = next(model.parameters()).device

    for pname, p in model.named_parameters():
        n = p.numel()
        param_list.append((pname, p))
        is_bn_flag = ('bn' in pname.lower())

        if p.grad is None:
            r = torch.full((n,), float('inf'),
                           dtype=torch.float32, device=target_device)
        else:
            g = p.grad
            state = optimizer.state.get(p, {})
            exp_avg = state.get('exp_avg')
            m_prev = exp_avg if exp_avg is not None else g.detach()
            r = (g.abs() / m_prev.abs().clamp(min=1e-30)).detach().to(
                torch.float32).view(-1)

        r_chunks.append(r)
        bn_chunks.append(torch.full(
            (n,), is_bn_flag, dtype=torch.bool, device=target_device))
        offsets.append(offsets[-1] + n)

    r_flat = torch.cat(r_chunks, dim=0)
    is_bn = torch.cat(bn_chunks, dim=0)
    offsets_cpu = torch.tensor(offsets, dtype=torch.int64, device='cpu')
    return r_flat, is_bn, offsets_cpu, param_list


def build_freeze_masks_budget(model, optimizer, target_fraction, skip_bn_first):
    """전체 numel 의 round(fraction×N) 만큼 동결 마스크 (GPU topk).

    skip_bn_first=True : tier1 = 비-BN ∧ r>0(+∞) → tier2 = 비-BN ∧ r=0 → tier3 = BN
                        (BN 안에서도 r 오름차순)
    skip_bn_first=False: tier1 = (BN/비-BN 무관) r>0(+∞) → tier2 = r=0 (BN 가산 없음)

    Returns:
      per_layer_idx: list[Tensor]  레이어별로 동결할 로컬 인덱스(GPU, int64)
      K, total_numel, nz_nonbn_pos
    """
    r_flat, is_bn, offsets_cpu, param_list = _flatten_param_info(model, optimizer)
    N = int(r_flat.numel())
    K = max(0, min(N, int(round(float(target_fraction) * N))))

    # 분모용: 비-BN ∧ (r>0 또는 +∞)
    is_inf = torch.isposinf(r_flat)
    is_pos = (r_flat > 0) | is_inf
    nz_nonbn_pos = int(((~is_bn) & is_pos).sum().item())

    if K == 0:
        empty_lists = [torch.empty(0, dtype=torch.int64, device=r_flat.device)
                       for _ in param_list]
        return empty_lists, K, N, nz_nonbn_pos

    # r_t 의 +∞ → 큰 유한값으로 치환 (라벨 가산이 먹히도록).
    r_key = torch.where(
        is_inf,
        torch.full_like(r_flat, _R_INF_REPLACE),
        r_flat,
    )
    # NaN/음수도 안전하게: NaN → 0 으로 (티어2 로 분류되도록 zero_like 와 함께 처리)
    r_key = torch.nan_to_num(r_key, nan=0.0, posinf=_R_INF_REPLACE, neginf=0.0)

    # zero/NaN 후보 마스크 (티어2)
    is_zero_like = (r_flat == 0) | torch.isnan(r_flat)

    # 정렬 키 = r_key + 티어 가산
    key = r_key.clone()
    if skip_bn_first:
        # 비-BN r=0 → +1e30, BN → +2e30
        key = key + (
            (is_zero_like & (~is_bn)).to(key.dtype) * _R_TIER_OFFSET
            + is_bn.to(key.dtype) * (2.0 * _R_TIER_OFFSET)
        )
    else:
        # r=0 (BN 포함) → +1e30, BN 자체 가산 없음
        key = key + is_zero_like.to(key.dtype) * _R_TIER_OFFSET

    # 글로벌 하위 K개 인덱스 (key 가 가장 작은 K 개)
    _, idx_global = torch.topk(key, K, largest=False, sorted=False)

    # 글로벌 → 레이어/로컬 인덱스 (텐서 연산)
    offsets_dev = offsets_cpu.to(idx_global.device)
    layer_id = torch.bucketize(idx_global, offsets_dev[1:-1], right=True)
    local_idx = idx_global - offsets_dev[layer_id]

    # 레이어별 로컬 인덱스 모으기 (레이어 수 만큼만 파이썬 루프)
    per_layer_idx = []
    for li in range(len(param_list)):
        sel = (layer_id == li)
        per_layer_idx.append(local_idx[sel])
    return per_layer_idx, K, N, nz_nonbn_pos


def train_freeze_budget_epoch(
    model_fr, optimizer_fr,
    train_loader, epoch,
    freeze_target_fraction=None,
    skip_bn_freeze=None,
    step_losses_fr=None,
    freeze_ratio_step=None,
    nz_freeze_ratio_step=None,
):
    """[A] 예산형 동결: backup/step/restore. tau/분위 없음. (GPU topk 빠른 버전)"""
    if freeze_target_fraction is None:
        raise ValueError('freeze_target_fraction is required')
    if skip_bn_freeze is None:
        skip_bn_freeze = SKIP_BN_FREEZE

    model_fr.train()
    fr_run = 0.0
    fr_correct = 0
    fr_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_fr.zero_grad()
        loss_fr = compute_loss(model_fr, inputs, targets)
        loss_fr.backward()

        per_layer_idx, K, total_fr, nz_fr = build_freeze_masks_budget(
            model_fr, optimizer_fr, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze)

        # backup: 동결 위치 값만 보존 (인덱스 텐서)
        saved_fr = []
        fr_frozen = 0
        for (pname, p), idx_local in zip(model_fr.named_parameters(), per_layer_idx):
            n = int(idx_local.numel())
            fr_frozen += n
            if n > 0:
                idx_dev = idx_local.to(p.device, non_blocking=True)
                saved_vals = p.data.view(-1)[idx_dev].clone()
                saved_fr.append((p, idx_dev, saved_vals))

        if freeze_ratio_step is not None:
            freeze_ratio_step.append(
                fr_frozen / total_fr * 100 if total_fr > 0 else 0.0)
        if nz_freeze_ratio_step is not None:
            nz_freeze_ratio_step.append(
                fr_frozen / nz_fr * 100 if nz_fr > 0 else 0.0)

        torch.nn.utils.clip_grad_norm_(model_fr.parameters(), max_norm=1.0)
        optimizer_fr.step()
        with torch.no_grad():
            for p, idx_dev, saved_vals in saved_fr:
                p.data.view(-1)[idx_dev] = saved_vals

        if step_losses_fr is not None:
            step_losses_fr.append(loss_fr.item())
        fr_run += loss_fr.item()

        with torch.no_grad():
            o = model_fr(inputs)
            _, pr = o.max(1)
            fr_correct += pr.eq(targets).sum().item()
            fr_total += targets.size(0)

    n_batches = len(train_loader)
    fr_acc = 100. * fr_correct / fr_total if fr_total > 0 else 0.0
    return fr_run / n_batches, fr_acc


# ========================================
# Phase 2 [C]: r_t 상위 Anti-Freeze (grad None / |g|≈0 → +∞, BN 제외 가능)
# ========================================
def count_anti_pool_numel(model, exclude_bn=True):
    """비-BN(옵션) 풀 원소 수 N."""
    n = 0
    for pname, p in model.named_parameters():
        if exclude_bn and 'bn' in pname.lower():
            continue
        n += p.numel()
    return n


def train_anti_rt_top_epoch(
    model_cr, optimizer_cr,
    train_loader, epoch,
    top_rt_fraction,
    exclude_bn,
    pool_numel,
    grad_abs_eps,
    step_losses_cr=None,
    cr_freeze_ratio_step=None,
    cr_rt_cutoff_step=None,
):
    """매 step: 비-BN 풀에서 r_t = |g|/|m| (grad 없음·|g|≈0 → +∞) 상위 k개 backup→step→restore."""
    model_cr.train()
    cr_run = 0.0
    cr_correct = 0
    cr_total = 0
    k_tar = max(0, min(pool_numel, int(round(float(top_rt_fraction) * pool_numel))))

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_cr.zero_grad()
        loss_cr = compute_loss(model_cr, inputs, targets)
        loss_cr.backward()

        pieces = []
        param_refs = []
        for pname, p in model_cr.named_parameters():
            if exclude_bn and 'bn' in pname.lower():
                continue
            param_refs.append((pname, p, p.numel()))
            if p.grad is None:
                r_cpu = torch.full(
                    (p.numel(),), float('inf'), dtype=torch.float32, device='cpu')
            else:
                g = p.grad
                st = optimizer_cr.state.get(p, {})
                exp_avg = st.get('exp_avg')
                m_prev = exp_avg if exp_avg is not None else g.detach().clone()
                r_t = g.abs() / m_prev.abs().clamp(min=1e-30)
                eps = max(0.0, float(grad_abs_eps))
                r_t = r_t.masked_fill(g.detach().abs() <= eps, float('inf'))
                r_cpu = r_t.detach().float().cpu().view(-1)
            pieces.append(r_cpu)

        saved_cr = {}
        if pool_numel > 0 and k_tar > 0 and pieces:
            r_all = torch.cat(pieces)
            _, top_idx = torch.topk(r_all, k_tar, largest=True, sorted=False)
            cand_flat = torch.zeros(pool_numel, dtype=torch.bool)
            cand_flat[top_idx] = True
            if cr_rt_cutoff_step is not None:
                cr_rt_cutoff_step.append(float(r_all[top_idx].min().item()))
            offset = 0
            for pname, p, nel in param_refs:
                sel = cand_flat[offset:offset + nel].view(p.shape).to(p.device)
                offset += nel
                if sel.any():
                    saved_cr[pname] = (p, p.data.clone(), sel)
        else:
            if cr_rt_cutoff_step is not None:
                cr_rt_cutoff_step.append(float('nan'))

        torch.nn.utils.clip_grad_norm_(model_cr.parameters(), max_norm=1.0)
        optimizer_cr.step()
        with torch.no_grad():
            for pname, (p, saved, fm) in saved_cr.items():
                p.data[fm] = saved[fm]

        if step_losses_cr is not None:
            step_losses_cr.append(loss_cr.item())
        if cr_freeze_ratio_step is not None:
            cr_freeze_ratio_step.append(
                k_tar / pool_numel * 100 if pool_numel > 0 else 0.0)

        cr_run += loss_cr.item()
        with torch.no_grad():
            o = model_cr(inputs)
            _, pr = o.max(1)
            cr_correct += pr.eq(targets).sum().item()
            cr_total += targets.size(0)

    n = len(train_loader)
    cr_acc = 100. * cr_correct / cr_total if cr_total > 0 else 0.0
    return cr_run / n, cr_acc


# ========================================
# Plotting helpers
# ========================================
def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def plot_compare_loss_curves(warmup_losses, freeze_losses, baseline_losses, anti_losses,
                             out_path, freeze_target_fraction=None, anti_top_rt_fraction=None,
                             anti_exclude_bn=None):
    """Freeze (예산) / Baseline / Anti-Freeze (top r_t) — train loss 비교"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_w = len(warmup_losses)
    n_p = max(len(freeze_losses), len(baseline_losses), len(anti_losses))
    if n_w + n_p == 0:
        return
    epochs_all = np.arange(1, n_w + n_p + 1)

    def _concat(w, p): return list(w) + list(p)
    fr_loss = _concat(warmup_losses, freeze_losses)
    bl_loss = _concat(warmup_losses, baseline_losses)
    cr_loss = _concat(warmup_losses, anti_losses)

    ft = freeze_target_fraction if freeze_target_fraction is not None else FREEZE_TARGET_FRACTIONS[0]
    f = anti_top_rt_fraction if anti_top_rt_fraction is not None else ANTI_FREEZE_TOP_RT_FRACTION
    exbn = ANTI_FREEZE_EXCLUDE_BN if anti_exclude_bn is None else anti_exclude_bn
    freeze_label = f'Freeze ({ft*100:.0f}% of weights, low-r_t priority)'
    cr_label = (
        f'Anti-Freeze (top-{f*100:.0f}% r_t non-BN, restore)'
        if exbn else
        f'Anti-Freeze (top-{f*100:.0f}% r_t all, restore)'
    )

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    ax.plot(epochs_all[:len(bl_loss)], bl_loss, color='#1f77b4', label='Baseline', linewidth=1.8)
    ax.plot(epochs_all[:len(fr_loss)], fr_loss, color='#d62728', label=freeze_label,
            linewidth=1.8, linestyle='--')
    ax.plot(epochs_all[:len(cr_loss)], cr_loss, color='#2ca02c', label=cr_label,
            linewidth=1.8, linestyle='-.')
    if n_w > 0:
        ax.axvline(n_w, color='gray', linestyle=':', alpha=0.6, label=f'Warmup end (ep{n_w})')
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Train Loss')
    ax.set_title(f'Train Loss (test26_cifar10: 3-way, CIFAR10)')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)
    fl = fr_loss[-1] if fr_loss else float('nan')
    bl = bl_loss[-1] if bl_loss else float('nan')
    cl = cr_loss[-1] if cr_loss else float('nan')
    fig.suptitle(
        f'Same warmup checkpoint, Adam lr fixed | Last: F {fl:.4f}  B {bl:.4f}  Anti {cl:.4f}'
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ========================================
# Main Training (Warmup + Phase 2: Freeze / Anti-Freeze / Baseline)
# ========================================
if __name__ == '__main__':
    print("="*80)
    print(f"test26_cifar10 ({EXPERIMENT_TAG}): 3-way — Freeze(예산) / Baseline / Anti-Freeze(top r_t)")
    print(f"  Dataset={DATASET}, Adam(lr={LEARNING_RATE})")
    print(f"  [A] Freeze: K=round(f×N_total) per step; low r_t first (non-BN r_t>0 → r_t=0 → BN)")
    print(f"      fractions: {[int(round(x*100)) for x in FREEZE_TARGET_FRACTIONS]}%  |  SKIP_BN_FREEZE={SKIP_BN_FREEZE}")
    print(f"  [C] Anti: non-BN r_t 상위 {ANTI_FREEZE_TOP_RT_FRACTION*100:.0f}% 복원 | eps={ANTI_RT_GRAD_ABS_EPS}")
    print("="*80)
    print(f"Random Seeds: {RANDOM_SEEDS}")
    print(f"Learning Rate: {LEARNING_RATE} (전 구간 고정)")
    print(f"[A] Freeze       : 전체 numel 예산, 작은 r_t 우선, 부족 시 0·BN")
    print(f"[B] Baseline     : 일반 Adam")
    print(f"[C] Anti-Freeze  : 비-BN 풀 r_t 상위 k, backup/step/restore")
    if AUTO_WARMUP:
        print(f"Warmup: AUTO EMA (β_L={WARMUP_LOSS_EMA_BETA}, β_r={WARMUP_RATE_EMA_BETA}, τ={WARMUP_RATE_THRESHOLD}, max={MAX_WARMUP_EPOCHS})")
    else:
        print(f"Warmup Epochs: {WARMUP_EPOCHS} (고정)")
    print(f"Warmup checkpoint: save={WARMUP_SAVE}, skip={WARMUP_SKIP}, dir={WARMUP_CKPT_DIR}")
    print(f"Max Total Epochs: {MAX_TOTAL_EPOCHS}")
    print(f"Use Pretrained: {USE_PRETRAINED}")
    print("="*80)

    results_by_fraction = {f: [] for f in FREEZE_TARGET_FRACTIONS}

    for seed_idx, random_seed in enumerate(RANDOM_SEEDS):
        print("\n" + "="*80)
        print(f"Random Seed {seed_idx+1}/{len(RANDOM_SEEDS)}: {random_seed}")
        print("="*80)

        os.environ['PYTHONHASHSEED'] = str(random_seed)
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

        train_loader = load_dataset(DATASET, batch_size=BATCH_SIZE, seed=random_seed)
        model_config = get_model_config(DATASET)

        print(f"\nModel Configuration for {DATASET}:")
        print(f"  Number of classes: {model_config['num_classes']}")
        print(f"  Use Pretrained: {USE_PRETRAINED}")

        # ========================================
        # Model / Optimizer 초기화 (warmup 시도 또는 ckpt 로드용 컨테이너)
        # ========================================
        if USE_PRETRAINED:
            model = load_pretrained_resnet18(num_classes=model_config['num_classes']).to(device)
            print(f"\n  Model: ResNet-18 (ImageNet Pretrained)")
        else:
            model = ResNet(
                num_classes=model_config['num_classes'],
                input_channels=model_config['input_channels'],
                num_blocks=[2, 2, 2, 2]
            ).to(device)
            print(f"\n  Model: ResNet-18 (Random Init)")

        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {total_params:,}")

        # ========================================
        # Phase 1: Warmup (또는 ckpt 로드)
        # ========================================
        ckpt_save_path = warmup_ckpt_path(WARMUP_CKPT_DIR, DATASET, random_seed, USE_PRETRAINED)
        ckpt_load_path = find_existing_warmup_ckpt(DATASET, random_seed, USE_PRETRAINED)

        warmup_losses = []
        actual_warmup_epochs = WARMUP_EPOCHS
        L_ema = None
        r_ema = WARMUP_RATE_EMA_INIT
        loaded_from_ckpt = False

        if WARMUP_SKIP and ckpt_load_path is not None:
            print(f"\nPhase 1: SKIPPED - loading warmup checkpoint")
            print(f"  ckpt = {ckpt_load_path}")
            ckpt = load_warmup_checkpoint(
                ckpt_load_path,
                expected_seed=random_seed,
                expected_dataset=DATASET,
                expected_use_pretrained=USE_PRETRAINED,
            )
            restore_from_warmup_ckpt(
                ckpt, model=model, optimizer=optimizer, train_loader=train_loader
            )
            warmup_losses = list(ckpt.get('warmup_losses', []))
            actual_warmup_epochs = int(ckpt.get('actual_warmup_epochs', len(warmup_losses)))
            L_ema = ckpt.get('L_ema')
            r_ema = ckpt.get('r_ema') if ckpt.get('r_ema') is not None else WARMUP_RATE_EMA_INIT
            loaded_from_ckpt = True
            print(f"  loaded warmup_epochs={actual_warmup_epochs}, "
                  f"last train_loss="
                  f"{warmup_losses[-1] if warmup_losses else float('nan'):.4f}")
        else:
            if WARMUP_SKIP and ckpt_load_path is None:
                print(f"\n  [WARMUP-SKIP] no file in search dirs {WARMUP_CKPT_SEARCH_DIRS} "
                      f"(tried filename tags: {', '.join(WARMUP_CKPT_FILENAME_TAGS)})")
                print(f"  → falling back to running Phase 1 from scratch.")
            if AUTO_WARMUP:
                print(f"\nPhase 1: Warm-up Training (AUTO EMA, max {MAX_WARMUP_EPOCHS} epochs)")
                print(f"  종료 조건: r_ema(t) < τ={WARMUP_RATE_THRESHOLD}")
            else:
                print(f"\nPhase 1: Warm-up Training ({WARMUP_EPOCHS} epochs, 고정)")

            warmup_momentum_dict = {}
            warmup_prev_momentum_dict = {}
            warmup_limit = MAX_WARMUP_EPOCHS if AUTO_WARMUP else WARMUP_EPOCHS

            for epoch in range(warmup_limit):
                print(f"\n[*] Epoch {epoch+1}/{warmup_limit} [WARM-UP]")
                loss, _, warmup_momentum_dict, warmup_prev_momentum_dict = train_warmup_epoch(
                    model, optimizer, train_loader, epoch,
                    momentum_dict=warmup_momentum_dict, prev_momentum_dict=warmup_prev_momentum_dict
                )
                warmup_losses.append(loss)
                print(f"  Loss: {loss:.4f}")

                if AUTO_WARMUP:
                    if L_ema is None:
                        L_ema = loss
                        print(f"  L_ema={L_ema:.6f} (초기화)")
                    else:
                        L_ema_prev = L_ema
                        L_ema = WARMUP_LOSS_EMA_BETA * L_ema + (1 - WARMUP_LOSS_EMA_BETA) * loss
                        r_t_warm = (L_ema_prev - L_ema) / L_ema_prev if L_ema_prev != 0 else 0.0
                        r_ema = WARMUP_RATE_EMA_BETA * r_ema + (1 - WARMUP_RATE_EMA_BETA) * r_t_warm
                        print(f"  L_ema={L_ema:.6f} | r(t)={r_t_warm:.6f} | r_ema={r_ema:.6f} (τ={WARMUP_RATE_THRESHOLD})")
                        if r_ema < WARMUP_RATE_THRESHOLD and (epoch + 1) >= MIN_WARMUP_EPOCHS:
                            actual_warmup_epochs = epoch + 1
                            print(f"\n  [AUTO] r_ema={r_ema:.6f} < τ={WARMUP_RATE_THRESHOLD} → Warmup 종료 (epoch {actual_warmup_epochs})")
                            break
            else:
                if AUTO_WARMUP:
                    actual_warmup_epochs = warmup_limit
                    print(f"\n  [AUTO] r_ema가 τ 아래로 내려가지 않음, 최대 에폭({warmup_limit}) 도달")
                else:
                    actual_warmup_epochs = WARMUP_EPOCHS

            # WARMUP_SAVE=True 면 warmup 종료 직후 .pt 로 보존 (다음 실험에서 SKIP 가능)
            if WARMUP_SAVE:
                save_warmup_checkpoint(
                    ckpt_save_path,
                    model=model, optimizer=optimizer, train_loader=train_loader,
                    actual_warmup_epochs=actual_warmup_epochs,
                    warmup_losses=warmup_losses,
                    L_ema=L_ema, r_ema=r_ema,
                    seed=random_seed, dataset=DATASET,
                    use_pretrained=USE_PRETRAINED,
                    anti_freeze_top_rt_fraction=ANTI_FREEZE_TOP_RT_FRACTION,
                    anti_freeze_exclude_bn=ANTI_FREEZE_EXCLUDE_BN,
                    anti_rt_grad_abs_eps=ANTI_RT_GRAD_ABS_EPS,
                )

        current_warmup_epochs = actual_warmup_epochs
        print(f"\nWarm-up Complete ({current_warmup_epochs} epochs"
              f"{', from ckpt' if loaded_from_ckpt else ''})")

        # ========================================
        # Snapshot (warmup 종료 시점) - Phase 2 비교군이 동일 출발점에서 시작하도록
        # ========================================
        print("\n[SNAPSHOT] Warmup 종료 시점의 model/optimizer/RNG 상태 저장 (Phase 2 출발점)")
        warmup_model_snapshot = copy.deepcopy(model.state_dict())
        warmup_optim_snapshot = copy.deepcopy(optimizer.state_dict())
        post_warmup_rng = {
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(),
            'python': random.getstate(),
            'loader_g': (
                train_loader.generator.get_state()
                if getattr(train_loader, 'generator', None) is not None else None
            ),
        }

        # ========================================
        # Phase 2: Freeze fraction 루프 — 각 비율마다 Anti/Baseline 동일 warmup 스냅샷에서 재시작
        # ========================================
        for freeze_target_fraction in FREEZE_TARGET_FRACTIONS:
            pct_tag = int(round(freeze_target_fraction * 100))
            print("\n" + "="*80)
            print("Phase 2: Interleaved training — Freeze (budget) / Anti-Freeze / Baseline")
            print(f"  ** Freeze target = {pct_tag}% of all weights **")
            print(f"  epoch {current_warmup_epochs+1} ~ {MAX_TOTAL_EPOCHS} "
                  f"({MAX_TOTAL_EPOCHS - current_warmup_epochs} epochs each)")
            print("  실행 순서: [Freeze ep N] → [Anti-Freeze ep N] → [Baseline ep N] → 반복")
            print("="*80)

            # ── [A] Freeze
            if USE_PRETRAINED:
                model_fr = load_pretrained_resnet18(num_classes=model_config['num_classes']).to(device)
            else:
                model_fr = ResNet(
                    num_classes=model_config['num_classes'],
                    input_channels=model_config['input_channels'],
                    num_blocks=[2, 2, 2, 2]
                ).to(device)
            model_fr.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            optimizer_fr = optim.Adam(model_fr.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            optimizer_fr.load_state_dict(copy.deepcopy(warmup_optim_snapshot))

            # ── Baseline
            if USE_PRETRAINED:
                model_bl = load_pretrained_resnet18(num_classes=model_config['num_classes']).to(device)
            else:
                model_bl = ResNet(
                    num_classes=model_config['num_classes'],
                    input_channels=model_config['input_channels'],
                    num_blocks=[2, 2, 2, 2]
                ).to(device)
            model_bl.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            optimizer_bl = optim.Adam(model_bl.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            optimizer_bl.load_state_dict(copy.deepcopy(warmup_optim_snapshot))

            # ── Anti-Freeze (top r_t)
            if USE_PRETRAINED:
                model_cr = load_pretrained_resnet18(num_classes=model_config['num_classes']).to(device)
            else:
                model_cr = ResNet(
                    num_classes=model_config['num_classes'],
                    input_channels=model_config['input_channels'],
                    num_blocks=[2, 2, 2, 2]
                ).to(device)
            model_cr.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            optimizer_cr = optim.Adam(model_cr.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            optimizer_cr.load_state_dict(copy.deepcopy(warmup_optim_snapshot))

            anti_pool_numel = count_anti_pool_numel(model_cr, exclude_bn=ANTI_FREEZE_EXCLUDE_BN)
            anti_k_tar = max(0, min(anti_pool_numel, int(round(
                ANTI_FREEZE_TOP_RT_FRACTION * anti_pool_numel))))
            print(f"\n  [Anti-Freeze] 비-BN 풀 N={anti_pool_numel}, 매 step r_t 상위 k={anti_k_tar} "
                  f"({100.0 * anti_k_tar / anti_pool_numel:.2f}%)" if anti_pool_numel > 0 else
                  "\n  [Anti-Freeze] 비-BN 풀 없음")

            cur_loader_g = post_warmup_rng['loader_g']

            fr_losses, fr_losses_step = [], []
            fr_freeze_ratio_step = []
            fr_nz_freeze_ratio_step = []

            bl_losses, bl_losses_step = [], []
            cr_losses, cr_losses_step = [], []
            cr_freeze_ratio_step = []
            cr_rt_cutoff_step = []

            steps_per_epoch = len(train_loader)
            phase2_epochs = MAX_TOTAL_EPOCHS - current_warmup_epochs

            for ep_idx in range(phase2_epochs):
                global_epoch = current_warmup_epochs + ep_idx
                print(f"\n{'='*80}")
                print(f"[Phase 2] Epoch {global_epoch+1}/{MAX_TOTAL_EPOCHS}  "
                      f"(phase2 epoch {ep_idx+1}/{phase2_epochs})  |  freeze f={freeze_target_fraction}")
                print(f"{'='*80}")

                def _restore_loader_g(state):
                    if state is not None and getattr(train_loader, 'generator', None) is not None:
                        train_loader.generator.set_state(state)

                _restore_loader_g(cur_loader_g)

                print(f"\n[A] Freeze — budget {pct_tag}% of all params (lr={LEARNING_RATE})")
                fr_loss, _ = train_freeze_budget_epoch(
                    model_fr, optimizer_fr,
                    train_loader, global_epoch,
                    freeze_target_fraction=freeze_target_fraction,
                    skip_bn_freeze=SKIP_BN_FREEZE,
                    step_losses_fr=fr_losses_step,
                    freeze_ratio_step=fr_freeze_ratio_step,
                    nz_freeze_ratio_step=fr_nz_freeze_ratio_step,
                )
                next_loader_g = (train_loader.generator.get_state()
                                 if getattr(train_loader, 'generator', None) is not None else None)

                fr_losses.append(fr_loss)
                fr_tail = fr_nz_freeze_ratio_step[-steps_per_epoch:]
                avg_fr_nz = float(np.mean(fr_tail)) if fr_tail else 0.0
                fr_t_tail = fr_freeze_ratio_step[-steps_per_epoch:]
                avg_fr_tot = float(np.mean(fr_t_tail)) if fr_t_tail else 0.0
                print(f"  Loss={fr_loss:.4f}  |  동결/전체≈{avg_fr_tot:.2f}% (target≈{pct_tag}%)"
                      f"  |  동결/(비-BN r_t>0)≈{avg_fr_nz:.2f}%")

                _restore_loader_g(cur_loader_g)

                print(f"\n[C] Anti-Freeze — top r_t (lr={LEARNING_RATE})")
                cr_loss, _ = train_anti_rt_top_epoch(
                    model_cr, optimizer_cr,
                    train_loader, global_epoch,
                    ANTI_FREEZE_TOP_RT_FRACTION,
                    ANTI_FREEZE_EXCLUDE_BN,
                    anti_pool_numel,
                    ANTI_RT_GRAD_ABS_EPS,
                    step_losses_cr=cr_losses_step,
                    cr_freeze_ratio_step=cr_freeze_ratio_step,
                    cr_rt_cutoff_step=cr_rt_cutoff_step,
                )

                cr_losses.append(cr_loss)
                cr_f_tail = cr_freeze_ratio_step[-steps_per_epoch:]
                cr_tau_tail = cr_rt_cutoff_step[-steps_per_epoch:]
                avg_cr = float(np.mean(cr_f_tail)) if cr_f_tail else 0.0
                avg_tau_cr = float(np.mean(cr_tau_tail)) if cr_tau_tail else float('nan')
                print(f"  Loss={cr_loss:.4f}  |  복원 비율≈{avg_cr:.2f}% (target {ANTI_FREEZE_TOP_RT_FRACTION*100:.1f}%)"
                      f"  |  min r_t in top-k≈{avg_tau_cr:.4g}")

                _restore_loader_g(cur_loader_g)
                print(f"\n[B] Baseline  (no freeze, lr={LEARNING_RATE})")
                bl_loss, _ = train_plain_epoch(
                    model_bl, optimizer_bl, train_loader, global_epoch,
                    step_losses=bl_losses_step,
                )
                bl_losses.append(bl_loss)
                print(f"  Loss={bl_loss:.4f}")

                print(f"\n  ── Epoch {global_epoch+1} train loss ──"
                      f"  Freeze={fr_loss:.4f}  Anti={cr_loss:.4f}  Baseline={bl_loss:.4f}")

                cur_loader_g = next_loader_g

            post_warmup_epochs = phase2_epochs
            total_epochs = current_warmup_epochs + phase2_epochs

            fr_all_losses = warmup_losses + fr_losses
            bl_all_losses = warmup_losses + bl_losses
            cr_all_losses = warmup_losses + cr_losses

            baseline_last_loss = bl_all_losses[-1] if bl_all_losses else float('nan')
            fr_last_loss = fr_all_losses[-1] if fr_all_losses else float('nan')
            cr_last_loss = cr_all_losses[-1] if cr_all_losses else float('nan')
            cr_avg_total = (
                sum(cr_freeze_ratio_step) / len(cr_freeze_ratio_step)
                if cr_freeze_ratio_step else 0.0)
            fr_avg_nz_total = (
                sum(fr_nz_freeze_ratio_step) / len(fr_nz_freeze_ratio_step)
                if fr_nz_freeze_ratio_step else 0.0)
            fr_avg_tot_eq = (
                sum(fr_freeze_ratio_step) / len(fr_freeze_ratio_step)
                if fr_freeze_ratio_step else 0.0)

            print(f"\n  Phase 2 완료 (f={freeze_target_fraction}): {post_warmup_epochs} epochs")
            print(f"    [Freeze]       Last train loss={fr_last_loss:.4f}  "
                  f"Avg 동결/전체≈{fr_avg_tot_eq:.2f}%  Avg 동결%(nz)≈{fr_avg_nz_total:.2f}%")
            print(f"    [Baseline]     Last train loss={baseline_last_loss:.4f}")
            print(f"    [Anti-Freeze]  Last train loss={cr_last_loss:.4f}  "
                  f"Avg 복원비율(비-BN)≈{cr_avg_total:.2f}%")

            init_type = 'pretrained' if USE_PRETRAINED else 'random'
            out_dir = (f"results/test26_cifar10_3way_adam_{init_type}_{DATASET.lower()}_"
                       f"freeze{pct_tag}pct_seed{random_seed}")
            _ensure_dir(out_dir)
            print(f"\n  Saving compare_curves.png → {out_dir}/")

            plot_compare_loss_curves(
                warmup_losses, fr_losses, bl_losses, cr_losses,
                os.path.join(out_dir, 'compare_curves.png'),
                freeze_target_fraction=freeze_target_fraction,
                anti_top_rt_fraction=ANTI_FREEZE_TOP_RT_FRACTION,
                anti_exclude_bn=ANTI_FREEZE_EXCLUDE_BN,
            )

            def _per_epoch(step_list):
                out = []
                for ei in range(post_warmup_epochs):
                    lo = ei * steps_per_epoch
                    hi = lo + steps_per_epoch
                    chunk = step_list[lo:hi]
                    out.append(float(np.mean(chunk)) if chunk else 0.0)
                return out

            fr_freeze_ratio_per_epoch = _per_epoch(fr_freeze_ratio_step)
            cr_freeze_ratio_per_epoch = _per_epoch(cr_freeze_ratio_step)
            cr_rt_min_in_topk_per_epoch = _per_epoch(cr_rt_cutoff_step)
            fr_nz_freeze_ratio_per_epoch = _per_epoch(fr_nz_freeze_ratio_step)

            seed_result = {
                'random_seed': random_seed,
                'freeze_target_fraction': freeze_target_fraction,
                'warmup_epochs': current_warmup_epochs,
                'total_epochs': total_epochs,
                'warmup_losses': warmup_losses,
                'freeze_losses': fr_all_losses,
                'freeze_phase2_losses': fr_losses,
                'freeze_losses_step': fr_losses_step,
                'skip_bn_freeze': SKIP_BN_FREEZE,
                'fr_freeze_ratio_step': fr_freeze_ratio_step,
                'fr_freeze_ratio_per_epoch': fr_freeze_ratio_per_epoch,
                'fr_nz_freeze_ratio_step': fr_nz_freeze_ratio_step,
                'fr_nz_freeze_ratio_per_epoch': fr_nz_freeze_ratio_per_epoch,
                'baseline_losses': bl_all_losses,
                'baseline_losses_step': bl_losses_step,
                'baseline_phase2_losses': bl_losses,
                'cr_losses': cr_all_losses,
                'cr_losses_step': cr_losses_step,
                'cr_phase2_losses': cr_losses,
                'cr_freeze_ratio_step': cr_freeze_ratio_step,
                'cr_freeze_ratio_per_epoch': cr_freeze_ratio_per_epoch,
                'cr_rt_cutoff_step': cr_rt_cutoff_step,
                'cr_rt_min_in_topk_per_epoch': cr_rt_min_in_topk_per_epoch,
                'anti_freeze_top_rt_fraction': ANTI_FREEZE_TOP_RT_FRACTION,
                'anti_freeze_exclude_bn': ANTI_FREEZE_EXCLUDE_BN,
                'anti_rt_grad_abs_eps': ANTI_RT_GRAD_ABS_EPS,
                'anti_k_target': anti_k_tar,
                'anti_pool_numel': anti_pool_numel,
                'out_dir': out_dir,
            }
            results_by_fraction[freeze_target_fraction].append(seed_result)

            print(f"\n  Seed {random_seed}  f={freeze_target_fraction} Summary:")
            print(f"    [Freeze]       Last train loss: {fr_last_loss:.4f}  | Avg 동결/전체: {fr_avg_tot_eq:.2f}%  | Avg 동결%(nz): {fr_avg_nz_total:.2f}%")
            print(f"    [Baseline]     Last train loss: {baseline_last_loss:.4f}")
            print(f"    [Anti-Freeze]  Last train loss: {cr_last_loss:.4f}  | Avg 복원 비율: {cr_avg_total:.2f}%")
            print(f"    Δ (Anti − Baseline) loss: {cr_last_loss - baseline_last_loss:+.4f}")
            print(f"    Δ (Freeze − Baseline) loss: {fr_last_loss - baseline_last_loss:+.4f}")
            print(f"    Total Epochs: {total_epochs} (Warmup {current_warmup_epochs} + Phase 2 {post_warmup_epochs})")

    # ========================================
    # 전체 시드 통합 결과 저장 + 출력
    # ========================================
    init_type = 'pretrained' if USE_PRETRAINED else 'random'

    all_results = {
        'seeds': RANDOM_SEEDS,
        'dataset': DATASET,
        'experiment_tag': EXPERIMENT_TAG,
        'optimizer': 'Adam',
        'use_pretrained': USE_PRETRAINED,
        'learning_rate': LEARNING_RATE,
        'freeze_target_fractions': FREEZE_TARGET_FRACTIONS,
        'skip_bn_freeze': SKIP_BN_FREEZE,
        'anti_freeze_top_rt_fraction': ANTI_FREEZE_TOP_RT_FRACTION,
        'anti_freeze_exclude_bn': ANTI_FREEZE_EXCLUDE_BN,
        'anti_rt_grad_abs_eps': ANTI_RT_GRAD_ABS_EPS,
        'auto_warmup': AUTO_WARMUP,
        'max_total_epochs': MAX_TOTAL_EPOCHS,
        'methods': [
            'freeze_budget_low_rt_restore',
            'baseline_no_freeze',
            'anti_freeze_top_rt_restore',
        ],
        'warmup_save': WARMUP_SAVE,
        'warmup_skip': WARMUP_SKIP,
        'warmup_ckpt_dir': WARMUP_CKPT_DIR,
        'case_strategy': {
            'lr_schedule': 'fixed Adam lr (step LR 없음)',
            'freeze_bottom': (
                f'K=round(f×N_total) per step; r_t=|g|/|exp_avg|. '
                f'SKIP_BN_FREEZE={SKIP_BN_FREEZE}: 우선 비-BN에서 r_t>0(+∞) 오름차순 → '
                f'비-BN r_t≈0 → BN 오름차순. fractions={FREEZE_TARGET_FRACTIONS}.'
            ),
            'baseline': 'no freeze, plain Adam — same warmup checkpoint',
            'anti_freeze': (
                f'BN 제외={ANTI_FREEZE_EXCLUDE_BN}. r_t=|g|/|exp_avg| (grad None→전부+∞; '
                f'|g|≤{ANTI_RT_GRAD_ABS_EPS}→+∞). 매 step 상위 '
                f'{ANTI_FREEZE_TOP_RT_FRACTION*100:.1f}% 를 backup→Adam step→restore.'
            ),
        },
        'results_by_fraction': {
            str(f): results_by_fraction[f] for f in FREEZE_TARGET_FRACTIONS
        },
    }

    result_filename = (
        f'results/test26_cifar10_3way_adam_{init_type}_{DATASET.lower()}_all_seeds_multifrac.pkl'
    )
    with open(result_filename, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"\nAll seed results saved to: {result_filename}")

    print("\n" + "="*80)
    print(f"Multi-Seed × Multi-Fraction ({len(RANDOM_SEEDS)} seeds × {len(FREEZE_TARGET_FRACTIONS)} f)")
    print("="*80)
    for f_target in FREEZE_TARGET_FRACTIONS:
        msr = results_by_fraction[f_target]
        pct = int(round(f_target * 100))
        print(f"\n--- freeze target = {pct}% of all params ---")
        baseline_last = np.array([r['baseline_losses'][-1] for r in msr])
        fr_last = np.array([r['freeze_losses'][-1] for r in msr])
        cr_last = np.array([r['cr_losses'][-1] for r in msr])
        cr_ratios = np.array([
            sum(r['cr_freeze_ratio_step']) / len(r['cr_freeze_ratio_step'])
            if r['cr_freeze_ratio_step'] else 0.0
            for r in msr
        ])
        fr_nz_ratios = np.array([
            sum(r['fr_nz_freeze_ratio_step']) / len(r['fr_nz_freeze_ratio_step'])
            if r['fr_nz_freeze_ratio_step'] else 0.0
            for r in msr
        ])
        fr_tot_ratios = np.array([
            sum(r['fr_freeze_ratio_step']) / len(r['fr_freeze_ratio_step'])
            if r['fr_freeze_ratio_step'] else 0.0
            for r in msr
        ])
        for r in msr:
            fb = r['freeze_losses'][-1]
            bb = r['baseline_losses'][-1]
            cb = r['cr_losses'][-1]
            cr_str = ", ".join([f"{v:.1f}%" for v in r.get('cr_freeze_ratio_per_epoch', [])])
            nz_str = ", ".join([f"{v:.1f}%" for v in r.get('fr_nz_freeze_ratio_per_epoch', [])])
            tot_str = ", ".join([f"{v:.1f}%" for v in r.get('fr_freeze_ratio_per_epoch', [])])
            print(f"  Seed {r['random_seed']:>5d}: F={fb:.4f} | B={bb:.4f} | Anti={cb:.4f} "
                  f"| Warmup {r['warmup_epochs']}ep | Phase2 {r['total_epochs']-r['warmup_epochs']}ep")
            if tot_str:
                print(f"           Freeze /전체% per ep: [{tot_str}]")
            if nz_str:
                print(f"           Freeze /(비-BN r_t>0)% per ep: [{nz_str}]")
            if cr_str:
                print(f"           Anti 복원% per epoch (non-BN denom): [{cr_str}]")
        print("-"*60)
        print(f"  [{pct}%] [Freeze]  Last: {fr_last.mean():.4f} ± {fr_last.std():.4f}  |  "
              f"Avg 동결/전체: {fr_tot_ratios.mean():.2f}%  |  Avg 동결%(nz): {fr_nz_ratios.mean():.2f}%")
        print(f"  [{pct}%] [Baseline] Last: {baseline_last.mean():.4f} ± {baseline_last.std():.4f}")
        print(f"  [{pct}%] [Anti]     Last: {cr_last.mean():.4f} ± {cr_last.std():.4f}  |  Avg 복원%: {cr_ratios.mean():.2f}%")
        print(f"  [{pct}%] Δ(Anti−Base) last: {(cr_last-baseline_last).mean():+.4f}  |  "
              f"Δ(Freeze−Base): {(fr_last-baseline_last).mean():+.4f}")
    print("="*80)
    print("All Training Complete!")
    print("="*80)
