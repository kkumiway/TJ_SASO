"""
test28: 하위 r_t 30% 파라미터의 step-단위 안정성 측정 (Parameter selection stability)
==================================================================================
질문: 매 이터레이션(step)마다 r_t = |g|/|exp_avg| 의 **하위 30%** 로 뽑히는 파라미터가
      이전 step 의 선택과 얼마나 비슷한가? (= Quasi-Stationary 한가?)

옵티마이저: Adam(lr 고정). Phase 1 Warmup 공통 (test26 ckpt 재활용 가능) → Phase 2 에서
다음 두 시나리오를 동일 warmup snapshot · 동일 batch 순서로 각각 진행:

  [F] Freeze 적용 : 매 step 하위 30% 를 backup → Adam step → restore (test26 [A] 와 동일).
  [B] No-Freeze   : freeze 는 적용하지 않고 그냥 Adam step. 매 step "만약 freeze 했다면
                    뽑혔을 하위 30%" 만 build_freeze_masks_budget 으로 계산해 기록.

매 step 마다 글로벌 1D mask m_t ∈ {0,1}^N (|S_t|=K=round(0.3 N)) 를 받아 두 가지를 누적:

  지표 ①  Jaccard J_t = |S_t ∩ S_{t-1}| / |S_t ∪ S_{t-1}|        → 시계열 (T-1 길이)
  지표 ②  per-position frozen frequency f_i = (1/T) Σ 1[i∈S_t]    → 분포 (N 길이)

랜덤 기대값: 두 step 의 K-set 이 독립이면 E[Jaccard] = K/(2N-K) ≈ K/N ≈ 0.176 (K/N=0.3 일 때).
            U-shape 분포가 나오면 Quasi-Stationary, 0.3 근처 종형이면 매 step 들쭉날쭉.

저장:
  - results/logs_<TAG>/<TAG>_run.log                         ← stdout tee
  - results/<TAG>_freeze30pct_seed{seed}/
      jaccard_vs_step.png                                    ← (F, B overlay)
      frozen_frequency_hist.png                              ← (F | B, 두 패널)
      stability_metrics.pkl                                  ← raw arrays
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
# test28 은 학습 결과 자체가 아니라 "선택 집합 안정성" 만 보면 되므로 warmup 은 가능하면
# test26 에서 만들어 둔 .pt 를 그대로 재활용한다.
#   WARMUP_SAVE  = True 면 warmup 종료 직후 model/optimizer/RNG/loader_g + 히스토리 .pt 저장.
#   WARMUP_SKIP  = True 면 Phase 1 자체를 건너뛰고 저장된 .pt 를 로드해 Phase 2 부터 시작.
WARMUP_SAVE = True
WARMUP_SKIP = True   # ← test26 ckpt 재활용 우선
EXPERIMENT_TAG = 'test28_param_stability_cifar10'
WARMUP_CKPT_DIR = f'results/warmup_ckpts_{EXPERIMENT_TAG}'
# WARMUP_SKIP 시: 아래 폴더·파일명 태그 순으로 기존 .pt 탐색.
# test26 의 warmup 폴더도 같이 뒤지게 해서, 동일 (seed, dataset, pretrained) 의 ckpt 가 있으면 재활용.
WARMUP_CKPT_SEARCH_DIRS = [
    WARMUP_CKPT_DIR,
    'results/warmup_ckpts_test26_cifar10',
]
WARMUP_CKPT_FILENAME_TAGS = (
    'test28_param_stability_cifar10', 'test26_cifar10', 'test24_cifar10',
)
WARMUP_META_EXPERIMENT_TAGS_OK = frozenset({
    'test28_param_stability_cifar10', 'test26_cifar10', 'test24_cifar10',
})

# [A] 예산형 동결: 전체 numel 대비 FREEZE_TARGET_FRACTION
# test28 은 "하위 30% 만" 가지고 안정성을 보므로 단일 fraction.
SKIP_BN_FREEZE = True
FREEZE_TARGET_FRACTION = 0.3

# ── 호환성용 더미들 (test26 의 save_warmup_checkpoint 메타에서 참조). 실제 학습엔 안 씀.
ANTI_FREEZE_TOP_RT_FRACTION = 0.0
ANTI_FREEZE_EXCLUDE_BN = True
ANTI_RT_GRAD_ABS_EPS = 0.0
FREEZE_TARGET_FRACTIONS = [FREEZE_TARGET_FRACTION]

# ========================================
# 시나리오 토글
# ========================================
#  F = "Freeze 적용"  : 매 step 하위 30% backup → step → restore (test26 [A] 와 동일).
#  B = "No-Freeze"   : freeze 안 하고 그냥 Adam step. 매 step 선택된 집합만 기록.
RUN_SCENARIO_F = True
RUN_SCENARIO_B = True

# ========================================
# 콘솔 로그 파일 저장 (시각화 입력용)
# ========================================
SAVE_CONSOLE_LOG = True
CONSOLE_LOG_DIR = f'results/logs_{EXPERIMENT_TAG}'
CONSOLE_LOG_FILENAME = f'{EXPERIMENT_TAG}_run.log'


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
      idx_global: 글로벌 1D 인덱스 (K,) int64. test28 의 안정성 측정용. K=0 이면 empty.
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
        empty_global = torch.empty(0, dtype=torch.int64, device=r_flat.device)
        return empty_lists, K, N, nz_nonbn_pos, empty_global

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
    return per_layer_idx, K, N, nz_nonbn_pos, idx_global


# ========================================
# Stability Tracker — step 단위 선택 집합 안정성 누적기
# ========================================
class StabilityTracker:
    """매 step 의 글로벌 idx_global (K개) 을 받아서:

      (1) 직전 step 과의 Jaccard J_t = |S_t ∩ S_{t-1}| / |S_t ∪ S_{t-1}|  → list
      (2) per-position frozen frequency counter (int32, N)               → tensor
      (3) cumulative-union 크기 (한 번이라도 뽑힌 위치 수)                → list

    메모리: bool mask 2 장 (N bit ≈ 1.4 MB), int32 counter 1 장 (≈ 45 MB).
    """

    def __init__(self, N, K, device, name='F'):
        self.N = int(N)
        self.K = int(K)
        self.device = device
        self.name = name
        self.freq = torch.zeros(N, dtype=torch.int32, device=device)
        self.union_mask = torch.zeros(N, dtype=torch.bool, device=device)
        self._prev = None  # 직전 step 의 bool mask
        self.jaccard = []          # list[float], 길이 T-1
        self.union_size = []       # list[int],   길이 T
        self.steps = 0
        # 랜덤 기대값 (= 두 독립 K-set 의 Jaccard 기댓값)
        self.expected_random_jaccard = (K / (2 * N - K)) if N > K else 1.0

    def update(self, idx_global):
        """idx_global: (K,) int64 GPU 인덱스 텐서."""
        m = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if idx_global.numel() > 0:
            m[idx_global] = True
            self.freq[idx_global] += 1
        self.union_mask |= m

        if self._prev is not None:
            inter = (self._prev & m).sum().item()
            denom = 2 * self.K - inter
            j = (inter / denom) if denom > 0 else 1.0
            self.jaccard.append(float(j))

        self.union_size.append(int(self.union_mask.sum().item()))
        self._prev = m
        self.steps += 1

    # ---- summary helpers ----
    def freq_normalized(self):
        """f_i ∈ [0,1]  (= freq / steps).  CPU float32 1D."""
        if self.steps == 0:
            return torch.zeros(self.N, dtype=torch.float32)
        return (self.freq.float() / float(self.steps)).cpu()


def train_freeze_budget_epoch_with_tracker(
    model_fr, optimizer_fr,
    train_loader, epoch,
    freeze_target_fraction,
    skip_bn_freeze,
    tracker,
    step_losses_fr=None,
    freeze_ratio_step=None,
    nz_freeze_ratio_step=None,
):
    """시나리오 F: 매 step 하위 K=round(f×N) backup → Adam step → restore.

    선택된 글로벌 인덱스는 tracker.update(idx_global) 로 흘려보낸다.
    """
    model_fr.train()
    fr_run = 0.0
    fr_correct = 0
    fr_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_fr.zero_grad()
        loss_fr = compute_loss(model_fr, inputs, targets)
        loss_fr.backward()

        per_layer_idx, K, total_fr, nz_fr, idx_global = build_freeze_masks_budget(
            model_fr, optimizer_fr, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze)

        # ── stability tracker
        tracker.update(idx_global)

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


def train_select_only_epoch_with_tracker(
    model_b, optimizer_b,
    train_loader, epoch,
    freeze_target_fraction,
    skip_bn_freeze,
    tracker,
    step_losses_b=None,
):
    """시나리오 B: freeze 적용 없이 plain Adam step. 다만 매 step "만약 freeze 했다면
    어떤 애들이 뽑혔을지" 만 build_freeze_masks_budget 으로 계산해서 tracker 에 기록.

    주의: build_freeze_masks_budget 은 backward 직후 (optimizer.step 전) 에 호출해야
    grad 가 있고 exp_avg 가 직전 step 값으로 살아있어서 test26 의 [A] 와 동일한 정의가 됨.
    """
    model_b.train()
    b_run = 0.0
    b_correct = 0
    b_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_b.zero_grad()
        loss_b = compute_loss(model_b, inputs, targets)
        loss_b.backward()

        # ── 선택만 (backup/restore 없음)
        _, _, _, _, idx_global = build_freeze_masks_budget(
            model_b, optimizer_b, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze)
        tracker.update(idx_global)

        torch.nn.utils.clip_grad_norm_(model_b.parameters(), max_norm=1.0)
        optimizer_b.step()

        if step_losses_b is not None:
            step_losses_b.append(loss_b.item())
        b_run += loss_b.item()

        with torch.no_grad():
            o = model_b(inputs)
            _, pr = o.max(1)
            b_correct += pr.eq(targets).sum().item()
            b_total += targets.size(0)

    n_batches = len(train_loader)
    b_acc = 100. * b_correct / b_total if b_total > 0 else 0.0
    return b_run / n_batches, b_acc


# ========================================
# Plotting helpers
# ========================================
def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def _setup_matplotlib():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 한글 폰트 (있으면) 자동 등록.
    try:
        import matplotlib.font_manager as fm
        for name in ('NanumGothic', 'Noto Sans CJK KR', 'Noto Sans CJK'):
            if name in {f.name for f in fm.fontManager.ttflist}:
                plt.rcParams['font.family'] = name
                plt.rcParams['axes.unicode_minus'] = False
                break
        else:
            for path in (
                '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
                '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            ):
                if os.path.isfile(path):
                    fm.fontManager.addfont(path)
                    prop = fm.FontProperties(fname=path)
                    plt.rcParams['font.family'] = prop.get_name()
                    plt.rcParams['axes.unicode_minus'] = False
                    break
    except Exception:
        pass
    return plt


def plot_jaccard_vs_step(jaccard_f, jaccard_b, expected_random, out_path,
                          fraction=0.3):
    """Jaccard J_t 시계열을 시나리오 F/B 오버레이로 그린다.

    Args:
      jaccard_f / jaccard_b : list[float] (None 이면 해당 시나리오 미사용)
      expected_random       : float, 두 독립 K-set 의 Jaccard 기댓값 K/(2N-K)
    """
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(12, 5))

    has_any = False
    if jaccard_f is not None and len(jaccard_f) > 0:
        xs = np.arange(2, 2 + len(jaccard_f))  # J_t 는 t=2 부터 정의
        ax.plot(xs, jaccard_f, color='C3', linewidth=1.0, alpha=0.85,
                label=f'Scenario F (freeze applied)  mean={np.mean(jaccard_f):.3f}')
        has_any = True
    if jaccard_b is not None and len(jaccard_b) > 0:
        xs = np.arange(2, 2 + len(jaccard_b))
        ax.plot(xs, jaccard_b, color='C0', linewidth=1.0, alpha=0.85,
                label=f'Scenario B (no freeze)       mean={np.mean(jaccard_b):.3f}')
        has_any = True

    if not has_any:
        plt.close(fig)
        return

    ax.axhline(1.0, color='k', linestyle='--', alpha=0.4,
               label='Quasi-Stationary (J=1)')
    ax.axhline(expected_random, color='gray', linestyle=':', alpha=0.6,
               label=f'Random expectation (K/(2N-K) ≈ {expected_random:.3f})')
    ax.set_xlabel('Global step  (t)')
    ax.set_ylabel(r'Jaccard $J_t = |S_t \cap S_{t-1}| / |S_t \cup S_{t-1}|$')
    pct = int(round(fraction * 100))
    ax.set_title(f'test28 — Step-to-step selection overlap (lowest-r_t {pct}%)')
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_frozen_frequency_hist(freq_f, freq_b, K, N, T_f, T_b, out_path,
                                fraction=0.3):
    """f_i ∈ [0,1] 의 히스토그램 (시나리오 F | B 두 패널).

    Args:
      freq_f / freq_b : np.ndarray shape (N,) float in [0,1] (None 가능)
      K, N            : int
      T_f, T_b        : 각 시나리오의 step 수 (legend 용)
    """
    plt = _setup_matplotlib()

    panels = []
    if freq_f is not None:
        panels.append(('Scenario F (freeze applied)', freq_f, T_f, 'C3'))
    if freq_b is not None:
        panels.append(('Scenario B (no freeze)',      freq_b, T_b, 'C0'))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5),
                             squeeze=False)
    axes = axes[0]

    bins = np.linspace(0.0, 1.0, 51)
    rand_expected = K / N
    for ax, (title, freq, T, color) in zip(axes, panels):
        ax.hist(freq, bins=bins, color=color, alpha=0.85, edgecolor='black',
                linewidth=0.3, log=True)
        # 요약 통계
        f_high = float((freq >= 0.9).sum()) / max(1, K)  # "항상 frozen" / K
        f_low = float((freq <= 0.1).sum()) / max(1, N - K)
        f_any = float((freq > 0).sum()) / max(1, K)      # ∪ S_t / K
        ax.axvline(rand_expected, color='k', linestyle=':', alpha=0.7,
                   label=f'random K/N = {rand_expected:.3f}')
        ax.set_xlabel(r'$f_i$  (fraction of steps in lowest-30%)')
        ax.set_ylabel('# parameters  (log)')
        ax.set_title(
            f'{title}\n'
            f'T={T} steps  |  $|\\{{f_i{{\\geq}}0.9\\}}|/K$={f_high:.3f}  '
            f'$|\\{{f_i{{>}}0\\}}|/K$={f_any:.2f}'
        )
        ax.legend(loc='upper center', fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlim(-0.02, 1.02)

    pct = int(round(fraction * 100))
    fig.suptitle(f'test28 — Per-parameter frozen-frequency $f_i$ '
                 f'(lowest-r_t {pct}%)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_union_growth(union_f, union_b, K, N, out_path, fraction=0.3):
    """누적 합집합 크기 |∪_{s≤t} S_s| / K 의 step-progression."""
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(11, 5))

    if union_f is not None and len(union_f) > 0:
        xs = np.arange(1, 1 + len(union_f))
        ax.plot(xs, np.asarray(union_f) / float(K), color='C3', linewidth=1.5,
                label=f'Scenario F  end={union_f[-1]/K:.2f}× K')
    if union_b is not None and len(union_b) > 0:
        xs = np.arange(1, 1 + len(union_b))
        ax.plot(xs, np.asarray(union_b) / float(K), color='C0', linewidth=1.5,
                label=f'Scenario B  end={union_b[-1]/K:.2f}× K')

    ax.axhline(1.0, color='k', linestyle='--', alpha=0.4,
               label='|∪ S_t| = K (perfect stationary)')
    ax.axhline(N / float(K), color='gray', linestyle=':', alpha=0.5,
               label=f'N/K = {N/K:.2f} (uniform coverage)')
    ax.set_xlabel('Global step  (t)')
    ax.set_ylabel(r'$|\bigcup_{s\leq t} S_s|\,/\,K$')
    pct = int(round(fraction * 100))
    ax.set_title(f'test28 — Cumulative union of selected sets (lowest-r_t {pct}%)')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ========================================
# Main Training (Warmup + Phase 2: Freeze / Anti-Freeze / Baseline)
# ========================================
class _TeeStdout:
    """sys.stdout 을 두 곳(원래 터미널 + 파일)에 동시에 쓰는 헬퍼."""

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
        try:
            self._stream.flush()
        except Exception:
            pass
        try:
            self._file.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


if __name__ == '__main__':
    import sys as _sys
    if SAVE_CONSOLE_LOG:
        os.makedirs(CONSOLE_LOG_DIR, exist_ok=True)
        _log_full_path = os.path.join(CONSOLE_LOG_DIR, CONSOLE_LOG_FILENAME)
        _log_fh = open(_log_full_path, 'w', encoding='utf-8', buffering=1)
        _sys.stdout = _TeeStdout(_sys.stdout, _log_fh)
        _sys.stderr = _TeeStdout(_sys.stderr, _log_fh)
        print(f"[LOG] console log -> {_log_full_path}")

    print("=" * 80)
    print(f"test28 ({EXPERIMENT_TAG}): step-level selection stability")
    print(f"  Question  : Are the bottom-r_t {int(round(FREEZE_TARGET_FRACTION*100))}% "
          f"selected parameters Quasi-Stationary across steps?")
    print(f"  Dataset   : {DATASET}, Adam(lr={LEARNING_RATE})")
    print(f"  Scenarios : F (freeze applied)={RUN_SCENARIO_F}  |  "
          f"B (no freeze)={RUN_SCENARIO_B}")
    print(f"  Metric    : Jaccard(S_t, S_{{t-1}}) per step + per-position frozen frequency")
    print(f"  SKIP_BN_FREEZE = {SKIP_BN_FREEZE}")
    print("=" * 80)
    print(f"Random Seeds       : {RANDOM_SEEDS}")
    print(f"Learning Rate      : {LEARNING_RATE} (fixed)")
    print(f"Warmup ckpt        : save={WARMUP_SAVE}, skip={WARMUP_SKIP}")
    print(f"   search dirs     : {WARMUP_CKPT_SEARCH_DIRS}")
    print(f"Max Total Epochs   : {MAX_TOTAL_EPOCHS}")
    print(f"Use Pretrained     : {USE_PRETRAINED}")
    print("=" * 80)

    all_stability = {}  # seed -> dict

    for seed_idx, random_seed in enumerate(RANDOM_SEEDS):
        print("\n" + "=" * 80)
        print(f"Random Seed {seed_idx+1}/{len(RANDOM_SEEDS)}: {random_seed}")
        print("=" * 80)

        os.environ['PYTHONHASHSEED'] = str(random_seed)
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

        train_loader = load_dataset(DATASET, batch_size=BATCH_SIZE, seed=random_seed)
        model_config = get_model_config(DATASET)

        # =========================
        # Phase 1 : warmup ( or ckpt load )
        # =========================
        if USE_PRETRAINED:
            model = load_pretrained_resnet18(num_classes=model_config['num_classes']).to(device)
        else:
            model = ResNet(
                num_classes=model_config['num_classes'],
                input_channels=model_config['input_channels'],
                num_blocks=[2, 2, 2, 2],
            ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                               weight_decay=WEIGHT_DECAY)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: ResNet-18 ({'pretrained' if USE_PRETRAINED else 'random init'})  "
              f"params={total_params:,}")

        ckpt_save_path = warmup_ckpt_path(WARMUP_CKPT_DIR, DATASET, random_seed,
                                          USE_PRETRAINED)
        ckpt_load_path = find_existing_warmup_ckpt(DATASET, random_seed, USE_PRETRAINED)

        warmup_losses = []
        actual_warmup_epochs = WARMUP_EPOCHS
        L_ema = None
        r_ema = WARMUP_RATE_EMA_INIT
        loaded_from_ckpt = False

        if WARMUP_SKIP and ckpt_load_path is not None:
            print(f"\nPhase 1: SKIPPED  -- loading warmup ckpt:")
            print(f"   {ckpt_load_path}")
            ckpt = load_warmup_checkpoint(
                ckpt_load_path,
                expected_seed=random_seed,
                expected_dataset=DATASET,
                expected_use_pretrained=USE_PRETRAINED,
            )
            restore_from_warmup_ckpt(
                ckpt, model=model, optimizer=optimizer, train_loader=train_loader,
            )
            warmup_losses = list(ckpt.get('warmup_losses', []))
            actual_warmup_epochs = int(ckpt.get('actual_warmup_epochs',
                                                len(warmup_losses)))
            L_ema = ckpt.get('L_ema')
            r_ema = ckpt.get('r_ema') if ckpt.get('r_ema') is not None else WARMUP_RATE_EMA_INIT
            loaded_from_ckpt = True
            print(f"  loaded warmup_epochs={actual_warmup_epochs}, "
                  f"last train_loss="
                  f"{warmup_losses[-1] if warmup_losses else float('nan'):.4f}")
        else:
            if WARMUP_SKIP and ckpt_load_path is None:
                print(f"\n  [WARMUP-SKIP] no ckpt found in {WARMUP_CKPT_SEARCH_DIRS}")
                print(f"   -> falling back to running Phase 1 from scratch.")
            if AUTO_WARMUP:
                print(f"\nPhase 1: Warm-up (AUTO EMA, max {MAX_WARMUP_EPOCHS} ep, "
                      f"tau={WARMUP_RATE_THRESHOLD})")
            else:
                print(f"\nPhase 1: Warm-up ({WARMUP_EPOCHS} ep, fixed)")

            warmup_momentum_dict = {}
            warmup_prev_momentum_dict = {}
            warmup_limit = MAX_WARMUP_EPOCHS if AUTO_WARMUP else WARMUP_EPOCHS
            for epoch in range(warmup_limit):
                print(f"\n[*] Epoch {epoch+1}/{warmup_limit} [WARM-UP]")
                loss, _, warmup_momentum_dict, warmup_prev_momentum_dict = train_warmup_epoch(
                    model, optimizer, train_loader, epoch,
                    momentum_dict=warmup_momentum_dict,
                    prev_momentum_dict=warmup_prev_momentum_dict,
                )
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
                        r_ema = (WARMUP_RATE_EMA_BETA * r_ema
                                 + (1 - WARMUP_RATE_EMA_BETA) * r_t_warm)
                        print(f"  L_ema={L_ema:.6f} | r(t)={r_t_warm:.6f} | "
                              f"r_ema={r_ema:.6f} (tau={WARMUP_RATE_THRESHOLD})")
                        if r_ema < WARMUP_RATE_THRESHOLD and (epoch + 1) >= MIN_WARMUP_EPOCHS:
                            actual_warmup_epochs = epoch + 1
                            print(f"  [AUTO] warmup terminated at epoch "
                                  f"{actual_warmup_epochs}.")
                            break
            else:
                actual_warmup_epochs = (warmup_limit if AUTO_WARMUP
                                        else WARMUP_EPOCHS)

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
        print(f"\nWarm-up complete ({current_warmup_epochs} epochs"
              f"{', from ckpt' if loaded_from_ckpt else ''})")

        # =========================
        # Snapshot at end of warmup -- shared starting point
        # =========================
        warmup_model_snapshot = copy.deepcopy(model.state_dict())
        warmup_optim_snapshot = copy.deepcopy(optimizer.state_dict())
        post_warmup_rng = {
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all()
                          if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(),
            'python': random.getstate(),
            'loader_g': (
                train_loader.generator.get_state()
                if getattr(train_loader, 'generator', None) is not None else None
            ),
        }

        steps_per_epoch = len(train_loader)
        phase2_epochs = MAX_TOTAL_EPOCHS - current_warmup_epochs
        if phase2_epochs <= 0:
            print(f"[WARN] phase2_epochs={phase2_epochs}; "
                  f"check MAX_TOTAL_EPOCHS({MAX_TOTAL_EPOCHS}) vs warmup "
                  f"({current_warmup_epochs}). Skipping seed.")
            continue

        print(f"\nPhase 2: {phase2_epochs} epochs x {steps_per_epoch} "
              f"steps/epoch = {phase2_epochs * steps_per_epoch} steps per scenario")

        # =========================
        # 공용 RNG 복원 헬퍼
        # =========================
        def _restore_post_warmup_rng():
            torch.set_rng_state(post_warmup_rng['torch'])
            if (post_warmup_rng['torch_cuda'] is not None
                    and torch.cuda.is_available()):
                torch.cuda.set_rng_state_all(post_warmup_rng['torch_cuda'])
            np.random.set_state(post_warmup_rng['numpy'])
            random.setstate(post_warmup_rng['python'])
            if (post_warmup_rng['loader_g'] is not None
                    and getattr(train_loader, 'generator', None) is not None):
                train_loader.generator.set_state(post_warmup_rng['loader_g'])

        def _make_fresh_model_and_optim():
            if USE_PRETRAINED:
                m = load_pretrained_resnet18(
                    num_classes=model_config['num_classes']).to(device)
            else:
                m = ResNet(
                    num_classes=model_config['num_classes'],
                    input_channels=model_config['input_channels'],
                    num_blocks=[2, 2, 2, 2],
                ).to(device)
            m.load_state_dict(copy.deepcopy(warmup_model_snapshot))
            o = optim.Adam(m.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
            o.load_state_dict(copy.deepcopy(warmup_optim_snapshot))
            return m, o

        # =========================
        # Scenario F : freeze applied + tracker
        # =========================
        tracker_F = None
        fr_losses, fr_losses_step = [], []
        fr_freeze_ratio_step, fr_nz_freeze_ratio_step = [], []
        if RUN_SCENARIO_F:
            print("\n" + "-" * 60)
            print("[Scenario F]  freeze applied (bottom-{}% backup/step/restore)".format(
                int(round(FREEZE_TARGET_FRACTION * 100))))
            print("-" * 60)
            _restore_post_warmup_rng()
            model_fr, optimizer_fr = _make_fresh_model_and_optim()

            # K, N 을 알아내기 위해 임시 dry-run 으로 backward 한 번 해서 마스크 빌더 호출
            # → tracker 초기화. (실제로는 첫 epoch 의 첫 step 에서 자동 초기화 되지만,
            #   freq counter 사이즈가 필요하므로 미리 계산)
            with torch.no_grad():
                N_total = sum(p.numel() for p in model_fr.parameters())
            K_total = int(round(FREEZE_TARGET_FRACTION * N_total))
            tracker_F = StabilityTracker(N=N_total, K=K_total, device=device, name='F')
            print(f"  N={N_total:,}  K=round({FREEZE_TARGET_FRACTION}*N)={K_total:,}  "
                  f"E[Jaccard|random] = K/(2N-K) = {tracker_F.expected_random_jaccard:.4f}")

            for ep_idx in range(phase2_epochs):
                global_epoch = current_warmup_epochs + ep_idx
                print(f"\n[F][Phase 2 ep {ep_idx+1}/{phase2_epochs}, global {global_epoch+1}]")
                fr_loss, _ = train_freeze_budget_epoch_with_tracker(
                    model_fr, optimizer_fr, train_loader, global_epoch,
                    freeze_target_fraction=FREEZE_TARGET_FRACTION,
                    skip_bn_freeze=SKIP_BN_FREEZE,
                    tracker=tracker_F,
                    step_losses_fr=fr_losses_step,
                    freeze_ratio_step=fr_freeze_ratio_step,
                    nz_freeze_ratio_step=fr_nz_freeze_ratio_step,
                )
                fr_losses.append(fr_loss)
                recent_J = (np.mean(tracker_F.jaccard[-steps_per_epoch:])
                            if tracker_F.jaccard else float('nan'))
                u_now = tracker_F.union_size[-1] if tracker_F.union_size else 0
                print(f"  Loss={fr_loss:.4f}  "
                      f"mean Jaccard(last epoch)={recent_J:.4f}  "
                      f"|union|/K={u_now/max(1,K_total):.3f}")

            del model_fr, optimizer_fr
            torch.cuda.empty_cache()

        # =========================
        # Scenario B : no freeze, selection only
        # =========================
        tracker_B = None
        bl_losses, bl_losses_step = [], []
        if RUN_SCENARIO_B:
            print("\n" + "-" * 60)
            print("[Scenario B]  no freeze, selection tracked only")
            print("-" * 60)
            _restore_post_warmup_rng()
            model_bl, optimizer_bl = _make_fresh_model_and_optim()

            with torch.no_grad():
                N_total = sum(p.numel() for p in model_bl.parameters())
            K_total = int(round(FREEZE_TARGET_FRACTION * N_total))
            tracker_B = StabilityTracker(N=N_total, K=K_total, device=device, name='B')
            print(f"  N={N_total:,}  K={K_total:,}  "
                  f"E[Jaccard|random] = {tracker_B.expected_random_jaccard:.4f}")

            for ep_idx in range(phase2_epochs):
                global_epoch = current_warmup_epochs + ep_idx
                print(f"\n[B][Phase 2 ep {ep_idx+1}/{phase2_epochs}, global {global_epoch+1}]")
                bl_loss, _ = train_select_only_epoch_with_tracker(
                    model_bl, optimizer_bl, train_loader, global_epoch,
                    freeze_target_fraction=FREEZE_TARGET_FRACTION,
                    skip_bn_freeze=SKIP_BN_FREEZE,
                    tracker=tracker_B,
                    step_losses_b=bl_losses_step,
                )
                bl_losses.append(bl_loss)
                recent_J = (np.mean(tracker_B.jaccard[-steps_per_epoch:])
                            if tracker_B.jaccard else float('nan'))
                u_now = tracker_B.union_size[-1] if tracker_B.union_size else 0
                print(f"  Loss={bl_loss:.4f}  "
                      f"mean Jaccard(last epoch)={recent_J:.4f}  "
                      f"|union|/K={u_now/max(1,K_total):.3f}")

            del model_bl, optimizer_bl
            torch.cuda.empty_cache()

        # =========================
        # Outputs : plots + pickle
        # =========================
        pct_tag = int(round(FREEZE_TARGET_FRACTION * 100))
        out_dir = (f"results/{EXPERIMENT_TAG}_freeze{pct_tag}pct_seed{random_seed}")
        _ensure_dir(out_dir)

        jac_F = tracker_F.jaccard if tracker_F is not None else None
        jac_B = tracker_B.jaccard if tracker_B is not None else None

        # 공용 expected_random (둘 다 같은 K, N)
        exp_rand = (tracker_F.expected_random_jaccard if tracker_F is not None
                    else (tracker_B.expected_random_jaccard if tracker_B is not None
                          else 0.0))

        plot_jaccard_vs_step(
            jac_F, jac_B,
            expected_random=exp_rand,
            out_path=os.path.join(out_dir, 'jaccard_vs_step.png'),
            fraction=FREEZE_TARGET_FRACTION,
        )

        freq_F_np = (tracker_F.freq_normalized().numpy()
                     if tracker_F is not None else None)
        freq_B_np = (tracker_B.freq_normalized().numpy()
                     if tracker_B is not None else None)
        K_used = (tracker_F.K if tracker_F is not None
                  else (tracker_B.K if tracker_B is not None else 0))
        N_used = (tracker_F.N if tracker_F is not None
                  else (tracker_B.N if tracker_B is not None else 0))
        T_F = tracker_F.steps if tracker_F is not None else 0
        T_B = tracker_B.steps if tracker_B is not None else 0

        plot_frozen_frequency_hist(
            freq_F_np, freq_B_np, K=K_used, N=N_used, T_f=T_F, T_b=T_B,
            out_path=os.path.join(out_dir, 'frozen_frequency_hist.png'),
            fraction=FREEZE_TARGET_FRACTION,
        )

        plot_union_growth(
            tracker_F.union_size if tracker_F is not None else None,
            tracker_B.union_size if tracker_B is not None else None,
            K=K_used, N=N_used,
            out_path=os.path.join(out_dir, 'union_growth.png'),
            fraction=FREEZE_TARGET_FRACTION,
        )

        stab = {
            'seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'freeze_target_fraction': FREEZE_TARGET_FRACTION,
            'skip_bn_freeze': SKIP_BN_FREEZE,
            'use_pretrained': USE_PRETRAINED,
            'learning_rate': LEARNING_RATE,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'steps_per_epoch': steps_per_epoch,
            'N_total': N_used,
            'K': K_used,
            'expected_random_jaccard': exp_rand,
            'scenario_F': None if tracker_F is None else {
                'steps': T_F,
                'jaccard': np.asarray(jac_F, dtype=np.float32),
                'freq': freq_F_np.astype(np.float32),
                'union_size': np.asarray(tracker_F.union_size, dtype=np.int64),
                'losses_per_epoch': np.asarray(fr_losses, dtype=np.float32),
                'losses_per_step': np.asarray(fr_losses_step, dtype=np.float32),
            },
            'scenario_B': None if tracker_B is None else {
                'steps': T_B,
                'jaccard': np.asarray(jac_B, dtype=np.float32),
                'freq': freq_B_np.astype(np.float32),
                'union_size': np.asarray(tracker_B.union_size, dtype=np.int64),
                'losses_per_epoch': np.asarray(bl_losses, dtype=np.float32),
                'losses_per_step': np.asarray(bl_losses_step, dtype=np.float32),
            },
        }
        pkl_path = os.path.join(out_dir, 'stability_metrics.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(stab, f)
        print(f"\n  [SAVE] {pkl_path}")
        all_stability[random_seed] = stab

        # summary print
        print("\n" + "=" * 80)
        print(f"Seed {random_seed} stability summary  (lowest-{pct_tag}% selection)")
        print("-" * 80)
        for label, tr in (('F (freeze applied)', tracker_F),
                          ('B (no freeze)     ', tracker_B)):
            if tr is None:
                print(f"  [{label}]  (skipped)")
                continue
            j = np.asarray(tr.jaccard, dtype=np.float32)
            f = tr.freq_normalized().numpy()
            print(f"  [{label}]  steps={tr.steps:5d}  "
                  f"Jaccard mean={j.mean():.4f}  median={np.median(j):.4f}  "
                  f"min={j.min():.4f}  last100 mean={j[-100:].mean():.4f}")
            print(f"             |union|/K(end)={tr.union_size[-1]/max(1,tr.K):.3f}  "
                  f"|{{f_i>=0.9}}|/K={(f>=0.9).sum()/max(1,tr.K):.3f}  "
                  f"|{{f_i> 0}}|/K={(f>0).sum()/max(1,tr.K):.3f}  "
                  f"E[random]={tr.expected_random_jaccard:.4f}")
        print("=" * 80)

    print("\n" + "=" * 80)
    print("test28 parameter stability run complete.")
    print(f"  per-seed outputs in: results/{EXPERIMENT_TAG}_freeze"
          f"{int(round(FREEZE_TARGET_FRACTION*100))}pct_seed*/")
    print("=" * 80)
