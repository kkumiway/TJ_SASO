"""
test32 (CIFAR10): q 후보 풀 + 부호 조건 6-arm SASO + BL (train loss + test acc)
==========================================================================
옵티마이저: Adam(lr 고정). Phase 1 Warmup 공통 후, Phase 2:

[ 7-arm 학습 ]  (각 arm 독립 모델, 동일 warmup snapshot)
  S_q^(t) = q_pure 상위 K 후보 (sort=1-q, tier=all alive)
  매 step t 에서 다음 두 기준 집합 크기:
    n_g(t)  = | S_q ∩ { g_{t-1}·g_t < 0 } |     (arm 1)
    n_mg(t) = | S_q ∩ { m_{t-1}·g_t < 0 } |     (arm 4)
    N_cap(t) = min(n_g, n_mg)

  arm   후보 집합 C_i(t)                              실제 freeze F_i(t)
  -----  --------------------------------------------- ---------------------------------
  1    S_q ∩ { g_{t-1}·g_t < 0 }                       C_i (≤ cap)
  2    S_q ∩ ~{ g_{t-1}·g_t < 0 }                      |C_i|>cap → random N_cap
  3    ~S_q ∩ ~{ g_{t-1}·g_t < 0 }                     |C_i|>cap → random N_cap
  4    S_q ∩ { m_{t-1}·g_t < 0 }                       C_i (≤ cap)
  5    S_q ∩ ~{ m_{t-1}·g_t < 0 }                      |C_i|>cap → random N_cap
  6    ~S_q ∩ ~{ m_{t-1}·g_t < 0 }                     |C_i|>cap → random N_cap
  BL   freeze 없음

  ~S_q : 전체 numel 에서 S_q 제외 (BN 포함).
  랜덤 서브샘플 : torch.Generator 를 같은 seed 로 6 arm 동일 (재현성).
  N_cap(t)=0 인 step : 모든 arm freeze 없이 plain step.

[ 모니터링 ]  매 epoch 마다
  - train loss
  - test accuracy  (CIFAR10 test set, 7 모델 각각)

출력 pkl:
  *_7way_*_train_losses_all_seeds.pkl
  *_7way_*_test_acc_all_seeds.pkl
  *_7way_*_freeze_stats_all_seeds.pkl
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
DATASET = 'CIFAR100'  # 'CIFAR10' or 'CIFAR100'

# ========================================
# Warmup 설정 (test32: 고정 epoch 사용, 수학적 자동 판정 사용 안 함)
# ========================================
AUTO_WARMUP = False           # 항상 False
WARMUP_EPOCHS = 9             # warmup 1~9 epoch → Phase 2 는 10 epoch 부터 시작
MAX_TOTAL_EPOCHS = 60         # 전체 epoch 상한 (Warmup + Phase 2)  → Phase 2 는 51 epoch

# (호환성 유지용 더미; AUTO_WARMUP=False 이므로 사용되지 않음)
WARMUP_LOSS_EMA_BETA = 0.9
WARMUP_RATE_EMA_BETA = 0.9
WARMUP_RATE_EMA_INIT = 0.1
WARMUP_RATE_THRESHOLD = 0.065
MAX_WARMUP_EPOCHS = WARMUP_EPOCHS
MIN_WARMUP_EPOCHS = 1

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
EXPERIMENT_TAG = 'test32_qa_cifar10'
WARMUP_CKPT_DIR = f'results/warmup_ckpts_{EXPERIMENT_TAG}'
WARMUP_CKPT_SEARCH_DIRS = [
    WARMUP_CKPT_DIR,
    'results/warmup_ckpts_test31_sign_cifar10',
    'results/warmup_ckpts_test30_q_cifar10',
    'results/warmup_ckpts_test29_r_ema_cifar10',
    'results/warmup_ckpts_test28_param_stability_cifar10',
    'results/warmup_ckpts_test27_cifar10',
    'results/warmup_ckpts_test26_cifar10',
]
WARMUP_CKPT_FILENAME_TAGS = (
    'test32_qa_cifar10',
    'test31_sign_cifar10',
    'test30_q_cifar10',
    'test29_r_ema_cifar10',
    'test28_param_stability_cifar10',
    'test27_cifar10',
    'test26_cifar10',
    'test24_cifar10',
)
WARMUP_META_EXPERIMENT_TAGS_OK = frozenset({
    'test32_qa_cifar10',
    'test31_sign_cifar10',
    'test30_q_cifar10',
    'test29_r_ema_cifar10',
    'test28_param_stability_cifar10',
    'test27_cifar10',
    'test26_cifar10',
    'test24_cifar10',
})

# 예산형 동결: 전체 numel 대비 FREEZE_TARGET_FRACTION (단일 0.3)
SKIP_BN_FREEZE = True
FREEZE_TARGET_FRACTION = 0.3
FREEZE_TARGET_FRACTIONS = [FREEZE_TARGET_FRACTION]   # ckpt 메타 호환용

# ===== q persistence score 하이퍼파라미터 =====
# q_{p,t} = β_q · q_{p,t-1} + (1-β_q) · u_{p,t}
# u_{p,t} = 1{ r_t > 0 } · 1{ r_t ≤ α·τ }
RT_EMA_BETA = 0.7
# α·τ 결정 방식
#   'dynamic_pct' : 매 step 살아있는(=r_t>0) 위치의 r_t 의 P 분위수
#   'fixed'       : 고정 스칼라 ALPHA_TAU_FIXED
ALPHA_TAU_MODE = 'dynamic_pct'
ALPHA_TAU_DYNAMIC_PCT = 30.0   # K/N=0.3 정합 ("살아있는 r 의 하위 30%" 가 안정)
ALPHA_TAU_FIXED = 0.5

# ── 호환성용 더미들 (test26 의 save_warmup_checkpoint 메타에서 참조)
ANTI_FREEZE_TOP_RT_FRACTION = 0.0
ANTI_FREEZE_EXCLUDE_BN = True
ANTI_RT_GRAD_ABS_EPS = 0.0

# ========================================
# 학습 전략 토글 (6 SASO + BL)
# ========================================
RUN_A1 = True   #  S_q ∩  { g_{t-1}·g_t < 0 }   (기준 A)
RUN_A2 = True   #  S_q ∩ ~{ g_{t-1}·g_t < 0 }
RUN_A3 = True   # ~S_q ∩ ~{ g_{t-1}·g_t < 0 }
RUN_B1 = False  #  S_q ∩  { m_{t-1}·g_t < 0 }   (기준 B, 비활성)
RUN_B2 = False  #  S_q ∩ ~{ m_{t-1}·g_t < 0 }   (비활성)
RUN_B3 = False  # ~S_q ∩ ~{ m_{t-1}·g_t < 0 }   (비활성)
RUN_BL = True   # baseline (no freeze)

# Random subsample seed (6 arm 동일 — step 마다 동일 RNG 로 재현성 보장)
ARM_SUBSAMPLE_SEED = 82

# Test accuracy 평가 batch_size (학습용보다 크게 잡아 평가 시간 단축)
TEST_BATCH_SIZE = 512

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
        train_dataset = datasets.CIFAR10(root='data', train=True, download=True, transform=train_transform)

    elif dataset_name == 'CIFAR100':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        train_dataset = datasets.CIFAR100(root='data', train=True, download=False, transform=train_transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'CIFAR10' or 'CIFAR100'.")

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True,
                              worker_init_fn=_seed_worker, generator=g)

    print(f"{dataset_name} dataset loaded: Train={len(train_dataset)} (test set unused)")
    return train_loader


def load_test_loader(dataset_name, batch_size=512):
    """test split DataLoader (eval only, augmentation 없음)."""
    if dataset_name == 'CIFAR10':
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        test_dataset = datasets.CIFAR10(root='data', train=False, download=True,
                                         transform=test_transform)
    elif dataset_name == 'CIFAR100':
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        test_dataset = datasets.CIFAR100(root='data', train=False, download=False,
                                          transform=test_transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                      num_workers=0, pin_memory=True)


@torch.no_grad()
def eval_test_acc(model, test_loader):
    """test accuracy(%) + average loss."""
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


def build_freeze_masks_budget(model, optimizer, target_fraction, skip_bn_first,
                               sort_key_override=None, tier_source_override=None):
    """전체 numel 의 round(fraction×N) 만큼 동결 마스크 (GPU topk).

    Args:
      sort_key_override   : (N,) float32 텐서. 주면 이걸 정렬 키로 사용. None 이면 raw r_t.
      tier_source_override: (N,) float32 텐서. 주면 tier 분류 (>0 / ==0 / +∞) 를 이 텐서로
                            결정. None 이면 raw r_t 로 결정 ([A] / [E_A] 와 동일).

    Returns:
      per_layer_idx, K, total_numel, nz_nonbn_pos, idx_global
    """
    r_flat, is_bn, offsets_cpu, param_list = _flatten_param_info(model, optimizer)
    N = int(r_flat.numel())
    K = max(0, min(N, int(round(float(target_fraction) * N))))

    sort_src = r_flat if sort_key_override is None else sort_key_override
    tier_src = r_flat if tier_source_override is None else tier_source_override

    # 분모용: 비-BN ∧ (tier_src>0 또는 +∞)
    is_inf_tier = torch.isposinf(tier_src)
    is_pos_tier = (tier_src > 0) | is_inf_tier
    nz_nonbn_pos = int(((~is_bn) & is_pos_tier).sum().item())

    if K == 0:
        empty_lists = [torch.empty(0, dtype=torch.int64, device=r_flat.device)
                       for _ in param_list]
        empty_global = torch.empty(0, dtype=torch.int64, device=r_flat.device)
        return empty_lists, K, N, nz_nonbn_pos, empty_global

    # 정렬 키: sort_src 의 +∞ 는 1e29 로 치환해서 라벨 가산이 먹히게.
    is_inf_sort = torch.isposinf(sort_src)
    r_key = torch.where(
        is_inf_sort,
        torch.full_like(sort_src, _R_INF_REPLACE),
        sort_src,
    )
    r_key = torch.nan_to_num(r_key, nan=0.0,
                              posinf=_R_INF_REPLACE, neginf=0.0)

    # tier 분류 (zero/NaN 인지) 는 tier_src 기준.
    is_zero_like_tier = (tier_src == 0) | torch.isnan(tier_src)

    key = r_key.clone()
    if skip_bn_first:
        # tier2 = 비-BN ∧ tier_src==0 → +1e30; tier3 = BN → +2e30
        key = key + (
            (is_zero_like_tier & (~is_bn)).to(key.dtype) * _R_TIER_OFFSET
            + is_bn.to(key.dtype) * (2.0 * _R_TIER_OFFSET)
        )
    else:
        key = key + is_zero_like_tier.to(key.dtype) * _R_TIER_OFFSET

    # 글로벌 하위 K개 인덱스
    _, idx_global = torch.topk(key, K, largest=False, sorted=False)

    offsets_dev = offsets_cpu.to(idx_global.device)
    layer_id = torch.bucketize(idx_global, offsets_dev[1:-1], right=True)
    local_idx = idx_global - offsets_dev[layer_id]

    per_layer_idx = []
    for li in range(len(param_list)):
        sel = (layer_id == li)
        per_layer_idx.append(local_idx[sel])
    return per_layer_idx, K, N, nz_nonbn_pos, idx_global


def _flatten_g_and_m(model, optimizer):
    """글로벌 g_t, m_{t-1}(step 전 exp_avg). grad None → 0."""
    g_chunks, m_chunks = [], []
    target_device = next(model.parameters()).device
    for _pname, p in model.named_parameters():
        n = p.numel()
        state = optimizer.state.get(p, {})
        exp_avg = state.get('exp_avg')
        if p.grad is None:
            g_chunks.append(torch.zeros(n, dtype=torch.float32, device=target_device))
        else:
            g_chunks.append(p.grad.detach().to(torch.float32).view(-1))
        if exp_avg is None:
            m_chunks.append(torch.zeros(n, dtype=torch.float32, device=target_device))
        else:
            m_chunks.append(exp_avg.detach().to(torch.float32).view(-1))
    return torch.cat(g_chunks, dim=0), torch.cat(m_chunks, dim=0)


def _per_layer_from_global(idx_global, param_list, offsets_cpu):
    """글로벌 freeze 인덱스 → 레이어별 local idx 리스트."""
    if idx_global is None or idx_global.numel() == 0:
        dev = offsets_cpu.device
        return [torch.empty(0, dtype=torch.int64, device=dev) for _ in param_list]
    offsets_dev = offsets_cpu.to(idx_global.device)
    layer_id = torch.bucketize(idx_global, offsets_dev[1:-1], right=True)
    local_idx = idx_global - offsets_dev[layer_id]
    out = []
    for li in range(len(param_list)):
        sel = (layer_id == li)
        out.append(local_idx[sel])
    return out


def build_q_candidate_idx(model, optimizer, q_state, freeze_target_fraction,
                          skip_bn_freeze=None):
    """q_pure 상위 K 후보 인덱스 (freeze 전 풀 S_q)."""
    if skip_bn_freeze is None:
        skip_bn_freeze = SKIP_BN_FREEZE
    r_t_now = compute_r_t_flat(model, optimizer)
    if q_state.get('q') is None:
        q_state['q'] = torch.zeros_like(r_t_now)
    sort_override = (1.0 - q_state['q'])
    tier_override = torch.ones_like(r_t_now)
    _, K, N, nz_fr, idx_global = build_freeze_masks_budget(
        model, optimizer, freeze_target_fraction,
        skip_bn_first=skip_bn_freeze,
        sort_key_override=sort_override,
        tier_source_override=tier_override,
    )
    return idx_global, K, N, nz_fr


def filter_freeze_by_sign(idx_global, sign_mode, g_t, g_prev, m_prev, optimizer):
    """S_q 후보 중 sign_mode 조건 만족 인덱스만 반환.

    sign_mode: 'g_flip' | 'm_flip' | 'mg_opp'
    m_flip: m_t ≈ β·m_{t-1}+(1-β)·g_t (step 전 Adam 1차 모멘트 예측)
    """
    if idx_global is None or idx_global.numel() == 0:
        return idx_global
    if sign_mode == 'g_flip':
        if g_prev is None:
            return idx_global[:0]
        cond = (g_prev[idx_global] * g_t[idx_global]) < 0
    elif sign_mode == 'mg_opp':
        if m_prev is None:
            return idx_global[:0]
        cond = (m_prev[idx_global] * g_t[idx_global]) < 0
    elif sign_mode == 'm_flip':
        if m_prev is None:
            return idx_global[:0]
        beta1 = optimizer.param_groups[0]['betas'][0]
        m_pred = beta1 * m_prev + (1.0 - beta1) * g_t
        cond = (m_prev[idx_global] * m_pred[idx_global]) < 0
    else:
        raise ValueError(f'unknown sign_mode: {sign_mode}')
    return idx_global[cond]


def compute_r_t_flat(model, optimizer):
    """현재 grad·exp_avg 기준의 글로벌 1D r_t 만 빠르게 반환.

    build_freeze_masks_budget 의 입력 `r_flat` 과 정의가 동일하다.
    Phase 2 의 r_ema 누적기 갱신용 헬퍼.
    """
    r_flat, _, _, _ = _flatten_param_info(model, optimizer)
    return r_flat


def update_r_ema(r_ema, r_t, beta=RT_EMA_BETA):
    """r_ema_t = β · r_ema_{t-1} + (1-β) · r_t   (in-place, +∞ 안전).

    +∞ 가 들어오면 EMA 도 +∞ 가 되지만, build_freeze_masks_budget 안에서 +∞ 를
    `_R_INF_REPLACE` 로 치환해 라벨이 먹게 되어 있어 그대로 둬도 됨.
    """
    r_ema.mul_(beta).add_(r_t, alpha=(1.0 - beta))
    return r_ema


# ========================================
# q persistence score (test30 신규)
# ========================================
def compute_alpha_tau(r_t,
                     mode=ALPHA_TAU_MODE,
                     pct=ALPHA_TAU_DYNAMIC_PCT,
                     fixed=ALPHA_TAU_FIXED):
    """α·τ — 한 step 의 "안정" 임계값을 결정.

    mode='dynamic_pct' : r_t 중 살아있는(=r>0 & 유한) 위치만 모아서 P 분위수.
    mode='fixed'       : 그냥 스칼라 ALPHA_TAU_FIXED.

    반환: float (CPU 스칼라).
    """
    if mode == 'fixed':
        return float(fixed)
    if mode != 'dynamic_pct':
        raise ValueError(f'unknown ALPHA_TAU_MODE: {mode}')
    finite = r_t[torch.isfinite(r_t) & (r_t > 0)]
    if finite.numel() == 0:
        return float('inf')   # 모든 위치가 dead → 모두 안정으로 카운트되지 않게 +∞
    # GPU quantile (큰 텐서면 sample). 11M elements 면 그대로 ok.
    q_val = torch.quantile(finite, q=pct / 100.0)
    return float(q_val.item())


def update_q(q, r_t, alpha_tau, beta=RT_EMA_BETA):
    """q_{p,t} = β · q_{p,t-1} + (1-β) · u_{p,t},   u = 1{r_t > 0 ∧ r_t ≤ α·τ}.

    갈래 2 : g=0 (즉 r_t=0) step 은 카운트에서 제외 → dead/saturated 위치가
            q top-K 의 상위 tier 로 굳어지는 걸 방지.
    """
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f'beta out of range: {beta}')
    alive = (r_t > 0) & torch.isfinite(r_t)
    u = alive & (r_t <= alpha_tau)
    q.mul_(beta).add_(u.to(q.dtype), alpha=(1.0 - beta))
    return q


# ========================================
# Stability Tracker — step 단위 선택 집합 안정성 누적기 (test28 이식)
# ========================================
class StabilityTracker:
    """매 step 의 글로벌 idx_global (K개) 을 받아서:

      (1) 직전 step 과의 Jaccard J_t = |S_t ∩ S_{t-1}| / |S_t ∪ S_{t-1}|  → list
      (2) per-position frozen frequency counter (int32, N)               → tensor
      (3) cumulative-union 크기                                          → list
    """

    def __init__(self, N, K, device, name='?'):
        self.N = int(N)
        self.K = int(K)
        self.device = device
        self.name = name
        self.freq = torch.zeros(N, dtype=torch.int32, device=device)
        self.union_mask = torch.zeros(N, dtype=torch.bool, device=device)
        self._prev = None
        self.jaccard = []
        self.union_size = []
        self.steps = 0
        self.expected_random_jaccard = (K / (2 * N - K)) if N > K else 1.0

    def update(self, idx_global):
        m = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if idx_global is not None and idx_global.numel() > 0:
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

    def freq_normalized(self):
        if self.steps == 0:
            return torch.zeros(self.N, dtype=torch.float32)
        return (self.freq.float() / float(self.steps)).cpu()


def train_freeze_budget_epoch(
    model_fr, optimizer_fr,
    train_loader, epoch,
    freeze_target_fraction=None,
    skip_bn_freeze=None,
    step_losses_fr=None,
    freeze_ratio_step=None,
    nz_freeze_ratio_step=None,
    *,
    mode='raw',          # 'raw' | 'ema_A' | 'ema_B' | 'q' | 'q_pure'
    r_ema_state=None,    # dict {'r_ema': tensor | None}  (mode ∈ {ema_A, ema_B} 에서 필수)
    q_state=None,        # dict {'q': tensor | None}      (mode ∈ {q, q_pure} 에서 필수)
    tracker=None,        # StabilityTracker | None  (옵션, 매 step idx_global 누적)
    alpha_tau_log=None,  # list | None  (q 모드에서 각 step 의 α·τ 기록용)
):
    """예산형 동결 — backup/step/restore 공통.

    mode:
      'raw'   : sort = r_t   ,  tier = r_t        ([A])
      'ema_A' : sort = r_ema ,  tier = r_t        (test29 [E_A], 정렬만 평활)
      'ema_B' : sort = r_ema ,  tier = r_ema      (test29 [E_B], 정렬·티어 모두 평활)
      'q'       : sort = 1-q ,  tier = r_t        ([Q]   dead/BN 후순위)
      'q_pure'  : sort = 1-q ,  tier = all alive  ([QP]  BN 만 후순위, r_t=0 도 freeze 가능)

    q_state['q'] : (N,) float32 텐서.
                  None 이면 첫 step 에 0 텐서로 초기화 → 즉 첫 step 에서 q ≡ 0 →
                  모든 위치가 (1-q)==1 로 동률 → topk 가 임의 K 개를 뽑게 됨.
                  그 step 의 tier 가산이 들어가서 비-BN tier1 안에서 무작위 K 가 뽑힘.

    매 step 끝에서:
      mode∈{q,q_pure}: α·τ → u → q = β·q + (1-β)·u 로 갱신
      mode∈{ema*}    : r_ema = β·r_ema + (1-β)·r_t 로 갱신
    """
    if freeze_target_fraction is None:
        raise ValueError('freeze_target_fraction is required')
    if skip_bn_freeze is None:
        skip_bn_freeze = SKIP_BN_FREEZE
    if mode not in ('raw', 'ema_A', 'ema_B', 'q', 'q_pure'):
        raise ValueError(f'unknown mode: {mode}')
    if mode in ('ema_A', 'ema_B') and r_ema_state is None:
        raise ValueError(f'mode={mode} requires r_ema_state dict.')
    if mode in ('q', 'q_pure') and q_state is None:
        raise ValueError(f'mode={mode} requires q_state dict.')

    model_fr.train()
    fr_run = 0.0
    fr_correct = 0
    fr_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_fr.zero_grad()
        loss_fr = compute_loss(model_fr, inputs, targets)
        loss_fr.backward()

        # ── r_t (raw) 한 번 계산 → 모든 모드에서 재사용
        r_t_now = compute_r_t_flat(model_fr, optimizer_fr)

        if mode == 'raw':
            sort_override = None
            tier_override = None
        elif mode in ('ema_A', 'ema_B'):
            if r_ema_state.get('r_ema') is None:
                r_ema_state['r_ema'] = r_t_now.clone()
            sort_override = r_ema_state['r_ema']
            tier_override = r_t_now if mode == 'ema_A' else r_ema_state['r_ema']
        elif mode == 'q':
            if q_state.get('q') is None:
                q_state['q'] = torch.zeros_like(r_t_now)
            sort_override = (1.0 - q_state['q'])
            tier_override = r_t_now    # 이번 step r_t=0 → dead 후순위
        else:  # mode == 'q_pure'
            if q_state.get('q') is None:
                q_state['q'] = torch.zeros_like(r_t_now)
            sort_override = (1.0 - q_state['q'])
            # tier_src > 0 everywhere → dead tier 없음, BN 만 후순위
            tier_override = torch.ones_like(r_t_now)

        per_layer_idx, K, total_fr, nz_fr, idx_global = build_freeze_masks_budget(
            model_fr, optimizer_fr, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze,
            sort_key_override=sort_override,
            tier_source_override=tier_override,
        )

        if tracker is not None:
            tracker.update(idx_global)

        # backup: 동결 위치 값만 보존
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

        # ── 누적기 갱신 (step 끝났으니 r_t_now 를 흘려보냄)
        if mode in ('ema_A', 'ema_B'):
            update_r_ema(r_ema_state['r_ema'], r_t_now)
        elif mode in ('q', 'q_pure'):
            a_tau = compute_alpha_tau(r_t_now)
            if alpha_tau_log is not None:
                alpha_tau_log.append(a_tau)
            update_q(q_state['q'], r_t_now, a_tau, beta=RT_EMA_BETA)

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


def train_select_only_epoch(
    model_b, optimizer_b,
    train_loader, epoch,
    freeze_target_fraction,
    skip_bn_freeze,
    tracker,
    *,
    mode,                # 'raw' | 'q' | 'q_pure'
    q_state=None,        # mode ∈ {q, q_pure} 일 때 필요
    step_losses=None,
    alpha_tau_log=None,
):
    """시나리오 X-B : freeze 적용 없이 plain Adam step. 매 step "만약 freeze 했다면
    어떤 위치들이 뽑혔을지" 만 build_freeze_masks_budget 으로 계산해서 tracker 에 기록.

    mode='raw'    : sort = r_t, tier = r_t           (A-B)
    mode='q'      : sort = 1-q, tier = r_t           (Q-B)
    mode='q_pure' : sort = 1-q, tier = all alive     (QP-B)

    주의: build_freeze_masks_budget 은 backward 직후 (optimizer.step 전) 에 호출해야
          grad 와 직전 exp_avg 가 살아있어서 [A]/[Q]/[QP] 정의와 일치한다.
    """
    if mode not in ('raw', 'q', 'q_pure'):
        raise ValueError(f'unknown mode: {mode}')
    if mode in ('q', 'q_pure') and q_state is None:
        raise ValueError(f'mode={mode} requires q_state')

    model_b.train()
    b_run = 0.0
    b_correct = 0
    b_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_b.zero_grad()
        loss_b = compute_loss(model_b, inputs, targets)
        loss_b.backward()

        r_t_now = compute_r_t_flat(model_b, optimizer_b)

        if mode == 'raw':
            sort_override = None
            tier_override = None
        elif mode == 'q':
            if q_state.get('q') is None:
                q_state['q'] = torch.zeros_like(r_t_now)
            sort_override = (1.0 - q_state['q'])
            tier_override = r_t_now
        else:  # 'q_pure'
            if q_state.get('q') is None:
                q_state['q'] = torch.zeros_like(r_t_now)
            sort_override = (1.0 - q_state['q'])
            tier_override = torch.ones_like(r_t_now)

        _, _, _, _, idx_global = build_freeze_masks_budget(
            model_b, optimizer_b, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze,
            sort_key_override=sort_override,
            tier_source_override=tier_override,
        )
        tracker.update(idx_global)

        torch.nn.utils.clip_grad_norm_(model_b.parameters(), max_norm=1.0)
        optimizer_b.step()

        if mode in ('q', 'q_pure'):
            a_tau = compute_alpha_tau(r_t_now)
            if alpha_tau_log is not None:
                alpha_tau_log.append(a_tau)
            update_q(q_state['q'], r_t_now, a_tau, beta=RT_EMA_BETA)

        if step_losses is not None:
            step_losses.append(loss_b.item())
        b_run += loss_b.item()

        with torch.no_grad():
            o = model_b(inputs)
            _, pr = o.max(1)
            b_correct += pr.eq(targets).sum().item()
            b_total += targets.size(0)

    n_batches = len(train_loader)
    b_acc = 100. * b_correct / b_total if b_total > 0 else 0.0
    return b_run / n_batches, b_acc


def train_freeze_sign_epoch(
    model_fr, optimizer_fr,
    train_loader, epoch,
    freeze_target_fraction=None,
    skip_bn_freeze=None,
    step_losses_fr=None,
    freeze_ratio_step=None,
    cond_ratio_step=None,
    *,
    sign_mode,           # 'g_flip' | 'm_flip' | 'mg_opp'
    q_state=None,
    sign_state=None,     # {'g_prev': tensor|None, 'm_prev': tensor|None}
    tracker=None,
    alpha_tau_log=None,
    param_list=None,
    offsets_cpu=None,
):
    """q_pure 후보 S_q 중 sign 조건 만족 위치만 freeze (개수 ≤ K)."""
    if freeze_target_fraction is None:
        raise ValueError('freeze_target_fraction is required')
    if skip_bn_freeze is None:
        skip_bn_freeze = SKIP_BN_FREEZE
    if q_state is None or sign_state is None:
        raise ValueError('q_state and sign_state required')
    if sign_mode not in ('g_flip', 'm_flip', 'mg_opp'):
        raise ValueError(f'unknown sign_mode: {sign_mode}')

    if param_list is None or offsets_cpu is None:
        _, _, offsets_cpu, param_list = _flatten_param_info(model_fr, optimizer_fr)

    model_fr.train()
    fr_run = 0.0
    fr_correct = 0
    fr_total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer_fr.zero_grad()
        loss_fr = compute_loss(model_fr, inputs, targets)
        loss_fr.backward()

        r_t_now = compute_r_t_flat(model_fr, optimizer_fr)
        g_t, m_pre = _flatten_g_and_m(model_fr, optimizer_fr)
        g_prev = sign_state.get('g_prev')
        m_prev = sign_state.get('m_prev')

        idx_q, K, total_fr, nz_fr = build_q_candidate_idx(
            model_fr, optimizer_fr, q_state, freeze_target_fraction,
            skip_bn_freeze=skip_bn_freeze,
        )

        idx_freeze = filter_freeze_by_sign(
            idx_q, sign_mode, g_t, g_prev, m_prev, optimizer_fr)

        if cond_ratio_step is not None:
            n_cond = int(idx_freeze.numel()) if idx_freeze is not None else 0
            cond_ratio_step.append(
                n_cond / total_fr * 100.0 if total_fr > 0 else 0.0)

        per_layer_idx = _per_layer_from_global(idx_freeze, param_list, offsets_cpu)

        if tracker is not None:
            tracker.update(idx_freeze)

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
                fr_frozen / total_fr * 100.0 if total_fr > 0 else 0.0)

        torch.nn.utils.clip_grad_norm_(model_fr.parameters(), max_norm=1.0)
        optimizer_fr.step()
        with torch.no_grad():
            for p, idx_dev, saved_vals in saved_fr:
                p.data.view(-1)[idx_dev] = saved_vals

        g_post, m_post = _flatten_g_and_m(model_fr, optimizer_fr)
        sign_state['g_prev'] = g_post.clone()
        sign_state['m_prev'] = m_post.clone()

        a_tau = compute_alpha_tau(r_t_now)
        if alpha_tau_log is not None:
            alpha_tau_log.append(a_tau)
        update_q(q_state['q'], r_t_now, a_tau, beta=RT_EMA_BETA)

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
# test32 : 6 SASO arm freeze 헬퍼
# ========================================
ARM_TAGS_6 = ('A1', 'A2', 'A3', 'B1', 'B2', 'B3')
ARM_DESC = {
    'A1': ' S_q ∩  { g_{t-1}·g_t < 0 }   (기준 A)',
    'A2': ' S_q ∩ ~{ g_{t-1}·g_t < 0 }',
    'A3': '~S_q ∩ ~{ g_{t-1}·g_t < 0 }',
    'B1': ' S_q ∩  { m_{t-1}·g_t < 0 }   (기준 B)',
    'B2': ' S_q ∩ ~{ m_{t-1}·g_t < 0 }',
    'B3': '~S_q ∩ ~{ m_{t-1}·g_t < 0 }',
    'BL': 'baseline (no freeze)',
}


def _random_subsample_idx(idx_global, k, generator):
    """idx_global 의 element 중 무작위 k 개. generator 로 재현성."""
    n = int(idx_global.numel())
    if n <= k:
        return idx_global
    perm = torch.randperm(n, generator=generator, device='cpu')[:k].to(idx_global.device)
    return idx_global[perm]


def build_arm_freeze_indices_6way(
    *, sq_idx_global, sq_mask, g_t, g_prev, m_prev, n_total, generator):
    """매 step 6-arm 의 실제 freeze 인덱스 + 진단 통계 dict 반환.

    Inputs:
      sq_idx_global : (K,)   q_pure top-K idx
      sq_mask       : (N,) bool   sq 멤버십
      g_t, g_prev, m_prev : (N,) float  ; prev 가 None 이면 freeze 없음.
      generator     : torch.Generator   (재현 가능한 random subsample)

    Returns:
      F_dict : {'A1':idx, ..., 'B3':idx}
      stats  : {'n_g':int, 'n_mg':int, 'N_cap':int,
                '|C_i|': {'A1':..,..}, '|F_i|': {'A1':..,..}}
    """
    F_dict = {tag: torch.empty(0, dtype=torch.int64, device=sq_idx_global.device)
              for tag in ARM_TAGS_6}
    stats = {'n_g': 0, 'n_mg': 0, 'N_cap': 0,
             '|C_i|': {t: 0 for t in ARM_TAGS_6},
             '|F_i|': {t: 0 for t in ARM_TAGS_6}}
    if g_prev is None or m_prev is None:
        return F_dict, stats

    cond_g  = (g_prev * g_t) < 0
    cond_mg = (m_prev * g_t) < 0

    n_g  = int((sq_mask & cond_g).sum().item())
    n_mg = int((sq_mask & cond_mg).sum().item())
    N_cap = min(n_g, n_mg)
    stats['n_g']  = n_g
    stats['n_mg'] = n_mg
    stats['N_cap'] = N_cap

    if N_cap == 0:
        for t in ARM_TAGS_6:
            stats['|C_i|'][t] = 0
        return F_dict, stats

    not_sq_mask = ~sq_mask
    cond_pairs = {
        'A1': sq_mask     & cond_g,
        'A2': sq_mask     & (~cond_g),
        'A3': not_sq_mask & (~cond_g),
        'B1': sq_mask     & cond_mg,
        'B2': sq_mask     & (~cond_mg),
        'B3': not_sq_mask & (~cond_mg),
    }
    for tag in ARM_TAGS_6:
        mask = cond_pairs[tag]
        n_c = int(mask.sum().item())
        stats['|C_i|'][tag] = n_c
        if n_c == 0:
            continue
        C_idx = torch.nonzero(mask, as_tuple=False).flatten()
        if n_c <= N_cap:
            F_idx = C_idx
        else:
            F_idx = _random_subsample_idx(C_idx, N_cap, generator)
        F_dict[tag] = F_idx
        stats['|F_i|'][tag] = int(F_idx.numel())
    return F_dict, stats


def _apply_freeze_step_inplace(model, optimizer, idx_freeze,
                                param_list, offsets_cpu):
    """backup → optimizer.step → restore (freeze 위치만 원래 값으로 되돌림)."""
    if idx_freeze is None or idx_freeze.numel() == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        return 0
    per_layer_idx = _per_layer_from_global(idx_freeze, param_list, offsets_cpu)
    saved = []
    n_frozen = 0
    for (_pname, p), idx_local in zip(model.named_parameters(), per_layer_idx):
        nl = int(idx_local.numel())
        n_frozen += nl
        if nl > 0:
            idx_dev = idx_local.to(p.device, non_blocking=True)
            saved.append((p, idx_dev, p.data.view(-1)[idx_dev].clone()))
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    with torch.no_grad():
        for p, idx_dev, vals in saved:
            p.data.view(-1)[idx_dev] = vals
    return n_frozen


def train_freeze_6way_epoch(
    *, model, optimizer, train_loader, epoch,
    arm_tag,                     # 'A1'..'B3' or 'BL'
    freeze_target_fraction,
    skip_bn_freeze,
    q_state,                     # 각 arm 별 dict {'q': None or tensor}
    sign_state,                  # {'g_prev':None|tensor, 'm_prev':None|tensor}
    step_losses, freeze_ratio_step,   # ← 리스트 append
    arm_stats_step=None,         # 리스트 ; 매 step stats dict append
    param_list=None, offsets_cpu=None,
    rng_seed=ARM_SUBSAMPLE_SEED, # 6 arm 동일 seed 로 동기
):
    """한 epoch 학습 — arm_tag 에 맞춘 freeze 규칙 (test32 6-way + BL)."""
    if arm_tag != 'BL':
        if param_list is None or offsets_cpu is None:
            _, _, offsets_cpu, param_list = _flatten_param_info(model, optimizer)
    model.train()
    run = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        loss = compute_loss(model, inputs, targets)
        loss.backward()

        if arm_tag == 'BL':
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if step_losses is not None:
                step_losses.append(loss.item())
            if freeze_ratio_step is not None:
                freeze_ratio_step.append(0.0)
            if arm_stats_step is not None:
                arm_stats_step.append({'n_g': 0, 'n_mg': 0, 'N_cap': 0,
                                       '|C_i|': 0, '|F_i|': 0})
            run += loss.item()
            with torch.no_grad():
                _, pr = model(inputs).max(1)
                correct += pr.eq(targets).sum().item()
                total += targets.size(0)
            continue

        # ── q / sign 신호 계산 ──
        r_t_now = compute_r_t_flat(model, optimizer)
        g_t, m_pre = _flatten_g_and_m(model, optimizer)
        g_prev = sign_state.get('g_prev')
        m_prev = sign_state.get('m_prev')
        N = int(g_t.numel())

        sq_idx, K, total_fr, _ = build_q_candidate_idx(
            model, optimizer, q_state, freeze_target_fraction,
            skip_bn_freeze=skip_bn_freeze,
        )
        sq_mask = torch.zeros(N, dtype=torch.bool, device=g_t.device)
        if sq_idx.numel() > 0:
            sq_mask[sq_idx] = True

        # 6 arm 동일 RNG (step 단위로 재시드 → 6 arm 같은 결과)
        gen = torch.Generator(device='cpu')
        gen.manual_seed(rng_seed + epoch * 10_000_000 + batch_idx)

        F_dict, stats = build_arm_freeze_indices_6way(
            sq_idx_global=sq_idx, sq_mask=sq_mask,
            g_t=g_t, g_prev=g_prev, m_prev=m_prev,
            n_total=N, generator=gen,
        )
        idx_freeze = F_dict[arm_tag]

        n_frozen = _apply_freeze_step_inplace(
            model, optimizer, idx_freeze, param_list, offsets_cpu)

        if freeze_ratio_step is not None:
            freeze_ratio_step.append(
                n_frozen / total_fr * 100.0 if total_fr > 0 else 0.0)
        if arm_stats_step is not None:
            arm_stats_step.append({
                'n_g': stats['n_g'], 'n_mg': stats['n_mg'],
                'N_cap': stats['N_cap'],
                '|C_i|': stats['|C_i|'][arm_tag],
                '|F_i|': stats['|F_i|'][arm_tag],
            })

        # next step 용 g_prev / m_prev
        g_post, m_post = _flatten_g_and_m(model, optimizer)
        sign_state['g_prev'] = g_post.clone()
        sign_state['m_prev'] = m_post.clone()

        # q 갱신
        a_tau = compute_alpha_tau(r_t_now)
        update_q(q_state['q'], r_t_now, a_tau, beta=RT_EMA_BETA)

        if step_losses is not None:
            step_losses.append(loss.item())
        run += loss.item()
        with torch.no_grad():
            _, pr = model(inputs).max(1)
            correct += pr.eq(targets).sum().item()
            total += targets.size(0)

    n_batches = len(train_loader)
    acc = 100.0 * correct / total if total > 0 else 0.0
    return run / n_batches, acc


# ========================================
# Plotting helpers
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
        for path in (
            '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        ):
            if os.path.isfile(path):
                fm.fontManager.addfont(path)
                prop = fm.FontProperties(fname=path)
                plt.rcParams['font.family'] = prop.get_name()
                plt.rcParams['axes.unicode_minus'] = False
                return plt
    except Exception:
        pass
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def plot_train_loss_4way(
    warmup_losses,
    s1_losses, s2_losses, s3_losses, bl_losses,
    out_path,
    freeze_target_fraction=None,
):
    """4-way overlay: S1 / S2 / S3 / BL."""
    plt = _setup_matplotlib()
    n_w = len(warmup_losses)
    lengths = [len(x) for x in (s1_losses, s2_losses, s3_losses, bl_losses)
               if x is not None]
    n_p = max(lengths) if lengths else 0
    if n_w + n_p == 0:
        return
    epochs_all = np.arange(1, n_w + n_p + 1)

    def _cat(w, p): return list(w) + list(p) if p is not None else None

    ft = (freeze_target_fraction if freeze_target_fraction is not None
          else FREEZE_TARGET_FRACTION)
    pct = ft * 100

    series = [
        ('[BL] Baseline (no freeze)',                    bl_losses,  '#1f77b4', '-' ),
        (f'[S1] q∩g flip ({pct:.0f}% pool)',           s1_losses,  '#d62728', '--'),
        (f'[S2] q∩m flip ({pct:.0f}% pool)',           s2_losses,  '#9467bd', '-.'),
        (f'[S3] q∩m·g<0 ({pct:.0f}% pool, β={RT_EMA_BETA})',
                                                        s3_losses,  '#2ca02c', ':'),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(12, 5.5))
    last_vals = {}
    for label, p, color, ls in series:
        ys = _cat(warmup_losses, p)
        if ys is None:
            continue
        xs = epochs_all[:len(ys)]
        ax.plot(xs, ys, color=color, label=label, linewidth=1.8, linestyle=ls)
        last_vals[label.split()[0]] = ys[-1] if ys else float('nan')

    if n_w > 0:
        ax.axvline(n_w, color='gray', linestyle=':', alpha=0.6,
                   label=f'Warmup end (ep{n_w})')
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Train Loss')
    ax.set_title(f'test31  --  4-way comparison (CIFAR10, q pool {pct:.0f}%)')
    ax.legend(loc='best', fontsize=7)
    ax.grid(alpha=0.3)

    last_str = '  '.join(f"{k}={v:.4f}" for k, v in last_vals.items())
    fig.suptitle(f'Same warmup ckpt, Adam lr fixed  |  Last: {last_str}')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---- Stability (6 조합) ----
_STAB_INFO = {
    'S1': {'label': 'S1  q∩g_{t-1}·g_t<0',   'color': '#d62728', 'ls': '-'},
    'S2': {'label': 'S2  q∩m_{t-1}·m_t<0',   'color': '#9467bd', 'ls': '-'},
    'S3': {'label': 'S3  q∩m_{t-1}·g_t<0',   'color': '#2ca02c', 'ls': '-'},
}
_STAB_ORDER = ['S1', 'S2', 'S3']


def plot_stability_jaccard(trackers, out_path, fraction=0.3):
    """4 조합 Jaccard 시계열 overlay (None 인 건 자동 생략).

    trackers : dict[str → StabilityTracker]
    """
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(12, 5.5))

    has_any = False
    for tag in _STAB_ORDER:
        tr = trackers.get(tag)
        if tr is None or not tr.jaccard:
            continue
        info = _STAB_INFO[tag]
        ys = np.asarray(tr.jaccard, dtype=np.float32)
        xs = np.arange(2, 2 + len(ys))
        ax.plot(xs, ys, color=info['color'], linestyle=info['ls'],
                linewidth=1.0, alpha=0.85,
                label=f"{info['label']}   mean={ys.mean():.3f}")
        has_any = True

    if not has_any:
        plt.close(fig)
        return False

    ax.axhline(1.0, color='k', linestyle='--', alpha=0.4,
               label='Quasi-Stationary (J=1)')
    ax.set_xlabel('Global step  (t)')
    ax.set_ylabel(r'Jaccard  $J_t = |S_t \cap S_{t-1}| / |S_t \cup S_{t-1}|$')
    pct = int(round(fraction * 100))
    ax.set_title(f'test31 — step-to-step selection overlap  (3-way, q pool {pct}%)')
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def plot_stability_freq_hist(trackers, out_path, fraction=0.3):
    """4 패널 (또는 활성된 만큼) per-position freq 히스토그램 (log y)."""
    plt = _setup_matplotlib()
    active = [(tag, trackers[tag]) for tag in _STAB_ORDER
              if trackers.get(tag) is not None and trackers[tag].steps > 0]
    if not active:
        return False

    n = len(active)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows),
                              squeeze=False)
    bins = np.linspace(0.0, 1.0, 51)

    for ax, (tag, tr) in zip(axes.flat, active):
        info = _STAB_INFO[tag]
        f = tr.freq_normalized().numpy()
        K = max(1, tr.K)
        rand_e = tr.K / tr.N
        ax.hist(f, bins=bins, color=info['color'], alpha=0.85,
                edgecolor='black', linewidth=0.3, log=True)
        ax.axvline(rand_e, color='k', linestyle=':', alpha=0.7,
                   label=f'random K/N = {rand_e:.3f}')
        f_high = float((f >= 0.9).sum()) / K
        f_any  = float((f >  0  ).sum()) / K
        ax.set_xlabel(r'$f_i$  (fraction of steps in selection set)')
        ax.set_ylabel('# parameters  (log)')
        ax.set_title(f"{info['label']}\n"
                      f"T={tr.steps}  |fi≥0.9|/K={f_high:.3f}  |fi>0|/K={f_any:.2f}")
        ax.set_xlim(-0.02, 1.02)
        ax.legend(loc='upper center', fontsize=9)
        ax.grid(alpha=0.3)

    for ax in axes.flat[len(active):]:
        ax.set_visible(False)

    pct = int(round(fraction * 100))
    fig.suptitle(f'test31 — per-position frozen frequency $f_i$  (3-way, q pool {pct}%)',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def plot_stability_union_growth(trackers, out_path, fraction=0.3):
    """4 조합 cumulative-union growth |∪ S_s| / K."""
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    has_any = False
    K_ref, N_ref = None, None
    for tag in _STAB_ORDER:
        tr = trackers.get(tag)
        if tr is None or not tr.union_size:
            continue
        info = _STAB_INFO[tag]
        ys = np.asarray(tr.union_size, dtype=np.float64) / float(tr.K)
        xs = np.arange(1, 1 + len(ys))
        ax.plot(xs, ys, color=info['color'], linestyle=info['ls'],
                linewidth=1.6,
                label=f"{info['label']}   end={ys[-1]:.2f} × K")
        has_any = True
        K_ref, N_ref = tr.K, tr.N
    if not has_any:
        plt.close(fig)
        return False

    ax.axhline(1.0, color='k', linestyle='--', alpha=0.4,
               label='|∪ S_t| = K (perfect stationary)')
    if N_ref is not None and K_ref:
        ax.axhline(N_ref / K_ref, color='gray', linestyle=':', alpha=0.5,
                   label=f'N/K ≈ {N_ref/K_ref:.2f}  (전체 coverage 상한)')
    ax.set_xlabel('Global step  (t)')
    ax.set_ylabel(r'$|\cup_{s \leq t} S_s| / K$')
    pct = int(round(fraction * 100))
    ax.set_title(f'test31 — cumulative union of selection sets  (3-way, q pool {pct}%)')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def plot_cond_ratio(cond_s1, cond_s2, cond_s3, out_path, fraction=0.3):
    """|S_q ∩ cond_i| / N_total (%) 시계열."""
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(12, 5.0))
    pct = int(round(fraction * 100))
    series = [
        ('S1  q∩g flip', cond_s1, '#d62728', '-'),
        ('S2  q∩m flip', cond_s2, '#9467bd', '-.'),
        ('S3  q∩m·g<0',  cond_s3, '#2ca02c', ':'),
    ]
    has_any = False
    for label, data, color, ls in series:
        if not data:
            continue
        xs = np.arange(1, len(data) + 1)
        ax.plot(xs, data, color=color, linestyle=ls, linewidth=1.5, label=label)
        has_any = True
    if not has_any:
        plt.close(fig)
        return False
    ax.axhline(pct, color='gray', linestyle=':', alpha=0.6,
               label=f'q pool size ≈ {pct}%')
    ax.set_xlabel('Global step (phase 2)')
    ax.set_ylabel(r'$|S_q \cap \mathrm{cond}| / N_{\mathrm{total}}$  (%)')
    ax.set_title(f'test31 — conditional freeze fraction  (q pool {pct}%)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def train_one_step_7way(
    *, x, y, batch_idx, epoch,
    arm_models, arm_opts, arm_q_state, arm_sign_state,
    arm_enabled,
    freeze_target_fraction, skip_bn_freeze,
    arm_step_losses, arm_freeze_ratio_step,
    arm_stats_step, shared_step_stats,   # dict: list per arm  / list of shared dicts
    param_list, offsets_cpu,
    rng_seed=ARM_SUBSAMPLE_SEED,
):
    """test32 step-interleaved: 7 arm 같은 batch 로 forward+backward 한 뒤
    A1·B1 모델 신호로 공유 N_cap 결정, 6 SASO arm 에 같은 cap 적용.

    Args:
      shared_step_stats : list ; 매 step {'n_g','n_mg','N_cap'} append.
    """
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    saso_tags = [t for t in ARM_TAGS_6 if arm_enabled.get(t, False)]

    # ── 1) 모든 활성 arm forward + backward ──
    for tag, model in arm_models.items():
        if not arm_enabled.get(tag, False):
            continue
        opt = arm_opts[tag]
        opt.zero_grad()
        loss = compute_loss(model, x, y)
        loss.backward()
        if arm_step_losses is not None:
            arm_step_losses[tag].append(loss.item())

    # ── 2) SASO arm 별 g_t / m_pre / r_t / Sq ──
    g_t   = {}
    r_t   = {}
    Sq_idx  = {}
    Sq_mask = {}
    K_ref = None
    N_ref = None
    total_fr_ref = None
    for tag in saso_tags:
        model = arm_models[tag]; opt = arm_opts[tag]
        g, _m = _flatten_g_and_m(model, opt)
        g_t[tag] = g
        r_t[tag] = compute_r_t_flat(model, opt)
        # q 초기화
        q_st = arm_q_state[tag]
        if q_st.get('q') is None:
            q_st['q'] = torch.zeros_like(r_t[tag])
        sort_override = (1.0 - q_st['q'])
        tier_override = torch.ones_like(r_t[tag])
        _, K, total_fr, _nz, idx = build_freeze_masks_budget(
            model, opt, freeze_target_fraction,
            skip_bn_first=skip_bn_freeze,
            sort_key_override=sort_override,
            tier_source_override=tier_override,
        )
        Sq_idx[tag] = idx
        N = int(g.numel())
        m = torch.zeros(N, dtype=torch.bool, device=g.device)
        if idx.numel() > 0:
            m[idx] = True
        Sq_mask[tag] = m
        if K_ref is None:
            K_ref, N_ref, total_fr_ref = K, N, total_fr

    # ── 3) 공유 N_cap = min(n_g via A1, n_mg via B1) ──
    n_g = 0
    n_mg = 0
    if 'A1' in arm_models and arm_enabled.get('A1', False):
        g_prev_A1 = arm_sign_state['A1'].get('g_prev')
        if g_prev_A1 is not None and 'A1' in Sq_mask:
            cond = (g_prev_A1 * g_t['A1']) < 0
            n_g = int((Sq_mask['A1'] & cond).sum().item())
    if 'B1' in arm_models and arm_enabled.get('B1', False):
        m_prev_B1 = arm_sign_state['B1'].get('m_prev')
        if m_prev_B1 is not None and 'B1' in Sq_mask:
            cond = (m_prev_B1 * g_t['B1']) < 0
            n_mg = int((Sq_mask['B1'] & cond).sum().item())
    if arm_enabled.get('B1', False) and 'B1' in arm_models:
        N_cap = min(n_g, n_mg)
    else:
        N_cap = n_g
    if shared_step_stats is not None:
        shared_step_stats.append({'n_g': n_g, 'n_mg': n_mg, 'N_cap': N_cap})

    # 공통 RNG (6 arm 동일 seed)
    shared_gen = torch.Generator(device='cpu')
    shared_gen.manual_seed(rng_seed + epoch * 10_000_000 + batch_idx)

    # ── 4) SASO arm 별 freeze 적용 + optimizer.step ──
    for tag in saso_tags:
        model = arm_models[tag]; opt = arm_opts[tag]
        sign_st = arm_sign_state[tag]
        g_prev = sign_st.get('g_prev')
        m_prev = sign_st.get('m_prev')

        idx_freeze = torch.empty(0, dtype=torch.int64, device=g_t[tag].device)
        C_size = 0
        if N_cap > 0 and g_prev is not None and m_prev is not None:
            cond_g  = (g_prev * g_t[tag]) < 0
            cond_mg = (m_prev * g_t[tag]) < 0
            sq_m = Sq_mask[tag]
            not_sq_m = ~sq_m
            if   tag == 'A1': mask_c = sq_m     & cond_g
            elif tag == 'A2': mask_c = sq_m     & (~cond_g)
            elif tag == 'A3': mask_c = not_sq_m & (~cond_g)
            elif tag == 'B1': mask_c = sq_m     & cond_mg
            elif tag == 'B2': mask_c = sq_m     & (~cond_mg)
            elif tag == 'B3': mask_c = not_sq_m & (~cond_mg)
            else: mask_c = torch.zeros_like(sq_m)
            C_idx = torch.nonzero(mask_c, as_tuple=False).flatten()
            C_size = int(C_idx.numel())
            if C_size <= N_cap:
                idx_freeze = C_idx
            else:
                idx_freeze = _random_subsample_idx(C_idx, N_cap, shared_gen)

        n_frozen = _apply_freeze_step_inplace(
            model, opt, idx_freeze, param_list, offsets_cpu)

        if arm_freeze_ratio_step is not None and total_fr_ref:
            arm_freeze_ratio_step[tag].append(
                n_frozen / total_fr_ref * 100.0)
        if arm_stats_step is not None and tag in arm_stats_step:
            arm_stats_step[tag].append({
                'n_g': n_g, 'n_mg': n_mg, 'N_cap': N_cap,
                '|C_i|': C_size,
                '|F_i|': int(idx_freeze.numel()),
            })

        # state 갱신
        g_post, m_post = _flatten_g_and_m(model, opt)
        sign_st['g_prev'] = g_post.clone()
        sign_st['m_prev'] = m_post.clone()
        a_tau = compute_alpha_tau(r_t[tag])
        update_q(arm_q_state[tag]['q'], r_t[tag], a_tau, beta=RT_EMA_BETA)

    # ── 5) BL: plain step (freeze 없음) ──
    if arm_enabled.get('BL', False):
        m_bl = arm_models['BL']; o_bl = arm_opts['BL']
        torch.nn.utils.clip_grad_norm_(m_bl.parameters(), max_norm=1.0)
        o_bl.step()
        if arm_freeze_ratio_step is not None:
            arm_freeze_ratio_step['BL'].append(0.0)


ARM_PLOT_INFO = {
    'A1': {'label': 'A1  Sq ∩ {g flip}',   'color': '#d62728', 'ls': '-' },
    'A2': {'label': 'A2  Sq ∩ ~{g flip}',  'color': '#ff9896', 'ls': '--'},
    'A3': {'label': 'A3  ~Sq ∩ ~{g flip}', 'color': '#8c564b', 'ls': ':' },
    'B1': {'label': 'B1  Sq ∩ {m·g<0}',    'color': '#2ca02c', 'ls': '-' },
    'B2': {'label': 'B2  Sq ∩ ~{m·g<0}',   'color': '#98df8a', 'ls': '--'},
    'B3': {'label': 'B3  ~Sq ∩ ~{m·g<0}',  'color': '#9467bd', 'ls': ':' },
    'BL': {'label': 'BL  Baseline',        'color': '#1f77b4', 'ls': '-' },
}
_ARM_PLOT_ORDER = ('BL', 'A1', 'A2', 'A3', 'B1', 'B2', 'B3')


def plot_train_loss_7way(warmup_losses, arm_train_loss_ep, out_path,
                          freeze_target_fraction=None):
    """7 arm (6 SASO + BL) train loss overlay — warmup + phase2 global epoch."""
    plt = _setup_matplotlib()
    n_w = len(warmup_losses)
    lengths = [len(v) for v in arm_train_loss_ep.values() if v]
    n_p = max(lengths) if lengths else 0
    if n_w + n_p == 0:
        return False
    fig, ax = plt.subplots(figsize=(13, 5.6))
    if n_w:
        xs_w = np.arange(1, n_w + 1)
        ax.plot(xs_w, warmup_losses, color='gray', linestyle='-', linewidth=1.2,
                alpha=0.6, label=f'Warmup ({n_w} ep)')
    for tag in _ARM_PLOT_ORDER:
        ys = arm_train_loss_ep.get(tag)
        if not ys:
            continue
        info = ARM_PLOT_INFO[tag]
        xs = np.arange(n_w + 1, n_w + 1 + len(ys))
        ax.plot(xs, ys, color=info['color'], linestyle=info['ls'],
                linewidth=1.8, label=info['label'])
    if n_w > 0:
        ax.axvline(n_w, color='black', linestyle=':', alpha=0.4)
    pct = int(round((freeze_target_fraction or FREEZE_TARGET_FRACTION) * 100))
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Train Loss (epoch avg)')
    ax.set_title(f'test32 — train loss per epoch  (q pool {pct}%, 3 GG-SASO + BL)')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def plot_test_acc_7way(arm_test_acc_ep, n_warm, out_path,
                        freeze_target_fraction=None):
    """7 arm test accuracy overlay (phase 2 epoch, global epoch 축)."""
    plt = _setup_matplotlib()
    if not any(arm_test_acc_ep.values()):
        return False
    fig, ax = plt.subplots(figsize=(13, 5.6))
    for tag in _ARM_PLOT_ORDER:
        ys = arm_test_acc_ep.get(tag)
        if not ys:
            continue
        info = ARM_PLOT_INFO[tag]
        xs = np.arange(n_warm + 1, n_warm + 1 + len(ys))
        ax.plot(xs, ys, color=info['color'], linestyle=info['ls'],
                linewidth=1.8, marker='o', markersize=3,
                label=f"{info['label']}   last={ys[-1]:.2f}%")
    pct = int(round((freeze_target_fraction or FREEZE_TARGET_FRACTION) * 100))
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title(f'test32 — test accuracy per epoch  (q pool {pct}%, 3 GG-SASO + BL)')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


def plot_freeze_ratio_7way(arm_freeze_ratio_ep, n_warm, out_path,
                            freeze_target_fraction=None):
    """6 SASO arm actual freeze % per epoch (BL 은 0)."""
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(13, 5.0))
    has_any = False
    for tag in _ARM_PLOT_ORDER:
        if tag == 'BL':
            continue
        ys = arm_freeze_ratio_ep.get(tag)
        if not ys:
            continue
        info = ARM_PLOT_INFO[tag]
        xs = np.arange(n_warm + 1, n_warm + 1 + len(ys))
        ax.plot(xs, ys, color=info['color'], linestyle=info['ls'],
                linewidth=1.7, label=info['label'])
        has_any = True
    if not has_any:
        plt.close(fig)
        return False
    pct = int(round((freeze_target_fraction or FREEZE_TARGET_FRACTION) * 100))
    ax.axhline(pct, color='gray', linestyle=':', alpha=0.6,
               label=f'q pool size = {pct}%')
    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('actual freeze / total numel  (%)')
    ax.set_title(f'test32 — actual freeze ratio per epoch  '
                 f'(cap = |Sq∩g flip|)')
    ax.legend(loc='best', fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True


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

    pct_tag = int(round(FREEZE_TARGET_FRACTION * 100))
    print("=" * 80)
    print(f"test32 ({EXPERIMENT_TAG})")
    print(f"  Dataset={DATASET}, Adam(lr={LEARNING_RATE}),  q pool K = round({FREEZE_TARGET_FRACTION}×N) = {pct_tag}%")
    print(f"  arms enabled: A1={RUN_A1} A2={RUN_A2} A3={RUN_A3} "
          f"B1={RUN_B1} B2={RUN_B2} B3={RUN_B3}  BL={RUN_BL}")
    print(f"  β_q={RT_EMA_BETA}  SKIP_BN_FREEZE(q pool)={SKIP_BN_FREEZE}")
    print(f"  ~S_q includes BN (test32 정의)")
    print(f"  Random subsample seed (6 arm 공유) = {ARM_SUBSAMPLE_SEED}")
    print(f"  Test acc evaluated every epoch (CIFAR test split)")
    print("=" * 80)
    print(f"Random Seeds       : {RANDOM_SEEDS}")
    print(f"Warmup ckpt        : save={WARMUP_SAVE}, skip={WARMUP_SKIP}")
    print(f"   search dirs     : {WARMUP_CKPT_SEARCH_DIRS}")
    print(f"Max Total Epochs   : {MAX_TOTAL_EPOCHS}")
    print(f"Use Pretrained     : {USE_PRETRAINED}")
    print("=" * 80)

    all_train_seed_results = []
    all_acc_seed_results = []
    all_freeze_seed_results = []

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
        test_loader = load_test_loader(DATASET, batch_size=TEST_BATCH_SIZE)
        model_config = get_model_config(DATASET)

        # =========================
        # Phase 1: warmup or ckpt load
        # =========================
        if USE_PRETRAINED:
            model = load_pretrained_resnet18(
                num_classes=model_config['num_classes']).to(device)
        else:
            model = ResNet(
                num_classes=model_config['num_classes'],
                input_channels=model_config['input_channels'],
                num_blocks=[2, 2, 2, 2],
            ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                               weight_decay=WEIGHT_DECAY)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: ResNet-18 ({'pretrained' if USE_PRETRAINED else 'random'})  "
              f"params={total_params:,}")

        ckpt_save_path = warmup_ckpt_path(WARMUP_CKPT_DIR, DATASET, random_seed,
                                          USE_PRETRAINED)
        ckpt_load_path = find_existing_warmup_ckpt(DATASET, random_seed,
                                                    USE_PRETRAINED)

        warmup_losses = []
        actual_warmup_epochs = WARMUP_EPOCHS
        L_ema = None
        r_ema_warm = WARMUP_RATE_EMA_INIT
        loaded_from_ckpt = False

        if WARMUP_SKIP and ckpt_load_path is not None:
            print(f"\nPhase 1: SKIPPED -- loading warmup ckpt:")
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
            r_ema_warm = (ckpt.get('r_ema') if ckpt.get('r_ema') is not None
                          else WARMUP_RATE_EMA_INIT)
            loaded_from_ckpt = True
            print(f"  loaded warmup_epochs={actual_warmup_epochs}, "
                  f"last train_loss="
                  f"{warmup_losses[-1] if warmup_losses else float('nan'):.4f}")
        else:
            if WARMUP_SKIP and ckpt_load_path is None:
                print(f"\n  [WARMUP-SKIP] no ckpt found in {WARMUP_CKPT_SEARCH_DIRS}")
                print(f"  -> falling back to running Phase 1 from scratch.")
            if AUTO_WARMUP:
                print(f"\nPhase 1: Warm-up (AUTO EMA, max {MAX_WARMUP_EPOCHS} ep)")
            else:
                print(f"\nPhase 1: Warm-up ({WARMUP_EPOCHS} ep, fixed)")

            wmom, wpmom = {}, {}
            warmup_limit = MAX_WARMUP_EPOCHS if AUTO_WARMUP else WARMUP_EPOCHS
            for epoch in range(warmup_limit):
                print(f"\n[*] Epoch {epoch+1}/{warmup_limit} [WARM-UP]")
                loss, _, wmom, wpmom = train_warmup_epoch(
                    model, optimizer, train_loader, epoch,
                    momentum_dict=wmom, prev_momentum_dict=wpmom,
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
                        r_ema_warm = (WARMUP_RATE_EMA_BETA * r_ema_warm
                                      + (1 - WARMUP_RATE_EMA_BETA) * r_t_warm)
                        print(f"  L_ema={L_ema:.6f} | r(t)={r_t_warm:.6f} | "
                              f"r_ema={r_ema_warm:.6f} (tau={WARMUP_RATE_THRESHOLD})")
                        if (r_ema_warm < WARMUP_RATE_THRESHOLD
                                and (epoch + 1) >= MIN_WARMUP_EPOCHS):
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
                    L_ema=L_ema, r_ema=r_ema_warm,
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
            print(f"[WARN] phase2_epochs={phase2_epochs}; skipping seed.")
            continue

        # =========================
        # 7 모델 (A1, A2, A3, B1, B2, B3, BL) — 동일 warmup snapshot
        # =========================
        def _make_fresh():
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

        arm_enabled = {
            'A1': RUN_A1, 'A2': RUN_A2, 'A3': RUN_A3,
            'B1': RUN_B1, 'B2': RUN_B2, 'B3': RUN_B3,
            'BL': RUN_BL,
        }
        ARM_ORDER = ['A1', 'A2', 'A3', 'B1', 'B2', 'B3', 'BL']
        arm_models = {}
        arm_opts = {}
        for tag in ARM_ORDER:
            if arm_enabled[tag]:
                m, o = _make_fresh()
                arm_models[tag] = m
                arm_opts[tag] = o
        # 각 arm 별 상태
        arm_q_state = {t: {'q': None} for t in ARM_ORDER if t != 'BL'}
        arm_sign_state = {t: {'g_prev': None, 'm_prev': None}
                          for t in ARM_ORDER if t != 'BL'}

        _ref_model = next(iter(arm_models.values()))
        _ref_opt = next(iter(arm_opts.values()))
        N_total = sum(p.numel() for p in _ref_model.parameters())
        K_total = int(round(FREEZE_TARGET_FRACTION * N_total))
        _, _, offsets_cpu, param_list = _flatten_param_info(_ref_model, _ref_opt)

        print(f"  N={N_total:,}  K(q pool)={K_total:,}")
        print(f"  active arms : {list(arm_models.keys())}")

        cur_loader_g = post_warmup_rng['loader_g']

        def _restore_loader_g(state):
            if (state is not None
                    and getattr(train_loader, 'generator', None) is not None):
                train_loader.generator.set_state(state)

        # 학습 기록 컨테이너
        arm_train_loss_ep = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_test_loss_ep  = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_test_acc_ep   = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_step_losses   = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_freeze_ratio_step = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_freeze_ratio_ep   = {t: [] for t in ARM_ORDER if arm_enabled[t]}
        arm_stats_step    = {t: [] for t in ARM_ORDER if arm_enabled[t] and t != 'BL'}
        shared_step_stats = []   # step 별 {'n_g','n_mg','N_cap'}

        # =========================
        # Phase 2 -- step-interleaved (7 모델 같은 batch 동시 학습)
        # =========================
        print("\n" + "=" * 80)
        print(f"Phase 2: 4-model step-interleaved (q pool {pct_tag}%, 3 GG-SASO + BL)")
        print(f"  N_cap = |Sq^A1 ∩ {{g flip}}|")
        print("=" * 80)

        # warmup 직후 loader generator 복원 (시작점 동기화)
        _restore_loader_g(post_warmup_rng['loader_g'])

        for ep_idx in range(phase2_epochs):
            global_epoch = current_warmup_epochs + ep_idx
            print(f"\n{'-'*78}")
            print(f"[Phase 2] ep {ep_idx+1}/{phase2_epochs}  "
                  f"(global {global_epoch+1}/{MAX_TOTAL_EPOCHS})")
            print(f"{'-'*78}")

            for tag in ARM_ORDER:
                if arm_enabled[tag]:
                    arm_models[tag].train()

            ep_start_step = len(shared_step_stats)
            for batch_idx, (x, y) in enumerate(train_loader):
                train_one_step_7way(
                    x=x, y=y, batch_idx=batch_idx, epoch=global_epoch,
                    arm_models=arm_models, arm_opts=arm_opts,
                    arm_q_state=arm_q_state, arm_sign_state=arm_sign_state,
                    arm_enabled=arm_enabled,
                    freeze_target_fraction=FREEZE_TARGET_FRACTION,
                    skip_bn_freeze=SKIP_BN_FREEZE,
                    arm_step_losses=arm_step_losses,
                    arm_freeze_ratio_step=arm_freeze_ratio_step,
                    arm_stats_step=arm_stats_step,
                    shared_step_stats=shared_step_stats,
                    param_list=param_list,
                    offsets_cpu=offsets_cpu,
                    rng_seed=ARM_SUBSAMPLE_SEED,
                )

            # ── epoch 단위 집계 ──
            for tag in ARM_ORDER:
                if not arm_enabled[tag]:
                    continue
                losses_tail = arm_step_losses[tag][-steps_per_epoch:]
                fr_tail = arm_freeze_ratio_step[tag][-steps_per_epoch:]
                ep_loss = float(np.mean(losses_tail)) if losses_tail else 0.0
                ep_fr = float(np.mean(fr_tail)) if fr_tail else 0.0
                arm_train_loss_ep[tag].append(ep_loss)
                arm_freeze_ratio_ep[tag].append(ep_fr)
                acc, tloss = eval_test_acc(arm_models[tag], test_loader)
                arm_test_acc_ep[tag].append(acc)
                arm_test_loss_ep[tag].append(tloss)

            shared_tail = shared_step_stats[ep_start_step:]
            if shared_tail:
                n_g_mean   = np.mean([s['n_g']   for s in shared_tail])
                n_mg_mean  = np.mean([s['n_mg']  for s in shared_tail])
                n_cap_mean = np.mean([s['N_cap'] for s in shared_tail])
            else:
                n_g_mean = n_mg_mean = n_cap_mean = 0.0
            print(f"  N_cap(mean)={n_cap_mean:.0f}   n_g={n_g_mean:.0f}")
            for tag in ARM_ORDER:
                if not arm_enabled[tag]:
                    continue
                print(f"  [{tag}] train_loss={arm_train_loss_ep[tag][-1]:.4f}  "
                      f"test_acc={arm_test_acc_ep[tag][-1]:.2f}%  "
                      f"freeze/total={arm_freeze_ratio_ep[tag][-1]:.2f}%")

        # =========================
        # Outputs : pickle first, then plots (plot 실패해도 pkl 보존)
        # =========================
        init_type = 'pretrained' if USE_PRETRAINED else 'random'
        out_dir = (f"results/{EXPERIMENT_TAG}_4way_adam_{init_type}_"
                   f"{DATASET.lower()}_freeze{pct_tag}pct_seed{random_seed}")
        _ensure_dir(out_dir)

        init_type = 'pretrained' if USE_PRETRAINED else 'random'
        out_dir = (f"results/{EXPERIMENT_TAG}_7way_adam_{init_type}_"
                   f"{DATASET.lower()}_freeze{pct_tag}pct_seed{random_seed}")
        _ensure_dir(out_dir)

        # ── train pkl payload ──
        train_seed = {
            'random_seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'use_pretrained': USE_PRETRAINED,
            'learning_rate': LEARNING_RATE,
            'freeze_target_fraction': FREEZE_TARGET_FRACTION,
            'skip_bn_freeze': SKIP_BN_FREEZE,
            'rt_ema_beta': RT_EMA_BETA,
            'alpha_tau_mode': ALPHA_TAU_MODE,
            'alpha_tau_dynamic_pct': ALPHA_TAU_DYNAMIC_PCT,
            'alpha_tau_fixed': ALPHA_TAU_FIXED,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'steps_per_epoch': steps_per_epoch,
            'warmup_losses': warmup_losses,
            'arms_enabled': {t: arm_enabled[t] for t in ARM_ORDER},
            'train_loss_per_epoch': {t: list(arm_train_loss_ep[t])
                                      for t in arm_train_loss_ep},
            'train_loss_per_step':  {t: list(arm_step_losses[t])
                                      for t in arm_step_losses},
            'freeze_ratio_per_epoch': {t: list(arm_freeze_ratio_ep[t])
                                        for t in arm_freeze_ratio_ep},
            'out_dir': out_dir,
        }
        all_train_seed_results.append(train_seed)

        acc_seed = {
            'random_seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'test_acc_per_epoch':  {t: list(arm_test_acc_ep[t])
                                     for t in arm_test_acc_ep},
            'test_loss_per_epoch': {t: list(arm_test_loss_ep[t])
                                     for t in arm_test_loss_ep},
        }
        all_acc_seed_results.append(acc_seed)

        freeze_seed = {
            'random_seed': random_seed,
            'dataset': DATASET,
            'experiment_tag': EXPERIMENT_TAG,
            'N': N_total, 'K': K_total,
            'freeze_target_fraction': FREEZE_TARGET_FRACTION,
            'warmup_epochs': current_warmup_epochs,
            'phase2_epochs': phase2_epochs,
            'steps_per_epoch': steps_per_epoch,
            'arms': {},
        }
        for tag in arm_stats_step:
            stats_list = arm_stats_step[tag]
            n_g_arr   = np.asarray([s['n_g']  for s in stats_list], dtype=np.int64)
            n_mg_arr  = np.asarray([s['n_mg'] for s in stats_list], dtype=np.int64)
            n_cap_arr = np.asarray([s['N_cap'] for s in stats_list], dtype=np.int64)
            c_arr     = np.asarray([s['|C_i|'] for s in stats_list], dtype=np.int64)
            f_arr     = np.asarray([s['|F_i|'] for s in stats_list], dtype=np.int64)
            freeze_seed['arms'][tag] = {
                'n_g_step':  n_g_arr,
                'n_mg_step': n_mg_arr,
                'N_cap_step': n_cap_arr,
                'C_size_step': c_arr,
                'F_size_step': f_arr,
                'freeze_ratio_step': list(arm_freeze_ratio_step[tag]),
                'freeze_ratio_per_epoch': list(arm_freeze_ratio_ep[tag]),
            }
        all_freeze_seed_results.append(freeze_seed)

        # ── plots ──
        print(f"\n  Saving plots -> {out_dir}/")
        plot_train_loss_7way(
            warmup_losses,
            arm_train_loss_ep,
            os.path.join(out_dir, 'compare_train_loss.png'),
            freeze_target_fraction=FREEZE_TARGET_FRACTION,
        )
        plot_test_acc_7way(
            arm_test_acc_ep,
            current_warmup_epochs,
            os.path.join(out_dir, 'compare_test_acc.png'),
            freeze_target_fraction=FREEZE_TARGET_FRACTION,
        )
        plot_freeze_ratio_7way(
            arm_freeze_ratio_ep,
            current_warmup_epochs,
            os.path.join(out_dir, 'freeze_ratio_per_epoch.png'),
            freeze_target_fraction=FREEZE_TARGET_FRACTION,
        )

        # ── summary print ──
        print("\n" + "=" * 80)
        print(f"Seed {random_seed} summary  (q pool {pct_tag}%)")
        print("-" * 80)
        bl_last_loss = (arm_train_loss_ep['BL'][-1]
                         if arm_enabled['BL'] and arm_train_loss_ep['BL'] else None)
        bl_last_acc = (arm_test_acc_ep['BL'][-1]
                        if arm_enabled['BL'] and arm_test_acc_ep['BL'] else None)
        for tag in ARM_ORDER:
            if not arm_enabled[tag]:
                continue
            tl = arm_train_loss_ep[tag][-1] if arm_train_loss_ep[tag] else float('nan')
            ta = arm_test_acc_ep[tag][-1] if arm_test_acc_ep[tag] else float('nan')
            d_loss = (f"  Δloss={tl - bl_last_loss:+.4f}"
                      if (bl_last_loss is not None and tag != 'BL') else "")
            d_acc = (f"  Δacc={ta - bl_last_acc:+.2f}%"
                     if (bl_last_acc is not None and tag != 'BL') else "")
            print(f"  [{tag}] {ARM_DESC[tag]}")
            print(f"        last train_loss={tl:.4f}{d_loss}   "
                  f"test_acc={ta:.2f}%{d_acc}")
        print("=" * 80)

        for _m in arm_models.values():
            del _m
        arm_models.clear()
        arm_opts.clear()
        torch.cuda.empty_cache()

    # =========================
    # 전체 시드 결과 저장 (3 개 pkl)
    # =========================
    init_type = 'pretrained' if USE_PRETRAINED else 'random'
    train_all = {
        'seeds': RANDOM_SEEDS,
        'dataset': DATASET,
        'experiment_tag': EXPERIMENT_TAG,
        'optimizer': 'Adam',
        'use_pretrained': USE_PRETRAINED,
        'learning_rate': LEARNING_RATE,
        'freeze_target_fraction': FREEZE_TARGET_FRACTION,
        'skip_bn_freeze': SKIP_BN_FREEZE,
        'rt_ema_beta': RT_EMA_BETA,
        'alpha_tau_mode': ALPHA_TAU_MODE,
        'alpha_tau_dynamic_pct': ALPHA_TAU_DYNAMIC_PCT,
        'auto_warmup': AUTO_WARMUP,
        'max_total_epochs': MAX_TOTAL_EPOCHS,
        'arm_desc': ARM_DESC,
        'arm_subsample_seed': ARM_SUBSAMPLE_SEED,
        'results_per_seed': all_train_seed_results,
    }
    acc_all = {
        'seeds': RANDOM_SEEDS,
        'dataset': DATASET,
        'experiment_tag': EXPERIMENT_TAG,
        'arm_desc': ARM_DESC,
        'results_per_seed': all_acc_seed_results,
    }
    freeze_all = {
        'seeds': RANDOM_SEEDS,
        'dataset': DATASET,
        'experiment_tag': EXPERIMENT_TAG,
        'freeze_target_fraction': FREEZE_TARGET_FRACTION,
        'arm_desc': ARM_DESC,
        'results_per_seed': all_freeze_seed_results,
    }

    os.makedirs('results', exist_ok=True)
    train_pkl = (f'results/{EXPERIMENT_TAG}_7way_adam_{init_type}_'
                 f'{DATASET.lower()}_freeze{pct_tag}pct_train_losses_all_seeds.pkl')
    acc_pkl = (f'results/{EXPERIMENT_TAG}_7way_adam_{init_type}_'
               f'{DATASET.lower()}_freeze{pct_tag}pct_test_acc_all_seeds.pkl')
    freeze_pkl = (f'results/{EXPERIMENT_TAG}_7way_adam_{init_type}_'
                  f'{DATASET.lower()}_freeze{pct_tag}pct_freeze_stats_all_seeds.pkl')
    with open(train_pkl, 'wb') as f:
        pickle.dump(train_all, f)
    with open(acc_pkl, 'wb') as f:
        pickle.dump(acc_all, f)
    with open(freeze_pkl, 'wb') as f:
        pickle.dump(freeze_all, f)
    print(f"\nTrain losses pkl   -> {train_pkl}")
    print(f"Test acc pkl       -> {acc_pkl}")
    print(f"Freeze stats pkl   -> {freeze_pkl}")

    print("\n" + "=" * 80)
    print("test32 6-arm SASO + BL run complete.")
    print("=" * 80)
