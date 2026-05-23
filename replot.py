"""
저장된 pkl 파일에서 compare_curves.png 재생성.
아래 CONFIG 섹션의 값만 수정하면 됩니다.
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ========================================
# CONFIG — 여기만 수정
# ========================================
PKL_PATH = 'results/test26_cifar10_lrdecay_adam_random_cifar10_seed82_freeze20pct_0522.pkl'

# 그릴 freeze fraction ('all' 이면 pkl 안의 모든 fraction 그림)
TARGET_FRACTION = 'all'   # 예: 0.2  또는  'all'

# x축: None 이면 자동 (예: (0, 70) 또는 None)
XLIM = (10, 60)

# y축: None 이면 자동 (예: (0.5, 2.0) 또는 None)
YLIM = (0.0, 0.4)

# 그림 저장 폴더 (None 이면 각 seed 결과의 out_dir 에 저장)
OUT_DIR = 'results/replot'

# 시드별로 별도 그림 생성 여부 (False 면 평균 곡선 하나만)
PER_SEED = True
# ========================================


def plot_curves(warmup_losses, freeze_losses, baseline_losses, lrdecay_losses,
                out_path, warmup_epochs, freeze_fraction, lr_decay_factor,
                xlim=None, ylim=None, title_suffix=''):

    n_total = len(freeze_losses)
    epochs = np.arange(1, n_total + 1)

    freeze_label = f'Freeze ({int(round(freeze_fraction*100))}% of weights, high-q)'
    lrdecay_label = f'LR Decay (lr×{lr_decay_factor})'

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs[:len(baseline_losses)], baseline_losses,
            color='#1f77b4', label='Baseline', linewidth=1.8)
    ax.plot(epochs[:len(freeze_losses)], freeze_losses,
            color='#d62728', label=freeze_label, linewidth=1.8, linestyle='--')
    ax.plot(epochs[:len(lrdecay_losses)], lrdecay_losses,
            color='#2ca02c', label=lrdecay_label, linewidth=1.8, linestyle='-.')

    if warmup_epochs > 0:
        ax.axvline(warmup_epochs, color='gray', linestyle=':', alpha=0.6,
                   label=f'Warmup end (ep{warmup_epochs})')

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_xlabel('Epoch (global)')
    ax.set_ylabel('Train Loss')
    ax.set_title(f'Train Loss — Freeze vs LR Decay vs Baseline{title_suffix}')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)

    fl = freeze_losses[-1] if freeze_losses else float('nan')
    bl = baseline_losses[-1] if baseline_losses else float('nan')
    cl = lrdecay_losses[-1] if lrdecay_losses else float('nan')
    fig.suptitle(f'Last loss — Freeze: {fl:.4f}  Baseline: {bl:.4f}  LRDecay: {cl:.4f}',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f'  saved → {out_path}')


def main():
    with open(PKL_PATH, 'rb') as f:
        data = pickle.load(f)

    fracs = list(data['results_by_fraction'].keys())
    if TARGET_FRACTION == 'all':
        target_fracs = fracs
    else:
        key = str(TARGET_FRACTION)
        if key not in fracs:
            raise ValueError(f"fraction {TARGET_FRACTION} not in pkl (available: {fracs})")
        target_fracs = [key]

    out_base = OUT_DIR if OUT_DIR else None

    for frac_key in target_fracs:
        seed_results = data['results_by_fraction'][frac_key]
        frac_val = float(frac_key)
        pct = int(round(frac_val * 100))

        if PER_SEED:
            for r in seed_results:
                seed = r['random_seed']
                warmup_ep = r['warmup_epochs']
                lr_decay_factor = r.get('lr_decay_factor', data.get('lr_decay_factor', '?'))

                save_dir = out_base if out_base else r['out_dir']
                fname = f'compare_curves_replot_seed{seed}_f{pct}pct_0522.png'
                out_path = os.path.join(save_dir, fname)

                plot_curves(
                    r['warmup_losses'], r['freeze_losses'],
                    r['baseline_losses'], r['lrdecay_losses'],
                    out_path,
                    warmup_epochs=warmup_ep,
                    freeze_fraction=frac_val,
                    lr_decay_factor=lr_decay_factor,
                    xlim=XLIM, ylim=YLIM,
                    title_suffix=f' | seed={seed}, f={pct}%',
                )
        else:
            # 시드 평균 곡선
            max_len = max(len(r['freeze_losses']) for r in seed_results)

            def mean_curve(key):
                arrays = [r[key] for r in seed_results]
                padded = [a + [a[-1]] * (max_len - len(a)) for a in arrays]
                return list(np.mean(padded, axis=0))

            warmup_ep = seed_results[0]['warmup_epochs']
            lr_decay_factor = seed_results[0].get('lr_decay_factor',
                                                   data.get('lr_decay_factor', '?'))
            save_dir = out_base if out_base else seed_results[0]['out_dir']
            fname = f'compare_curves_replot_mean_f{pct}pct.png'
            out_path = os.path.join(save_dir, fname)

            plot_curves(
                seed_results[0]['warmup_losses'],
                mean_curve('freeze_losses'),
                mean_curve('baseline_losses'),
                mean_curve('lrdecay_losses'),
                out_path,
                warmup_epochs=warmup_ep,
                freeze_fraction=frac_val,
                lr_decay_factor=lr_decay_factor,
                xlim=XLIM, ylim=YLIM,
                title_suffix=f' | mean of {len(seed_results)} seeds, f={pct}%',
            )


if __name__ == '__main__':
    main()
