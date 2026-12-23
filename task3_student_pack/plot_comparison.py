"""Generate Task 3 figures (HMM state structure and 5-period comparison with contrasting cases)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASK3_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK3_DIR.parent
RES_DIR = REPO_ROOT / 'assignment' / 'results' / 'task3' / 'comparison'
FIG_DIR = REPO_ROOT / 'assignment' / 'figures'


def configure_plot() -> None:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 180


def draw_comparison(sparse: pd.DataFrame, curves: pd.DataFrame, out_path: Path) -> None:
    configure_plot()
    by_start = sparse.groupby('start')[['ridge', 'stationary', 'new']].mean()
    n_better = int((by_start['new'] < by_start['ridge']).sum())
    dec_new = float(by_start.loc['11-30', 'new'])

    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.22)

    ax_top = fig.add_subplot(gs[0, :])
    labels = ['春季\n(05/01起)', '夏季\n(07/01起)', '秋季\n(09/01起)', '初冬\n(10/28起)', '官方验证\n(11/30起)']
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax_top.bar(
        x - w, by_start['ridge'], width=w, color='#94a3b8',
        edgecolor='#334155', linewidth=0.6, label='原始基线 Ridge',
    )
    b2 = ax_top.bar(
        x, by_start['stationary'], width=w, color='#f59e0b',
        edgecolor='#b45309', linewidth=0.6, label='无历史平稳对照',
    )
    b3 = ax_top.bar(
        x + w, by_start['new'], width=w, color='#0f766e',
        edgecolor='#134e4a', linewidth=0.6, label='本文最优模型（状态修正相似日）',
    )

    for bars, col in [(b1, '#475569'), (b2, '#b45309'), (b3, '#0f766e')]:
        for bar in bars:
            v = bar.get_height()
            ax_top.text(
                bar.get_x() + bar.get_width() / 2, v + 0.06, f'{v:.3f}%',
                ha='center', va='bottom', fontsize=8.3, color=col,
                fontweight='bold' if col == '#0f766e' else 'normal',
            )

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(labels, fontsize=9.8)
    ax_top.set_ylabel('归一化平均绝对误差 nMAE（%，越低越好）', fontsize=10.0)
    ax_top.set_ylim(0, float(by_start['ridge'].max()) * 1.18)
    ax_top.set_title(
        f'五期多季节不重叠验证（每期 12 例，共 60 例）：{n_better}/5 期优于基线，官方 12 月降至 {dec_new:.3f}%',
        fontsize=11.5, fontweight='bold', pad=10,
    )
    ax_top.grid(axis='y', alpha=0.25)
    ax_top.legend(loc='upper right', frameon=True, fontsize=9.2)

    case_specs = [
        (0, 'B', '2025-12-07', '成功案例：历史先验下调偏高预报'),
        (1, 'C', '2025-12-15', '失败案例：历史与预报一致但同向高估'),
    ]
    hours = np.arange(24, 73) / 4.0
    for col_idx, site, day, subtitle in case_specs:
        ax = fig.add_subplot(gs[1, col_idx])
        b = curves[(curves.site == site) & (curves.day == day)]
        a = sparse[(sparse.site == site) & (sparse.day == day)].iloc[0]

        ax.plot(hours, b['actual'].iloc[24:73], color='#0f172a', linestyle='--', lw=2.2, label='实测功率')
        ax.plot(hours, b['ridge'].iloc[24:73], color='#94a3b8', lw=1.8, label=f'原始基线 Ridge ({a.ridge:.3f}%)')
        ax.plot(
            hours, b['stationary'].iloc[24:73], color='#f59e0b',
            linestyle=':', lw=1.8, label=f'无历史平稳对照 ({a.stationary:.3f}%)',
        )
        ax.plot(hours, b['new'].iloc[24:73], color='#0f766e', lw=2.3, label=f'本文最优模型 ({a.new:.3f}%)')

        ax.set_title(f'{site} 站 {day} | {subtitle}', fontsize=10.5, fontweight='bold')
        ax.set_xlabel('本地时间（仅展示 06:00–18:00 白天时段）', fontsize=9.2)
        if col_idx == 0:
            ax.set_ylabel('发电功率（MW）', fontsize=9.8)
        ax.set_xticks([6, 9, 12, 15, 18])
        ax.set_xticklabels(['06:00', '09:00', '12:00', '15:00', '18:00'], fontsize=9.0)
        ax.set_xlim(6, 18)
        ymax = max(float(b[['actual', 'ridge', 'stationary', 'new']].iloc[24:73].to_numpy().max()), 1.0)
        ax.set_ylim(0, ymax * 1.24)
        ax.grid(alpha=0.25)
        ax.legend(loc='upper right', fontsize=8.3, frameon=True)

    fig.suptitle('第三题：最优模型跨季节对比与典型正反案例分析', fontsize=13.2, fontweight='bold', y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.08)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def draw_hmm_structure(hmm_params: dict, out_path: Path) -> None:
    configure_plot()
    sites = ['A', 'B', 'C']
    state_short = ['低辐照态', '中等波动态', '高辐照态']
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.0), gridspec_kw={'height_ratios': [1.15, 1.0]})

    for col, site in enumerate(sites):
        info = hmm_params[site]
        A = np.array(info['transition_matrix_A'], dtype=float)
        pi_stat = np.array(info['stationary_dist'], dtype=float)
        k_lmd = np.array(info['state_k_lmd_mean'], dtype=float)
        k_nwp = np.array(info['state_k_nwp_mean'], dtype=float)

        ax_h = axes[0, col]
        im = ax_h.imshow(A, vmin=0.0, vmax=0.9, cmap='YlGnBu')
        ax_h.set_xticks([0, 1, 2])
        ax_h.set_yticks([0, 1, 2])
        ax_h.set_xticklabels(state_short, fontsize=9)
        ax_h.set_yticklabels(state_short, fontsize=9)
        ax_h.set_xlabel('次日隐状态', fontsize=9.5)
        if col == 0:
            ax_h.set_ylabel('当日隐状态', fontsize=9.5)
        pi_str = ', '.join(f'{v:.2f}' for v in pi_stat)
        ax_h.set_title(
            f'场站 {site}：状态转移矩阵（平稳分布 {pi_str}）',
            fontsize=10.3, fontweight='bold',
        )
        for i in range(3):
            for j in range(3):
                val = A[i, j]
                ax_h.text(
                    j, i, f'{val:.3f}', ha='center', va='center',
                    color='white' if val > 0.50 else '#0f172a', fontsize=10.2, fontweight='bold',
                )
        if col == 2:
            cax = fig.add_axes([0.925, 0.545, 0.014, 0.325])
            cbar = fig.colorbar(im, cax=cax)
            cbar.set_label('转移概率', fontsize=9.5)

        ax_b = axes[1, col]
        x = np.arange(3)
        w = 0.34
        b1 = ax_b.bar(x - w / 2, k_lmd, width=w, color='#0ea5e9', edgecolor='#0369a1', label='实测相对辐照均值')
        b2 = ax_b.bar(x + w / 2, k_nwp, width=w, color='#f97316', edgecolor='#c2410c', label='预报相对辐照均值')
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2, v + 0.02, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=8.2,
                )
        for i in range(3):
            bias = float(k_nwp[i] - k_lmd[i])
            if abs(bias) < 0.0005:
                bias = 0.0
            sign = '+' if bias > 0 else ''
            ax_b.text(
                x[i], max(k_lmd[i], k_nwp[i]) + 0.095, f'偏差 {sign}{bias:.3f}',
                ha='center', va='bottom', fontsize=7.8,
                color='#b91c1c' if abs(bias) > 0.03 else '#475569',
                fontweight='bold' if abs(bias) > 0.03 else 'normal',
            )
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(state_short, fontsize=9)
        ax_b.set_ylim(0, 1.18)
        if col == 0:
            ax_b.set_ylabel('日相对辐照均值', fontsize=9.5)
        ax_b.set_title(f'场站 {site}：各隐状态实测与预报系统偏差', fontsize=10.3, fontweight='bold')
        ax_b.grid(axis='y', alpha=0.22)
        if col == 0:
            ax_b.legend(loc='upper left', fontsize=8.3)

    fig.suptitle(
        '第三题：三座场站无监督学习得到的 3 状态转移结构与预报偏差规律（低辐照态高估、高辐照态低估）',
        fontsize=12.2, fontweight='bold', y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.895, top=0.885, bottom=0.08, wspace=0.25, hspace=0.40)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(RES_DIR / 'cases.csv')
    sparse = cases[cases['nonoverlap']]
    curves = pd.read_csv(RES_DIR / 'curves_mw.csv')
    hmm_params = json.loads((RES_DIR / 'hmm_params.json').read_text(encoding='utf-8'))

    draw_hmm_structure(hmm_params, FIG_DIR / 'task3_hmm_structure.png')
    draw_comparison(sparse, curves, FIG_DIR / 'task3_comparison.png')
    print(f'Saved figures to {FIG_DIR}')


if __name__ == '__main__':
    main()
