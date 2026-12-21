"""第三题：多季节滚动验证、7 组消融实验、HMM 参数解析与失败案例诊断

实验设计：
1. 在 5 个严格按时间顺序划分的 32 天滚动验证折（共 60 个样本 = 5,760 个预测点）上评估 7 组方法：
   - M0_SeasonalNaive       : 昨日同时刻实测功率
   - M1_BaselineRidge       : 学生包原始单变量 L2 岭回归
   - M2_PhysL2              : 晴空包络 + 温度/平滑物理基（L2 平方损失，无历史）
   - M3_PhysL1_NoHMM        : 晴空包络 + 温度/平滑物理基（L1 绝对误差损失，无历史）
   - M4_RawLag_NoHMM        : M3 + 直接拼接 7 天历史晴空均值（无 HMM 隐状态推理）
   - M5_NWP_Regime_NoMarkov : 三状态 L1 专家混合（仅用 NWP 似然与稳态先验，关闭 7 天前向滤波）
   - M6_Full_HMM_RegimePV   : 直接调用 regime_pv.fit / regime_pv.predict（完整 HMM 前向滤波 +
                              马尔可夫转移 + NWP 贝叶斯融合 + 三状态 L1 专家混合）

2. 导出结构化结果至 assignment/results/task3/：
   - ablation_5folds.csv
   - official_dec_cases.csv
   - hmm_parameters.json
   - task3_summary.json

3. 生成 3 张高清中文可视化图表至 assignment/figures/：
   - task3_hmm_structure.png
   - task3_ablation_multiseason.png
   - task3_case_and_failure_analysis.png

运行方式（在 task3_student_pack 目录下）：
    uv run python experiments_task3.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASK3_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK3_DIR.parent
if str(TASK3_DIR) not in sys.path:
    sys.path.insert(0, str(TASK3_DIR))

import regime_pv as solution  # M0–M6 use the original model API.

SEED = solution.SEED
STATE_NAMES = ["阴雨低辐照态 (S0)", "多云强波动态 (S1)", "晴朗高透射态 (S2)"]
STATE_SHORT = ["S0 阴雨", "S1 多云", "S2 晴朗"]


def configure_chinese_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160


def make_ablation_basis(
    nwp_ghi: np.ndarray,
    nwp_temp: np.ndarray,
    cs_ghi: np.ndarray,
    pi_prior: np.ndarray,
    gamma_post: np.ndarray,
    state_k_means: np.ndarray,
    hist_k7: float,
    variant: str,
) -> np.ndarray:
    """Build physical feature basis corresponding to each ablation variant."""
    g = np.maximum(nwp_ghi, 0.0) / 1000.0
    c = np.maximum(cs_ghi, 0.0) / 1000.0
    g_s3 = solution.smooth_1d(g, 3)
    g_s5 = solution.smooth_1d(g, 5)
    g_ceil = np.minimum(g, c * 1.02)
    g_excess = np.maximum(g - c, 0.0)

    c_day = max(float(c.sum()), 0.1)
    k_day = float(g.sum()) / c_day
    t_c = (nwp_temp - 25.0) / 25.0

    base = [g, g_s3, g_s5, g_ceil, g_excess, c, g**2, g * t_c, c * k_day]
    if variant in ("M2_PhysL2", "M3_PhysL1_NoHMM"):
        return np.column_stack(base)
    if variant == "M4_RawLag_NoHMM":
        return np.column_stack([*base, c * hist_k7])
    k_markov = float(pi_prior @ state_k_means)
    k_bayes = float(gamma_post @ state_k_means)
    return np.column_stack([*base, c * k_markov, c * k_bayes])


def fit_ablation_variant(train_sub: pd.DataFrame, variant: str) -> dict:
    if variant == "M6_Full_HMM_RegimePV":
        return solution.fit(train_sub)

    models = {}
    for site, site_df in train_sub.groupby("site", sort=True):
        df = site_df.sort_values("time").reset_index(drop=True).copy()
        df["date"] = df["time"].dt.floor("D")
        df["slot"] = (df["time"].dt.hour * 4 + df["time"].dt.minute // 15).astype(int)
        cap = float(df["capacity_mw"].iloc[0])
        df["p_norm"] = df["power_mw"].to_numpy(dtype=float) / cap

        if variant == "M1_BaselineRidge":
            x = df["nwp_ghi"].to_numpy(dtype=float) / 1000.0
            y = df["p_norm"].to_numpy(dtype=float)
            models[site] = {"variant": variant, "coef": float((x @ y) / (x @ x + 1.0))}
            continue

        cs_table = solution.fit_solar_clearsky(df, tau=0.96)
        daily = solution.extract_daily_summaries(df, cs_table, has_actuals=True)
        dates = pd.DatetimeIndex(daily["date"])
        X_h_all = daily[["k_lmd", "r_lmd"]].to_numpy(dtype=float)
        X_n_all = daily[["k_nwp", "r_nwp", "k_nwp_noon"]].to_numpy(dtype=float)

        hmm = solution.GaussianHMM3(n_states=3, n_iter=50, min_var=1e-3).fit(
            X_h_all, X_n_all, dates
        )

        _, piv_nwp_g = solution._pivot_matrix(df, "nwp_ghi")
        _, piv_nwp_t = solution._pivot_matrix(df, "nwp_temp")
        _, piv_p = solution._pivot_matrix(df, "p_norm")
        doys = np.clip(dates.day_of_year.to_numpy(dtype=int), 1, 366)

        use_regime_moe = variant == "M5_NWP_Regime_NoMarkov"
        is_l2 = variant == "M2_PhysL2"

        Phi_list, y_list, G_list = [], [], []
        for i in range(7, len(dates)):
            if (dates[i] - dates[i - 7]).days != 7:
                continue
            cs_i = cs_table[int(doys[i])]
            _, pi_p, gam_p = hmm.infer_target_day(
                X_h_all[i - 7 : i], X_n_all[i], use_markov_history=False
            )
            hist_k7 = float(X_h_all[i - 7 : i, 0].mean())
            Phi_d = make_ablation_basis(
                piv_nwp_g[i],
                piv_nwp_t[i],
                cs_i,
                pi_p,
                gam_p,
                hmm.means_hist[:, 0],
                hist_k7,
                variant,
            )
            act = piv_nwp_g[i] > 0.0
            if not np.any(act):
                continue
            Phi_list.append(Phi_d[act])
            y_list.append(piv_p[i, act])
            G_list.append(np.repeat(gam_p[None, :], int(np.sum(act)), axis=0))

        Phi_tr = np.vstack(Phi_list)
        y_tr = np.concatenate(y_list)
        G_tr = np.vstack(G_list)

        m_phi = Phi_tr.mean(axis=0)
        s_phi = np.maximum(Phi_tr.std(axis=0), 1e-6)
        Phi_z = (Phi_tr - m_phi) / s_phi

        if is_l2:
            Xd = np.column_stack([np.ones(len(Phi_z), dtype=float), Phi_z])
            reg = 2.0 * np.eye(Xd.shape[1], dtype=float)
            reg[0, 0] = 0.0
            experts = [np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y_tr)]
        elif use_regime_moe:
            experts = [
                solution.fit_irls_l1(
                    Phi_z, y_tr, sample_weight=G_tr[:, k] + 0.03, l2_reg=1.5, n_iter=20
                )
                for k in range(3)
            ]
        else:
            experts = [solution.fit_irls_l1(Phi_z, y_tr, l2_reg=1.5, n_iter=20)]

        models[site] = {
            "variant": variant,
            "cs_table": cs_table,
            "hmm": hmm,
            "m_phi": m_phi,
            "s_phi": s_phi,
            "experts": experts,
            "use_regime_moe": use_regime_moe,
        }
    return models


def predict_ablation_variant(
    models: dict, history: pd.DataFrame, forecast: pd.DataFrame, variant: str
) -> np.ndarray:
    if variant == "M6_Full_HMM_RegimePV":
        return solution.predict(models, history, forecast)

    site = forecast["site"].iloc[0]
    m = models[site]
    cap = forecast["capacity_mw"].to_numpy(dtype=float)

    if variant == "M1_BaselineRidge":
        return np.clip(m["coef"] * forecast["nwp_ghi"].to_numpy(dtype=float) / 1000.0, 0.0, 1.0) * cap

    fc_times = forecast["time"].to_numpy()
    fc_order = np.argsort(fc_times, kind="mergesort")
    fc_inv = np.empty_like(fc_order)
    fc_inv[fc_order] = np.arange(len(fc_order))

    hist = history.sort_values("time", kind="mergesort").reset_index(drop=True)
    fc = forecast.iloc[fc_order].reset_index(drop=True)

    cs_table = m["cs_table"]
    hmm: solution.GaussianHMM3 = m["hmm"]
    d_hist = solution.extract_daily_summaries(hist, cs_table, has_actuals=True)
    d_fc = solution.extract_daily_summaries(fc, cs_table, has_actuals=False)
    X_h7 = d_hist[["k_lmd", "r_lmd"]].to_numpy(dtype=float)[-7:]
    x_nt = d_fc[["k_nwp", "r_nwp", "k_nwp_noon"]].to_numpy(dtype=float)[0]
    hist_k7 = float(X_h7[:, 0].mean())

    _, pi_p, gam_p = hmm.infer_target_day(X_h7, x_nt, use_markov_history=False)

    doy = int(np.clip(fc["time"].dt.day_of_year.iloc[0], 1, 366))
    slots = (fc["time"].dt.hour * 4 + fc["time"].dt.minute // 15).to_numpy(dtype=int)
    cs_i = cs_table[doy, np.clip(slots, 0, 95)]
    nwp_g = np.nan_to_num(fc["nwp_ghi"].to_numpy(dtype=float), nan=0.0)
    nwp_t = np.nan_to_num(fc["nwp_temp"].to_numpy(dtype=float), nan=20.0)

    Phi_d = make_ablation_basis(
        nwp_g, nwp_t, cs_i, pi_p, gam_p, hmm.means_hist[:, 0], hist_k7, variant
    )
    pred_norm = np.zeros(len(fc), dtype=float)
    act = nwp_g > 0.0
    if np.any(act):
        Phi_z = (Phi_d[act] - m["m_phi"]) / m["s_phi"]
        if m["use_regime_moe"]:
            p_mix = sum(gam_p[k] * solution.predict_irls_l1(m["experts"][k], Phi_z) for k in range(3))
        else:
            p_mix = solution.predict_irls_l1(m["experts"][0], Phi_z)
        pred_norm[act] = np.clip(p_mix, 0.0, 1.0)
    return pred_norm[fc_inv] * cap


def make_32day_cases(df: pd.DataFrame, start_time: pd.Timestamp):
    end_time = start_time + pd.Timedelta(days=32)
    train_sub = df[df["time"] < start_time].copy()
    val_block = df[(df["time"] >= start_time) & (df["time"] < end_time)].copy()
    cases = []
    for site, d in val_block.groupby("site", sort=True):
        d = d.sort_values("time")
        for i in range(4):
            c = d.iloc[i * 768 : (i + 1) * 768]
            cases.append(
                (f"{site}{i+1:02d}", c.iloc[:-96].copy(), c.iloc[-96:, :5].copy(), c.iloc[-96:].copy())
            )
    return train_sub, cases


def collect_case_diagnostics(
    fold_name: str,
    cases: list,
    models_map: dict[str, dict],
) -> tuple[pd.DataFrame, dict]:
    """Compute per-case nMAE for key models plus HMM belief trajectories."""
    rows = []
    traces = {}
    hmm_models = models_map["M6_Full_HMM_RegimePV"]
    for cid, h, f, truth in cases:
        site = f["site"].iloc[0]
        cap = float(truth["capacity_mw"].iloc[0])
        y_true = truth["power_mw"].to_numpy(dtype=float)

        p_naive = h["power_mw"].to_numpy(dtype=float)[-96:]
        p_base = predict_ablation_variant(models_map["M1_BaselineRidge"], h, f, "M1_BaselineRidge")
        p_m3 = predict_ablation_variant(models_map["M3_PhysL1_NoHMM"], h, f, "M3_PhysL1_NoHMM")
        p_m5 = predict_ablation_variant(
            models_map["M5_NWP_Regime_NoMarkov"], h, f, "M5_NWP_Regime_NoMarkov"
        )
        p_hmm = solution.predict(hmm_models, h, f)

        m_site = hmm_models[site]
        cs_table = m_site["cs_table"]
        hmm = m_site["hmm"]
        d_hist = solution.extract_daily_summaries(h, cs_table, has_actuals=True)
        d_fc = solution.extract_daily_summaries(f, cs_table, has_actuals=False)
        d_truth = solution.extract_daily_summaries(truth, cs_table, has_actuals=True)
        X_h7 = d_hist[["k_lmd", "r_lmd"]].to_numpy(dtype=float)[-7:]
        x_nt = d_fc[["k_nwp", "r_nwp", "k_nwp_noon"]].to_numpy(dtype=float)[0]
        alpha_seq, pi_p, gam_p = hmm.infer_target_day(X_h7, x_nt, use_markov_history=True)

        k_lmd_true = float(d_truth["k_lmd"].iloc[0])
        k_nwp_fc = float(d_fc["k_nwp"].iloc[0])
        nmae_naive = float(np.mean(np.abs(p_naive - y_true) / cap) * 100.0)
        nmae_base = float(np.mean(np.abs(p_base - y_true) / cap) * 100.0)
        nmae_m3 = float(np.mean(np.abs(p_m3 - y_true) / cap) * 100.0)
        nmae_m5 = float(np.mean(np.abs(p_m5 - y_true) / cap) * 100.0)
        nmae_hmm = float(np.mean(np.abs(p_hmm - y_true) / cap) * 100.0)

        rows.append(
            {
                "fold": fold_name,
                "case_id": cid,
                "site": site,
                "target_date": str(f["time"].dt.date.iloc[0]),
                "capacity_mw": cap,
                "k_lmd_true": k_lmd_true,
                "k_nwp_fc": k_nwp_fc,
                "nwp_k_error": k_nwp_fc - k_lmd_true,
                "k_hist_last": float(X_h7[-1, 0]),
                "pi_prior_s0": float(pi_p[0]),
                "pi_prior_s1": float(pi_p[1]),
                "pi_prior_s2": float(pi_p[2]),
                "gamma_post_s0": float(gam_p[0]),
                "gamma_post_s1": float(gam_p[1]),
                "gamma_post_s2": float(gam_p[2]),
                "nmae_naive": nmae_naive,
                "nmae_baseline": nmae_base,
                "nmae_m3_nohmmm": nmae_m3,
                "nmae_m5_nomarkov": nmae_m5,
                "nmae_hmm": nmae_hmm,
                "gain_vs_baseline": nmae_base - nmae_hmm,
                "gain_vs_m5": nmae_m5 - nmae_hmm,
            }
        )
        traces[f"{fold_name}:{cid}"] = {
            "times": f["time"].to_numpy(),
            "hist_dates": pd.DatetimeIndex(d_hist["date"]).to_numpy(),
            "hist_k_lmd": d_hist["k_lmd"].to_numpy(dtype=float),
            "y_true": y_true,
            "p_base": p_base,
            "p_m5": p_m5,
            "p_hmm": p_hmm,
            "lmd_ghi": truth["lmd_ghi"].to_numpy(dtype=float),
            "nwp_ghi": truth["nwp_ghi"].to_numpy(dtype=float),
            "alpha_seq": alpha_seq,
            "pi_prior": pi_p,
            "gamma_post": gam_p,
            "cap": cap,
            "k_lmd_true": k_lmd_true,
            "k_nwp_fc": k_nwp_fc,
        }
    return pd.DataFrame(rows), traces


def plot_hmm_structure(full_models: dict, figures_dir: Path) -> dict:
    """图 3-1：A/B/C 三站学习到的马尔可夫转移矩阵热力图 + 实测 vs NWP 晴空指数均值对比。"""
    configure_chinese_plot()
    sites = ["A", "B", "C"]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), gridspec_kw={"height_ratios": [1.15, 1.0]})

    hmm_params = {}
    for col, site in enumerate(sites):
        hmm: solution.GaussianHMM3 = full_models[site]["hmm"]
        A = hmm.A
        m_hist = hmm.means_hist
        m_nwp = hmm.means_nwp

        hmm_params[site] = {
            "stationary_dist": [round(float(x), 4) for x in hmm.pi_stat],
            "transition_matrix_A": [[round(float(v), 4) for v in row] for row in A],
            "means_hist_k_r": [[round(float(v), 4) for v in row] for row in m_hist],
            "means_nwp_k_r_noon": [[round(float(v), 4) for v in row] for row in m_nwp],
        }

        ax_h = axes[0, col]
        im = ax_h.imshow(A, vmin=0.0, vmax=0.9, cmap="YlGnBu")
        ax_h.set_xticks([0, 1, 2])
        ax_h.set_yticks([0, 1, 2])
        ax_h.set_xticklabels(STATE_SHORT, fontsize=9)
        ax_h.set_yticklabels(STATE_SHORT, fontsize=9)
        ax_h.set_xlabel("次日隐状态 $S_t$", fontsize=9.5)
        if col == 0:
            ax_h.set_ylabel("当日隐状态 $S_{t-1}$", fontsize=9.5)
        ax_h.set_title(
            f"场站 {site}：马尔可夫转移矩阵 $A$\n(稳态分布 π = {np.round(hmm.pi_stat, 2)})",
            fontsize=10.5,
            fontweight="bold",
        )
        for i in range(3):
            for j in range(3):
                val = A[i, j]
                txt_color = "white" if val > 0.50 else "#0f172a"
                ax_h.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=10.5, fontweight="bold")
        if col == 2:
            cax = fig.add_axes([0.925, 0.545, 0.014, 0.325])
            cbar = fig.colorbar(im, cax=cax)
            cbar.set_label("转移概率 $P(S_t | S_{t-1})$", fontsize=9.5)

        ax_b = axes[1, col]
        x = np.arange(3)
        w = 0.34
        k_lmd = m_hist[:, 0]
        k_nwp = m_nwp[:, 0]
        b1 = ax_b.bar(x - w / 2, k_lmd, width=w, color="#0ea5e9", edgecolor="#0369a1", label="实测晴空指数 $k_{lmd}$ 均值")
        b2 = ax_b.bar(x + w / 2, k_nwp, width=w, color="#f97316", edgecolor="#c2410c", label="NWP预报晴空指数 $k_{nwp}$ 均值")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.02,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                )
        for i in range(3):
            bias = k_nwp[i] - k_lmd[i]
            sign = "+" if bias >= 0 else ""
            ax_b.text(
                x[i],
                max(k_lmd[i], k_nwp[i]) + 0.095,
                f"偏差{sign}{bias:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#b91c1c" if abs(bias) > 0.03 else "#475569",
                fontweight="bold" if abs(bias) > 0.03 else "normal",
            )
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(STATE_SHORT, fontsize=9)
        ax_b.set_ylim(0, 1.18)
        if col == 0:
            ax_b.set_ylabel("日晴空指数均值", fontsize=9.5)
        ax_b.set_title(f"场站 {site}：各隐态实测 vs NWP 偏差规律", fontsize=10.5, fontweight="bold")
        ax_b.grid(axis="y", alpha=0.22)
        if col == 0:
            ax_b.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "第三题：三座模拟场站通过 Baum-Welch EM 学习到的 3 状态 HMM 结构（阴雨态 NWP 高估、晴朗态 NWP 低估）",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.895, top=0.885, bottom=0.08, wspace=0.25, hspace=0.40)
    fig.savefig(figures_dir / "task3_hmm_structure.png", dpi=180)
    plt.close(fig)
    return hmm_params


def plot_ablation_multiseason(res_df: pd.DataFrame, figures_dir: Path) -> None:
    """图 3-2：全年 5 折均值 & 官方 12 月消融阶梯图 + 分季节对比柱状图。"""
    configure_chinese_plot()
    variants = [
        "M0_SeasonalNaive",
        "M1_BaselineRidge",
        "M2_PhysL2",
        "M3_PhysL1_NoHMM",
        "M4_RawLag_NoHMM",
        "M5_NWP_Regime_NoMarkov",
        "M6_Full_HMM_RegimePV",
    ]
    labels = [
        "M0\nSeasonal\nNaive",
        "M1\n原始基线\nRidge",
        "M2\n物理晴空\nL2",
        "M3\n物理晴空\nL1",
        "M4\nM3+原始7日\n均值(无HMM)",
        "M5\n三态L1专家\n(无马尔可夫)",
        "M6\n完整HMM-\nRegimePV",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    mean_5 = [float(res_df[v].mean()) for v in variants]
    dec_v = [float(res_df.loc["Official_Dec", v]) for v in variants]
    x = np.arange(len(variants))
    w = 0.36
    colors_m5 = ["#94a3b8", "#64748b", "#60a5fa", "#38bdf8", "#f97316", "#818cf8", "#10b981"]
    bars1 = ax1.bar(x - w / 2, mean_5, width=w, color=colors_m5, edgecolor="#0f172a", linewidth=0.7, label="全年 5 折平均 nMAE（60样本）")
    bars2 = ax1.bar(x + w / 2, dec_v, width=w, color=colors_m5, alpha=0.55, hatch="//", edgecolor="#0f172a", linewidth=0.7, label="官方 12 月验证 nMAE（12样本）")

    for bars in (bars1, bars2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.06,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=0,
            )

    delta_m4 = mean_5[4] - mean_5[3]
    red_m1_5 = (mean_5[1] - mean_5[6]) / mean_5[1] * 100.0
    red_m1_dec = (dec_v[1] - dec_v[6]) / dec_v[1] * 100.0
    ax1.annotate(
        f"粗暴滞后反退化\n({delta_m4:+.2f}pp)",
        xy=(4 - w / 2, mean_5[4] + 0.23),
        xytext=(4.0, mean_5[4] + 0.85),
        ha="center",
        fontsize=8.0,
        color="#c2410c",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
    )
    ax1.annotate(
        f"全程最优\n较M1降{red_m1_5:.1f}% / {red_m1_dec:.1f}%",
        xy=(6 - w / 2, mean_5[6] + 0.23),
        xytext=(5.55, mean_5[6] + 1.12),
        ha="center",
        fontsize=8.0,
        color="#047857",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("归一化平均绝对误差 nMAE（%，越低越好）", fontsize=9.8)
    ax1.set_ylim(0, 4.75)
    ax1.set_title("消融实验阶梯对比：各核心模块对 nMAE 的边际贡献", fontsize=11.0, fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.5)

    # 右图：分季节 5 折对比（聚焦关键对照 M0 / M1 / M3 / M5 / M6）
    fold_labels = ["春季\n(5月)", "夏季\n(7月)", "秋季\n(9月)", "初冬\n(10-11月)", "官方验证\n(12月)"]
    xf = np.arange(len(fold_labels))
    wf = 0.16
    key_models = [
        ("M0_SeasonalNaive", "M0 SeasonalNaive", "#94a3b8"),
        ("M1_BaselineRidge", "M1 原始基线 Ridge", "#475569"),
        ("M3_PhysL1_NoHMM", "M3 物理晴空 L1", "#38bdf8"),
        ("M5_NWP_Regime_NoMarkov", "M5 三态专家(无马尔可夫)", "#818cf8"),
        ("M6_Full_HMM_RegimePV", "M6 HMM-RegimePV", "#10b981"),
    ]
    for idx, (key, disp, col) in enumerate(key_models):
        vals = [float(res_df.loc[f, key]) for f in res_df.index]
        offset = (idx - 2) * wf
        b = ax2.bar(xf + offset, vals, width=wf, color=col, edgecolor="#0f172a", linewidth=0.4, label=disp)
        if key in ("M1_BaselineRidge", "M6_Full_HMM_RegimePV"):
            for bar in b:
                v = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.06,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#047857" if key == "M6_Full_HMM_RegimePV" else "#334155",
                    fontweight="bold" if key == "M6_Full_HMM_RegimePV" else "normal",
                )

    ax2.set_xticks(xf)
    ax2.set_xticklabels(fold_labels, fontsize=9.0)
    ax2.set_ylabel("归一化平均绝对误差 nMAE（%）", fontsize=9.8)
    ax2.set_ylim(0, 6.85)
    ax2.set_title("多季节滚动验证（5 折共 60 样本，严守时间因果性）", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(figures_dir / "task3_ablation_multiseason.png", dpi=180)
    plt.close(fig)


def plot_case_and_failure(
    all_cases_df: pd.DataFrame,
    all_traces: dict,
    figures_dir: Path,
) -> tuple[dict, dict]:
    """图 3-3：左栏为 HMM 贝叶斯滤波成功纠偏案例，右栏为官方 12 月最大误差失败案例（Failure Case）。"""
    configure_chinese_plot()

    # 成功案例：优先从官方 12 月选取 HMM 显著优于 Baseline 且优于 M5 的典型样本
    dec_df = all_cases_df.loc[all_cases_df["fold"] == "Official_Dec"].copy()
    succ_candidates = dec_df.loc[(dec_df["gain_vs_baseline"] > 0.3) & (dec_df["gain_vs_m5"] > 0.05)]
    if succ_candidates.empty:
        succ_row = all_cases_df.sort_values("gain_vs_m5", ascending=False).iloc[0]
    else:
        succ_row = succ_candidates.sort_values("gain_vs_baseline", ascending=False).iloc[0]

    # 失败案例：官方 12 月中 HMM nMAE 最高的样本（客观暴露模型瓶颈）
    fail_row = dec_df.sort_values("nmae_hmm", ascending=False).iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.3), gridspec_kw={"height_ratios": [1.25, 1.0]})

    panels = [
        (0, succ_row, "成功案例：HMM 贝叶斯滤波纠偏 NWP 误差"),
        (1, fail_row, "失败案例（官方 12 月最大误差）：突发天气跳变叠加 NWP 失准"),
    ]

    for col, row, title_prefix in panels:
        key = f"{row['fold']}:{row['case_id']}"
        tr = all_traces[key]
        ts = pd.to_datetime(tr["times"])
        ax_p = axes[0, col]
        ax_s = axes[1, col]

        ax_p.plot(ts, tr["y_true"], color="#0f172a", linestyle="--", lw=2.1, label="真实功率 (Ground Truth)")
        ax_p.plot(ts, tr["p_base"], color="#94a3b8", lw=1.6, label=f"M1 原始基线 (nMAE={row['nmae_baseline']:.2f}%)")
        ax_p.plot(ts, tr["p_m5"], color="#818cf8", lw=1.7, label=f"M5 无马尔可夫 (nMAE={row['nmae_m5_nomarkov']:.2f}%)")
        ax_p.plot(ts, tr["p_hmm"], color="#10b981", lw=2.2, label=f"M6 HMM-RegimePV (nMAE={row['nmae_hmm']:.2f}%)")
        ax_p.set_title(
            f"{title_prefix}\n{row['case_id']} | 场站 {row['site']} | 预测日 {row['target_date']} | 装机 {int(row['capacity_mw'])} MW",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_p.set_ylabel("发电功率 (MW)", fontsize=9.5)
        ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax_p.grid(alpha=0.22)
        ax_p.legend(loc="upper right", fontsize=8.0)

        if col == 0:
            # 左下：7 天前向滤波 + 马尔可夫先验 π_t + 贝叶斯后验 γ_t
            x_labels = [f"t-{7-i}" for i in range(7)] + ["先验 π_t", "后验 γ_t"]
            mat = np.vstack([tr["alpha_seq"], tr["pi_prior"][None, :], tr["gamma_post"][None, :]])
            xp = np.arange(len(x_labels))
            colors_s = ["#334155", "#f59e0b", "#0ea5e9"]
            bottom = np.zeros(len(x_labels))
            for k in range(3):
                ax_s.bar(xp, mat[:, k], bottom=bottom, width=0.66, color=colors_s[k], edgecolor="white", linewidth=0.8, label=STATE_NAMES[k])
                bottom += mat[:, k]
            ax_s.axvline(6.5, color="#dc2626", linestyle=":", lw=1.6)
            ax_s.set_xticks(xp)
            ax_s.set_xticklabels(x_labels, fontsize=8.4)
            ax_s.set_ylim(0, 1.08)
            ax_s.set_ylabel("隐状态概率分布", fontsize=9.5)
            ax_s.set_title(
                f"前向滤波与贝叶斯融合：$k_{{nwp}}={tr['k_nwp_fc']:.2f}$ vs 实测 $k_{{lmd}}={tr['k_lmd_true']:.2f}$",
                fontsize=9.8,
                fontweight="bold",
            )
            ax_s.legend(loc="upper left", ncol=3, fontsize=7.6)
            ax_s.grid(axis="y", alpha=0.2)
        else:
            # 右下：实测 vs NWP 辐照度背离诊断（暴露失败根因）
            ax_s.plot(ts, tr["lmd_ghi"], color="#0f172a", linestyle="--", lw=1.9, label=f"实测辐照 lmd_ghi (k={tr['k_lmd_true']:.2f})")
            ax_s.plot(ts, tr["nwp_ghi"], color="#ef4444", lw=1.8, label=f"NWP预报 nwp_ghi (k={tr['k_nwp_fc']:.2f})")
            ax_s.fill_between(ts, tr["lmd_ghi"], tr["nwp_ghi"], color="#fca5a5", alpha=0.35, label=f"预报偏差 (Δk={tr['k_nwp_fc']-tr['k_lmd_true']:+.2f})")
            ax_s.set_ylabel("辐照度 (W/m²)", fontsize=9.5)
            ax_s.set_xlabel(
                f"时刻（历史末日 $k_{{t-1}}={row['k_hist_last']:.2f}$ | 先验 π={np.round(tr['pi_prior'],2)} | 后验 γ={np.round(tr['gamma_post'],2)}）",
                fontsize=8.6,
            )
            ax_s.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
            ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax_s.set_title("失败根因诊断：预测日辐照度与 NWP 预报出现大幅偏离", fontsize=9.8, fontweight="bold")
            ax_s.legend(loc="upper right", fontsize=8.0)
            ax_s.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(figures_dir / "task3_case_and_failure_analysis.png", dpi=180)
    plt.close(fig)

    def _pack(r):
        return {
            "fold": str(r["fold"]),
            "case_id": str(r["case_id"]),
            "site": str(r["site"]),
            "target_date": str(r["target_date"]),
            "k_lmd_true": round(float(r["k_lmd_true"]), 4),
            "k_nwp_fc": round(float(r["k_nwp_fc"]), 4),
            "k_hist_last": round(float(r["k_hist_last"]), 4),
            "nmae_baseline": round(float(r["nmae_baseline"]), 4),
            "nmae_m5_nomarkov": round(float(r["nmae_m5_nomarkov"]), 4),
            "nmae_hmm": round(float(r["nmae_hmm"]), 4),
            "gain_vs_baseline": round(float(r["gain_vs_baseline"]), 4),
        }

    return _pack(succ_row), _pack(fail_row)


def main() -> None:
    t_total = time.perf_counter()
    results_dir = REPO_ROOT / "assignment" / "results" / "task3"
    figures_dir = REPO_ROOT / "assignment" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TASK3_DIR / "train.csv", parse_dates=["time"])
    variants = [
        "M1_BaselineRidge",
        "M2_PhysL2",
        "M3_PhysL1_NoHMM",
        "M4_RawLag_NoHMM",
        "M5_NWP_Regime_NoMarkov",
        "M6_Full_HMM_RegimePV",
    ]
    folds = [
        ("Spring_May", pd.Timestamp("2025-05-01")),
        ("Summer_Jul", pd.Timestamp("2025-07-01")),
        ("Autumn_Sep", pd.Timestamp("2025-09-01")),
        ("EarlyWinter_Oct28", pd.Timestamp("2025-10-28")),
        ("Official_Dec", df["time"].min() + pd.Timedelta(days=365 - 32)),
    ]

    fold_rows = []
    case_dfs = []
    all_traces = {}
    dec_models_map = None

    for name, st in folds:
        t0 = time.perf_counter()
        tr_sub, cases = make_32day_cases(df, st)
        sc = {"fold": name}
        naive_losses = [
            np.abs(h["power_mw"].to_numpy(dtype=float)[-96:] - truth["power_mw"].to_numpy(dtype=float))
            / truth["capacity_mw"].to_numpy(dtype=float)
            for _, h, _, truth in cases
        ]
        sc["M0_SeasonalNaive"] = float(np.mean(naive_losses) * 100.0)

        models_map = {}
        for var in variants:
            mods = fit_ablation_variant(tr_sub, var)
            models_map[var] = mods
            losses = [
                np.abs(predict_ablation_variant(mods, h, f, var) - truth["power_mw"].to_numpy(dtype=float))
                / truth["capacity_mw"].to_numpy(dtype=float)
                for _, h, f, truth in cases
            ]
            sc[var] = float(np.mean(losses) * 100.0)

        fold_rows.append(sc)
        cdf, traces = collect_case_diagnostics(name, cases, models_map)
        case_dfs.append(cdf)
        all_traces.update(traces)
        if name == "Official_Dec":
            dec_models_map = models_map
        print(
            f"[{name}] ({time.perf_counter()-t0:.2f}s) | "
            f"M0={sc['M0_SeasonalNaive']:.4f}% M1={sc['M1_BaselineRidge']:.4f}% "
            f"M3={sc['M3_PhysL1_NoHMM']:.4f}% M5={sc['M5_NWP_Regime_NoMarkov']:.4f}% "
            f"M6={sc['M6_Full_HMM_RegimePV']:.4f}%",
            flush=True,
        )

    res_df = pd.DataFrame(fold_rows).set_index("fold")
    res_df.to_csv(results_dir / "ablation_5folds.csv")

    all_cases_df = pd.concat(case_dfs, ignore_index=True)
    dec_cases_df = all_cases_df.loc[all_cases_df["fold"] == "Official_Dec"].copy()
    dec_cases_df.to_csv(results_dir / "official_dec_cases.csv", index=False)

    # Full-year HMM parameters fitted on complete public train.csv (mirroring offline blind-test fit)
    full_models = solution.fit(df)
    hmm_params = plot_hmm_structure(full_models, figures_dir)
    (results_dir / "hmm_parameters.json").write_text(
        json.dumps(hmm_params, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_ablation_multiseason(res_df, figures_dir)
    succ_info, fail_info = plot_case_and_failure(all_cases_df, all_traces, figures_dir)

    # Per-site official Dec breakdown
    dec_site_summary = (
        dec_cases_df.groupby("site")[
            ["nmae_naive", "nmae_baseline", "nmae_m3_nohmmm", "nmae_m5_nomarkov", "nmae_hmm"]
        ]
        .mean()
        .round(4)
        .to_dict("index")
    )

    summary = {
        "random_seed": SEED,
        "total_elapsed_seconds": round(time.perf_counter() - t_total, 2),
        "ablation_5folds": res_df.round(4).to_dict("index"),
        "mean_4seasons_jan_nov": res_df.iloc[:4].mean().round(4).to_dict(),
        "mean_5folds_all_60cases": res_df.mean().round(4).to_dict(),
        "official_dec_by_site": dec_site_summary,
        "hmm_parameters_full_train": hmm_params,
        "success_case": succ_info,
        "failure_case": fail_info,
        "runtime_note": "Pure NumPy/Pandas solution.py — zero scipy/sklearn dependencies required at inference.",
    }
    (results_dir / "task3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== Task 3 Experiments Complete in {time.perf_counter() - t_total:.2f}s ===")
    print(res_df.round(4).to_string())
    print("\n5-Fold Mean (60 cases):")
    print(res_df.mean().round(4).to_string())
    print("\nOfficial Dec per-site nMAE (%):")
    print(pd.DataFrame(dec_site_summary).T.to_string())
    print("\nSuccess Case:", succ_info)
    print("Failure Case:", fail_info)


if __name__ == "__main__":
    main()
