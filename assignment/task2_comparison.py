"""第二题：多模型、多场景滚动预测对比与典型大误差时段成因分析

实验设计：
1. 选取 5 种代表性预测方法（覆盖统计基线、线性自回归、非线性树模型、带 NWP 的线性模型与深度神经网络）：
   - SeasonalNaive   : 统计季节朴素基线（仅历史功率 y）
   - AutoRidge       : 自动调参线性自回归岭回归（MLForecast，仅历史功率 y）
   - AutoLGBM        : 自动调参非线性梯度提升树（MLForecast，仅历史功率 y）
   - DirectRidgeNWP  : 融合实测气象 H(lmd_*) 与气象预报 F(nwp_*) 的直接多步岭回归
   - AutoNHITS       : 融合实测气象 H(lmd_*) 与气象预报 F(nwp_*) 的多尺度分层插值深度网络
   （同时保留流水线基于验证集逆 MAE 构造的 WeightedEnsemble）

2. 设置两套维度的对比场景（共 4 个子场景），各场景内严格统一 60/20/20 数据划分、预测窗口与指标：
   - 维度一（按天气条件划分，固定日前 24h 预测 h=96, step=96）：
     依据测试窗口日际实测功率波动度 ΔP = mean(|y_t - y_{t-96}|) 的中位数客观二分：
       * 场景 A1：晴稳/日际平稳天气（16 个窗口，1536 个点）
       * 场景 A2：多云/阴雨跨日突变天气（16 个窗口，1536 个点）
   - 维度二（按预测时长划分，统一 60/20/20 时间边界）：
       * 场景 B1：超短期 4 小时滚动预测（h=16, step=16）
       * 场景 B2：日前 24 小时滚动预测（h=96, step=96）

3. 典型大误差时段成因分析：
   结合实测总辐照度 lmd_totalirrad、散射辐照度 lmd_diffuseirrad、NWP 预报辐照度 nwp_globalirrad
   与功率曲线，深入剖析两类核心误差成因：（1）跨日天气突变下的信息缺失过冲；（2）NWP 气象预报自身偏差。

运行方式（在仓库根目录下）：
    uv --directory packages/energy-expert run python ../../assignment/task2_comparison.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ENERGY_EXPERT_DIR = REPO_ROOT / "packages" / "energy-expert"
EXAMPLES_DIR = ENERGY_EXPERT_DIR / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result
from eneygyexpert.tuning import GridTunedWindowModel, direct_ridge_grid
from pvod_split_pipeline import load_station

SEED = 42
INNER_WINDOWS = 5
NUM_SAMPLES = 3


def configure_chinese_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160


def make_nhits_optuna_space(h: int):
    """CPU 友好且带标准化的 AutoNHITS 搜索空间（避免气象量纲差异导致梯度爆炸）。"""

    def _space(trial):
        input_mult = trial.suggest_categorical("input_mult", [2, 3])
        lr = trial.suggest_float("learning_rate", 8e-4, 3e-3, log=True)
        max_steps = trial.suggest_categorical("max_steps", [200, 320])
        width = trial.suggest_categorical("mlp_width", [128, 256])
        return {
            "input_size": input_mult * h,
            "learning_rate": lr,
            "max_steps": max_steps,
            "mlp_units": 3 * [[width, width]],
            "n_pool_kernel_size": [4, 2, 1],
            "n_freq_downsample": [8, 4, 1],
            "batch_size": 32,
            "windows_batch_size": 128,
            "scaler_type": "standard",
            "random_seed": SEED,
        }

    return _space


def build_candidate_models(
    h: int,
    historical: tuple[str, ...],
    future: tuple[str, ...],
    context_length: int = 672,
) -> list:
    direct_candidates = direct_ridge_grid(
        historical_covariate_cols=historical,
        future_covariate_cols=future,
        lags=(4, 16),
        context_lengths=(None,),
        alphas=(1.0, 15.0, 100.0),
        lower_bound=0.0,
    )
    direct_nwp = GridTunedWindowModel(
        direct_candidates,
        alias="DirectRidgeNWP",
        inner_h=h,
        inner_step_size=h,
        seasonality=96,
    )

    nhits = create_model(
        "AutoNHITS",
        h=h,
        season_length=96,
        params=make_nhits_optuna_space(h),
        num_samples=NUM_SAMPLES,
        context_length=context_length,
        historical_covariate_cols=historical,
        future_covariate_cols=future,
        random_seed=SEED,
        trainer_kwargs={"accelerator": "cpu", "devices": 1},
    )

    return [
        create_model("SeasonalNaive", h=h, season_length=96),
        create_model(
            "AutoRidge",
            h=h,
            season_length=96,
            context_length=context_length,
            num_samples=NUM_SAMPLES,
        ),
        create_model(
            "AutoLGBM",
            h=h,
            season_length=96,
            context_length=context_length,
            num_samples=NUM_SAMPLES,
        ),
        direct_nwp,
        nhits,
    ]


def run_horizon_experiment(
    data: ForecastData,
    historical: tuple[str, ...],
    future: tuple[str, ...],
    *,
    h: int,
    step: int,
    out_dir: Path,
):
    dates = pd.DatetimeIndex(sorted(data.history.ds.unique()))
    train_n = int(len(dates) * 0.6)
    context = 672
    min_train_size = max(
        train_n - h - (INNER_WINDOWS - 1) * step,
        context + h,
        3 * h + h + 1,
    )
    models = build_candidate_models(h, historical, future, context_length=context)
    t0 = time.perf_counter()
    result = train_validation_test(
        data,
        models,
        h=h,
        step_size=step,
        min_train_size=min_train_size,
        seasonality=96,
        metric="mae",
        top_k=len(models),
        bounds=(0.0, None),
    )
    elapsed = time.perf_counter() - t0
    save_pipeline_result(result, out_dir)
    print(f"[h={h}, step={step}] Finished in {elapsed:.1f}s (inner_windows={result.inner_n_windows})")
    return result, elapsed


def analyze_weather_scenarios_and_windows(
    frame: pd.DataFrame,
    result_24h,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对 24h 测试集的 32 个完整窗口提取气象特征并客观划分为平稳天气 vs 突变天气场景。"""
    met_df = frame.set_index("ds")
    sn_fc = result_24h.test_results["SeasonalNaive"].forecasts
    origins = sorted(sn_fc["origin"].unique())

    window_rows = []
    for origin in origins:
        sub_sn = sn_fc.loc[sn_fc["origin"] == origin].sort_values("ds")
        ts_index = pd.DatetimeIndex(sub_sn["ds"])
        met_sub = met_df.loc[ts_index]

        # SeasonalNaive 的预测值恰好是前一日对应时刻实测功率 y_{t-96}
        # 因此 |y_t - y_{t-96}| 的均值即为客观的“跨日实测功率跳变幅度 ΔP”
        delta_p = float((sub_sn["y"] - sub_sn["y_pred"]).abs().mean())
        prev_peak = float(sub_sn["y_pred"].max())
        curr_peak = float(sub_sn["y"].max())

        lmd_irrad = met_sub["lmd_totalirrad"].to_numpy(dtype=float)
        nwp_irrad = met_sub["nwp_globalirrad"].to_numpy(dtype=float)
        day_mask = (lmd_irrad > 20.0) | (nwp_irrad > 20.0)
        nwp_irrad_mae = float(np.abs(nwp_irrad - lmd_irrad).mean())
        nwp_irrad_bias = float((nwp_irrad - lmd_irrad).mean())

        row = {
            "origin": str(origin),
            "target_date": str((pd.Timestamp(origin) + pd.Timedelta(hours=12)).date()),
            "delta_p_day": delta_p,
            "prev_peak_power": prev_peak,
            "curr_peak_power": curr_peak,
            "lmd_irrad_mean": float(lmd_irrad.mean()),
            "nwp_irrad_mean": float(nwp_irrad.mean()),
            "nwp_irrad_mae": nwp_irrad_mae,
            "nwp_irrad_bias": nwp_irrad_bias,
            "daytime_points": int(day_mask.sum()),
        }
        for alias, res in result_24h.test_results.items():
            sub_m = res.forecasts.loc[res.forecasts["origin"] == origin]
            row[f"mae_{alias}"] = float(sub_m["absolute_error"].mean())
            row[f"rmse_{alias}"] = float(np.sqrt(sub_m["squared_error"].mean()))
        window_rows.append(row)

    win_df = pd.DataFrame(window_rows)
    median_delta = float(win_df["delta_p_day"].median())
    win_df["weather_scenario"] = np.where(
        win_df["delta_p_day"] <= median_delta,
        "A1_晴稳平稳天气",
        "A2_多云突变天气",
    )

    # 按场景汇总各模型全部预测点的统一 MAE / RMSE / MASE
    scenario_rows = []
    origin_to_scen = dict(zip(pd.to_datetime(win_df["origin"]), win_df["weather_scenario"], strict=True))

    model_order = [
        "SeasonalNaive",
        "AutoRidge",
        "AutoLGBM",
        "DirectRidgeNWP",
        "AutoNHITS",
        "WeightedEnsemble",
    ]
    for scen in ["A1_晴稳平稳天气", "A2_多云突变天气"]:
        for alias in model_order:
            res = result_24h.test_results[alias]
            fc = res.forecasts.copy()
            fc["scen"] = fc["origin"].map(origin_to_scen)
            sub_fc = fc.loc[fc["scen"] == scen]

            sc = res.scores.copy()
            sc["scen"] = sc["origin"].map(origin_to_scen)
            sub_sc = sc.loc[sc["scen"] == scen]

            scenario_rows.append(
                {
                    "scenario": scen,
                    "model": alias,
                    "n_windows": int(sub_fc["origin"].nunique()),
                    "n_points": int(len(sub_fc)),
                    "mae": float(sub_fc["absolute_error"].mean()),
                    "rmse": float(np.sqrt(sub_fc["squared_error"].mean())),
                    "mase": float(sub_sc["mase"].mean()),
                }
            )
    scen_df = pd.DataFrame(scenario_rows)
    return win_df, scen_df


def plot_task2_figures(
    frame: pd.DataFrame,
    result_4h,
    result_24h,
    win_df: pd.DataFrame,
    scen_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    configure_chinese_plot()
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_order = [
        "SeasonalNaive",
        "AutoRidge",
        "AutoLGBM",
        "DirectRidgeNWP",
        "AutoNHITS",
        "WeightedEnsemble",
    ]
    display_names = [
        "SeasonalNaive\n(仅y·统计)",
        "AutoRidge\n(仅y·线性)",
        "AutoLGBM\n(仅y·树模型)",
        "DirectRidgeNWP\n(y+气象·线性)",
        "AutoNHITS\n(y+气象·深度)",
        "WeightedEnsemble\n(加权集成)",
    ]
    colors = {
        "SeasonalNaive": "#94a3b8",
        "AutoRidge": "#60a5fa",
        "AutoLGBM": "#fbbf24",
        "DirectRidgeNWP": "#34d399",
        "AutoNHITS": "#818cf8",
        "WeightedEnsemble": "#f43f5e",
    }

    # 图 2-1：多场景误差对比（左：天气平稳 vs 天气突变；中：超短期4h vs 日前24h；右：预测步长误差曲线）
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.4, 5.8), gridspec_kw={"width_ratios": [1.08, 1.08, 1.0]}
    )

    def _annotate_pair(ax, bars_l, bars_r, raw_l, raw_r, y_cap):
        for bl, br, rl, rr in zip(bars_l, bars_r, raw_l, raw_r, strict=True):
            hl, hr = bl.get_height(), br.get_height()
            close = abs(hl - hr) < 0.06
            yl = hl + 0.014
            yr = hr + 0.014
            xl = bl.get_x() + bl.get_width() / 2
            xr = br.get_x() + br.get_width() / 2
            if close:
                # 高度接近时轻微错开水平位置与垂直高度，避免柱顶数值重叠
                xl -= 0.03
                xr += 0.03
                if hr >= hl:
                    yr += 0.036
                else:
                    yl += 0.036
            for cx, cy, rv in ((xl, yl, rl), (xr, yr, rr)):
                lbl = f"{rv:.3f}↑" if rv > y_cap else f"{rv:.3f}"
                ax.text(
                    cx,
                    cy,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#b91c1c" if rv > y_cap else "#0f172a",
                    fontweight="bold" if rv > y_cap else "normal",
                )

    # 子图 1：天气场景对比
    a1 = scen_df.loc[scen_df["scenario"] == "A1_晴稳平稳天气"].set_index("model")
    a2 = scen_df.loc[scen_df["scenario"] == "A2_多云突变天气"].set_index("model")
    x = np.arange(len(model_order))
    w = 0.36
    y_cap1 = 1.05
    raw_a1 = [float(a1.loc[m, "mae"]) for m in model_order]
    raw_a2 = [float(a2.loc[m, "mae"]) for m in model_order]
    b1 = ax1.bar(
        x - w / 2,
        [min(v, y_cap1) for v in raw_a1],
        width=w,
        color="#38bdf8",
        edgecolor="#0284c7",
        label="场景A1：晴稳平稳天气 (16天)",
    )
    b2 = ax1.bar(
        x + w / 2,
        [min(v, y_cap1) for v in raw_a2],
        width=w,
        color="#fb7185",
        edgecolor="#e11d48",
        label="场景A2：多云/跨日突变天气 (16天)",
    )
    _annotate_pair(ax1, b1, b2, raw_a1, raw_a2, y_cap1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, fontsize=8.0, rotation=24, ha="right", rotation_mode="anchor")
    ax1.set_ylabel("测试集 MAE")
    ax1.set_ylim(0, 1.15)
    ax1.set_title("维度一：不同天气条件下的日前预测误差 (h=96)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.4)

    # 子图 2：预测时长对比（超短期 4h vs 日前 24h，使用 MedianEnsemble 展示鲁棒集成）
    horizon_models = [
        "SeasonalNaive",
        "AutoRidge",
        "AutoLGBM",
        "DirectRidgeNWP",
        "AutoNHITS",
        "MedianEnsemble",
    ]
    horizon_labels = [
        "SeasonalNaive\n(仅y·统计)",
        "AutoRidge\n(仅y·线性)",
        "AutoLGBM\n(仅y·树模型)",
        "DirectRidgeNWP\n(y+气象·线性)",
        "AutoNHITS\n(y+气象·深度)",
        "MedianEnsemble\n(中位数集成)",
    ]
    t4 = pd.concat([r.summary for r in result_4h.test_results.values()], ignore_index=True).set_index("model")
    t24 = pd.concat([r.summary for r in result_24h.test_results.values()], ignore_index=True).set_index("model")
    y_cap2 = 0.95
    raw_t4 = [float(t4.loc[m, "mae"]) for m in horizon_models]
    raw_t24 = [float(t24.loc[m, "mae"]) for m in horizon_models]
    b3 = ax2.bar(
        x - w / 2,
        [min(v, y_cap2) for v in raw_t4],
        width=w,
        color="#a7f3d0",
        edgecolor="#059669",
        label="场景B1：超短期 4h (h=16)",
    )
    b4 = ax2.bar(
        x + w / 2,
        [min(v, y_cap2) for v in raw_t24],
        width=w,
        color="#c4b5fd",
        edgecolor="#6d28d9",
        label="场景B2：日前 24h (h=96)",
    )
    # 给截断的 AutoNHITS 柱体添加斜线纹理以醒目提示截断
    for bar, rv in zip(b3, raw_t4, strict=True):
        if rv > y_cap2:
            bar.set_hatch("//")
    _annotate_pair(ax2, b3, b4, raw_t4, raw_t24, y_cap2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(horizon_labels, fontsize=8.0, rotation=24, ha="right", rotation_mode="anchor")
    ax2.set_ylabel("测试集整体 MAE（截断上限 0.95）")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("维度二：不同预测时长下的整体预测误差", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=8.4)

    # 子图 3：24h 内按预测步长（Lead 1~96）的误差分布（聚焦 4 种核心有效模型对比）
    lead_max = 0.0
    for alias in ["SeasonalNaive", "AutoRidge", "DirectRidgeNWP", "AutoNHITS"]:
        lead_df = result_24h.test_results[alias].by_lead
        lead_max = max(lead_max, float(lead_df["mae"].max()))
        ax3.plot(
            lead_df["lead"] * 0.25,
            lead_df["mae"],
            label=alias,
            color=colors[alias],
            linewidth=2.0,
        )
    ax3.set_xlabel("超前预测时长（小时，起点 17:30 UTC）")
    ax3.set_ylabel("各预测步长平均 MAE")
    ax3.set_ylim(0, max(1.15, float(np.ceil(lead_max * 1.12 * 20) / 20)))
    ax3.set_title("日前 24h 误差随超前步长演变（正午峰值处差异最大）", fontsize=10.8, fontweight="bold")
    ax3.grid(alpha=0.22)
    ax3.legend(loc="upper right", fontsize=8.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(figures_dir / "task2_scenario_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 图 2-2：两类典型大误差时段的“功率曲线 + 实测/预报气象曲线”联立诊断图
    # 案例 1：无 NWP 模型比带 NWP 模型误差高得最多的典型“跨日天气突变日”（体现引入 NWP 的决定性作用）
    win_df = win_df.copy()
    win_df["nwp_gain"] = win_df["mae_AutoRidge"] - win_df[["mae_DirectRidgeNWP", "mae_AutoNHITS"]].min(axis=1)
    case1_row = win_df.sort_values("nwp_gain", ascending=False).iloc[0]

    # 案例 2：带 NWP 的模型（DirectRidgeNWP 与 AutoNHITS 均值）误差最大的窗口（体现 NWP 自身预报失准导致的共同瓶颈）
    win_df["nwp_model_err"] = 0.5 * (win_df["mae_DirectRidgeNWP"] + win_df["mae_AutoNHITS"])
    # 若与 case1 相同则取第二名，确保展示两个互补的典型时段
    sorted_err = win_df.sort_values("nwp_model_err", ascending=False)
    case2_row = (
        sorted_err.iloc[0]
        if sorted_err.iloc[0]["origin"] != case1_row["origin"]
        else sorted_err.iloc[1]
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2), gridspec_kw={"height_ratios": [1.22, 1.0]})
    met_indexed = frame.set_index("ds")

    cases = [
        (
            0,
            case1_row,
            "典型大误差案例 I：跨日“晴转阴”突变（无NWP模型因缺乏未来气象信息严重过冲）",
        ),
        (
            1,
            case2_row,
            "典型大误差案例 II：NWP 气象预报自身失准（预报辐照度偏离实测导致全模型误差升高）",
        ),
    ]

    for col_idx, row_info, col_title in cases:
        origin = pd.Timestamp(row_info["origin"])
        ax_p = axes[0, col_idx]
        ax_m = axes[1, col_idx]

        # 前1天历史 + 当前24h预测窗口
        past_1d = frame.loc[(frame["ds"] > origin - pd.Timedelta(hours=24)) & (frame["ds"] <= origin)].sort_values("ds")
        truth_fc = result_24h.test_results["SeasonalNaive"].forecasts
        sub_truth = truth_fc.loc[truth_fc["origin"] == origin].sort_values("ds")
        horizon_ds = pd.DatetimeIndex(sub_truth["ds"])

        ax_p.plot(
            past_1d["ds"],
            past_1d["y"],
            color="#64748b",
            linewidth=1.4,
            label="前24h已知实测功率",
        )
        ax_p.plot(
            sub_truth["ds"],
            sub_truth["y"],
            color="#0f172a",
            linestyle="--",
            linewidth=2.2,
            label="当日真实功率 (Actual)",
        )

        for alias, lw in [
            ("SeasonalNaive", 1.4),
            ("AutoRidge", 1.6),
            ("AutoLGBM", 1.6),
            ("DirectRidgeNWP", 1.9),
            ("AutoNHITS", 1.9),
        ]:
            sub_m = (
                result_24h.test_results[alias]
                .forecasts.loc[result_24h.test_results[alias].forecasts["origin"] == origin]
                .sort_values("ds")
            )
            m_mae = float(sub_m["absolute_error"].mean())
            ax_p.plot(
                sub_m["ds"],
                sub_m["y_pred"],
                color=colors[alias],
                linewidth=lw,
                label=f"{alias} (MAE={m_mae:.3f})",
            )

        ax_p.axvline(origin, color="#dc2626", linestyle=":", linewidth=1.4)
        ax_p.axvspan(horizon_ds[0], horizon_ds[-1], color="#fef2f2", alpha=0.4)
        ax_p.set_title(col_title, fontsize=10.4, fontweight="bold", pad=56)
        ax_p.set_ylabel("发电功率 (Power)")
        ax_p.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax_p.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax_p.grid(alpha=0.22)
        ax_p.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.025),
            fontsize=7.6,
            ncol=4,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
        )

        # 下排：同步展示前1天 + 预测日24h的实测辐照度 vs NWP 预报辐照度
        full_ds = pd.DatetimeIndex(list(past_1d["ds"]) + list(horizon_ds))
        met_sub = met_indexed.loc[full_ds]
        ax_m.plot(
            met_sub.index,
            met_sub["lmd_totalirrad"],
            color="#0f172a",
            linestyle="--",
            linewidth=1.9,
            label="实测总辐照度 lmd_totalirrad (W/m²)",
        )
        ax_m.plot(
            met_sub.index,
            met_sub["nwp_globalirrad"],
            color="#ef4444",
            linewidth=1.8,
            label="NWP预报全局辐照度 nwp_globalirrad (W/m²)",
        )
        ax_m.fill_between(
            met_sub.index,
            met_sub["lmd_totalirrad"],
            met_sub["nwp_globalirrad"],
            color="#fca5a5",
            alpha=0.28,
            label=f"NWP辐照预报偏差区 (窗口MAE={row_info['nwp_irrad_mae']:.1f} W/m²)",
        )
        ax_m.plot(
            met_sub.index,
            met_sub["lmd_diffuseirrad"],
            color="#0ea5e9",
            linewidth=1.3,
            alpha=0.85,
            label="实测散射辐照度 lmd_diffuseirrad (云层散射指标)",
        )
        ax_m.axvline(origin, color="#dc2626", linestyle=":", linewidth=1.4)
        ax_m.axvspan(horizon_ds[0], horizon_ds[-1], color="#fef2f2", alpha=0.4)
        ax_m.set_ylabel("辐照度 (W/m²)")
        ax_m.set_xlabel(f"时间（预测起点：{origin} UTC）")
        ax_m.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax_m.grid(alpha=0.22)
        ax_m.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            fontsize=8.0,
            ncol=2,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
        )

    fig.tight_layout(h_pad=2.8, w_pad=1.6)
    fig.savefig(figures_dir / "task2_high_error_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def redraw_from_saved(frame: pd.DataFrame, results_dir: Path, figures_dir: Path) -> None:
    """从已落盘的实验 CSV 快速重绘对比与诊断图（无需重复训练神经网络）。"""
    from types import SimpleNamespace

    win_df = pd.read_csv(results_dir / "window_diagnostics_h96.csv")
    scen_df = pd.read_csv(results_dir / "weather_scenario_comparison.csv")
    fc_96 = pd.read_csv(
        results_dir / "h96_day_ahead" / "test_comparison_forecasts.csv",
        parse_dates=["ds", "origin"],
    )
    sc_96 = pd.read_csv(results_dir / "h96_day_ahead" / "test_comparison_scores.csv")
    sc_16 = pd.read_csv(results_dir / "h16_short_term" / "test_comparison_scores.csv")

    res_24h_map = {}
    for alias, sub_f in fc_96.groupby("model"):
        by_lead = sub_f.groupby("lead", as_index=False).agg(mae=("absolute_error", "mean"))
        summary = sc_96.loc[sc_96["model"] == alias].copy()
        res_24h_map[alias] = SimpleNamespace(forecasts=sub_f, by_lead=by_lead, summary=summary)

    res_4h_map = {
        row["model"]: SimpleNamespace(summary=sc_16.loc[sc_16["model"] == row["model"]].copy())
        for _, row in sc_16.iterrows()
    }
    plot_task2_figures(
        frame,
        SimpleNamespace(test_results=res_4h_map),
        SimpleNamespace(test_results=res_24h_map),
        win_df,
        scen_df,
        figures_dir,
    )


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    csv_path = ENERGY_EXPERT_DIR / "dataset" / "PVOD" / "station00.csv"
    results_dir = REPO_ROOT / "assignment" / "results" / "task2"
    figures_dir = REPO_ROOT / "assignment" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    frame = load_station(str(csv_path))
    frame["unique_id"] = "PVOD"

    if "--plot-only" in sys.argv:
        redraw_from_saved(frame, results_dir, figures_dir)
        print("Redrew Task 2 figures from saved CSVs.")
        return
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))

    data = ForecastData(
        frame,
        "15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )

    print(">>> Running Horizon Scenario B2: Day-ahead 24h (h=96, step=96)...")
    result_24h, elapsed_24h = run_horizon_experiment(
        data, historical, future, h=96, step=96, out_dir=results_dir / "h96_day_ahead"
    )

    print(">>> Running Horizon Scenario B1: Ultra-short-term 4h (h=16, step=16)...")
    result_4h, elapsed_4h = run_horizon_experiment(
        data, historical, future, h=16, step=16, out_dir=results_dir / "h16_short_term"
    )

    win_df, scen_df = analyze_weather_scenarios_and_windows(frame, result_24h)
    win_df.to_csv(results_dir / "window_diagnostics_h96.csv", index=False)
    scen_df.to_csv(results_dir / "weather_scenario_comparison.csv", index=False)

    test_4h_df = pd.concat([r.summary for r in result_4h.test_results.values()], ignore_index=True)
    test_4h_df.insert(0, "horizon_scenario", "B1_超短期4h(h=16)")
    test_24h_df = pd.concat([r.summary for r in result_24h.test_results.values()], ignore_index=True)
    test_24h_df.insert(0, "horizon_scenario", "B2_日前24h(h=96)")
    horizon_df = pd.concat([test_4h_df, test_24h_df], ignore_index=True)
    horizon_df.to_csv(results_dir / "horizon_scenario_comparison.csv", index=False)

    plot_task2_figures(frame, result_4h, result_24h, win_df, scen_df, figures_dir)

    summary = {
        "random_seed": SEED,
        "inner_windows": INNER_WINDOWS,
        "num_samples": NUM_SAMPLES,
        "elapsed_seconds": {"h96": round(elapsed_24h, 2), "h16": round(elapsed_4h, 2)},
        "validation_leaderboard_h96": result_24h.leaderboard.sort_values("mae").to_dict("records"),
        "validation_leaderboard_h16": result_4h.leaderboard.sort_values("mae").to_dict("records"),
        "weather_scenario_comparison": scen_df.to_dict("records"),
        "horizon_scenario_comparison": horizon_df.to_dict("records"),
        "top_high_error_windows": win_df.sort_values("mae_AutoRidge", ascending=False)
        .head(5)
        .to_dict("records"),
        "top_nwp_bias_windows": win_df.sort_values("nwp_irrad_mae", ascending=False)
        .head(5)
        .to_dict("records"),
    }
    (results_dir / "task2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Weather Scenario Comparison (h=96) ===")
    print(scen_df.to_string(index=False))
    print("\n=== Horizon Scenario Comparison (h=16 vs h=96) ===")
    print(horizon_df.to_string(index=False))


if __name__ == "__main__":
    main()
