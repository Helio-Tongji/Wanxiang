"""第二题：多模型、多场景滚动预测对比与典型大误差时段成因分析

实验设计：
1. 选取 5 种代表性预测方法（覆盖统计基线、线性自回归、非线性树模型、带 NWP 的线性模型与深度神经网络），
   外加基于验证集构造的 2 种预测级集成（WeightedEnsemble、MedianEnsemble），共 7 种参评方法：
   - SeasonalNaive   : 统计季节朴素基线（仅历史功率 y）
   - AutoRidge       : 自动调参线性自回归岭回归（MLForecast，仅历史功率 y）
   - AutoLGBM        : 自动调参非线性梯度提升树（MLForecast，仅历史功率 y）
   - DirectRidgeNWP  : 融合实测气象 H(lmd_*) 与气象预报 F(nwp_*) 的直接多步岭回归
   - AutoNHITS       : 融合实测气象 H(lmd_*) 与气象预报 F(nwp_*) 的多尺度分层插值深度网络

2. 设置两套维度的对比场景（共 4 个子场景），各场景内严格统一 60/20/20 数据划分、预测窗口与指标：
   - 维度一（按物理天气条件划分，固定日前 24h 预测 h=96, step=96）：
     数据质检表明 station00.csv 的 lmd_diffuseirrad 在 5–6 月测试期存在明显的遮光环季节性失准
     （晴天比值反常升至 0.85–0.91，与实测总辐照度呈 +0.842 反转正相关），且 lmd_totalirrad 具有
     倾斜阵列面（POA）几何特征、夜间存在零漂。因此采用美国桑迪亚国家实验室（Sandia）标准
     白天双指标体系（Stein, Hansen & Reno, 2012, SAND2012-2088C）：基于同季节（5–6 月）
     lmd_totalirrad 构造同几何口径经验晴空参考曲线 G_clear(t)，仅在白天高辐照时段
     （G_clear > 50 W/m²，每天 52 点）计算晴空指数 Kt* 与波动性指数 VI，完全独立于功率与模型误差：
       * 场景 A1：晴朗平稳天气（Kt* >= 0.80 且 VI <= 1.50；14 个窗口，1,344 个点）
       * 场景 A2：多云/阴雨波动天气（Kt* < 0.80 或 VI > 1.50；18 个窗口，1,728 个点）
   - 维度二（按预测时长划分，统一 60/20/20 时间边界）：
       * 场景 B1：超短期 4 小时滚动预测（h=16, step=16）
       * 场景 B2：日前 24 小时滚动预测（h=96, step=96）

3. 典型大误差时段成因分析：
   结合实测总辐照度 lmd_totalirrad、同口径经验晴空参考曲线 G_clear、NWP 预报辐照度 nwp_globalirrad
   与功率曲线，深入剖析两类核心误差成因：（1）跨日天气突变下的信息缺失过冲；（2）NWP 气象预报自身偏差。

运行方式（在仓库根目录下）：
    # 完整训练与评估（CPU 上约需 33 分钟，h=96 约 20 分钟、h=16 约 13 分钟）：
    uv --directory packages/energy-expert run python ../../assignment/task2_comparison.py
    # 基于已保存的滚动预测结果重新执行物理天气分组、更新 CSV/JSON 并重绘图（< 3 秒）：
    uv --directory packages/energy-expert run python ../../assignment/task2_comparison.py --reanalyze
    # 仅基于已保存的场景表快速重绘图表（< 2 秒）：
    uv --directory packages/energy-expert run python ../../assignment/task2_comparison.py --plot-only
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
INNER_WINDOWS_24H = 14       # 日前 24h (h=96, inner_step=96): 覆盖 14.0 天
INNER_STEP_24H = 96
INNER_WINDOWS_4H = 18        # 超短期 4h (h=16, inner_step=80=20h): 覆盖 14.3 天，且均匀遍历全部 6 个 4h 日内相位各 3 次
INNER_STEP_4H = 80
ML_NUM_SAMPLES = 30
NEURAL_NUM_SAMPLES = 3

# Sandia 白天 (Kt*, VI) 物理天气场景划分参数（Stein, Hansen & Reno, 2012, SAND2012-2088C）
CLEAR_SKY_SEASON_START = "2019-05-01"
CLEAR_SKY_DAYTIME_THRESHOLD = 50.0  # 仅在白天高辐照时段 G_clear > 50 W/m² 计算，排除夜间零漂与晨昏误差
CLEAR_SKY_KT_THRESHOLD = 0.80       # 晴朗平稳天气的白天能量加权晴空指数下限
CLEAR_SKY_VI_THRESHOLD = 1.50       # 晴朗平稳天气的 Sandia 波动性指数上限
SCENARIO_A1 = "A1_晴朗平稳天气"
SCENARIO_A2 = "A2_多云阴雨波动"


def configure_chinese_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160


def make_nhits_optuna_space(h: int):
    """CPU 友好且带标准化的 AutoNHITS 搜索空间（保证历史回看至少覆盖 1 个完整日周期 96 步=24h）。"""

    input_sizes = [max(96, 2 * h), max(192, 3 * h)]

    def _space(trial):
        input_size = trial.suggest_categorical("input_size", input_sizes)
        lr = trial.suggest_float("learning_rate", 8e-4, 3e-3, log=True)
        max_steps = trial.suggest_categorical("max_steps", [200, 320])
        width = trial.suggest_categorical("mlp_width", [128, 256])
        return {
            "input_size": input_size,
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
        lags=(4, 16, 96),
        context_lengths=(None,),
        alphas=(1.0, 15.0, 100.0, 500.0),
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
        num_samples=NEURAL_NUM_SAMPLES,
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
            num_samples=ML_NUM_SAMPLES,
        ),
        create_model(
            "AutoLGBM",
            h=h,
            season_length=96,
            context_length=context_length,
            num_samples=ML_NUM_SAMPLES,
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
    inner_windows: int,
    inner_step: int,
    out_dir: Path,
):
    dates = pd.DatetimeIndex(sorted(data.history.ds.unique()))
    train_n = int(len(dates) * 0.6)
    context = 672
    min_train_size = max(
        train_n - h - (inner_windows - 1) * inner_step,
        context + h,
        max(192, 3 * h) + h + 1,
    )
    models = build_candidate_models(h, historical, future, context_length=context)
    t0 = time.perf_counter()
    result = train_validation_test(
        data,
        models,
        h=h,
        step_size=step,
        inner_step_size=inner_step,
        min_train_size=min_train_size,
        seasonality=96,
        metric="mae",
        top_k=len(models),
        bounds=(0.0, None),
    )
    elapsed = time.perf_counter() - t0
    save_pipeline_result(result, out_dir)
    print(
        f"[h={h}, step={step}] Finished in {elapsed:.1f}s "
        f"(inner_windows={result.inner_n_windows}, inner_step={inner_step})"
    )
    return result, elapsed


def build_empirical_clearsky_curve(
    frame: pd.DataFrame,
    season_start: str = CLEAR_SKY_SEASON_START,
) -> pd.Series:
    """基于同季节实测 lmd_totalirrad 构造同几何口径的经验晴空参考曲线 G_clear(slot)。

    采用 15 分钟时刻 95% 分位 + 5 点居中滑动平均构造平滑晴空包络。由于与观测值来自同一台站
    同一传感器，无论原始传感器为水平 GHI 还是倾斜 POA，后续计算 Kt* 与 VI 时几何口径
    均严格自洽，可自动抵消倾角与线性标定系数。
    """
    season = frame.loc[frame["ds"] >= pd.Timestamp(season_start)].copy()
    season["slot"] = season["ds"].dt.hour * 4 + season["ds"].dt.minute // 15
    cs_raw = season.groupby("slot")["lmd_totalirrad"].quantile(0.95)
    cs_smooth = cs_raw.rolling(5, center=True, min_periods=1).mean()
    cs_smooth.loc[cs_raw < 10.0] = 0.0
    return cs_smooth


def analyze_weather_scenarios_and_windows(
    frame: pd.DataFrame,
    result_24h,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """基于 Sandia 白天双指标 (Kt*, VI) 对 24h 测试集的 32 个窗口做独立物理天气划分。

    划分过程仅使用实测总辐照度 lmd_totalirrad 的白天时段（G_clear > 50 W/m²），完全不依赖
    发电功率或任何预测模型误差，从而避免循环论证，并规避 5–6 月存在遮光环漂移的 lmd_diffuseirrad。
    """
    met_df = frame.set_index("ds")
    cs_curve = build_empirical_clearsky_curve(frame)
    sn_fc = result_24h.test_results["SeasonalNaive"].forecasts
    origins = sorted(sn_fc["origin"].unique())

    dt_min = 15.0
    window_rows = []
    for origin in origins:
        sub_sn = sn_fc.loc[sn_fc["origin"] == origin].sort_values("ds")
        ts_index = pd.DatetimeIndex(sub_sn["ds"])
        met_sub = met_df.loc[ts_index]

        # 保留日际功率跳变 ΔP 作为纯辅助诊断量（不再用于天气场景划分）
        delta_p = float((sub_sn["y"] - sub_sn["y_pred"]).abs().mean())
        prev_peak = float(sub_sn["y_pred"].max())
        curr_peak = float(sub_sn["y"].max())

        lmd_irrad = met_sub["lmd_totalirrad"].to_numpy(dtype=float)
        lmd_diff = met_sub["lmd_diffuseirrad"].to_numpy(dtype=float)
        nwp_irrad = met_sub["nwp_globalirrad"].to_numpy(dtype=float)

        slots = ts_index.hour * 4 + ts_index.minute // 15
        g_cs = cs_curve.loc[slots].to_numpy(dtype=float)
        day_cs_mask = g_cs > CLEAR_SKY_DAYTIME_THRESHOLD

        # 白天能量加权晴空指数 Kt* 与 Sandia 波动性指数 VI（Stein et al., 2012）
        g_obs_day = lmd_irrad[day_cs_mask]
        g_cs_day = g_cs[day_cs_mask]
        kt_star = float(g_obs_day.sum() / g_cs_day.sum()) if g_cs_day.sum() > 0 else np.nan
        len_obs = float(np.sqrt(np.diff(g_obs_day) ** 2 + dt_min**2).sum())
        len_cs = float(np.sqrt(np.diff(g_cs_day) ** 2 + dt_min**2).sum())
        vi = float(len_obs / len_cs) if len_cs > 0 else np.nan

        # 同步记录白天 lmd_diffuseirrad / lmd_totalirrad 仅作数据质检审计（测试期受遮光环失准影响未采用）
        kd_audit = float(lmd_diff[day_cs_mask].sum() / g_obs_day.sum()) if g_obs_day.sum() > 0 else np.nan

        nwp_irrad_mae = float(np.abs(nwp_irrad - lmd_irrad).mean())
        nwp_irrad_bias = float((nwp_irrad - lmd_irrad).mean())
        is_clear_stable = bool(kt_star >= CLEAR_SKY_KT_THRESHOLD and vi <= CLEAR_SKY_VI_THRESHOLD)

        row = {
            "origin": str(origin),
            "target_date": str((pd.Timestamp(origin) + pd.Timedelta(hours=12)).date()),
            "clear_sky_index_kt": kt_star,
            "variability_index_vi": vi,
            "weather_scenario": SCENARIO_A1 if is_clear_stable else SCENARIO_A2,
            "daytime_cs_points": int(day_cs_mask.sum()),
            "lmd_diffuse_ratio_audit": kd_audit,
            "delta_p_day": delta_p,
            "prev_peak_power": prev_peak,
            "curr_peak_power": curr_peak,
            "lmd_irrad_mean": float(lmd_irrad.mean()),
            "nwp_irrad_mean": float(nwp_irrad.mean()),
            "nwp_irrad_mae": nwp_irrad_mae,
            "nwp_irrad_bias": nwp_irrad_bias,
        }
        for alias, res in result_24h.test_results.items():
            sub_m = res.forecasts.loc[res.forecasts["origin"] == origin]
            row[f"mae_{alias}"] = float(sub_m["absolute_error"].mean())
            row[f"rmse_{alias}"] = float(np.sqrt(sub_m["squared_error"].mean()))
        window_rows.append(row)

    win_df = pd.DataFrame(window_rows)

    # 按物理天气场景汇总全部 7 种参评方法（5 独立模型 + 2 集成）的统一 MAE / RMSE / MASE
    scenario_rows = []
    origin_to_scen = dict(zip(pd.to_datetime(win_df["origin"]), win_df["weather_scenario"], strict=True))

    model_order = [
        "SeasonalNaive",
        "AutoRidge",
        "AutoLGBM",
        "DirectRidgeNWP",
        "AutoNHITS",
        "WeightedEnsemble",
        "MedianEnsemble",
    ]
    for scen in [SCENARIO_A1, SCENARIO_A2]:
        for alias in model_order:
            if alias not in result_24h.test_results:
                continue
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
        "MedianEnsemble",
    ]
    display_names = [
        "SeasonalNaive\n(仅y·统计)",
        "AutoRidge\n(仅y·线性)",
        "AutoLGBM\n(仅y·树模型)",
        "DirectRidgeNWP\n(y+H+F·线性)",
        "AutoNHITS\n(y+H+F·深度)",
        "WeightedEnsemble\n(加权集成)",
        "MedianEnsemble\n(中位数集成)",
    ]
    colors = {
        "SeasonalNaive": "#94a3b8",
        "AutoRidge": "#60a5fa",
        "AutoLGBM": "#fbbf24",
        "DirectRidgeNWP": "#34d399",
        "AutoNHITS": "#818cf8",
        "WeightedEnsemble": "#f43f5e",
        "MedianEnsemble": "#0f766e",
    }

    # 图 2-1：多场景误差对比（左：维度一天气场景；右：维度二预测时长场景，统一展示全部 7 种方法）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.8))

    def _robust_y_cap(values, margin: float = 1.18, floor: float = 0.25) -> float:
        """按主体分布设定 y 轴截断上限，避免个别离群高柱压扁其余对比。"""
        arr = np.asarray(values, dtype=float)
        med = float(np.median(arr))
        threshold = 2.0 * med if med > 0 else np.inf
        inliers = arr[arr <= threshold]
        if inliers.size == 0:
            inliers = arr
        return max(float(inliers.max()) * margin, floor)

    def _annotate_pair(ax, bars_l, bars_r, raw_l, raw_r, y_cap, y_top):
        close_tol = 0.045 * y_top
        base_off = 0.012 * y_top
        extra_off = 0.032 * y_top
        for bl, br, rl, rr in zip(bars_l, bars_r, raw_l, raw_r, strict=True):
            hl, hr = bl.get_height(), br.get_height()
            close = abs(hl - hr) < close_tol
            yl = hl + base_off
            yr = hr + base_off
            xl = bl.get_x() + bl.get_width() / 2
            xr = br.get_x() + br.get_width() / 2
            if close:
                # 高度接近时轻微错开水平位置与垂直高度，避免柱顶数值重叠
                xl -= 0.03
                xr += 0.03
                if hr >= hl:
                    yr += extra_off
                else:
                    yl += extra_off
            for cx, cy, rv in ((xl, yl, rl), (xr, yr, rr)):
                lbl = f"{rv:.3f}↑" if rv > y_cap else f"{rv:.3f}"
                ax.text(
                    cx,
                    cy,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#b91c1c" if rv > y_cap else "#0f172a",
                    fontweight="bold" if rv > y_cap else "normal",
                )

    # 子图 1：物理天气场景对比（Sandia 白天 Kt* 与 VI 双指标划分）
    a1 = scen_df.loc[scen_df["scenario"] == SCENARIO_A1].set_index("model")
    a2 = scen_df.loc[scen_df["scenario"] == SCENARIO_A2].set_index("model")
    n_a1 = int(a1["n_windows"].iloc[0])
    n_a2 = int(a2["n_windows"].iloc[0])
    x = np.arange(len(model_order))
    w = 0.37
    raw_a1 = [float(a1.loc[m, "mae"]) for m in model_order]
    raw_a2 = [float(a2.loc[m, "mae"]) for m in model_order]
    y_cap1 = _robust_y_cap(raw_a1 + raw_a2)
    y_top1 = y_cap1 * 1.35
    b1 = ax1.bar(
        x - w / 2,
        [min(v, y_cap1) for v in raw_a1],
        width=w,
        color="#38bdf8",
        edgecolor="#0284c7",
        label=f"场景A1：晴朗平稳天气 ({n_a1}天, Kt*≥{CLEAR_SKY_KT_THRESHOLD:.2f} & VI≤{CLEAR_SKY_VI_THRESHOLD:.1f})",
    )
    b2 = ax1.bar(
        x + w / 2,
        [min(v, y_cap1) for v in raw_a2],
        width=w,
        color="#fb7185",
        edgecolor="#e11d48",
        label=f"场景A2：多云/阴雨波动天气 ({n_a2}天)",
    )
    for bar, rv in zip(b1, raw_a1, strict=True):
        if rv > y_cap1:
            bar.set_hatch("//")
    for bar, rv in zip(b2, raw_a2, strict=True):
        if rv > y_cap1:
            bar.set_hatch("//")
    _annotate_pair(ax1, b1, b2, raw_a1, raw_a2, y_cap1, y_top1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, fontsize=8.3, rotation=22, ha="right", rotation_mode="anchor")
    ax1.set_ylabel(f"测试集 MAE（超限柱体截断至 {y_cap1:.2f}）" if max(raw_a1 + raw_a2) > y_cap1 else "测试集 MAE")
    ax1.set_ylim(0, y_top1)
    ax1.set_title("维度一：Sandia (Kt*, VI) 物理天气场景下的日前误差 (h=96)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # 子图 2：预测时长对比（超短期 4h vs 日前 24h，统一展示全部 7 种方法）
    t4 = pd.concat([r.summary for r in result_4h.test_results.values()], ignore_index=True).set_index("model")
    t24 = pd.concat([r.summary for r in result_24h.test_results.values()], ignore_index=True).set_index("model")
    raw_t4 = [float(t4.loc[m, "mae"]) for m in model_order]
    raw_t24 = [float(t24.loc[m, "mae"]) for m in model_order]
    y_cap2 = _robust_y_cap(raw_t4 + raw_t24)
    y_top2 = y_cap2 * 1.35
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
    # 给被截断的柱体添加斜线纹理以醒目提示截断
    for bar, rv in zip(b3, raw_t4, strict=True):
        if rv > y_cap2:
            bar.set_hatch("//")
    for bar, rv in zip(b4, raw_t24, strict=True):
        if rv > y_cap2:
            bar.set_hatch("//")
    _annotate_pair(ax2, b3, b4, raw_t4, raw_t24, y_cap2, y_top2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(display_names, fontsize=8.3, rotation=22, ha="right", rotation_mode="anchor")
    ax2.set_ylabel(
        f"测试集整体 MAE（超限柱体截断至 {y_cap2:.2f}）"
        if max(raw_t4 + raw_t24) > y_cap2
        else "测试集整体 MAE"
    )
    ax2.set_ylim(0, y_top2)
    ax2.set_title("维度二：不同预测时长下的整体预测误差", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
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
    cs_curve = build_empirical_clearsky_curve(frame)

    cases = [
        (0, case1_row),
        (1, case2_row),
    ]

    for col_idx, row_info in cases:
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

        # 下排：同步展示前1天 + 预测日24h的实测辐照度 vs NWP 预报辐照度 vs 同口径经验晴空参考曲线
        full_ds = pd.DatetimeIndex(list(past_1d["ds"]) + list(horizon_ds))
        met_sub = met_indexed.loc[full_ds]
        full_slots = full_ds.hour * 4 + full_ds.minute // 15
        g_cs_full = cs_curve.loc[full_slots].to_numpy(dtype=float)

        ax_m.plot(
            met_sub.index,
            g_cs_full,
            color="#10b981",
            linestyle=":",
            linewidth=1.5,
            alpha=0.9,
            label="同口径经验晴空参考曲线 G_clear (W/m²)",
        )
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
        ax_m.axvline(origin, color="#dc2626", linestyle=":", linewidth=1.4)
        ax_m.axvspan(horizon_ds[0], horizon_ds[-1], color="#fef2f2", alpha=0.4)
        ax_m.set_ylabel("辐照度 (W/m²)")
        ax_m.set_xlabel(
            f"时间（预测起点：{origin} UTC | 预测日 Kt*={row_info['clear_sky_index_kt']:.3f}, VI={row_info['variability_index_vi']:.2f}）"
        )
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


def _reconstruct_per_origin_scores(
    frame: pd.DataFrame,
    fc_df: pd.DataFrame,
    seasonality: int = 96,
) -> pd.DataFrame:
    """按 rolling_test_forecast 相同口径重建各 origin 的 MAE / RMSE / MASE（零误差复现）。"""
    hist_sorted = frame.sort_values("ds")
    ds_arr = pd.DatetimeIndex(hist_sorted["ds"])
    y_arr = hist_sorted["y"].to_numpy(dtype=float)

    rows = []
    for origin, grp in fc_df.groupby("origin", sort=True):
        origin_ts = pd.Timestamp(origin)
        end_idx = int(ds_arr.searchsorted(origin_ts, side="right"))
        train_y = y_arr[:end_idx]
        scale = (
            float(np.abs(train_y[seasonality:] - train_y[:-seasonality]).mean())
            if len(train_y) > seasonality
            else np.nan
        )
        mae = float(grp["absolute_error"].mean())
        rows.append(
            {
                "model": str(grp["model"].iloc[0]),
                "unique_id": str(grp["unique_id"].iloc[0]),
                "origin": origin_ts,
                "mae": mae,
                "rmse": float(np.sqrt(grp["squared_error"].mean())),
                "mase": mae / scale if np.isfinite(scale) and scale > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _load_saved_horizon_results(
    frame: pd.DataFrame,
    results_dir: Path,
):
    from types import SimpleNamespace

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
        scores = _reconstruct_per_origin_scores(frame, sub_f, seasonality=96)
        res_24h_map[alias] = SimpleNamespace(
            forecasts=sub_f,
            scores=scores,
            by_lead=by_lead,
            summary=summary,
        )

    res_4h_map = {
        row["model"]: SimpleNamespace(summary=sc_16.loc[sc_16["model"] == row["model"]].copy())
        for _, row in sc_16.iterrows()
    }
    return SimpleNamespace(test_results=res_4h_map), SimpleNamespace(test_results=res_24h_map)


def reanalyze_from_saved(frame: pd.DataFrame, results_dir: Path, figures_dir: Path) -> None:
    """基于已落盘的预测结果重新计算 Sandia (Kt*, VI) 物理天气场景、更新 CSV/JSON 并重绘图表。"""
    result_4h, result_24h = _load_saved_horizon_results(frame, results_dir)
    win_df, scen_df = analyze_weather_scenarios_and_windows(frame, result_24h)
    win_df.to_csv(results_dir / "window_diagnostics_h96.csv", index=False)
    scen_df.to_csv(results_dir / "weather_scenario_comparison.csv", index=False)

    plot_task2_figures(frame, result_4h, result_24h, win_df, scen_df, figures_dir)

    summary_path = results_dir / "task2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["weather_classification_method"] = {
        "name": "Sandia Daytime Clear-Sky Index (Kt*) & Variability Index (VI)",
        "reference": "Stein, Hansen & Reno (2012), Sandia National Laboratories, SAND2012-2088C",
        "clear_sky_season_start": CLEAR_SKY_SEASON_START,
        "daytime_clear_sky_threshold_wm2": CLEAR_SKY_DAYTIME_THRESHOLD,
        "a1_rule": f"Kt* >= {CLEAR_SKY_KT_THRESHOLD} and VI <= {CLEAR_SKY_VI_THRESHOLD}",
        "diffuse_sensor_audit_note": (
            "lmd_diffuseirrad exhibits severe seasonal shadow-ring misalignment in May-June "
            "(positive correlation +0.842 with lmd_totalirrad, Kd~0.85-0.91 on clear days), "
            "and lmd_totalirrad shows south-tilted POA geometry; hence diffuse fraction was excluded."
        ),
    }
    summary["weather_scenario_comparison"] = scen_df.to_dict("records")
    summary["top_high_error_windows"] = (
        win_df.sort_values("mae_AutoRidge", ascending=False).head(5).to_dict("records")
    )
    summary["top_nwp_bias_windows"] = (
        win_df.sort_values("nwp_irrad_mae", ascending=False).head(5).to_dict("records")
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Reanalyzed Weather Scenario Comparison (Sandia Daytime Kt* & VI, h=96) ===")
    print(scen_df.to_string(index=False))


def redraw_from_saved(frame: pd.DataFrame, results_dir: Path, figures_dir: Path) -> None:
    """从已落盘的实验 CSV 快速重绘对比与诊断图（无需重复训练神经网络）。"""
    win_df = pd.read_csv(results_dir / "window_diagnostics_h96.csv")
    scen_df = pd.read_csv(results_dir / "weather_scenario_comparison.csv")
    result_4h, result_24h = _load_saved_horizon_results(frame, results_dir)
    plot_task2_figures(frame, result_4h, result_24h, win_df, scen_df, figures_dir)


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

    if "--reanalyze" in sys.argv:
        reanalyze_from_saved(frame, results_dir, figures_dir)
        print("Reanalyzed Task 2 weather scenarios and redrew figures from saved forecasts.")
        return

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
        data,
        historical,
        future,
        h=96,
        step=96,
        inner_windows=INNER_WINDOWS_24H,
        inner_step=INNER_STEP_24H,
        out_dir=results_dir / "h96_day_ahead",
    )

    print(">>> Running Horizon Scenario B1: Ultra-short-term 4h (h=16, step=16)...")
    result_4h, elapsed_4h = run_horizon_experiment(
        data,
        historical,
        future,
        h=16,
        step=16,
        inner_windows=INNER_WINDOWS_4H,
        inner_step=INNER_STEP_4H,
        out_dir=results_dir / "h16_short_term",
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
        "inner_validation": {
            "h96": {"n_windows": INNER_WINDOWS_24H, "step_size": INNER_STEP_24H, "span_days": round(((INNER_WINDOWS_24H - 1) * INNER_STEP_24H + 96) / 96, 2)},
            "h16": {"n_windows": INNER_WINDOWS_4H, "step_size": INNER_STEP_4H, "span_days": round(((INNER_WINDOWS_4H - 1) * INNER_STEP_4H + 16) / 96, 2)},
        },
        "num_samples": {"ml": ML_NUM_SAMPLES, "neural": NEURAL_NUM_SAMPLES},
        "elapsed_seconds": {"h96": round(elapsed_24h, 2), "h16": round(elapsed_4h, 2)},
        "weather_classification_method": {
            "name": "Sandia Daytime Clear-Sky Index (Kt*) & Variability Index (VI)",
            "reference": "Stein, Hansen & Reno (2012), Sandia National Laboratories, SAND2012-2088C",
            "clear_sky_season_start": CLEAR_SKY_SEASON_START,
            "daytime_clear_sky_threshold_wm2": CLEAR_SKY_DAYTIME_THRESHOLD,
            "a1_rule": f"Kt* >= {CLEAR_SKY_KT_THRESHOLD} and VI <= {CLEAR_SKY_VI_THRESHOLD}",
            "diffuse_sensor_audit_note": (
                "lmd_diffuseirrad exhibits severe seasonal shadow-ring misalignment in May-June "
                "(positive correlation +0.842 with lmd_totalirrad, Kd~0.85-0.91 on clear days), "
                "and lmd_totalirrad shows south-tilted POA geometry; hence diffuse fraction was excluded."
            ),
        },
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
