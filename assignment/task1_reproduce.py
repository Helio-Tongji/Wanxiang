"""第一题：复现明月·万象 Agentic Workflow（路线 B：packages/energy-expert）

功能：
1. 使用 PVOD station00.csv 复现 SeasonalNaive 与 AutoRidge 的 60/20/20 滚动评测实验；
2. 自动记录项目版本、Python 与关键依赖版本、数据划分边界、内层调参窗口数、验证集排名与测试集误差；
3. 生成直观易懂的中文可视化图表（数据划分与误差对比图、典型测试窗口实测与预测功率对比图）。

运行方式（在仓库根目录下）：
    uv --directory packages/energy-expert run python ../../assignment/task1_reproduce.py
"""

from __future__ import annotations

import importlib.metadata as importlib_meta
import json
import platform
import random
import subprocess
import sys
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
from eneygyexpert.rolling_models.plotting import plot_test_windows
from eneygyexpert.rolling_models.report import save_pipeline_result
from pvod_split_pipeline import load_station

SEED = 42


def configure_chinese_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160


def collect_env_info() -> dict:
    packages = [
        "eneygyexpert",
        "numpy",
        "pandas",
        "scikit-learn",
        "statsforecast",
        "mlforecast",
        "neuralforecast",
        "lightgbm",
        "optuna",
        "torch",
        "matplotlib",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib_meta.version(pkg)
        except importlib_meta.PackageNotFoundError:
            versions[pkg] = "not_installed"
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                text=True,
            ).strip()
        )
    except Exception:
        git_sha = "unknown"
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "git_base_commit": git_sha,
        "random_seed": SEED,
        "packages": versions,
    }


def plot_task1_figures(
    data: ForecastData,
    result,
    figures_dir: Path,
) -> None:
    configure_chinese_plot()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 图 1-1：数据划分示意 + 验证集/测试集 MAE & RMSE 对比图
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # 左图：60/20/20 时间序列划分与功率分布概览
    hist = data.history.sort_values("ds")
    b = result.boundaries
    daily = hist.set_index("ds")["y"].resample("1D").max().reset_index()

    ax1.fill_between(
        daily["ds"],
        0,
        daily["y"],
        where=daily["ds"] <= pd.Timestamp(b["train_end"]),
        color="#3b82f6",
        alpha=0.28,
        label="训练集 (60% | 91个内层调参窗口)",
    )
    ax1.fill_between(
        daily["ds"],
        0,
        daily["y"],
        where=(daily["ds"] >= pd.Timestamp(b["validation_start"]).floor("D"))
        & (daily["ds"] <= pd.Timestamp(b["validation_end"])),
        color="#f59e0b",
        alpha=0.32,
        label="验证集 (20% | 32个选型窗口)",
    )
    ax1.fill_between(
        daily["ds"],
        0,
        daily["y"],
        where=daily["ds"] >= pd.Timestamp(b["test_start"]).floor("D"),
        color="#10b981",
        alpha=0.32,
        label="测试集 (20% | 32个评估窗口)",
    )
    ax1.plot(daily["ds"], daily["y"], color="#1e293b", linewidth=1.0, alpha=0.8)
    ax1.axvline(pd.Timestamp(b["train_end"]), color="#1d4ed8", linestyle="--", lw=1.3)
    ax1.axvline(pd.Timestamp(b["validation_end"]), color="#b45309", linestyle="--", lw=1.3)
    ax1.set_title("PVOD station00 严格按时间 60/20/20 划分（日峰值包络）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("日期（2019年）")
    ax1.set_ylabel("日最大实测功率")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", fontsize=8.8)

    # 右图：验证集与测试集误差指标对比
    val_df = result.leaderboard.set_index("model")
    test_df = pd.concat([r.summary for r in result.test_results.values()], ignore_index=True).set_index("model")

    labels = ["SeasonalNaive\n(季节朴素基线)", "AutoRidge\n(自动调参岭回归)", "WeightedEnsemble\n(验证误差加权集成)"]
    keys = ["SeasonalNaive", "AutoRidge", "WeightedEnsemble"]
    val_mae = [val_df.loc["SeasonalNaive", "mae"], val_df.loc["AutoRidge", "mae"], np.nan]
    test_mae = [test_df.loc[k, "mae"] for k in keys]
    test_rmse = [test_df.loc[k, "rmse"] for k in keys]

    x = np.arange(len(labels))
    w = 0.25
    bars1 = ax2.bar(x[:2] - w, val_mae[:2], width=w, color="#93c5fd", edgecolor="#1d4ed8", label="验证集 MAE")
    bars2 = ax2.bar(x, test_mae, width=w, color="#34d399", edgecolor="#047857", label="测试集 MAE")
    bars3 = ax2.bar(x + w, test_rmse, width=w, color="#fcd34d", edgecolor="#b45309", label="测试集 RMSE")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h_val = bar.get_height()
            if np.isfinite(h_val):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    h_val + 0.015,
                    f"{h_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 0.92)
    ax2.set_ylabel("功率预测误差")
    ax2.set_title("第一题：验证集选型与测试集误差指标对比", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(figures_dir / "task1_split_and_metrics.png", dpi=180)
    plt.close(fig)

    # 图 1-2：选取两个具有代表性的测试窗口绘制实测与两种方法预测功率对比图
    # 窗口 A (2019-05-13 17:30 -> 预测 05-14)：前一天晴、前两天多云、预测日转多云，AutoRidge 显著优于 SeasonalNaive
    # 窗口 B (2019-06-02 17:30 -> 预测 06-03)：连续晴稳天气，两种方法均高度贴合实测曲线
    chosen_origins = [
        (
            pd.Timestamp("2019-05-13 17:30:00"),
            "典型测试窗口 A（天气波动日：2019-05-14）— AutoRidge 抑制昨日晴天峰值过冲",
        ),
        (
            pd.Timestamp("2019-06-02 17:30:00"),
            "典型测试窗口 B（连续晴稳日：2019-06-03）— 两种方法均准确复现日周期钟形曲线",
        ),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 8.6), sharex=False)
    sn_fc = result.test_results["SeasonalNaive"].forecasts
    ar_fc = result.test_results["AutoRidge"].forecasts

    for ax, (origin, title) in zip(axes, chosen_origins, strict=True):
        # 展示预测起点前 2 天（192 个点）的实测历史，使画面聚焦清晰
        past = (
            hist.loc[hist["ds"] <= origin]
            .tail(192)
            .copy()
        )
        sub_sn = sn_fc.loc[sn_fc["origin"] == origin].sort_values("ds")
        sub_ar = ar_fc.loc[ar_fc["origin"] == origin].sort_values("ds")

        mae_sn = float(sub_sn["absolute_error"].mean())
        mae_ar = float(sub_ar["absolute_error"].mean())

        ax.plot(
            past["ds"],
            past["y"],
            color="#64748b",
            linewidth=1.4,
            label="预测前2天已知历史实测功率 (History)",
        )
        ax.plot(
            sub_ar["ds"],
            sub_ar["y"],
            color="#0f172a",
            linestyle="--",
            linewidth=2.0,
            label="测试窗口真实功率 (Ground Truth)",
        )
        ax.plot(
            sub_sn["ds"],
            sub_sn["y_pred"],
            color="#f97316",
            linewidth=1.7,
            alpha=0.9,
            label=f"SeasonalNaive 预测 (窗口 MAE = {mae_sn:.3f})",
        )
        ax.plot(
            sub_ar["ds"],
            sub_ar["y_pred"],
            color="#2563eb",
            linewidth=1.9,
            label=f"AutoRidge 预测 (窗口 MAE = {mae_ar:.3f})",
        )
        ax.axvline(origin, color="#dc2626", linestyle=":", linewidth=1.5, label="预测起点 (Origin)")
        ax.axvspan(sub_ar["ds"].iloc[0], sub_ar["ds"].iloc[-1], color="#dbeafe", alpha=0.28)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=52)
        ax.set_ylabel("发电功率 (Power)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.grid(alpha=0.22)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            fontsize=8.8,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
        )

    axes[-1].set_xlabel("时间（15分钟采样）")
    fig.tight_layout(h_pad=2.8)
    fig.savefig(figures_dir / "task1_power_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def redraw_from_saved(data: ForecastData, results_dir: Path, figures_dir: Path) -> None:
    """从已保存的 CSV/JSON 快速重绘第一题图表（无需重新训练）。"""
    from types import SimpleNamespace

    summary = json.loads((results_dir / "task1_summary.json").read_text(encoding="utf-8"))
    fc_all = pd.read_csv(
        results_dir / "test_comparison_forecasts.csv",
        parse_dates=["ds", "origin"],
    )
    sc_all = pd.read_csv(results_dir / "test_comparison_scores.csv")
    val_df = pd.read_csv(results_dir / "validation_scores.csv")

    test_results = {
        alias: SimpleNamespace(
            forecasts=sub_f,
            summary=sc_all.loc[sc_all["model"] == alias].copy(),
        )
        for alias, sub_f in fc_all.groupby("model")
    }
    res_ns = SimpleNamespace(
        boundaries=summary["boundaries"],
        leaderboard=val_df,
        test_results=test_results,
    )
    plot_task1_figures(data, res_ns, figures_dir)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    csv_path = ENERGY_EXPERT_DIR / "dataset" / "PVOD" / "station00.csv"
    results_dir = REPO_ROOT / "assignment" / "results" / "task1"
    figures_dir = REPO_ROOT / "assignment" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(csv_path)
    frame = load_station(str(csv_path))
    frame["unique_id"] = "PVOD"
    historical = tuple(c for c in frame if c.startswith("lmd_"))
    future = tuple(c for c in frame if c.startswith("nwp_"))

    data = ForecastData(
        frame,
        "15min",
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[["unique_id", "ds", *future]],
    )

    if "--plot-only" in sys.argv:
        redraw_from_saved(data, results_dir, figures_dir)
        print("Redrew Task 1 figures from saved CSVs.")
        return

    models = [
        create_model("SeasonalNaive", h=96, season_length=96),
        create_model("AutoRidge", h=96, season_length=96, context_length=672, num_samples=3),
    ]

    result = train_validation_test(
        data,
        models,
        h=96,
        step_size=96,
        seasonality=96,
        metric="mae",
        top_k=2,
    )

    save_pipeline_result(result, results_dir)
    official_plot = plot_test_windows(
        data,
        result.test_results,
        results_dir,
        n_windows=5,
        seed=SEED,
        context_length=672,
    )
    # 同步保存官方5窗口对比图至 figures 目录
    (figures_dir / "task1_official_5windows.png").write_bytes(official_plot.read_bytes())

    # 生成高可读性的中文实验对比图
    plot_task1_figures(data, result, figures_dir)

    summary_payload = {
        "environment": collect_env_info(),
        "data_cleaning": {
            "raw_rows": int(len(raw_df)),
            "clean_rows": int(len(frame)),
            "clean_start": str(frame["ds"].min()),
            "clean_end": str(frame["ds"].max()),
            "historical_covariates_lmd": list(historical),
            "future_covariates_nwp": list(future),
        },
        "command": (
            "uv --directory packages/energy-expert run python examples/pvod_models_pipeline.py "
            "dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge "
            "--h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot"
        ),
        "key_parameters": {
            "h": 96,
            "step_size": 96,
            "season_length": 96,
            "context_length": 672,
            "num_samples": 3,
            "train_fraction": 0.6,
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "metric": "mae",
            "top_k": 2,
        },
        "boundaries": {k: str(v) for k, v in result.boundaries.items()},
        "inner_n_windows": int(result.inner_n_windows),
        "validation_leaderboard": result.leaderboard.sort_values("mae").to_dict("records"),
        "selected_winner": result.selected_model,
        "ensemble_weights": result.ensemble_weights,
        "test_comparison": pd.concat(
            [r.summary for r in result.test_results.values()], ignore_index=True
        ).to_dict("records"),
    }
    (results_dir / "task1_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=== Task 1 Reproduction Complete ===")
    print("Validation Leaderboard:")
    print(result.leaderboard.sort_values("mae").to_string(index=False))
    print("\nTest Results:")
    print(
        pd.concat([r.summary for r in result.test_results.values()], ignore_index=True).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
