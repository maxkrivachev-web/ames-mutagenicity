"""Figures. One idea per figure, Russian labels, no decoration for its own sake."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DPI = 150


def _save(fig, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_split_comparison(metrics: pd.DataFrame, out: Path) -> Path:
    """The headline figure: the same models scored under different split protocols."""
    pivot = metrics.pivot_table(index="model", columns="split", values="roc_auc", aggfunc="max")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot(kind="bar", ax=ax, rot=0, width=0.78)
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("Модель")
    ax.set_ylabel("ROC-AUC на тесте")
    ax.set_title("Одни и те же модели при разных протоколах разбиения")
    ax.set_ylim(0.4, 1.0)
    ax.legend(title="Разбиение")
    return _save(fig, out)


def plot_model_ranking(metrics: pd.DataFrame, split: str, out: Path) -> Path:
    """Models with bootstrap intervals, so overlapping bars are visible as overlapping."""
    subset = metrics[metrics["split"] == split].copy()
    subset["label"] = subset["model"] + " / " + subset["features"]
    subset = subset.sort_values("roc_auc")

    fig, ax = plt.subplots(figsize=(8, max(4.0, 0.32 * len(subset))))
    errors = np.vstack(
        [
            (subset["roc_auc"] - subset["roc_auc_lo"]).to_numpy(),
            (subset["roc_auc_hi"] - subset["roc_auc"]).to_numpy(),
        ]
    )
    ax.errorbar(
        subset["roc_auc"], subset["label"], xerr=errors, fmt="o", capsize=3, markersize=4
    )
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("ROC-AUC с 95% бутстрэп-интервалом")
    ax.set_title(f"Модель и представление, разбиение: {split}")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out)


def plot_feature_comparison(metrics: pd.DataFrame, split: str, out: Path) -> Path:
    subset = metrics[(metrics["split"] == split) & (metrics["model"] != "dummy")]
    pivot = subset.pivot_table(index="features", columns="model", values="roc_auc")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot(kind="bar", ax=ax, rot=15, width=0.8)
    ax.set_xlabel("Представление молекулы")
    ax.set_ylabel("ROC-AUC на тесте")
    ax.set_title(f"Вклад представления, разбиение: {split}")
    ax.set_ylim(0.4, 1.0)
    ax.legend(title="Модель", fontsize=8)
    return _save(fig, out)


def plot_calibration(table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle=":", color="grey", label="идеальная калибровка")
    valid = table.dropna(subset=["mean_predicted", "observed_rate"])
    ax.plot(valid["mean_predicted"], valid["observed_rate"], marker="o", label="модель")
    ax.set_xlabel("Предсказанная вероятность")
    ax.set_ylabel("Наблюдаемая доля мутагенов")
    ax.set_title("Калибровка вероятностей")
    ax.legend()
    return _save(fig, out)


def plot_similarity_vs_performance(table: pd.DataFrame, out: Path) -> Path:
    """Does accuracy decay as test molecules get further from the training set."""
    centers = (table["sim_low"] + table["sim_high"]) / 2
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(centers, table["roc_auc"], marker="o")
    ax.set_xlabel("Макс. сходство Танимото с обучающей выборкой")
    ax.set_ylabel("ROC-AUC внутри полосы")
    ax.set_title("Область применимости модели")
    ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_learning_curve(table: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(table["n_train"], table["roc_auc"], marker="o")
    ax.set_xlabel("Размер обучающей выборки (отбор по каркасам)")
    ax.set_ylabel("ROC-AUC на тесте")
    ax.set_title("Кривая обучения")
    ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_y_scrambling(scrambled: pd.DataFrame, real_auc: float, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.hist(scrambled["roc_auc"], bins=12, alpha=0.8, label="перемешанные метки")
    ax.axvline(real_auc, color="crimson", linewidth=2, label=f"реальная модель = {real_auc:.3f}")
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=1, label="случайное угадывание")
    ax.set_xlabel("ROC-AUC")
    ax.set_ylabel("Число повторов")
    ax.set_title("y-scrambling: модель поймала сигнал, а не шум")
    ax.legend(fontsize=8)
    return _save(fig, out)


def plot_alert_enrichment(table: pd.DataFrame, out: Path) -> Path:
    subset = table.dropna(subset=["enrichment"]).sort_values("enrichment")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(subset["alert"], subset["enrichment"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Разница долей мутагенов: со структурным алертом минус без него")
    ax.set_title("Структурные алерты в данных")
    return _save(fig, out)


def plot_shap_bits(table: pd.DataFrame, out: Path) -> Path:
    subset = table.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(7.0, max(4.0, 0.3 * len(subset))))
    ax.barh(subset["feature"], subset["mean_abs_shap"])
    ax.set_xlabel("Средний модуль SHAP")
    ax.set_title("Признаки, на которые модель опирается сильнее всего")
    return _save(fig, out)
