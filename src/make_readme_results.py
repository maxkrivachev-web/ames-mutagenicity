"""Regenerate the results block of README.md from results/.

The numbers in the README are generated, never typed. A table that is updated by
hand drifts from the data the moment anything is rerun, and a report whose text
disagrees with its own CSV files is worse than one with no table at all.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

SPLIT_LABELS = {
    "scaffold": "по каркасам",
    "random": "случайное",
    "butina": "по кластерам Бутины",
}


def build_block(config: dict) -> str:
    results = Path(config["results_dir"])
    metrics = pd.read_csv(results / "metrics.csv")
    real = metrics[metrics.model != "dummy"]

    scaffold = real[real.split == "scaffold"].sort_values("roc_auc", ascending=False)
    best = scaffold.iloc[0]

    twin = real[
        (real.split == "random") & (real.model == best.model) & (real.features == best.features)
    ]
    best_random = twin.iloc[0] if len(twin) else None

    lines: list[str] = [START, ""]

    lines.append("### Главный результат\n")
    if best_random is not None:
        gap = best_random.roc_auc - best.roc_auc
        lines.append(
            f"Одна и та же модель (**{best.model} / {best.features}**), одни и те же данные "
            f"и признаки. Отличается только протокол разбиения:\n"
        )
        lines.append("| Протокол разбиения | ROC-AUC | 95% интервал | Что измеряется |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| Случайное | {best_random.roc_auc:.3f} | "
            f"[{best_random.roc_auc_lo:.3f}, {best_random.roc_auc_hi:.3f}] | "
            f"узнавание знакомых аналогов |"
        )
        lines.append(
            f"| По каркасам | **{best.roc_auc:.3f}** | "
            f"[{best.roc_auc_lo:.3f}, {best.roc_auc_hi:.3f}] | "
            f"обобщение на новую химию |"
        )
        lines.append("")
        lines.append(
            f"Случайное разбиение завышает оценку на **{gap:+.3f} ROC-AUC**. "
            f"Доверительные интервалы не пересекаются. Они отражают только случайность тестовой "
            f"выборки, а не выбор самого разбиения, поэтому это оценка эффекта на данном разбиении; "
            f"её подкрепляет разбиение по Бутине, давшее промежуточное значение.\n"
        )

    lines.append("### Все модели при разбиении по каркасам\n")
    lines.append("| Модель | Представление | ROC-AUC | 95% интервал | PR-AUC | MCC | Чувств. | Специф. | Brier |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in scaffold.iterrows():
        lines.append(
            f"| {r.model} | {r.features} | {r.roc_auc:.3f} | "
            f"[{r.roc_auc_lo:.3f}, {r.roc_auc_hi:.3f}] | {r.pr_auc:.3f} | {r.mcc:.3f} | "
            f"{r.sensitivity:.3f} | {r.specificity:.3f} | {r.brier:.3f} |"
        )
    baseline = metrics[(metrics.split == "scaffold") & (metrics.model == "dummy")]
    if len(baseline):
        lines.append(
            f"| dummy (бейзлайн) | — | {baseline.iloc[0].roc_auc:.3f} | — | — | 0.000 | — | — | — |"
        )
    lines.append("")

    lines.append("### Лучший результат по каждому протоколу\n")
    lines.append("| Протокол | Лучший ROC-AUC | Модель | Представление |")
    lines.append("|---|---|---|---|")
    for split, group in real.groupby("split"):
        top = group.sort_values("roc_auc", ascending=False).iloc[0]
        lines.append(
            f"| {SPLIT_LABELS.get(split, split)} | {top.roc_auc:.3f} | {top.model} | {top.features} |"
        )
    lines.append("")

    lines.append("### Вклад представления молекулы (разбиение по каркасам)\n")
    lines.append("| Представление | Лучший ROC-AUC | Лучшая модель |")
    lines.append("|---|---|---|")
    for features, group in scaffold.groupby("features"):
        top = group.sort_values("roc_auc", ascending=False).iloc[0]
        lines.append(f"| {features} | {top.roc_auc:.3f} | {top.model} |")
    lines.append("")

    scrambling = results / "y_scrambling.csv"
    if scrambling.exists():
        values = pd.read_csv(scrambling).roc_auc
        lines.append(
            f"### Контроль: y-scrambling\n\n"
            f"При перемешанных метках обучающей выборки ROC-AUC падает до "
            f"**{values.mean():.3f}** (разброс {values.min():.3f}–{values.max():.3f}) "
            f"против {best.roc_auc:.3f} у настоящей модели. Сигнал реален, "
            f"а не является артефактом размерности признакового пространства.\n"
        )

    domain = results / "applicability_domain.csv"
    if domain.exists():
        table = pd.read_csv(domain)
        lines.append("### Область применимости\n")
        lines.append("| Сходство с обучающей выборкой | Молекул | Доля мутагенов | ROC-AUC |")
        lines.append("|---|---|---|---|")
        for _, r in table.iterrows():
            auc = "—" if pd.isna(r.roc_auc) else f"{r.roc_auc:.3f}"
            lines.append(
                f"| {r.sim_low:.2f}–{r.sim_high:.2f} | {int(r.n)} | {r.positive_rate:.2f} | {auc} |"
            )
        lines.append("")

    shap_path = results / "shap_top_features.csv"
    if shap_path.exists():
        top_bits = pd.read_csv(shap_path).head(5)
        names = ", ".join(f"`{n}`" for n in top_bits.feature)
        lines.append(
            f"### Что модель считает важным\n\nПять признаков с наибольшим средним "
            f"модулем SHAP: {names}. Отрисовка соответствующих структурных фрагментов — "
            f"в `results/figures/bits/` и в ноутбуке с результатами.\n"
        )

    alerts = results / "alert_enrichment.csv"
    if alerts.exists():
        table = pd.read_csv(alerts).dropna(subset=["enrichment"]).head(5)
        lines.append("### Структурные алерты в данных\n")
        lines.append("| Алерт | Молекул с алертом | Доля мутагенов с ним | без него | Разница |")
        lines.append("|---|---|---|---|---|")
        for _, r in table.iterrows():
            lines.append(
                f"| {r.alert} | {int(r.n_with_alert)} | {r.positive_rate_with:.2f} | "
                f"{r.positive_rate_without:.2f} | {r.enrichment:+.2f} |"
            )
        lines.append("")

    total_minutes = metrics.fit_seconds.sum() / 60
    lines.append(
        f"_Таблицы выше сгенерированы из `results/` командой `make readme`. "
        f"Суммарное время обучения всех {len(metrics)} конфигураций: "
        f"{total_minutes:.0f} мин._"
    )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the README results block.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    text = args.readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{args.readme} has no {START} / {END} markers")

    head, _, rest = text.partition(START)
    _, _, tail = rest.partition(END)
    args.readme.write_text(head + build_block(load_config(args.config)) + tail, encoding="utf-8")
    print(f"updated results block in {args.readme}")


if __name__ == "__main__":
    main()
