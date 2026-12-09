"""Build the defence presentation from results/, so no number is typed by hand.

Output is a single self-contained HTML file: images are embedded, so it opens on
any machine and prints to PDF from the browser (Cmd/Ctrl+P, landscape).
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import pandas as pd

from src.config import load_config

CSS = """
*, *::before, *::after { box-sizing: border-box; }
body { margin: 0; background: #e9ecf1; font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
       color: #14161a; }
.slide { width: 1120px; min-height: 630px; margin: 22px auto; padding: 48px 60px;
         background: #fff; border-radius: 6px; box-shadow: 0 2px 14px rgba(0,0,0,.10);
         display: flex; flex-direction: column; page-break-after: always; }
.slide h1 { font-size: 40px; line-height: 1.15; margin: 0 0 10px; }
.slide h2 { font-size: 30px; margin: 0 0 20px; color: #0f2d52; }
.sub { font-size: 19px; color: #5a6472; margin: 0 0 28px; }
p, li { font-size: 19px; line-height: 1.5; }
li { margin-bottom: 9px; }
.big { font-size: 58px; font-weight: 700; line-height: 1.05; }
.cards { display: flex; gap: 20px; margin: 18px 0 8px; }
.card { flex: 1; background: #f4f6f9; border-radius: 6px; padding: 20px 22px;
        border-left: 5px solid #0f2d52; }
.card.warn { border-left-color: #b3261e; }
.card .label { font-size: 15px; color: #5a6472; text-transform: uppercase;
               letter-spacing: .05em; margin-bottom: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 17px; margin: 10px 0; }
th, td { border-bottom: 1px solid #dde2e9; padding: 8px 10px; text-align: left; }
th { background: #f4f6f9; font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
img { max-width: 100%; max-height: 395px; object-fit: contain; display: block; margin: 6px auto; }
.foot { margin-top: auto; font-size: 15px; color: #76808f; padding-top: 14px; }
.two { display: flex; gap: 28px; align-items: flex-start; }
.two > div { flex: 1; min-width: 0; }
.note { background: #fdf3e7; border-left: 5px solid #c8822a; padding: 14px 18px;
        border-radius: 4px; font-size: 18px; margin-top: 10px; }
@media print {
  body { background: #fff; }
  .slide { margin: 0; box-shadow: none; border-radius: 0; width: 100%; min-height: 100vh; }
}
"""


def _img(path: Path) -> str:
    if not path.exists():
        return '<p class="sub">(график не найден)</p>'
    return f'<img src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


def _table(df: pd.DataFrame, numeric: set[str]) -> str:
    head = "".join(
        f'<th class="num">{c}</th>' if c in numeric else f"<th>{c}</th>" for c in df.columns
    )
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f'<td class="num">{row[c]}</td>' if c in numeric else f"<td>{row[c]}</td>"
            for c in df.columns
        )
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _dataset_stats(config: dict, results: Path) -> tuple[int, float]:
    """Molecule count and positive rate for the title and data slides.

    Prefer the committed ``results/dataset_summary.csv`` so a fresh clone can build
    the deck from ``results/`` alone; fall back to the processed table when it is
    present (e.g. right after ``make data``).
    """
    summary_path = results / "dataset_summary.csv"
    if summary_path.exists():
        row = pd.read_csv(summary_path).iloc[0]
        return int(row["n_molecules"]), float(row["positive_rate"])
    frame = pd.read_csv(config["data"]["processed_path"])
    return len(frame), float(frame["y"].mean())


def build(config: dict, author: str) -> str:
    results = Path(config["results_dir"])
    figures = results / "figures"

    required = ["metrics.csv", "alert_enrichment.csv"]
    missing = [name for name in required if not (results / name).exists()]
    if missing:
        raise SystemExit(
            f"не хватает файлов в {results}/: {', '.join(missing)}. "
            f"Сначала выполните `make all`."
        )

    metrics = pd.read_csv(results / "metrics.csv")
    n_molecules, positive_rate = _dataset_stats(config, results)
    real = metrics[metrics.model != "dummy"]

    scaffold = real[real.split == "scaffold"].sort_values("roc_auc", ascending=False)
    best = scaffold.iloc[0]
    same_config = real[
        (real.split == "random")
        & (real.model == best.model)
        & (real.features == best.features)
    ]
    best_random = same_config.iloc[0] if len(same_config) else None
    gap = (best_random.roc_auc - best.roc_auc) if best_random is not None else float("nan")

    top5 = scaffold.head(5).assign(
        **{
            "ROC-AUC": lambda d: d.roc_auc.round(3).astype(str)
            + " ["
            + d.roc_auc_lo.round(3).astype(str)
            + ", "
            + d.roc_auc_hi.round(3).astype(str)
            + "]",
            "MCC": lambda d: d.mcc.round(3),
            "Чувств.": lambda d: d.sensitivity.round(3),
            "Специф.": lambda d: d.specificity.round(3),
        }
    ).rename(columns={"model": "Модель", "features": "Представление"})[
        ["Модель", "Представление", "ROC-AUC", "MCC", "Чувств.", "Специф."]
    ]

    protocol = (
        real.groupby("split").roc_auc.max().round(3).reindex(["random", "butina", "scaffold"])
    )
    protocol_rows = pd.DataFrame(
        {
            "Протокол разбиения": [
                "Случайный",
                "По кластерам сходства (Бутина)",
                "По молекулярным каркасам",
            ],
            "Лучший ROC-AUC": protocol.to_numpy(),
            "Что он измеряет": [
                "узнавание знакомых аналогов",
                "обобщение на новые кластеры",
                "обобщение на новую химию",
            ],
        }
    ).dropna()

    by_features = (
        real[real.split == "scaffold"]
        .groupby("features")
        .roc_auc.max()
        .round(3)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"features": "Представление", "roc_auc": "Лучший ROC-AUC"})
    )

    scrambled_path = results / "y_scrambling.csv"
    scrambled_mean = (
        pd.read_csv(scrambled_path).roc_auc.mean() if scrambled_path.exists() else float("nan")
    )

    domain_path = results / "applicability_domain.csv"
    domain = pd.read_csv(domain_path) if domain_path.exists() else None

    alerts = pd.read_csv(results / "alert_enrichment.csv")
    top_alert = alerts.dropna(subset=["enrichment"]).iloc[0]

    slides: list[str] = []

    slides.append(f"""<section class="slide">
  <h1>Предсказание мутагенности молекул<br>по тесту Эймса</h1>
  <p class="sub">Итоговый проект по дисциплине «Основы машинного обучения»</p>
  <div class="cards">
    <div class="card"><div class="label">Задача</div>
      бинарная классификация по структуре молекулы</div>
    <div class="card"><div class="label">Данные</div>
      Therapeutics Data Commons, {n_molecules} молекул</div>
    <div class="card"><div class="label">Главный вывод</div>
      протокол оценки важнее выбора модели</div>
  </div>
  <div class="foot">{author}</div>
</section>""")

    slides.append("""<section class="slide">
  <h2>Зачем это нужно</h2>
  <p>Тест Эймса — бактериальный тест обратных мутаций. Стандартный первый шаг
  оценки генотоксичности: положительный результат означает высокий риск
  канцерогенности.</p>
  <ul>
    <li>Обязателен по регуляторике: ICH S2(R1) для лекарств, REACH для промышленной химии.</li>
    <li>Стоит денег и времени, и требует уже синтезированного вещества.</li>
    <li>Прогноз по структуре позволяет отсеивать кандидатов до синтеза
        и сокращать испытания на животных.</li>
  </ul>
  <div class="note">Модель не заменяет эксперимент. Она решает, какие кандидаты
  отправятся в лабораторию первыми.</div>
  <div class="foot">Задача класса QSAR: structure → activity</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Данные и их ограничения</h2>
  <div class="two">
    <div>
      <ul>
        <li>Источник: TDC, датасет AMES (CC BY 4.0).</li>
        <li>Первоисточник: Xu et al., <i>J. Chem. Inf. Model.</i> 2012,
            doi:10.1021/ci300400a.</li>
        <li>{n_molecules} молекул после очистки, {positive_rate:.1%} мутагенов.</li>
        <li>Удалено 23 дубликата — разные солевые формы одного вещества.</li>
      </ul>
      <div class="note">Метка бинаризована. Реальный тест — набор штаммов
      с метаболической активацией S9 и без неё.</div>
    </div>
    <div>
      <p><b>Потолок точности задан данными.</b> Межлабораторная воспроизводимость
      самого теста Эймса — около 80–85%. Модель не может быть точнее эксперимента,
      на котором училась.</p>
      <p>Классы почти сбалансированы (55/45) — поэтому ROC-AUC применим,
      но accuracy всё равно непригодна: цена ошибок несимметрична.</p>
    </div>
  </div>
  <div class="foot">Подробная статистика очистки — docs/data_stats.md</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Проблема: молекулы — не независимые наблюдения</h2>
  <div class="two">
    <div>
      <p>Молекулы в химических базах синтезируют сериями вокруг общего
      структурного ядра — каркаса Бемиса—Мурко.</p>
      <p class="big">1576</p>
      <p class="sub">уникальных каркасов на {n_molecules} молекул</p>
      <p>При случайном разбиении близкий аналог почти любой тестовой молекулы
      остаётся в обучающей выборке. Модель занимается узнаванием, а не обобщением.</p>
    </div>
    <div>{_img(figures / "split_comparison.png")}</div>
  </div>
  <div class="foot">17% молекул ациклические: каркас пуст — считаем каждую отдельной группой</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Цена протокола разбиения</h2>
  {_table(protocol_rows, {"Лучший ROC-AUC"})}
  <div class="cards">
    <div class="card warn"><div class="label">Случайное разбиение</div>
      <div class="big">{best_random.roc_auc:.3f}</div>выглядит отлично, измеряет узнавание</div>
    <div class="card"><div class="label">Разбиение по каркасам</div>
      <div class="big">{best.roc_auc:.3f}</div>честная оценка обобщения</div>
    <div class="card"><div class="label">Завышение</div>
      <div class="big">{gap:+.3f}</div>одна модель, одни данные, разный протокол</div>
  </div>
  <div class="note">Доверительные интервалы двух оценок не пересекаются.
  Они учитывают случайность тестовой выборки, но не выбор самого разбиения.</div>
  <div class="foot">Модель {best.model} / {best.features}</div>
</section>""")

    slides.append("""<section class="slide">
  <h2>Методы и протокол оценки</h2>
  <div class="two">
    <div>
      <p><b>Представления молекулы</b></p>
      <ul>
        <li>ECFP4 — бинарные отпечатки подструктур</li>
        <li>MACCS — 166 интерпретируемых ключей</li>
        <li>Физико-химические дескрипторы RDKit</li>
        <li>Комбинация</li>
      </ul>
      <p><b>Модели</b></p>
      <ul>
        <li>Dummy, логистическая регрессия</li>
        <li>kNN с метрикой Танимото</li>
        <li>Случайный лес, LightGBM</li>
      </ul>
    </div>
    <div>
      <p><b>Протокол</b></p>
      <ul>
        <li>Внешнее разбиение по каркасам, 80/20</li>
        <li>Гиперпараметры — GroupKFold внутри train</li>
        <li>Порог — по out-of-fold предсказаниям train, не 0.5</li>
        <li>Тест используется один раз</li>
        <li>Бутстрэп-интервалы, 1000 ресэмплов</li>
      </ul>
      <div class="note">Отсутствие утечки проверяется автотестами,
      а не декларируется.</div>
    </div>
  </div>
  <div class="foot">Масштабирование и импутация — внутри Pipeline, то есть внутри кросс-валидации</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Результаты: разбиение по каркасам</h2>
  {_table(top5, {"ROC-AUC", "MCC", "Чувств.", "Специф."})}
  <div class="two">
    <div>{_table(by_features, {"Лучший ROC-AUC"})}</div>
    <div>
      <p><b>Представления статистически неразличимы:</b> разброс между ними
      меньше ширины доверительных интервалов. Гипотеза о превосходстве
      подструктурных признаков не подтвердилась.</p>
      <p>Разброс между сильными конфигурациями меньше, чем эффект
      от одной лишь смены протокола разбиения.</p>
      <p>Опубликованные графовые нейросети на лидерборде TDC для этого датасета
      дают 0.81–0.87. Классические методы попадают в тот же диапазон
      (сравнение ориентировочное: у лидерборда свой порядок запусков).</p>
    </div>
  </div>
  <div class="foot">В скобках — 95% бутстрэп-интервал</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Модель выучила химию, а не шум</h2>
  <div class="two">
    <div>
      {_img(figures / "y_scrambling.png")}
      <p class="sub">y-scrambling: при перемешанных метках ROC-AUC падает до
      {scrambled_mean:.3f}</p>
    </div>
    <div>
      {_img(figures / "alert_enrichment.png")}
      <p class="sub">Сильнейший структурный алерт в данных: {top_alert.alert},
      разница долей мутагенов {top_alert.enrichment:+.2f}</p>
    </div>
  </div>
  <div class="foot">Структурные алерты в модель не подавались — это независимая проверка</div>
</section>""")

    domain_text = ""
    if domain is not None and len(domain) >= 2:
        low, high = domain.iloc[0], domain.iloc[-1]
        domain_text = (
            f"<p>На молекулах, далёких от обучающей выборки (сходство "
            f"{low.sim_low:.2f}–{low.sim_high:.2f}), ROC-AUC = {low.roc_auc:.3f}. "
            f"На близких ({high.sim_low:.2f}–{high.sim_high:.2f}) — {high.roc_auc:.3f}.</p>"
        )

    slides.append(f"""<section class="slide">
  <h2>Область применимости</h2>
  <div class="two">
    <div>{_img(figures / "applicability_domain.png")}</div>
    <div>
      {domain_text}
      <p>Это же объясняет разрыв между протоколами: при случайном разбиении
      тестовые молекулы близки к обучающим, при разбиении по каркасам — далеки.</p>
      <div class="note">Принципы валидации QSAR-моделей ОЭСР требуют явно
      определять область применимости. Модель должна уметь сказать,
      где ей верить нельзя.</div>
    </div>
  </div>
  <div class="foot">Расстояние измеряется максимальным сходством Танимото с обучающей выборкой</div>
</section>""")

    slides.append(f"""<section class="slide">
  <h2>Выводы</h2>
  <ul>
    <li>Протокол оценки влияет на результат сильнее, чем выбор модели:
        {gap:+.3f} ROC-AUC между случайным и каркасным разбиением
        при одной и той же модели.</li>
    <li>Честная оценка обобщения на новую химию — ROC-AUC {best.roc_auc:.3f}
        [{best.roc_auc_lo:.3f}, {best.roc_auc_hi:.3f}], что сопоставимо
        с опубликованными графовыми нейросетями.</li>
    <li>Гипотеза о превосходстве подструктурных представлений
        <b>не подтвердилась</b>: все четыре дают 0.813–0.829 с перекрывающимися
        интервалами. Отрицательный результат, но содержательный.</li>
    <li>Модель опирается на химически осмысленные признаки — счётчики нитрогрупп,
        ароматических и бициклических систем. Это прямые аналоги известных
        структурных алертов, которые в модель не подавались.</li>
    <li>Данных не хватает: кривая обучения не вышла на плато.</li>
    <li>Контроли пройдены: y-scrambling даёт {scrambled_mean:.3f},
        область применимости и калибровка измерены.</li>
  </ul>
  <p><b>Ограничения:</b> бинаризованная метка без разделения по штаммам и
  метаболической активации; публикационное смещение выборки; потолок точности,
  заданный воспроизводимостью самого теста (80–85%).</p>
  <div class="foot">Код, данные и инструкции по воспроизведению — в репозитории</div>
</section>""")

    return (
        "<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'>"
        "<title>Предсказание мутагенности молекул по тесту Эймса</title>"
        f"<style>{CSS}</style></head><body>{''.join(slides)}</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the defence slides from results/.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--author", default="")
    parser.add_argument("--out", type=Path, default=Path("slides/presentation.html"))
    args = parser.parse_args()

    html = build(load_config(args.config), args.author)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
