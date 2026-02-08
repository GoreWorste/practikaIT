# -*- coding: utf-8 -*-
"""
Анализ данных: прогнозирование стоимости автомобилей (Car Price Dataset).
Выполняет загрузку, EDA, визуализацию, линейную регрессию и формирует HTML-отчёт.
"""

import os
import base64
import io
import warnings
from datetime import datetime
# Конфиг matplotlib в папке проекта (избегаем записи в домашнюю директорию)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplconfig"))
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Настройка стиля и кодировки для графиков
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial']
sns.set_theme(style="whitegrid")
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# URL датасетов (основной — с заголовками; запасной — UCI без заголовков)
DATA_URL_PRIMARY = "https://raw.githubusercontent.com/plotly/datasets/master/imports-85.csv"
DATA_URL_FALLBACK = "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"
COLUMNS = [
    "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
    "num-of-doors", "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height", "curb-weight",
    "engine-type", "num-of-cylinders", "engine-size", "fuel-system",
    "bore", "stroke", "compression-ratio", "horsepower", "peak-rpm",
    "city-mpg", "highway-mpg", "price"
]

# Числовые столбцы для регрессии (исключая целевую и категориальные)
NUMERIC_FOR_REGRESSION = [
    "symboling", "normalized-losses", "wheel-base", "length", "width",
    "height", "curb-weight", "engine-size", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg"
]


def load_data():
    """Загрузка датасета из Интернета (с резервным источником)."""
    try:
        df = pd.read_csv(DATA_URL_PRIMARY, na_values=["NA", "?", ""])
        if "price" not in df.columns and len(COLUMNS) == len(df.columns):
            df.columns = COLUMNS
    except Exception:
        df = pd.read_csv(DATA_URL_FALLBACK, header=None, names=COLUMNS, na_values="?")
    return df


def prepare_numeric(df):
    """Преобразование числовых столбцов и удаление строк с пропусками в price и признаках."""
    for col in NUMERIC_FOR_REGRESSION + ["price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df_clean = df.dropna(subset=["price"])
    for col in NUMERIC_FOR_REGRESSION:
        if col in df_clean.columns:
            df_clean = df_clean.dropna(subset=[col])
    return df_clean


def run_analysis_and_report():
    """Основной поток: анализ, модель, сохранение графиков и генерация HTML."""
    report_sections = []

    # --- 1. Загрузка данных ---
    try:
        df_raw = load_data()
        data_source = DATA_URL_PRIMARY
    except Exception as e:
        alt_path = os.path.join(os.path.dirname(__file__), "imports-85.csv")
        if os.path.isfile(alt_path):
            df_raw = pd.read_csv(alt_path, na_values=["NA", "?"])
            if "price" not in df_raw.columns and len(df_raw.columns) == len(COLUMNS):
                df_raw.columns = COLUMNS
            data_source = f"локальный файл: {alt_path}"
        else:
            raise RuntimeError(f"Не удалось загрузить данные: {e}") from e

    n_rows, n_cols = df_raw.shape
    source_html = data_source
    if data_source.startswith("http://") or data_source.startswith("https://"):
        source_html = f'<a href="{data_source}" target="_blank" rel="noopener noreferrer">{data_source}</a>'
    report_sections.append((f"<p><strong>Источник данных:</strong> {source_html}</p>", None))
    report_sections.append((f"<p>Размер данных: <strong>{n_rows}</strong> строк, <strong>{n_cols}</strong> столбцов.</p>", None))

    # Структура и пропуски
    missing = df_raw.isnull().sum()
    missing_html = '<table class="report-table"><thead><tr><th>Столбец</th><th>Пропусков</th></tr></thead><tbody>'
    for col in df_raw.columns:
        missing_html += f"<tr><td>{col}</td><td>{missing[col]}</td></tr>"
    missing_html += "</tbody></table>"
    report_sections.append(("<p><strong>Пропущенные значения по столбцам:</strong></p>" + missing_html, None))

    # Статистика (числовые столбцы)
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        for col in NUMERIC_FOR_REGRESSION + ["price"]:
            if col in df_raw.columns:
                df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
        numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    stats_df = df_raw[numeric_cols].describe() if numeric_cols else pd.DataFrame()
    if not stats_df.empty:
        report_sections.append(("<p><strong>Статистика числовых переменных (Pandas describe):</strong></p>", None))
        report_sections.append((stats_df.round(2).to_html(classes="report-table stats-table"), None))

    # NumPy: среднее и std по ключевым числовым
    if "price" in df_raw.columns:
        price_clean = pd.to_numeric(df_raw["price"], errors="coerce").dropna()
        report_sections.append((
            f"<p>Цена: среднее (NumPy) = <strong>{np.mean(price_clean):.2f}</strong>, "
            f"стандартное отклонение = <strong>{np.std(price_clean):.2f}</strong>.</p>", None
        ))

    df = prepare_numeric(df_raw.copy())
    report_sections.append((f"<p>После удаления пропусков в целевой переменной и признаках: <strong>{len(df)}</strong> строк.</p>", None))
    report_sections.append(("<h2>2. Визуализация данных и зависимости между переменными</h2>", None))

    # --- 2. Визуализации ---
    # Распределения числовых переменных
    fig1, axes = plt.subplots(3, 4, figsize=(14, 10))
    axes = axes.ravel()
    plot_cols = [c for c in NUMERIC_FOR_REGRESSION if c in df.columns][:12]
    for i, col in enumerate(plot_cols):
        axes[i].hist(df[col].dropna(), bins=15, edgecolor="black", alpha=0.7)
        axes[i].set_title(col, fontsize=9)
    for j in range(len(plot_cols), len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Распределения числовых признаков", fontsize=12)
    plt.tight_layout()
    path1 = os.path.join(FIG_DIR, "distributions.png")
    plt.savefig(path1, dpi=120, bbox_inches="tight")
    plt.close()
    report_sections.append(("<p><strong>Распределения числовых переменных:</strong></p>", path1))

    # Распределение цены
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df["price"], bins=20, edgecolor="black", alpha=0.7, color="steelblue")
    ax.set_xlabel("Price")
    ax.set_ylabel("Частота")
    ax.set_title("Распределение целевой переменной (price)")
    path2 = os.path.join(FIG_DIR, "price_dist.png")
    plt.savefig(path2, dpi=120, bbox_inches="tight")
    plt.close()
    report_sections.append(("<p><strong>Распределение целевой переменной (price):</strong></p>", path2))

    # Корреляционная матрица (числовые признаки + price)
    use_cols = [c for c in NUMERIC_FOR_REGRESSION + ["price"] if c in df.columns]
    corr = df[use_cols].corr()
    fig3, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title("Тепловая карта корреляции (числовые переменные и price)")
    path3 = os.path.join(FIG_DIR, "correlation_heatmap.png")
    plt.savefig(path3, dpi=120, bbox_inches="tight")
    plt.close()
    report_sections.append(("<p><strong>Тепловая карта корреляции:</strong></p>", path3))

    # Scatter: несколько признаков vs price
    scatter_vars = [c for c in ["engine-size", "curb-weight", "horsepower", "city-mpg"] if c in df.columns]
    n_s = len(scatter_vars)
    if n_s:
        fig4, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.ravel()
        for i, col in enumerate(scatter_vars[:4]):
            axes[i].scatter(df[col], df["price"], alpha=0.6, s=30)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("price")
            axes[i].set_title(f"price vs {col}")
        plt.suptitle("Парная корреляция: признаки и цена", fontsize=12)
        plt.tight_layout()
        path4 = os.path.join(FIG_DIR, "scatter_price.png")
        plt.savefig(path4, dpi=120, bbox_inches="tight")
        plt.close()
        report_sections.append(("<p><strong>Графики парной корреляции (scatter) с ценой:</strong></p>", path4))

    # Переменные для линейной регрессии
    price_corr = corr["price"].drop("price", errors="ignore").abs().sort_values(ascending=False)
    report_sections.append((
        "<p><strong>Переменные с наибольшей абсолютной корреляцией с price (кандидаты для линейной регрессии):</strong> "
        + ", ".join(price_corr.head(6).index.tolist()) + ".</p>", None
    ))

    report_sections.append(("<h2>3. Разделение данных и модель линейной регрессии</h2>", None))

    # --- 3. Разделение 80/20 ---
    X = df[NUMERIC_FOR_REGRESSION].copy()
    y = df["price"].copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    report_sections.append((
        f"<p>Обучающая выборка: <strong>{len(X_train)}</strong> объектов, "
        f"тестовая: <strong>{len(X_test)}</strong> (80% / 20%).</p>", None
    ))

    # Масштабирование (опционально, для интерпретации коэффициентов)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- 4. Обучение и тестирование ---
    model = LinearRegression()
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    report_sections.append(("<p>Модель: <code>LinearRegression</code> (Scikit-learn), обучена на масштабированных признаках.</p>", None))
    report_sections.append((
        "<p><strong>Метрики на тестовой выборке:</strong><br>"
        f"RMSE = <strong>{rmse:.2f}</strong><br>MAE = <strong>{mae:.2f}</strong><br>R² = <strong>{r2:.4f}</strong></p>", None
    ))

    report_sections.append(("<h2>4. Визуализация результатов прогнозирования</h2>", None))

    # График: предсказанные vs истинные
    fig5, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.7, label="Предсказания")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Идеальная линия")
    ax.set_xlabel("Истинная цена")
    ax.set_ylabel("Предсказанная цена")
    ax.set_title("Предсказанные vs истинные значения (тестовая выборка)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path5 = os.path.join(FIG_DIR, "predictions.png")
    plt.savefig(path5, dpi=120, bbox_inches="tight")
    plt.close()
    report_sections.append(("<p><strong>Сравнение предсказанных и истинных значений:</strong></p>", path5))

    # Остатки
    fig6, ax = plt.subplots(figsize=(6, 4))
    residuals = y_test.values - y_pred
    ax.scatter(y_pred, residuals, alpha=0.7)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Предсказанная цена")
    ax.set_ylabel("Остаток")
    ax.set_title("Остатки модели")
    path6 = os.path.join(FIG_DIR, "residuals.png")
    plt.savefig(path6, dpi=120, bbox_inches="tight")
    plt.close()
    report_sections.append(("<p><strong>График остатков:</strong></p>", path6))

    report_sections.append(("<h2>5. Выводы</h2>", None))
    report_sections.append((
        "<p>На основе датасета UCI Automobile выполнено: первичный анализ структуры и пропусков, "
        "статистический разбор, визуализация распределений и корреляций. Выделены числовые признаки с высокой "
        "корреляцией с ценой. Линейная регрессия обучена на 80% данных и протестирована на 20%. "
        f"Качество: R² = {r2:.4f}, RMSE = {rmse:.2f}, MAE = {mae:.2f}. "
        "Линейная модель даёт приемлемую базовую оценку для прогнозирования цен; для улучшения можно рассмотреть "
        "добавление категориальных признаков (марка, тип кузова и т.д.) и более сложные модели.</p>", None
    ))

    # --- Генерация HTML-отчёта ---
    report_dir = os.path.dirname(os.path.abspath(__file__))
    report_date = datetime.now().strftime("%d.%m.%Y")

    # Основной отчёт для Git: ссылки на figures/ (малый размер, удобно хранить в репозитории)
    report_path = os.path.join(report_dir, "report_car_price.html")
    report_content = _build_report_html(report_sections, report_date, embed_images=False, report_dir=report_dir)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Отчёт (для репозитория): {os.path.abspath(report_path)}")

    # Standalone: один файл с встроенными изображениями (удобно передать кому-то)
    standalone_path = os.path.join(report_dir, "report_car_price_standalone.html")
    standalone_content = _build_report_html(report_sections, report_date, embed_images=True, report_dir=report_dir)
    with open(standalone_path, "w", encoding="utf-8") as f:
        f.write(standalone_content)
    print(f"Standalone-отчёт (один файл): {os.path.abspath(standalone_path)}")
    print("(Standalone можно не пушить в Git — см. .gitignore)")
    return report_path


def _img_figure_html(img_path, embed_images, report_dir):
    """Формирует HTML блока figure: либо ссылка на figures/, либо base64."""
    if not img_path or not os.path.isfile(img_path):
        return ""
    name = os.path.basename(img_path)
    if embed_images:
        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(img_path)[1].lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        src = f"data:{mime};base64,{b64}"
    else:
        # Относительный путь от каталога скрипта (report_car_price.html лежит рядом со скриптом)
        rel = os.path.join(FIG_DIR, name)
        src = rel.replace("\\", "/")
    return f'<figure class="figure"><img src="{src}" alt="{name}" loading="lazy"/><figcaption>{name}</figcaption></figure>'


def _build_report_html(report_sections, report_date, embed_images, report_dir):
    """Собирает полный HTML отчёта. embed_images: True = base64, False = ссылки на figures/."""
    html_header = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Type" content="text/html; charset=utf-8">
<meta name="description" content="Отчёт по анализу данных и прогнозированию цен автомобилей (UCI/Plotly), EDA, линейная регрессия, метрики R², RMSE, MAE.">
<title>Отчёт: прогнозирование стоимости автомобилей</title>
<style>
:root {
  --bg: #f8f9fa;
  --surface: #ffffff;
  --border: #e2e6ea;
  --text: #212529;
  --text-muted: #6c757d;
  --primary: #2c3e50;
  --accent: #1a5276;
  --accent-light: #2874a6;
  --shadow: 0 1px 3px rgba(0,0,0,0.06);
  --shadow-md: 0 4px 12px rgba(0,0,0,0.08);
  --radius: 6px;
  --font-ui: Arial, Helvetica, 'Helvetica Neue', sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: var(--font-ui);
  font-size: 15px;
  line-height: 1.6;
  color: var(--text);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
}
.page-header {
  background: linear-gradient(135deg, var(--primary) 0%, #34495e 100%);
  color: #fff;
  padding: 2.5rem 1.5rem;
  text-align: center;
  box-shadow: var(--shadow-md);
}
.page-header h1 {
  margin: 0 0 0.25rem 0;
  font-size: 1.75rem;
  font-weight: 600;
  letter-spacing: -0.02em;
}
.page-header .subtitle {
  margin: 0;
  font-size: 0.95rem;
  opacity: 0.9;
}
.page-header .meta {
  margin-top: 1rem;
  font-size: 0.85rem;
  opacity: 0.8;
}
.main {
  max-width: 820px;
  margin: 0 auto;
  padding: 2rem 1.5rem 3rem;
}
.section {
  background: var(--surface);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 1.75rem 1.5rem;
  margin-bottom: 1.5rem;
  border: 1px solid var(--border);
}
.section:first-of-type { margin-top: 0; }
.section h2 {
  margin: 0 0 1rem 0;
  padding-bottom: 0.5rem;
  font-size: 1.2rem;
  font-weight: 600;
  color: var(--accent);
  border-bottom: 2px solid var(--border);
}
.section p { margin: 0.5rem 0 1rem 0; }
.section p:last-child { margin-bottom: 0; }
.report-table {
  width: 100%;
  border-collapse: collapse;
  margin: 1rem 0;
  font-size: 0.9rem;
  border-radius: var(--radius);
  overflow: hidden;
  border: 1px solid var(--border);
}
.report-table thead th {
  background: var(--primary);
  color: #fff;
  padding: 0.65rem 0.75rem;
  text-align: left;
  font-weight: 600;
}
.report-table tbody tr:nth-child(even) { background: #f8f9fa; }
.report-table tbody tr:hover { background: #eef1f3; }
.report-table td, .report-table th { padding: 0.6rem 0.75rem; border: none; }
.report-table td { border-top: 1px solid var(--border); }
.report-table.stats-table { font-size: 0.8rem; }
.report-table.stats-table td, .report-table.stats-table th { padding: 0.5rem 0.6rem; }
figure.figure {
  margin: 1.5rem 0;
  padding: 0;
}
figure.figure img {
  display: block;
  max-width: 100%;
  height: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}
figure.figure figcaption {
  margin-top: 0.5rem;
  font-size: 0.85rem;
  color: var(--text-muted);
}
code { background: #eef1f3; padding: 0.15rem 0.4rem; border-radius: 4px; font-size: 0.9em; }
a { color: var(--accent); text-decoration: none; border-bottom: 1px solid var(--accent-light); }
a:hover { color: var(--accent-light); border-bottom-color: var(--accent); }
.page-footer {
  margin-top: 2rem;
  padding: 1rem 0;
  font-size: 0.85rem;
  color: var(--text-muted);
  border-top: 1px solid var(--border);
}
</style>
</head>
<body>
<header class="page-header">
  <h1>Отчёт о выполнении работы</h1>
  <p class="subtitle">Прогнозирование стоимости автомобилей на основе характеристик</p>
  <p class="meta">Дата формирования: """ + report_date + """</p>
</header>
<main class="main">
"""
    html_parts = [html_header]
    buffer = []
    first_section_done = False
    FIRST_SECTION_TITLE = "<h2>1. Описание набора данных и первичный анализ</h2>"

    for text, img_path in report_sections:
        if text.strip().startswith("<h2>"):
            if buffer:
                html_parts.append('<div class="section">')
                if not first_section_done:
                    html_parts.append(FIRST_SECTION_TITLE)
                    first_section_done = True
                else:
                    html_parts.append(buffer.pop(0))
                html_parts.extend(buffer)
                html_parts.append("</div>")
                buffer = []
            buffer.append(text)
        else:
            buffer.append(text)
        if img_path:
            buffer.append(_img_figure_html(img_path, embed_images, report_dir))
    if buffer:
        html_parts.append('<div class="section">')
        if not first_section_done:
            html_parts.append(FIRST_SECTION_TITLE)
        html_parts.extend(buffer)
        html_parts.append("</div>")

    html_parts.append("""
<footer class="page-footer">
  <p>Сформировано: <code>car_price_analysis.py</code>. Графики в каталоге <code>figures/</code>.</p>
</footer>
</main>
</body>
</html>""")
    return "\n".join(html_parts)


if __name__ == "__main__":
    run_analysis_and_report()
