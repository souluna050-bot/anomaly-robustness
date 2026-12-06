"""Translations and small label helpers for the dashboard (no Gradio, no PyTorch)."""
from __future__ import annotations

import pandas as pd

METRICS = {
    "Image AUROC": "image_AUROC",
    "Pixel AUROC": "pixel_AUROC",
    "Image F1": "image_F1Score",
    "Pixel F1": "pixel_F1Score",
}

TEXT = {
    "English": {
        "main_title": "Industrial Visual Anomaly Detection",
        "main_desc": (
            "Research dashboard based on MVTec AD experiment metrics. "
            "The inspection tab currently provides image preview only."
        ),
        "inspection_title": "Image Inspection",
        "inspection_desc": (
            "Upload an image to preview it. Model inference is not enabled in this public deployment."
        ),
        "inference_unavailable": (
            "Image upload and preview are available. Automatic anomaly detection is not enabled: "
            "the compatible trained checkpoint and private MVTec training data are not included in this deployment."
        ),
        "preview_only": "Image loaded successfully. This deployment currently shows a preview; it does not calculate an anomaly map or prediction.",
        "image_error": "Could not open this image",
        "comparison_title": "Model Comparison",
        "comparison_desc": "Compare PatchCore and PaDiM using image-level and pixel-level metrics.",
        "robustness_title": "Robustness Analysis",
        "robustness_desc": "Evaluate performance under image corruptions and different severity levels.",
        "fewshot_title": "Few-Shot Learning",
        "fewshot_desc": "Compare performance with different numbers of training samples.",
        "coreset_title": "Coreset Analysis",
        "coreset_desc": "Evaluate the effect of different coreset sampling ratios.",
        "category": "Category", "model": "Model", "metric": "Metric", "corruption": "Corruption",
        "sample": "MVTec bottle test sample",
        "load_sample": "Load selected sample",
        "upload": "Upload image",
        "checkpoint_upload": "Upload PatchCore checkpoint (.ckpt)",
        "checkpoint_missing": "To run anomaly detection, upload the PatchCore bottle checkpoint (.ckpt) used by the original demo.",
        "inspect": "Run inspection",
        "inference_running": "Running PatchCore inference…",
        "inspect": "Run inspection",
        "report": "Inspection report",
        "map": "Anomaly map",
        "overlay": "Anomaly overlay",
        "select_image": "Select an image",
        "no_image": "Please upload or select an image.",
        "no_samples": "MVTec AD bottle images not found. Upload an image, or run scripts/download_bottle.py.",
        "prediction": "Prediction", "anomaly": "Anomaly", "normal": "Normal",
        "score": "Anomaly score", "dimensions": "Image dimensions",
        "warning_category": (
            "Important: this demo checkpoint was trained for the bottle category only, with a lighter "
            "configuration (ResNet-18 backbone, 0.1% coreset) than the PatchCore models in the experiment "
            "tabs (WideResNet-50, 10% coreset by default). Its scores are not the numbers in the tables."
        ),
        "score_note": "The anomaly score is a normalized model score, not a probability.",
        "severity": "Severity (0 = clean)", "nshot": "Number of training images", "ratio": "Coreset ratio",
        "no_data": "No data available for the selected filters.",
        "table": "Numerical results",
        "note_mean": "Mean over categories (no error bars).",
        "note_std": "Bars: standard deviation over 3 seeds.",
        "note_axis": "Y-axis does not start at zero.",
    },
    "Русский": {
        "main_title": "Обнаружение визуальных аномалий",
        "main_desc": (
            "Исследовательская панель на основе экспериментальных метрик MVTec AD. "
            "На вкладке проверки сейчас доступен только просмотр загруженного изображения."
        ),
        "inspection_title": "Проверка изображения",
        "inspection_desc": (
            "Загрузите изображение для просмотра. Автоматическое обнаружение аномалий "
            "в текущей публичной версии приложения пока не подключено."
        ),
        "inference_unavailable": (
            "Загрузка и просмотр изображения доступны. Автоматический анализ аномалий пока не подключён: "
            "в этой облачной версии нет совместимого обученного checkpoint и приватных обучающих данных MVTec."
        ),
        "preview_only": "Изображение успешно загружено. Сейчас доступен только просмотр — карта аномалий и предсказание не рассчитываются.",
        "image_error": "Не удалось открыть изображение",
        "comparison_title": "Сравнение моделей",
        "comparison_desc": "Сравнение PatchCore и PaDiM по метрикам на уровне изображения и пикселей.",
        "robustness_title": "Анализ устойчивости",
        "robustness_desc": "Оценка качества моделей при искажениях изображения и разных уровнях их выраженности.",
        "fewshot_title": "Few-Shot обучение",
        "fewshot_desc": "Сравнение качества моделей при разном количестве обучающих изображений.",
        "coreset_title": "Анализ Coreset",
        "coreset_desc": "Оценка влияния коэффициента выборки coreset на качество модели.",
        "category": "Категория", "model": "Модель", "metric": "Метрика", "corruption": "Тип искажения",
        "sample": "Тестовое изображение bottle из MVTec",
        "load_sample": "Загрузить выбранное изображение",
        "upload": "Загрузить изображение",
        "checkpoint_upload": "Загрузить checkpoint PatchCore (.ckpt)",
        "checkpoint_missing": "Для анализа загрузите checkpoint PatchCore для категории bottle (.ckpt), который использовался в прежней демонстрационной версии.",
        "inspect": "Проверить изображение",
        "inference_running": "Выполняется анализ PatchCore…",
        "inspect": "Проверить изображение",
        "report": "Отчёт проверки",
        "map": "Карта аномалий",
        "overlay": "Наложение карты аномалий",
        "select_image": "Выберите изображение",
        "no_image": "Сначала загрузите или выберите изображение.",
        "no_samples": "Изображения MVTec AD (bottle) не найдены. Загрузите своё или запустите scripts/download_bottle.py.",
        "prediction": "Результат", "anomaly": "Аномалия", "normal": "Норма",
        "score": "Оценка аномальности", "dimensions": "Размер изображения",
        "warning_category": (
            "Важно: этот демонстрационный checkpoint обучен только для категории bottle и использует более "
            "лёгкую конфигурацию (ResNet-18, coreset 0,1%), чем модели PatchCore на вкладках с экспериментами "
            "(по умолчанию WideResNet-50, coreset 10%). Его оценки не совпадают с числами в таблицах."
        ),
        "score_note": "Оценка аномальности это нормированная оценка модели, а не вероятность.",
        "severity": "Уровень искажения (0 = без искажений)", "nshot": "Число обучающих изображений",
        "ratio": "Доля Coreset",
        "no_data": "Для выбранных фильтров данные отсутствуют.",
        "table": "Численные результаты",
        "note_mean": "Среднее по категориям (без полос погрешности).",
        "note_std": "Полосы: стандартное отклонение по 3 seed.",
        "note_axis": "Ось Y начинается не с нуля.",
    },
}

METRIC_RU = {"Image AUROC": "AUROC изображения", "Pixel AUROC": "AUROC пикселей",
             "Image F1": "F1 изображения", "Pixel F1": "F1 пикселей"}


def metric_name(metric: str, lang: str) -> str:
    return METRIC_RU.get(metric, metric) if lang == "Русский" else metric


_COLS_EN = {
    "category": "Category", "model": "Model", "condition": "Condition", "n_shot": "N-shot",
    "coreset_ratio": "Coreset ratio",
    "image_AUROC_mean": "Image AUROC mean", "image_AUROC_std": "Image AUROC std",
    "pixel_AUROC_mean": "Pixel AUROC mean", "pixel_AUROC_std": "Pixel AUROC std",
    "image_F1Score_mean": "Image F1 mean", "image_F1Score_std": "Image F1 std",
    "pixel_F1Score_mean": "Pixel F1 mean", "pixel_F1Score_std": "Pixel F1 std",
}
_COLS_RU = {**_COLS_EN, "category": "Категория", "model": "Модель", "condition": "Условие",
            "n_shot": "Число примеров", "coreset_ratio": "Доля Coreset",
            "image_AUROC_mean": "Image AUROC среднее", "pixel_AUROC_mean": "Pixel AUROC среднее",
            "image_F1Score_mean": "Image F1 среднее", "pixel_F1Score_mean": "Pixel F1 среднее"}


def format_metric_table(df: pd.DataFrame | None, lang: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.rename(columns=_COLS_RU if lang == "Русский" else _COLS_EN)
    for col in out.columns:
        if out[col].dtype.kind in "fc":
            out[col] = out[col].round(4)
    return out
