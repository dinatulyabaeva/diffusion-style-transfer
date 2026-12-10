"""Generate the final PDF after completed training, inference and human review.

The report keeps model-selection data separate from held-out comparisons.
"""

from __future__ import annotations

import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from .analysis import BASE, CONTROL, DEV, OUT, digest, load, read_csv

LABELS = {
    "edge_f1": "Edge F1",
    "dino_cosine": "DINO",
    "style": "Стиль",
    "seconds": "Время, с",
}
CONFIG_LABELS = {CONTROL: "ControlNet", BASE: "IP, 0,6"}


def label(config):
    if config in CONFIG_LABELS:
        return CONFIG_LABELS[config]
    if config.startswith("ip_const_"):
        return "IP, " + config.split("_")[-1].replace(".", ",")
    if "_const_" in config:
        rank, weight = config.split("_r")[1].split("_const_")
        return f"LoRA r={rank}, {weight.replace('.', ',')}"
    group = "IP" if config.startswith("ip_") else "LoRA r=4"
    sign = "рост" if "_up_" in config else "убывание"
    return f"{group}, {sign}"


def short(value):
    return f"{value:.3f}".replace(".", ",")


def measure_text(row):
    return f"{short(row['mean'])} [{short(row['ci_low'])}; {short(row['ci_high'])}]"


def fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        (
            os.environ.get("STYLE_REPORT_FONT", ""),
            os.environ.get("STYLE_REPORT_BOLD", ""),
            "Times New Roman",
        ),
        (
            "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
            "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
            "Times New Roman",
        ),
        (
            "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
            "/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf",
            "Times New Roman",
        ),
        (
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
            "Liberation Serif",
        ),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "Liberation Serif",
        ),
    ]
    for regular, bold, name in candidates:
        if Path(regular).is_file() and Path(bold).is_file():
            pdfmetrics.registerFont(TTFont("Report", regular))
            pdfmetrics.registerFont(TTFont("ReportBold", bold))
            pdfmetrics.registerFontFamily("Report", normal="Report", bold="ReportBold")
            return name
    raise FileNotFoundError(
        "Установите Liberation Serif либо задайте STYLE_REPORT_FONT и STYLE_REPORT_BOLD для Times New Roman."
    )


def charts(dev_summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from src.common import schedule_values

    chartdir = OUT / "charts"
    chartdir.mkdir(parents=True, exist_ok=True)
    by = {(r["config"], r["metric"]): r for r in dev_summary}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for rank in [4, 16]:
        loss = read_csv(f"outputs/lora_r{rank}/loss.csv")
        x, y = [int(r["step"]) for r in loss], [float(r["loss"]) for r in loss]
        size = min(25, len(y))
        smooth = np.convolve(y, np.ones(size) / size, mode="valid")
        ax.plot(x[size - 1 :], smooth, label=f"r = {rank}")
    ax.set_xlabel("Шаг оптимизации")
    ax.set_ylabel("MSE, среднее за 25 шагов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chartdir / "training.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.8))
    for name, title in [
        ("constant", "Постоянный"),
        ("linear_up", "Линейный рост"),
        ("linear_down", "Линейное убывание"),
    ]:
        ax.plot(range(1, 31), schedule_values(30, 0.6, name, 0.3), label=title)
    ax.set_xlabel("Шаг денойзинга")
    ax.set_ylabel("Вес IP-Adapter")
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(chartdir / "schedules.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, metric in zip(axes, ["edge_f1", "dino_cosine", "style"]):
        for rank in [4, 16]:
            x = [0.5, 0.8, 1.1]
            y = [by[(f"lora_r{rank}_const_{v}", metric)]["mean"] for v in x]
            ax.plot(x, y, marker="o", label=f"r={rank}")
        ax.set_title(LABELS[metric])
        ax.set_xlabel("Коэффициент LoRA")
        ax.set_xticks([0.5, 0.8, 1.1])
        ax.legend()
    fig.tight_layout()
    fig.savefig(chartdir / "lora_parameters.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, metric in zip(axes, ["edge_f1", "dino_cosine", "style"]):
        x = [0.3, 0.6, 0.9]
        ax.plot(x, [by[(f"ip_const_{v}", metric)]["mean"] for v in x], marker="o", color="#3e7866")
        ax.set_title(LABELS[metric])
        ax.set_xlabel("Вес IP-Adapter")
        ax.set_xticks(x)
    fig.tight_layout()
    fig.savefig(chartdir / "ip_parameters.png", dpi=180)
    plt.close(fig)
    return chartdir


def build_pdf(output, author, selected, dev, dev_summary, test, test_summary, ratings):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        PageBreak,
        Image,
    )
    from pypdf import PdfReader

    training = []
    for rank in (4, 16):
        path = Path(f"outputs/lora_r{rank}")
        train = load(path / "train_run.json")
        if (
            train.get("status") != "completed"
            or train.get("rank") != rank
            or train.get("train_steps") != 1000
        ):
            raise ValueError(f"Ранг {rank}: требуется завершённое основное обучение на 1000 шагов.")
        if digest(str(path / "pytorch_lora_weights.safetensors")) != train["weights_sha256"]:
            raise ValueError(f"Изменены веса LoRA r={rank}")
        if (
            train["batch_size"],
            train["accumulation_steps"],
            train["mixed_precision"],
            train["gradient_checkpointing"],
        ) != (1, 4, "fp16", True):
            raise ValueError("Параметры обучения отличаются от принятого протокола.")
        training.append(train)
    font_name = fonts()
    chartdir = charts(dev_summary)
    cfg = load("configs/baseline.json")
    photos = load(cfg["photos_manifest"])["images"]
    style_manifest = load("data/style/manifest.json")
    n_style = len(style_manifest["images"])
    n_train = sum(r["split"] == "train" for r in style_manifest["images"])
    n_val = n_style - n_train
    dby = {(r["config"], r["metric"]): r for r in dev_summary}
    tby = {(r["config"], r["metric"]): r for r in test_summary}
    test_configs = list(dict.fromkeys(r["config"] for r in test))
    first = Path(test[0]["image_path"]).parent
    environment = load(first / "run.json").get("environment", {})
    gpu = environment.get("gpu", "см. run.json")
    rater_rows = read_csv(OUT / "ratings_test.csv")
    raters = sorted({r.get("rater", "автор") for r in rater_rows})
    styles = {}
    styles["body"] = ParagraphStyle(
        "body", fontName="Report", fontSize=12, leading=15, alignment=TA_JUSTIFY, spaceAfter=8
    )
    styles["h1"] = ParagraphStyle(
        "h1",
        parent=styles["body"],
        fontName="ReportBold",
        leading=16,
        spaceAfter=12,
        alignment=TA_LEFT,
    )
    styles["title"] = ParagraphStyle(
        "title", parent=styles["h1"], alignment=TA_CENTER, leading=18, spaceAfter=16
    )
    styles["cell"] = ParagraphStyle(
        "cell", parent=styles["body"], leading=14, spaceAfter=0, alignment=TA_LEFT
    )
    styles["caption"] = ParagraphStyle(
        "caption", parent=styles["body"], leading=14, alignment=TA_LEFT
    )
    story = []
    width = A4[0] - 100

    def p(text, style="body"):
        story.append(Paragraph(escape(str(text)), styles[style]))

    def heading(text):
        p(text, "h1")

    def page(text):
        story.append(PageBreak())
        heading(text)

    def table(headers, rows, ratios=None):
        data = [[Paragraph(escape(str(x)), styles["cell"]) for x in headers]]
        data.extend([[Paragraph(escape(str(x)), styles["cell"]) for x in r] for r in rows])
        ratios = ratios or [1] * len(headers)
        widths = [width * v / sum(ratios) for v in ratios]
        obj = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeea")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#68766f")),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#b9c3be")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend([obj, Spacer(1, 10)])

    def chart(name, height):
        story.extend([Image(str(chartdir / name), width=width, height=height), Spacer(1, 8)])

    def photo_grid(paths, captions, columns):
        cells = [
            Image(
                str(f),
                width=(width - columns * 10) / columns,
                height=(width - columns * 10) / columns,
            )
            for f in paths
        ]
        labels = [Paragraph(escape(t), styles["caption"]) for t in captions]
        table_obj = Table([cells, labels], colWidths=[width / columns] * columns)
        table_obj.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.extend([table_obj, Spacer(1, 10)])

    p("ДИФФУЗИОННЫЕ МЕТОДЫ ПЕРЕНОСА СТИЛЯ", "title")
    p("Итоговый отчёт", "title")
    if author:
        p(author, "title")
    p(datetime.now().strftime("%Y"), "title")
    heading("1. Задача и полученные результаты")
    p(
        "В проекте сравниваются два способа переноса импрессионистического стиля на фотографию. "
        "LoRA обучается на картинах одного направления. IP-Adapter получает отдельную картину в качестве визуального условия. "
        "Композиция задаётся одинаковым ControlNet Canny. Задача состоит в сохранении объектов и их расположения при изменении живописной манеры."
    )
    p(
        f"Обучены две LoRA с рангами 4 и 16. На пяти фотографиях dev исследованы {len(DEV)} конфигураций, "
        f"включая контроль с текстовым запросом и ControlNet. Получено {len(dev)} dev-изображений. "
        f"На двадцати тестовых фотографиях сопоставлены {len(test_configs)} конфигурации, получено {len(test)} изображений."
    )
    p(
        f"После выбора параметров на dev для теста зафиксированы {label(selected['ip_adapter'])} и {label(selected['lora'])}. "
        "В тестовую таблицу также входят исходная настройка IP-Adapter 0,6 и ControlNet без стилевого адаптера. "
        "Совпадающие настройки представлены одним прогоном."
    )
    table(
        ["Критерий", "Измерение"],
        [
            ["Композиция", "Совпадение Canny-контуров с допуском 2 пикселя"],
            ["Содержание", "Косинусная близость признаков DINOv2"],
            ["Стиль", "Палитра, мазок и свет, визуальная шкала 1–5"],
            ["Стоимость", "Время генерации и отдельное обучение LoRA"],
        ],
        [1, 2],
    )
    p(
        "Численные результаты и примеры ниже относятся к сохранённым выходам модели. "
        "Оценки стиля получены при просмотре анонимизированных пар."
    )
    p("Репозиторий проекта", "h1")
    repo_url = (
        "https://github.com/dinatulyabaeva/diffusion-style-transfer/tree/stage2-reproducible-colab"
    )
    story.append(Paragraph(f'<link href="{repo_url}">{repo_url}</link>', styles["body"]))

    page("2. Устройство решения")
    p(
        "Stable Diffusion 1.5 выполняет генерацию в пространстве латентных представлений. "
        "На каждом шаге U-Net оценивает шум по текущему латенту, номеру шага и текстовому условию. "
        "После 30 шагов DDIM VAE декодирует латент в изображение 512×512."
    )
    p(
        "Из исходной фотографии строится карта Canny. ControlNet преобразует её в дополнительные признаки, "
        "которые поступают в U-Net. Они связывают генерацию с расположением контуров. "
        "Степень сохранения отдельных объектов дополнительно зависит от текста и стилевого условия. [3]"
    )
    p(
        "В IP-Adapter изображение-референс кодируется визуальным энкодером. Его признаки входят в отдельную ветвь "
        "cross-attention. Коэффициент применения управляет вкладом этого условия. "
        "В референсе могут передаваться и визуальная манера, и детали конкретного сюжета. [2]"
    )
    p(
        "LoRA вводит обучаемое низкоранговое обновление весов U-Net. Базовые веса заморожены. "
        "При генерации используется следующая запись. [1]"
    )
    p("W = W₀ + s · (α / r) · B A", "title")
    p(
        "Здесь W₀ — исходная матрица, A и B — обучаемые матрицы, r — ранг. "
        "В обучении α = r. Коэффициент s задаёт силу применения готовой LoRA во время генерации. "
        "При переходе от r=4 к r=16 увеличивается число обучаемых параметров."
    )
    p(
        "В сравнении используются две отдельные ветви генерации. LoRA загружается в U-Net вместе с ControlNet. "
        "Ветка IP-Adapter использует тот же SD и ControlNet с фиксированным референсом. "
        "У текстового контроля включены SD и ControlNet."
    )
    table(
        ["Компонент", "Функция"],
        [
            ["Фото → Canny", "Геометрическое условие"],
            ["Подпись фото → текстовый энкодер", "Описание исходного содержания"],
            ["Референс → IP-Adapter", "Визуальное условие первого подхода"],
            ["Обученная LoRA → U-Net", "Стилевое обновление второго подхода"],
            ["DDIM → VAE", "Денойзинг и декодирование результата"],
        ],
        [1.3, 1.8],
    )

    page("3. Данные и модели")
    p(
        f"Для стиля используется {n_style} картин импрессионизма из HugGAN WikiArt. "
        f"{n_train} изображений входят в обучение, {n_val} отложены для визуальной оценки. "
        "Референс IP-Adapter выбран из обучающей части. Набор получен по фиксированному ограниченному просмотру "
        "датасета и описывает небольшую подборку этого художественного направления."
    )
    p(
        "В COCO val2017 выбраны 25 фотографий. Пять образуют dev для настройки, двадцать образуют итоговый test. "
        "Изображения приводятся к квадратному формату 512×512 одним и тем же способом. "
        "Промпт содержит общий признак импрессионизма и исходную подпись COCO."
    )
    table(
        ["Назначение", "Идентификатор"],
        [
            ["Базовая модель", cfg["base_model"]],
            ["Контуры", cfg["controlnet_model"]],
            ["Визуальный адаптер", cfg["ip_adapter_model"] + " / " + cfg["ip_adapter_weight"]],
            ["Содержание", cfg["dino_model"]],
        ],
        [1, 2.7],
    )
    refs = [cfg["style_reference"]] + [
        r["path"] for r in style_manifest["images"] if r["split"] == "val"
    ][:2]
    photo_grid(refs, ["Референс IP-Adapter", "Отложенная картина", "Отложенная картина"], 3)
    p(
        "Манифесты содержат ID, разбиения, подписи, пути и контрольные суммы файлов. "
        "Для всех 75 пар «фото — seed» сохранены начальные латенты. "
        "Версии предобученных моделей закреплены в models.lock.json."
    )
    p(
        "Примеры референсов показаны для понимания целевого стиля. При выставлении оценок "
        "используются все пять отложенных картин и фиксированный образец IP-Adapter."
    )

    page("4. Обучение LoRA")
    p(
        "Для каждого ранга обучаются только LoRA-параметры слоёв внимания U-Net. "
        "VAE, текстовый энкодер и исходные параметры U-Net заморожены. "
        "Цель обучения — среднеквадратичная ошибка предсказания добавленного шума на латентах картин."
    )
    table(
        ["Параметр", "Значение"],
        [
            ["Ранги / α", "4 / 4 и 16 / 16"],
            ["Batch size", "1"],
            ["Накопление градиента", "4"],
            ["Точность", "fp16"],
            ["Gradient checkpointing", "Включён"],
            ["Шаги оптимизатора", "1000 для каждого ранга"],
            ["Learning rate", str(training[0]["learning_rate"])],
            ["Данные", f"{n_train} картин одного стиля"],
        ],
        [1.2, 1.4],
    )
    chart("training.png", 170)
    p(
        "График показывает сглаженную обучающую ошибку. Для сопоставления методов используются "
        "итоговые чекпойнты после одинакового числа шагов. Качество переноса оценивается на фотографиях "
        "через контуры, признаки DINO и просмотр стиля."
    )
    p(
        "Конфигурации обучения, версии окружения и SHA-256 весов сохранены в train_run.json. "
        "Промежуточные состояния поддерживают продолжение прерванного обучения."
    )

    page("5. Протокол экспериментов")
    p(
        "Все конфигурации получают одинаковые фотографии, промпты, Canny-карты и начальные шумы. "
        "Используются seeds 17, 42 и 123. На каждом изображении выполняется 30 шагов DDIM при η=0, "
        "CFG=7,5 и весе ControlNet 0,8. Прогрев исключён из измерений времени."
    )
    table(
        ["Эксперимент", "Конфигурации"],
        [
            ["Контроль", "Текст + ControlNet"],
            ["IP-Adapter", "Постоянные веса 0,3 / 0,6 / 0,9"],
            ["LoRA", "r=4 / 16, коэффициенты 0,5 / 0,8 / 1,1"],
            ["Расписания IP-Adapter", "Рост 0,3→0,9 и убывание 0,9→0,3"],
            ["Расписания LoRA r=4", "Рост 0,5→1,1 и убывание 1,1→0,5"],
        ],
        [1.1, 2],
    )
    p(
        "Для N=30 шагов линейный рост задаётся как sᵢ = s̄ − 0,3 + 0,6i/(N−1), i=0,…,N−1. "
        "При убывании порядок значений разворачивается. Средние значения равны постоянным "
        "весам 0,6 для IP-Adapter и 0,8 для LoRA. Вес первого шага устанавливается перед генерацией, "
        "после каждого шага callback задаёт вес следующего."
    )
    chart("schedules.png", 160)
    p(
        "Гипотеза эксперимента состоит в различии ролей ранних и поздних шагов. "
        "Изменение влияния стиля может по-разному затрагивать крупную структуру и живописные детали. "
        "Выводы делаются по измерениям этих конкретных расписаний."
    )
    p(
        "Для выбора одного варианта из каждого семейства на dev усредняются нормированные ранги "
        "Edge F1, DINO и стиля. При равенстве используется DINO, затем имя конфигурации. "
        "Окончательные сравнения выполнены после фиксации этого выбора."
    )

    page("6. Результаты настройки на dev")
    p(
        "В таблице показаны средние по пяти фотографиям. Перед усреднением автоматические метрики "
        "усредняются по трём seed каждой фотографии. Стиль оценивается для seed 42. "
        "Остальные конфигурации этого раздела используют ту же выборку."
    )
    table(
        ["Конфигурация", "Edge F1", "DINO", "Стиль"],
        [
            [label(c), *[short(dby[c, k]["mean"]) for k in ["edge_f1", "dino_cosine", "style"]]]
            for c in DEV
        ],
        [2.4, 1, 1, 1],
    )
    p(
        f"Выбраны {label(selected['ip_adapter'])} и {label(selected['lora'])}. "
        "Правило выбора задаёт равный вес трём осям в пределах каждого семейства. "
        "Сырые оценки и подробные ранги сохранены в ratings_dev.csv и dev_ranking.csv."
    )
    p(
        "Небольшой размер dev делает результат чувствительным к набору фотографий. "
        "Поэтому основная оценка выбранных вариантов проводится на двадцати новых фотографиях test."
    )
    p(
        "Контрольный вариант показывает вклад самого стилевого адаптера при том же промпте. "
        "В нём уже присутствует текстовое условие импрессионизма."
    )

    page("7. Сравнение на тестовой выборке")
    p(
        "Средние и 95%-е интервалы получены bootstrap по фотографиям, 2000 повторов. "
        "На каждой фотографии сначала усредняются три seed. "
        "Для разностей используются парные измерения на тех же фотографиях. "
        "Единица bootstrap — фотография."
    )
    p(
        "Для Edge F1 точность и полнота определяются долями контурных пикселей, имеющих пару "
        "на расстоянии до 2 пикселей в другой карте. F1 — их гармоническое среднее. "
        "DINO использует CLS-токен DINOv2-small, L2-нормирование и скалярное произведение "
        "признаков исходной фотографии и результата."
    )
    for metric in ["edge_f1", "dino_cosine", "style"]:
        table(
            [LABELS[metric], "Среднее [95% ДИ]", "Δ к IP 0,6"],
            [
                [label(c), measure_text(tby[c, metric]), short(tby[c, metric]["delta_vs_baseline"])]
                for c in test_configs
            ],
            [1.7, 2.2, 1],
        )
    p(
        "Стилевой балл — среднее трёх оценок 1–5 по палитре, мазку и свету. "
        f"Оценщик — {', '.join(raters)}. Для {tby[BASE, 'style']['n_photos']} фотографий оценён фиксированный seed 42. "
        "Доверительный интервал отражает изменение выборки фотографий при этих оценках."
    )
    flagged = sum(str(r.get("nsfw_flagged", "")).lower() in {"true", "1", "yes"} for r in test)
    p(
        f"Фильтр модели пометил {flagged} тестовых выходов. Для автоматических метрик исключается соответствующая "
        "пара «фото — seed» сразу у всех методов. При визуальной оценке исключается фотография, "
        "если помечен seed 42 хотя бы одного метода. Число учтённых фотографий приведено в test_summary.csv."
    )

    page("8. Влияние параметров")
    chart("lora_parameters.png", 180)
    p(
        "На верхних графиках сопоставляются ранги 4 и 16 при трёх одинаковых коэффициентах применения. "
        "Обучение обоих вариантов занимает одинаковое число шагов. Изменения ранга и силы LoRA "
        "рассматриваются по всем трём осям."
    )
    chart("ip_parameters.png", 180)
    p(
        "Нижние графики показывают изменение результатов при усилении изображения-условия. "
        "Веса 0,3 и 0,9 сравниваются с отправной точкой 0,6. Численные значения относятся к dev."
    )
    table(
        ["Расписание", "Edge F1", "DINO", "Стиль"],
        [
            [label(c), *[short(dby[c, k]["mean"]) for k in ["edge_f1", "dino_cosine", "style"]]]
            for c in [
                BASE,
                "ip_linear_up_0.6",
                "ip_linear_down_0.6",
                "lora_r4_const_0.8",
                "lora_r4_linear_up_0.8",
                "lora_r4_linear_down_0.8",
            ]
        ],
        [2.3, 1, 1, 1],
    )

    pairs = defaultdict(dict)
    for r in test:
        if r["seed"] == 42 and (r["config"], r["photo_id"]) in ratings:
            pairs[r["photo_id"]][r["config"]] = r
    comparable = [
        p
        for p, rows in pairs.items()
        if selected["ip_adapter"] in rows and selected["lora"] in rows
    ]
    ordered = sorted(
        comparable,
        key=lambda p: mean([pairs[p][c]["dino_cosine"] for c in selected.values()]),
        reverse=True,
    )
    if len(ordered) < 4:
        raise ValueError("Для иллюстраций требуется хотя бы четыре полные тестовые пары.")
    for title, subset in [
        ("9. Примеры с высоким DINO", ordered[:2]),
        ("10. Примеры с низким DINO", ordered[-2:]),
    ]:
        page(title)
        p(
            "Примеры выбраны по среднему DINO двух выбранных подходов при seed 42. "
            "Заметки ниже взяты из слепой визуальной оценки. "
            "Подробные комментарии сохранены в ratings_test.csv."
        )
        for photo_id in subset:
            ipc, loc = selected["ip_adapter"], selected["lora"]
            rr = pairs[photo_id]
            photo_grid(
                [rr[ipc]["source_path"], rr[ipc]["image_path"], rr[loc]["image_path"]],
                [f"COCO {photo_id}", label(ipc), label(loc)],
                3,
            )
            for c in [ipc, loc]:
                rating = ratings[c, photo_id]
                p(
                    f"{label(c)}. DINO {short(rr[c]['dino_cosine'])}, Edge F1 {short(rr[c]['edge_f1'])}, "
                    f"стиль {short(rating['style'])}."
                )
                comment = f"Сохранение объектов. {rating['retained']} Появившиеся детали. {rating['appeared']}"
                if len(comment) > 360:
                    comment = comment[:357] + "..."
                p(comment)

    page("11. Ограничения и выводы")
    p(
        "Оценка относится к одному художественному направлению, SD 1.5 и небольшому набору COCO. "
        "Выводы о других стилях, разрешениях и моделях требуют дополнительных прогонов. "
        "У IP-Adapter используется одна картина, у LoRA — сорок обучающих изображений. "
        "Это часть сравниваемых сценариев использования."
    )
    p(
        "Edge F1 чувствителен к текстуре и толщине линий. Живописные мазки могут создавать лишние контуры, "
        "а сглаживание — уменьшать их число. Косинус DINO даёт обобщённую оценку содержания, "
        "поэтому сохранение конкретных объектов дополнительно проверяется визуально."
    )
    p(
        "Визуальная оценка выполнена одним оценщиком для одного seed на фотографию. "
        "Субъективность можно уменьшить привлечением независимых оценщиков. "
        "Для проверки устойчивости обучения потребуются дополнительные seeds обучения LoRA и новая выборка картин."
    )
    table(
        ["Конфигурация", "Время на изображение, с"],
        [[label(c), measure_text(tby[c, "seconds"])] for c in test_configs],
        [1.5, 2],
    )
    p(
        f"Время генерации записано с синхронизацией CUDA на устройстве {gpu}. "
        "Загрузка моделей, прогрев и обучение исключены из этой величины. "
        "Для интерпретации времени требуется учитывать версии библиотек и окружение в run.json."
    )
    for method, name in [("ip_adapter", "IP-Adapter"), ("lora", "LoRA")]:
        c = selected[method]
        pieces = []
        for metric in ["edge_f1", "dino_cosine", "style"]:
            r = tby[c, metric]
            pieces.append(
                f"{LABELS[metric]} {short(r['delta_vs_baseline'])} "
                f"[{short(r['delta_low'])}; {short(r['delta_high'])}]"
            )
        p(
            f"Для выбранного {name} парные изменения к baseline составляют "
            + ", ".join(pieces)
            + "."
        )
    p(
        "При практическом выборе учитываются одновременно три оценки, ошибки в примерах и стоимость обучения. "
        "Веса LoRA можно повторно применять к новым фотографиям. "
        "IP-Adapter позволяет задавать визуальное условие готовой картиной."
    )

    page("12. Воспроизводимость и материалы")
    p(
        "В репозитории сохранены исходные манифесты, параметры baseline, начальные шумы и фиксация моделей. "
        "Загрузка COCO выполняется по HTTPS через Amazon S3. "
        "Проверка SHA-256 связывает данные с исходным разбиением и измерениями."
    )
    p(
        "Артефакты экспериментов включают train_run.json и loss.csv для двух рангов, "
        "run.json и PNG для генераций, generations.csv для автоматических метрик, "
        "ratings_dev.csv и ratings_test.csv для визуальных оценок. "
        "selection.json фиксирует выбор по dev. В test_summary.csv сохранены средние, "
        "интервалы и парные разности к baseline."
    )
    p(
        "Последовательность запуска приведена в README и ноутбуке Colab. "
        "Она охватывает подготовку данных, обучение двух LoRA, dev-прогоны, просмотр, "
        "выбор вариантов, test-прогоны и формирование отчёта. "
        "На демо запускается генерация одного изображения через каждый подход с одинаковыми входами."
    )
    heading("Источники")
    for s in [
        "[1] Hu et al. LoRA, 2021. https://arxiv.org/abs/2106.09685",
        "[2] Ye et al. IP-Adapter, 2023. https://arxiv.org/abs/2308.06721",
        "[3] Zhang et al. ControlNet, 2023. https://arxiv.org/abs/2302.05543",
        "[4] DINOv2-small. https://huggingface.co/facebook/dinov2-small",
        "[5] Stable Diffusion 1.5. https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
        "[6] WikiArt. https://huggingface.co/datasets/huggan/wikiart",
        "[7] COCO. https://cocodataset.org/",
    ]:
        p(s)
    p(
        f"Документ сформирован из фактических таблиц эксперимента. Шрифт {font_name}, 12 пт. "
        "Текстовые выводы дополнены численными парными разностями и комментариями оценщика."
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    draft = output.with_name(output.stem + ".tmp.pdf")

    def footer(canvas, doc):
        canvas.setFont("Report", 12)
        canvas.drawCentredString(A4[0] / 2, 25, str(doc.page))

    doc = SimpleDocTemplate(
        str(draft),
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=38,
        bottomMargin=45,
        title="Диффузионные методы переноса стиля",
        author=author,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    count = len(PdfReader(draft).pages)
    if not 10 <= count <= 15:
        raise ValueError(
            f"Получилось {count} страниц. Проверьте длинные комментарии и вёрстку в {draft}."
        )
    draft.replace(output)
    print(f"{output} — {count} страниц, {font_name} 12 пт.")
