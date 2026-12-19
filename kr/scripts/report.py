"""Render docs/report.md with measured tables and plots."""

import csv
import platform
import re
import subprocess
from pathlib import Path

import matplotlib
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path("results")
rows = list(csv.DictReader((root / "summary.csv").open()))
gpu = any(r["mode"] == "gpu" for r in rows)
fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for font, suffix in [("body", ""), ("bold", "-Bold")]:
    pdfmetrics.registerFont(TTFont(font, str(fonts / f"DejaVuSans{suffix}.ttf")))
c = Canvas("docs/report.pdf", pagesize=A4)
c.setTitle("МАИ · Вариант 10 · Обратная трассировка лучей")
ink = "#19304A"
teal = "#096766"


def label(x, y, text, font="body", size=11, color=ink):
    c.setFillColor(color)
    c.setFont(font, size)
    c.drawString(x, y, text)


def para(s, size=11):
    global y
    for line in simpleSplit(s, "body", size, 482):
        label(56, y, line, size=size)
        y -= size * 1.52
    y -= 11


def picture(file, caption="", limit=245):
    global y
    w, h = Image.open(root / file).size
    scale = min(480 / w, limit / h)
    y -= scale * h
    c.drawImage(str(root / file), (595 - w * scale) / 2, y, w * scale, h * scale)
    y -= 16
    if caption:
        para(caption, 9.5)


def table(key):
    global y
    data = [r for r in rows if r["factor"] == key]
    if not data:
        para(
            "Замеров этой серии пока нет. Для полного исследования нужен режим full на NVIDIA."
        )
        return
    picture(key + ".png")
    cols = [57, 137, 209, 272, 342, 409, 466]
    for x, s in zip(
        cols,
        [
            "Значение",
            "CPU, мс",
            "GPU, мс",
            "Ядро, мс",
            "CPU/GPU",
            "Лучи CPU",
            "Лучи GPU",
        ],
    ):
        label(x, y, s, "bold", 8, teal)
    y -= 17

    def number(row, k):
        return f"{float(row[k]):.3f}" if row.get(k) else "—"

    for value in dict.fromkeys(r["value"] for r in data):
        pair = {r["mode"]: r for r in data if r["value"] == value}
        a, b = pair["cpu"], pair.get("gpu", {})
        for x, s in zip(
            cols,
            [
                value,
                number(a, "ms"),
                number(b, "ms"),
                number(b, "kernel_ms"),
                number(a, "speedup"),
                a["rays"],
                b.get("rays", "—"),
            ],
        ):
            label(x, y, s, size=8.5)
        y -= 16
    y -= 10
    if key == "launch" and gpu:
        best = min(
            (r for r in data if r["mode"] == "gpu"),
            key=lambda r: float(r["kernel_ms"]),
            default=None,
        )
        if best:
            para(
                "Минимальная медиана времени ядра среди успешных запусков у "
                + best["value"]
                + " блоков × потоков."
            )
    if key == "bounds":
        cpu = [float(r["ms"]) for r in data if r["mode"] == "cpu"]
        para(f"Отношение медиан CPU без сфер и со сферами равно {cpu[0] / cpu[1]:.2f}.")


def insert(key):
    if key == "movie":
        name = "final" if (root / "final.mp4").exists() else "preview"
        lines = (root / (name + ".txt")).read_text().splitlines()
        n = int(lines[0])
        fps = 30 if name == "final" else 16
        para(
            f"{name}.mp4 · {n} кадров · {lines[2].split()[0]} × {lines[2].split()[1]} · {fps} кадров/с · {n / fps:g} с."
        )
        for j in [n // 2, n - 1]:
            picture(f"view_{j}.png", f"Кадр {j}.", 195)
    elif key == "environment":
        para(
            platform.platform()
            + " · Python "
            + platform.python_version()
            + " · сборка из командной строки, -O3."
        )
        para(subprocess.check_output(["c++", "--version"], text=True).splitlines()[0])
        if gpu:
            para((root / "device.txt").read_text(), 10)
            log = (
                (root / "verify.log").read_text().splitlines()
                if (root / "verify.log").exists()
                else []
            )
            for line in log:
                if line.startswith(
                    ("Model name:", "Mem:", "CUDA compilation tools", "overlay ")
                ):
                    para(" ".join(line.split()), 9)
            para(
                "Режим "
                + (
                    (root / "mode.txt").read_text()
                    if (root / "mode.txt").exists()
                    else "см. параметры серий"
                )
                + ". Полная конфигурация приведена в журнале проверки."
            )
        else:
            local = root / "machine.txt"
            if local.exists():
                para(local.read_text().strip())
            para(
                "Доступны только данные CPU. Для замеров CUDA и сравнения требуется сеанс Linux с NVIDIA."
            )
    elif key == "alpha":
        r = next(r for r in rows if r["factor"] == "size" and r["mode"] == "cpu")
        a = float(r["alpha"])
        para(
            f"Для {r['value']} оценка α = {a:.6f}. Предел модели для цикла с записью равен {1 / (1 - a):.1f}."
            if a < 1
            else "Доля цикла близка к единице."
        )
    elif key == "comparison":
        if gpu and (root / "comparison.csv").exists():
            for r in csv.DictReader((root / "comparison.csv").open()):
                para(
                    f"{r['scene']}   max {r['max_rgb']}   MAE {float(r['mae']):.4f}   доля выше 3 — {float(r['fraction_gt_3']):.3%}",
                    10,
                )
        else:
            para("Парная проверка не выполнена. Данные об отклонениях отсутствуют.")
    elif key == "conclusion":
        speeds = [
            float(r["speedup"])
            for r in rows
            if r["factor"] == "size" and r["mode"] == "gpu"
        ]
        para(
            f"В серии разрешений отношение времён CPU/GPU составило от {min(speeds):.2f} до {max(speeds):.2f}."
            if speeds
            else "На основании измерений CPU нельзя сделать вывод о величине ускорения CUDA."
        )
    else:
        table(key)


title, *pages = Path("docs/report.md").read_text().split("\n## ")
lines = title.splitlines()
for j, l in enumerate(lines[1:]):
    if l:
        c.setFont("body", 12)
        c.setFillColor(ink)
        c.drawCentredString(
            297,
            755
            - 21 * j
            - (110 if j >= 4 else 0)
            - (158 if j >= 7 else 0)
            - (75 if j >= 11 else 0),
            l,
        )
c.setFillColor(teal)
c.setFont("bold", 21)
c.drawCentredString(297, 470, lines[0][2:])
c.setFont("bold", 10)
c.drawCentredString(
    297, 414, "ЧЕРНОВИК   /   " + ("CPU + CUDA" if gpu else "ТОЛЬКО CPU")
)
c.showPage()
for i, page in enumerate(pages, 2):
    head, body = page.split("\n", 1)
    label(
        56,
        795,
        "МАИ    /    ПГП И ТПП                                         ВАРИАНТ 10     •     ЧЕРНОВИК",
        "bold",
        9,
        teal,
    )
    label(56, 746, head, "bold", 17)
    y = 706
    for s in body.strip().split("\n\n"):
        if s.startswith("@"):
            insert(s[1:])
        elif s.startswith("!"):
            caption, file = re.fullmatch(r"!\[(.*)\]\((.*)\)", s).groups()
            picture(file, caption, 205 if file.startswith("ssaa") else 245)
        else:
            para(s)
    assert y > 35, (head, y)
    c.setStrokeColor("#B2C7CD")
    c.line(56, 52, 539, 52)
    label(56, 34, "Обратная трассировка лучей", size=9)
    label(495, 34, f"{i} / {len(pages) + 1}", size=9)
    c.showPage()
c.save()
