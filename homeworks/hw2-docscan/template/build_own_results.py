"""Запускает измерения только на реальных, импортированных и размеченных 18 кадрах.

python build_own_results.py
python build_own_results.py --camera
python build_own_results.py --video-source /путь/к/собственному_ролику.mp4
"""

import argparse
import csv
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out" / "own"


def execute(args, commands):
    command = [sys.executable, "docscan.py"] + args
    run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    commands.append(" ".join(shlex.quote(s) for s in command))
    if run.returncode:
        raise RuntimeError(f"Ошибка команды: {commands[-1]}\n{run.stderr}\n{run.stdout}")
    reports = []
    for line in run.stdout.splitlines():
        try:
            reports.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not reports:
        raise RuntimeError("Программа не вернула JSON: " + commands[-1])
    return reports[-1]


def read_eval(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value):
    return "—" if value is None or str(value) == "" else str(value)


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join(
        "| " + " | ".join(map(fmt, r)) + " |" for r in rows) + "\n"


def build_report(noise, added, edges, evaluations, videos, scans):
    lines = ["# Результаты на собственных кадрах", "",
             "Этот файл создан по 18 импортированным снимкам и разметке data/corners.json. "
             "Числа получены программой, а не взяты из учебного sample_data.", "",
             "## Исходные фотографии", "",
             "Номера 01–15 — лист A4, 16–18 — негативные случаи. Это оригинальные снимки "
             "после уменьшения для выполнения ограничений задания.", ""]
    for n in range(1, 19, 3):
        lines.append("| " + " | ".join(
            f"![{i:02d}.jpg](data/{i:02d}.jpg)" for i in range(n, n + 3)) + " |")
    lines += ["", "## Измерение шума", "",
             table(["Кадр", "Условие (по плану)", "Оценка σ"],
                   [[f"{n:02d}.jpg", tag, noise[n].get("noise_sigma")]
                    for n, tag in ((1, "день"), (7, "лампа"), (4, "полумрак"))]),
             "", "### Искусственно добавленный шум к 01.jpg", "",
             table(["Добавлено σ", "Оценка σ", "σ фильтра", "Остаток: измерен", "По формуле"],
                   [[v, added[v].get("noise_sigma_noisy"), added[v].get("filter_sigma"),
                     added[v].get("noise_after_measured"), added[v].get("noise_after_predicted")]
                    for v in (5, 10, 25)]), "", "## Края и закрытие текста", "",
             table(["Кадр", "Настройка", "Порог Canny", "Краёв, %", "Отрезков Хафа"],
                   [[f"{n:02d}.jpg", setting, x.get("canny"), x.get("edge_pct"), x.get("segments")]
                    for (n, setting), x in edges.items()]), "",
             "Примеры карт краёв:", "",
             "![Края 02, по умолчанию](out/own/edges_02_auto.png)", "",
             "![Края 02, без закрытия текста](out/own/edges_02_noclose.png)", "",
             "## IoU на 18 кадрах (20 зёрен при медианных порогах, 1 — при фиксированных)", ""]
    for key, label in (("auto", "Медианные пороги"), ("fixed", "Canny 50/150")):
        rows, summary = evaluations[key]
        lines += [f"### {label}", "",
                  table(["Фото", "Лист", "Контуры IoU / мс", "Хаф IoU / мс", "Auto IoU / мс", "Хаф, успехи / 20"],
                        [[r["file"], "да" if r["sheet"] == "True" else "нет",
                          fmt(r["contour_iou"]) + " / " + fmt(r["contour_ms"]),
                          fmt(r["hough_iou"]) + " / " + fmt(r["hough_ms"]),
                          fmt(r["auto_iou"]) + " / " + fmt(r["auto_ms"]),
                          (fmt(r.get("hough_ok_of_20")) + "/20" if key == "auto" else "—")] for r in rows]), "",
                  table(["Путь", "Успешно (из 15)", "Средний IoU", "Негативы отвергнуты (из 3)", "Среднее время, мс"],
                        [[method, values.get("found_iou_ok"), values.get("mean_iou"),
                          values.get("rejected"), values.get("mean_ms")]
                         for method, values in summary["summary"].items()]), ""]
    base = evaluations["auto"][0]
    fixed = evaluations["fixed"][0]
    positives = [r for r in base if r["sheet"] == "True"]
    positives_fixed = [r for r in fixed if r["sheet"] == "True"]
    n_auto = sum(float(r["auto_iou"]) >= 0.9 for r in positives)
    n_fixed = sum(float(r["auto_iou"]) >= 0.9 for r in positives_fixed)
    lines += ["## Сравнение и отказы", "",
              f"Метод auto: при медианных порогах найдено с IoU ≥ 0.9 **{n_auto}/15**, "
              f"при фиксированных 50/150 — **{n_fixed}/15**.", "",
              "### Сравнение контуров и Хафа на собственных снимках", "",
              "Синий контур — ручная разметка, зелёный — результат алгоритма.", ""]
    for winner, loser, label in (("contour", "hough", "Преимущество контуров"),
                                  ("hough", "contour", "Преимущество Хафа")):
        selected = sorted((r for r in positives
                           if float(r[winner + "_iou"]) >= 0.9
                           and float(r[loser + "_iou"]) < 0.9),
                          key=lambda r: float(r[winner + "_iou"]) - float(r[loser + "_iou"]),
                          reverse=True)[:2]
        lines += [f"**{label}: {len(selected)} явно выигранных кадров.**", ""]
        if not selected:
            lines += ["В этом наборе не обнаружено кадров, где один путь успешен, "
                      "а другой ошибается. Не придумывайте такие примеры.", ""]
        for row in selected:
            filename = row["file"][:-4]
            lines += [f"Кадр {filename}: IoU {winner} = {row[winner + '_iou']}, "
                      f"{loser} = {row[loser + '_iou']}.", "",
                      f"![{winner} на {filename}](out/own/eval_auto/{filename}_{winner}.jpg)", "",
                      f"![{loser} на {filename}](out/own/eval_auto/{filename}_{loser}.jpg)", ""]
    lines += ["### Три негативных кадра", "",
              table(["Кадр", "Контуры отвергли", "Хаф отверг", "Auto отверг"],
                    [[r["file"], "да" if r["contour_found"] == "False" else "нет",
                      "да" if r["hough_found"] == "False" else "нет",
                      "да" if r["auto_found"] == "False" else "нет"]
                     for r in base if r["sheet"] == "False"]), "",
              "Для объяснения неудач рассмотрите карты краёв и признаки прямоугольного "
              "объекта. Для сравнения алгоритмов не используйте отрицательные кадры "
              "как успешное обнаружение листа.", "",
              "## Выпрямление и бинаризация кадра 07 с боковым светом", ""]
    for method in ("otsu", "adaptive", "flat"):
        if method in scans:
            lines += [f"### {method}", "", f"![{method}](out/own/07_{method}.png)", ""]
    lines += ["## Видео", ""]
    if videos:
        lines += [f"Источник: {videos['source']}. Процессор: {platform.processor() or platform.machine()}. "
                  f"Разрешение сохранённого видео: {videos.get('resolution', 'не определено')} пикселей; "
                  f"размер: {videos.get('size_mb', 'не определён')} МБ. "
                  "Скорость измерена на машине расчёта, а не на пользовательском ноутбуке.", "",
                  table(["Метод", "Кадров", "FPS", "Кадров с листом, %", "Медиана detect, мс"],
                        [[m, p.get("frames"), p.get("fps"), p.get("found_pct"), p.get("detect_ms_median")]
                         for m, p in videos["results"].items()]), "",
                  "[Видео с нарисованной рамкой](out/video.mp4)", ""]
    else:
        lines += ["Живая запись с камеры ещё не выполнена. Для измерения трёх методов "
                  "запустите `python build_own_results.py --camera --only-video` на ноутбуке с камерой.", ""]
    lines += ["## Интерпретация для REPORT.md", "",
              "На основе автоматически выбранных примеров напишите причины преимущества "
              "каждого пути через замкнутость границы, конкурирующие линии и перекрытия. "
              "Если успешных примеров меньше двух на каждый путь, укажите это честно. "
              "Оцените негативы 16–18 и объясните найденные отказы. "
              "Этот раздел содержит измерения, но не заменяет ваш анализ причин.", ""]
    own_text = "\n".join(lines)
    (ROOT / "OWN_RESULTS.md").write_text(own_text, encoding="utf-8")
    primary = ROOT / "REPORT.md"
    if primary.exists():
        marker = "## 8. Собственные фото и видео — измерения"
        original = primary.read_text(encoding="utf-8").split(marker, 1)[0].rstrip()
        original = original.replace(
            "**Ограничение данных:** в архиве есть только учебный sample_data: четыре синтетических кадра с листом, один без листа и clip.mp4. Собственные 18 фотографий и запись камеры не предоставлены. Данные курса не выдаются за собственные. Изображений text-lamp.png и text-gt.png из L3 нет. Поэтому экспериментальная часть по личным данным, трём негативным кадрам и камере остаётся невыполненной; этот отчёт не означает выполнение всей рубрики на 100 баллов.",
            "**Данные:** разделы 1–7 относятся к учебному sample_data и содержат исходные контрольные измерения. Раздел 8 сформирован на основе импортированных собственных фотографий и размеченных углов. Сведения о видео в разделе 8 приводятся только после реального запуска; ответы по личным кадрам необходимо дополнить интерпретацией."
        )
        primary.write_text(original + "\n\n" + marker + "\n\n" +
                           "\n".join(lines[2:]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", action="store_true", help="Три 10-секундных прогона на живой камере")
    group.add_argument("--video-source", help="Свой 10-секундный ролик для трёх одинаковых прогонов")
    parser.add_argument("--only-video", action="store_true",
                        help="Не пересчитывать фото, добавить только видео к прошлым результатам")
    args = parser.parse_args()
    if args.only_video and not (args.camera or args.video_source):
        parser.error("С --only-video укажите --camera или --video-source")
    photos = [DATA / f"{n:02d}.jpg" for n in range(1, 19)]
    missing = [p.name for p in photos if not p.exists()]
    if missing:
        parser.error("Не хватает фотографий: " + ", ".join(missing))
    annot_path = DATA / "corners.json"
    if not annot_path.exists():
        parser.error("Сначала разметьте фотографии через docscan.py annotate")
    annotation = json.loads(annot_path.read_text(encoding="utf-8"))
    if set(annotation) != {p.name for p in photos}:
        parser.error("Разметка должна содержать ровно 01.jpg … 18.jpg")
    if any(annotation[f"{n:02d}.jpg"] is None for n in range(1, 16)):
        parser.error("Фото 01–15 должны иметь четыре угла в разметке")
    if any(annotation[f"{n:02d}.jpg"] is not None for n in range(16, 19)):
        parser.error("Фото 16–18 должны быть размечены клавишей n (null)")
    for n in range(1, 16):
        q = annotation[f"{n:02d}.jpg"]
        if not isinstance(q, list) or len(q) != 4 or any(len(p) != 2 for p in q):
            parser.error(f"Неверная разметка {n:02d}.jpg")
    OUT.mkdir(parents=True, exist_ok=True)
    commands = []
    if args.only_video:
        prev = OUT / "own_results.json"
        if not prev.exists():
            parser.error("Сначала запустите python build_own_results.py без --only-video")
        old = json.loads(prev.read_text(encoding="utf-8"))
        noise = {int(k): v for k, v in old["noise"].items()}
        added = {int(k): v for k, v in old["added"].items()}
        edges = {(int(key.split("_", 1)[0]), key.split("_", 1)[1]): value
                 for key, value in old["edges"].items()}
        evaluations = {setting: (read_eval(f"out/own/eval_{setting}.csv"), old["eval"][setting])
                       for setting in ("auto", "fixed")}
        scans = old["scans"]
    else:
        noise = {n: execute(["noise", f"data/{n:02d}.jpg"], commands)
                 for n in (1, 7, 4)}
        added = {n: execute(["noise", "data/01.jpg", "--add-sigma", str(n)], commands)
                 for n in (5, 10, 25)}
        edges = {}
        for n in (2, 12):
            for setting, flags in (("auto", []), ("noclose", ["--close", "0"]),
                                   ("fixed", ["--canny", "50,150"])):
                edges[(n, setting)] = execute(["edges", f"data/{n:02d}.jpg", *flags,
                                               "-o", f"out/own/edges_{n:02d}_{setting}.png"], commands)
        evaluations = {}
        for setting, flags in (("auto", []), ("fixed", ["--canny", "50,150"])):
            csvfile = f"out/own/eval_{setting}.csv"
            result = execute(["eval", "data", "--ann", "data/corners.json", "--seeds", "20" if setting == "auto" else "1",
                              *flags, "--csv", csvfile, "--overlays", f"out/own/eval_{setting}"], commands)
            evaluations[setting] = (read_eval(csvfile), result)
        scans = {}
        corners = ",".join(str(float(value)) for pair in annotation["07.jpg"] for value in pair)
        for method in ("otsu", "adaptive", "flat"):
            scans[method] = execute(["scan", "data/07.jpg", "--corners", corners,
                                     "--binarize", method, "-o", f"out/own/07_{method}_scan.jpg",
                                     "--bw", f"out/own/07_{method}.png"], commands)
    video = None
    if args.camera or args.video_source:
        src = "0" if args.camera else args.video_source
        video = {"source": "живая камера 0" if args.camera else src, "results": {}}
        for method in ("contour", "hough", "auto"):
            flags = [] if args.camera else ["--no-window"]
            duration = "10" if args.camera else "0"
            save = ["--save", "out/video.mp4"] if method == "auto" else []
            video["results"][method] = execute(["video", "--source", src,
                                                  "--method", method, "--seconds", duration,
                                                  "--canny", "50,150", *flags, *save], commands)
        movie = OUT.parent / "video.mp4"
        cap = cv2.VideoCapture(str(movie))
        if cap.isOpened():
            video["resolution"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                   int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        cap.release()
        video["size_mb"] = round(movie.stat().st_size / (1024 * 1024), 2)
        if movie.stat().st_size > 10 * 1024 * 1024:
            print("Внимание: out/video.mp4 больше 10 МБ; уменьшите разрешение видео.")
    history = OUT / "own_commands.txt"
    previous = history.read_text(encoding="utf-8") if args.only_video and history.exists() else ""
    history.write_text(previous + "\n".join(commands) + "\n", encoding="utf-8")
    (OUT / "own_results.json").write_text(json.dumps({
        "noise": noise, "added": added,
        "edges": {f"{n}_{setting}": v for (n, setting), v in edges.items()},
        "eval": {key: result[1] for key, result in evaluations.items()},
        "scans": scans, "video": video}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_report(noise, added, edges, evaluations, video, scans)
    print("Готово: OWN_RESULTS.md, out/own/eval_*.csv, карты краёв, сканы, наложения")
    if video:
        print("Снято и сохранено видео out/video.mp4")
    else:
        print("Для видео запустите повторно с --camera (локально с камерой)")


if __name__ == "__main__":
    main()
