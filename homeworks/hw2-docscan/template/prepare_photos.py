"""Импорт собственных фотографий в data/ без изменений docscan.py.

Использование: python prepare_photos.py /путь/к/фотографиям
Исходные файлы называются 01.jpg ... 18.jpg (допускаются jpeg и png).
"""

import argparse
import json
import re
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PATTERN = re.compile(r"^(0[1-9]|1[0-8])\.(jpg|jpeg|png)$", re.I)
LIMIT = 1024 * 1024


def compress_image(img):
    height, width = img.shape[:2]
    if max(height, width) > 2000:
        factor = 2000 / max(height, width)
        img = cv2.resize(img, (round(width * factor), round(height * factor)),
                         interpolation=cv2.INTER_AREA)
    while True:
        for quality in (92, 88, 84, 80, 75, 70, 65, 60, 55):
            ok, encoded = cv2.imencode(".jpg", img,
                                      [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and len(encoded) <= LIMIT:
                return encoded.tobytes(), img.shape[1], img.shape[0], quality
        height, width = img.shape[:2]
        if max(height, width) < 300:
            raise RuntimeError("Не удалось уменьшить изображение до 1 МБ")
        img = cv2.resize(img, (round(width * 0.85), round(height * 0.85)),
                         interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Подготовить 18 своих фото для ДЗ")
    parser.add_argument("source", type=Path, help="Папка со своими 01.jpg ... 18.jpg")
    parser.add_argument("--replace", action="store_true",
                        help="Заменить импортированные фото и сбросить их старую разметку")
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error("Исходная папка не найдена")
    images = {}
    for p in sorted(args.source.iterdir()):
        match = PATTERN.fullmatch(p.name)
        if match:
            no = int(match.group(1))
            if no in images:
                parser.error(f"Несколько фото для номера {no:02d}")
            images[no] = p
    if not images:
        parser.error("Не найдены изображения с именами 01.jpg ... 18.jpg")
    DATA.mkdir(exist_ok=True)
    ann_path = DATA / "corners.json"
    annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
    manifest_path = DATA / "media_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for number, source in images.items():
        target = DATA / f"{number:02d}.jpg"
        if target.exists() and not args.replace:
            parser.error(f"{target.name} уже существует; для замены --replace")
    for number, source in images.items():
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            parser.error(f"Не удалось прочитать {source}; экспортируй фото в JPEG/PNG")
        raw_size = [int(img.shape[1]), int(img.shape[0])]
        data, width, height, quality = compress_image(img)
        target = DATA / f"{number:02d}.jpg"
        target.write_bytes(data)
        annotations.pop(target.name, None)
        manifest[target.name] = {
            "source_name": source.name,
            "original_size": raw_size,
            "final_size": [width, height],
            "bytes": len(data),
            "jpeg_quality": quality,
            "origin": "user_supplied_photo",
        }
        print(f"{target.name}: {width}x{height}, {len(data) // 1024} KiB")
    if ann_path.exists():
        ann_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    missing = [f"{i:02d}.jpg" for i in range(1, 19) if not (DATA / f"{i:02d}.jpg").exists()]
    if missing:
        print("Пока отсутствуют:", ", ".join(missing))
    else:
        print("Все 18 фото есть. Следующий шаг: python docscan.py annotate data/*.jpg --ann data/corners.json")
    print("Разметка импортированных кадров сброшена: координаты следует поставить заново.")


if __name__ == "__main__":
    main()
