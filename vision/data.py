"""Builds the training photos and labels from the downloaded sets. Nothing it writes goes into the repo.

    python -m vision.data --cache .cache/vision

Expects, inside --cache:
    rasoi/     RASOI Challenge Dataset, unzipped (Kaggle, Food Computing Lab, Ashoka University, CC BY-NC-SA 4.0)
    sohl/      SohlHealth/sohl-multidish-yolo-dataset (Hugging Face, MIT)
    indian80/  iamsouravbanerjee/indian-food-images-dataset, unzipped (Kaggle, Google Images, licence unclear)

Writes yolo/ (photos with boxes) and crops/ (one dish per picture, sorted by dish_id).
    train   RASOI composite thalis, 85%
    tune    the other 15%: used to choose settings
    test    the 40 photos RASOI published as its validation set: scored once, never used to choose anything
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

LABELS = Path(__file__).parent / "rasoi_labels.csv"
SHARED = "rasoi/Share with participants/Share with participants"
TUNE = 0.15
MAX_SIDE = 1600
MIN_BOXES = 3  # a dish with fewer training boxes is not taught to the detector under its own name
MIXED = "mixed_veg_curry"

# Folders of the 80-dish set that show one of our dishes. Checked by name only; its photos are web pictures.
INDIAN80 = {
    "aloo_gobi": "aloo_gobi", "aloo_matar": MIXED, "aloo_methi": MIXED, "aloo_shimla_mirch": "aloo_capsicum",
    "bhatura": "bhatura", "bhindi_masala": "bhindi_masala", "biryani": "chicken_biryani", "boondi": "boondi",
    "butter_chicken": "butter_chicken", "chana_masala": "chana_masala", "chapati": "chapati",
    "chicken_tikka_masala": "chicken_curry", "dal_makhani": "dal_makhani", "dal_tadka": "dal_tadka",
    "dum_aloo": "aloo_curry", "gulab_jamun": "gulab_jamun", "kadai_paneer": "capsicum_paneer",
    "kadhi_pakoda": "kadhi", "kofta": "kofta_curry", "naan": "naan", "palak_paneer": "palak_paneer",
    "paneer_butter_masala": "paneer_butter_masala", "phirni": "rice_kheer", "poha": "poha", "rasgulla": "rasgulla",
}


def load_labels() -> dict[str, str]:
    with open(LABELS, newline="", encoding="utf-8") as f:
        return {row["label"]: row["dish_id"] for row in csv.DictReader(f)}


def _sheet(path):
    import openpyxl
    rows = openpyxl.load_workbook(path, read_only=True).active.iter_rows(min_row=2, values_only=True)
    return [r for r in rows if r[0] and r[1]]


def read_boxes(sheet, labels) -> dict[str, list]:
    """file name -> [(dish_id, x1, y1, x2, y2)], pixels of the upright photo"""
    out = defaultdict(list)
    for name, shape, attributes, *_ in _sheet(sheet):
        s = json.loads(shape)
        dish = labels[json.loads(attributes)["name"].strip().lower()]
        out[name.strip()].append((dish, s["x"], s["y"], s["x"] + s["width"], s["y"] + s["height"]))
    return dict(out)


def plate_number(name) -> int:
    return int(re.sub(r"[^0-9]", "", name))


def _upright(path):
    from PIL import Image, ImageOps
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _is_tune(name) -> bool:
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % 1000 < 1000 * TUNE


def _crop(image, box, out: Path):
    x1, y1, x2, y2 = box
    pad = 0.05 * max(x2 - x1, y2 - y1)
    piece = image.crop((max(0, x1 - pad), max(0, y1 - pad), min(image.width, x2 + pad), min(image.height, y2 + pad)))
    piece.thumbnail((512, 512))
    out.parent.mkdir(parents=True, exist_ok=True)
    piece.save(out, quality=92)


def _write_yolo(image, boxes, stem, folder: Path, split, names):
    w, h = image.size
    lines = [f"{names.index(dish)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
             for dish, x1, y1, x2, y2 in boxes]
    for kind in ("images", "labels"):
        (folder / kind / split).mkdir(parents=True, exist_ok=True)
    small = image.copy()
    small.thumbnail((MAX_SIDE, MAX_SIDE))
    small.save(folder / "images" / split / f"{stem}.jpg", quality=92)
    (folder / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")


def _yaml(folder, names):
    lines = [f"path: {folder.resolve()}", "train: images/train", "val: images/tune", "test: images/test", "names:"]
    (folder / "data.yaml").write_text("\n".join(lines + [f"  {i}: {n}" for i, n in enumerate(names)]) + "\n")


def build(cache: Path):
    labels = load_labels()
    shared = cache / SHARED
    composite = read_boxes(shared / "COMPOSITE THALI/ANNOTATION/Annotation.xlsx", labels)
    official = read_boxes(cache / "rasoi/Validation Set/Validation Set/validation_set.xlsx", labels)
    photos = [("tune" if _is_tune(n) else "train", shared / "COMPOSITE THALI/RAW IMAGES" / n, b)
              for n, b in sorted(composite.items())]
    photos += [("test", cache / "rasoi/Validation Set/Validation Set/Thali images_validation" / n, b)
               for n, b in sorted(official.items())]

    count = Counter(d for split, _, boxes in photos if split == "train" for d, *_ in boxes)
    names = sorted(d for d, n in count.items() if n >= MIN_BOXES)
    for old in ("yolo", "yolo1", "crops"):
        shutil.rmtree(cache / old, ignore_errors=True)
    skipped = Counter()
    for split, path, boxes in photos:
        image, stem = _upright(path), f"rasoi_{split}_{re.sub(r'[^0-9]', '', path.stem)}"
        # A dish the detector does not know stays a box in the one-class set, and is left out of the other.
        # In test it is counted, so a missing dish shows up in the score text and is not hidden.
        known = [b for b in boxes if b[0] in names]
        skipped.update((split, b[0]) for b in boxes if b[0] not in names)
        _write_yolo(image, known, stem, cache / "yolo", split, names)
        _write_yolo(image, [("dish", *b[1:]) for b in boxes], stem, cache / "yolo1", split, ["dish"])
        for i, (dish, *box) in enumerate(boxes):
            _crop(image, box, cache / "crops" / split / dish / f"{stem}_{i}.jpg")

    seen = set()  # the SOHL set stores three altered copies of each photo; one is enough
    for path in sorted((cache / "sohl/images").iterdir()):
        source = path.name.split(".rf.")[0]
        rows = (cache / "sohl/labels" / f"{path.stem}.txt").read_text().split("\n")
        rows = [r.split() for r in rows if r.strip()]
        if source in seen or not rows:
            continue
        seen.add(source)
        image = _upright(path)
        boxes = []
        for _, *v in rows:
            if len(v) == 4:
                cx, cy, w, h = map(float, v)
                boxes.append(("dish", *((cx - w / 2) * image.width, (cy - h / 2) * image.height,
                                        (cx + w / 2) * image.width, (cy + h / 2) * image.height)))
        _write_yolo(image, boxes, f"sohl_{len(seen)}", cache / "yolo1", "train", ["dish"])

    for name, label in _sheet(shared / "STANDALONE RECIPE/ANNOTATION/Annotation.xlsx"):
        number = re.sub(r"[^0-9]", "", name)
        path = next((shared / "STANDALONE RECIPE/RAW IMAGES").glob(f"PLATE {number}.*"))
        image = _upright(path)
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        folder = cache / "standalone"
        folder.mkdir(exist_ok=True)
        image.save(folder / f"{number}_{labels[label.strip().lower()]}.jpg", quality=92)

    for folder, dish in INDIAN80.items():
        for path in sorted((cache / "indian80/Indian Food Images/Indian Food Images" / folder).iterdir()):
            image = _upright(path)
            _crop(image, (0, 0, *image.size), cache / "crops" / "web" / dish / f"{folder}_{path.stem}.jpg")

    _yaml(cache / "yolo", names)
    _yaml(cache / "yolo1", ["dish"])
    print({s: sum(p[0] == s for p in photos) for s in ("train", "tune", "test")}, "photos;", len(names), "dishes:", names)
    print("boxes of dishes the detector does not know:", dict(skipped))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path(".cache/vision"))
    build(ap.parse_args().cache)


if __name__ == "__main__":
    main()
