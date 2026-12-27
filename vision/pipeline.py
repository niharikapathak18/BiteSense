"""The conventional pipeline on one photo.

    import vision
    vision.ready()                 # True when the trained weights and PyTorch are on this machine
    vision.predict("plate.jpg")    # a MealResult, pipeline="conventional"

    python -m vision.pipeline plate.jpg
    python -m vision.pipeline --batch photos.csv --out conventional.jsonl    # columns image_id, plate_id, path

Steps: YOLO finds the dishes, EfficientNet names each one, MobileSAM outlines it, vision.mass gives the
weight and its range, and the nutrition table gives the nutrients.
"""
import argparse
import csv
import json
import os
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from vision.result import Detection, build_result

WEIGHTS = Path(os.environ.get("BITESENSE_WEIGHTS") or Path(__file__).parent / "weights")
FILES = {"detector": "detector.pt", "classifier": "classifier.pt", "masks": "mobile_sam.pt"}
MAX_SIDE = 1600


def _settings() -> dict:
    return json.loads((Path(__file__).parent / "settings.json").read_text(encoding="utf-8"))


def ready() -> bool:
    return (all((WEIGHTS / name).is_file() for name in FILES.values())
            and all(find_spec(package) for package in ("torch", "torchvision", "ultralytics")))


@lru_cache(maxsize=1)
def _models():
    if not ready():
        raise RuntimeError(f"the vision weights or packages are missing; expected {list(FILES.values())} in {WEIGHTS} "
                           "and the packages in vision/requirements.txt")
    import torch
    from ultralytics import SAM, YOLO

    from vision.train_classifier import build_model
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    saved = torch.load(WEIGHTS / FILES["classifier"], map_location="cpu", weights_only=True)
    classifier = build_model(len(saved["names"]))
    classifier.load_state_dict(saved["state"])
    return {"device": device, "names": saved["names"], "classifier": classifier.to(device).eval(),
            "detector": YOLO(WEIGHTS / FILES["detector"]), "masks": SAM(WEIGHTS / FILES["masks"])}


def _open(path):
    from PIL import Image, ImageOps
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def name_probabilities(image, boxes, models):
    """One row per box, one column per dish."""
    import torch

    from vision.train_classifier import EVAL
    pieces = []
    for x1, y1, x2, y2 in boxes:
        pad = 0.05 * max(x2 - x1, y2 - y1)  # the same margin as the training crops
        pieces.append(EVAL(image.crop((max(0, x1 - pad), max(0, y1 - pad),
                                       min(image.width, x2 + pad), min(image.height, y2 + pad)))))
    with torch.no_grad():
        return models["classifier"](torch.stack(pieces).to(models["device"])).softmax(1).cpu().numpy()


def find_boxes(image, models, floor):
    found = models["detector"].predict(image, conf=floor, iou=0.5, agnostic_nms=True, imgsz=640,
                                       device=models["device"], verbose=False)[0].boxes
    return found.xyxy.cpu().numpy(), found.conf.cpu().numpy()


def detect(image, models=None, everything=False, masks=True) -> list[Detection]:
    """everything=True also returns the unsure boxes, which mAP needs."""
    models, limits = models or _models(), _settings()
    boxes, scores = find_boxes(image, models, 0.01 if everything else limits["min_box"])
    if not len(boxes):
        return []
    chance = name_probabilities(image, boxes, models)
    if not everything:
        sure = chance.max(1) >= limits["min_name"]
        boxes, scores, chance = boxes[sure], scores[sure], chance[sure]
        if not len(boxes):
            return []
    outlines = [None] * len(boxes)
    if masks:
        result = models["masks"].predict(image, bboxes=boxes, device=models["device"], verbose=False)[0]
        if result.masks is not None and len(result.masks.data) == len(boxes):
            outlines = result.masks.data.cpu().numpy().astype(bool)
    return [Detection(models["names"][int(p.argmax())], float(s * p.max()), tuple(map(float, b)), m)
            for b, s, p, m in zip(boxes, scores, chance, outlines)]


def predict(path):
    models = _models()  # loading them once is not part of the time per photo
    start = time.perf_counter()
    image = _open(path)
    small = image.copy()
    small.thumbnail((MAX_SIDE, MAX_SIDE))
    scale = image.width / small.width
    detections = detect(small, models)
    if scale != 1:  # boxes and masks are reported in pixels of the original photo
        import numpy as np
        from PIL import Image
        for d in detections:
            d.bbox = tuple(v * scale for v in d.bbox)
            if d.mask is not None:
                d.mask = np.asarray(Image.fromarray(d.mask).resize(image.size))
    return build_result(detections, latency_ms=round((time.perf_counter() - start) * 1000, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--batch", help="CSV with image_id, plate_id and path; paths are relative to the CSV")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.batch:
        with open(args.batch, newline="", encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
            for row in csv.DictReader(f):
                result = predict(Path(args.batch).parent / row["path"]).model_dump()
                for item in result["items"]:
                    item["mask_rle"] = None  # large, and the scores do not use it
                out.write(json.dumps({"image_id": row["image_id"], "plate_id": row["plate_id"], "result": result}) + "\n")
    elif args.photo:
        print(predict(args.photo).model_dump_json(indent=2, exclude={"items": {"__all__": {"mask_rle"}}}))
    else:
        ap.error("give a photo or --batch")


if __name__ == "__main__":
    main()
