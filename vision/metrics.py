"""mAP@50 and mIoU, the two scores eval/evaluate.py leaves to the vision side.

Boxes are (label, confidence, (x1, y1, x2, y2)); truth boxes are (label, (x1, y1, x2, y2)).
"""
from statistics import mean

import numpy as np


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def average_precision(predicted: dict, truth: dict, label, threshold=0.5) -> float | None:
    """Area under the precision-recall curve for one label. None if the label is in no truth photo.

    predicted and truth map each photo to its list of boxes.
    """
    boxes = {photo: [b for name, b in rows if name == label] for photo, rows in truth.items()}
    total = sum(map(len, boxes.values()))
    if not total:
        return None
    used = {photo: [False] * len(b) for photo, b in boxes.items()}
    hits = []
    ranked = sorted(((c, photo, b) for photo, rows in predicted.items() for name, c, b in rows if name == label),
                    key=lambda r: -r[0])
    for _, photo, box in ranked:
        overlaps = [iou(box, t) for t in boxes.get(photo, [])]
        best = int(np.argmax(overlaps)) if overlaps else -1
        hit = best >= 0 and overlaps[best] >= threshold and not used[photo][best]
        if hit:
            used[photo][best] = True
        hits.append(hit)
    if not hits:
        return 0.0
    tp = np.cumsum(hits)
    recall, precision = tp / total, tp / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def map50(predicted: dict, truth: dict) -> tuple[float, dict]:
    labels = sorted({name for rows in truth.values() for name, _ in rows})
    per_label = {n: average_precision(predicted, truth, n) for n in labels}
    return mean(per_label.values()) if per_label else 0.0, per_label


def miou(pairs) -> tuple[float, dict]:
    """pairs of (predicted, true) label maps: integer arrays, 0 is background. Pixels are pooled per label."""
    inter, union = {}, {}
    for predicted, true in pairs:
        for label in np.union1d(np.unique(predicted), np.unique(true)):
            if label == 0:
                continue
            p, t = predicted == label, true == label
            inter[label] = inter.get(label, 0) + int((p & t).sum())
            union[label] = union.get(label, 0) + int((p | t).sum())
    per_label = {int(k): inter[k] / union[k] for k in union}
    return mean(per_label.values()) if per_label else 0.0, per_label
