"""Test photos from the dataset authors' example video, for use while the dataset download is offline.

    pip install opencv-python-headless
    python -m eval.video_plates WED_Annotated_Examples.mp4 .cache/video_plates

Writes 12 unlabelled plate photos, photos.csv (for the pipelines) and truth.csv (for eval.evaluate --truth).
Each video frame shows the clean photo on the left and the labelled one on the right; only the left is kept.
  6 WED plates: measured grams, from ground_truth.csv
  6 ITD plates: dish names only, read from the labels in the video (itd_video_labels.csv)
The photos belong to the dataset authors, so they are not in this repo.
"""
import argparse
import csv
from pathlib import Path

from eval.ground_truth import OUT, make_row, save
from nutrition.dishes import build_index, resolve

LABELS = Path(__file__).parent / "itd_video_labels.csv"
# second in the video -> plate. The two parts of the video have different layouts.
ITD = {n: f"ITD-video-{n + 1}" for n in range(6)}
WED = {18: "20250512/Set25", 19: "20250523/Set18", 20: "20250515/Set9",
       21: "20250517/Set1", 22: "20250524/Set32", 23: "20250516/Set17"}


def write_photos(video, out):
    import cv2

    capture, frame, rows = cv2.VideoCapture(str(video)), 0, []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        second = frame // 30
        if frame % 30 == 15 and second in ITD | WED:
            name = f"plate{second - 17}.jpg" if second in WED else f"itd{second + 1}.jpg"
            clean = image[:, 140:958] if second in WED else image[60:1020, :958]
            cv2.imwrite(str(out / name), clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"image_id": name, "plate_id": (ITD | WED)[second], "path": name})
        frame += 1
    if len(rows) != 12:
        raise SystemExit(f"expected 12 plates in the video, found {len(rows)}")
    with open(out / "photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def truth_rows() -> list[dict]:
    with open(OUT, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["plate_id"] in WED.values()]
    index = build_index()
    with open(LABELS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dish = resolve(r["label"], index)
            if dish is None:
                raise ValueError(f"unknown label {r['label']!r}")
            rows.append(make_row(r["plate_id"], dish, None, {}))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_photos(args.video, out)
    save(truth_rows(), out / "truth.csv")
    print(f"12 photos, photos.csv and truth.csv are in {out}")


if __name__ == "__main__":
    main()
