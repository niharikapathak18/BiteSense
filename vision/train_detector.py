"""Trains the YOLO detector. Run vision.data first.

    python -m vision.train_detector --data .cache/vision/yolo1/data.yaml --name one_class     # finds dishes
    python -m vision.train_detector --data .cache/vision/yolo/data.yaml  --name by_dish       # finds and names

Starts from YOLO11-small segmentation weights (COCO). RASOI has boxes and no masks, so only the box
part is trained; masks come from MobileSAM afterwards. Settings are chosen on the tune photos.
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cache", type=Path, default=Path(".cache/vision"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--device", default="mps", help="mps on a Mac, 0 on an NVIDIA GPU, cpu otherwise")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO("yolo11s.yaml").load(str(args.cache / "weights/yolo11s-seg.pt"))
    model.train(data=args.data, epochs=args.epochs, imgsz=args.size, batch=8, device=args.device, seed=0,
                project=str((args.cache / "runs").resolve()), name=args.name, exist_ok=True, patience=30,
                flipud=0.5, degrees=15, mixup=0.1, close_mosaic=15, workers=4, plots=False, amp=False)


if __name__ == "__main__":
    main()
