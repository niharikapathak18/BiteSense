"""Trains the dish classifier on pictures of single dishes. Run vision.data first.

    python -m vision.train_classifier --cache .cache/vision

EfficientNet-B0, started from ImageNet. Training pictures are RASOI box crops plus web photos of the same
dishes. The epoch is chosen on the RASOI tune crops. Writes weights/classifier.pt.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MIN_PICTURES = 4
EVAL = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
TRAIN = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                   T.RandomRotation(20), T.ColorJitter(0.3, 0.3, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])


class Pictures(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        return self.transform(Image.open(path).convert("RGB")), label


def build_model(n, weights=None):
    model = models.efficientnet_b0()
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(1280, n))
    return model


def list_pictures(folder):
    return [(p, p.parent.name) for p in sorted(folder.glob("*/*.jpg"))]


@torch.no_grad()
def accuracy(model, rows, device):
    model.eval()
    hits = [0, 0]
    for x, y in DataLoader(Pictures(rows, EVAL), batch_size=64):
        top = model(x.to(device)).topk(3).indices.cpu()
        hits[0] += (top[:, 0] == y).sum().item()
        hits[1] += (top == y[:, None]).any(1).sum().item()
    return hits[0] / len(rows), hits[1] / len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path(".cache/vision"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    crops = args.cache / "crops"
    own, web = list_pictures(crops / "train"), list_pictures(crops / "web")
    count = Counter(d for _, d in own + web)
    names = sorted(d for d, n in count.items() if n >= MIN_PICTURES)
    index = {d: i for i, d in enumerate(names)}
    rows = [(p, index[d], 3.0 if source is own else 1.0) for source in (own, web) for p, d in source if d in index]
    tune = [(p, index[d]) for p, d in list_pictures(crops / "tune") if d in index]
    # Every dish is drawn equally often, and real thali crops three times as often as web pictures.
    mass = Counter()
    for _, d, w in rows:
        mass[d] += w
    sampler = WeightedRandomSampler([w / mass[d] for _, d, w in rows], 2400)
    loader = DataLoader(Pictures([(p, d) for p, d, _ in rows], TRAIN), batch_size=32, sampler=sampler, num_workers=6,
                        persistent_workers=True)
    model = build_model(len(names), args.cache / "weights/efficientnet_b0_rwightman-7f5810bc.pth").to(args.device)
    head = list(model.classifier.parameters())
    optim = torch.optim.AdamW([{"params": model.features.parameters(), "lr": 3e-4}, {"params": head, "lr": 2e-3}],
                              weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [3e-4, 2e-3], total_steps=args.epochs * len(loader))
    loss_of, best = torch.nn.CrossEntropyLoss(label_smoothing=0.1), -1
    print(len(rows), "pictures,", len(names), "dishes,", len(tune), "tune crops", flush=True)
    for epoch in range(args.epochs):
        model.train()
        for x, y in loader:
            optim.zero_grad()
            loss = loss_of(model(x.to(args.device)), y.to(args.device))
            loss.backward()
            optim.step()
            schedule.step()
        top1, top3 = accuracy(model, tune, args.device)
        print(f"epoch {epoch + 1}: loss {loss.item():.2f}, tune top-1 {top1:.3f}, top-3 {top3:.3f}", flush=True)
        if top1 > best:
            best = top1
            torch.save({"names": names, "state": {k: v.cpu() for k, v in model.state_dict().items()}},
                       args.cache / "weights/classifier.pt")
    print(f"kept the epoch with tune top-1 {best:.3f}")


if __name__ == "__main__":
    main()
