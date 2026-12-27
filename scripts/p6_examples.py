"""Fixed cases for display only. No selection by the candidate's predictions or errors."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F

from scripts.p6_records import B2, BENCH, COLON, ETIS, LL, ROOT, SUBSETS, checked, require, single
from scripts.analyze_val_failures import read_val
from src.datasets.polyp_dataset import Pair, PolypDataset
from src.engine import build_model, restore_model
from src.utils.gate_vis import GATE_RANKS, gate_regions
from src.utils.p2 import LOCKED_SPLITS
from src.utils.runtime import amp, cuda_device
from src.utils.seed import seed_everything

# Fixed before reading case-level outputs. No filtering, replacement or manual IDs.
RANK_PERCENT = (15, 35, 55, 75)
AREA_PERCENT = (25, 75)
AREA_MAX = .07
DATA = ROOT / "data"


def quantiles(values, percentages):
    """Stable ascending (value, POSIX path), nearest 0-based index, half up."""
    require(values and all(np.isfinite(x) for x in values.values()), "Invalid selection pool")
    order = sorted(values, key=lambda k: (values[k], k))
    positions = [(q * (len(order)-1) + 50) // 100 for q in percentages]
    require(len(set(positions)) == len(positions) and all(0 <= q <= 100 for q in percentages),
            "Unavailable distinct ranks")
    return [(order[i], i+1, q) for i, q in zip(positions, percentages, strict=True)]


def inventory(db):
    # Only the filename/hash map is needed. The ZIP never supplies model results.
    with ZipFile(ROOT / "colab_upload_pack/code_repo.zip") as archive:
        items = json.loads(archive.read("colab/PACKAGE.json"))["data_files"]
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    require(digest == db["pins"]["inventory"], "PraNet file map changed")
    return {k[5:]: v for k, v in items.items()}


def fixed_cases(db):
    hashes = inventory(db)
    validation = {p.image: p for p in read_val(DATA, LOCKED_SPLITS["val.csv"])}
    order = db["groups"]["All"]
    cases = []

    def add(fig, pool, rule, q, image, rank, count):
        mask = validation[image].mask if pool == "Val" else image.replace("/images/", "/masks/")
        for name in (image, mask):
            checked(DATA / name, hashes[name])
        cases.append(dict(figure=fig, pool=pool, rule=rule, percentile=q, rank=rank, n=count,
                          image=image, mask=mask, image_sha256=hashes[image], mask_sha256=hashes[mask]))

    for rank in GATE_RANKS:
        add(3, "Val", "B2 Dice", "", order[rank-1], rank, len(order))
    reference = single(db, B2)["images"]
    # Only reference GT is used to define the ETIS lower-area cohort. No model is run here.
    small = {}
    for s, name in reference:
        if s != ETIS:
            continue
        mask = name.replace("/images/", "/masks/")
        checked(DATA / mask, hashes[mask])
        with Image.open(DATA / mask) as im:
            a = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.NEAREST))
        fraction = float((a > (0 if a.max() <= 1 else 127)).mean())
        if fraction < AREA_MAX:
            small[name] = fraction
    for image, rank, q in quantiles(small, AREA_PERCENT):
        add(3, ETIS, "GT area < 0.07, sorted by area", q, image, rank, len(small))
    for s in (ETIS, COLON):
        values = {name: row[0] for (dataset, name), row in reference.items() if dataset == s}
        require(len(values) == SUBSETS[s], s)
        for image, rank, q in quantiles(values, RANK_PERCENT):
            add(4, s, "B2 Dice", q, image, rank, len(values))
    return cases


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def illustrate(db, dest):
    cases = fixed_cases(db)
    csv_rows(dest / "case_selection.csv", cases)
    device = cuda_device()
    # Use exactly the same deterministic resize, min-max input and mask binarization as training.
    pairs = [Pair(r["image"], r["mask"], "", "", "") for r in cases]
    ds = PolypDataset(DATA, pairs, augment=False)
    for i, r in enumerate(cases):
        x, y, name = ds[i]
        with Image.open(DATA / name) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
        r.update(x=x, rgb=rgb, gt=y[0].numpy().astype(bool), pred={})
    gates = []
    for m in (B2, *BENCH):
        run = single(db, m)
        cfg, path = run["cfg"], run["path"]
        require(cfg["threshold"] == .5 and cfg["seed"] == 42, m)
        seed_everything(42)
        checked(path / "best_model.pth", run["hashes"]["best_model.pth"])
        model = build_model(cfg, device, restore=True)
        epoch, score = restore_model(model, path / "best_model.pth", cfg)
        require((epoch, score) == (run["meta"]["best_epoch"], run["meta"]["best_val_dice"]), path)
        for case in cases:
            if case["figure"] == 3 and m != LL:
                continue
            x = case["x"].unsqueeze(0).to(device)
            with amp():
                if case["figure"] == 3:
                    logits, spatial = model(x, return_gate=True)
                else:
                    logits = model(x)
            require(torch.isfinite(logits).all().item(), "Non-finite display logits")
            case["pred"][m] = (logits[0, 0].sigmoid() >= cfg["threshold"]).cpu().numpy()
            if case["figure"] == 3:
                g = F.interpolate(spatial.float(), (256, 256), mode="bilinear", align_corners=False)
                case["gate"] = g[0, 0].cpu().numpy()
                if case["pool"] == "Val":
                    gt = case["gt"]
                    d = distance_transform_edt(~gt)
                    edge = ((gt & (distance_transform_edt(gt) <= 5)) | (~gt & (d <= 5)))
                    gates.append(dict(rank=case["rank"], image=case["image"],
                                      **gate_regions(case["gate"], gt, edge, d > 5)))
        del model
        print("Read-only display complete", m, flush=True)
    csv_rows(dest / "validation_gate_six.csv", gates)
    return cases
