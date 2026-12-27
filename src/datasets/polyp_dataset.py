"""Paired PraNet files and a deterministic, verifiable train-only holdout."""
import csv
import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src import IMAGE_SIZE

TEST_SUBSETS = ("Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TRAIN_COUNT = 1450


@dataclass(frozen=True)
class Pair:
    image: str
    mask: str
    md5: str
    rgb_md5: str
    mask_md5: str


def file_md5(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def _index(folder, root):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {folder}")
    if folder.resolve() != root.resolve() / folder.relative_to(root):
        raise ValueError(f"Refusing redirected dataset folder: {folder}")
    result = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in EXTENSIONS or not path.is_file() or path.name.startswith("."):
            continue
        if path.resolve().parent != folder.resolve():
            raise ValueError(f"File outside designated dataset: {path}")
        name = path.stem.casefold()
        if name in result:
            raise ValueError(f"Ambiguous stem {name} in {folder}")
        result[name] = path
    if not result:
        raise ValueError(f"No images in {folder}")
    return result


def collect_pairs(root: Path, subset="TrainDataset") -> list[Pair]:
    folder = root / subset
    images = _index(folder / "images", root)
    masks = _index(folder / "masks", root)
    if images.keys() != masks.keys():
        unmatched = sorted(images.keys() ^ masks.keys())
        raise ValueError(f"{folder}: unmatched image/mask stems ({len(unmatched)}): {unmatched[:5]}")
    pairs = []
    for name in sorted(images):
        image, mask = images[name], masks[name]
        with Image.open(image) as src, Image.open(mask) as gt:
            if src.size != gt.size:
                raise ValueError(f"Image and mask sizes differ: {image}, {mask}")
            gt.load()
            rgb = src.convert("RGB")
            rgb_hash = hashlib.md5(str(rgb.size).encode("ascii"))
            rgb_hash.update(rgb.tobytes())
        pairs.append(Pair(image.relative_to(root).as_posix(), mask.relative_to(root).as_posix(),
                          file_md5(image), rgb_hash.hexdigest(), file_md5(mask)))
    return pairs


def split_pool(pool, seed=42, smoke=False):
    if len(pool) < 2 or (not smoke and len(pool) != TRAIN_COUNT):
        raise ValueError(f"Expected {TRAIN_COUNT} TrainDataset pairs, found {len(pool)}")
    shuffled = list(pool)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(len(pool) * 0.1))
    return shuffled[n_val:], shuffled[:n_val]


def write_pairs(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(Pair.__annotations__))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def load_holdout(root: Path, seed: int, smoke=False):
    """Reject stale, edited or redirected CSVs before opening any path from them."""
    expected = split_pool(collect_pairs(root), seed, smoke)
    splits = []
    for name, wanted in zip(("train", "val"), expected):
        csv_path = root / "splits" / f"{name}.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            rows = [Pair(**r) for r in csv.DictReader(f)]
        if rows != wanted:
            raise ValueError(f"{csv_path} does not match TrainDataset/seed. Run prepare_splits.py.")
        splits.append(rows)
    train, val = splits
    for key in ("md5", "rgb_md5"):
        if {getattr(p, key) for p in train} & {getattr(p, key) for p in val}:
            raise ValueError("Identical image in train and val. Review the P0 report.")
    return train, val


class PolypDataset(Dataset):
    def __init__(self, root: Path, pairs: list[Pair], augment: bool = False):
        self.root, self.pairs = root, pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs[idx]
        size = (IMAGE_SIZE, IMAGE_SIZE)
        with Image.open(self.root / row.image) as im:
            rgb = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            x = np.asarray(rgb, dtype=np.float32)
        with Image.open(self.root / row.mask) as im:
            gt = im.convert("L").resize(size, Image.Resampling.NEAREST)
            y = np.asarray(gt)
        binary = y > (0 if y.max() <= 1 else 127)
        if self.augment:
            # Python's RNG is seeded by seed_everything / seed_worker. Each
            # operation shares a single draw between the RGB and mask grids.
            if random.random() < 0.5:
                x, binary = np.flip(x, axis=1), np.flip(binary, axis=1)
            if random.random() < 0.5:
                x, binary = np.flip(x, axis=0), np.flip(binary, axis=0)
            if random.random() < 0.5:
                k = random.randint(1, 3)
                x, binary = np.rot90(x, k), np.rot90(binary, k)
        x = (x - x.min()) / max(float(np.ptp(x)), 1e-8)
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()),
                torch.from_numpy(binary[None].astype(np.float32)), row.image)
