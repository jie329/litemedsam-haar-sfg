"""LiteMedSAM polyp segmentation, P0-P3."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "external" / "MedSAM"
WEIGHTS = ROOT / "checkpoints" / "lite_medsam.pth"
IMAGE_SIZE = 256
