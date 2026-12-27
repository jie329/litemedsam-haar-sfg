"""P5 model identifiers and byte-pinned public initialization files (stdlib only)."""
from pathlib import Path

from colab.storage import sha

MOBILE_MODES = ("mobilesam_lora", "mobilesam_with_ll")
SOTA_MODES = ("pranet_r50", "polyp_pvt_b2", "unet_r34")
P5_MODES = MOBILE_MODES + SOTA_MODES
SEEDS = (42, 123, 2026)
PRANET_SHA256 = "b658ef02d9ce6509742dda364de8392cba89b18ebf726af575c3ad60a6807984"
STAGES = {
    "p5_mobilesam": tuple(f"{m}_s{s}" for m in MOBILE_MODES for s in SEEDS),
    "p5_sota": tuple(f"{m}_s42" for m in SOTA_MODES),
}
MOBILE_URL = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"
MOBILE_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
# filename, public source, SHA-256. Never fall back to a random backbone.
INITIAL = {
    **dict.fromkeys(MOBILE_MODES, ("mobile_sam.pt", MOBILE_URL, MOBILE_SHA256)),
    "pranet_r50": ("resnet50-11ad3fa6.pth",
                   "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
                   "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"),
    "polyp_pvt_b2": ("pvt_v2_b2.pth",
                     "https://huggingface.co/timm/pvt_v2_b2.in1k/resolve/main/pytorch_model.bin",
                     "1614415163a59a25b403cf0833d37f332208c90ba645685e138401db1f58d217"),
    "unet_r34": ("resnet34-b627a593.pth",
                 "https://download.pytorch.org/models/resnet34-b627a593.pth",
                 "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"),
}


def check_weights(mode, path):
    filename, url, expected = INITIAL[mode]
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {filename}. Download {url} to {path}")
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {filename}, expected {expected}")


def weight_manifest():
    return {mode: dict(filename=f, url=u, sha256=h) for mode, (f, u, h) in INITIAL.items()}


def formal_config(root, name, workers):
    """Reconstruct from the locked P4-B protocol instead of trusting a submitted YAML."""
    from src.utils.logger import load_config
    if not any(name in jobs for jobs in STAGES.values()):
        raise ValueError(f"Unknown P5 experiment {name}")
    mode, seed = name.rsplit("_s", 1)
    cfg = load_config(root / "configs/p3_with_ll.yaml")
    cfg.update(mode=mode, exp_name=name, seed=int(seed), split_seed=42, num_workers=workers,
               checkpoint="checkpoints/" + INITIAL[mode][0], smoke=False, random_init=False)
    if mode in SOTA_MODES:
        del cfg["rank"], cfg["alpha"]
    return cfg
