"""Local RTX 4060 architecture benchmark on a fixed synthetic input. No dataset I/O."""
import argparse
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab.storage import write_json
from src import IMAGE_SIZE, ROOT
from src.p5 import P5_MODES
from src.utils.logger import load_config, revision
from src.utils.runtime import amp, cuda_device, parameter_counts, peak_gib
from src.utils.seed import seed_everything

MODES = ("p3_with_ll", *P5_MODES)
PROTOCOL = dict(batch=1, size=IMAGE_SIZE, precision="FP16 AMP", warmup=20, repeats=3, steps=50,
                input="synthetic, seed 42", initialization="pretrained, before fine-tuning",
                timing="forward only, synchronized per image, median FPS")


@torch.no_grad()
def measure(mode, device, x):
    from torch.utils.flop_counter import FlopCounterMode
    from src.engine import build_model

    name = mode if mode == "p3_with_ll" else mode + "_s42"
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    seed_everything(42)
    model = build_model(dict(cfg, random_init=False), device).eval()
    # Exclude the counting instrumentation from every timed pass.
    with FlopCounterMode(display=False) as counter, amp():
        output = model(x)
    if not torch.isfinite(output).all() or output.shape != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Invalid output from {mode}")
    flops = counter.get_total_flops()
    if flops <= 0:
        raise ValueError("FLOP counter did not record this model")
    del output, counter

    def forward():
        with amp():
            model(x)
        torch.cuda.synchronize()

    for _ in range(PROTOCOL["warmup"]):
        forward()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(PROTOCOL["repeats"]):
        start = perf_counter()
        for _ in range(PROTOCOL["steps"]):
            forward()
        samples.append(PROTOCOL["steps"] / (perf_counter() - start))
    return dict(**parameter_counts(model), gflops=flops / 1e9, fps=median(samples),
                samples=samples, peak_allocated_gib=peak_gib())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/p5/rtx4060.json")
    args = parser.parse_args()
    device = cuda_device()
    gpu = torch.cuda.get_device_name(device)
    if "RTX 4060" not in gpu or "4060 Ti" in gpu:
        raise RuntimeError("The P5 efficiency table requires the local RTX 4060")
    seed_everything(42)
    x = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    measurements = {}
    for mode in MODES:
        gc.collect()
        torch.cuda.empty_cache()
        measurements[mode] = measure(mode, device, x)
        print(mode, measurements[mode], flush=True)
    write_json(args.out, dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda,
                              commit=revision(ROOT), protocol=PROTOCOL, models=measurements))


if __name__ == "__main__":
    main()
