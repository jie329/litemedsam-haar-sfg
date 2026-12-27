"""Profile the native model with one fixed dummy box, no dataset access."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from src import IMAGE_SIZE, WEIGHTS
from src.models.prompt_free_litemedsam import LiteMedSAM
from src.utils.runtime import amp, cuda_device, parameter_counts, peak_gib
from src.utils.seed import seed_everything


def capture_shapes(model, inputs):
    encoder = model.image_encoder
    modules = {"patch_embed": encoder.patch_embed}
    for idx, stage in enumerate(encoder.layers):
        prefix = f"layers.{idx}"
        for j, block in enumerate(stage.blocks):
            modules[f"{prefix}.blocks.{j}"] = block
        if stage.downsample is not None:
            modules[f"{prefix}.downsample"] = stage.downsample
        modules[prefix] = stage
    modules.update({"neck": encoder.neck, "image_encoder": encoder})
    shapes = {}

    def hook(name):
        def record(module, args, output):
            shapes[name] = list(output.shape)
        return record

    handles = [module.register_forward_hook(hook(name)) for name, module in modules.items()]
    try:
        with torch.inference_mode(), amp():
            y = model(*inputs)
            if not torch.isfinite(y).all():
                raise FloatingPointError("Non-finite B0 logits")
            shapes["mask_logits"] = list(y.shape)
    finally:
        for handle in handles:
            handle.remove()
    return shapes


@torch.inference_mode()
def benchmark(model, inputs, warmup, iterations):
    for _ in range(warmup):
        with amp():
            model(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(iterations):
        with amp():
            model(*inputs)
        torch.cuda.synchronize()
    sec = (perf_counter() - start) / iterations
    return dict(latency_ms=sec * 1000, fps=1 / sec, peak_vram_gb=peak_gib(),
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--random_init", action="store_true")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        p.error("Invalid warmup or iterations")
    device = cuda_device()
    seed_everything(42)
    model = LiteMedSAM(args.checkpoint, args.random_init, device).eval()
    init = "random" if args.random_init else str(args.checkpoint)
    print(f"B0 | {init} | {torch.cuda.get_device_name()} | FP16 AMP | B=1")
    x = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    box = torch.tensor([[0.25, 0.25, 0.75, 0.75]], device=device) * IMAGE_SIZE
    inputs = (x, box)
    shapes = capture_shapes(model, inputs)
    for name, shape in shapes.items():
        print(f"{name:28s} {tuple(shape)}")
    result = dict(init=init, shapes=shapes, warmup=args.warmup, iterations=args.iterations,
                  params=parameter_counts(model)["total_params"],
                  **benchmark(model, inputs, args.warmup, args.iterations))
    print("Params: {params:,} | latency: {latency_ms:.3f} ms | FPS: {fps:.2f} | "
          "Peak VRAM: {peak_vram_gb:.4f} GiB | reserved: {reserved_gib:.4f} GiB".format(**result))
    try:
        from thop import profile
    except ImportError:
        print("GFLOPs: N/A (optional thop not installed)")
        result["gflops"] = None
    else:
        with torch.no_grad(), amp():
            macs, _ = profile(model, inputs=inputs, verbose=False)
        result["gflops"] = 2 * macs / 1e9
        print(f"Approx GFLOPs: {result['gflops']:.3f} (2 FLOPs/MAC, thop operator coverage)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
