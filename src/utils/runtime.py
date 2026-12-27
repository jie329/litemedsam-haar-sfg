"""One CUDA device. Report PyTorch allocated memory separately from reserved memory."""
import torch


def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. Check Python environment and driver with scripts/check_env.py.")
    torch.cuda.set_device(0)
    return torch.device("cuda:0")


def amp():
    return torch.amp.autocast("cuda", dtype=torch.float16)


def peak_gib() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


def parameter_counts(model):
    return {
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
