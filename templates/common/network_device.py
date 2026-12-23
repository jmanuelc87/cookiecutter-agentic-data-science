def choose_device(requested: str = "auto") -> torch.device:
    """Choose where to train: CUDA, then MPS, then CPU.

    Args:
        requested: `auto`, or the name of a device that must be used.

    Returns:
        An available device.
    """
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        return torch.device(next((name for name in ("cuda", "mps") if available[name]), "cpu"))
    if not available.get(requested, True):
        raise RuntimeError(f"device {requested} is set in configs/training.yaml but not available")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    Results can still differ slightly between CPU, MPS and CUDA.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
