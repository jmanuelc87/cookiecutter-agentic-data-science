def gpu_check() -> int:
    """Run one tiny training step on the GPU and report the setup.

    Returns:
        Process exit code: 0 only if CUDA works.
    """
    build = torch.version.cuda or "none (no GPU)"
    print(f"PyTorch {torch.__version__}, built for CUDA {build}", flush=True)
    if not torch.cuda.is_available():
        print(
            "CUDA is not available. Check that this machine has an NVIDIA GPU (`nvidia-smi`), that "
            "its driver supports the CUDA version above, and that `make setup-gpu` was run.",
            file=sys.stderr,
        )
        return 1
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}")
    layers = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 36, 1))
    layers.to(device)
    optimizer = torch.optim.AdamW(layers.parameters())
    scaler = torch.amp.GradScaler("cuda")
    with torch.autocast("cuda"):
        loss = layers(torch.randn(16, 1, 8, 8, device=device)).square().mean()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    print(f"One training step with mixed precision worked (loss {loss.item():.4f}).")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["gpu-check"])
    parser.parse_args()
    raise SystemExit(gpu_check())
