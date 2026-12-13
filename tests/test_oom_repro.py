import torch

def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to trigger torch.cuda.OutOfMemoryError")

    retained = []
    # Allocate ~256 MB chunks until VRAM runs out
    for step in range(10_000):
        chunk = torch.empty((64, 1024, 1024), dtype=torch.float32, device="cuda")
        retained.append(chunk)
        if step % 10 == 0:
            allocated_mb = torch.cuda.memory_allocated() / (1024**2)
            print(f"step={step} allocated={allocated_mb:.1f} MB")


if __name__ == "__main__":
    main()