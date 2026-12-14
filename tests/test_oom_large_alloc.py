import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to trigger torch.cuda.OutOfMemoryError")

    # Keep a baseline allocation so there are live tracked tensors alongside a spike
    baseline = torch.empty((32, 1024, 1024), dtype=torch.float32, device="cuda")
    _ = baseline.sum().item()

    # Attempt a huge single allocation to trigger OutOfMemoryError
    huge = torch.empty((4096, 4096, 64), dtype=torch.float32, device="cuda")
    _ = huge.sum().item()


if __name__ == "__main__":
    main()