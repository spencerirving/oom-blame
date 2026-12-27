# oom-blame

Zero-config PyTorch CUDA `OutOfMemoryError` autopsy tool that tracks live GPU tensor allocations via `TorchDispatchMode`, attributes them to the user source lines that created them, and prints a concise diagnostic report when an uncaught OOM occurs.


![oom-blame CUDA OOM autopsy output](assets/oom-blame-demo.png)

---

## Why `oom-blame`?

When a PyTorch script crashes with `torch.cuda.OutOfMemoryError`, the traceback only tells you **which line asked for the final allocation that broke the camel's back**—not which earlier line actually filled up VRAM.

`oom-blame` solves this without modifying your training code:
- **Zero-config CLI wrapper:** Run any script via `oom-blame script.py` or `python -m oom_blame script.py`.
- **Non-intrusive tracking:** Stores frozen metadata snapshots keyed by `weakref` so tracking never prevents garbage collection or holds extra GPU memory.
- **Accurate caller attribution:** Walks the Python call stack and filters out `oom_blame`, frozen `importlib`, and PyTorch dispatch/Dynamo/compile/ops internals to blame your actual code.
- **Full traceback preserved:** Hooks `sys.excepthook` to print the autopsy report and then delegates cleanly to the original exception hook.

---

## Project Layout

    oom-blame/
    ├── src/
    │   └── oom_blame/
    │       ├── __init__.py
    │       ├── __main__.py      # CLI entry point (runpy wrapper)
    │       ├── hook.py          # sys.excepthook autopsy printer
    │       └── tracker.py       # TorchDispatchMode tracker + stack walker
    ├── tests/
    │   ├── test_oom_repro.py        # Gradual accumulation leak reproducer
    │   └── test_oom_large_alloc.py  # Single large spike reproducer
    ├── pyproject.toml
    ├── requirements.txt
    └── README.md

---

## Requirements

- Python `>=3.10`
- PyTorch `>=2.1` with CUDA support (CPU-only wheels cannot trigger `torch.cuda.OutOfMemoryError`)
- An NVIDIA CUDA-capable GPU

Verify your PyTorch CUDA setup:

    python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

If `torch.cuda.is_available()` is `False` (for example, if a CPU-only wheel was installed), install a CUDA-enabled wheel into your virtual environment:

    uv pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128

---

## Installation

From the repository root, install in editable mode without overwriting your CUDA PyTorch wheel:

    uv pip install --no-build-isolation --no-deps -e .

*(Alternatively, with standard `pip`: `pip install --no-build-isolation --no-deps -e .`)*

---

## Usage

Run any Python script under `oom-blame`:

    oom-blame path/to/train.py
    # or as a module:
    python -m oom_blame path/to/train.py

---

## Example Autopsy Outputs

Both examples below were verified on Windows with an NVIDIA GeForce RTX 3060 (12 GB VRAM).

### 1. Gradual Accumulation (`tests/test_oom_repro.py`)

    === oom-blame CUDA OOM Autopsy ===
    Error: CUDA out of memory. Tried to allocate 256.00 MiB. GPU 0 has a total capacity of 12.00 GiB of which 0 bytes is free. Of the allocated memory 26.50 GiB is allocated by PyTorch, and 0 bytes is reserved by PyTorch but unallocated. ...
    VRAM (cuda:0): allocated=27136.0 MB | reserved=27136.0 MB | free=0.0 MB / 12287.5 MB | fragmented~=0.0 MB

    Top Live Tracked Tensors (>=1 MB):
    1.    256.0 MB | float32  (64, 1024, 1024)       | test_oom_repro.py:10
    2.    256.0 MB | float32  (64, 1024, 1024)       | test_oom_repro.py:10
    3.    256.0 MB | float32  (64, 1024, 1024)       | test_oom_repro.py:10
    ...
    10.    256.0 MB | float32  (64, 1024, 1024)       | test_oom_repro.py:10

    Grouped by Call Site:
       27136.0 MB | test_oom_repro.py:10
    =================================

### 2. Single Large Allocation Spike (`tests/test_oom_large_alloc.py`)

    === oom-blame CUDA OOM Autopsy ===
    Error: CUDA out of memory. Tried to allocate 48.00 GiB. GPU 0 has a total capacity of 12.00 GiB of which 10.85 GiB is free. Of the allocated memory 128.00 MiB is allocated by PyTorch, and 0 bytes is reserved by PyTorch but unallocated. ...
    VRAM (cuda:0): allocated=128.0 MB | reserved=128.0 MB | free=11111.0 MB / 12287.5 MB | fragmented~=0.0 MB

    Top Live Tracked Tensors (>=1 MB):
    1.    128.0 MB | float32  (32, 1024, 1024)       | test_oom_large_alloc.py:9

    Grouped by Call Site:
         128.0 MB | test_oom_large_alloc.py:9
    =================================

*(The original `torch.OutOfMemoryError` traceback prints immediately below the autopsy banner, pointing to the exact failing allocation line.)*

---

## How It Works

1. **`tracker.py` (`TorchDispatchMode` + `weakref`)**
   - Intercepts PyTorch op dispatches via `_OOMTrackerMode`.
   - Captures immutable `TensorRecord` metadata (`nbytes`, `dtype`, `shape`, `caller`) for live CUDA tensors without retaining strong references.
   - Uses a lock and thread-local re-entrancy guard to prevent recursive tracking and race conditions during `weakref` cleanup.
   - Walks the call stack in `_find_caller()`, normalizing paths across Windows and POSIX, and skips `oom_blame`, frozen `importlib`, and PyTorch internal frames (`_python_dispatch.py`, `_dynamo/`, `_compile.py`, `_ops.py`).
   - Falls back to patching `torch.Tensor.__init__` if dispatch mode installation fails.

2. **`hook.py` (`sys.excepthook`)**
   - Installs a wrapper around `sys.excepthook` that triggers only on uncaught `torch.cuda.OutOfMemoryError` exceptions.
   - Prints allocator/device VRAM stats (`allocated`, `reserved`, `free / total`, `fragmented~=`).
   - Displays the top 10 largest live tracked tensors (`>=1 MB`).
   - Aggregates **all** live tracked records (not just the top 10) in `Grouped by Call Site` to surface leaks spread across many medium-sized tensors.
   - Delegates back to the original `sys.excepthook` so the full traceback is preserved.

---

## Running the Reproducers

    # Gradual accumulation leak
    oom-blame tests/test_oom_repro.py

    # Baseline tensor + single massive allocation spike
    oom-blame tests/test_oom_large_alloc.py

---

## Caveats & Notes

- **Windows WDDM paging:** On Windows WDDM drivers, PyTorch's reported `allocated` memory can exceed physical GPU VRAM (for example, `26.50 GiB` on a 12 GB RTX 3060) if the OS pages allocations to system RAM. Treat `allocated` vs. `free / total` as allocator-reported telemetry rather than strict physical residency.
- **Uncaught exceptions only:** The `sys.excepthook` trigger fires only on uncaught `torch.cuda.OutOfMemoryError`. If user code catches and swallows the OOM exception, no autopsy is printed.
- **Single-process focus:** Designed for straightforward single-process PyTorch scripts; multi-process / distributed ranks are not aggregated.