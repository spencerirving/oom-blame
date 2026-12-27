from __future__ import annotations

import sys
from types import TracebackType
from typing import Callable

import torch

from .tracker import install_tracker, snapshot_live_tensors

# saved so non-oom exceptions (and the final oom traceback) still behave normally
_ORIG_EXCEPTHOOK: Callable[[type[BaseException], BaseException, TracebackType | None], None] | None = None
_HOOK_INSTALLED = False



def _mb(num_bytes: int) -> float:
    return num_bytes / (1024 * 1024)


def _print_autopsy(exc_value: BaseException) -> None:
    """
        snapshot vram and live tensor records then print as a terminal report 
    """
    records = snapshot_live_tensors()

    # convert allocator counters into plain python ints so formatting doesnt depend on mutable gpu state
    device_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
        allocated_bytes = int(torch.cuda.memory_allocated(device_idx))
        reserved_bytes = int(torch.cuda.memory_reserved(device_idx))
    else: 
        free_bytes = total_bytes = allocated_bytes = reserved_bytes = 0

    # reserved minus allocated is a rough upper bound on cached/fragmented headroom 
    fragmented_bytes = max(reserved_bytes - allocated_bytes, 0)

    first_line = str(exc_value).splitlines()[0] if str(exc_value) else "OutOfMemoryError"

    print("\n=== oom-blame CUDA OOM Autopsy ===")
    print(f"Error: {first_line}")
    print(
        f"VRAM (cuda:{device_idx}): "
        f"allocated={_mb(allocated_bytes):.1f} MB | "
        f"reserved={_mb(reserved_bytes):.1f} MB | "
        f"free={_mb(free_bytes):.1f} MB / {_mb(total_bytes):.1f} MB | "
        f"fragmented~={_mb(fragmented_bytes):.1f} MB"
    )

    print("\nTop Live Tracked Tensors (>=1 MB):")
    if not records:
        print("  (no tracked CUDA tensors recorded)")
    else:
        for idx, rec in enumerate(records[:10], start=1): # cap table at 10 entries so a crash dump stays readable
            print(
                f"  {idx:>2}. {_mb(rec.nbytes):8.1f} MB | "
                f"{rec.dtype:<8} {str(rec.shape):<22} | {rec.caller}"
            )

    # aggregate bytes per file:line to expose leaks spread across many smaller tensors
    by_caller: dict[str, int] = {} 
    for rec in records:
        by_caller[rec.caller] = by_caller.get(rec.caller, 0) + rec.nbytes

    if by_caller:
        print("\nGrouped by Call Site:")
        ranked_callers = sorted(by_caller.items(), key=lambda item: item[1], reverse=True)
        for caller, total_nbytes in ranked_callers[:8]:
            print(f"  {_mb(total_nbytes):8.1f} MB | {caller}")

    print("=================================\n")


def install_hook() -> None: 
    """
        ensure the tracker is active and wrap sys.excepthook once for CUDA OOMs
    """
    global _ORIG_EXCEPTHOOK, _HOOK_INSTALLED

    install_tracker() # always make sure tensor tracking is running
    if _HOOK_INSTALLED:
        return # prevent stacking multiple _oom_excepthook wrappers

    _ORIG_EXCEPTHOOK = sys.excepthook # save the existing hook so normal crashes (and the final OOM traceback) still work

    def _oom_excepthook(exc_type: type[BaseException], exc_value:BaseException, exc_tb: TracebackType | None) -> None: # only print the autopsy report for uncaught CUDA out-of-memory crashes
        if issubclass(exc_type, torch.cuda.OutOfMemoryError):
            try:
                _print_autopsy(exc_value)
            except Exception as diag_err:
                # never mask the original ooom if reporting itself fails
                print(f"[oom-blame] autopsy failed: {diag_err}", file=sys.stderr)

        # delegate to the previous excepthook so the normal traceback still prints
        if _ORIG_EXCEPTHOOK is not None:
            _ORIG_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    sys.excepthook = _oom_excepthook
    _HOOK_INSTALLED = True