from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import threading 
import weakref
import os 

import torch
from torch.utils._python_dispatch import TorchDispatchMode

MIN_TRACK_BYTES = 1024 * 1024 
_PKG_DIR = os.path.normcase(os.path.realpath(Path(__file__).resolve().parent))

@dataclass(frozen=True)
class TensorRecord:
    """plain metadata snapshot - never stores the tensor itself"""
    nbytes: int
    shape: tuple[int, ...]
    dtype: str
    caller: str

_LOCK = threading.Lock() # protects _RECORDS across user threads and weakref cleanup callbacks
_TLS = threading.local() # thread-local re-entrancy guard so internal work never triggers recursion
_RECORDS: dict[int, TensorRecord] = {} # maps id(tensor) -> TensorRecord for currently live GPU tensors

_MODE: "_OOMTrackerMode | None" = None 
_ORIG_TENSOR_INIT = torch.Tensor.__init__
_FALLBACK_INSTALLED = False

def _find_caller() -> str:
    """
        walk up the call stack to the first frame outside oom_blame and dispatch internals
    """
    internal_markers = (f"{os.sep}torch{os.sep}utils{os.sep}_python_dispatch.py", f"{os.sep}torch{os.sep}_dynamo{os.sep}", f"{os.sep}torch{os.sep}_compile.py", f"{os.sep}torch{os.sep}_ops.py")
    posix_markers = ("/torch/utils/_python_dispatch.py", "/torch/_dynamo/", "/torch/_compile.py", "/torch/_ops.py")


    frame = inspect.currentframe()
    try: 
        cur = frame.f_back if frame is not None else None
        while cur is not None: 
            raw_path = cur.f_code.co_filename
            normalized = os.path.normcase(os.path.realpath(raw_path)) if raw_path else "" # case-normalized path

            is_pkg = bool(_PKG_DIR) and (normalized == _PKG_DIR or normalized.startswith(_PKG_DIR + os.sep)) # true if inside this package directory (avoids sibling-prefix collisions)
            is_importlib = "<frozen importlib" in raw_path # true if frame belongs to pythons frozen import machinery
            is_internal = any(m in normalized for m in internal_markers) or any(m in raw_path for m in posix_markers) # true if frame is inside pytorch's dispatch, dynamo, compile or op internals

            if not (is_pkg or is_importlib or is_internal):
                name = Path(raw_path).name if raw_path else "<unknown>"
                return f"{name}:{cur.f_lineno}"
            
            cur = cur.f_back
    finally:
        cur = None
        del frame
    return "<unknown>:0"


def _register_tensor(tensor: torch.Tensor) -> None:
    """
        record a CUDA tensor's metadata and attach a weakref cleanup callback
    """
    if getattr(_TLS, "in_tracker", False): # Bail out if this thread is already inside the tracker to avoid recursive hooks.
        return
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return

    _TLS.in_tracker = True
    try:
        nbytes = int(tensor.numel() * tensor.element_size())
        if nbytes < MIN_TRACK_BYTES: # skips small tensors 
            return

        shape = tuple(int(d) for d in tensor.shape)
        dtype = str(tensor.dtype).replace("torch.", "")
        caller = _find_caller()
        record = TensorRecord(nbytes=nbytes, shape=shape, dtype=dtype, caller=caller)

        key = id(tensor)

        # runs when python frees `tensor`; removing the entry ensures we never hold a strong reference that keeps VRAM alive
        def _cleanup(_ref: weakref.ref, tensor_key: int = key) -> None: 
            with _LOCK:
                _RECORDS.pop(tensor_key, None)
        
        with _LOCK: # insert before registering the weakref so cleanup cannot race ahead of insertion.
            _RECORDS[key] = record

        try:
            weakref.ref(tensor, _cleanup) # attach garbage collection callback without keeping `tensor` alive.
        except TypeError:
            # roll back if the tensor subclass cannot be weak-referenced, avoiding a leaked key.
            with _LOCK:
                _RECORDS.pop(key, None)
    except Exception:
        # dont crash a users training run
        return 
    finally:
        _TLS.in_tracker = False 


class _OOMTrackerMode(TorchDispatchMode):
    """
        intercepts PyTorch ops so factory allocations (ex: torch.empty, torch.zeros, ...) are visible
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {} 
        out = func(*args, **kwargs) # runs the intercepted pytorch op and captures the output 

        # register newly produce CUDA outputs after the op completes
        if isinstance(out, torch.Tensor):
            _register_tensor(out)
        elif isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor):
                    _register_tensor(item)
        return out 


def install_tracker() -> None:
    """install dispatch-based tracking once, falling back to Tensor.__init__ if needed"""
    global _MODE, _FALLBACK_INSTALLED

    if _MODE is None: # primary path: try activating TorchDispatchMode once for full op/factory visibility
        try:
            mode = _OOMTrackerMode()
            mode.__enter__() 
            _MODE = mode
            return
        except Exception: # triggered by mode.__enter__() -> proceeds to then install fallback
            _MODE = None

    if not _FALLBACK_INSTALLED: # fallback path: overwrite Tensor.__init__ at runtime once if dispatch mode couldn't be installed
        def _wrapped_init(self: torch.Tensor, *args: object, **kwargs: object) -> None:
            _ORIG_TENSOR_INIT(self, *args, **kwargs) # run the original constructor first
            _register_tensor(self) # record the newly constructed tensor if eligible 

        torch.Tensor.__init__ = _wrapped_init 
        _FALLBACK_INSTALLED = True


def snapshot_live_tensors() -> list[TensorRecord]:
    """
        return a sorted copy of currently live tracked records for crash reporting
    """
    with _LOCK:
        return sorted(_RECORDS.values(), key=lambda r: r.nbytes, reverse=True)