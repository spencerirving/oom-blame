from __future__ import annotations

import runpy
import sys

from .hook import install_hook

def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m oom_blame <script.py> [args...]", file=sys.stderr)
        sys.exit(2)

    install_hook()
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name="__main__")

if __name__ == "__main__":
    main()