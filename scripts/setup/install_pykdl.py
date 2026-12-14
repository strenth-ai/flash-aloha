#!/usr/bin/env python3
"""Install the host's matching PyKDL extension into the shared project venv."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, help="Matching PyKDL extension built for this Python")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if Path(sys.prefix).resolve() != (root / ".venv").resolve():
        parser.error("Run this script with the repository's .venv/bin/python")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    destination = Path(sysconfig.get_path("platlib")) / f"PyKDL{suffix}"
    source = args.module or (destination if destination.is_file() else
                             Path("/usr/lib/python3/dist-packages") / destination.name)
    if not source.is_file():
        parser.error("Matching PyKDL not found. On Ubuntu 24.04 with Python 3.12, install "
                     "python3-pykdl and liborocos-kdl1.5, or provide --module PATH.")
    spec = importlib.util.spec_from_file_location("PyKDL", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.Frame().p.Norm() == 0
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    print(f"PyKDL {getattr(module, '__version__', 'native')} available at {destination}")


if __name__ == "__main__":
    main()
