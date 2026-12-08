"""Launch the local Streamlit toolkit in the default web browser."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def main() -> int:
    missing = [
        package
        for package in ("streamlit", "sklearn", "graphviz", "pm4py")
        if importlib.util.find_spec(package) is None
    ]
    if missing:
        print("Required packages are missing: " + ", ".join(missing))
        print("Install them with:")
        print(
            f'  "{sys.executable}" -m pip install '
            "-r requirements-toolkit.txt"
        )
        return 1
    app = Path(__file__).with_name("toolkit_app.py")
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--server.headless=false",
            "--browser.gatherUsageStats=false",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())

