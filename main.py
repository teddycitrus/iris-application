"""Start Iris. Run `python main.py --help` for the options."""

import subprocess
import sys
from pathlib import Path


def main():
    try:
        from iris.app import main as run
    except ImportError as e:
        # Started with a Python that lacks the packages: use the project's own environment.
        name = "pythonw.exe" if sys.stdout is None else "python.exe"
        own = Path(__file__).resolve().parent / ".venv" / "Scripts" / name
        if own.exists() and own != Path(sys.executable):
            return subprocess.call([str(own), str(Path(__file__).resolve()), *sys.argv[1:]])
        print(f"{e}. Install Iris first: py -m venv .venv, then .venv\\Scripts\\pip install -e .")
        return 1
    return run()


if __name__ == "__main__":
    sys.exit(main())
