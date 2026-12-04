"""Entry point used by PyInstaller and run.bat."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from alignlab.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
