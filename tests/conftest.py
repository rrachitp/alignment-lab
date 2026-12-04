import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def tiny_lab(tmp_path_factory):
    """A complete pipeline run with the tiny preset (a few seconds on CPU)."""
    from alignlab.config import preset
    from alignlab.core.pipeline import Lab

    home = tmp_path_factory.mktemp("home")
    cfg = preset("tiny")
    cfg.device = "cpu"
    lab = Lab(cfg, home / "runs" / "tiny")
    lab.run_all()
    return lab
