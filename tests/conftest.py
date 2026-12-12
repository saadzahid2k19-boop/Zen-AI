"""Shared setup for the tests: small made-up data in a temporary folder, so the tests run anywhere in
seconds (GitHub Actions included) without the 700 MB FDIC download, the AI search models or a Gemini key."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="zen-tests-"))
os.environ.update(ZEN_DATA_DIR=str(TMP / "data"), ZEN_MODELS_DIR=str(TMP / "models"), ZEN_LOG_DIR=str(TMP / "logs"),
                  ZEN_LIGHT="1", GEMINI_API_KEY="test-key")
sys.path.insert(0, str(ROOT))

from tests.fixture import make_fixture  # noqa: E402  (must come after the settings above)

make_fixture(TMP)
