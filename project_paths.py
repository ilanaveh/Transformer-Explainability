"""Machine-specific paths, relative to the repository root or absolute."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CONFIG = REPO_ROOT / "paths.local.json"
if not CONFIG.is_file():
    raise FileNotFoundError(f"Copy paths.example.json to {CONFIG} and set APVIT_ROOT.")

with CONFIG.open(encoding="utf-8-sig") as f:
    paths = json.load(f)

APVIT_ROOT = (REPO_ROOT / paths["APVIT_ROOT"]).resolve()
if not (APVIT_ROOT / "mmcls").is_dir():
    raise FileNotFoundError(f"No mmcls directory in {APVIT_ROOT}. Check APVIT_ROOT in {CONFIG}.")
