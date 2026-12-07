import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    am = cfg["answer_model"]
    am["base_url"] = os.environ.get("SWARMLAB_BASE_URL", am["base_url"])
    am["model"] = os.environ.get("SWARMLAB_MODEL", am["model"])
    return cfg
