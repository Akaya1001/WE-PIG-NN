"""Physics-informed surrogate and co-design of floating wind farms."""
from pathlib import Path

from wemlp import load_config

CFG = load_config(Path(__file__).parent, "WEPIGNN_CONFIG")


def model_file(folder, kind):
    """Path of a model file somewhere below `folder`, or None."""
    return next(Path(folder).rglob(CFG["files"][kind]), None)
