"""Expert parameter sets per world.

The S0-S4 expert keeps its v1 constants in expert_search.py. A calibrated
set for another world is stored as JSON next to this file and applied in
memory, so v1 results stay reproducible from the same source.
"""

import json
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es

HERE = Path(__file__).resolve().parent
V2 = HERE / "params_v2.json"


def load(path=V2):
    p = json.loads(Path(path).read_text())
    return {
        "nominal": {k: (np.array(v["tip_m"]), np.array(v["axis"])) for k, v in p["nominal"].items()},
        "release_bias": {k: tuple(v) for k, v in p["release_bias_mm"].items()},
        "orig_release_offset": {k: np.array(v) for k, v in p.get("orig_expert_release_offset_m", {}).items()},
        "orig_insert_offset": {k: np.array(v) for k, v in p.get("orig_expert_insert_offset_m", {}).items()},
    }


def apply(params):
    """Replace the expert's nominal in-hand model and release bias in this process."""
    for pose, val in params["nominal"].items():
        es.NOMINAL[pose] = val
    for pose, val in params["release_bias"].items():
        es.RELEASE_BIAS[pose] = val
    from pih.expert import expert as orig

    for pose, val in params.get("orig_release_offset", {}).items():
        orig.RELEASE_OFFSET[pose] = val
    for pose, val in params.get("orig_insert_offset", {}).items():
        orig.INSERT_OFFSET[pose] = val
