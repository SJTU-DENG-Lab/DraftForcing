"""Import the final v9 implementation under an unambiguous module name."""
from functools import lru_cache
import importlib.util
import sys

from h3_common import V9_DIR, ensure_python_path


@lru_cache(None)
def training_reference():
    ensure_python_path()
    name = "_h3_final_v9_training_reference"
    spec = importlib.util.spec_from_file_location(name, V9_DIR / "training_losses.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def head_reference():
    module = latest_scorer_reference("anchor_gap_head")
    return module.DiscrepancyHead, module.DiscrepancyHeadConfig, module.FrozenEmpiricalCDF


@lru_cache(None)
def latest_scorer_reference(filename):
    """Use the deployed Anchor Gap source without ambiguous sys.path imports."""
    name = f"_h3_latest_v9_{filename}"
    path = V9_DIR / f"{filename}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(None)
def scorer_training_reference():
    # The distributed helpers still import the original CDF implementation.
    # Its serialized representation and quantile objective are unchanged.
    ensure_python_path()
    from h3_common import SPEC_DIR
    if str(SPEC_DIR) not in sys.path:
        sys.path.append(str(SPEC_DIR))
    name = "_h3_final_v9_scorer_training_reference"
    spec = importlib.util.spec_from_file_location(name, V9_DIR / "scorer_training.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
