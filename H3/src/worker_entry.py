"""Execute the existing script with PyTorch's official elastic error recording."""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys
import traceback

from torch.distributed.elastic.multiprocessing.errors import record


@record
def main() -> None:
    script = str(Path(sys.argv[1]).resolve())
    sys.argv = [script, *sys.argv[2:]]
    sys.path.insert(0, str(Path(script).parent))
    try:
        runpy.run_path(script, run_name="__main__")
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            return
        # Keep a second, stable copy even if Raven changes stdout/logging.
        directory = os.environ.get("H3_WORKER_DIAGNOSTICS_DIR")
        if directory:
            rank = os.environ.get("LOCAL_RANK", "0")
            try:
                path = Path(directory) / f"rank_{rank}_exception.txt"
                with path.open("w", encoding="utf-8") as handle:
                    handle.write(traceback.format_exc())
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError:
                pass  # Never replace the real exception with a diagnostic I/O error.
        raise


if __name__ == "__main__":
    main()
