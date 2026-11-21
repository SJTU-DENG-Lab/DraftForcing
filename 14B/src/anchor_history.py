"""Per-video anchor state shared by training and whole-chunk inference."""
from __future__ import annotations

ANCHOR_ARCHITECTURE = "v4_anchor_gap"


class TargetAnchorState:
    """Only actually emitted Target chunks replace the anchor.

    Features must be detached snapshots of clean-commit backbone states, not
    trainable projections. Block indices are zero-based; logs are one-based.
    Merely generating a paired Target for a training label never calls commit.
    """

    def __init__(self):
        self.hidden = None
        self.block_index = None
        self.prev_producer = None

    def commit(self, hidden, block_index: int, producer: str):
        if producer in {"target", "target(fallback)"}:
            self.hidden = hidden
            self.block_index = block_index
        self.prev_producer = producer

    def inputs(self, block_index: int, device=None):
        if self.hidden is None or self.block_index is None:
            raise RuntimeError("no actually emitted Target anchor is available")
        gap = block_index - self.block_index
        if gap < 1:
            raise ValueError("anchor must precede the current proposal")
        hidden = self.hidden if device is None else {
            layer: value.to(device) for layer, value in self.hidden.items()
        }
        return {"anchor_hidden": hidden, "anchor_gap": gap}

    def metadata(self, block_index: int):
        values = self.inputs(block_index)
        return {"anchor_chunk_index": self.block_index + 1,
                "anchor_gap": values["anchor_gap"],
                "prev_chunk_producer": self.prev_producer}
