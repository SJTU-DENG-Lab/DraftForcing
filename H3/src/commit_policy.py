"""Inference commits native Target samples; legacy dataset recipes stay explicit."""

INFERENCE_COMMIT_VERSION = "raven_native_clean_v1"


def inference_config(cfg: dict) -> dict:
    # Old config/checkpoint files set this True for their training data. Never
    # let that legacy option silently change the Target algorithm at inference.
    return dict(cfg, reencode_target_commits=False,
                inference_target_commit=INFERENCE_COMMIT_VERSION)


def require_native_commit(reencode: bool) -> None:
    if reencode:
        raise ValueError("inference requires native clean Target commits; pass reencode_target=False")
