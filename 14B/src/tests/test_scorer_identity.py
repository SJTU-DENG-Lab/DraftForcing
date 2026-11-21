"""Exercise scorer identity checks without loading model weights or Torch."""
import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


class ScorerIdentityTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[3]
        self.final = self.root / "exports/draft_step_0022500_final.pt"
        self.adapter = self.root / "training/draft_step_0022500.pt"
        self.metadata = {
            "checkpoint": str(self.final), "source_training_checkpoint": str(self.adapter),
            "num_blocks": 30,
        }
        self.preview = {"v9_final_draft": self.metadata}
        self.scorer_path = "scorer.pt"
        self.payload = {"format": "self_forcing_v9_draft_checkpoint_v1"}
        self.cfg = {"target_layers": [4, 12, 20, 28, 36], "target_dim": 5120, "draft_dim": 1536}
        self.scorer = SimpleNamespace(config=SimpleNamespace(
            **self.cfg, scorer_architecture="v1", draft_layer=29,
        ))
        self.model = SimpleNamespace(blocks=list(range(30)))
        self.torch = SimpleNamespace(load=Mock(side_effect=self.load_payload))
        impl = SimpleNamespace(REPO_ROOT=self.root, load_discrepancy_scorer=Mock(return_value=self.scorer))
        source = Path(__file__).resolve().parents[1] / "v9_scorer_inference.py"
        functions = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef)
                     and node.name in {"_checkpoint_path", "load_v9_scorer"}]
        module = ast.Module(body=[ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0,
        ), *functions], type_ignores=[])
        namespace = {"Path": Path, "torch": self.torch, "impl": impl,
                     "ANCHOR_ARCHITECTURE": "v4_anchor_gap",
                     "load_anchor_discrepancy_scorer": Mock(return_value=self.scorer)}
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        self.load = namespace["load_v9_scorer"]

    def load_payload(self, path, **kwargs):
        if str(path) == self.scorer_path:
            return self.preview
        if Path(path).resolve() == self.adapter:
            return self.payload
        raise AssertionError(f"unexpected checkpoint read: {path}")

    def run_loader(self, checkpoint, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.load(self.scorer_path, None, "cpu", self.model, self.cfg, checkpoint, **kwargs)

    def test_original_final_still_loads(self):
        self.assertIs(self.run_loader(self.final), self.scorer)
        self.assertEqual(self.torch.load.call_count, 1)

    def test_original_training_checkpoint_loads_from_export_provenance(self):
        self.assertIs(self.run_loader(self.adapter), self.scorer)
        self.assertEqual(self.torch.load.call_count, 2)

    def test_cached_payload_avoids_rereading_training_weights(self):
        self.assertIs(self.run_loader(
            self.adapter.relative_to(self.root), draft_payload=self.payload,
        ), self.scorer)
        self.assertEqual(self.torch.load.call_count, 1)

    def test_different_training_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different final v9 draft checkpoint"):
            self.run_loader(self.adapter.with_name("draft_step_0023000.pt"), draft_payload=self.payload)

    def test_relocated_release_uses_published_names_and_scorer_metadata(self):
        relocated = self.root / "release/draft_step_0022500_final.pt"
        self.scorer_path = "discrepancy_head_step_0000699_anchor_gap.pt"
        self.preview.update(step=699, head_config={"scorer_architecture": "v4_anchor_gap"})
        self.scorer.config.scorer_architecture = "v4_anchor_gap"
        self.assertIs(self.run_loader(relocated), self.scorer)
        self.assertEqual(self.torch.load.call_count, 1)
        relocated_adapter = relocated.with_name("draft_step_0022500.pt")
        self.assertIs(self.run_loader(relocated_adapter, draft_payload=self.payload), self.scorer)
        with self.assertRaisesRegex(ValueError, "regular v9 training checkpoint"):
            self.run_loader(relocated_adapter, draft_payload={"format": "self_forcing_v9_draft_final_v1"})
        with self.assertRaisesRegex(ValueError, "different final v9 draft checkpoint"):
            self.run_loader(relocated.with_name("draft_step_0023000_final.pt"))
        self.scorer_path = "SelfForcing14B_Verifier.pt"
        renamed = relocated.with_name("SelfForcing14B_Draft.pt")
        self.assertIs(self.run_loader(renamed), self.scorer)
        self.assertIs(self.run_loader(relocated_adapter, draft_payload=self.payload), self.scorer)
        self.preview["step"] = 700
        with self.assertRaisesRegex(ValueError, "different final v9 draft checkpoint"):
            self.run_loader(renamed)

    def test_legacy_head_requires_original_final(self):
        self.metadata.pop("source_training_checkpoint")
        self.assertIs(self.run_loader(self.final), self.scorer)
        with self.assertRaisesRegex(ValueError, "different final v9 draft checkpoint"):
            self.run_loader(self.adapter, draft_payload=self.payload)

    def test_final_payload_cannot_impersonate_source_training_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "regular v9 training checkpoint"):
            self.run_loader(self.adapter, draft_payload={"format": "self_forcing_v9_draft_final_v1"})

    def test_source_identity_does_not_bypass_topology_check(self):
        self.metadata["num_blocks"] = 20
        with self.assertRaisesRegex(ValueError, "block count differs"):
            self.run_loader(self.adapter, draft_payload=self.payload)

    def test_source_identity_does_not_bypass_feature_check(self):
        self.cfg["target_dim"] = 4096
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            self.run_loader(self.adapter, draft_payload=self.payload)


if __name__ == "__main__":
    unittest.main()
