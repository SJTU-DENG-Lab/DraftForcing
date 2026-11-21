"""Lightweight RNG-control regression, runnable without Torch or model weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


class CounterRNG:
    def __init__(self):
        self.position = 0

    def get_rng_state(self, device=None):
        return self.position

    def set_rng_state(self, state, device=None):
        self.position = state

    def draw(self, count):
        result = list(range(self.position, self.position + count))
        self.position += count
        return result


class PairedTargetRNGTest(unittest.TestCase):
    def setUp(self):
        self.cpu = CounterRNG()
        self.cuda = CounterRNG()
        self.torch = SimpleNamespace(get_rng_state=self.cpu.get_rng_state,
                                     set_rng_state=self.cpu.set_rng_state, cuda=self.cuda)
        source = Path(__file__).resolve().parents[1] / "infer.py"
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "paired_target_chunk")
        # Execute the actual helper, without importing the heavyweight model runtime.
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                  function], type_ignores=[])
        namespace = {"torch": self.torch}
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        self.paired = namespace["paired_target_chunk"]
        self.noise = SimpleNamespace(device="cuda:0")

    def generate(self, count):
        return self.cpu.draw(count), self.cuda.draw(count)

    def test_rejection_matches_training_and_keeps_next_proposal_rng(self):
        before = self.cpu.get_rng_state(), self.cuda.get_rng_state()
        draft = self.generate(3)
        after = self.cpu.get_rng_state(), self.cuda.get_rng_state()
        runner = SimpleNamespace(generate_chunk=lambda noise, start: self.generate(4))
        training_target = self.paired(runner, self.noise, 3, *before)
        self.assertEqual(after, (self.cpu.get_rng_state(), self.cuda.get_rng_state()))
        expected_next = self.generate(3)
        # Learned chunkwise/zero-prefix fallback starts from the same post-draft state.
        self.cpu.set_rng_state(after[0]); self.cuda.set_rng_state(after[1])
        fallback = self.paired(runner, self.noise, 3, *before)
        self.assertEqual(training_target, fallback)
        self.assertEqual(draft[0], fallback[0][:3])
        self.assertEqual(draft[1], fallback[1][:3])
        self.assertEqual(expected_next, self.generate(3))

    def test_target_failure_restores_both_rng_states(self):
        before = self.cpu.get_rng_state(), self.cuda.get_rng_state()
        self.generate(3)
        after = self.cpu.get_rng_state(), self.cuda.get_rng_state()

        def failing_target(noise, start):
            self.generate(4)
            raise RuntimeError("target failed")

        with self.assertRaisesRegex(RuntimeError, "target failed"):
            self.paired(SimpleNamespace(generate_chunk=failing_target), self.noise, 3, *before)
        self.assertEqual(after, (self.cpu.get_rng_state(), self.cuda.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
