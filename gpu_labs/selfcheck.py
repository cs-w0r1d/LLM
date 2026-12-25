"""用标准库检查数据边界、奖励、流解析、时延统计、配对评测，完全离线。"""
import io
import math
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from align import exact, records
from compare import configure_padding, paired
from preflight import pins
from serve import agent, launch, stream, summary, tokens
from verify_export import compare


class TestLab(unittest.TestCase):
    def test_train_holdout(self):
        def pairs(rows):
            return {tuple(sorted(map(int, re.findall(r"[0-9]+", row["question"])))) for row in rows}

        self.assertEqual(len(records()) + len(records(True)), 144)
        self.assertFalse(pairs(records()) & pairs(records(True)))
        self.assertEqual(exact([" 20", "20 abc", "020"], ["20"] * 3), [1., 0., 0.])
        with self.assertRaises(ValueError):
            exact([], ["20"])

    def test_payload(self):
        self.assertEqual(tokens(0, True)[:1536], tokens(2, True)[:1536])
        self.assertNotEqual(tokens(0, True), tokens(2, True))
        self.assertNotEqual(tokens(0, False)[:1536], tokens(2, False)[:1536])
        self.assertEqual(len(tokens(1, False)), 128)
        self.assertEqual(len(tokens(0, False)), 2048)
        with patch("serve.subprocess.run") as proc, redirect_stdout(io.StringIO()):
            launch(Path("."), 8000, True, False)
            self.assertIn("--no-enable-prefix-caching", proc.call_args.args[0])
            self.assertIn("--enforce-eager", proc.call_args.args[0])
            self.assertEqual(proc.call_args.kwargs["env"]["VLLM_USE_V1"], "0")

    def test_stream(self):
        lines = (b'data: {"choices":[{"text":""}]}\n\n'
                 b'data: {"choices":[{"text":"1"}]}\n\n'
                 b'data: {"choices":[],"usage":{"completion_tokens":32}}\n\n')
        with self.assertRaises(ValueError):
            stream(io.BytesIO(lines))
        self.assertEqual(stream(io.BytesIO(lines + b'data: [DONE]\n'))[1]["completion_tokens"], 32)

    def test_latency(self):
        ok = dict(prompt=128, output=32, lag_ms=2, total_ms=10, first_ms=5)
        stats = summary([ok, dict(error="timeout", lag_ms=7)], elapsed=2)
        self.assertEqual(stats["output_tokens_s"], 16)
        self.assertEqual(stats["failures"], 1)
        self.assertEqual(stats["first_p95_ms"], {"128": 5, "2048": None})
        self.assertEqual(stats["client_lag_p95_ms"], 7)

    def test_agent(self):
        with patch("serve.post", side_effect=[
            {"choices":[{"message":{"content":answer}}]} for answer in ("west", "18:30 [west]")]):
            with redirect_stdout(io.StringIO()):
                agent(8000)
        with patch("serve.post", return_value={"choices":[{"message":{"content":"unknown"}}]}):
            with self.assertRaises(ValueError):
                agent(8000)

    def test_generation_padding(self):
        for pad, eos, expected in [(0, 2, 0), (3, None, 3), (None, 2, 2), (None, 0, 0)]:
            with self.subTest(pad=pad, eos=eos):
                tokenizer = SimpleNamespace(pad_token_id=pad, eos_token_id=eos)
                configure_padding(tokenizer)
                self.assertEqual(tokenizer.pad_token_id, expected)
        with self.assertRaisesRegex(ValueError, "PAD 和 EOS"):
            configure_padding(SimpleNamespace(pad_token_id=None, eos_token_id=None))

    def test_comparison(self):
        x = dict(mode="bf16", setup={}, scores={"a":0, "b":1, "c":0}, seconds=[2, 3, 4])
        y = dict(mode="nf4", setup={}, scores={"a":1, "b":1, "c":0}, seconds=[1, 2, 3])
        row = paired(x, y)
        self.assertEqual(row["gained"], 1)
        self.assertTrue(math.isclose(row["delta_pp"], 100/3))
        self.assertEqual(row["generation_speedup"], 1.5)
        with self.assertRaises(ValueError):
            paired(x, dict(y, scores={"a":1}))

    def test_export(self):
        cases = [dict(prompt_token_ids=[0, 1, 2, 4], generated_token_ids=[5, 7]),
                 dict(prompt_token_ids=[0, 1, 3, 4], generated_token_ids=[6, 5, 7])]
        compare(cases, [[5, 7], [6, 5, 7]])
        for bad in ([[5, 7]], [[5], [6, 5, 7]], [[6, 5, 7], [5, 7]], [[5, 7], [6, 5, 7, 7]]):
            with self.assertRaises(ValueError):
                compare(cases, bad)

    def test_versions(self):
        self.assertEqual(dict(pins("requirements-v1.txt"))["vllm"], "0.36.0")
        self.assertEqual(dict(pins("requirements-hf.txt"))["torch"], "2.8.0")


if __name__ == "__main__":
    unittest.main()
