"""CPU tests. Scripted model outputs and mocked sandbox only, never execute Python calls."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import episodes as ep

ROW = {"question": "Count rows.", "files": ["data.csv"]}
FILES = {"data.csv": "/private/hidden/data.csv"}
END, PAD = 248046, 248044


class LocalTokenizer:
    """Fallback for staging without model files. Use actual TRL Qwen template, character IDs."""
    pad_token_id, eos_token_id = PAD, END

    def __init__(self, source):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        if hashlib.sha256(source).hexdigest() != "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80":
            raise ValueError("Unexpected Qwen template")
        self.template = ImmutableSandboxedEnvironment().from_string(source.decode())

    def apply_chat_template(self, messages, **kwargs):
        assert not kwargs["enable_thinking"]
        return self.encode(self.template.render(messages=messages, **kwargs))

    def encode(self, text, **kwargs):
        return [END if c == "\x00" else ord(c) for c in text.replace("<|im_end|>", "\x00")]

    def decode(self, ids, **kwargs):
        return "".join("<|im_end|>" if t == END else chr(t) for t in ids)


class Policy(torch.nn.Module):
    def __init__(self, replies):
        super().__init__()
        self.emb = torch.nn.Embedding(1, 1)
        self.generation_config = SimpleNamespace(eos_token_id=PAD)
        self.replies = iter(replies)
        self.prefixes = []

    def get_input_embeddings(self):
        return self.emb

    def generate(self, input_ids, **kwargs):
        assert not self.training and not torch.is_grad_enabled()
        assert set(kwargs["eos_token_id"]) == {PAD, END}
        assert not kwargs["synced_gpus"]
        if kwargs["do_sample"]:
            assert kwargs["top_k"] == 0 and kwargs["temperature"] == kwargs["top_p"] == 1.
        self.prefixes.append(input_ids[0].tolist())
        torch.rand(3)
        reply = next(self.replies)[:kwargs["max_new_tokens"]]
        return torch.cat((input_ids, torch.tensor([reply])), dim=1)


class Session:
    def __init__(self, files):
        assert files == FILES
        self.calls = []
        self.closed = False

    def __enter__(self):
        return self

    def run(self, code):
        self.calls.append(code)
        if code == "bad":
            return "", "KeyError: x", 1
        if code == "slow":
            raise TimeoutError
        return "42", "Warning", 0

    def __exit__(self, *args):
        self.closed = True
        self.cpu_seconds = .2


def call(value, name="run_python", arg="code"):
    return f"<tool_call>\n<function={name}>\n<parameter={arg}>\n{value}\n</parameter>\n</function>\n</tool_call>"


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ep.ROOT
        cache = root / "cache/Qwen3.5-2B"
        if cache.is_dir():
            from transformers import AutoTokenizer
            cls.tok = AutoTokenizer.from_pretrained(cache, local_files_only=True, trust_remote_code=False)
        else:
            path = "trl/chat_templates/qwen3_5_nothink.jinja"
            if (root / "trl.zip").exists():
                with ZipFile(root / "trl.zip") as z:
                    content = z.read(next(n for n in z.namelist() if n.endswith(path)))
            else:
                content = next((root / "upstream").glob("trl-*/" + path)).read_bytes()
            cls.tok = LocalTokenizer(content)
        print("Test tokenizer:", type(cls.tok).__name__)
        if not (root / "upstream/envs/data_analysis_env/answers.py").is_file():
            temp = tempfile.TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            with ZipFile(root / "openenv_selected.zip") as z:
                for f in ("answers.py", "server/tasks.py"):
                    z.extract("envs/data_analysis_env/" + f, Path(temp.name) / "upstream")
            override = patch.object(ep, "ROOT", Path(temp.name))
            override.start()
            cls.addClassCleanup(override.stop)
        cls.addClassCleanup(ep._official.cache_clear)

    def ids(self, text, eos=END):
        return self.tok.encode(text, add_special_tokens=False) + [eos]

    def run_case(self, replies, budget=8192, turns=4):
        self.policy = Policy(replies)
        self.session = Session(FILES)
        safeenv = SimpleNamespace(Sandbox=lambda files: self.session)
        state = torch.get_rng_state()
        with patch.dict(sys.modules, {"safeenv": safeenv}):
            result = ep.episode(self.policy, self.tok, ROW, FILES,
                                max_tokens=budget, max_turns=turns, sample=True, seed=42)
        self.assertTrue(self.session.closed and self.policy.training)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(result["roles"]), len(result["input_ids"]))
        self.assertEqual(result["stats"]["generated_tokens"], sum(t > 0 for t in result["roles"]))
        self.assertLessEqual(len(result["roles"]) - result["stats"]["prompt_tokens"], budget)
        self.assertNotIn("private", self.tok.decode(self.policy.prefixes[0]))
        self.assertIn("/input/data.csv", self.tok.decode(self.policy.prefixes[0]))
        json.dumps(result, allow_nan=False)
        return result

    def test_mask_recovery_and_eos_padding_collision(self):
        replies = [self.ids(call("bad")), self.ids(call("fixed")), self.ids(call("42", "submit_answer", "answer"), PAD)]
        item = self.run_case([r + [PAD, PAD] for r in replies], turns=3)
        self.assertEqual(item["answer"], "42")
        for n, reply in enumerate(replies, 1):
            kept = [x for x, role in zip(item["input_ids"], item["roles"]) if role == n]
            self.assertEqual(kept, reply)
            self.assertEqual(self.policy.prefixes[n-1], item["input_ids"][:item["trace"][n-1]["start"]])
        self.assertIn("KeyError", self.tok.decode(self.policy.prefixes[1]))
        self.assertIn(ep.REMINDER, self.tok.decode(self.policy.prefixes[2]))
        self.assertEqual(item["stats"]["python_errors"], 1)
        self.assertTrue(item["stats"]["corrected"])
        self.assertTrue(item["stats"]["submitted"])
        self.assertEqual(item["roles"][-1], 3)
        self.assertEqual(item["roles"].count(0), item["stats"]["prompt_tokens"] + item["stats"]["observation_tokens"])

    def test_parallel_and_final_text(self):
        item = self.run_case([self.ids(call("a < 5 & b") + "\n" + call("x")), self.ids("Final answer: **42**")])
        self.assertEqual(item["answer"], "42")
        self.assertEqual(self.session.calls, ["a < 5 & b", "x"])
        suffix = item["input_ids"][item["trace"][0]["end"]:item["trace"][1]["start"]]
        self.assertEqual(self.tok.decode(suffix).count("<tool_response>"), 2)
        self.assertFalse(item["stats"]["submitted"])

    def test_parallel_cap_and_first_submit_wins(self):
        item = self.run_case([self.ids("\n".join(call(str(i)) for i in range(11))),
                              self.ids(call("first", "submit_answer", "answer") + "\n" + call("never"))])
        self.assertEqual(item["answer"], "first")
        self.assertEqual(item["stats"]["over_cap"], 2)
        self.assertEqual(len(self.session.calls), 9)
        self.assertEqual(item["stats"]["invalid_tool_calls"], 3)

    def test_parallel_success_does_not_repair_unseen_error(self):
        item = self.run_case([self.ids(call("bad") + "\n" + call("fixed")), self.ids("42")])
        self.assertTrue(item["stats"]["recovery_eligible"])
        self.assertFalse(item["stats"]["corrected"])

    def test_truncation(self):
        first = self.ids(call("bad"))
        item = self.run_case([first], budget=len(first) - 2)
        self.assertTrue(item["stats"]["token_limit"])
        self.assertEqual(self.session.calls, [])
        self.assertIsNone(item["trace"][0]["eos"])
        item = self.run_case([first], budget=len(first) + 1)
        self.assertTrue(item["stats"]["token_limit"])
        self.assertEqual(item["stats"]["observation_tokens"], 0)
        self.assertEqual(self.session.calls, ["bad"])

    def test_bad_xml_and_turn_limit(self):
        item = self.run_case([self.ids("<tool_call>broken"), self.ids(call("never"))], turns=2)
        self.assertTrue(item["stats"]["turn_limit"])
        self.assertEqual(item["stats"]["invalid_tool_calls"], 1)
        self.assertEqual(self.session.calls, [])
        self.assertEqual(ep.parse_calls("<think>" + call("never") + "</think>done"), [])
        self.assertEqual(ep.parse_calls(call("x", "unknown")), [("unknown", None)])

    def test_timeout(self):
        item = self.run_case([self.ids(call("slow"))])
        self.assertTrue(item["stats"]["timeout"] and item["stats"]["env_failure"])
        self.assertFalse(item["stats"]["invalid_output"])
        self.assertEqual(item["stats"]["cpu_seconds"], .2)

    def test_live_template_suffix(self):
        msg = [{"role": "user", "content": "test"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"type": "function", "function": {"name": "run_python", "arguments": {"code": "1"}}}]}]
        tool = [{"role": "tool", "name": "run_python", "content": "1"}]
        partial = ep._render(self.tok, msg, False, ep.TOOLS)
        while not self.tok.decode(partial[-1:]).strip():
            partial.pop()
        self.assertEqual(partial[-1], END)
        self.assertEqual(partial + ep.tool_suffix(self.tok, tool, [END, PAD]),
                         ep._render(self.tok, msg + tool, True, ep.TOOLS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
