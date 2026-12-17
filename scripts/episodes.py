"""Synchronous, one-episode generation on the current *unsharded* text policy.

Protocol adapted from Hugging Face TRL 89c004d, examples/distillation_data_analysis_env/
evaluate.py and DistillationTrainer._get_tool_suffix_ids (Apache-2.0). Tool output
and final text extraction use OpenEnv v0.15.0. No labels, rewards or gradients here.
"""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import re
from time import perf_counter

import torch


ROOT = Path(__file__).resolve().parent.parent
REMINDER = "You have one turn left. Reply with your final answer now."
MAX_TOOL_OUTPUT = 2000
MAX_PYTHON_CALLS = 9


def _schema(name, description, arg, help_text):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {arg: {"type": "string", "description": help_text}},
                       "required": [arg]}}}


TOOLS = [
    _schema("run_python",
            "Run Python code in the live session. Variables persist across calls. pandas and numpy are available.",
            "code", "The Python code to execute."),
    _schema("submit_answer",
            "Submit the final answer to the question and end the task. Call it once, when you are sure.",
            "answer", "A single clean value."),
]


@lru_cache(maxsize=2)
def _official(filename):
    path = ROOT / "upstream/envs/data_analysis_env" / filename
    expected = {"answers.py": "ca5b84eaba31f75371c1f63bed3ca103a3337fc6c46c452e7764bb12e2998a74",
                "server/tasks.py": "4d9f3b3abf5522ec701736d70b59380186bfc0603b3ffafbb83ddc1c91668161"}
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[filename]:
        raise ValueError(f"Unverified OpenEnv module: {filename}")
    spec = importlib.util.spec_from_file_location("_opd_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render(tok, messages, generate, tools=None):
    return list(tok.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=False,
                                        add_generation_prompt=generate, enable_thinking=False))


def prompt_ids(tok, row, files):
    names = list(row["files"])
    if not names or len(set(names)) != len(names) or set(names) != set(files):
        raise ValueError("Unexpected sandbox file set")
    if any(not name or name in (".", "..") or re.search(r"[/\\\x00-\x1f]", name) for name in names):
        raise ValueError("Expected plain input filenames")
    # Only the question and public sandbox paths go into the prompt. The chroot
    # preloads numpy and pandas, so do not advertise unavailable sklearn imports.
    template = _official("server/tasks.py").DATA_TEMPLATE.replace(
        "pandas, numpy, scikit-learn and the standard library", "pandas and numpy")
    content = template.format(file_list="\n".join("- /input/" + n for n in names),
                              question=row["question"])
    return _render(tok, [{"role": "user", "content": content}], True, TOOLS)


def tool_suffix(tok, messages, eos):
    """Render only the tool/delimiter suffix. Never re-encode generated IDs."""
    call = {"type": "function", "function": {"name": messages[0]["name"], "arguments": {}}}
    dummy = [{"role": "user", "content": "dummy"},
             {"role": "assistant", "content": "", "tool_calls": [call]}]
    prefix = _render(tok, dummy, False)
    full = _render(tok, dummy + messages, True)
    while prefix and not tok.decode(prefix[-1:]).strip():
        prefix.pop()
    if not prefix or full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Chat template is not prefix-preserving for tool responses")
    start = len(prefix)
    return full[start + int(full[start] in eos):]


# Qwen3.5's XML dialect is not generic XML. In particular, Python code may
# contain unescaped &, <, > and nested quotes. Preserve string contents verbatim.
_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_BODY = re.compile(
    r"\s*<function=([^<>\s]+)>\s*<parameter=([^<>\s]+)>"
    r"\r?\n?(.*?)</parameter>\s*</function>\s*", re.S)
_PARAM = {"run_python": "code", "submit_answer": "answer"}


def parse_calls(text):
    """Return (name, value) pairs. None values denote invalid calls."""
    visible = text.rsplit("</think>", 1)[-1].split("<think>", 1)[0]
    blocks = list(_CALL.finditer(visible))
    if not blocks:
        return [("invalid", None)] if re.search(r"</?tool_call\b|<function=", visible) else []
    if (visible.count("<tool_call>") != len(blocks)
            or visible.count("</tool_call>") != len(blocks)
            or visible[blocks[-1].end():].strip()
            or any(visible[a.end():b.start()].strip() for a, b in zip(blocks, blocks[1:]))):
        return [("invalid", None)]
    calls = []
    for block in blocks:
        match = _BODY.fullmatch(block.group(1))
        if not match:
            calls.append(("invalid", None))
            continue
        name, arg, value = match.groups()
        value = value.removesuffix("\n").removesuffix("\r")
        if (_PARAM.get(name) != arg or not value.strip()
                or re.search(r"</?parameter[=>]|</?function[=>]", value)):
            value = None
        calls.append((name, value))
    return calls


class _EnvironmentFailure(Exception):
    pass


def _environment(fn, *args):
    # Never classify a model/CUDA failure as an environment failure.
    try:
        return fn(*args)
    except (TimeoutError, RuntimeError, OSError) as exc:
        raise _EnvironmentFailure(type(exc).__name__) from exc


def _generate(model, tok, ids, device, remaining, eos, sample):
    x = torch.tensor([ids], dtype=torch.long, device=device)
    kwargs = dict(temperature=1., top_k=0, top_p=1.) if sample else {}
    # Only actual decoder progress resets the background job's stall watchdog.
    import os
    if os.getenv("OPD_RUN", "").startswith("p3_") and remaining > 128:
        from transformers import StoppingCriteria, StoppingCriteriaList
        class TraceProgress(StoppingCriteria):
            def __call__(self, input_ids, scores, **extra):
                n = input_ids.shape[1] - len(ids)
                if n % 128 == 0:
                    print("decode_progress", n, "turn_budget", remaining, flush=True)
                return False
        kwargs["stopping_criteria"] = StoppingCriteriaList([TraceProgress()])
    output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                            do_sample=sample, use_cache=True, max_new_tokens=remaining,
                            eos_token_id=eos, pad_token_id=tok.pad_token_id,
                            return_dict_in_generate=False, synced_gpus=False, **kwargs)
    new = output[0, len(ids):].tolist()
    if not new or len(new) > remaining:
        raise ValueError("Generation backend returned an invalid number of tokens")
    for i, token in enumerate(new):
        if token in eos:
            return new[:i + 1], token
    return new, None


@torch.inference_mode()
def episode(model, tok, row, files, *, max_tokens, max_turns, sample, seed):
    """Return unpadded IDs, role per ID (0=context, k=assistant k), trace and costs.

    max_tokens caps the complete suffix, including observations and next prompts.
    A1 uses roles[1:] == 1 and A2/B1 uses roles[1:] > 0 against logits[:-1].
    On environment failure, exclude this rollout from training and retain its log.
    """
    from safeenv import Sandbox
    if max_turns < 1 or max_tokens < 1:
        raise ValueError("Positive generation and turn limits required")
    started = perf_counter()
    ids = prompt_ids(tok, row, files)
    roles = [0] * len(ids)
    cap = len(ids) + max_tokens
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos = list(eos) if isinstance(eos, (tuple, list)) else [eos]
    eos = sorted({int(i) for i in eos + [tok.eos_token_id] if i is not None})
    device = model.get_input_embeddings().weight.device
    devices = [device.index] if device.type == "cuda" else []
    stats = dict(turns=0, tool_calls=0, invalid_tool_calls=0, skipped_calls=0, over_cap=0,
                 python_calls=0, python_errors=0, corrected=False, submitted=False,
                 turn_limit=False, token_limit=False, env_failure=False, timeout=False,
                 prompt_tokens=len(ids), input_tokens=0, tool_seconds=0., generation_seconds=0.,
                 seed=int(seed), sample=bool(sample))
    trace = []
    answer = None
    session = None
    stack = ExitStack()
    original_mode = model.training
    model.eval()
    reason = "turn_limit"
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            try:
                session = _environment(stack.enter_context, _environment(Sandbox, files))
                for turn in range(1, max_turns + 1):
                    start = len(ids)
                    stats["turns"] = turn
                    stats["input_tokens"] += start
                    t = perf_counter()
                    new, stop = _generate(model, tok, ids, device, cap - start, eos, sample)
                    stats["generation_seconds"] += perf_counter() - t
                    ids.extend(new)
                    roles.extend([turn] * len(new))
                    text = tok.decode(new[:-1] if stop is not None else new,
                                      skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    event = dict(turn=turn, start=start, end=len(ids), eos=stop, text=text, calls=[])
                    trace.append(event)
                    if stop is None:
                        reason = "token_limit" if len(ids) == cap else "early_stop"
                        break
                    calls = parse_calls(text)
                    if not calls:
                        answer = _official("answers.py").extract_answer(text)
                        reason = "text" if answer else "invalid"
                        break
                    messages = []
                    stats["tool_calls"] += len(calls)
                    # Parallel calls were generated before seeing one another's results.
                    prior_error = stats["python_errors"] > 0
                    for name, value in calls:
                        call = dict(name=name, argument=value)
                        event["calls"].append(call)
                        if answer is not None or value is None:
                            stats["invalid_tool_calls"] += 1
                            output = "(tool error: invalid call or task already answered)"
                            call["invalid"] = True
                        elif name == "submit_answer":
                            answer = value.strip()
                            stats["submitted"] = True
                            output = "Answer received."
                        elif stats["python_calls"] >= MAX_PYTHON_CALLS:
                            stats["over_cap"] += 1
                            stats["invalid_tool_calls"] += 1
                            call["invalid"] = True
                            output = "(tool error: Python execution limit of 9 reached)"
                        elif turn == max_turns or len(ids) >= cap:
                            stats["skipped_calls"] += 1
                            call["skipped"] = True
                            continue
                        else:
                            stats["python_calls"] += 1
                            t = perf_counter()
                            try:
                                out, err, rc = _environment(session.run, value)
                            finally:
                                call["seconds"] = perf_counter() - t
                                stats["tool_seconds"] += call["seconds"]
                            call["rc"] = int(rc)
                            if rc:
                                stats["python_errors"] += 1
                            elif prior_error:
                                stats["corrected"] = True
                            output = _official("server/tasks.py").tool_output(out, err, rc, MAX_TOOL_OUTPUT)
                        call["output"] = output
                        messages.append({"role": "tool", "name": name, "content": output})
                    if answer is not None:
                        reason = "submit_answer"
                        break
                    if turn == max_turns:
                        break
                    if len(ids) >= cap:
                        reason = "token_limit"
                        break
                    if turn == max_turns - 1:
                        messages[-1]["content"] += "\n\n" + REMINDER
                    suffix = tool_suffix(tok, messages, eos)
                    # Keep whole tool messages or none. Reserve at least one generated ID.
                    if len(ids) + len(suffix) >= cap:
                        event["dropped_observation_tokens"] = len(suffix)
                        reason = "token_limit"
                        break
                    ids.extend(suffix)
                    roles.extend([0] * len(suffix))
                    event["context_end"] = len(ids)
            finally:
                _environment(stack.close)
    except _EnvironmentFailure as exc:
        reason = "env_failure"
        stats.update(env_failure=True, timeout=isinstance(exc.__cause__, TimeoutError),
                     error_type=str(exc))
    finally:
        model.train(original_mode)
    generated = sum(role > 0 for role in roles)
    stats.update(generated_tokens=generated, observation_tokens=len(ids) - stats["prompt_tokens"] - generated,
                 total_tokens=stats["input_tokens"] + generated, first_turn_tokens=roles.count(1),
                 recovery_eligible=bool(stats["python_errors"]), answered=bool(answer),
                 turn_limit=reason == "turn_limit", token_limit=reason == "token_limit",
                 invalid_output=not answer and not stats["env_failure"], stop_reason=reason,
                 cpu_seconds=getattr(session, "cpu_seconds", None),
                 startup_seconds=getattr(session, "startup_seconds", None),
                 episode_seconds=perf_counter() - started)
    return dict(input_ids=ids, roles=roles, trace=trace, answer=answer, stats=stats)
