#!/usr/bin/env python3
"""Build secret-scrubbed, packed ChatML + Tool-Call + Effort SFT shards from ~/.flashagent/sessions.

Aligns 100% with FlashLM 64K tokenizer special tokens and native effort regulator:
  <|im_start|>system\n<|effort_min|>\n...<tools>...</tools><|im_end|>\n
  <|im_start|>user\n...<|im_end|>\n
  <|im_start|>assistant\n<|think|>...</|think|>[content][<|tool_call|>{"name":...,"arguments":...}</|tool_call|>]<|im_end|>\n
  <|im_start|>tool\n<|tool_response|>...</|tool_response|><|im_end|>\n
  ...<|endoftext|>

- Non-reasoning turns map to <|effort_min|> with empty `<|think|></|think|>`.
- Reasoning turns map by length to <|effort_low|>, <|effort_med|>, <|effort_high|>, <|effort_max|>.
- Also includes clean non-tool .flashagent sessions + native effort anchor dialogues (+ optional HF replay)
  so both tool-calling and the native effort/<|think|> regulator generalize cleanly.

Usage:
  python3 poc_v3/prepare_agentic_sft.py --extract-base
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

TOOL_DESCRIPTIONS: dict[str, str] = {
    "run_shell": "Execute a bash shell command. Args: command (str), background (bool?), timeout_ms (int?), description (str?).",
    "bash": "Execute a bash command. Args: command (str).",
    "read_file": "Read lines from a file. Args: path (str), offset (int?), limit (int?).",
    "read": "Read a file or directory. Args: path (str), offset (int?), limit (int?).",
    "edit_file": "Apply targeted search/replace edits to a file. Args: path (str), edits (list of {old, new}).",
    "edit": "Edit or create a file. Args: path (str), edits (list?) or content (str?).",
    "write_file": "Create or overwrite a file. Args: path (str), content (str).",
    "list_dir": "List files and directories at a path. Args: path (str?).",
    "grep": "Search file contents with regex. Args: pattern (str), path (str?), glob (str?), case_insensitive (bool?).",
    "search": "Search codebase for pattern. Args: pattern (str), path (str?), limit (int?).",
    "glob": "Find files matching a glob pattern. Args: pattern (str).",
    "plan": "Create or update a task plan. Args: action (str), steps/items (list?).",
    "update_plan": "Update task step statuses. Args: steps (list).",
    "web_search": "Search the web. Args: query (str), count (int?).",
    "web_fetch": "Fetch webpage contents. Args: url (str).",
    "web": "Search or fetch web pages. Args: action (str), query/url (str).",
    "ask_user": "Ask the user a clarifying question. Args: question/questions.",
    "user_interaction": "Prompt the user with structured questions/options. Args: question/questions.",
    "spawn_agent": "Launch a helper subagent. Args: role (str), task (str), max_steps (int?).",
    "review_agent": "Review subagent output. Args: agent (str), verdict (str), note (str?).",
    "memory": "Read/write persistent agent memory. Args: command (str), path/title/content.",
    "memory_create": "Create a memory note. Args: title (str), content (str), type (str?).",
    "memory_read": "Read a memory note. Args: header/path (str).",
    "memory_update": "Update a memory note. Args: header/path, content.",
    "git_status": "Check git repository status. Args: path (str?).",
    "http_request": "Send an HTTP request. Args: url (str), headers (dict?).",
    "outline_file": "List symbols/outline of a source file. Args: path (str).",
    "view_image": "Inspect an image file. Args: path (str).",
    "task": "Manage background tasks. Args: action (str), task_id (str?).",
}

EXCLUDE_MODEL_SUBSTRINGS = (
    "zalupa",
    "uncensored",
    "local-model",
)

SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_-]{18,}"), "[REDACTED_KEY]"),
    (re.compile(r"AIza[A-Za-z0-9_-]{20,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"glpat-[A-Za-z0-9_-]{18,}"), "[REDACTED_GL_TOKEN]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{20,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"/home/flashback"), "/workspace"),
]

EFFORT_ANCHOR_CONVOS: list[list[dict[str, str]]] = [
    [
        {"role": "system", "content": "<|effort_min|>"},
        {"role": "user", "content": "Сколько будет 17 * 24?"},
        {"role": "assistant", "content": "<|think|></|think|>408"},
    ],
    [
        {"role": "system", "content": "<|effort_min|>"},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "<|think|></|think|>Paris."},
    ],
    [
        {"role": "system", "content": "<|effort_low|>"},
        {"role": "user", "content": "What is binary search time complexity?"},
        {"role": "assistant", "content": "<|think|>Halves search space each step.</|think|>O(log n)."},
    ],
    [
        {"role": "system", "content": "<|effort_med|>"},
        {"role": "user", "content": "Напиши функцию бинарного поиска на Python."},
        {"role": "assistant", "content": "<|think|>User asks for Python binary search. Maintain left/right bounds, check mid element, narrow interval cleanly.</|think|>```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n```"},
    ],
    [
        {"role": "system", "content": "<|effort_high|>"},
        {"role": "user", "content": "Реши уравнение 3x + 7 = 22 и объясни."},
        {"role": "assistant", "content": "<|think|>1. Subtract 7 from both sides: 3x = 22 - 7 = 15.\n2. Divide by 3: x = 15 / 3 = 5.\n3. Verify: 3 * 5 + 7 = 22. Explain steps clearly in Russian.</|think|>Ответ: x = 5.\n\n1. Переносим 7 в правую часть: `3x = 15`.\n2. Делим на 3: `x = 5`."},
    ],
    [
        {"role": "system", "content": "<|effort_high|>"},
        {"role": "user", "content": "If a train travels 120 km in 1.5 hours and then slows to 60 km/h for 30 minutes, what is its average speed?"},
        {"role": "assistant", "content": "<|think|>1. First leg: 120 km in 1.5 h.\n2. Second leg: 60 km/h for 0.5 h = 30 km.\n3. Total distance = 120 + 30 = 150 km. Total time = 1.5 + 0.5 = 2.0 h.\n4. Average speed = 150 / 2.0 = 75 km/h.</|think|>Total distance is 120 + 60 * 0.5 = 150 km over 1.5 + 0.5 = 2 hours, so the average speed is 75 km/h."},
    ],
    [
        {"role": "system", "content": "<|effort_min|>"},
        {"role": "user", "content": "If a train travels 120 km in 1.5 hours and then slows to 60 km/h for 30 minutes, what is its average speed?"},
        {"role": "assistant", "content": "<|think|></|think|>75 km/h (150 km total in 2 hours)."},
    ],
    [
        {"role": "system", "content": "<|effort_max|>"},
        {"role": "user", "content": "Explain why ACED uses 1 global KV cache instead of per-layer KV caches."},
        {"role": "assistant", "content": "<|think|>1. Standard GQA stores K and V tensors for every decoder layer (e.g. 16-32x memory).\n2. ACED runs a lightweight 8L Encoder (6 KDA + 2 SWA) to build a single compact KV_global (d=256, 2 NoPE heads).\n3. All 15 Cross-Attention layers in the MoE Decoder read from that shared KV_global, reducing KV memory by >10x and enabling Suffix-Only Prefill.</|think|>ACED replaces per-layer KV caches with a single shared `KV_global` (`d=256`, 2 NoPE heads) produced by the 8-layer Encoder, cutting KV cache memory by over an order of magnitude and enabling Suffix-Only Prefill."},
    ],
]


def scrub_text(txt: str) -> str:
    for pat, repl in SECRET_PATTERNS:
        txt = pat.sub(repl, txt)
    return txt


CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")


def truncate_middle(txt: str, max_chars: int) -> str:
    txt = txt.strip()
    if len(txt) <= max_chars:
        return txt
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(txt) - max_chars
    return f"{txt[:head]}\n... [truncated {omitted} chars] ...\n{txt[-tail:]}"


def pick_effort_tag(reasoning_lens: list[int]) -> str:
    if not reasoning_lens or max(reasoning_lens) == 0:
        return "<|effort_min|>"
    nz = sorted(x for x in reasoning_lens if x > 0)
    med = nz[len(nz) // 2]
    if med < 250:
        return "<|effort_low|>"
    if med < 900:
        return "<|effort_med|>"
    if med < 1800:
        return "<|effort_high|>"
    return "<|effort_max|>"


def compact_system_prompt(raw_sys: str, used_tools: list[str], effort_tag: str) -> str:
    lines: list[str] = []
    skip_section = False
    for line in raw_sys.splitlines():
        st = line.strip()
        if st.startswith("PROJECT PLAN (") or st.startswith("# Memory"):
            skip_section = True
            continue
        if skip_section:
            if st.startswith("HOW TO WORK:") or st.startswith("RULES:") or st.startswith("TOOLS:"):
                skip_section = False
            else:
                continue
        lines.append(line)
        if len("\n".join(lines)) > 1400:
            break

    base = "\n".join(lines).strip()
    if not base:
        base = "You are FlashAgent, a concise and precise coding assistant."
    base = scrub_text(base)

    header = f"{effort_tag}\n{base}" if effort_tag else base
    if used_tools:
        tool_lines = [f"- {tname}: {TOOL_DESCRIPTIONS.get(tname, f'Tool `{tname}`.')}" for tname in sorted(set(used_tools))]
        header += "\n\n<tools>\n" + "\n".join(tool_lines) + "\n</tools>"
    return header


def format_assistant_msg(msg: dict[str, Any]) -> tuple[str, int, bool]:
    reasoning = (msg.get("reasoning") or "").strip()
    has_cyr_reasoning = bool(reasoning and CYRILLIC_RE.search(reasoning))
    if reasoning:
        reasoning = truncate_middle(scrub_text(reasoning), 1800)
        think_prefix = f"<|think|>{reasoning}</|think|>"
    else:
        think_prefix = "<|think|></|think|>"

    parts: list[str] = []
    content = (msg.get("content") or "").strip()
    if content:
        parts.append(truncate_middle(scrub_text(content), 4000))

    for tc in msg.get("tool_calls") or []:
        name = (tc.get("name") or "").strip()
        if not name:
            continue
        args_raw = tc.get("args_json") or "{}"
        try:
            args_obj = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            if isinstance(args_obj, dict):
                args_obj = {k: (scrub_text(v) if isinstance(v, str) else v) for k, v in args_obj.items()}
            payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            payload = json.dumps({"name": name, "arguments": scrub_text(str(args_raw))}, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"<|tool_call|>{payload}</|tool_call|>")

    if not parts:
        return "", 0, has_cyr_reasoning
    return think_prefix + "\n".join(parts), len(reasoning), has_cyr_reasoning


def encode_turn(tok: Tokenizer, role: str, body: str, is_assistant: bool) -> tuple[list[int], list[int]]:
    header = f"<|im_start|>{role}\n"
    tail = f"{body}<|im_end|>\n"
    h_ids = tok.encode(header).ids
    b_ids = tok.encode(tail).ids
    ids = h_ids + b_ids
    lbls = ([65535] * len(h_ids) + b_ids) if is_assistant else ([65535] * (len(h_ids) + len(b_ids)))
    return ids, lbls


def extract_session_examples(
    session_path: str,
    tok: Tokenizer,
    seq_len: int,
    eos_id: int,
    include_all_models: bool = False,
) -> tuple[list[tuple[list[int], list[int], str, bool]], str | None]:
    try:
        data = json.load(open(session_path, "r", encoding="utf-8", errors="ignore"))
    except Exception:
        return [], None
    if not isinstance(data, dict):
        return [], None
    model_name = str(data.get("model") or "unknown")
    low_m = model_name.lower()
    if not include_all_models and any(bad in low_m for bad in EXCLUDE_MODEL_SUBSTRINGS):
        return [], None

    raw_msgs = data.get("messages") or []
    used_tools: list[str] = []
    reasoning_lens: list[int] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict) and tc.get("name"):
                used_tools.append(str(tc["name"]))
        if m.get("role") == "assistant":
            reasoning_lens.append(len(str(m.get("reasoning") or "").strip()))

    effort_tag = pick_effort_tag(reasoning_lens)
    raw_sys = ""
    if raw_msgs and isinstance(raw_msgs[0], dict) and raw_msgs[0].get("role") == "system":
        raw_sys = str(raw_msgs[0].get("content") or "")
    sys_text = compact_system_prompt(raw_sys, used_tools, effort_tag)
    sys_ids, sys_lbls = encode_turn(tok, "system", sys_text, is_assistant=False)

    encoded_turns: list[tuple[list[int], list[int], str, str, bool]] = []
    last_tc_sig = None
    repeat_tc = 0
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        if role == "system":
            continue
        if role == "assistant":
            tc_sig = json.dumps(m.get("tool_calls") or [], sort_keys=True) if m.get("tool_calls") else None
            if tc_sig and tc_sig == last_tc_sig:
                repeat_tc += 1
                if repeat_tc >= 2:
                    continue
            else:
                repeat_tc = 0
                last_tc_sig = tc_sig
            body, _, bad_cyr = format_assistant_msg(m)
            if not body:
                continue
            t_ids, t_lbls = encode_turn(tok, "assistant", body, is_assistant=True)
            encoded_turns.append((t_ids, t_lbls, "assistant", body, bad_cyr))
        elif role == "tool":
            content = truncate_middle(scrub_text(str(m.get("content") or "")), 2200)
            body = f"<|tool_response|>\n{content}\n</|tool_response|>"
            t_ids, t_lbls = encode_turn(tok, "tool", body, is_assistant=False)
            encoded_turns.append((t_ids, t_lbls, "tool", body, False))
        else:
            content = truncate_middle(scrub_text(str(m.get("content") or "")), 3000)
            if not content:
                continue
            t_ids, t_lbls = encode_turn(tok, "user", content, is_assistant=False)
            encoded_turns.append((t_ids, t_lbls, "user", content, False))

    if not encoded_turns:
        return [], None

    has_tools = bool(used_tools)
    examples: list[tuple[list[int], list[int], str, bool]] = []
    budget = seq_len - 1
    cur_ids = list(sys_ids)
    cur_lbls = list(sys_lbls)
    last_user_turn: tuple[list[int], list[int]] | None = None
    has_asst = False
    win_has_cyr = False
    preview_turns: list[str] = [f"[system]\n{sys_text[:320]}..."]

    for t_ids, t_lbls, role, body, bad_cyr in encoded_turns:
        if len(sys_ids) + len(t_ids) >= budget:
            if role == "assistant":
                continue
            keep = max(128, budget - len(cur_ids))
            t_ids = t_ids[:keep]
            t_lbls = t_lbls[:keep]

        if len(cur_ids) + len(t_ids) > budget:
            if has_asst and not win_has_cyr:
                cur_ids.append(eos_id)
                cur_lbls.append(eos_id)
                examples.append((cur_ids, cur_lbls, model_name, has_tools))
            cur_ids = list(sys_ids)
            cur_lbls = list(sys_lbls)
            if last_user_turn is not None and role != "user" and len(cur_ids) + len(last_user_turn[0]) + len(t_ids) <= budget:
                cur_ids.extend(last_user_turn[0])
                cur_lbls.extend(last_user_turn[1])
            has_asst = False
            win_has_cyr = False

        cur_ids.extend(t_ids)
        cur_lbls.extend(t_lbls)
        if bad_cyr:
            win_has_cyr = True
        if role == "user":
            last_user_turn = (t_ids, t_lbls)
        elif role == "assistant":
            has_asst = True
        if len(preview_turns) < 6:
            preview_turns.append(f"[{role}]\n{body[:350]}")

    if has_asst and not win_has_cyr and len(cur_ids) > len(sys_ids):
        cur_ids.append(eos_id)
        cur_lbls.append(eos_id)
        examples.append((cur_ids, cur_lbls, model_name, has_tools))

    return examples, "\n\n".join(preview_turns)


def pack_sequences(
    examples: list[tuple[list[int], list[int], str, bool]],
    seq_len: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows_ids: list[list[int]] = []
    rows_lbls: list[list[int]] = []
    rows_segs: list[list[int]] = []

    cur_ids: list[int] = []
    cur_lbls: list[int] = []
    cur_segs: list[int] = []
    seg_counter = 1

    for ids, lbls, _, _ in examples:
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            lbls = lbls[:seq_len]
        if len(cur_ids) + len(ids) > seq_len:
            pad_n = seq_len - len(cur_ids)
            rows_ids.append(cur_ids + [pad_id] * pad_n)
            rows_lbls.append(cur_lbls + [65535] * pad_n)
            rows_segs.append(cur_segs + [0] * pad_n)
            cur_ids, cur_lbls, cur_segs = [], [], []
            seg_counter = 1
        cur_ids.extend(ids)
        cur_lbls.extend(lbls)
        cur_segs.extend([seg_counter] * len(ids))
        seg_counter += 1

    if cur_ids:
        pad_n = seq_len - len(cur_ids)
        rows_ids.append(cur_ids + [pad_id] * pad_n)
        rows_lbls.append(cur_lbls + [65535] * pad_n)
        rows_segs.append(cur_segs + [0] * pad_n)

    return (
        np.asarray(rows_ids, dtype=np.uint16),
        np.asarray(rows_lbls, dtype=np.uint16),
        np.asarray(rows_segs, dtype=np.uint16),
    )


def _format_hermes_tool_body(text: str) -> str:
    # Convert Hermes <tool_call>\n{...}\n</tool_call> -> <|tool_call|>{...}</|tool_call|>
    def _tc_repl(m: re.Match[str]) -> str:
        inner = scrub_text(m.group(1).strip())
        return f"<|tool_call|>{inner}</|tool_call|>"

    out = re.sub(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", _tc_repl, text).strip()
    return f"<|think|></|think|>{out}"


def _format_hermes_tool_resp(text: str) -> str:
    def _tr_repl(m: re.Match[str]) -> str:
        inner = truncate_middle(scrub_text(m.group(1).strip()), 1800)
        return f"<|tool_response|>\n{inner}\n</|tool_response|>"

    if "<tool_response>" in text:
        return re.sub(r"<tool_response>\s*([\s\S]*?)\s*</tool_response>", _tr_repl, text).strip()
    return f"<|tool_response|>\n{truncate_middle(scrub_text(text), 1800)}\n</|tool_response|>"


def collect_hf_examples(
    tok: Tokenizer,
    seq_len: int,
    eos_id: int,
    n_hermes: int,
    n_stratos: int,
    n_gsm8k: int,
    n_code: int,
) -> tuple[list[tuple[list[int], list[int], str, bool]], dict[str, int]]:
    from datasets import load_dataset

    out: list[tuple[list[int], list[int], str, bool]] = []
    counts: dict[str, int] = {}

    def add_conv(conv: list[tuple[str, str, bool]], source: str, has_tools: bool) -> bool:
        c_ids: list[int] = []
        c_lbls: list[int] = []
        for role, body, is_asst in conv:
            t_ids, t_lbls = encode_turn(tok, role, body, is_assistant=is_asst)
            c_ids.extend(t_ids)
            c_lbls.extend(t_lbls)
        c_ids.append(eos_id)
        c_lbls.append(eos_id)
        if len(c_ids) < 24 or len(c_ids) > seq_len:
            return False
        if all(l == 65535 for l in c_lbls[:-1]):
            return False
        out.append((c_ids, c_lbls, source, has_tools))
        counts[source] = counts.get(source, 0) + 1
        return True

    # 1. Hermes Function Calling (single-turn + multi-turn)
    if n_hermes > 0:
        per_cfg = max(1, n_hermes // 2)
        for cfg_name in ("func_calling", "func_calling_singleturn"):
            try:
                ds = load_dataset("NousResearch/hermes-function-calling-v1", name=cfg_name, split="train", streaming=True)
                got = 0
                for row in ds:
                    convs = row.get("conversations") or []
                    if not convs:
                        continue
                    turns: list[tuple[str, str, bool]] = []
                    bad = False
                    for m in convs:
                        frm = str(m.get("from") or "").lower()
                        val = str(m.get("value") or "").strip()
                        if not val:
                            continue
                        if frm == "system":
                            # Extract <tools> block cleanly and prepend <|effort_min|>
                            tm = re.search(r"<tools>[\s\S]*?</tools>", val)
                            tools_xml = tm.group(0) if tm else (f"<tools>\n{row.get('tools')}\n</tools>" if row.get("tools") else "")
                            sys_body = f"<|effort_min|>\nYou are a helpful assistant with access to functions. Use <|tool_call|> to call tools.\n\n{tools_xml}".strip()
                            turns.append(("system", sys_body, False))
                        elif frm in ("human", "user"):
                            turns.append(("user", truncate_middle(val, 2400), False))
                        elif frm in ("gpt", "assistant", "model"):
                            if CYRILLIC_RE.search(val):
                                bad = True
                                break
                            turns.append(("assistant", _format_hermes_tool_body(val), True))
                        elif frm == "tool":
                            turns.append(("tool", _format_hermes_tool_resp(val), False))
                    if not bad and turns and add_conv(turns, f"hf:hermes_{cfg_name}", True):
                        got += 1
                        if got >= per_cfg:
                            break
            except Exception as e:
                print(f"[HF] warn hermes ({cfg_name}): {e}")

    # 2. Bespoke-Stratos-17k -> calibrated English <|effort_low/med/high/max|> reasoning
    if n_stratos > 0:
        try:
            ds = load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True)
            thought_re = re.compile(r"<\|begin_of_thought\|>([\s\S]*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>([\s\S]*?)<\|end_of_solution\|>")
            got = 0
            for row in ds:
                convs = row.get("conversations") or []
                if len(convs) < 2:
                    continue
                u_txt = str(convs[0].get("value") or "").strip()
                a_txt = str(convs[-1].get("value") or "").strip()
                m = thought_re.search(a_txt)
                if not m or not u_txt:
                    continue
                th = m.group(1).strip()
                sol = m.group(2).strip()
                if not th or not sol or len(th) > 4500 or CYRILLIC_RE.search(th):
                    continue
                eff = pick_effort_tag([len(th)])
                if add_conv(
                    [("system", eff, False), ("user", truncate_middle(u_txt, 1500), False), ("assistant", f"<|think|>{th}</|think|>{sol}", True)],
                    f"hf:stratos_{eff}",
                    False,
                ):
                    got += 1
                    if got >= n_stratos:
                        break
        except Exception as e:
            print(f"[HF] warn stratos: {e}")

    # 3. GSM8K -> dual effort contrast (<|effort_min|> direct vs <|effort_low/med|> CoT on exact same math distribution)
    if n_gsm8k > 0:
        try:
            ds = load_dataset("openai/gsm8k", name="main", split="train", streaming=True)
            got = 0
            for idx, row in enumerate(ds):
                q = str(row.get("question") or "").strip()
                a = str(row.get("answer") or "").strip()
                if not q or "####" not in a:
                    continue
                cot, final = a.rsplit("####", 1)
                cot = re.sub(r"<<[^>]*(>>)?", "", cot).strip()
                final = final.strip()
                if not cot or not final:
                    continue
                if idx % 3 == 0:
                    conv = [("system", "<|effort_min|>", False), ("user", q, False), ("assistant", f"<|think|></|think|>{final}", True)]
                    src = "hf:gsm8k_min"
                else:
                    eff = "<|effort_low|>" if len(cot) < 250 else "<|effort_med|>"
                    conv = [("system", eff, False), ("user", q, False), ("assistant", f"<|think|>{cot}</|think|>Answer: {final}", True)]
                    src = f"hf:gsm8k_{eff}"
                if add_conv(conv, src, False):
                    got += 1
                    if got >= n_gsm8k:
                        break
        except Exception as e:
            print(f"[HF] warn gsm8k: {e}")

    # 4. Magicoder + SmolTalk code/chat -> <|effort_min|> (<|think|></|think|> + solution)
    if n_code > 0:
        n_mag = n_code // 2
        n_smol = n_code - n_mag
        try:
            ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
            got = 0
            for row in ds:
                prob = str(row.get("problem") or "").strip()
                sol = str(row.get("solution") or "").strip()
                if not prob or not sol:
                    continue
                if add_conv(
                    [("system", "<|effort_min|>", False), ("user", truncate_middle(prob, 1800), False), ("assistant", f"<|think|></|think|>{truncate_middle(sol, 3500)}", True)],
                    "hf:magicoder",
                    False,
                ):
                    got += 1
                    if got >= n_mag:
                        break
        except Exception as e:
            print(f"[HF] warn magicoder: {e}")
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", name="all", split="train", streaming=True)
            got = 0
            for row in ds:
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                turns = [("system", "<|effort_min|>", False)]
                has_a = False
                for m in msgs:
                    r = str(m.get("role") or "user").lower()
                    c = str(m.get("content") or "").strip()
                    if not c or r == "system":
                        continue
                    if r == "assistant":
                        has_a = True
                        turns.append(("assistant", f"<|think|></|think|>{truncate_middle(c, 3000)}", True))
                    else:
                        turns.append(("user", truncate_middle(c, 1800), False))
                if has_a and add_conv(turns, "hf:smoltalk", False):
                    got += 1
                    if got >= n_smol:
                        break
        except Exception as e:
            print(f"[HF] warn smoltalk: {e}")

    return out, counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare FlashLM agentic + effort + code SFT shards")
    ap.add_argument("--sessions-dir", type=Path, default=Path.home() / ".flashagent" / "sessions")
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/flashlm_local/tokenizer_64k.json"))
    ap.add_argument("--out", type=Path, default=Path("/var/tmp/flashlm_local/agentic_sft_2048.npz"))
    ap.add_argument("--preview", type=Path, default=Path("/var/tmp/flashlm_local/agentic_sft_preview.txt"))
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--include-all-models", action="store_true")
    ap.add_argument("--anchor-repeats", type=int, default=16, help="Repeats of native effort-regulator anchor convos")
    ap.add_argument("--hf-hermes", type=int, default=2000, help="HF NousResearch/hermes-function-calling-v1 dialogues")
    ap.add_argument("--hf-stratos", type=int, default=1200, help="HF bespokelabs/Bespoke-Stratos-17k reasoning dialogues")
    ap.add_argument("--hf-gsm8k", type=int, default=1500, help="HF openai/gsm8k effort-contrast math examples")
    ap.add_argument("--hf-code", type=int, default=1500, help="HF Magicoder + SmolTalk code/chat examples")
    ap.add_argument("--extract-base", action="store_true", help="Also extract weights-only bf16 base (~2.8GB)")
    ap.add_argument("--ckpt", type=Path, default=Path("/var/tmp/flashlm_local/sft_1b5_step20999.pt"))
    ap.add_argument("--base-out", type=Path, default=Path("/var/tmp/flashlm_local/base_1b5_bf16.pt"))
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    eos_id = tok.token_to_id("<|endoftext|>")
    pad_id = tok.token_to_id("<|pad|>")
    assert eos_id is not None and pad_id is not None

    files = sorted(glob.glob(str(args.sessions_dir / "*.json")))
    all_examples: list[tuple[list[int], list[int], str, bool]] = []
    previews: list[str] = []
    tool_sessions = 0
    chat_sessions = 0
    model_counts: dict[str, int] = {}

    for f in files:
        exs, prev = extract_session_examples(f, tok, args.seq_len, eos_id, args.include_all_models)
        if not exs:
            continue
        if exs[0][3]:
            tool_sessions += 1
        else:
            chat_sessions += 1
        all_examples.extend(exs)
        mname = exs[0][2]
        model_counts[mname] = model_counts.get(mname, 0) + len(exs)
        if prev and exs[0][3] and len(previews) < 4:
            previews.append(f"=== {os.path.basename(f)} ({mname}, {len(exs)} windows) ===\n{prev}")

    if args.hf_hermes or args.hf_stratos or args.hf_gsm8k or args.hf_code:
        print("Streaming external HF datasets (tool-use, effort reasoning, math, code)...")
        hf_exs, hf_counts = collect_hf_examples(
            tok, args.seq_len, eos_id, args.hf_hermes, args.hf_stratos, args.hf_gsm8k, args.hf_code
        )
        all_examples.extend(hf_exs)
        for k, v in hf_counts.items():
            model_counts[k] = model_counts.get(k, 0) + v

    for _ in range(args.anchor_repeats):
        for conv in EFFORT_ANCHOR_CONVOS:
            c_ids: list[int] = []
            c_lbls: list[int] = []
            for m in conv:
                t_ids, t_lbls = encode_turn(tok, m["role"], m["content"], is_assistant=(m["role"] == "assistant"))
                c_ids.extend(t_ids)
                c_lbls.extend(t_lbls)
            c_ids.append(eos_id)
            c_lbls.append(eos_id)
            all_examples.append((c_ids, c_lbls, "effort_anchor", False))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(all_examples))
    shuffled = [all_examples[i] for i in perm]

    tokens_arr, labels_arr, segs_arr = pack_sequences(shuffled, args.seq_len, pad_id)
    n_rows = tokens_arr.shape[0]
    n_val = max(4, min(64, n_rows // 20))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        train_tokens=tokens_arr[:-n_val],
        train_labels=labels_arr[:-n_val],
        train_segs=segs_arr[:-n_val],
        val_tokens=tokens_arr[-n_val:],
        val_labels=labels_arr[-n_val:],
        val_segs=segs_arr[-n_val:],
    )
    args.preview.write_text(("\n" + "=" * 60 + "\n\n").join(previews), encoding="utf-8")

    tot_tok = int((tokens_arr != pad_id).sum())
    asst_tok = int((labels_arr != 65535).sum())
    print(f"Sessions used: tool={tool_sessions}, chat={chat_sessions} (of {len(files)}) | Windows={len(all_examples)} | Packed rows (seq={args.seq_len})={n_rows} (train={n_rows - n_val}, val={n_val})")
    print(f"Non-pad tokens: {tot_tok:,} | Assistant supervised tokens: {asst_tok:,} ({100.0 * asst_tok / max(tot_tok, 1):.1f}%)")
    print(f"Saved packed dataset: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    print("Source distribution by window/example count:")
    for m, c in sorted(model_counts.items(), key=lambda x: -x[1])[:25]:
        print(f"  {m:48s}: {c}")

    if args.extract_base:
        import torch

        print(f"Extracting weights-only base checkpoint from {args.ckpt} -> {args.base_out} ...")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
        clean_sd = {k: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in sd.items()}
        torch.save({"cfg_name": ckpt.get("cfg_name", "v2_1b5"), "step": ckpt.get("step", 0), "model": clean_sd}, args.base_out)
        print(f"Wrote {args.base_out} ({args.base_out.stat().st_size / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
