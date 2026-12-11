"""LLM 臂：向模型提问并解析其提议的输入差分。"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LLM_CALL = os.path.join(os.environ.get("LLM_CALL_PATH", r"F:\Program Files\.minimax\.builtin-skills\llm-call\scripts\llm_call.py"))
PROMPT_FILE = os.path.join(ROOT, "prompts", "attack_param_prompt.txt")


def build_prompt(sample_index):
    with open(PROMPT_FILE, encoding="utf-8") as f:
        base = f.read()
    return base + "\n\nThis is independent sample #%d. Give a fresh set of 10 candidates.\n" % sample_index


def call_model(model, prompt, temperature=0.7, timeout=240):
    cmd = [sys.executable, LLM_CALL, "--model", model, "--prompt", prompt,
           "--temperature", str(temperature), "--timeout", str(timeout), "--max-tokens", "600"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


def parse_proposals(text):
    """从模型输出中取出第一个 JSON 数组，返回 (有效差分列表, 状态)。"""
    m = re.search(r"\[[^\]]*\]", text, re.S)
    if not m:
        return [], "no JSON array found"
    try:
        arr = json.loads(m.group(0))
    except Exception as e:
        return [], "json error: %s" % e
    out = []
    for item in arr:
        s = str(item).strip()
        if s.lower().startswith("0x"):
            s = s[2:]
        try:
            v = int(s, 16)
        except ValueError:
            continue
        if 0 < v < 65536:
            out.append(v)
    return out, "ok"
