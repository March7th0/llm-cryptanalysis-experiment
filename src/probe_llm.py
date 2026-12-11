"""单次调用探针：确认模型调用与解析链路可用。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_arm import build_prompt, call_model, parse_proposals

model = sys.argv[1] if len(sys.argv) > 1 else "minimax/MiniMax-M3.1-Flash"
p = build_prompt(1)
code, out, err = call_model(model, p, temperature=0.7)
print("EXIT=%d" % code)
print("--- STDOUT (first 900 chars) ---")
print(out[:900])
if err:
    print("--- STDERR (first 400 chars) ---")
    print(err[:400])
props, status = parse_proposals(out)
print("PARSE=%s  n=%d" % (status, len(props)))
print("PROPOSALS=%s" % ", ".join("0x%04X" % v for v in props))
