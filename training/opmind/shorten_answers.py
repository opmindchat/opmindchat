import json, sys
from pathlib import Path
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import parse

entries = [e for f in sorted((HERE / "qa").glob("*.txt")) for e in parse(f)]
first_q = {}
for e in entries:
    first_q.setdefault(e["answer"], e["questions"][0])
long = sorted(a for a in first_q if len(a.split()) > 15)
SYSTEM = ("You shorten the answers of OpMind, a small assistant for crypto and blockchain questions that runs inside "
          "smart contracts on BNB Smart Chain. Rewrite the answer in at most 15 words, usually one sentence. Keep its "
          "main fact and its meaning exactly and never add facts. Keep the first person when the answer speaks about "
          "OpMind, and keep refusals and warnings as refusals and warnings. Plain English, no markdown, no quotes. "
          "Output only the shortened answer.")
llm = LLM(model="Qwen/Qwen2.5-72B-Instruct-AWQ", max_model_len=2048, gpu_memory_utilization=0.9)
outs = llm.chat([[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Question: {first_q[a]}\nAnswer to shorten: {a}"}] for a in long],
                SamplingParams(temperature=0.0, max_tokens=60), use_tqdm=False)
short = {a: a for a in first_q}
over = 0
for a, o in zip(long, outs):
    s = " ".join(o.outputs[0].text.split()).strip().strip('"')
    if not s or len(s.split()) > 18 or not s.isascii():
        over += 1
        continue
    short[a] = s
(HERE / "out" / "short_answers.json").write_text(json.dumps(short, indent=1))
print(f"{len(first_q)} answers, {len(long)} longer than 15 words, {len(long) - over} shortened, {over} kept as they were")
for a in long[:12]:
    print(f"- {a}\n  -> {short[a]}")
