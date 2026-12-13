import json, re, sys
from collections import defaultdict
from pathlib import Path
from vllm import LLM, SamplingParams

runs = [Path(r).expanduser() for r in sys.argv[1:]]
llm = LLM(model="Qwen/Qwen2.5-72B-Instruct-AWQ", max_model_len=4096, gpu_memory_utilization=0.92)
PROMPT = ("You grade a small crypto assistant. Question: \"{q}\"\nReference answer (verified): \"{ref}\"\n"
          "Assistant's answer: \"{got}\"\n\nIs the assistant's answer a correct, sensible answer to the question? "
          "It may use different words or details than the reference, as long as everything it says is true and it "
          "answers what was asked. Reply with one word: CORRECT, PARTIAL (relevant but incomplete, vague or slightly "
          "off) or WRONG (false, off-topic, nonsensical or answering something else).")
for run in runs:
    rows = [json.loads(l) for l in (run / "test_answers.jsonl").read_text().splitlines()]
    todo = [r for r in rows if not r["ref"].startswith("Sorry, I only know about")]
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(**r)}] for r in todo],
                    SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    for r, o in zip(todo, outs):
        m = re.search(r"CORRECT|PARTIAL|WRONG", o.outputs[0].text.upper())
        r["verdict"] = m.group(0) if m else "WRONG"
    for r in rows:
        if r["ref"].startswith("Sorry, I only know about"):
            r["verdict"] = "CORRECT" if r["got"].startswith("Sorry, I only know about") else "WRONG"
    (run / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[r["set"]][r["verdict"]] += 1
        by["all"][r["verdict"]] += 1
    print(f"== {run.name}")
    for s, c in by.items():
        n = sum(c.values())
        print(f"  {s:7s} n={n:4d}  correct {100*c['CORRECT']/n:5.1f}%  partial {100*c['PARTIAL']/n:5.1f}%  "
              f"wrong {100*c['WRONG']/n:5.1f}%", flush=True)
