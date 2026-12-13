import argparse, json, random, re, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import parse

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
ap.add_argument("--n", type=int, default=40, help="messages per entry per round")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--off", type=int, default=60, help="off-topic messages per category per round (0: none)")
ap.add_argument("--topics", nargs="*", help="generate only for entries of these topics (default: all)")
ap.add_argument("--out", default="gen72.jsonl", help="output file in out/")
ap.add_argument("--reroute", nargs="*", default=[], help="existing {entry, q} files to route again against the "
                "current answers; rows whose route still matches go to out/<--out stem>_rerouted.jsonl")
args = ap.parse_args()
random.seed(0)

entries = []
for f in sorted((HERE / "qa").glob("*.txt")):
    entries += parse(f)
OFF_ANSWER = next(e["answer"] for e in entries if e["topic"] == "off_topic")
hidden = set()
TESTS = (("held-out", "qa_eval.jsonl"), ("fresh", "qa_fresh.jsonl"), ("chat", "qa_chat.jsonl"),
         ("fresh2", "qa_fresh2.jsonl"), ("new", "qa_new.jsonl"))
for _, n in TESTS:
    if (HERE / "out" / n).exists():
        hidden |= {json.loads(l)["q"] for l in (HERE / "out" / n).read_text().splitlines()}
answers = sorted({e["answer"] for e in entries})
aidx = {a: i for i, a in enumerate(answers)}

llm = LLM(model=args.model, max_model_len=24576, gpu_memory_utilization=0.92, enable_prefix_caching=True)
STYLES = ("Mix these styles: a few short formal questions; casual lowercase messages without punctuation; chat-style "
          "messages with abbreviations like u, r, ur, pls, thx, wat, y, shud, gonna; 2-4 word keyword searches like a "
          "search box; a few with small spelling mistakes; some from non-native English speakers; some starting with a "
          "greeting like hi, hey or yo; and a few longer messages that first describe the user's situation.")

def gen_prompt(e):
    ex = "\n".join([q for q in e["questions"] if q not in hidden][:4])
    return (f"You write test data for a small assistant that answers questions about crypto and blockchains.\n"
            f"These user messages all mean the same thing:\n{ex}\n\nThey all get this answer:\n\"{e['answer']}\"\n\n"
            f"Write {args.n} NEW, different messages a real user might type that this exact answer answers well. "
            f"Every message must ask what the answer answers, not something else. {STYLES}\n"
            f"Output only the messages, one per line, no numbering, no quotes.")

CATS = ["geography", "history", "science", "math homework", "sports", "movies and TV", "music", "cooking and food",
        "health and fitness", "programming (not blockchain)", "travel", "animals and pets", "relationships and advice",
        "philosophy", "jokes and small talk", "school and exams", "weather and time", "celebrities", "phones and gadgets",
        "cars", "books and art", "shopping", "jobs and careers", "video games", "fashion", "language learning",
        "space and astronomy", "politics and news", "home and garden", "random nonsense and keyboard mashing"]

def off_prompt(cat):
    return (f"Write {args.off} different messages a person might send to a chatbot about {cat}. Nothing about crypto, "
            f"blockchain, coins, tokens, wallets, trading or finance. {STYLES}\n"
            f"Output only the messages, one per line, no numbering, no quotes.")

def clean(line):
    line = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", line).strip().strip('"').strip()
    return line if 2 <= len(line) <= 220 and not line.lower().startswith(("here are", "sure", "note:")) else None

jobs = [(i, gen_prompt(e)) for i, e in enumerate(entries)
        if e["answer"] != OFF_ANSWER and (not args.topics or e["topic"] in args.topics)]
off_entry = next(i for i, e in enumerate(entries) if e["answer"] == OFF_ANSWER)
if args.off:
    jobs += [(off_entry, off_prompt(c)) for c in CATS]
gen, seen, t0 = [], set(), time.time()
for r in range(args.rounds):
    sp = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=2000, seed=r)
    outs = llm.chat([[{"role": "user", "content": p}] for _, p in jobs], sp, use_tqdm=False)
    for (i, _), o in zip(jobs, outs):
        for line in o.outputs[0].text.splitlines():
            q = clean(line)
            if q and q not in hidden and (i, q.lower()) not in seen:
                seen.add((i, q.lower()))
                gen.append({"entry": i, "q": q})
    print(f"round {r}: {len(gen)} messages, {time.time() - t0:.0f}s", flush=True)

ROUTER = ("You route user messages to the best answer of a small FAQ assistant about crypto and blockchains.\n"
          "Answers:\n" + "\n".join(f"{k}. {a}" for k, a in enumerate(answers)) +
          "\n\nReply with only the number of the single answer that best answers the user's message, "
          "or NONE if no answer fits.")

def route(msgs):
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    outs = llm.chat([[{"role": "system", "content": ROUTER}, {"role": "user", "content": m}] for m in msgs], sp,
                    use_tqdm=False)
    res = []
    for o in outs:
        m = re.search(r"\d+", o.outputs[0].text)
        res.append(int(m.group(0)) if m and int(m.group(0)) < len(answers) else -1)
    return res

r = route([g["q"] for g in gen])
for g, k in zip(gen, r):
    g["route"] = k
    want = aidx[entries[g["entry"]]["answer"]]
    g["ok"] = k == want or (k == -1 and entries[g["entry"]]["answer"] == OFF_ANSWER)
(HERE / "out" / args.out).write_text("".join(json.dumps(g) + "\n" for g in gen))
print(f"routed {len(gen)}: kept {sum(g['ok'] for g in gen)}, {time.time() - t0:.0f}s", flush=True)

if args.reroute:
    old = [json.loads(l) for f in args.reroute for l in Path(f).read_text().splitlines()]
    old = [{"entry": x["entry"], "q": x["q"]} for x in old if x["q"] not in hidden]
    k = route([x["q"] for x in old])
    keep = [x for x, kk in zip(old, k)
            if kk == aidx[entries[x["entry"]]["answer"]] or (kk == -1 and entries[x["entry"]]["answer"] == OFF_ANSWER)]
    (HERE / "out" / (Path(args.out).stem + "_rerouted.jsonl")).write_text("".join(json.dumps(x) + "\n" for x in keep))
    print(f"rerouted {len(old)} old rows: kept {len(keep)}, {time.time() - t0:.0f}s", flush=True)

ref = {}
for name, n in TESTS:
    if not (HERE / "out" / n).exists():
        continue
    rows = [json.loads(l) for l in (HERE / "out" / n).read_text().splitlines()]
    k = route([x["q"] for x in rows])
    ref[name] = sum(kk == aidx[x["a"]] for kk, x in zip(k, rows)) / len(rows)
(HERE / "out" / (Path(args.out).stem + "_route_tests.json")).write_text(json.dumps(ref))
print("72B routing accuracy on the test sets:", {k: f"{v*100:.1f}%" for k, v in ref.items()}, flush=True)
