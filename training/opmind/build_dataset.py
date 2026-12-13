import argparse, difflib, json, random, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUNK = re.compile(r"^\W*note\b|\bquestions? \d+|\blines? \d+|\bthese (messages|questions|responses)\b|"
                  r"\bthe (above|provided) (messages|questions|responses)\b|\bas per the request\b|"
                  r"\bvary in (length|structure)|\bintentionally (left|contain)", re.I)
OUT = HERE / "out"
random.seed(7)

def parse(path):
    topic, entries, qs = path.stem, [], None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith("# topic:"):
            topic = line.split(":", 1)[1].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("Q:"):
            qs = [q.strip() for q in line[2:].split(" | ") if q.strip()]
        elif line.startswith("A:"):
            assert qs, f"answer without question in {path}"
            entries.append({"topic": topic, "questions": qs, "answer": line[2:].strip()})
            qs = None
    return entries

PREFIXES = ["", "", "", "Can you tell me ", "Please explain: ", "Hey, ", "I want to know: ", "Quick question: ",
            "OpMind, ", "Tell me: ", "Do you know "]

def rewrites(q):
    base = q.rstrip(" ?.!")
    forms = {q, base, base.lower(), base.lower() + "?", base + "?"}
    for p in random.sample(PREFIXES, 3):
        if not p:
            continue
        s = base[0].lower() + base[1:] if base[:1].isupper() and not re.match(r"^(BNB|BSC|BEP|EVM|DeFi|NFT|ETH|I )", base) else base
        forms.add(p + s + "?")
    return sorted(forms)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--train-file", default="qa_train.jsonl", help="name of the training file in out/")
    args = ap.parse_args()
    entries = []
    for f in sorted((HERE / "qa").glob("*.txt")):
        entries += parse(f)
    train, evals = [], []
    for i, e in enumerate(entries):
        qs = list(e["questions"])
        held = None
        if len(qs) >= 4:
            held = qs.pop(random.randrange(1, len(qs)))
            evals.append({"entry": i, "q": held, "a": e["answer"], "topic": e["topic"]})
        e["eval"] = held
        for q in qs:
            for r in rewrites(q):
                train.append({"entry": i, "q": r, "a": e["answer"]})
    norm = lambda q: " ".join(re.sub(r"[^a-z0-9 ]", " ", q.lower()).split())
    canon = {e["questions"][0]: i for i, e in enumerate(entries)}
    written = {norm(q) for e in entries for q in e["questions"]}
    def test_file(name):
        rows, dup = [], 0
        for line in (HERE / name).read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            q, key = [x.strip() for x in line.split("||")]
            if norm(q) in written:
                dup += 1
                continue
            i = canon[key]
            rows.append({"entry": i, "q": q, "a": entries[i]["answer"], "topic": entries[i]["topic"]})
        return rows, dup
    fresh, dup = test_file("test_fresh.txt")
    chat, dup_chat = test_file("test_chat.txt")
    fresh2 = test_file("test_fresh2.txt")[0] if (HERE / "test_fresh2.txt").exists() else []
    new = [r for f in sorted(HERE.glob("test_new_*.txt")) for r in test_file(f.name)[0]]
    tests = [norm(t["q"]) for t in evals + fresh + chat + fresh2 + new]
    dropped = junk = 0
    for path in args.extra:
        for line in Path(path).read_text().splitlines():
            x = json.loads(line)
            if JUNK.search(x["q"]):
                junk += 1
                continue
            n = norm(x["q"])
            if any(n == t or difflib.SequenceMatcher(None, n, t).ratio() >= 0.9 for t in tests):
                dropped += 1
                continue
            train.append({"entry": x["entry"], "q": x["q"], "a": entries[x["entry"]]["answer"]})
    print(f"fresh test: {len(fresh)} questions ({dup} skipped, already written in qa/); chat test: {len(chat)} "
          f"({dup_chat} skipped); "
          f"paraphrases dropped as near-copies of test questions: {dropped}; junk lines dropped: {junk}; "
          f"fresh2 test: {len(fresh2)}; new-topic test: {len(new)}")
    seen, dedup = set(), []
    for t in train:
        k = (t["entry"], t["q"])
        if k not in seen:
            seen.add(k); dedup.append(t)
    OUT.mkdir(exist_ok=True)
    random.shuffle(dedup)
    (OUT / args.train_file).write_text("".join(json.dumps(t) + "\n" for t in dedup))
    (OUT / "qa_eval.jsonl").write_text("".join(json.dumps(t) + "\n" for t in evals))
    (OUT / "qa_fresh.jsonl").write_text("".join(json.dumps(t) + "\n" for t in fresh))
    (OUT / "qa_chat.jsonl").write_text("".join(json.dumps(t) + "\n" for t in chat))
    if new:
        (OUT / "qa_new.jsonl").write_text("".join(json.dumps(t) + "\n" for t in new))
    if fresh2:
        (OUT / "qa_fresh2.jsonl").write_text("".join(json.dumps(t) + "\n" for t in fresh2))
    (OUT / "qa_entries.json").write_text(json.dumps(entries, indent=1))
    topics = {}
    for e in entries:
        topics[e["topic"]] = topics.get(e["topic"], 0) + 1
    nq = sum(len(e["questions"]) for e in entries)
    print(f"{len(entries)} entries, {nq} written questions, {len(dedup)} training pairs, {len(evals)} held-out eval questions")
    print("per topic:", topics)

if __name__ == "__main__":
    main()
