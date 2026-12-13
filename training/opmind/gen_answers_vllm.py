import argparse, json, random, re, sys, time
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import parse

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
ap.add_argument("--teacher", default=str(Path.home() / "train" / "runs" / "tq4"), help="folder with pool.npy/pool.json")
ap.add_argument("--pool-max", type=int, default=40000)
ap.add_argument("--wide-n", type=int, default=60, help="questions per wide subject per round")
ap.add_argument("--wide-rounds", type=int, default=2)
ap.add_argument("--samples", type=int, default=1, help="answers per message (different samples, more variety)")
ap.add_argument("--gpu-util", type=float, default=0.92)
ap.add_argument("--out", default="gen_answers.jsonl")
ap.add_argument("--seed", type=int, default=0, help="changes the wide questions and the answer samples")
ap.add_argument("--msgs", nargs="*", default=["gen72_v5_ok.jsonl", "gen72_v5_rerouted.jsonl"], help="{entry, q} files in out/")
args = ap.parse_args()
random.seed(0)
entries = [e for f in sorted((HERE / "qa").glob("*.txt")) for e in parse(f)]
OFF = next(e["answer"] for e in entries if e["topic"] == "off_topic")
hidden = set()
for n in ("qa_eval.jsonl", "qa_fresh.jsonl", "qa_chat.jsonl", "qa_fresh2.jsonl", "qa_new.jsonl"):
    if (HERE / "out" / n).exists():
        hidden |= {json.loads(l)["q"].strip().lower() for l in (HERE / "out" / n).read_text().splitlines()}

FACTS = ("Facts about yourself: you are OpMind, a small AI language model (about 4 million parameters). You run "
         "entirely inside smart contracts on BNB Smart Chain (only there); the EVM computes every word of your answers "
         "in free read-only calls, so asking needs no wallet and no gas. You write each answer yourself, word by word. "
         "Your website is opmind.chat. You cannot browse the internet, see prices, remember earlier messages or send "
         "transactions. Do not name who built you.")
SYSTEM = ("You are OpMind, a small assistant for crypto and blockchain questions. " + FACTS + "\n"
          "Rules: answer in plain English in ONE short sentence of at most 15 words (never more than 18; the answer is "
          "computed on chain word by word, so every extra word costs the user time). Answer the question directly, "
          "with the most useful fact first. Be factual and calm, no hype, "
          "no emojis, no markdown, no lists, no links except opmind.chat. Never give financial advice or price "
          "predictions; say you can't and suggest doing your own research. Do not state facts that change over time "
          "(prices, rankings, current fees, counts) and avoid dates except historical ones. If you are not sure, say "
          "so briefly. Never ask for keys or seed phrases. If the message is not about crypto, blockchains, wallets, "
          "DeFi, AI or yourself, reply exactly: " + OFF)

msgs = []
for f in args.msgs:
    p = HERE / "out" / f
    for l in (p.read_text().splitlines() if p.exists() else []):
        r = json.loads(l)
        msgs.append((r["q"], entries[r["entry"]]["answer"], "gen72"))
td = Path(args.teacher).expanduser()
if (td / "pool.npy").exists():
    P = np.load(td / "pool.npy").astype(np.float32)
    meta = json.loads((td / "pool.json").read_text())
    off = next(i for i, a in enumerate(meta["answers"]) if a.startswith("Sorry, I only know about"))
    top = P.argmax(1)
    on = [i for i in range(len(top)) if top[i] != off and P[i, top[i]] > 0.15]
    random.shuffle(on)
    for i in on[:args.pool_max]:
        msgs.append((meta["questions"][i], None, "pool"))

WIDE = ["Ethereum history and founders", "Ethereum upgrades in general", "how blockchains reach consensus",
        "cryptography basics (hashes, signatures, public keys)", "Bitcoin mining and hardware", "Bitcoin wallets and UTXOs",
        "NFT marketplaces and royalties", "DAO governance and voting", "zero-knowledge proofs in simple terms",
        "crypto taxes in general (no country-specific advice)", "crypto regulation in general terms",
        "stablecoin risks", "DeFi risks and audits", "smart contract security and audits", "Solidity programming basics",
        "deploying a smart contract", "gas optimization basics", "token standards (ERC-20, ERC-721, ERC-1155)",
        "cross-chain bridges and their risks", "oracles and price feeds", "layer 2 scaling", "rollup data availability",
        "running a node", "block explorers", "crypto exchanges and order types", "self-custody and backups",
        "phishing and scam patterns", "wallet recovery and inheritance planning", "crypto in payments",
        "web3 identity and ENS", "AI and blockchains", "how language models work", "OpMind itself",
        "BNB Chain and opBNB", "Base and Coinbase's role", "Solana basics", "decentralization trade-offs",
        "consensus attacks (51%, double spend)", "MEV and transaction ordering", "airdrops and points programs",
        "staking and slashing", "liquid staking and restaking", "lending and borrowing in DeFi", "DEXs and AMMs",
        "crypto slang", "on-chain data and analytics", "privacy coins and mixers in general terms",
        "crypto history milestones", "beginner first steps in crypto", "troubleshooting transactions"]

def wide_prompt(s):
    return (f"Write {args.wide_n} different questions a real user might ask a crypto assistant about: {s}. Mix short "
            f"formal questions, casual lowercase messages, chat-style messages with abbreviations, keyword searches and a "
            f"few longer messages that describe the user's situation. Output only the questions, one per line, no numbering.")

llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=args.gpu_util, enable_prefix_caching=True)
t0 = time.time()
clean = lambda l: re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", l).strip().strip('"').strip()
seen = {m[0].strip().lower() for m in msgs}
for r in range(args.wide_rounds):
    outs = llm.chat([[{"role": "user", "content": wide_prompt(s)}] for s in WIDE],
                    SamplingParams(temperature=1.0, top_p=0.95, max_tokens=2500, seed=100 + r + 1000 * args.seed), use_tqdm=False)
    for o in outs:
        for line in o.outputs[0].text.splitlines():
            q = clean(line)
            if 3 <= len(q) <= 220 and q.lower() not in seen and not q.lower().startswith(("here are", "sure", "note")):
                seen.add(q.lower()); msgs.append((q, None, "wide"))
msgs = [m for m in msgs if m[0].strip().lower() not in hidden]
print(f"{len(msgs)} messages: " + ", ".join(f"{s} {sum(m[2] == s for m in msgs)}" for s in ("gen72", "pool", "wide")),
      flush=True)

def user(q, ref):
    if ref is None:
        return q
    if ref == OFF:
        return q
    return f"{q}\n\n(Verified reference for this topic, for you only: \"{ref}\". Stay consistent with it.)"

outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(q, ref)}] for q, ref, _ in msgs],
                SamplingParams(n=args.samples, temperature=0.8, top_p=0.9, max_tokens=60, seed=7 + args.seed), use_tqdm=False)
rows, dropped = [], 0
for (q, ref, src0), o in zip(msgs, outs):
  for c in {" ".join(c.text.split()).strip().strip('"') for c in o.outputs}:
    a, src = c, src0
    if a.startswith("Sorry, I only know about"):
        a, src = OFF, "off"
    if not a or len(a.split()) > 20 or not a.isascii() or "*" in a or "http" in a.replace("opmind.chat", ""):
        dropped += 1
        continue
    rows.append({"q": q, "a": a, "src": src})
(HERE / "out" / args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"wrote {len(rows)} answers ({dropped} dropped: too long, non-ASCII or formatted), "
      f"{sum(r['src'] == 'off' for r in rows)} refusals, {time.time() - t0:.0f}s", flush=True)
