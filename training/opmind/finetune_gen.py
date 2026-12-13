import argparse, glob, json, math, random, re, sys, time
from pathlib import Path
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

L2C = Path.home() / "train" / "llama2.c"
sys.path.insert(0, str(L2C))
from model import ModelArgs, Transformer
from export import legacy_export

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True)
ap.add_argument("--vocab", type=int, default=8192)
ap.add_argument("--out", required=True)
ap.add_argument("--qa-file", default="qa_train_p5.jsonl")
ap.add_argument("--qa-frac", type=float, default=0.0)
ap.add_argument("--story-frac", type=float, default=0.05)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--max-answer", type=int, default=40, help="answer tokens kept (longer answers are dropped)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--gen-files", nargs="+", default=["op_answers.jsonl"], help="free-answer files in out/")
ap.add_argument("--dropout", type=float, default=0.0)
ap.add_argument("--short", default="", help="{full answer: short answer} json in out/ (shorten_answers.py): the verified "
                "pairs train on the short versions")
ap.add_argument("--keep-layers", default="", help="comma list of --init's layers to keep, e.g. 0,1,2,3 (less gas per token)")
ap.add_argument("--outv", type=int, default=0, help="output vocabulary: the vocabulary is permuted so that the special "
                "and byte ids 0-258 and the answers' most frequent pieces come first, the model only writes ids < outv "
                "(the on-chain classifier computes only those rows) and rarer answer pieces are split into allowed ones")
args = ap.parse_args()
torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
dev = "cuda"
out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
sp = spm.SentencePieceProcessor(model_file=str(L2C / "data" / f"tok{args.vocab}.model"))
BOS, EOS = 1, 2
load = lambda n: [json.loads(l) for l in (HERE / "out" / n).read_text().splitlines()]
gen = [r for f in args.gen_files for r in load(f)]
V = args.vocab
perm, OUTV = list(range(V)), V
if args.outv:
    from collections import Counter
    cnt = Counter(t for r in gen for t in sp.encode(" " + r["a"]))
    top = [t for t, _ in cnt.most_common() if t > 258][:args.outv - 259]
    tops = set(top)
    perm = list(range(259)) + top + [t for t in range(259, V) if t not in tops]
    OUTV = args.outv
inv = [0] * V
for new, old in enumerate(perm):
    inv[old] = new
inv_np = np.array(inv, dtype=np.int64)
allowed = {sp.id_to_piece(perm[n]): n for n in range(259, OUTV)}
maxp = max(len(k) for k in allowed)

def restrict(ids):
    out = []
    for t in ids:
        if inv[t] < OUTV:
            out.append(inv[t])
            continue
        s, i = sp.id_to_piece(t), 0
        while i < len(s):
            for L in range(min(maxp, len(s) - i), 0, -1):
                if s[i:i + L] in allowed:
                    out.append(allowed[s[i:i + L]]); i += L
                    break
            else:
                out += [3 + b for b in s[i].replace("\u2581", " ").encode()]
                i += 1
    return out

prompt = lambda q: [BOS] + [inv[t] for t in sp.encode(q.strip() + "\n")]
decode = lambda ids: sp.decode([perm[t] for t in ids])

SELECTOR_ONLY = ("fixed set", "pick one reply", "choose among them", "stored answers", "match many example phrasings",
                 "don't write new text", "can't write text")

CHAINS = re.compile(r"Ethereum, BNB Smart Chain,? and Base")
FIRST_PERSON = re.compile(r"\b(I|I'm|me|my|OpMind)\b", re.I)

def pairs(rows):
    res = []
    for r in rows:
        if any(k in r["a"].lower() for k in SELECTOR_ONLY):
            continue
        if FIRST_PERSON.search(r["a"]) and CHAINS.search(r["a"]):
            r = {**r, "a": CHAINS.sub("BNB Smart Chain", r["a"])}
        a = restrict(sp.encode(" " + r["a"])) + [EOS]
        if len(a) <= args.max_answer:
            res.append((prompt(r["q"])[:64], a))
    return res

random.shuffle(gen)
nval = max(200, len(gen) // 100)
val, gen_train = pairs(gen[:nval]), pairs(gen[nval:])
short = json.loads((HERE / "out" / args.short).read_text()) if args.short else {}
qa = pairs([{**r, "a": short.get(r["a"], r["a"])} for r in load(args.qa_file)]) if args.qa_frac > 0 else []
ck = torch.load(Path(args.init).expanduser(), map_location="cpu")
margs_d = dict(ck["model_args"])
sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
if args.keep_layers:
    keep = [int(x) for x in args.keep_layers.split(",")]
    margs_d["n_layers"] = len(keep)
    sd = {(k.replace(f"layers.{k.split('.')[1]}.", f"layers.{keep.index(int(k.split('.')[1]))}.", 1) if k.startswith("layers.") else k): v
          for k, v in sd.items() if not k.startswith("layers.") or int(k.split(".")[1]) in keep}
if args.outv:
    P = torch.tensor(perm)
    for k in ("tok_embeddings.weight", "output.weight"):
        if k in sd:
            sd[k] = sd[k][P].clone()
ck["model_args"] = margs_d
margs = ModelArgs(**{**margs_d, "dropout": args.dropout})
model = Transformer(margs)
model.load_state_dict(sd)
model.to(dev)
nparams = sum(p.numel() for p in model.parameters())
print(f"model {ck['model_args']} params {nparams/1e6:.3f}M; {len(gen_train)} free answers, {len(qa)} verified pairs, "
      f"{len(val)} validation; output vocabulary {OUTV}, mean answer {np.mean([len(a) for _, a in gen_train]):.1f} tokens",
      flush=True)
shard = sorted(glob.glob(str(L2C / "data" / f"tok{args.vocab}" / "*.bin")))[-1]
stories = np.memmap(shard, dtype=np.uint16, mode="r")
T = 160

def encode(p, a):
    seq = (p + a)[: T + 1]
    x = seq[:-1] + [0] * (T + 1 - len(seq))
    y = [-1] * (len(p) - 1) + seq[len(p):] + [-1] * (T + 1 - len(seq))
    return x, y

def batch(src=None, n=None):
    xs, ys = [], []
    for k in range(n or args.batch):
        if src is not None:
            x, y = encode(*src[k])
        elif random.random() < args.story_frac:
            i = random.randrange(0, len(stories) - T - 1)
            c = inv_np[stories[i:i + T + 1].astype(np.int64)].tolist()
            x, y = c[:-1], [t if t < OUTV else -1 for t in c[1:]]
        else:
            x, y = encode(*random.choice(qa if qa and random.random() < args.qa_frac else gen_train))
        xs.append(x); ys.append(y)
    return torch.tensor(xs, device=dev), torch.tensor(ys, device=dev)

@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), 256):
        x, y = batch(val[i:i + 256], len(val[i:i + 256]))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x, y)[..., :OUTV]
            tot += F.cross_entropy(logits.reshape(-1, OUTV).float(), y.view(-1), ignore_index=-1,
                                   reduction="sum").item()
        n += (y >= 0).sum().item()
    model.train()
    return tot / n

@torch.no_grad()
def answer_batch(qs, max_new=72):
    model.eval()
    res = []
    for q in qs:
        ids = torch.tensor([prompt(q)[:64]], device=dev)
        outt = []
        for _ in range(max_new):
            nxt = int(model(ids)[:, -1, :OUTV].argmax(-1))
            if nxt in (EOS, BOS):
                break
            outt.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], 1)
        res.append(decode(outt).strip())
    model.train()
    return res

opt = model.configure_optimizers(0.1, args.lr, (0.9, 0.95), "cuda")
scaler = torch.amp.GradScaler("cuda")
best, t0 = 1e9, time.time()
for step in range(1, args.steps + 1):
    lr = args.lr * min(1, step / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = batch()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x, y)[..., :OUTV]
        loss = F.cross_entropy(logits.reshape(-1, OUTV).float(), y.view(-1), ignore_index=-1)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    if step % 200 == 0:
        print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        v = val_loss()
        sample = answer_batch(["what is a smart contract", "who are u", "how do i stake eth"])
        print(f"== step {step}: validation loss {v:.4f} | " + " | ".join(sample), flush=True)
        if v < best:
            best = v
            torch.save({"model": model.state_dict(), "model_args": ck["model_args"], "val": v, "step": step}, out / "best.pt")
ck = torch.load(out / "best.pt", map_location="cpu")
model.load_state_dict(ck["model"])
legacy_export(model, str(out / "model.bin"))
import struct
tb = (L2C / "data" / f"tok{V}.bin").read_bytes()
pos, ents = 4, []
for _ in range(V):
    ln = struct.unpack_from("<i", tb, pos + 4)[0]
    ents.append(tb[pos:pos + 8 + ln]); pos += 8 + ln
(out / "tok_perm.bin").write_bytes(tb[:4] + b"".join(ents[o] for o in perm))
(out / "vocab.json").write_text(json.dumps({"outv": OUTV, "perm": perm}))
rows = []
for name, f in [("fresh", "qa_fresh.jsonl"), ("chat", "qa_chat.jsonl"), ("fresh2", "qa_fresh2.jsonl"), ("new", "qa_new.jsonl")]:
    if (HERE / "out" / f).exists():
        tr = load(f)
        for r, a in zip(tr, answer_batch([r["q"] for r in tr])):
            rows.append({"set": name, "q": r["q"], "ref": r["a"], "topic": r.get("topic", ""), "got": a})
(out / "test_answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"best validation loss {ck['val']:.4f} at step {ck['step']} ({nparams/1e6:.3f}M params); "
      f"{len(rows)} test answers -> {out}/test_answers.jsonl", flush=True)
