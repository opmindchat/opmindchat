#!/bin/bash
set -e
cd "$(dirname "$0")"
VLLM=${VLLM:-python3}
INIT=${INIT:?set INIT to a llama2.c stage-1 checkpoint (ckpt.pt, d192, 6 layers, vocab 8192)}
TEACHER=${TEACHER:?set TEACHER to a folder with pool.npy and pool.json (pool messages and their labels)}
RUN=${RUN:-runs/opmind}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}

python3 build_dataset.py
$VLLM gen_questions_vllm.py --topics ethereum_l2_chains defi_trading wallets_howto_ai --n 40 --rounds 5 --off 0 --out gen72_v5.jsonl
python3 - <<'PY'
import json
rows = [json.loads(l) for l in open("out/gen72_v5.jsonl")]
open("out/gen72_v5_ok.jsonl", "w").write("".join(json.dumps({"entry": r["entry"], "q": r["q"]}) + "\n" for r in rows if r["ok"]))
PY
$VLLM gen_answers_vllm.py --teacher "$TEACHER" --samples 2 --wide-rounds 6 --pool-max 50000 --out op_answers.jsonl
$VLLM shorten_answers.py
python3 build_dataset.py --extra out/gen72_v5_ok.jsonl --train-file qa_train_p6.jsonl
python3 finetune_gen.py --init "$INIT" --out "$RUN" --keep-layers 0,1,2,3 --outv 2048 --gen-files op_answers.jsonl \
  --qa-file qa_train_p6.jsonl --qa-frac 0.25 --short short_answers.json --steps 40000 --max-answer 26 --dropout 0.1
$VLLM judge_gen.py "$RUN"
