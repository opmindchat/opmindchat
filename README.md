<p align="center"><img src="assets/banner.png" alt="OpMind, a language model inside BNB Smart Chain" width="100%"></p>

# OpMind

OpMind is a small language model that lives inside smart contracts on BNB Smart Chain. Its weights are stored as
contract bytecode, and the EVM computes every answer token by token in a read-only call. Asking costs nothing: no
wallet, no gas, no server in between. It answers questions about crypto and blockchains in English, in about fifteen
words.

**Website** [opmind.chat](https://opmind.chat) · **X** [@opmindchat](https://x.com/opmindchat)

## Ask it

On [BscScan](https://bscscan.com), open the OpMind contract, choose **Contract → Read Contract**, fill in `ask` and
press **Query**:

| Field | Example |
|---|---|
| `prompt` (string) | `how do i stake bnb` |
| `maxTokens` (uint256) | `64` |

The answer comes back as the call's return value. The contract address is published on
[opmind.chat](https://opmind.chat) after deployment.

From code it is a plain `eth_call`:

```bash
cast call <OpMind> "ask(string,uint256)(string)" "what is a smart contract" 64 \
  --gas-limit 550000000 --rpc-url https://bsc-dataseed1.binance.org
```

## How it works

```
question ──► Llama2Tokenizer ──► OpMind ──► answer
             text → token ids     │  transformer layers, int8 math
                                  └─ weights read from data contracts (24,575 bytes each)
```

- **Weights as bytecode.** The weights are int8 with one scale per 32 values, laid out so that a single EVM `MUL`
  performs eight multiply-adds. They are split into data contracts whose runtime code is `0x00` (STOP) followed by
  the bytes; an index contract lists their addresses, and `OpMind` reads them with `EXTCODECOPY`.
- **Tokenizer on chain.** `Llama2Tokenizer` implements the SentencePiece BPE merge of llama2.c over an 8,192-piece
  vocabulary, so the contract takes plain text.
- **Prompt format.** The question followed by one newline token; the model ends its answer with EOS.
- **One call, whole answer.** `ask()` checks the remaining gas before every token and returns what it has written
  instead of running out of gas. The model is sized so that a typical answer fits in the 550M gas that the BSC RPCs
  and BscScan allow per read call. `generate()` continues an answer across calls, with the KV cache passed back in
  calldata, for clients that want longer output.

## Contracts

| File | Purpose |
|---|---|
| [`OpMind.sol`](contracts/src/OpMind.sol) | The model. `ask(prompt, maxTokens)` returns an answer; `generate(feed, pos0, kv, nGen, tempQ16, seed)` returns tokens, text and the new KV rows. |
| [`Llama2Tokenizer.sol`](contracts/src/Llama2Tokenizer.sol) | `encode(text)` and `decode(prev, id)` over the vocabulary stored in data contracts. |
| [`ConfigOpMind.sol`](contracts/src/ConfigOpMind.sol) | Model shape and weight offsets. |
| [`Common.sol`](contracts/src/Common.sol) | Shared helpers for reading the data contracts. |

`OpMind.sol` is generated: its inner loops are unrolled Yul with literal memory offsets. The compiler settings in
[`foundry.toml`](contracts/foundry.toml) matter: only the Yul cleanup steps run, because the default optimizer sequence
spills the hand-written loads to memory.

```bash
cd contracts && forge build --sizes
```

## Training

[`training/opmind`](training/opmind) holds the data and the pipeline ([`pipeline.sh`](training/opmind/pipeline.sh)):

1. `qa/` has 398 verified question and answer entries; the `test_*.txt` files are held-out test sets that are never
   trained on.
2. `gen_questions_vllm.py`: Qwen2.5-72B writes realistic user messages for each entry and keeps those it routes back
   to the right answer.
3. `gen_answers_vllm.py`: the 72B model writes short answers (at most about fifteen words) for those messages, for
   real user messages and for wider crypto subjects.
4. `shorten_answers.py`: the verified answers are shortened to the same length.
5. `finetune_gen.py`: a pretrained d192 transformer is trimmed to four layers, its output vocabulary is reduced to
   the 2,048 pieces the answers use, and it is fine-tuned on the generated and verified answers.
6. `judge_gen.py`: the 72B model grades the answers to the test sets as correct, partial or wrong.

## Limits

OpMind is small. It knows crypto and blockchains, answers in English and can be wrong. Nothing it says is
financial advice.

## License

[MIT](LICENSE)
