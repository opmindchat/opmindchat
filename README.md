<p align="center"><img src="assets/banner.png" alt="OpMind, a language model inside BNB Smart Chain" width="100%"></p>

# OpMind

OpMind is a small language model that lives inside smart contracts on BNB Smart Chain. Its weights are stored as
contract bytecode, and the EVM computes every answer token by token in a read-only call. Asking costs nothing: no
wallet, no gas, no server in between. It answers questions about crypto and blockchains in English, in about fifteen
words.

**Website** [opmind.chat](https://opmind.chat) · **X** [@opmindchat](https://x.com/opmindchat)

**Contract** [`0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8`](https://bscscan.com/address/0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8#readContract) on BNB Smart Chain, verified on BscScan

## Ask it

On BscScan, open the [OpMind contract](https://bscscan.com/address/0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8#readContract)
(**Contract → Read Contract**), fill in `ask` and press **Query**:

| Field | Example |
|---|---|
| `prompt` (string) | `how do i stake bnb` |
| `maxTokens` (uint256) | `64` |

The whole answer comes back as the return value of that one call, usually within a few seconds.

From code it is a plain `eth_call`:

```bash
cast call 0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8 "ask(string,uint256)(string)" "what is a smart contract" 64 \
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

## Deployment

| Contract | Address |
|---|---|
| OpMind | [`0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8`](https://bscscan.com/address/0x89891D4E5cB0cB2180D3C756799d74D54e5f38e8#code) |
| Llama2Tokenizer | [`0x00374c1eC71877f30158A6E650acdc7dB0219370`](https://bscscan.com/address/0x00374c1eC71877f30158A6E650acdc7dB0219370#code) |
| Weights index (135 data contracts) | [`0x2976c3e67AC260dd2AC675f3d7A7D6302e12aB14`](https://bscscan.com/address/0x2976c3e67AC260dd2AC675f3d7A7D6302e12aB14) |
| Tokenizer index (6 data contracts) | [`0x1A78f839EFb87D6F3a6866e1F14E2D811D576460`](https://bscscan.com/address/0x1A78f839EFb87D6F3a6866e1F14E2D811D576460) |
| OpMindAnswers (NFT) | [`0xbEE4966cf3D09c5274D73A113d2006cD68bcD9b7`](https://bscscan.com/address/0xbEE4966cf3D09c5274D73A113d2006cD68bcD9b7#code) |
| OpMindAnswers fonts and wordmark (data contract) | [`0x87A4BF943E859EE8CC807A9Baa6E681632B87Bf8`](https://bscscan.com/address/0x87A4BF943E859EE8CC807A9Baa6E681632B87Bf8) |

The model has 2.9 million parameters (d192, 3 layers, int8). A generated token costs about 14 million gas, and in a
local test with the 550M gas limit 426 of 427 test questions got their whole answer in one call. Deploying all 145
contracts used 754,703,440 gas (0.0377 BNB).

## Contracts

| File | Purpose |
|---|---|
| [`OpMind.sol`](contracts/src/OpMind.sol) | The model. `ask(prompt, maxTokens)` returns an answer; `generate(feed, pos0, kv, nGen, tempQ16, seed)` returns tokens, text and the new KV rows. |
| [`Llama2Tokenizer.sol`](contracts/src/Llama2Tokenizer.sol) | `encode(text)` and `decode(prev, id)` over the vocabulary stored in data contracts. |
| [`ConfigOpMind.sol`](contracts/src/ConfigOpMind.sol) | Model shape and weight offsets. |
| [`Common.sol`](contracts/src/Common.sol) | Shared helpers for reading the data contracts. |
| [`OpMindAnswers.sol`](contracts/src/OpMindAnswers.sol) | The NFT: `mint(prompt)` stores a question; `tokenURI` asks OpMind and draws the answer as an SVG. |

`OpMind.sol` is generated: its inner loops are unrolled Yul with literal memory offsets. The compiler settings in
[`foundry.toml`](contracts/foundry.toml) matter: only the Yul cleanup steps run, because the default optimizer sequence
spills the hand-written loads to memory.

```bash
git clone --depth 1 --branch v5.6.1 https://github.com/OpenZeppelin/openzeppelin-contracts contracts/lib/openzeppelin-contracts
cd contracts && forge build --sizes
```

## OpMind Answers (NFT)

1,000 tokens, free to mint, one per transaction and five per wallet; each question can be minted once (letter case
ignored). The contract has no owner and no admin functions.

A token stores only the question and the block it was minted in. `tokenURI(id)` asks OpMind again and draws the answer
as an SVG: the question as the call that asked it, the answer set in Instrument Serif Italic and wrapped with the
font's own advance widths, and a 15 × 9 grid derived from the question's hash. The two font subsets (Instrument Serif
Italic and Geist Mono, ASCII only, WOFF2, OFL) and the wordmark are stored in one data contract, so the image needs
nothing outside the chain. Because the answer is computed on every read, `tokenURI` needs a read call with about 500M
gas, like BscScan's Read Contract or the official BSC RPCs; with less it draws a note instead of the answer.
`render(prompt, answer, id, blockNumber)` draws any question and answer the same way.

Minting costs about 235,000 gas. Questions are 1 to 99 characters of printable ASCII with no leading or trailing space.

## Training

[`training/opmind`](training/opmind) holds the data and the pipeline ([`pipeline.sh`](training/opmind/pipeline.sh)):

1. `qa/` has 398 verified question and answer entries; the `test_*.txt` files are held-out test sets that are never
   trained on.
2. `gen_questions_vllm.py`: Qwen2.5-72B writes realistic user messages for each entry and keeps those it routes back
   to the right answer.
3. `gen_answers_vllm.py`: the 72B model writes short answers (at most about fifteen words) for those messages, for
   real user messages and for wider crypto subjects.
4. `shorten_answers.py`: the verified answers are shortened to the same length.
5. `finetune_gen.py`: a pretrained d192 transformer is trimmed to three of its six layers (0, 1 and 5), its output
   vocabulary is reduced to the 2,048 pieces the answers use, and it is fine-tuned on the generated and verified
   answers.
6. `judge_gen.py`: the 72B model grades the answers to the test sets as correct, partial or wrong.

## Limits

OpMind is small. It knows crypto and blockchains, answers in English and can be wrong. Nothing it says is
financial advice.

## License

[MIT](LICENSE)
