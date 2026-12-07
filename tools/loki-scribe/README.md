# loki-scribe

Image → text and text → text with Qwen3.5 / Qwen3.8 and Qwen4 GGUF models, on a standalone CUDA engine (Rust + CUDA, no
Python, no llama.cpp). It powers the Lowkey Media Server's descriptions and every other text-generation job, and is
just as usable from a shell or an agent. It follows the toolkit [conventions](../CONVENTIONS.md) (streams, flags,
`--worker`).

```
loki-scribe photo.jpg                                          describe a picture
loki-scribe -p "Transcribe all text in the image." --json *.png      a batch: one load, one JSON line per image
loki-scribe -p "Summarize in 3 bullet points." notes.txt             text -> text
loki-scribe -p "What changed between these?" --together a.jpg b.jpg  several images in one request
loki-scribe --think high -p "Is this chart misleading? Why?" chart.png
producer | loki-scribe --batch - --json > results.jsonl              a long-running queue on stdin
```

## Models

Architecture `qwen35` (Qwen3.5 / Qwen3.8 dense: Gated DeltaNet linear attention with gated full attention every
fourth layer, interleaved M-RoPE) with its Qwen3-VL style vision projector (`mmproj*.gguf`). Weight types Q4_K,
Q5_K, Q6_K, Q8_0, F16, BF16, F32. The default is `lmstudio-community/Qwen3.8-27B-GGUF` (Q4_K_M, 16.8 GB, with the
BF16 projector, 0.9 GB), downloaded on first use.

Architecture `qwen4exp` (Qwen4 MoE, e.g. `unsloth/Qwen4-35B-A3B-GGUF`; implemented after llama.cpp's
`src/models/qwen4exp.cpp`): the same DeltaNet / gated attention layout plus 4 hyper-connection residual streams in
place of the layer norms, a 256-expert MoE FFN (top 8 + a gated shared expert), PLE n-gram hash embeddings on one
layer, and QSA sparse attention (each query attends to its top 512 blocks of 4 cells by an indexer score plus its own
incomplete block, i.e. exact causal attention up to 2051 tokens). Its n-gram table (~11 GB, the second file of each
split quant) is read from the memory-mapped file on the CPU and never goes to the GPU. UD-Q3_K_XL (IQ3_S / IQ4_XS
experts) fits a 24 GB card with vision: ~19.7 GB; ~50-65 tokens/s decode for one request on an RTX 4090. Its chat
template always names a reasoning effort: `--think off|low|high|xhigh` (medium = high).

Qwen4 decodes speculatively with its MTP (multi-token prediction) head when one or two requests are active: the MTP
block (one more QSA attention + MoE block with its own head mixer, fed the token embedding and the trunk's residual
one cell back) drafts `--draft` tokens (default 3), the trunk checks the last token and the drafts in one pass, and
the sampler walks those rows in order, sampling each exactly as plain decoding would and stopping at the first that
differs from its draft. The text is therefore the same as with `--draft 0`, token for token at any temperature and
seed; the DeltaNet / conv / PLE states of rejected rows are rolled back from per-row snapshots. With more requests
active the steps are plain and the MTP cache catches up later. The head is an `mtp-*.gguf` beside the model, in an
`MTP` folder there or one folder up (unsloth's `MTP/` folder holds the December 2026 update, ~49% of drafts accepted
greedy vs ~40% for the head built into the original quants), Q8_0 first, else the model's own block (`--mtp FILE |
own | none`). RTX 4090, Qwen4-35B-A3B IQ4_XS + the Q8_0 head (+1 GB): one image description 55 -> ~103 tokens/s,
a short story at temperature 0.7 52 -> 82, four mixed requests 86 -> 133 tokens/s in aggregate.

`--model` takes a `.gguf` path (a split model by its `-00001-of-N` part; the others are found beside it), a Hugging
Face `publisher/repo[/file.gguf]` or `publisher/repo:QUANT` (llama.cpp's form, e.g.
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL`; LM Studio's folder layout; downloaded when missing, resumable, every part of
a split model), or a name matched against the model folders: next to the binary, its `models/`, `$LOKI_MODELS`,
`./models`, `~/.lmstudio/models` and `~/.cache/lm-studio/models` (a folder with no model file is searched one level
down, for repos with one folder per quant). So a model already in LM Studio is used where it is
(`--model qwen3.8-27b-uncensored`, `--model qwen4-35b`). The projector is the `mmproj*.gguf` beside the model or in
the folder above a quant folder (F16 preferred) unless `--mmproj` says otherwise; `--mmproj none` runs text only.

A 27B Q4_K_M needs ~17 GB of VRAM for the weights plus ~0.3 GB per concurrent request (DeltaNet state + KV cache
for its context): 24 GB cards run 8 requests at once.

## Batching

Every input image is its own request. Requests are scheduled continuously: up to `--parallel` (default 8) are
active at once; a new one is admitted (vision encode, chunked prefill on the tensor cores) whenever one finishes,
and every active request advances one token per decode step in a single batched pass over the quantized weights.
Decoding is bandwidth-bound, so 8 requests cost little more per step than one (RTX 4090, 27B Q4_K_M: ~27 ms/step
for 1, ~36 ms/step for 8, i.e. ~220 tokens/s in aggregate; prefill ~900-1300 tokens/s).

`--batch FILE` (`-` = stdin) reads one JSON request per line, consumed as they arrive, so a caller can keep
queueing work into one loaded process: `{"id", "prompt", "images": [...], "system", "max_tokens", "think",
"temperature", "seed", "text"}` (missing fields take the command-line values). Positional results come back in
input order, batch results as they finish. `--worker` keeps the model loaded between whole command lines (the
media server and loki-worker use it).

## Output

Plain text, or with `--json` one object per result: `{"index", "id", "input", "text", "finish", "prompt_tokens",
"tokens", "secs", "model"}` (+ `"thinking"` with `--show-thinking`, `"error"` when a request failed; with `--json`
failures do not change the exit status). `-o DIR` writes `<stem>.txt` per input. `--show-prompt` prints the
final prompt (the GGUF's chat template, images as their token counts) without loading the model.

## Thinking and sampling

Thinking is off by default (`<think></think>` is pre-filled, as the template does with `enable_thinking=false`);
`--think low|medium|high` turns it on, and the reasoning is returned separately. Sampling defaults: temperature
0.7, top-k 20, top-p 0.8 (1.0 / 20 / 0.95 when thinking); `--temp 0` is greedy, which Qwen3 models are prone to
loop under (one line repeated to the token limit), so prefer a low temperature such as 0.2 for exact work.

`--dry-multiplier` turns on the DRY loop guard ("don't repeat yourself"): a token that would extend a repeat of the
answer's own earlier text by more than `--dry-allowed-length` tokens loses `multiplier * base^(extra tokens)` logits
(`--dry-base`, default 1.75). Short recurring pieces (names, labels, punctuation) stay free, unlike
`--presence-penalty` / `--repeat-penalty`, which hit every token already written. Transcription in the media server
uses `--temp 0.2 --dry-multiplier 0.8 --dry-allowed-length 16`: a manga page that greedy decoding looped on to 2048
tokens finished on its own at ~400.

## Verification

`src/bin/scribe_check.rs` (developer checks, needs a GPU and a model): `tokenize` (ids, compared against
`llama-tokenize`), `quant` (GEMV / dequant / GEMM of one weight against an f64 CPU reference), `bench` (GEMV
bandwidth), `logits` (prefill + greedy decode; `@FILE` token ids, `SCRIBE_CHUNK=N` prefill chunk, `<= 8` = the
GEMV path, `SCRIBE_CTX`). Qwen3.5/3.8: against llama.cpp on the same GGUF the top next-token probabilities agree to
~0.002 and greedy continuations (text and vision) match token for token. Qwen4: its sigmoid hyper-connection gates
amplify activation rounding, so two implementations (or llama.cpp at two batch sizes) differ by ~0.02-0.08 in
top-token probability on short prompts; there loki-scribe's 8-row path gives the same top-token probability as
llama.cpp's small-batch path to ~0.0005 (and the same 12/16 greedy tokens against llama.cpp's default run), and 3000 / 6000-token prompts (chunked prefill, sparse attention) match llama.cpp's greedy continuation token
for token. The tokenizer (`qwen4` = the qwen35 split with whole-word lookups) matches `llama-tokenize`. QSA picks its
blocks in block order and lists the tail ascending, so a run is deterministic and a row that sees every block reads
exactly what the dense path reads (speculative verify rows on either side of the 2051-cell switch agree with plain
decoding).
`cargo test --test tokenizer` runs llama.cpp's qwen35 tokenizer fixtures (GPU-free).

Environment: `LOKI_SCRIBE_MODEL` (default model), `LOKI_MODELS`, `LOKI_MODELS_DOWNLOAD`, `LOKI_PROFILE=1`
(per-category GPU timing), `LOKI_SCRIBE_DEBUG_TOP=N` (first-token probabilities and the generated token ids on
stderr).
