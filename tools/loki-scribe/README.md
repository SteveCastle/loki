# loki-scribe

Image → text and text → text with Qwen3.5 / Qwen3.8, Qwen4 and dense Gemma 4 GGUF models, on a standalone CUDA engine (Rust + CUDA, no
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

## Local OpenAI-compatible server

```sh
loki-scribe --serve
loki-scribe --serve --model gembrain --port 8080
loki-scribe --serve --port 8081 --model qwen4-35b --ctx 32768
```

In ModelPad, choose **Add Self-Hosted Server**, set the URL to `http://127.0.0.1:8080`, and
select **OpenAI-Compatible (LM Studio, llama.cpp)**. Leave the API key blank by default.
Pick the loaded model from the list. ModelPad appends `/v1` itself. For an OpenAI SDK,
use `http://127.0.0.1:8080/v1` as the base URL.

`--serve` defaults to 32,768 tokens per request. Other modes default to 16,384.
Use `--ctx` to override the limit within the model's training context and available GPU memory.
The server loads one model with the usual projector, MTP and LoRA options. It processes generations
one at a time and keeps model discovery available during generation. The default bind address is
loopback. Use `--port` to change ports and `--host` to bind another IP address. Set
`LOKI_SCRIBE_API_KEY` before starting Scribe to require a Bearer token, then enter that key in
ModelPad. Scribe speaks plain HTTP. A tunnel can forward remote requests even when Scribe
listens on loopback. Use TLS and access controls when forwarding the port.

- `GET /v1/models` returns the model ID, context sizes and input modalities. `GET /props`
  supplies ModelPad's sampling defaults. `GET /health` reports readiness.
- `POST /v1/chat/completions` accepts conversation history and text or inline base64
  `image_url` parts. Images require a loaded projector. Use `reasoning_effort` to override
  `--think`. Reasoning is returned separately in `reasoning_content`.
- `POST /v1/completions` continues a raw string prompt, preserving whitespace and skipping
  the chat template. Both endpoints return JSON by default. Set `"stream":true` for SSE
  deltas ending in `[DONE]`. Set `stream_options.include_usage` for a final usage chunk.
- Requests inherit the command-line sampling defaults and output limit. Override them with
  `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `presence_penalty`, `seed` and
  `max_tokens` (or `max_completion_tokens`). Output fits the remaining context. A limit of
  `-1` uses all available space. `stop` accepts a string or an array of strings.

- Chat accepts OpenAI function definitions in `tools`. A completed call appears in
  `delta.tool_calls` (streaming) or `message.tool_calls` (JSON) with `finish_reason` set to
  `tool_calls`. The client validates, approves and executes the calls. Send the assistant
  message back followed by a `role: "tool"` result for each `tool_call_id` to continue.
  Use `tool_choice` to select auto, none, required or a named function. Selection uses
  prompting and output checks. Set `parallel_tool_calls` to false to stop after one call.

The request limit is 32 MiB. The server supports one choice per request. It does not serve embeddings.
Existing command-line, batch and `--worker` use stays unchanged without `--serve`.

## Models

Architecture `gemma4` supports the dense 31B model. Tested with the Q4_K_M GGUF and BF16
vision projector from [Gembrain 31B](https://huggingface.co/llmfan46/Gemma-4-Gembrain-31B-it-uncensored-heretic-GGUF).
Place both files together in a model search directory and use `--model gembrain` or pass
the GGUF path. Use `--mmproj none` for text only. A 16,384-token context with vision fits
on a 24 GiB RTX 4090. Each image uses up to 512 vision tokens. All enabled `--think`
levels select Gemma's thinking mode. MoE variants and models with per-layer embeddings
or shared KV layers are unsupported.

The decoder keeps the quantized embedding table and weights on the GPU. It uses BF16
matrix multiplies for long prompts and quantized matrix-vector kernels for small batches.
Global layers keep the full context in an INT8 KV cache. Sliding layers use a ring buffer.
In server mode, one text sequence stays cached across requests. Scribe reuses matching
tokens while all required keys are still present. Image requests clear the cache.
When a server request needs more than 16,384 cells, Scribe frees the Gemma vision
projector after processing any images. The next image request reloads it from disk.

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

## LoRAs (Qwen4)

`--lora FILE[:SCALE]` (repeatable) applies a LoRA to the Qwen4 trunk at runtime, on the quantized GGUF as it is:
`y = W x + SCALE * (alpha / r) * B (A x)`, never merged into the weights. The file is safetensors in the **GGUF tensor
layout** (the layout the native trainer writes and llama.cpp's adapter loader matches by name): `blk.{L}.{NAME}.lora_a`
`[r, K]` and `blk.{L}.{NAME}.lora_b` `[N, r]` (BF16, F16 or F32), `NAME` the base weight's name without `.weight`
(merged / V-head-reordered rows exactly as in the base file), metadata `lora_alpha` (default: the rank). Targets: any
projection that runs through the dense linear path: `attn_q`, `attn_k`, `attn_v`, `attn_output` (full attention),
`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out` (DeltaNet), and also `indexer.q_proj` / `indexer.k_proj`,
`ffn_{gate,up,down}_shexp`, `hc_{attn,ffn}_down_inject` / `hc_{attn,ffn}_up`, `ple_key` / `ple_value`. Every tensor's name
and shape is checked against the base GGUF before anything is applied (one-line error naming the tensor and the
expected shape); routed experts (`ffn_*_exps`), the router, norms and the MTP block (`blk.{n_layer}`) are refused.

Several LoRAs stack: per projection their ranks are concatenated (zero-padded to a multiple of 8) with
`SCALE * alpha / r` folded into B, kept in bf16 (A `[R, K]`, B `[N, R]`). Prefill (the bf16 tensor-core path) adds
two GEMMs per projection: `t = x A^T` (bf16), then `out += t B^T` through the GEMM's add-residual epilogue on the f32
output. Decode and speculative verification (<= 8 rows, the q8 GEMV path) add one `k_lora_gemv` launch (t from the
f32 rows into shared memory, then `out += t B^T`) per group of projections reading the same rows. The MTP draft head stays the base model's; the trunk that verifies its drafts carries
the LoRA, so the text with and without `--draft` is the same. Without `--lora` nothing changes (one pointer check per
projection). A `--worker` keeps the base model loaded and swaps LoRAs per request (`--lora` in a request's args;
`{"cmd": "warm", "lora": [...]}` preloads); a set equal to the current one is not reloaded.

Cost on an RTX 4090 (Qwen4-35B-A3B IQ4_XS + Q8_0 MTP head, rank 16 on all 130 attention / DeltaNet projections,
28.6 MB, loaded in ~0.1 s): a 9,043-token prompt prefills in 10.3-10.5 s with or without it (~870 tokens/s, within 2%);
plain decoding 18.4 -> 19.4 ms/step (54 -> 52 tokens/s, ~5%: decode is launch-bound, so the projections that share an
input share one `k_lora_gemv` launch, 80 extra launches per step); with MTP drafting 79 -> 78 tokens/s.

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

`--dry-range N` lets DRY also match the last N prompt tokens, for long-form writing that is fed its own earlier text
(a section written after the previous section's ending): without it the model can copy that ending back. Keep N to
the carried-over text (e.g. 200), so an outline or instructions in the prompt are not penalised, and leave it at 0 for
rewrites, summaries and transcription, which should reuse the source's wording. `--dry-breakers` takes a JSON array
of strings a repeat may not extend across (special tokens and images always break); it is empty by default because a
newline breaker would let the one-line transcription loop above through. llama.cpp's chat set is
`'["\n", ":", "\"", "*"]'`. Every sampling setting can also be given per request in `--batch` JSON lines.

## Verification

Run `cargo test --locked --manifest-path tools/loki-scribe/Cargo.toml` from the repository root.
Three tests require local resources. With Gembrain installed and Scribe serving, set
`LOKI_SCRIBE_TEST_URL=http://127.0.0.1:8080` and append `-- --ignored` to run them.
The tokenizer test checks Unicode token IDs and the Gemma chat template. The HTTP test checks
discovery, streamed chat, usage, the end marker and a raw JSON completion.
The function test checks streamed and JSON calls, result continuation and mismatched IDs.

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
LoRAs (`ref/make_test_lora.py` writes random test LoRAs with the reference safetensors writer): `lora-op MODEL
LORA[:SCALE]...` runs one projection of every kind in the file on the prefill GEMM path (160 rows) and the decode
GEMV path (1 / 5 / 8 rows) against `x (W_deq + sum s (alpha/r) B A)^T` in f64 (several files stack): the LoRA delta
matches to ~2e-3 relative RMS on the GEMM path (bf16 operands; tolerance 1e-2) and ~5e-7 on the GEMV path (f32 rows,
bf16 weights), the whole output to ~2e-3 / ~4e-3 (the base weight's own bf16 / q8-activation rounding); grouped decode
launches equal separate ones bit for bit. `lora MODEL LORA ZERO_B_LORA` checks on the loaded model that a LoRA with
B = 0 and a LoRA at scale 0 give logits bit-identical to none (both paths), that the prefill and GEMV paths agree as
well with the LoRA as without (mean max |dp| over 8 prompts 0.039 vs 0.032; at this level the model is chaotic: the
same LoRA at scale 1.01 moves max |dp| by 0.024 on average, through MoE routing flips), and that greedy text with MTP
drafting equals plain decoding with the LoRA (1 and 2 requests at once).
`cargo test --test tokenizer` runs llama.cpp's qwen35 tokenizer fixtures (GPU-free).

Environment: `LOKI_SCRIBE_MODEL` (default model), `LOKI_MODELS`, `LOKI_MODELS_DOWNLOAD`, `LOKI_PROFILE=1`
(per-category GPU timing), `LOKI_SCRIBE_DEBUG_TOP=N` (first-token probabilities and the generated token ids on
stderr).
