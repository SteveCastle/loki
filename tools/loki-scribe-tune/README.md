# loki-scribe-tune

LoRA training for Qwen4 (GGUF `qwen4exp`, e.g. Qwen4-35B-A3B) **directly on the quantized GGUF** the user runs,
on loki-scribe's engine (Rust + CUDA, no Python). Plan and phases: `voice-lora/NATIVE_TRAINER_PLAN.md`.
LoRA file format: the plan's (GGUF tensor layout, `blk.{L}.{tensor}.lora_a/_b`), loaded by loki-scribe's own loader.

**Status: phase P5.** The training forward + fused masked CE (P2), the backward ops (P3a/P3b), the full training
step with block recompute and gradient accumulation (P4, `src/step.rs`), verified against the PyTorch/Unsloth reference
(`voice-lora/ref`) and by directional derivatives, and the training loop + CLI `loki-scribe-tune` (P5, below).

```
loki-scribe-tune --dry-run D:\llm-training\train.jsonl --val D:\llm-training\val.jsonl -m MODEL -o runs\voice-v1 --name voice-v1
loki-scribe-tune --resume runs\voice-v1                         # train (Ctrl-C / STOP file: checkpoint, exit 130)
loki-scribe --model MODEL --lora runs\voice-v1\voice-v1.safetensors --system "You are writing as ..." -p "..."
```

## Layout

| file | what |
|---|---|
| `Cargo.toml`, `build.rs` | path dependency on `../loki-scribe` (like loki-tune on loki-dream); nvcc compiles `kernels/*.cu` to fatbins against loki-scribe's `kernels/common.cuh` |
| `kernels/ce.cu` | `k_ce_chunk` (online log-sum-exp over one vocab chunk + target logit), `k_ce_final` (CE = lse - z[target]; leaves lse for the backward) |
| `src/gpu.rs` | `device()` = loki-scribe's `Device::with_modules` + these kernels; `Pinned` host memory; pool VRAM counters; the shared GPU lock |
| `src/fwd.rs` | `Fwd`: the training forward (below); `BlockSink` / `HostStore`: block inputs to pinned host memory |
| `src/st.rs` | safetensors read/write; `read_batch` (the reference's `batch{N}.safetensors`) |
| `kernels/attn_bwd.cu`, `kernels/gdn_bwd.cu`, `src/bwd_attn.rs`, `src/bwd_gdn.rs` | P3a: attention / DeltaNet backward (+ `attn_fwd_lse`, `attn_fwd_lse_tc`); `in_arena` constructors (P4) |
| `kernels/{linear,hc,moe,misc}_bwd.cu`, `src/bwd_{linear,lora,hc,moe,ple,head}.rs`, `src/optim.rs` | P3b: the other backward ops, `LoraSet`, AdamW; `Bwd::with_arena`, `Bwd::head_loss` and `k_router_fixed` (P4) |
| `src/step.rs` | P4: `Trainer` (the training step, below), `TrainStore` (pinned host store of block inputs + MoE outputs) |
| `src/main.rs`, `src/cli.rs` | P5: the `loki-scribe-tune` CLI and training loop (run folder, checkpoints, resume / branch, STOP, validation, previews) |
| `src/data.rs`, `src/plan.rs`, `src/gguf_out.rs` | P5: chat JSONL -> tokens + mask (loki-scribe's template), the deterministic data plan + lr schedule, the llama.cpp GGUF adapter writer |
| `.claude/skills/loki-scribe-tune/SKILL.md` | the agent skill |
| `src/bin/scribe_tune_check.rs` | checks against the reference: `dump`, `probe`, `bench`, `tokens` (P2); `grads`, `dd`, `step-bench` (P4); `loop-check` (P5) |
| `src/bin/bwd_check_mix.rs`, `src/bin/bwd_check_ops.rs` | P3a / P3b op checks against f64 references |

## The forward (`src/fwd.rs`)

- One example at a time; all T rows (2 <= T <= 2048, errors above: past 2051 tokens QSA sparse attention and its
  indexer would take over) go through each decoder layer in one pass, layer by layer. Fresh state per example: the
  DeltaNet conv / SSM state and the PLE conv history are zeroed before each layer that uses them, and one K/V buffer of
  exactly T rows serves every attention layer (no KV cache, no `SeqState`). Always the dequantize -> bf16
  tensor-core GEMM path (never q8 GEMV). The indexer (`indexer.q_proj/k_proj`, pooling) is skipped: below 2052 tokens
  it cannot change the output (dense causal attention runs).
- Op for op loki-scribe's prefill path (`qwen4.rs` `forward`, `hc_mix`, `attn_mixer`, `moe`, `lin`): the same kernels
  (`k_hc_*`, `k_group_rmsnorm`, `k_conv_silu`, `k_gdn`, `k_gated_rmsnorm_sig`, `k_qk_norm_rope`, `k_attn_prefill`,
  `k_router`, the per-expert gather/GEMM/scatter MoE, `k_ple_*`), the same order and rounding points: activations f32
  between ops, every linear rounds its input to bf16 and its weight is dequantized to bf16 (f32 accumulation), the 4
  hyper-connection streams stay f32. The code is a port, not a call into loki-scribe's `forward`: that one is built
  around chunked prefill with a KV cache and a single shared scratch, and P4 needs per-block entry points and access
  to intermediates. Weights, kernels, `Linear` dequant, the LoRA (`set_loras` + `LoraW::gemm`), embeddings, RoPE
  tables and PLE n-gram rows all come from loki-scribe.
- `Fwd::block(l, toks)` runs layer l in place on the residual; `forward_from` can start at any layer from given
  streams (bisection against a reference's hidden states; P4's recompute). Before each layer the 4 streams [T, 8192]
  f32 (the block's input) go to a `BlockSink`; `HostStore` copies them asynchronously into pinned host memory
  (slot l = layer l's input, slot K = the trunk output); `set_residual` loads one back.
- Head: the `output_hc_*` mixer over all rows, then the LM head (`output`, Q6_K [248320 x 2048]) only on the rows that
  carry loss (`HeadRows::Trained`; `All` for comparisons), in vocab chunks of 16384: dequantize the chunk to bf16, one
  GEMM -> f32 logits [rows, 16384], fold into a running log-sum-exp per row. [T, 248320] logits never exist.
  Loss per example `Σ_t mask[t+1]·CE(logits[t], ids[t+1])` and per-position CE, exactly the reference's definition
  (the batch loss divides by the batch's trained-token count).

## Running the checks

```powershell
cd C:\Users\steph\dev\loki\tools\loki-scribe-tune
cargo build --release
$M = "C:\Users\steph\bin\models\MouseWurX\Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf"
$R = "D:\llm-training\ref"
# first 4 layers + head vs the fp32 reference, then the full model vs the bf16 reference
target\release\scribe_tune_check dump --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_L4.safetensors --layers 4 --out $R\p2\L4_native.safetensors
target\release\scribe_tune_check dump --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_full.safetensors --out $R\p2\full_native.safetensors
cd C:\Users\steph\dev\voice-lora
.venv\Scripts\python.exe ref\compare.py D:\llm-training\ref\p2\L4_native.safetensors D:\llm-training\ref\L4_fp32_a.safetensors --streams
```

`dump` writes the reference's keys (`loss`, `loss_f64`, `loss_sum`, `ntok`, `ce.{i}`, `logits.{i}`, `logit_pos.{i}`,
`hidden.{i}.emb/.{L}/.final`; hidden `[T, 4, 2048]`, loki-scribe's stream order = HF's) plus `*.meta.json` (times,
VRAM), runs the batch `--reps` times (default 2) and reports whether the forwards were bitwise identical.
`--start-from REF:L` starts every example at layer L+1 from REF's `hidden.{i}.{L}`. `probe --ref REF` applies each
layer once to REF's previous hidden state (single-layer bisection; REF needs `ref_step.py --hidden-layers all`).
`bench --len 2048` times a synthetic sequence (`LOKI_PROFILE=1`: time per op). `tokens` compares loki-scribe's chat
rendering with the batch's reference token ids. GPU subcommands take `D:\llm-training\gpu.lock` (`--no-lock` to skip).

## Results (2026-12-11, RTX 4090, IQ4_XS model, batch4, LoRA seed 1 r=16; dumps in `D:\llm-training\ref\p2\`)

| check | native | yardstick (reference bf16 vs fp32) |
|---|---|---|
| `--layers 4` loss vs `L4_fp32_a` (12.4599934) | 12.4587671, rel -9.8e-5; per example <= 5.5e-4 | rel 1.2e-4; <= 1.2e-3 |
| hidden layer 0 / 1 / 2 / 3 / final | relerr 7.6e-3 / 8.9e-3 / 1.2e-2 / 1.5e-2 / 2.7e-2 (emb bitwise) | 1.8e-2 / 2.0e-2 / 2.6e-2 / 3.2e-2 / 6.1e-2 |
| logits at dumped positions | relerr 7.4e-3 - 4.9e-2, cos >= 0.9988, top-1 4/4 | 2.9e-2 - 1.1e-1, top-1 0.75-1 |
| per-position CE | relerr 1.7e-3 | 3.7e-3 |
| single layer from fp32 ref input (`probe`) | layer update relerr 7.6e-3 - 1.9e-2 | (bf16 ref's own update error 1.8e-2 - 1.5e-1) |
| full model loss vs `full_bf16_a` (3.0123939) | 3.0476252, rel +1.17e-2; per example 5.918 / 2.394 / 2.786 / 2.852 vs 5.762 / 2.360 / 2.773 / 2.817 | chaotic model: ~1e-2 expected |
| full model per-position CE (240 trained) | Pearson 0.989, mean diff +0.035 ± 0.031 | own chaos (LoRA x1.01): Pearson 0.994, rms diff 0.36 |

Bisection of the full-model gap: started from the reference's own hidden state at layer 38 / 19 / 7 / 3 the loss is
off by +4.3e-4 / +4.2e-3 / +1.2e-2 / +2.1e-2. Single-layer probes over all 40 layers against the bf16 reference
show update cos >= 0.9944 with errors ~1% of the input state's norm (bf16-reference rounding noise; no outlier
layer). Against the fp32 reference the same probe gives 0.8-1.9%. So the gap is bf16 noise amplified by MoE
routing, as P1 also found.

Tokenization: loki-scribe's chat template + tokenizer (Qwen4, thinking off, the exact prompt loki-scribe sends at
inference) + reply + `<|im_end|>` + `\n` reproduces the batch's reference ids and masks token for token (4/4), and
all 6296 lines of the current `train.jsonl` (checked against Qwen's tokenizer through `prepare_data.py`'s logic).

Speed / memory (forward only, with LoRA, all 40 layers): 0.59-0.78 s per batch4 example (111-269 tokens), 1.27 s
for 2048 tokens (MoE ~55%, attention kernel ~12%, DeltaNet scan ~5%, chunked LM head + CE over 2047 rows 15 ms).
VRAM: model 17.48 GiB (pool); the forward adds 0.15 GiB at 269 tokens and 0.74 GiB at 2048 tokens (its scratch;
nothing else is allocated). Block inputs for 2048 tokens: 41 x 64 MiB = 2.56 GiB of pinned host RAM.

## The training step (`src/step.rs`, P4)

`Trainer::new(&model, max_rows, layers, AttnImpl)` allocates everything once; `Trainer::step(&set, &example, 1/N)` does
one example and accumulates its LoRA gradients into `set.g`; `step_batch(&set, &examples)` = the sum over the batch
(N = the batch's trained tokens, so the accumulated gradient is exactly dL/dθ of the reference's batch loss) and returns
the loss, per-example loss sums / token counts / CEs and the time per phase. The optimizer step is separate
(`set.grad_norm`, `set.step`, `set.zero_grads`: P3b). `loss_batch` is the loss alone (bitwise the step's).

Per example:
1. **Forward** (`Fwd::trunk`, the P2 forward without its head): before layer l its input streams [T, 8192] f32 go to
   pinned host memory, after it its MoE output [T, 2048] f32 (`BlockSink::block_output`; `TrainStore`).
2. **Head**: the `output_hc` mixer (`Bwd::hc_mix_fwd`), `head_bwd` (pass 1 = the loss, pass 2 = its gradient; no
   separate forward head), the head mixer's backward -> gradient of the trunk output.
3. **Layers K-1..0**: restore the input from the host, `Fwd::recompute` (PLE, hc_attn mixer, sequence mixer, combine,
   hc_ffn mixer: the forward's own code path and bits, attention through the LSE-writing variant; the MoE is not rerun,
   its output comes from the host), then: hc_combine_bwd (FFN) -> moe_bwd -> hc_mix_bwd(hc_ffn, res_mid) ->
   hc_combine_bwd (mixer) -> output projection `linear_bwd` -> `GdnBwd` / `AttnBwd` -> input projections `linear_bwd`
   (LoRA grads) -> hc_mix_bwd(hc_attn) -> (layer 1) PLE rerun for res_after_ple, `ple_project` for key / value, `ple_bwd`.

**Saved vs recomputed.** Saved (host, per example): every block input and every MoE output: 41 x 64 MiB + 40 x 16 MiB =
3.19 GiB pinned at T = 2048. Saving the MoE output (exact, cheap to copy) lets the recompute skip the MoE forward, the
most expensive part of a block. The recompute leaves the mixer intermediates in the forward's scratch (`Fwd::recompute`
documents where) plus copies in `Keep` (DeltaNet conv output, pre-gate attention output, the projections' bf16 inputs,
mixer output and inject weights). `--verify-recompute` checks per layer that res_mid + 2σ(inj)·MoE output equals the
next saved block input **bitwise** (it does, for every layer, both attention kernels).

**Memory** (T = 2048, VRAM beyond model + LoRA set): trunk-only forward scratch 0.59 GiB (no LM-head logit chunk),
P3b fixed scratch 0.17, **one shared arena 0.50** (P3b's per-op arena + AttnBwd + GdnBwd scratch, which never run at
the same time), `Keep` 0.10, gradient / restore buffers 0.30: **1.66 GiB**, nothing allocated per step except the
MoE's small row lists. Pool peak 19.38 GiB with the 17.48 GiB model and the 0.24 GiB LoRA set (130 targets, r = 16, f32
params + grads + Adam moments + bf16 copies); whole card 22.97 GiB with the desktop's ~1.5 GiB.

**Attention kernel.** `AttnImpl::Exact` (default): the forward runs `k_attn_prefill`, the recompute
`k_attn_prefill_lse` (bit-identical output + LSE). `AttnImpl::TensorCore`: both run `attn_fwd_lse_tc`. Both are within
the reference yardstick (table below); tc saves 0.27 s per 2048-token step (7%). Exact is the default because it is the
P2-verified forward; tc is a verified option.

**Determinism**: bitwise identical losses and gradients across runs (batch4 and 2048 tokens, both kernels).

### Running the P4 checks

```powershell
$M = "C:\Users\steph\bin\models\MouseWurX\Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf"
$R = "D:\llm-training\ref"
# gradients in the reference's format (grad.blk.{L}.{tensor}.lora_a/_b, loss, loss_sum, ntok), 2 reps (determinism)
target\release\scribe_tune_check grads --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_L4.safetensors --layers 4 --out $R\p4\L4_exact.safetensors --verify-recompute
target\release\scribe_tune_check grads --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_full.safetensors --out $R\p4\full_exact.safetensors
#   --attn tc; --start-from REF:L (start at layer L+1 from REF's hidden.{i}.{L}); --perturb EPS --save-lora FILE
# directional derivatives (frozen routing by default; --routing free for the router's own choice)
target\release\scribe_tune_check dd --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_L4.safetensors --layers 4
target\release\scribe_tune_check dd --model $M --batch $R\batch4.safetensors --lora $R\lora_seed1_full.safetensors --json $R\p4\dd_full.json
# timing / VRAM / determinism at 2048 tokens
target\release\scribe_tune_check step-bench --model $M --lora $R\lora_seed1_full.safetensors --len 2048
cd C:\Users\steph\dev\voice-lora
.venv\Scripts\python.exe ref\compare.py $R\p4\L4_exact.safetensors $R\L4_fp32_a.safetensors --per-tensor
```

### P4 results (2026-12-11, RTX 4090; dumps, logs and `cmp_*.json` in `D:\llm-training\ref\p4\`)

**`--layers 4` vs `L4_fp32_a`** (LoRA grads, GGUF layout; yardstick = the reference's own bf16 vs fp32):

| kind | native exact: cos / relerr | native tc | reference bf16 vs fp32 |
|---|---|---|---|
| ALL | **0.99974 / 2.27e-2** | 0.99971 / 2.41e-2 | 0.99929 / 3.94e-2 |
| attn_k A / B | 0.99852 / 5.5e-2, 0.99874 / 5.1e-2 | 0.99842 / 5.7e-2, 0.99868 / 5.3e-2 | 0.99543 / 9.5e-2, 0.99474 / 1.03e-1 |
| attn_q A / B | 0.99962 / 2.8e-2, 0.99954 / 3.1e-2 | 0.99959 / 2.9e-2, 0.99950 / 3.2e-2 | 0.99893 / 5.0e-2, 0.99852 / 5.7e-2 |
| attn_v A / B | 0.99988 / 1.6e-2, 0.99984 / 1.8e-2 | 0.99984 / 1.8e-2, 0.99981 / 1.9e-2 | 0.99965 / 3.1e-2, 0.99955 / 3.4e-2 |
| attn_output A / B | 0.99990 / 1.4e-2, 0.99991 / 1.5e-2 | 0.99988 / 1.6e-2, 0.99990 / 1.5e-2 | 0.99967 / 2.9e-2, 0.99972 / 2.9e-2 |
| attn_qkv_gate A / B | 0.99937 / 3.5e-2, 0.99939 / 3.5e-2 | 0.99923 / 3.9e-2, 0.99930 / 3.7e-2 | 0.99871 / 5.3e-2, 0.99849 / 5.7e-2 |
| ssm_beta_alpha A / B | 0.99889 / 4.8e-2, 0.99895 / 4.6e-2 | 0.99876 / 5.0e-2, 0.99886 / 4.8e-2 | 0.99730 / 7.4e-2, 0.99702 / 7.7e-2 |
| ssm_out A / B | 0.99980 / 2.0e-2, 0.99979 / 2.1e-2 | 0.99978 / 2.1e-2, 0.99976 / 2.2e-2 | 0.99949 / 3.3e-2, 0.99935 / 3.7e-2 |

Per tensor (exact): worst blk.1.ssm_beta_alpha (cos 0.9979, rel 6.6e-2), every layer 0-3 tensor >= 0.9979. Loss
12.4587671 (rel -9.8e-5, = P2's forward). A first run had layer 0 at cos 0.17-0.84: the PLE key buffer is overwritten
by the forward's conv input, fixed by recomputing key / value with `ple_project`.

**Full model vs `full_bf16_a`**: loss 3.0476252 (+1.17%, = P2's forward); grads cos 0.853, relerr 0.56 (per kind
0.76 (attn_k) - 0.88; per layer 0.75-0.99, better toward the head). This is the model's chaos, quantified:

| comparison (all 130 tensors pooled) | cos | relerr |
|---|---|---|
| reference vs reference with LoRA x (1 + 1e-3 N(0,1)) | 0.853 | 0.535 |
| native vs native with the same perturbed LoRA | 0.896 | 0.454 |
| **native vs reference** | **0.853** | 0.558 |
| native vs reference, both with the perturbed LoRA | 0.799 | 0.660 |

A 1e-3 relative LoRA perturbation (true gradient change ~1e-3) moves the reference's loss by +1.3% and its gradient as
far from itself as the native gradient is from it; per layer group (0-9 / 10-19 / 20-29 / 30-39) native vs reference
0.818 / 0.829 / 0.873 / 0.952 against the reference's self-sensitivity 0.840 / 0.831 / 0.856 / 0.950. Bisection by
starting the native step from the reference's own hidden state (`--start-from full_bf16_allhidden:L`): layer 39's
grads from the reference's layer-38 state agree at **cos 0.9996, rel 2.8e-2** (full run: 0.957); layers 31-39 from
layer 30: 0.9958; 20-39 from 19: 0.970; 8-39 from 7: 0.857. So per layer the backward matches the reference to the
L4 level; the full-model gap is forward-state divergence amplified by MoE routing.

**Directional derivatives** (`dd`): the loss at p + k·e0·d, k = -8..8, e0 so that the outer points move the loss by
0.08 along <g,d>; slope of a cubic least-squares fit vs <g,d>; pass within max(5%, 3 standard errors of the fitted
slope, from the fit residuals). The top-8 expert choice is piecewise constant (the gradient treats it as fixed), so the
default **replays the step's routing** (`Route::Replay`, `k_router_fixed`, bitwise the router at p0), making the loss
smooth. Max relative error (16 directions each: gradient, 7 target kinds, A only, B only, single layers first / middle
DeltaNet / middle attention / last, 2 random reweightings of g):

| run | max error over the 16 directions | typical |
|---|---|---|
| L4, frozen routing (`--points 4`) | 5.0e-2 (ssm_beta_alpha, limit 7.2e-2 from its standard error), attn_k 3.7e-2 | gradient 3.4e-3, layers 0/2/3 1.9e-3 / 1.7e-3 / 3.9e-3 |
| full, frozen routing (`--points 8`) | 4.2e-2 (lora_b only), attn_output 3.8e-2 | gradient 6.9e-4, layers 0/20/23/39 3.8e-3 / 4.7e-4 / 2.2e-3 / 1.7e-3 |
| full, free routing, two-point (dL 0.02 / 0.08, tune_check style) | 10 of 16 over 5% | gradient direction 74% off at dL 0.02, 2% at 0.08 |

Free routing on the full model is not a usable check: a 1e-3 LoRA perturbation already moves the loss by ~0.01-0.03
through routing flips, the same size as the FD signal (L4, with 4 MoE layers, passed it at 5%). With frozen routing the
residual noise (fit standard error ~1-2% of the slope on the full model, 0.03% on L4) comes from bf16 rounding of the
LoRA casts and activations through 40 layers; tolerance 5% (tune_check's bf16 tolerance), widened to 3 standard errors
where the measured noise is larger. A pure Gaussian direction (cos(g, d) ~ 0.001) is reported for information only.

**Speed** (warm, exact attention; forward / head / recompute / backward):

| example | fwd | head | recompute | bwd | total |
|---|---|---|---|---|---|
| batch4 (111-269 tokens), per example | 0.61-0.79 s | 0.016 s | 0.08-0.11 s | 1.14-1.46 s | 1.84-2.37 s (8.56 s / batch) |
| synthetic 2048 tokens (1024 trained) | 1.29 s | 0.03 s | 0.60 s | 1.87 s | **3.79 s** (tc: 3.52 s) |

The backward is dominated by `moe_bwd`'s per-expert loop (for short sequences ~256 experts with a few rows each, ~30
ms/layer regardless of T; a grouped GEMM would help most), then the forward's MoE. Reference (Unsloth, bf16, offload):
9-10 s per warm batch4 step.

## The training loop and CLI (`loki-scribe-tune`, P5: `src/cli.rs`, `src/data.rs`, `src/plan.rs`, `src/gguf_out.rs`)

loki-tune's design on this engine. `loki-scribe-tune --help` is the full reference (INPUTS / TRAINING / RUN FOLDER /
CHECKPOINTS AND RESUMING / OUTPUT / GPU / EXAMPLES); the agent skill is `.claude/skills/loki-scribe-tune/SKILL.md`.

- **Data** (`data.rs`): chat JSONL files or `-`, one `{"messages": [system?, user, assistant]}` per line, rendered with
  loki-scribe's `chat::prompt` (Qwen4, thinking off) + reply + `<|im_end|>` + `\n`, mask on reply + `<|im_end|>` (P2's
  verified rendering). Examples over `--max-tokens` (default = max 2048) are dropped and counted (lines listed in
  run.json), never truncated; malformed lines are an error with the line number. The lines are copied to
  `RUN/data/*.jsonl` (FNV-64 in run.json, checked on resume), so a run resumes on its own data even if the source is
  rebuilt. Tokenizing all 6655 lines takes 0.4 s (all cores).
- **Model**: `--model` (or `$LOKI_SCRIBE_TUNE_MODEL`) through loki-scribe's `models::resolve_model` (path, name in the
  model folders, HF `publisher/repo:QUANT`); must be `qwen4exp`. No built-in default: loki-scribe's default model is a
  Qwen3.8 (not trainable here) and the LoRA belongs to the exact file it is used with. Loaded once through
  `Engine::load_on` (a 6-line loki-scribe addition: `Engine::load` on a given device) so the same resident model serves
  training (`Trainer` borrows `&Qwen4Model`) and previews (`Engine::run`).
- **Plan** (`plan.rs`): epochs are seeded Fisher-Yates permutations of the kept examples; optimizer step s trains on
  micro-steps s*batch .. s*batch+batch-1 (batches may straddle epochs). Steps = ceil(epochs * kept / batch) unless
  `--steps`. lr: linear warmup (step+1)/warmup (default ceil(3%)), then cosine (default) / linear to `--min-lr` x lr, or
  constant. Step = zero_grads -> `Trainer::step_batch` (loss = mean CE over the batch's reply tokens, so no extra
  1/batch) -> `grad_norm` -> clip factor min(1, clip/|g|) as AdamW's gscale -> `LoraSet::step(lr, wd, step+1, gscale)`.
  NaN guard: a non-finite loss or gradient skips the update (logged `"skipped": true`); 5 in a row abort.
- **Validation**: at step 0, every `--val-every` (default = `--save-every`) and at the end: `Trainer::loss_batch` over
  the val set or `--val-max N` evenly spaced examples: Σ reply-token CE / Σ reply tokens.
- **Previews**: at step 0 (base model) and every checkpoint: greedy replies (thinking off, `--preview-tokens`) to
  `--previews N` (default 3) evenly spaced val prompts with their system prompt, on the same loaded model through
  loki-scribe's engine, with the checkpoint file loaded by loki-scribe's own LoRA loader (`set_loras`, what
  `loki-scribe --lora` does), then `set_loras([])`, `drop_scratch`, `LoraSet::install` again. The trainer is dropped
  for the preview and rebuilt after (its ~0.5-1.7 GiB VRAM + pinned memory; ~2 s). Written to `samples/step-NNNNNN.md`
  with the prompt and the reference reply.
- **Run folder / checkpoints / resume / STOP / Ctrl-C / --json / exit codes**: exactly loki-tune's (see --help). The
  checkpoint LoRA is bf16 in the plan's format with metadata `lora_alpha`, `rank` and the `loki` record (`format`,
  `base_model` + path + bytes, `arch`, rank, alpha, targets, lr, schedule, batch, step/steps/epochs, seed, examples,
  dropped, token counts, data inputs, loss (EMA), val_loss, `system_prompt` (the most common training system prompt),
  `chat_template`, `meta`); `state.safetensors` = f32 params + Adam m/v + `loki_scribe_tune` {step, avg, loss,
  val_loss, ...} (the EMA continues exactly on resume). `--gpu-lock FILE` / `$LOKI_GPU_LOCK`: wait, hold, delete (also
  on a second Ctrl-C). Usage errors exit 2, runtime 1, stopped 130.
- **GGUF adapter** (`gguf_out.rs`, `--gguf` / `--to-gguf FILE`): GGUF v3, `general.architecture` (the base's),
  `general.type=adapter`, `adapter.type=lora`, `adapter.lora.alpha`, tensors `blk.N.X.weight.lora_a` (ne [K, r]) /
  `.lora_b` (ne [r, N]) F32, 32-byte aligned.
- **Time estimate** (`--dry-run`, run.json `estimate`): per example a piecewise-linear function of its length fitted
  to measured step times, plus validation and previews.

### P5 results (2026-12-11, RTX 4090 with ~3.6 GB used by the desktop, IQ4_XS model; runs in `D:\llm-training\runs\p5\`)

| check | result |
|---|---|
| 1. first step of the CLI vs the library called directly (`scribe_tune_check loop-check`, 8 examples, seed 0) | loss 3.7467734204 and grad norm 0.8264282287 bitwise equal; all 14,284,800 LoRA gradients (from `--dump-grads`) bitwise equal; after AdamW, params / adam_m / adam_v bitwise equal to `checkpoints/step-000001/state.safetensors` |
| 2. overfit 8 examples, 50 steps, batch 8, lr 5e-4 constant (warmup 5) | loss 3.747 (step 1) -> 2.905 (5) -> 1.607 (10) -> 0.441 (15) -> 0.039 (20) -> 0.0062 (25) -> 0.0018 (40) -> 0.0011 (50); val (same 8) 3.747 -> 1.299 (10) -> 0.0168 (20) -> 0.0014 (50) |
| 2b. that LoRA in `loki-scribe --lora` (release build, `--system` = training system prompt, `--temp 0`) | reproduces the memorised reply of example 1 character for character (incl. its double space); the base model writes a different reply. The in-process previews at step 50 reproduce both preview prompts verbatim too |
| 2c. `--gguf` adapter in llama.cpp (`llama-server --lora overfit8.gguf`, raw loki-scribe prompt, temperature 0) | scale 1: the memorised reply verbatim; scale 0: a base-model reply |
| 3. resume exactness: 6 steps (batch 3 over 8 examples: batches straddle epochs; clipping at 0.8 active; cosine; previews + validation) uninterrupted vs STOP file at step 2 (exit 130) + `--resume` | checkpoints 3 and 6: state.safetensors (params + Adam m, v) and the LoRA file bitwise equal; every logged loss, grad norm, lr and EMA identical |
| 4. real data, default recipe (batch 8, lr 1e-4, cosine, warmup 24 of 786), 31 steps | step loss mean 3.465 (steps 1-10) -> 3.306 (11-20) -> 3.163 (21-31); **val loss (all 359) 3.0831 -> 2.5766 at step 30**; 17.59 s/step (15.9-19.7), 104 tokens/s (1825 tokens per step); full validation 244-280 s; previews 4.5 s (3 x up to 300 tokens); GPU pool peak 19.38 GiB (model + LoRA set 17.72), whole card 23.12 GiB of 23.99 with the desktop's 3.6 GB; pinned host 3.18 GiB (2041-token trainer) |
| 5. `--dry-run` on train.jsonl + val.jsonl | 0.4 s: 6296 lines, 6286 kept, **10 over 2048 tokens dropped** (longest 4165); tokens per example min 82 / median 182 / mean 229 / p90 399 / p99 793 / max 2041; 1,441,639 tokens, 313,763 trained; 97% share the comment system prompt; val 359 kept (17,698 trained tokens); 786 steps; estimate 17.6 s/step, 3h50m training, ~4h34m with 9 validations and previews |

Projection for one epoch of the voice data with the defaults: 786 steps x 17.6 s = 3h50m of training + 9 full
validations (~4.3 min each) + previews ~ **4.5 h** (Unsloth NF4 baseline: ~90 s per 8-example step, ~20 h). The early
greedy previews (step 30, peak lr) are generic and repetitive while the val loss already dropped; judge later checkpoints.
loki-scribe's own checks after its `Engine::load_on` addition: `scribe_check lora MODEL step-30-LoRA zero-B-LoRA`: all
passed (B = 0 / scale 0 bit-identical, paths agree, MTP drafting == plain decoding with the LoRA).

Not done: multi-turn conversations (one user turn per line; others are an error), validation-loss based early
stopping (pick a checkpoint by hand), previews with sampling (greedy only), tc attention untested in the loop (P4
verified the kernel).

## For P3 / P4 (P2 notes)

Per block (recomputed from its saved input), the backward needs: the hc mixers' normed streams, low-rank pre-SiLU
values, gate pre-sigmoid and inject weights (cheap to recompute); DeltaNet: `attn_qkv_gate` output (q,k,v pre-conv and
z), conv output before/after L2 norm, g and beta, the per-head gated-RMSNorm input `o`, and the recurrent state
(`k_gdn` is a sequential scan: keep S every 64 tokens and recompute inside chunks, or a chunked form); attention:
q after norm/RoPE (f32), K/V (bf16), the attention output before the gate, the gate pre-sigmoid, and the softmax LSE
(`k_attn_prefill` does not emit it: needs an LSE-writing variant, causal, GQA 16/2, head dim 256); MoE: router ids /
renormalized weights, per expert the gate|up GEMM output and silu·mul, shared expert g/u and its sigmoid gate (dX
through the frozen experts needs dequantized W^T per expert); PLE: key, value, the gate scalar, the conv input;
every LoRA'd linear: its bf16 input x and t = x A^T. Head: logits are recomputed per chunk from the head input and the
saved lse (dlogits = softmax - onehot, masked / N). The MoE's per-expert loop dominates time and will dominate the
backward too (a grouped GEMM would help).
