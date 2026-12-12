---
name: loki-scribe-tune
description: Train text LoRAs for Qwen4 GGUF models (Qwen4-35B-A3B, e.g. the user's uncensored IQ4_XS file) on chat JSONL with the local loki-scribe-tune CLI (Rust/CUDA, trains directly on the quantized GGUF, no Python/Unsloth/PEFT). Use when the user wants to fine-tune / LoRA-train Qwen4 on conversations or their own writing (a "voice" LoRA), check a dataset's token counts and the training time (dry run), watch or compare checkpoints, validation loss and preview replies, continue / extend / branch a run, or convert the LoRA for llama.cpp. The LoRA loads in loki-scribe --lora.
---

# loki-scribe-tune: chat JSONL in, Qwen4 LoRA out

`loki-scribe-tune` trains a LoRA on the attention projections of a frozen, still-quantized Qwen4 GGUF (qwen4exp:
Qwen4-35B-A3B) on the local RTX 4090 (24 GB), with loki-scribe's own engine, chat template and tokenizer, so the
LoRA sees exactly the prompts `loki-scribe` builds at inference. One run = one folder with checkpoints, validation
loss, preview replies and exact resume.

## 0. Before running
- Source: `C:\Users\steph\dev\loki\tools\loki-scribe-tune` (`cargo build --release`; binary
  `target\release\loki-scribe-tune.exe`, or the installed copy on PATH if there is one).
- ALWAYS read `loki-scribe-tune --help` first (INPUTS / TRAINING / RUN FOLDER / CHECKPOINTS AND RESUMING / OUTPUT).
- The GPU must be free for the whole run (hours for a real dataset): check `nvidia-smi`, close LM Studio / Ollama /
  a resident loki-scribe / games, and ask the user before starting. The model takes ~17.7 GiB, training ~0.5-1.7 GiB
  more; with a heavy desktop (>3.5 GB already used) it may not fit. `--gpu-lock FILE` waits for and holds a lock file
  if other agents share the GPU (e.g. `D:\llm-training\gpu.lock`).
- `--model` is required (or `$LOKI_SCRIBE_TUNE_MODEL`): the GGUF the LoRA will be used with. The user's:
  `C:\Users\steph\bin\models\MouseWurX\Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf`.

## 1. Data
One `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}` per line (system
optional, one turn). Loss only on the assistant reply (+ `<|im_end|>`), thinking off. Examples over 2048 tokens are
dropped and counted (`--max-tokens` lower), never truncated. The user's voice dataset: `D:\llm-training\train.jsonl` /
`val.jsonl` (6296 / 359 lines; 10 train lines are over 2048 tokens).

## 2. Plan, then train
```
loki-scribe-tune --dry-run D:\llm-training\train.jsonl --val D:\llm-training\val.jsonl -m MODEL -o D:\llm-training\runs\voice-v1 --name voice-v1
#   -> counts, dropped, token stats, the time estimate; RUN/run.json
loki-scribe-tune --resume D:\llm-training\runs\voice-v1      # train (Ctrl-C once or a STOP file: checkpoint + exit 130)
```
Defaults (the voice-lora recipe: a light touch): rank 16, alpha 16, lr 1e-4, batch 8 (accumulation), 1 epoch, 3%
warmup + cosine to 0, wd 0, clip 1.0, all 130 attention projections, checkpoints + validation every 100 steps, 3 preview
replies per checkpoint. Speed on the voice data: ~17.6 s per 8-example step (short comments, ~230 tokens each), about
4.5 h per epoch including validation (val loss 3.08 -> 2.58 after 30 steps); 2048-token examples cost ~3.8 s each. Change only what the user asks for;
`--epochs 2` if replies come out generic, lower `--lr` if everything comes out short.

## 3. Judge checkpoints
- `RUN/log.jsonl`: per step `loss`, `avg` (EMA), `lr`, `grad_norm`; lines with `val_loss` at each validation. The
  validation loss is the number to watch (mean over reply tokens of the fixed val subset); stop or pick an earlier
  checkpoint when it turns up.
- `RUN/samples/step-NNNNNN.md`: greedy replies to fixed validation prompts next to the real reply (`step-000000` = base
  model). Read them: does it sound like the person, follow `Length: about N words`, stay on topic?
- Try a checkpoint: `loki-scribe --model MODEL --lora RUN\checkpoints\step-000300\NAME-step000300.safetensors --system
  "<the training system prompt>" -p "<a prompt in the training layout>"` (the system prompt is in run.json
  `train.system_prompt` and in the LoRA's `loki` metadata). `FILE:0.8` weakens it.

## 4. Continue, extend, branch
- `--resume RUN` continues from the latest checkpoint (exact: bitwise the uninterrupted run); `--epochs 2` / `--steps N`
  extends a finished run.
- `--resume RUN\checkpoints\step-000300` branches into `RUN-from300` (original untouched).
- On resume only training settings change (`--steps --epochs --lr --warmup --schedule --min-lr --save-every --val-every
  --val-max --previews --preview-tokens --weight-decay --grad-clip --attn`); data, model, rank, alpha, targets, batch,
  seed and max tokens belong to the run.

## Output
stdout: the final LoRA path (`RUN/NAME.safetensors`), the last checkpoint when stopped (exit 130), run.json with
`--dry-run`. `--json`: one object (`lora`, `checkpoints`, `samples`, `loss`, `val_loss`, `secs_per_step`, `tokens_per_s`,
`vram_peak_gib`, `pinned_gib`). stderr: `step i/n loss .. avg .. lr .. grad .. s/step eta .. tok/s` lines. The LoRA:
safetensors in GGUF tensor layout (`blk.N.NAME.lora_a/_b`, bf16) with a `loki` record (base model, rank, alpha, steps,
data, loss, val loss, system prompt). `--gguf` (or `--to-gguf FILE -m MODEL`) also writes a llama.cpp LoRA adapter.
