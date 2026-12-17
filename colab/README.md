# Colab QLoRA training for ecom-lora-v2.1

This directory contains a Colab port of the local MLX training path. The local
MLX 4-bit model is **not** uploaded or used in Colab. Colab downloads
`google/gemma-4-E4B-it` and trains a PEFT LoRA adapter with 4-bit QLoRA; the
notebook then converts that adapter to the MLX adapter format used here.

## Files to upload

Create this folder in Google Drive:

```text
/content/drive/MyDrive/local_llm_studio/ecom_v21_colab/data/
```

Upload these files there:

| File | Why |
| --- | --- |
| `data/datasets/ecom-lora-v2.1/train.jsonl` | 5,000 training rows (36 MB) |
| `data/datasets/ecom-lora-v2.1/validation.jsonl` | 1,000 validation rows (7.2 MB) |
| `models/pretrained/gemma-4-e4b-it-4bit/chat_template.jinja` | Optional but recommended: forces the same chat template used to build the dataset |

Then upload/open the generated notebook:

```text
colab/finetune_ecom_lora_v21.ipynb
```

The notebook is preconfigured for a fresh one-epoch full run: all 5,000 training
rows, 5,000 steps, and no config edits. It writes
`ecom-lora-v2.1-colab-full-v2/`, a compact `-peft` backup, and the `-mlx` folder.

`colab/requirements-colab.txt` is optional: the notebook's install cell already
contains the packages. `colab/tool_data.py` is embedded in the notebook and
does not need to be uploaded. `colab/convert_peft_to_mlx.py` is for local use if
you download the PEFT adapter instead of converting inside Colab.

Do **not** upload the local 4-bit MLX model, `data/store.db`, or the dataset
test/held-out splits for this training run.

## Steps

1. Make sure your Hugging Face account has access to `google/gemma-4-E4B-it`.
2. If the model is gated for your account, accept its license, then add a
   Colab secret named `HF_TOKEN` or run the optional `notebook_login()` cell.
   If you already have access, skip this.
3. Upload the data files above to Drive, and open the notebook in Colab.
4. Set **Runtime → Change runtime type → GPU**. An A100 40 GB is recommended;
   a free T4/16 GB is likely too small for the ~4k-token sequences.
5. Run the notebook from the top. No configuration edits are required.
6. The notebook writes both adapters to
   `/content/drive/MyDrive/local_llm_studio/ecom_v21_colab/output/`:

   - `ecom-lora-v2.1-colab-full-v2/` — PEFT adapter
     (`adapter_model.safetensors`, `adapter_config.json`)
   - `ecom-lora-v2.1-colab-full-v2-peft/` — compact adapter-only backup made
     before conversion, containing the same two PEFT files
   - `ecom-lora-v2.1-colab-full-v2-mlx/` — MLX adapter
     (`adapters.safetensors`, `adapter_config.json`)

7. Download the `*-mlx` folder and copy it to the local repository under
   `models/finetuned/<name>/`. Evaluate it with the local harness:

```bash
python -m studio tool-eval \
  --adapter models/finetuned/ecom-lora-v2.1-colab-full-v2 \
  --ids ecom_v21_0807 ecom_v21_3871 ecom_v21_0202 ecom_v21_1716 \
  --max-new-tokens 512 \
  --report reports/tool-call-eval-ecom-lora-v2.1-colab-full-v2.json
```

The PEFT adapter is saved before conversion. If the Colab conversion fails, the
`-peft` backup is still intact; download it and convert locally without
retraining:

```bash
python colab/convert_peft_to_mlx.py \
  --peft-dir /path/to/ecom-lora-v2.1-colab-full-v2-peft \
  --out-dir models/finetuned/ecom-lora-v2.1-colab-full-v2 \
  --iters 5000 --max-seq-len 8192
```

## What the notebook does

- Parses `messages` + `tools` and masks system/user text and tool responses.
- Supervises assistant tool calls, assistant content, and turn-end tokens.
- Renders prompts with `enable_thinking=False`, matching local serving. Without
  the explicit flag the Gemma template injects `<|think|>`, so the adapter learns
  to emit reasoning blocks that the serving prompt never asks for.
- Targets the last 8 language layers (34-41) and the same seven linear leaves as
  the local MLX adapter: `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`,
  `per_layer_input_gate`, `per_layer_projection`.
- Trains with PyTorch + PEFT QLoRA, 4-bit bitsandbytes, gradient checkpointing,
  batch size 1, and effective learning rate `2.5e-5` (PEFT scaling `20/8`).
- Converts PEFT's `lora_A`/`lora_B` tensors (transposed) into MLX's
  `lora_a`/`lora_b` layout and writes an MLX-compatible `adapter_config.json`.
  The exported MLX `scale` is PEFT's `lora_alpha / rank` (or `/ sqrt(rank)` for
  rsLoRA), because MLX applies `scale` directly while PEFT applies that ratio.

## L4/A100 memory notes

- **Liger is installed but disabled by default** (`USE_LIGER = False`). The
  current `liger-kernel` release raises a `TypeError` on
  `Gemma4ForConditionalGeneration` because its output class does not accept
  `image_hidden_states`. Enable it only after verifying a newer Liger build
  supports this multimodal output.
- With Liger disabled, the notebook uses `ChunkedLossTrainer`. It avoids the
  forward `logits.float()` allocation, but it does **not** remove the full
  logits gradient during backward.
- On **A100 40 GB**, use `MAX_SEQ_LEN = 8192` (all 5,000 rows; actual max is
  4,184) and the chunked-loss fallback. If it still OOMs, use 4096 (skips 6
  rows).
- On **L4 24 GB**, use `MAX_SEQ_LEN = 2048`; even then the chunked-loss fallback
  may OOM in backward. Free the unused vision/audio towers (~0.88 GiB) or use
  A100/E2B.
- Always restart the Colab runtime after an OOM before rerunning; PyTorch can
  retain allocated GPU memory.

### Accelerate output-fp32 OOM

`TrainingArguments(bf16=True)` makes Accelerate wrap the model forward with
`convert_outputs_to_fp32`. That converts the full output logits to float32
before the loss runs, which defeats the chunked-loss memory saving and can OOM
at `accelerate/utils/operations.py: convert_to_fp32`. The notebook now sets
`bf16=False, fp16=False` in `TrainingArguments` while keeping the model and
4-bit compute dtype in bfloat16. The chunked loss then sees bf16 logits and
upcasts only 256-token chunks.

## Validation status

The local mask logic, target-layer/module selection, PEFT key format, and
PEFT→MLX tensor conversion were validated against a tiny Gemma 4 model and the
existing `ecom-lora-v2.1-smoke` adapter. The full Colab GPU run is run by the
user on an NVIDIA GPU.

## Caveats

- The Colab notebook evaluates sequence loss only. Tool-calling behavior still
  needs the local `tool-eval` harness.
- Colab sessions can expire. Checkpoints are saved in `OUTPUT_DIR`.
- If the model or target-module check fails, confirm `transformers`, `peft`, and
  `bitsandbytes` installed successfully and restart the Colab runtime.
