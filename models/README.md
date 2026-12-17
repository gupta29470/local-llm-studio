# Model files

Model weights and adapters are not committed to this repository.

## Base model

Download [`mlx-community/gemma-4-e4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit)
and place the files here:

```text
models/pretrained/gemma-4-e4b-it-4bit/
```

## Fine-tuned adapter

The app reads the active adapter name from `models/finetuned/ACTIVE_ADAPTER`.
Place the matching MLX-format adapter directory under `models/finetuned/`:

```text
models/finetuned/ecom-lora-v2.1-colab-full/
  adapter_config.json
  adapters.safetensors
```

To use a different adapter, pass `--adapter models/finetuned/<name>` to
`python -m studio serve`. To run the Base general-chat mode without an
adapter, pass `--no-adapter`.
