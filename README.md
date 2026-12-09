# Nyay-LLM

QLoRA fine-tune of Qwen 2.5 7B Instruct on Indian legal question-answer pairs. Training and the GGUF export run on a free Google Colab Tesla T4. The code stays in this repo. The Q4_K_M weights are on the Hub: [Pravincoder/nyay-llm-7b-gguf](https://huggingface.co/Pravincoder/nyay-llm-7b-gguf). The LoRA adapter is [Pravincoder/qwen2.5-7b-indian-legal-lora](https://huggingface.co/Pravincoder/qwen2.5-7b-indian-legal-lora). Ollama serves the GGUF on Windows or macOS.

This is a study aid for reading statutes, constitutional provisions, and court procedure in plain language. It is not a lawyer and it is not legal advice.

## Results

Same 20 held-out prompts scored on this Windows machine, 8 December 2026. Ollama tags: `qwen2.5:7b` then `nyay-legal-7b`, each model finished all 20 before the other was loaded. Greedy decoding, up to 192 new tokens. The reference is the dataset answer. The prompt includes the source passage, so this measures grounded overlap, not open-book legal reasoning without a text.

Ollama was on CPU for this machine (`size_vram` 0 on the earlier nyay-only run). This pass does not read GPU memory. The 50-prompt T4 comparison, base with the adapter off versus the adapter on, is still the Colab notebook's job.

Status: `complete` · Hardware: Windows AMD64, Ollama, CPU · Prompts: 20

| Metric | Base `qwen2.5:7b` | `nyay-legal-7b` |
| --- | ---: | ---: |
| ROUGE-L | 0.262 | 0.705 |
| Tokens/sec | 3.10 | 3.08 |
| Peak VRAM (GB) | not measured (CPU) | not measured (CPU) |

Five side-by-side answers are in `artifacts/eval_results.json` under `comparisons`. The fine-tune's higher ROUGE-L comes from shorter answers that track the reference wording. The base model often states the same point and then keeps explaining, which lowers overlap even when the substance matches the passage. Several nyay scores are high because the gold answer is a short sentence that also appears in the passage, and the model repeats it. That is overlap with the reference, not a check that a citation is real.

## Hardware

| Stage | Machine | Precision | Output |
| --- | --- | --- | --- |
| QLoRA SFT and GGUF export | Colab Tesla T4, 16 GB, Turing sm_75 | FP16, 4-bit NF4 base | LoRA adapter (~160 MB) and `Q4_K_M` GGUF (~4.4 GB) |
| Inference and ROUGE scripts | Windows or macOS, Ollama | GGUF | Speed follows whatever GPU Ollama can see |

The notebook forces `fp16=True` and `bf16=False`. Tesla T4 does not implement BF16.

## Method

- Base weights: `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (NF4, about 5.5 GB instead of about 14 GB in fp16).
- Adapter: QLoRA rank 16, alpha 16, dropout 0, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Trainer: TRL `SFTTrainer`, effective batch size 8 (`2 × 4`), `adamw_8bit`, learning rate `2e-4`, cosine decay, 15 warmup steps.
- Step guardrail, applied to the formatted train split:
  - more than 10,000 rows → `max_steps=600`
  - 3,000–10,000 rows → 1 epoch
  - under 3,000 rows → 3 epochs
- Prompts use Qwen 2.5 ChatML (`<|im_start|>` / `<|im_end|>`). Rows longer than 2,048 tokens are dropped so answers are not cut mid-sentence.
- Loss is masked to the assistant span when Unsloth's `train_on_responses_only` import is available.

Hyperparameters live in [`configs/train_config.yaml`](configs/train_config.yaml). The Colab notebook reads that file when it is uploaded, and otherwise uses a copy embedded in the notebook.

## Data

Primary corpus: [`Prarabdha/indian-legal-supervised-fine-tuning-data`](https://huggingface.co/datasets/Prarabdha/indian-legal-supervised-fine-tuning-data) (Apache-2.0).

| Column | Role |
| --- | --- |
| `context` | Source passage (judgment, statute, commentary) |
| `question` | Question about that passage |
| `response` | Grounded answer |

The published train split has **6,055,371 rows** and about **16 GB** of parquet across 33 shards. A Colab T4 session cannot download or format that. `dataset.max_rows` is **12,000**, which stays inside the first shard, then a deterministic 90/10 split (`seed=42`) caps validation at 200 rows. The slice is the leading prefix of the published split, so it is reproducible and it is not a uniform sample of all 6 million rows. Raise `max_rows` on a longer run or a larger GPU.

Each training user turn is the question plus the source passage. Gold answers in this corpus cite facts from that passage (case names, amounts, holdings). The sample question in `src/inference_local.py` has no passage. It is there to see how the merged model explains a general point, not to reproduce one row from the dataset.

Optional blend: set `dataset.extra_dataset_id` to `Pravincoder/Indian_traffic_law_QA` (about 200 `###Human` / `###Assistant` traffic-law rows). Leave it `null` for the default run.

`src/data_formatter.py` also accepts Alpaca (`instruction` / `input` / `output`), `question` / `answer`, `prompt` / `response`, and chat `messages`.

## Repository

```text
├── LICENSE
├── README.md
├── requirements.txt
├── configs/train_config.yaml
├── notebooks/01_unsloth_colab_t4.ipynb
├── src/data_formatter.py
├── src/evaluate.py
├── src/inference_local.py
├── deployment/Modelfile
└── artifacts/eval_results.json
```

`artifacts/*.gguf` is gitignored. The JSON template is tracked so the metric schema is visible before training.

## Reproduce

### 1. Colab T4 training

1. Upload `notebooks/01_unsloth_colab_t4.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Runtime → Change runtime type → **T4 GPU**.
3. Run the cells from the top through **Save the LoRA adapter**. Leave `RUN_GGUF_EXPORT = False`.
4. The notebook mounts Drive and writes checkpoints every 50 steps to `/content/drive/MyDrive/nyay-llm-checkpoints`. A disconnected session resumes from the latest `checkpoint-*` folder.
5. Download `eval_results.json` from that Drive folder into `artifacts/eval_results.json`.
6. Paste the table from `python src/evaluate.py --markdown` into the Results section above.

### 2. GGUF export (fresh Colab session)

GGUF quantization builds llama.cpp and needs the T4 machine's CPU RAM back. Restart the runtime first.

1. Runtime → Restart session.
2. In the last notebook cell, set `RUN_GGUF_EXPORT = True`.
3. Run the install cell, the GPU check, and the GGUF cell.
4. Download `unsloth.Q4_K_M.gguf` from Drive into `artifacts/unsloth.Q4_K_M.gguf`.

The LoRA adapter (~154 MB) is published at [Pravincoder/qwen2.5-7b-indian-legal-lora](https://huggingface.co/Pravincoder/qwen2.5-7b-indian-legal-lora). The notebook can push that repo again when `HF_TOKEN` is set in the Colab secrets. The notebook never writes a token into the repo.

### 3. Local inference (Windows or macOS)

The published GGUF is [Pravincoder/nyay-llm-7b-gguf](https://huggingface.co/Pravincoder/nyay-llm-7b-gguf). With [Ollama](https://ollama.com/download) installed:

```bash
ollama run hf.co/Pravincoder/nyay-llm-7b-gguf
```

To use the client in this repo, download the file into `artifacts/` (the name the Modelfile expects is `unsloth.Q4_K_M.gguf`):

```bash
huggingface-cli download Pravincoder/nyay-llm-7b-gguf Qwen2.5-7B-Instruct.Q4_K_M.gguf --local-dir artifacts
```

Then rename `artifacts/Qwen2.5-7B-Instruct.Q4_K_M.gguf` to `artifacts/unsloth.Q4_K_M.gguf`.

Install Python 3.10+ and, from the repo root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama create nyay-legal-7b -f deployment/Modelfile
python src/inference_local.py
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama create nyay-legal-7b -f deployment/Modelfile
python src/inference_local.py
```

`deployment/Modelfile` expects `artifacts/unsloth.Q4_K_M.gguf` and a 2048-token context. Run `ollama create` from the repo root so the relative `FROM` path resolves. On Mac, Ollama uses Metal when the machine has it. On Windows it uses the NVIDIA GPU when one is present, and the CPU otherwise. The Python client only talks to `http://localhost:11434`.

Optional local score against held-out references (downloads a small dataset slice):

```bash
python src/evaluate.py --live --n 20
python src/evaluate.py --live --base-model qwen2.5:7b --write
```

## Evaluation protocol

On the T4, before export, the notebook generates from **50** validation prompts twice:

1. Base model, LoRA disabled with `disable_adapter()`.
2. Fine-tuned model, LoRA enabled.

Decoding is greedy so the comparison is repeatable. The deployment Modelfile uses temperature 0.3 and top-p 0.9.

| Logged field | Definition |
| --- | --- |
| ROUGE-L | Mean F1 from `rouge_score` with stemming, against the dataset reference |
| Tokens/sec | New tokens divided by GPU time, averaged over the 50 prompts |
| Peak VRAM (GB) | Maximum `torch.cuda.max_memory_allocated` during those generations |
| `comparisons` | 5 evenly spaced prompts with reference, base, and fine-tuned text |

ROUGE-L measures overlap with the reference answer. It does not measure whether a citation is real. Read the five side-by-side answers before treating a score as a quality claim.

## Stack

| Piece | Role |
| --- | --- |
| Unsloth + TRL `SFTTrainer` | 4-bit QLoRA on Colab |
| Qwen 2.5 7B Instruct | Base chat model |
| `rouge_score` | Overlap metric |
| Ollama + llama.cpp GGUF `Q4_K_M` | Local inference on Windows or macOS |

`requirements.txt` is the local environment for the eval script and the dataset helper. Unsloth, bitsandbytes, and CUDA wheels install only inside the notebook.

## License and sources

This repository is MIT. See [LICENSE](LICENSE).

- Dataset: Apache-2.0, [`Prarabdha/indian-legal-supervised-fine-tuning-data`](https://huggingface.co/datasets/Prarabdha/indian-legal-supervised-fine-tuning-data).
- Base model: Qwen 2.5 license, via the Unsloth 4-bit build.
- Training code in the notebook follows the public Unsloth Qwen 2.5 Colab flow (FP16 on T4, `save_pretrained_gguf`).
