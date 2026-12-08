"""
Base vs fine-tuned ROUGE-L and latency report.

The Colab notebook writes artifacts/eval_results.json with GPU numbers for the
base Qwen 2.5 7B checkpoint (adapters off) and the QLoRA checkpoint. This script
prints that report and can render a Markdown table for README.md.

`--live` scores the local Ollama model against held-out references on whatever
machine is running this script (Windows or macOS). Pass `--base-model` when a
base GGUF is also loaded in Ollama. This path does not read GPU memory, so
peak_vram_gb stays null. The Colab notebook records VRAM on the T4.

Usage (from the repo root):
    python src/evaluate.py
    python src/evaluate.py --markdown
    python src/evaluate.py --live --n 20
    python src/evaluate.py --live --base-model qwen2.5:7b --write
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "artifacts" / "eval_results.json"
OLLAMA_URL = "http://localhost:11434/api/generate"


def _local_hardware() -> str:
    """Label the machine that actually ran the Ollama benchmark."""
    system = platform.system()
    machine = platform.machine()
    if system == "Windows":
        return f"Windows {machine} (Ollama)"
    if system == "Darwin":
        return f"macOS {machine} (Ollama)"
    if system:
        return f"{system} {machine} (Ollama)"
    return "local Ollama"


def _fmt_metric(value: Any, digits: int) -> str:
    if value is None:
        return "Pending"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _clip(text: Any, limit: int = 1500) -> str:
    body = str(text or "").strip()
    if len(body) <= limit:
        return body
    return body[:limit].rstrip() + "\n\n…(truncated here; the full text is in eval_results.json)"


def markdown_table(results: Dict[str, Any]) -> str:
    """Render the benchmark block that belongs in README.md."""
    metrics = results.get("metrics") or {}
    base = metrics.get("base") or {}
    tuned = metrics.get("finetuned") or {}
    status = results.get("status", "pending")
    hardware = results.get("hardware") or "Tesla T4 16GB"
    lines = [
        f"Status: `{status}` · Hardware: {hardware} · Prompts: {results.get('n_eval_prompts', 50)}",
        "",
        "| Metric | Base Qwen 2.5 7B | Nyay-LLM QLoRA |",
        "| --- | ---: | ---: |",
        f"| ROUGE-L | {_fmt_metric(base.get('rougeL'), 3)} | {_fmt_metric(tuned.get('rougeL'), 3)} |",
        f"| Tokens/sec | {_fmt_metric(base.get('tokens_per_sec'), 2)} | {_fmt_metric(tuned.get('tokens_per_sec'), 2)} |",
        f"| Peak VRAM (GB) | {_fmt_metric(base.get('peak_vram_gb'), 2)} | {_fmt_metric(tuned.get('peak_vram_gb'), 2)} |",
        "",
    ]
    comparisons = results.get("comparisons") or []
    if comparisons:
        lines.append("### Side-by-side answers")
        lines.append("")
        for index, row in enumerate(comparisons, start=1):
            lines.append(f"#### {index}. Prompt")
            lines.append("")
            lines.append(_clip(row.get("prompt", "")))
            lines.append("")
            lines.append("**Reference**")
            lines.append("")
            lines.append(_clip(row.get("reference", "")))
            lines.append("")
            lines.append("**Base**")
            lines.append("")
            lines.append(_clip(row.get("base", "")))
            lines.append("")
            lines.append("**Fine-tuned**")
            lines.append("")
            lines.append(_clip(row.get("finetuned", "")))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def rouge_l(reference: str, prediction: str) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(reference, prediction)["rougeL"].fmeasure)


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _query_ollama(model: str, prompt: str, num_predict: int) -> Dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(
            "Could not reach Ollama at http://localhost:11434. "
            f"Create the model with: ollama create {model} -f deployment/Modelfile"
        ) from exc


def _tokens_per_second(result: Dict[str, Any]) -> Optional[float]:
    count = result.get("eval_count") or 0
    duration_ns = result.get("eval_duration") or 0
    if not count or not duration_ns:
        return None
    return float(count) / (float(duration_ns) / 1e9)


def run_live(
    n: int,
    tuned_model: str,
    base_model: Optional[str],
    num_predict: int,
    seed: int,
) -> Dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.data_formatter import load_prompt_reference_pairs

    config = _load_yaml(ROOT / "configs" / "train_config.yaml")
    dataset_id = config["dataset"]["hf_dataset_id"]
    extra = config["dataset"].get("extra_dataset_id") or None
    pairs = load_prompt_reference_pairs(
        dataset_id,
        n=n,
        seed=seed,
        extra_dataset_id=extra,
    )

    def score_model(model_name: str, label: str) -> tuple[list[str], list[float], list[float]]:
        """Run one Ollama tag across every prompt before loading the other model."""
        texts: List[str] = []
        scores: List[float] = []
        speeds: List[Optional[float]] = []
        for index, pair in enumerate(pairs, start=1):
            result = _query_ollama(model_name, pair["prompt"], num_predict)
            text = str(result.get("response", "")).strip()
            score = rouge_l(pair["reference"], text)
            speed = _tokens_per_second(result)
            texts.append(text)
            scores.append(score)
            speeds.append(speed)
            print(f"[{index}/{len(pairs)}] {label} ROUGE-L={score:.3f}", flush=True)
        return texts, scores, speeds

    tuned_texts, tuned_scores, tuned_speeds = score_model(tuned_model, "nyay-legal-7b")
    base_texts: List[str] = []
    base_scores: List[float] = []
    base_speeds: List[float] = []
    if base_model:
        base_texts, base_scores, base_speeds = score_model(base_model, base_model)

    generations: List[Dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        row = {
            "prompt": pair["prompt"],
            "reference": pair["reference"],
            "finetuned": tuned_texts[index],
            "finetuned_rougeL": tuned_scores[index],
            "finetuned_tokens_per_sec": tuned_speeds[index],
        }
        if base_model:
            row.update(
                {
                    "base": base_texts[index],
                    "base_rougeL": base_scores[index],
                    "base_tokens_per_sec": base_speeds[index],
                }
            )
        generations.append(row)

    step = max(1, len(generations) // 5) if len(generations) > 5 else 1
    comparisons = generations[::step][:5]
    return {
        "project": config["project"]["name"],
        "status": "complete",
        "hardware": _local_hardware(),
        "base_model": base_model,
        "adapter": tuned_model,
        "n_eval_prompts": len(generations),
        "decoding": "greedy (temperature 0)",
        "note": "Local Ollama scores. Peak VRAM is recorded on the Colab T4 path only.",
        "metrics": {
            "base": {
                "rougeL": _mean(base_scores),
                "tokens_per_sec": _mean([speed for speed in base_speeds if speed is not None]),
                "peak_vram_gb": None,
            },
            "finetuned": {
                "rougeL": _mean(tuned_scores),
                "tokens_per_sec": _mean([speed for speed in tuned_speeds if speed is not None]),
                "peak_vram_gb": None,
            },
        },
        "comparisons": comparisons,
        "generations": generations,
    }


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not contain a mapping.")
    return loaded


def _read_results(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} did not contain a JSON object.")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Print or run the Nyay-LLM ROUGE-L benchmark.")
    parser.add_argument("--json", type=Path, default=DEFAULT_RESULTS, help="Eval JSON to read.")
    parser.add_argument("--markdown", action="store_true", help="Print a README markdown table.")
    parser.add_argument("--live", action="store_true", help="Score the local Ollama model.")
    parser.add_argument("--n", type=int, default=20, help="Prompts to score in --live mode.")
    parser.add_argument("--base-model", default=None, help="Optional Ollama tag for the base model.")
    parser.add_argument("--tuned-model", default=None, help="Ollama tag for the fine-tune. Defaults to the YAML name.")
    parser.add_argument("--write", action="store_true", help="Overwrite --json with --live results.")
    args = parser.parse_args()

    if args.live:
        config = _load_yaml(ROOT / "configs" / "train_config.yaml")
        tuned_model = args.tuned_model or config["export"]["ollama_model_name"]
        results = run_live(
            n=args.n,
            tuned_model=tuned_model,
            base_model=args.base_model,
            num_predict=int(config["eval"]["max_new_tokens"]),
            seed=int(config["project"]["seed"]),
        )
        if args.write:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Wrote {args.json}")
    else:
        if not args.json.exists():
            raise SystemExit(f"Missing {args.json}. Run the Colab eval cell first.")
        results = _read_results(args.json)
        if results.get("status") != "complete":
            print("Benchmark has not been recorded yet.")
            print(results.get("note", "Run notebooks/01_unsloth_colab_t4.ipynb through the eval cell."))

    if args.markdown or not args.live:
        print(markdown_table(results))
    elif args.live:
        print(markdown_table(results))


if __name__ == "__main__":
    main()
