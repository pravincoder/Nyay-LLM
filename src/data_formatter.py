"""
Dataset normalization and ChatML formatting for Indian legal SFT.

Accepts Alpaca (instruction/input/output), QA (question/answer),
grounded legal rows (context/question/response), prompt/response,
chat `messages`, and `###Human` / `###Assistant` text rows.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, concatenate_datasets, load_dataset


_EMPTY: Dict[str, str] = {"text": "", "user": "", "reference": ""}
_HUMAN_ASSISTANT = re.compile(
    r"###\s*Human:\s*(.*?)\s*###\s*Assistant:\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_CHATML_USER = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.DOTALL)
_CHATML_ASSISTANT = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.DOTALL)


def _clean(value: Any) -> str:
    """Normalize a cell to stripped text. Nulls become an empty string."""
    if value is None:
        return ""
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "\n".join(part.strip() for part in parts if str(part).strip()).strip()
    text = str(value).strip()
    if text.lower() == "none":
        return ""
    return text


def detect_schema(columns: List[str]) -> str:
    """Name the row layout from column names. Used for logs, not for branching per cell."""
    cols = set(columns)
    if {"instruction", "output"} <= cols:
        return "alpaca"
    if {"question", "answer"} <= cols:
        return "question-answer"
    if {"question", "response"} <= cols:
        return "context-question-response" if "context" in cols else "question-response"
    if {"prompt", "response"} <= cols:
        return "prompt-response"
    if "messages" in cols:
        return "messages"
    if "text" in cols:
        return "text"
    return "unsupported"


def supervised_fields(example: Dict[str, Any]) -> Tuple[str, str]:
    """Pull the user turn and the reference answer out of one raw row.

    The legal corpus stores a source passage in `context` and the gold answer in
    `response`. The passage is part of the user turn so the target stays grounded.
    """
    cols = set(example.keys())

    if "instruction" in cols and "output" in cols:
        instruction = _clean(example.get("instruction"))
        context = _clean(example.get("input"))
        user = f"{instruction}\n\nContext:\n{context}" if context else instruction
        return user, _clean(example.get("output"))

    if "question" in cols and "answer" in cols:
        return _clean(example.get("question")), _clean(example.get("answer"))

    if "question" in cols and "response" in cols:
        question = _clean(example.get("question"))
        context = _clean(example.get("context"))
        user = f"{question}\n\nContext:\n{context}" if context else question
        return user, _clean(example.get("response"))

    if "prompt" in cols and "response" in cols:
        return _clean(example.get("prompt")), _clean(example.get("response"))

    if "messages" in cols:
        user = ""
        assistant = ""
        for message in list(example.get("messages") or []):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).strip()
            content = _clean(message.get("content"))
            if role == "user":
                user = content
            elif role == "assistant":
                assistant = content
        return user, assistant

    if "text" in cols:
        raw = _clean(example.get("text"))
        human = _HUMAN_ASSISTANT.search(raw)
        if human:
            return human.group(1).strip(), human.group(2).strip()
        user_match = _CHATML_USER.search(raw)
        assistant_match = _CHATML_ASSISTANT.search(raw)
        if user_match and assistant_match:
            return user_match.group(1).strip(), assistant_match.group(1).strip()
        return "", ""

    raise ValueError(f"Unsupported dataset columns: {sorted(cols)}")


def _messages_for_training(example: Dict[str, Any], system_prompt: str) -> Optional[List[Dict[str, str]]]:
    """Build the chat list for rows that already store a transcript."""
    if "messages" not in example:
        return None
    messages = [dict(message) for message in list(example.get("messages") or []) if isinstance(message, dict)]
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": system_prompt}] + messages
    return messages


def _token_count(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def build_chatml_record(
    example: Dict[str, Any],
    tokenizer: Any,
    system_prompt: str,
    max_seq_length: int = 2048,
) -> Dict[str, str]:
    """Convert one dataset row into a Qwen 2.5 ChatML string.

    Returns an empty `text` when the row has no answer or is longer than
    `max_seq_length` tokens. The caller drops those rows so training never
    truncates mid-answer.
    """
    system_prompt = system_prompt.strip()
    user_msg, assistant_msg = supervised_fields(example)

    raw_text = _clean(example.get("text")) if "text" in example else ""
    if detect_schema(list(example.keys())) == "text" and "<|im_start|>" in raw_text and "<|im_end|>" in raw_text:
        if not user_msg or not assistant_msg or _token_count(tokenizer, raw_text) > max_seq_length:
            return dict(_EMPTY)
        return {"text": raw_text, "user": user_msg, "reference": assistant_msg}

    if not user_msg or not assistant_msg:
        return dict(_EMPTY)

    messages = _messages_for_training(example, system_prompt)
    if messages is None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]

    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not isinstance(formatted, str):
        formatted = str(formatted)
    if _token_count(tokenizer, formatted) > max_seq_length:
        return dict(_EMPTY)
    return {"text": formatted, "user": user_msg, "reference": assistant_msg}


def _format_split(
    raw: Dataset,
    tokenizer: Any,
    system_prompt: str,
    max_seq_length: int,
) -> Dataset:
    columns = list(raw.column_names)
    schema = detect_schema(columns)
    print(f"Schema: {schema} | columns={columns} | rows={len(raw)}")
    if schema == "unsupported":
        raise ValueError(f"Unsupported dataset columns: {columns}")
    formatted = raw.map(
        build_chatml_record,
        fn_kwargs={
            "tokenizer": tokenizer,
            "system_prompt": system_prompt,
            "max_seq_length": max_seq_length,
        },
        remove_columns=columns,
        desc="Formatting to ChatML",
    )
    kept = formatted.filter(lambda row: len(row["text"]) > 0, desc="Dropping empty and over-length rows")
    print(f"Kept {len(kept)} / {len(raw)} rows at or under {max_seq_length} tokens.")
    return kept


def load_and_prepare_datasets(
    dataset_id: str,
    tokenizer: Any,
    system_prompt: str,
    val_split_ratio: float = 0.1,
    max_val_samples: int = 200,
    seed: int = 42,
    max_seq_length: int = 2048,
    max_rows: Optional[int] = None,
    extra_dataset_id: Optional[str] = None,
) -> Tuple[Dataset, Dataset]:
    """Load a HF dataset, format it to ChatML, and split 90/10.

    `max_rows` slices `train[:max_rows]` before formatting. The primary corpus
    is too large to materialize on a Colab CPU, and the slice is deterministic.
    """
    if extra_dataset_id is not None and not str(extra_dataset_id).strip():
        extra_dataset_id = None
    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows <= 0:
            raise ValueError("max_rows must be a positive integer.")

    split = "train" if max_rows is None else f"train[:{max_rows}]"
    if max_rows is None:
        print(
            "dataset.max_rows is null. The primary corpus has 6,055,371 rows. "
            "Loading the full split will exhaust Colab RAM."
        )

    pieces = [_format_split(load_dataset(dataset_id, split=split), tokenizer, system_prompt, max_seq_length)]
    if extra_dataset_id:
        extra = load_dataset(str(extra_dataset_id), split="train")
        pieces.append(_format_split(extra, tokenizer, system_prompt, max_seq_length))

    formatted = pieces[0] if len(pieces) == 1 else concatenate_datasets(pieces)
    if len(formatted) < 2:
        raise RuntimeError(
            "No usable rows remained after the empty-text and 2048-token filters. "
            "Check the dataset id and column names."
        )

    split_ds = formatted.train_test_split(test_size=val_split_ratio, seed=seed)
    train_ds = split_ds["train"]
    val_ds = split_ds["test"]
    if len(val_ds) > max_val_samples:
        val_ds = val_ds.select(range(max_val_samples))
    print(
        f"Split seed={seed}: train={len(train_ds)} val={len(val_ds)} "
        f"(requested ratio {val_split_ratio}, val cap {max_val_samples})."
    )
    return train_ds, val_ds


def _load_train_prefix(dataset_id: str, scan: int) -> Dataset:
    """Load the first train shard only, then keep `scan` rows.

    `split="train[:N]"` on this corpus still fetches all 33 parquet files.
    """
    from huggingface_hub import list_repo_files

    files = sorted(
        path
        for path in list_repo_files(dataset_id, repo_type="dataset")
        if path.endswith(".parquet") and "train" in path.lower()
    )
    if not files:
        return load_dataset(dataset_id, split=f"train[:{scan}]")
    raw = load_dataset(dataset_id, data_files={"train": files[0]}, split="train")
    if len(raw) > scan:
        raw = raw.select(range(scan))
    return raw


def load_prompt_reference_pairs(
    dataset_id: str,
    n: int,
    seed: int = 42,
    max_scan: int = 2000,
    max_chars: int = 8192,
    extra_dataset_id: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Load prompt/reference pairs for local ROUGE scoring without a tokenizer.

    Character length stands in for the 2048-token training filter (about 4 characters
    per token). Training itself uses the real tokenizer count.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    scan = max(int(max_scan), int(n))
    raw = _load_train_prefix(dataset_id, scan)
    frames = [raw]
    if extra_dataset_id:
        frames.append(load_dataset(extra_dataset_id, split="train"))

    pairs: List[Dict[str, str]] = []
    for frame in frames:
        for row in frame:
            user, reference = supervised_fields(row)
            if not user or not reference:
                continue
            if len(user) + len(reference) > max_chars:
                continue
            pairs.append({"prompt": user, "reference": reference})

    rng = random.Random(seed)
    rng.shuffle(pairs)
    if len(pairs) < n:
        print(f"Only {len(pairs)} pairs were available; requested {n}.")
    return pairs[:n]
