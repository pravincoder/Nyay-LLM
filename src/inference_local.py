"""
Local inference client for the Ollama HTTP API.

Works on Windows and macOS as long as Ollama is running on localhost:11434.
Usage: python src/inference_local.py
"""

import json
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "nyay-legal-7b"


def query_legal_assistant(prompt: str) -> str:
    """Send one user turn to the local Ollama model and return the assistant text."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(
            "Could not reach Ollama at http://localhost:11434. Start the Ollama app, "
            "then from the repo root run: ollama create nyay-legal-7b -f deployment/Modelfile"
        ) from exc
    return result.get("response", "").strip()


if __name__ == "__main__":
    sample_query = "Explain the difference between a cognizable and non-cognizable offence in India."
    print(f"Query: {sample_query}\n")
    print("Response:\n", query_legal_assistant(sample_query))
