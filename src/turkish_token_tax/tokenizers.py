"""The tokenizers we compare, all behind one interface: text in, token count out."""

from __future__ import annotations

from collections.abc import Callable

import tiktoken
from transformers import AutoTokenizer

# Display name -> tiktoken encoding
TIKTOKEN = {
    "GPT-4o": "o200k_base",
    "GPT-4": "cl100k_base",
}

# Display name -> Hugging Face repo
HUGGING_FACE = {
    "Llama 3.1": "unsloth/Meta-Llama-3.1-8B",  # ungated copy of the official files
    "Qwen 3": "Qwen/Qwen3-8B",
    "DeepSeek V3": "deepseek-ai/DeepSeek-V3",
    "Phi-4": "microsoft/phi-4",  # same totals as GPT-4 (notebook 02)
    "Mistral 7B": "mistralai/Mistral-7B-v0.3",
    "Mistral Nemo": "mistralai/Mistral-Nemo-Base-2407",
    "Gemma 3": "unsloth/gemma-3-1b-it",  # ungated copy of the official files
    "XLM-R": "FacebookAI/xlm-roberta-base",
    "BERTurk": "dbmdz/bert-base-turkish-cased",
    "Turkcell": "TURKCELL/Turkcell-LLM-7b-v1",
    "TURNA": "boun-tabi-LMG/TURNA",
}

NAMES = [*TIKTOKEN, *HUGGING_FACE]

# These prepend a space to the input themselves. Counting " word" would then add
# an empty extra token, so the leading space is removed first.
ADDS_OWN_SPACE = {"Turkcell"}


def tiktoken_counter(encoding: str) -> Callable[[str], int]:
    enc = tiktoken.get_encoding(encoding)
    return lambda text: len(enc.encode(text))


def hf_counter(repo: str) -> Callable[[str], int]:
    tok = AutoTokenizer.from_pretrained(repo)
    # Without this flag, [CLS]/[SEP]/BOS would be counted as part of the text.
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def load_counter(name: str) -> Callable[[str], int]:
    """Return the token-counting function for a tokenizer in NAMES."""
    if name in TIKTOKEN:
        return tiktoken_counter(TIKTOKEN[name])
    count_tokens = hf_counter(HUGGING_FACE[name])
    if name in ADDS_OWN_SPACE:
        return lambda text: count_tokens(text.removeprefix(" "))
    return count_tokens
