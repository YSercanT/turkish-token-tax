"""Measure every tokenizer on FLORES-200 and save the numbers to results/results.json."""

import json
from pathlib import Path

import pandas as pd
import tiktoken
from transformers import AutoTokenizer

from turkish_token_tax.data import load_pairs
from turkish_token_tax.metrics import clean_words, fertility, split_rate, tokens_per_char
from turkish_token_tax.tokenizers import HUGGING_FACE, NAMES, TIKTOKEN, hf_counter, load_counter

OUT = Path(__file__).resolve().parents[1] / "results" / "results.json"

# The four groups from notebook 02, section 4.0
GROUPS = {
    "Turkish-only": ["TURNA", "BERTurk"],
    "Turkish-aware": ["Turkcell", "XLM-R"],
    "Multilingual LLMs": ["Gemma 3", "Llama 3.1", "GPT-4o", "Mistral Nemo"],
    "English- or Chinese-focused": ["Qwen 3", "GPT-4", "Phi-4", "DeepSeek V3", "Mistral 7B"],
}
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}

# (Turkish tokenizer, English tokenizer) with the same algorithm and similar vocabulary size
CONTROL_PAIRS = {
    "TURNA / T5": ("TURNA", "google-t5/t5-base"),
    "BERTurk / BERT": ("BERTurk", "google-bert/bert-base-cased"),
}
LENGTH_BINS = [(1, 5), (6, 8), (9, 11), (12, None)]


def load_encoder(name):
    """Return (text -> token IDs, vocabulary size)."""
    if name in TIKTOKEN:
        enc = tiktoken.get_encoding(TIKTOKEN[name])
        return enc.encode, enc.n_vocab
    tok = AutoTokenizer.from_pretrained(HUGGING_FACE[name])
    return lambda text: tok.encode(text, add_special_tokens=False), len(tok)


def measure(name, tr_texts, en_texts, tr_words, en_words):
    encode, vocab_size = load_encoder(name)
    count_tokens = load_counter(name)
    tr_ids = [encode(t) for t in tr_texts]
    en_ids = [encode(t) for t in en_texts]
    tr_tokens, en_tokens = sum(map(len, tr_ids)), sum(map(len, en_ids))
    return {
        "tokenizer": name,
        "group": GROUP_OF[name],
        "vocab_size": vocab_size,
        "tr_tokens": tr_tokens,
        "en_tokens": en_tokens,
        "token_ratio": tr_tokens / en_tokens,
        "distinct_tokens_tr": len(set().union(*tr_ids)),
        "distinct_tokens_en": len(set().union(*en_ids)),
        "fertility_tr": fertility(tr_tokens, len(tr_words)),
        "fertility_en": fertility(en_tokens, len(en_words)),
        "split_rate_tr": split_rate(tr_words, count_tokens),
        "split_rate_en": split_rate(en_words, count_tokens),
        "tokens_per_char_tr": tokens_per_char(tr_tokens, sum(map(len, tr_texts))),
        "tokens_per_char_en": tokens_per_char(en_tokens, sum(map(len, en_texts))),
    }


def split_by_length(words, count_tokens):
    result = []
    for low, high in LENGTH_BINS:
        same_length = [w for w in words if low <= len(w) and (high is None or len(w) <= high)]
        result.append(split_rate(same_length, count_tokens))
    return result


def main():
    tr_texts, en_texts = zip(*load_pairs())
    tr_words = [w for t in tr_texts for w in clean_words(t)]
    en_words = [w for t in en_texts for w in clean_words(t)]

    rows = [measure(name, tr_texts, en_texts, tr_words, en_words) for name in NAMES]
    rows.sort(key=lambda r: r["token_ratio"])

    ranks = pd.DataFrame(rows)[["vocab_size", "distinct_tokens_tr", "tr_tokens"]].rank()
    results = {
        "dataset": "FLORES-200 devtest",
        "sentence_pairs": len(tr_texts),
        "tokenizers": rows,
        # Spearman = Pearson correlation of the ranks
        "spearman_vs_tr_tokens": {
            col: ranks[col].corr(ranks["tr_tokens"]) for col in ["vocab_size", "distinct_tokens_tr"]
        },
        "split_rate_by_word_length": {
            "bins": [f"{lo}–{hi}" if hi else f"{lo}+" for lo, hi in LENGTH_BINS],
            "pairs": {
                label: {
                    "tr": split_by_length(tr_words, load_counter(tr_name)),
                    "en": split_by_length(en_words, hf_counter(en_repo)),
                }
                for label, (tr_name, en_repo) in CONTROL_PAIRS.items()
            },
        },
    }
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
