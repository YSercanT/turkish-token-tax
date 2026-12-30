# Turkish Token Tax

[Türkçe](README.tr.md) | **[Try the demo](https://ysercant.github.io/turkish-token-tax/)**

Language models read text in pieces called tokens. APIs charge per token, and context windows are measured in tokens. This project measures how many more tokens the same text takes in Turkish than in English, across 13 tokenizers.

**With GPT-4o, Turkish takes 1.43 times as many tokens as English.** With Mistral 7B it takes 2.22 times as many. With tokenizers trained only on Turkish, it takes fewer than English.

![Token ratio of Turkish to English for each tokenizer](results/figures/token_ratio.png)

## Findings

**The tax comes from the tokenizer, not from Turkish.** Turkish in a Turkish tokenizer costs about as much as English in a comparable English one: 0.6% fewer tokens for BERTurk against BERT, and 8.5% fewer for TURNA against T5. Each pair uses the same algorithm and a similar vocabulary size.

**A bigger vocabulary does not help by itself.** Vocabulary size has almost no relation to Turkish token count (rank correlation +0.09). What matters is how much of the vocabulary is useful for Turkish. TURNA has 32k tokens and GPT-4o has 200k, but on the Turkish text TURNA uses 7,888 different tokens and GPT-4o only 5,134.

**Turkish words get cut up more.** GPT-4o splits 29% of Turkish words into three or more tokens, against 2.3% of English words. When each language has its own tokenizer, words of the same length are split about equally often:

![Share of words split into three or more tokens, by word length](results/figures/word_length.png)

**What it costs.** Content that costs $10 in English with GPT-4o costs $14.31 in Turkish, and only 70% as much of it fits in the context window. This assumes the same content in both languages.

## Results

| Tokenizer | Turkish tokens | English tokens | Turkish / English | Turkish words in 3+ tokens |
|---|--:|--:|--:|--:|
| TURNA | 27,117 | 47,953 | 0.57× | 8% |
| BERTurk | 27,499 | 47,336 | 0.58× | 9% |
| Turkcell | 31,904 | 30,896 | 1.03× | 18% |
| XLM-R | 31,862 | 30,661 | 1.04× | 16% |
| Gemma 3 | 37,159 | 27,114 | 1.37× | 26% |
| Llama 3.1 | 38,112 | 27,171 | 1.40× | 28% |
| GPT-4o | 38,458 | 26,873 | 1.43× | 29% |
| Mistral Nemo | 41,510 | 27,827 | 1.49× | 35% |
| Qwen 3 | 44,863 | 27,621 | 1.62× | 41% |
| GPT-4 | 52,222 | 27,182 | 1.92× | 54% |
| Phi-4 | 52,222 | 27,182 | 1.92× | 54% |
| DeepSeek V3 | 55,184 | 27,041 | 2.04× | 58% |
| Mistral 7B | 66,511 | 29,997 | 2.22× | 70% |

GPT-4 and Phi-4 give identical counts on this text. All numbers are in [results.json](results/results.json).

## Method

- **Data:** 1,012 sentence pairs from the FLORES-200 `devtest` set, professionally translated.
- **Ratio:** total Turkish tokens divided by total English tokens.
- **Special tokens** that models add around the text are not counted.
- **Demo:** runs in the browser. Its counts were checked against the Python measurements for all 12 tokenizers it offers.

**Limits:** FLORES is news-like and encyclopedic text, so chat or code may behave differently. Closed tokenizers such as Claude's and Gemini's are not included. Fewer tokens also does not mean a better model: this project measures cost, not quality.

## Run it yourself

Python 3.10 or newer:

```bash
git clone https://github.com/YsercanT/turkish-token-tax.git
cd turkish-token-tax
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/compute_results.py   # downloads the data and tokenizers on the first run
python scripts/make_figures.py
pytest
```

The demo, with Node 20 or newer:

```bash
cd web
npm install
npm run dev
```

The notebooks explain the work step by step:

1. [First look](notebooks/01_first_look.ipynb)
2. [All tokenizers](notebooks/02_all_tokenizers.ipynb)
3. [Word splitting](notebooks/03_word_splitting.ipynb)
4. [Cost and context](notebooks/04_cost_and_context.ipynb)

## License

The code is under the [MIT license](LICENSE). FLORES-200 and the tokenizers keep their own licenses.
