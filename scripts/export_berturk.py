"""BERTurk publishes only vocab.txt, but the browser demo needs tokenizer.json. Convert it."""

import json
from pathlib import Path

from transformers import AutoTokenizer

from turkish_token_tax.tokenizers import HUGGING_FACE

OUT = Path(__file__).resolve().parents[1] / "web" / "public" / "tokenizers" / "berturk"

tok = AutoTokenizer.from_pretrained(HUGGING_FACE["BERTurk"])
OUT.mkdir(parents=True, exist_ok=True)
tok.backend_tokenizer.save(str(OUT / "tokenizer.json"), pretty=False)
(OUT / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}) + "\n")
print(f"Wrote {OUT}")
