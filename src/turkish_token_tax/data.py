"""Load FLORES-200 Turkish–English parallel sentences.

FLORES-200 (NLLB Team, 2022) is a benchmark where the same ~1,000 English
sentences were professionally translated into 200 languages. Because every
language has *the same content*, token counts are directly comparable:
any difference comes from the language + tokenizer, not from the text.

We use the `devtest` split: 1,012 sentences.
License: CC BY-SA 4.0.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
ARCHIVE = RAW_DIR / "flores200_dataset.tar.gz"


def download(force: bool = False) -> Path:
    """Download the FLORES-200 archive once into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force or not ARCHIVE.exists():
        print(f"Downloading {FLORES_URL} ...")
        urllib.request.urlretrieve(FLORES_URL, ARCHIVE)
    return ARCHIVE


def _read_lang(tar: tarfile.TarFile, lang: str, split: str) -> list[str]:
    member = f"./flores200_dataset/{split}/{lang}.{split}"
    f = tar.extractfile(member)  # reads one file, never extracts to disk
    if f is None:
        raise FileNotFoundError(member)
    return f.read().decode("utf-8").splitlines()


def load_pairs(split: str = "devtest") -> list[tuple[str, str]]:
    """Return [(turkish, english), ...] aligned by line number."""
    with tarfile.open(download(), "r:gz") as tar:
        tr = _read_lang(tar, "tur_Latn", split)
        en = _read_lang(tar, "eng_Latn", split)
    if len(tr) != len(en):
        raise ValueError(f"Misaligned: {len(tr)} Turkish vs {len(en)} English lines")
    return list(zip(tr, en))


if __name__ == "__main__":
    pairs = load_pairs()
    print(f"{len(pairs)} pairs loaded\n")
    for tr, en in pairs[:3]:
        print("EN:", en)
        print("TR:", tr)
        print()
