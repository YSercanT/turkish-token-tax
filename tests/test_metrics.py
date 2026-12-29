import pytest

from turkish_token_tax.metrics import clean_words, fertility, split_rate, tokens_per_char


def test_clean_words_strips_punctuation_and_drops_empty():
    assert clean_words('"Merhaba, dünya!" - dedi.') == ["Merhaba", "dünya", "dedi"]


def test_clean_words_handles_curly_quotes():
    assert clean_words("“Merhaba” dedi…") == ["Merhaba", "dedi"]


def test_clean_words_keeps_apostrophe_inside_word():
    assert clean_words("Scotia'daki üniversite") == ["Scotia'daki", "üniversite"]


def test_fertility_one_word_four_tokens():
    # evlerimizden -> ev + ler + imiz + den
    assert fertility(4, 1) == 4


def test_fertility_mistral_7b_on_turkish():
    # Corpus totals from notebook 02
    assert fertility(66_511, 17_609) == pytest.approx(3.78, abs=0.01)


def fake_counter(text):
    """Stand-in tokenizer: one token per character, leading space not counted."""
    assert text.startswith(" "), "words must be counted with a leading space"
    return len(text) - 1


def test_split_rate_counts_words_with_three_or_more_pieces():
    # 1, 2, 3 and 4 tokens -> two of the four words reach the threshold
    assert split_rate(["a", "bb", "ccc", "dddd"], fake_counter) == 0.5


def test_split_rate_threshold_can_change():
    assert split_rate(["a", "bb", "ccc", "dddd"], fake_counter, min_pieces=2) == 0.75


def test_tokens_per_char():
    # evlerimizden: 12 characters, 4 tokens
    assert tokens_per_char(4, len("evlerimizden")) == pytest.approx(1 / 3)
