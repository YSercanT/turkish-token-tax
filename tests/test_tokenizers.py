import pytest

from turkish_token_tax.tokenizers import NAMES, load_counter


@pytest.mark.parametrize("name", NAMES)
def test_leading_space_does_not_add_a_token(name):
    # "ve" ("and") is one token everywhere, so " ve" must be one token too.
    # Downloads the tokenizer files on first run.
    assert load_counter(name)(" ve") == 1
