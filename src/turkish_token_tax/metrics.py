import string
def clean_words(text: str) -> list[str]:
    words=[]
    for word in text.split():

        word=word.strip(string.punctuation+  "“”‘’…–—")
        if word:
            words.append(word)
   
    return  words

def fertility(n_tokens: int, n_words: int) -> float:
    """Average number of tokens per word."""
    return n_tokens / n_words

def split_rate(words: list[str], count_tokens , min_pieces: int = 3) -> float:
    """Share of words that the tokenizer splits into min_pieces or more tokens."""
    n_split = 0
    for word in words:
        if count_tokens(" " + word) >= min_pieces:    
            n_split += 1
    return n_split / len(words)


def tokens_per_char(n_tokens: int, n_chars: int) -> float:
    """Average number of tokens per character."""
    return n_tokens / n_chars
