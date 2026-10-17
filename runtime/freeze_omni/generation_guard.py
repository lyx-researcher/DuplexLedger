from __future__ import annotations


PUNCTUATION = frozenset("!！?？,，.。:：;；~～…")


def trailing_punctuation_run_length(text: str) -> int:
    count = 0
    for character in reversed(text.rstrip()):
        if character.isspace():
            continue
        if character not in PUNCTUATION:
            break
        count += 1
    return count


def has_degenerate_punctuation_tail(text: str, minimum_run: int = 8) -> bool:
    if minimum_run < 2:
        raise ValueError("minimum_run must be at least 2")
    return trailing_punctuation_run_length(text) >= minimum_run
