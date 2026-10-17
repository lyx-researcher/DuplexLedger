from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower().strip()
    value = re.sub(r"[^\w\u4e00-\u9fff]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def token_f1(reference: str, prediction: str) -> float:
    ref = list(normalize_text(reference).replace(" ", "")) if re.search(r"[\u4e00-\u9fff]", reference) else normalize_text(reference).split()
    pred = list(normalize_text(prediction).replace(" ", "")) if re.search(r"[\u4e00-\u9fff]", reference) else normalize_text(prediction).split()
    if not ref and not pred:
        return 1.0
    if not ref or not pred:
        return 0.0
    remaining = list(pred)
    common = 0
    for token in ref:
        if token in remaining:
            common += 1
            remaining.remove(token)
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
