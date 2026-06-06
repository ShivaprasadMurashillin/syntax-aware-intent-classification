from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple


@lru_cache(maxsize=1)
def _load_spacy_model():
    try:
        import spacy

        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            return spacy.blank("en")
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("spaCy is required for dependency parsing") from exc


def parse_text(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Return tokens and dependency edges for a single utterance."""

    nlp = _load_spacy_model()
    doc = nlp(text)

    words: List[str] = []
    token_index_map = {}
    for token in doc:
        if token.is_space:
            continue
        token_index_map[token.i] = len(words)
        words.append(token.text)

    edges: List[Tuple[int, int]] = []
    for token in doc:
        if token.is_space:
            continue
        if token.head.i == token.i:
            continue
        head_index = token_index_map.get(token.head.i)
        child_index = token_index_map.get(token.i)
        if head_index is None or child_index is None:
            continue
        edges.append((head_index, child_index))

    return words, edges


def extract_action_object(words: Sequence[str], edges: Sequence[Tuple[int, int]]) -> str:
    """Dependency-based label heuristic for OOS discovery."""

    if not words:
        return "unknown"

    ignore = {
        "what",
        "how",
        "can",
        "do",
        "does",
        "did",
        "is",
        "are",
        "please",
        "the",
        "a",
        "an",
        "to",
        "for",
        "of",
        "me",
        "my",
        "your",
        "you",
        "i",
    }
    generic_verbs = {"be", "tell", "find", "show", "give", "get", "make", "need", "want", "know", "have"}

    nlp = _load_spacy_model()
    doc = nlp(" ".join(words))

    root = None
    for token in doc:
        lemma = token.lemma_.lower()
        if token.dep_ == "ROOT" and lemma not in ignore and lemma not in generic_verbs:
            if token.pos_ in {"VERB", "AUX"}:
                root = token
                break

    if root is not None:
        obj = None
        for child in root.children:
            if child.dep_ in {"dobj", "obj", "pobj", "attr"} and child.lemma_.lower() not in ignore:
                obj = child
                break
        if obj is not None:
            return f"{root.lemma_.lower()}_{obj.lemma_.lower()}"
        return root.lemma_.lower()

    for token in doc:
        lemma = token.lemma_.lower()
        if token.pos_ in {"NOUN", "PROPN"} and lemma not in ignore and lemma not in generic_verbs:
            return lemma

    for token in doc:
        lemma = token.lemma_.lower()
        if lemma in ignore or lemma in generic_verbs:
            continue
        if token.pos_ in {"VERB", "NOUN", "PROPN"}:
            return lemma

    for token in doc:
        lemma = token.lemma_.lower()
        if lemma in ignore or lemma in generic_verbs:
            continue
        if lemma.isalpha() and len(lemma) > 2:
            return lemma

    return words[0].lower()
