from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .data_utils import IntentDataset, build_collate_fn, load_records, parse_and_cache
from .model import SyntaxAwareIntentModel
from .parse_utils import _load_spacy_model, parse_text


def cluster_embeddings(embeddings: np.ndarray, num_clusters: int = 10) -> np.ndarray:
    clusterer = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
    return clusterer.fit_predict(embeddings)


def sentence_embedding(model, loader, device) -> np.ndarray:
    model.eval()
    vectors: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            outputs = model.encoder(input_ids=batch.input_ids.to(device), attention_mask=batch.attention_mask.to(device))
            vectors.append(outputs.last_hidden_state[:, 0, :].cpu())
    return torch.cat(vectors, dim=0).numpy()


def clean_token(token) -> str:
    return token.lemma_.lower().strip().replace("'s", "")


def is_content_token(token) -> bool:
    return token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ"}


def choose_main_verb(doc):
    # Prefer a non-auxiliary ROOT verb, else first non-aux verb token
    for token in doc:
        if token.dep_ == "ROOT" and token.pos_ in {"VERB", "AUX"} and token.lemma_.lower() not in {"be", "do", "have", "get", "make", "tell", "show"}:
            return token
    for token in doc:
        if token.pos_ == "VERB" and token.lemma_.lower() not in {"be", "do", "have", "get", "make", "tell", "show"}:
            return token
    return None


def noun_chunk_for_token(token, doc):
    # Find a noun chunk that contains the token, or the subtree span as fallback
    for chunk in doc.noun_chunks:
        if token.i >= chunk.start and token.i < chunk.end:
            return chunk
    # fallback: return span from token subtree if it contains content
    span_tokens = [t for t in token.subtree if is_content_token(t)]
    if span_tokens:
        start = span_tokens[0].i
        end = span_tokens[-1].i + 1
        return doc[start:end]
    return None


def phrase_from_chunk(span) -> str:
    if span is None:
        return ""
    parts = []
    for t in span:
        if not t.is_alpha or t.lemma_ == "-PRON-":
            continue
        if t.pos_ in {"DET", "PRON", "PART", "PUNCT", "SCONJ"}:
            continue
        if t.lemma_.lower() in {"what", "how", "please", "the", "a", "an", "do", "does", "did", "is", "are"}:
            continue
        parts.append(t.lemma_.lower())
    return "_".join(parts)


BLACKLIST_ENT_TYPES = {"PERSON", "GPE", "ORG", "NORP", "FAC", "LOC"}


def contains_blacklisted_entity(span, doc) -> bool:
    if span is None:
        return False
    s = span.start
    e = span.end
    for ent in doc.ents:
        if ent.start >= s and ent.end <= e and ent.label_ in BLACKLIST_ENT_TYPES:
            return True
    return False


def phrase_from_chunk_filtered(span, doc) -> Optional[str]:
    if span is None:
        return None
    if contains_blacklisted_entity(span, doc):
        return None
    toks = []
    for tok in span:
        lemma = clean_token(tok)
        if not lemma:
            continue
        if not is_content_token(tok):
            continue
        if tok.pos_ == "PROPN":
            return None
        toks.append(lemma)
    if not toks:
        return None
    toks = toks[:3]
    return "_".join(toks)


def chunk_score(span, doc) -> float:
    if span is None:
        return 0.0
    if contains_blacklisted_entity(span, doc):
        return -1e9
    score = 0.0
    for tok in span:
        if tok.pos_ in {"NOUN", "VERB"}:
            score += 2.0
        elif tok.pos_ == "ADJ":
            score += 0.5
        elif tok.pos_ == "PROPN":
            score -= 3.0
    return score


def choose_object_token(verb):
    # common object relations
    for child in verb.children:
        if child.dep_ in {"dobj", "obj", "pobj", "attr", "dative"} and is_content_token(child):
            return child
    # prepositional objects
    for child in verb.children:
        if child.dep_ == "prep":
            for gc in child.children:
                if gc.dep_ in {"pobj"} and is_content_token(gc):
                    return gc
    return None


VALID_SINGLETONS = {"price", "cost", "time", "phone", "name", "date", "address", "email", "number", "score"}


def extract_label_from_doc(words: List[str], edges: List[tuple]) -> str:
    """Use dependency information to produce a verb_object or informative noun-phrase label.

    This is more robust than returning raw ROOT tokens which often yield interrogatives or
    auxiliaries (e.g., "what", "do"). We prefer verb+object, then noun chunks, then
    filtered singletons.
    """

    if not words:
        return "unknown"

    nlp = _load_spacy_model()
    doc = nlp(" ".join(words))

    verb = choose_main_verb(doc)
    if verb is not None:
        obj = choose_object_token(verb)
        if obj is not None:
            verb_form = clean_token(verb)
            chunk = noun_chunk_for_token(obj, doc)
            obj_phrase = phrase_from_chunk_filtered(chunk, doc) or (None if obj.pos_ == "PROPN" else clean_token(obj))
            label = f"{verb_form}_{obj_phrase}" if obj_phrase else verb_form
            score = 5.0 + (chunk_score(chunk, doc) if chunk is not None else 0.0)
            return label, score

    # fallback: try to find an informative noun chunk
    for token in doc:
        if token.pos_ in {"NOUN", "PROPN"} and token.lemma_.lower() not in {"what", "how", "please", "thing"}:
            chunk = noun_chunk_for_token(token, doc)
            phrase = phrase_from_chunk_filtered(chunk, doc)
            if phrase:
                # prefer multi-word phrases, otherwise only accept whitelisted singletons
                if "_" in phrase or phrase in VALID_SINGLETONS:
                    score = chunk_score(chunk, doc)
                    return phrase, score

    # final fallback: most informative token by POS
    for token in doc:
        if is_content_token(token) and token.lemma_.isalpha() and len(token.lemma_) > 2 and token.pos_ != "PROPN":
            return clean_token(token), 1.0

    return words[0].lower(), 0.0


def label_cluster(samples: List[Dict[str, object]]) -> Dict[int, str]:
    """Aggregate candidate labels across cluster_texts with simple weighted voting.

    Weight multi-token phrases higher so they outrank weak single-token labels.
    Return a mapping cluster_id -> chosen_label.
    """

    # Build per-cluster texts
    cluster_texts: Dict[int, List[str]] = defaultdict(list)
    for sample in samples:
        cid = sample["cluster"]
        text = " ".join(sample.get("words", []))
        cluster_texts[cid].append(text)

    STOP = {
        "what",
        "how",
        "when",
        "where",
        "why",
        "which",
        "can",
        "could",
        "would",
        "should",
        "please",
        "tell",
        "give",
        "show",
        "find",
        "look",
        "go",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "the",
        "a",
        "an",
        "i",
        "you",
        "my",
        "your",
    }
    # Add a few more common filler tokens
    STOP.update({"for", "who", "today", "much", "photos", "list", "show", "top", "best", "most", "new", "latest"})

    BAD_LABELS = {
        "go",
        "tell",
        "find",
        "look",
        "give",
        "time",
        "kind",
        "phone",
        "what",
        "how",
        "when",
        "where",
        "why",
        "the",
    }

    def normalize_text(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s_]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def cluster_theme_label(texts: List[str]) -> Optional[str]:
        cleaned = []
        for t in texts:
            toks = [w for w in normalize_text(t).split() if w not in STOP and len(w) > 2]
            cleaned.append(" ".join(toks))
        if not any(cleaned):
            return None
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        try:
            X = vec.fit_transform(cleaned)
        except Exception:
            return None
        scores = X.sum(axis=0).A1
        terms = vec.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
        # Prefer multi-word terms (bigrams) first
        for term, _ in ranked:
            if " " in term:
                parts = term.split()
                if any(p in STOP for p in parts):
                    continue
                term_key = term.replace(" ", "_")
                if term_key in BAD_LABELS:
                    continue
                return term_key
        # Then prefer longer unigrams
        for term, _ in ranked:
            parts = term.split()
            if len(parts) != 1:
                continue
            tok = parts[0]
            if tok in STOP or tok in BAD_LABELS:
                continue
            if len(tok) <= 4:
                continue
            return tok
        return None

    def accept_label(label: Optional[str]) -> bool:
        if not label:
            return False
        if label in BAD_LABELS:
            return False
        parts = label.split("_")
        if len(parts) == 1 and parts[0] in BAD_LABELS:
            return False
        if any(p.isdigit() for p in parts):
            return False
        if len(label) < 3:
            return False
        return True

    # Implement strict ACTION-OBJECT extraction per-paper and cluster voting.
    nlp = _load_spacy_model()

    BAD_ACTIONS = {
        "be",
        "do",
        "have",
        "go",
        "tell",
        "say",
        "get",
        "make",
        "give",
        "look",
    }
    BAD_OBJECTS = {
        "thing",
        "stuff",
        "something",
        "someone",
        "way",
        "time",
        "much",
        "many",
        "what",
        "who",
        "how",
        "today",
        "list",
        "name",
    }

    def extract_action_object_from_text(text: str) -> Optional[str]:
        doc = nlp(text)
        root = None
        for tok in doc:
            if tok.dep_ == "ROOT" and tok.pos_ == "VERB":
                root = tok
                break
        if root is None:
            return None
        action = root.lemma_.lower()
        if action in BAD_ACTIONS:
            return None
        obj = None
        for child in root.children:
            if child.dep_ in {"dobj", "obj"}:
                obj = child
                break
        if obj is None:
            for child in root.children:
                if child.dep_ == "prep":
                    for grand in child.children:
                        if grand.dep_ == "pobj":
                            obj = grand
                            break
                    if obj is not None:
                        break
        if obj is None:
            return None
        object_word = obj.lemma_.lower()
        if object_word in BAD_OBJECTS:
            return None
        # avoid person/place/org names as sole object
        if obj.ent_type_ and obj.ent_type_ in BLACKLIST_ENT_TYPES:
            return None
        return f"{action}_{object_word}"

    cluster_to_pairs = defaultdict(list)
    for sample in samples:
        cid = sample["cluster"]
        text = " ".join(sample.get("words", []))
        pair = extract_action_object_from_text(text)
        if pair:
            cluster_to_pairs[cid].append(pair)

    chosen: Dict[int, str] = {}
    for cid, pairs in cluster_to_pairs.items():
        if not pairs:
            continue
        most = Counter(pairs).most_common(1)[0][0]
        chosen[cid] = most

    # For clusters with no valid pair, mark unknown
    for cid in cluster_texts.keys():
        if cid not in chosen:
            chosen[cid] = "unknown"

    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oos-path", type=str, required=True)
    parser.add_argument("--encoder-name", type=str, default="roberta-base")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--num-clusters", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_config = checkpoint.get("model_config", {})
    checkpoint_encoder = model_config.get("encoder_name", checkpoint.get("encoder_name", args.encoder_name))
    checkpoint_graph_hidden_size = model_config.get("graph_hidden_size", checkpoint.get("graph_hidden_size", 256))
    checkpoint_num_graph_layers = model_config.get("num_graph_layers", checkpoint.get("num_graph_layers", 2))
    checkpoint_use_reject_head = model_config.get("use_reject_head", False)
    label_map = checkpoint.get("label_map", {})
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_encoder)

    records = load_records(args.oos_path, require_label=False)
    records = parse_and_cache(records, Path(args.cache_dir) / "oos_discovery_parsed.pt")
    dataset = IntentDataset(records, tokenizer, label_map, max_length=args.max_length, require_label=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=build_collate_fn(tokenizer.pad_token_id or 0))

    model = SyntaxAwareIntentModel(
        encoder_name=checkpoint_encoder,
        num_labels=len(label_map),
        graph_hidden_size=checkpoint_graph_hidden_size,
        num_graph_layers=checkpoint_num_graph_layers,
        use_reject_head=checkpoint_use_reject_head,
        use_graph=model_config.get("use_graph", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    embeddings = sentence_embedding(model, loader, device)
    clusters = cluster_embeddings(embeddings, num_clusters=args.num_clusters)

    samples = []
    for record, cluster_id in zip(records, clusters):
        samples.append({**record, "cluster": int(cluster_id)})

    labels = label_cluster(samples)
    # Also include a few example utterances per cluster for inspection
    cluster_examples = defaultdict(list)
    for record in samples:
        cid = record["cluster"]
        if len(cluster_examples[cid]) < 5:
            cluster_examples[cid].append(" ".join(record.get("words", [])))

    out = {"cluster_labels": labels, "cluster_examples": dict(cluster_examples)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
