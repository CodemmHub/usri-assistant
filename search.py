"""Two search engines over the same passages, so they can be compared fairly.

BM25    matches words (after stemming, so "repairs" matches "repair").
ColBERT matches meaning: every word gets its own vector, and each query word
        is scored against its best matching word in the passage (MaxSim).
"""
import json
import re
import string
from pathlib import Path

import numpy as np
import snowballstemmer
import torch
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi
from safetensors.torch import load_file
from transformers import AutoTokenizer, BertModel

DATA = Path(__file__).parent / "data"
COLBERT = "colbert-ir/colbertv2.0"

STOPWORDS = set(
    "a an and are as at be but by can could do does for from had has have how i "
    "if in is it its me my of on or our should so that the their them then there "
    "these they this to was we what when where which who will with would you your".split()
)
_stem = snowballstemmer.stemmer("english")


def load_passages():
    return json.loads((DATA / "passages.json").read_text(encoding="utf-8"))


def words(text):
    """Lowercase, drop stopwords, stem. Gives BM25 a fair chance."""
    tokens = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return _stem.stemWords(tokens)


class BM25Search:
    def __init__(self, passages):
        self.index = BM25Okapi([words(p["text"]) for p in passages])

    def scores(self, query):
        return np.array(self.index.get_scores(words(query)))


class ColBERTSearch:
    """Small, readable version of ColBERTv2 scoring, using the published weights.

    It skips the paper's index compression, which only matters when there are
    millions of passages.
    """

    QUERY_LEN, DOC_LEN = 32, 256

    def __init__(self, passages):
        self.tok = AutoTokenizer.from_pretrained(COLBERT)
        self.bert = BertModel.from_pretrained(COLBERT, add_pooling_layer=False).eval()
        # The checkpoint has one extra layer that shrinks 768 numbers to 128.
        weights = load_file(hf_hub_download(COLBERT, "model.safetensors"))
        self.shrink = weights["linear.weight"]
        self.punct = {
            self.tok.convert_tokens_to_ids(c) for c in string.punctuation
        }
        # Passages are encoded once, before any question arrives.
        self.docs = [self._encode_doc(p["text"]) for p in passages]

    @torch.no_grad()
    def _vectors(self, ids, mask):
        hidden = self.bert(ids, attention_mask=mask).last_hidden_state
        return torch.nn.functional.normalize(hidden @ self.shrink.T, dim=-1)[0]

    def _with_marker(self, text, marker, max_len):
        # ColBERT adds a marker after [CLS] so BERT knows query from passage.
        ids = self.tok(text, truncation=True, max_length=max_len - 1)["input_ids"]
        return [ids[0], self.tok.convert_tokens_to_ids(marker)] + ids[1:]

    def _encode_doc(self, text):
        ids = self._with_marker(text, "[unused1]", self.DOC_LEN)
        t = torch.tensor([ids])
        vectors = self._vectors(t, torch.ones_like(t))
        keep = [i for i, token in enumerate(ids) if token not in self.punct]
        return vectors[keep]

    def _encode_query(self, text):
        ids = self._with_marker(text, "[unused0]", self.QUERY_LEN)
        real = len(ids)
        # Short queries are padded with [MASK]. BERT fills these with related
        # meaning, which works like a built-in query expansion.
        ids += [self.tok.mask_token_id] * (self.QUERY_LEN - real)
        mask = [1] * real + [0] * (self.QUERY_LEN - real)
        return self._vectors(torch.tensor([ids]), torch.tensor([mask]))

    def scores(self, query):
        q = self._encode_query(query)
        # MaxSim: best passage word for each query word, then add them up.
        return np.array([(q @ d.T).max(dim=1).values.sum().item() for d in self.docs])


def top(engine, query, k=3):
    """Positions of the k best passages, best first."""
    return np.argsort(-engine.scores(query), kind="stable")[:k].tolist()
