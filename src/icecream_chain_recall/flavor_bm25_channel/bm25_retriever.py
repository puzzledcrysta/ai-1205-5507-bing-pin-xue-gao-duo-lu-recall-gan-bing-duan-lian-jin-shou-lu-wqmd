"""Order-independent alias union-find canonicalization and Okapi BM25 retriever."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from icecream_chain_recall.flavor_bm25_channel.contracts import AliasEquivalenceClass, Bm25ChannelHit
from icecream_chain_recall.frozen_intent_embed.contracts import FrozenSkuDoc

TOKEN_SPLIT_RE = re.compile(r"[\s,;|/]+")


class AliasUnionFind:
    """Order-independent equivalence-class canonicalizer selecting deterministic representative."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    @staticmethod
    def normalize_key(token: str) -> str:
        return token.strip().lower()

    def _find(self, item: str) -> str:
        key = self.normalize_key(item)
        if key not in self._parent:
            self._parent[key] = key
            return key
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != key:
            nxt = self._parent[key]
            self._parent[key] = root
            key = nxt
        return root

    def merge_group(self, terms: list[str] | tuple[str, ...]) -> str:
        cleaned = [self.normalize_key(t) for t in terms if self.normalize_key(t)]
        if not cleaned:
            return ""
        roots = {self._find(t) for t in cleaned}
        # Representative is always the lexicographically smallest member across the entire class
        members: set[str] = set()
        for node in list(self._parent):
            if self._find(node) in roots:
                members.add(node)
        members.update(cleaned)
        rep = min(members)
        for m in members:
            self._parent[m] = rep
        return rep

    def canonicalize(self, term: str) -> str:
        key = self.normalize_key(term)
        if not key or key not in self._parent:
            return key
        return self._find(key)

    def equivalence_classes(self) -> list[AliasEquivalenceClass]:
        groups: dict[str, list[str]] = defaultdict(list)
        for node in sorted(self._parent):
            groups[self._find(node)].append(node)
        return [
            AliasEquivalenceClass(representative=rep, members=tuple(sorted(members)))
            for rep, members in sorted(groups.items())
        ]


def tokenize_with_aliases(text: str, alias_uf: AliasUnionFind) -> list[str]:
    raw_parts = [p for p in TOKEN_SPLIT_RE.split(text.strip()) if p]
    return [alias_uf.canonicalize(p) for p in raw_parts]


def run_bm25_retrieval(
    query_text: str,
    catalog: list[FrozenSkuDoc],
    alias_uf: AliasUnionFind,
    required_pack_alias: str = "",
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[Bm25ChannelHit]:
    if not catalog:
        return []

    doc_tokens: dict[str, list[str]] = {}
    doc_freq: Counter[str] = Counter()
    for doc in catalog:
        raw_terms = list(doc.flavor_tokens) + TOKEN_SPLIT_RE.split(doc.title) + [doc.brand, doc.pack_form]
        toks = [alias_uf.canonicalize(t) for t in raw_terms if t.strip()]
        doc_tokens[doc.sku_id] = toks
        for term in set(toks):
            doc_freq[term] += 1

    n_docs = len(catalog)
    avg_dl = sum(len(v) for v in doc_tokens.values()) / max(n_docs, 1)
    q_terms = tokenize_with_aliases(query_text, alias_uf)
    canon_req_pack = alias_uf.canonicalize(required_pack_alias) if required_pack_alias.strip() else ""

    scored: list[tuple[str, float, str]] = []
    for doc in catalog:
        canon_pack = alias_uf.canonicalize(doc.pack_form)
        if canon_req_pack and canon_pack != canon_req_pack:
            continue
        toks = doc_tokens[doc.sku_id]
        tf_map = Counter(toks)
        dl = len(toks)
        score = 0.0
        for qt in q_terms:
            tf = tf_map.get(qt, 0)
            if tf == 0:
                continue
            df = doc_freq.get(qt, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1e-6)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
        scored.append((doc.sku_id, round(score, 8), canon_pack))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return [
        Bm25ChannelHit(sku_id=sid, bm25_score=sc, canonical_pack=cp, rank=idx)
        for idx, (sid, sc, cp) in enumerate(scored[:top_k], start=1)
    ]
