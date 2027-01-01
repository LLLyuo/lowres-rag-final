# -*- coding: utf-8 -*-
"""Multi-view retrieval features and BM25 implementation (pure Python + NumPy)."""
import math
import re
from collections import Counter

import numpy as np

FEATURE_NAMES = ["e5_q_en", "e5_q_bn", "e5_opt_max", "e5_opt_mean", "bm25"]
FEATURE_CN = {
    "e5_q_en": "E5 查询—英文证据",
    "e5_q_bn": "E5 查询—孟加拉语证据",
    "e5_opt_max": "选项—证据最大相似度",
    "e5_opt_mean": "选项—证据平均相似度",
    "bm25": "BM25 词法分数",
}


def tokenize(text):
    return re.findall(r"[\u0980-\u09FFA-Za-z0-9]+", str(text).lower())


class BM25(object):
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs_tok = [tokenize(d) for d in docs]
        self.N = len(self.docs_tok)
        self.avgdl = sum(len(d) for d in self.docs_tok) / max(1, self.N)
        df = Counter()
        for d in self.docs_tok:
            df.update(set(d))
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1)
                    for t, n in df.items()}
        self.tf = [Counter(d) for d in self.docs_tok]
        self.dl = [len(d) for d in self.docs_tok]

    def score(self, queries):
        if isinstance(queries, str):
            queries = [queries]
        out = np.zeros((len(queries), self.N), dtype="float32")
        for qi, q in enumerate(queries):
            for di, tf in enumerate(self.tf):
                s = 0.0
                for t in tokenize(q):
                    f = tf.get(t, 0)
                    if not f:
                        continue
                    s += (self.idf.get(t, 0.0) * f * (self.k1 + 1) /
                          (f + self.k1 * (1 - self.b + self.b * self.dl[di] / self.avgdl)))
                out[qi, di] = s
        return out


def _e5_option_scores(opt_emb, kb_en_e):
    """opt_emb: (nq, 4, d); kb_en_e: (N, d) -> (nq, 4, N)."""
    return np.einsum("nqd,kd->nqk", opt_emb, kb_en_e)


def raw_feature_matrix(q_emb, opt_emb, bm25_scores, kb_en_e, kb_bn_e):
    """Return (nq, N, 5) raw retrieval evidence features."""
    s_en = q_emb @ kb_en_e.T
    s_bn = q_emb @ kb_bn_e.T
    s_opt = _e5_option_scores(opt_emb, kb_en_e)
    return np.stack([s_en, s_bn, s_opt.max(axis=1), s_opt.mean(axis=1),
                     np.asarray(bm25_scores, dtype="float32")], axis=-1)


def per_query_zscore(raw, eps=1e-6):
    """FS-Cal step 1: channel-wise mean/variance calibration within each query."""
    raw = np.asarray(raw, dtype="float32")
    mu = raw.mean(axis=1, keepdims=True)
    sd = raw.std(axis=1, keepdims=True) + eps
    return (raw - mu) / sd
