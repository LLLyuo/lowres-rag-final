# -*- coding: utf-8 -*-
"""Load the pre-processed Belebele Bengali benchmark and cached DeepSeek results."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")


def _load_json(name):
    with open(os.path.join(PROCESSED, name), encoding="utf-8") as f:
        return json.load(f)


class Dataset(object):
    """All artifacts are cached outputs from previous real runs; no API key is needed."""

    def __init__(self, processed=None):
        self.processed = processed or PROCESSED
        self.train = _load_json("train.json")
        self.val = _load_json("val.json")
        self.test = _load_json("test.json")
        self.test_translated = _load_json("test_translated.json")
        # Official English parallel version of the same Belebele questions (for display/demo only).
        self.test_en_official = _load_json("test_en_official.json")
        self.kb_en = _load_json("kb_en.json")
        self.kb_bn = _load_json("kb_bn.json")
        self.keys = _load_json("kb_keys.json")
        self.key_index = {k: i for i, k in enumerate(self.keys)}
        self.api_raw = _load_json("api_results.json")
        self.api_final = _load_json("api_results_final.json")
        self.results_summary = _load_json("results_summary.json")

        def arr(name):
            return np.load(os.path.join(self.processed, name))

        self.e5_train_q = arr("e5_train_q.npy")
        self.e5_val_q = arr("e5_val_q.npy")
        self.e5_test_q = arr("e5_test_q.npy")
        self.e5_train_opts = arr("e5_train_opts.npy")
        self.e5_val_opts = arr("e5_val_opts.npy")
        self.e5_test_opts = arr("e5_test_opts.npy")
        self.e5_kb_en = arr("e5_kb_en.npy")
        self.e5_kb_bn = arr("e5_kb_bn.npy")
        self.retrieval_bm25 = arr("test_retrieval_bm25.npy")
        self.retrieval_e5_en = arr("test_retrieval_e5_en.npy")
        self.retrieval_contrastive = arr("test_retrieval_contrastive.npy")

    def gold_indices(self, split):
        rows = getattr(self, split)
        return np.array([self.key_index[r["link"]] for r in rows], dtype=int)

    def gold_answers(self, split="test"):
        return np.array([r["answer"] for r in getattr(self, split)], dtype=int)

    def docs_bn(self):
        return [self.kb_bn[k] for k in self.keys]

    def docs_en(self):
        return [self.kb_en[k] for k in self.keys]

    def final_by_name(self, name):
        return next(x for x in self.api_final if x["name"] == name)

    def raw_by_name(self, name):
        return next(x for x in self.api_raw if x["name"] == name)
