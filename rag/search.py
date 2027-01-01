# -*- coding: utf-8 -*-
"""Evidence path search over a passage graph: seeds -> A* / MCTS -> verifiable evidence path."""
import heapq
import math
import random

import numpy as np


class EvidenceGraph(object):
    def __init__(self, kb_emb, k=8):
        emb = np.asarray(kb_emb, dtype="float32")
        sim = emb @ emb.T
        np.fill_diagonal(sim, -9.0)
        nbrs = np.argsort(-sim, axis=1)[:, :k]
        adj = [set() for _ in range(len(emb))]
        for i in range(len(emb)):
            for j in nbrs[i]:
                adj[i].add(int(j))
                adj[int(j)].add(i)
        self.adj = [sorted(a) for a in adj]
        self.k = k

    def degree(self, i):
        return len(self.adj[i])


def evidence_seeds(raw_row, n=3):
    """Raw multi-view seeds: E5-English, E5-Bengali, BM25 top-n (union, deterministic)."""
    raw = np.asarray(raw_row, dtype="float32")
    out, seen = [], set()
    for ch in (0, 1, 4):
        for j in np.argsort(-raw[:, ch])[:n]:
            j = int(j)
            if j not in seen:
                seen.add(j)
                out.append(j)
    return out


def seeds_only(score, seeds):
    """Baseline: rank all candidates by calibrated score, but only seeds are 'retrieved'."""
    order = sorted(seeds, key=lambda x: -float(score[x]))
    rest = [j for j in np.argsort(-score) if j not in set(seeds)]
    return list(order) + list(rest), len(seeds)


def astar_evidence(score, seeds, adj, budget=20, lam=0.3, k=5):
    """Deterministic best-first evidence path search.

    State = passage node; g = hop depth * lam; h = -calibrated score.
    Starts from raw retrievers' seeds and expands graph neighbours of visited evidence.
    """
    score = np.asarray(score, dtype="float64")
    visited, seen = [], set()
    parent = {}
    best_g = {}
    heap = []
    counter = 0
    for s in seeds:
        if s in seen:
            continue
        seen.add(s)
        parent[s] = None
        best_g[s] = 0
        counter += 1
        heapq.heappush(heap, (-float(score[s]), 0, counter, int(s)))
    while heap and len(visited) < budget:
        f, g, _, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.append(u)
        for v in adj[u]:
            if v in visited:
                continue
            ng = g + 1
            if v not in best_g or ng < best_g[v]:
                best_g[v] = ng
                parent[v] = u
                counter += 1
                heapq.heappush(heap, (lam * ng - float(score[v]), ng, counter, int(v)))
    selected = sorted(visited, key=lambda x: -float(score[x]))[:k]
    path = []
    if selected:
        cur = selected[0]
        while cur is not None:
            path.append(int(cur))
            cur = parent.get(cur)
        path.reverse()
    return dict(selected=[int(x) for x in selected], visited=[int(x) for x in visited],
                path=path, expanded=len(visited), seeds=[int(x) for x in seeds])


def mcts_evidence(score, seeds, adj, n_sim=50, c=1.414, eps=0.2, max_depth=4,
                  seed=0, k=5):
    """MCTS-style exploration: UCB1 over seeds + epsilon-greedy graph rollouts."""
    rng = random.Random(seed)
    score = np.asarray(score, dtype="float64")
    seeds = list(dict.fromkeys(int(s) for s in seeds))
    N = {s: 0 for s in seeds}
    W = {s: 0.0 for s in seeds}
    visited = set()
    best_path, best_node, best_val = [], None, -1e18
    for _ in range(n_sim):
        parentN = sum(N[s] for s in seeds) + 1
        start = max(seeds, key=lambda s: W[s] / (N[s] + 1e-9) +
                    c * math.sqrt(math.log(parentN) / (N[s] + 1e-9)))
        path = [start]
        cur = start
        while len(path) < max_depth:
            nxt = [v for v in adj[cur] if v not in path]
            if not nxt:
                break
            if rng.random() < eps:
                cur = int(rng.choice(nxt))
            else:
                cur = int(max(nxt, key=lambda v: float(score[v])))
            path.append(cur)
        val = max(float(score[x]) for x in path)
        node = max(path, key=lambda x: float(score[x]))
        if val > best_val:
            best_val, best_node, best_path = val, node, list(path)
        for x in path:
            visited.add(x)
            N[x] = N.get(x, 0) + 1
            W[x] = W.get(x, 0.0) + val
            if x not in N:
                N[x] = 0
    selected = sorted(visited, key=lambda x: -float(score[x]))[:k]
    return dict(selected=[int(x) for x in selected], visited=[int(x) for x in visited],
                path=[int(x) for x in best_path], expanded=len(visited), seeds=seeds,
                best_node=int(best_node) if best_node is not None else None)
