"""Chronological examples and point-in-time Item co-occurrence counts."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from heapq import nlargest
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Example:
    user: int
    cutoff: int
    target: int
    history: tuple[int, ...]


def interaction_digest(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_interactions(path):
    """Read user_id, item_id, unix_timestamp. ID zero is reserved for padding."""
    interactions = defaultdict(list)
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                user, item, timestamp = map(int, line.split())
                if user <= 0 or item <= 0:
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: expected positive user/item IDs and a timestamp") from error
            interactions[user].append((timestamp, item))
    if not interactions:
        raise ValueError(f"No interactions in {path}")
    return {user: sorted(events, key=lambda event: event[0]) for user, events in sorted(interactions.items())}


def split_interactions(interactions):
    """Use leave-two-out for users with at least three interactions."""
    train = {}
    valid = {}
    test = {}
    for user, events in interactions.items():
        if len(events) >= 3:
            train[user], valid[user], test[user] = events[:-2], events[-2:-1], events[-1:]
        else:
            train[user], valid[user], test[user] = events, [], []
    return train, valid, test


def make_examples(train, valid, test, max_len, augment):
    examples = {"train": [], "valid": [], "test": []}
    for user, train_events in train.items():
        history = train_events + valid[user]
        for phase, targets in (
            ("train", train_events[1:] if augment else train_events[-1:]),
            ("valid", valid[user]),
            ("test", test[user]),
        ):
            timeline = train_events if phase != "test" else history
            for cutoff, target in targets:
                end = bisect_left(timeline, cutoff, key=lambda event: event[0])
                items = tuple(item for _, item in timeline[max(0, end - max_len):end])
                if items:
                    examples[phase].append(Example(user, cutoff, target, items))
    return examples


def pad_history(items, max_len):
    padded = np.zeros(max_len, dtype=np.int32)
    if items:
        padded[-len(items):] = items
    return padded


class ItemCooccurrence:
    """Sparse, time-aware co-occurrences with optional semantic reweighting."""

    EPS = 1e-8

    def __init__(self, train, semantic_embeddings=None, rho=0.5):
        self.edges = defaultdict(dict)
        self.frequencies = defaultdict(list)
        self.rho = rho
        self.semantic_embeddings = semantic_embeddings
        self.semantic_factors = {}
        for events in train.values():
            if semantic_embeddings is None:
                # Preserve the original one-vote-per-user count for legacy ablations.
                first_seen = {}
                for timestamp, item in events:
                    first_seen.setdefault(item, timestamp)
                positions = first_seen.items()
            else:
                positions = [(item, timestamp) for timestamp, item in events]
                for item, timestamp in positions:
                    self.frequencies[item].append(timestamp)
            for (left, left_time), (right, right_time) in combinations(positions, 2):
                if left == right:
                    continue
                times = self.edges[left].get(right)
                if times is None:
                    times = []
                    self.edges[left][right] = times
                    self.edges[right][left] = times
                times.append(max(left_time, right_time))
        for timestamps in self.frequencies.values():
            timestamps.sort()
        for item, neighbors in self.edges.items():
            for neighbor, times in neighbors.items():
                if item < neighbor:
                    times.sort()

    def count(self, item, neighbor, cutoff):
        return bisect_left(self.edges.get(item, {}).get(neighbor, ()), cutoff)

    def _inverse_similarity(self, item):
        """Cache only static factors on existing edges, never a dense catalog matrix."""
        if item not in self.semantic_factors:
            ids = np.fromiter(self.edges[item], dtype=np.int64)
            anchor = np.asarray(self.semantic_embeddings[item], dtype=np.float32)
            anchor = anchor / max(np.linalg.norm(anchor), self.EPS)
            factors = np.empty(len(ids), dtype=np.float32)
            for start in range(0, len(ids), 512):
                chunk = ids[start:start + 512]
                vectors = np.asarray(self.semantic_embeddings[chunk], dtype=np.float32)
                norms = np.linalg.norm(vectors, axis=1)
                cosine = np.einsum("ij,j->i", vectors, anchor) / np.maximum(norms, self.EPS)
                factors[start:start + len(chunk)] = 1.0 / (np.maximum(cosine, 0.0) + self.EPS)
            self.semantic_factors[item] = factors
        return self.semantic_factors[item]

    def _semantic_row(self, item, cutoff):
        """RowNorm(A_col / (relu(cosine) + eps)) before any sampling."""
        neighbors = self.edges.get(item)
        if not neighbors:
            return []
        factors = self._inverse_similarity(item)
        anchor_frequency = bisect_left(self.frequencies[item], cutoff)
        row = []
        for (neighbor, times), factor in zip(neighbors.items(), factors):
            count = bisect_left(times, cutoff)
            if count:
                frequency = bisect_left(self.frequencies[neighbor], cutoff)
                correction = ((anchor_frequency + self.EPS) * (frequency + self.EPS)) ** self.rho
                row.append((neighbor, count * float(factor) / correction))
        # The global maximum is a common scalar and cancels under row normalization.
        total = sum(weight for _, weight in row)
        return [(neighbor, weight / total) for neighbor, weight in row]

    def pairs(self, history, cutoff, neighbors_per_item, max_pairs):
        if self.semantic_embeddings is not None:
            candidates = {}
            for item in dict.fromkeys(reversed(history)):
                row = self._semantic_row(item, cutoff)
                for neighbor, weight in nlargest(neighbors_per_item, row, key=lambda x: (x[1], -x[0])):
                    edge = (min(item, neighbor), max(item, neighbor))
                    if edge not in candidates or weight > candidates[edge][2]:
                        candidates[edge] = (item, neighbor, weight)
            return nlargest(max_pairs, candidates.values(), key=lambda pair: pair[2])

        result = []
        seen = set()
        for item in dict.fromkeys(reversed(history)):
            neighbors = (
                (neighbor, bisect_left(times, cutoff))
                for neighbor, times in self.edges.get(item, {}).items()
            )
            for neighbor, count in nlargest(neighbors_per_item, neighbors, key=lambda pair: (pair[1], -pair[0])):
                edge = (min(item, neighbor), max(item, neighbor))
                if count and edge not in seen:
                    result.append((item, neighbor, count))
                    seen.add(edge)
        return nlargest(max_pairs, result, key=lambda pair: pair[2])
