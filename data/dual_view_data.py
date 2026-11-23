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
    """An edge gains one count when a training user has seen both endpoints."""

    def __init__(self, train):
        self.edges = defaultdict(dict)
        for events in train.values():
            first_seen = {}
            for timestamp, item in events:
                first_seen.setdefault(item, timestamp)
            for (left, left_time), (right, right_time) in combinations(first_seen.items(), 2):
                times = self.edges[left].get(right)
                if times is None:
                    times = []
                    self.edges[left][right] = times
                    self.edges[right][left] = times
                times.append(max(left_time, right_time))
        for item, neighbors in self.edges.items():
            for neighbor, times in neighbors.items():
                if item < neighbor:
                    times.sort()

    def count(self, item, neighbor, cutoff):
        return bisect_left(self.edges.get(item, {}).get(neighbor, ()), cutoff)

    def pairs(self, history, cutoff, neighbors_per_item, max_pairs):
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
