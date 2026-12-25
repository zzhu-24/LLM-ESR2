"""Batches for the dual-view recommender backed by frozen snapshot features."""

from bisect import bisect_left
from collections import Counter
from math import log1p
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.dual_view_data import (
    ItemCooccurrence, interaction_digest, load_interactions, make_examples, split_interactions,
)
from generators.generator import Generator


def sample_items(catalog, count, eligible, rng=random):
    """Uniform unique negatives, with a bounded fallback for dense exclusions."""
    chosen = set()
    for _ in range(4 * count):
        if len(chosen) == count:
            break
        item = rng.choice(catalog)
        if eligible(item):
            chosen.add(item)
    if len(chosen) < count:
        remaining = [item for item in catalog if item not in chosen and eligible(item)]
        chosen.update(rng.sample(remaining, min(count - len(chosen), len(remaining))))
    return sorted(chosen)


class DualViewDataset(Dataset):
    def __init__(self, args, phase, examples, timelines, artifact, graph=None):
        self.args = args
        self.examples = examples
        self.phase = phase
        self.timelines = timelines
        self.catalog = artifact["catalog"]
        self.features = artifact["features"][phase]
        self.history_items = artifact["history_items"]
        self.history_users = artifact["history_users"]
        self.history_views = artifact["history_views"]
        self.behavior_k = artifact["ks"][0]
        self.graph = graph
        self.training = phase == "train"
        self.neg_count = args.train_neg if self.training else args.test_neg
        if not self.training and args.do_emb:
            self.neg_count = 0
        self.var_name = ["seq", "pos", "neg", "user_id", "cutoff", "context_seq",
                         "u_behavior", "u_semantic", "neighbor_features"]
        if self.training:
            self.var_name += ["neighbor_seq", "neighbor_views",
                              "cf_pairs", "cf_weights", "cf_neg"]

    def __len__(self):
        return len(self.examples)

    def _history_batch(self, rows):
        # Keep retrieval order and both memberships when the same user occurs in both views.
        slots = {}
        padded_rows = torch.zeros_like(rows)
        views = torch.zeros(len(rows), 2, dtype=torch.bool)
        for rank, row in enumerate(rows.tolist()):
            if not row:
                continue
            user = int(self.history_users[row])
            if user not in slots:
                slots[user] = len(slots)
                padded_rows[slots[user]] = row
            views[slots[user], int(rank >= self.behavior_k)] = True
        histories = self.history_items[padded_rows, -self.args.neighbor_max_len:].long()
        return histories, views, padded_rows

    def _cf_inputs(self, sample):
        args = self.args
        pairs = np.zeros((args.cf_max_pairs, 2), dtype=np.int64)
        weights = np.zeros(args.cf_max_pairs, dtype=np.float32)
        negatives = np.zeros((args.cf_max_pairs, args.cf_negatives), dtype=np.int64)
        if self.graph is None:
            return pairs, weights, negatives
        for index, (item, neighbor, weight) in enumerate(self.graph.pairs(
            sample.history, sample.cutoff, args.cf_positives_per_item, args.cf_max_pairs
        )):
            sampled = sample_items(
                self.catalog, args.cf_negatives,
                lambda candidate: candidate != item and not self.graph.count(item, candidate, sample.cutoff),
            )
            if sampled:
                pairs[index] = (item, neighbor)
                if args.cf_edge_weight == "log_count":
                    weight = log1p(weight)
                elif args.cf_edge_weight == "uniform":
                    weight = 1.0
                weights[index] = weight
                negatives[index, :len(sampled)] = sampled
        return pairs, weights, negatives

    def __getitem__(self, index):
        sample = self.examples[index]
        timeline = self.timelines[sample.user]
        end = bisect_left(timeline, sample.cutoff, key=lambda event: event[0])
        seen = {item for _, item in timeline[:end]}
        seen.add(sample.target)
        rng = random if self.training else random.Random(
            f"{self.args.eval_seed}:{self.phase}:{sample.user}:{sample.cutoff}"
        )
        negatives = sample_items(self.catalog, self.neg_count, lambda item: item not in seen, rng)
        if len(negatives) < self.neg_count:
            raise ValueError(
                f"User {sample.user} has only {len(negatives)} eligible negative candidates; "
                f"reduce {'--train_neg' if self.training else '--test_neg'}"
            )

        history_row = self.features["history_row"][index]
        neighbors = self.features["neighbor_rows"][index]
        histories, membership, neighbor_rows = self._history_batch(neighbors)
        source = self.args.dual_view_context
        if source == "none":
            context = histories[:0]
        elif source == "both":
            context = histories
        else:
            keep = membership[:, int(source == "semantic")]
            context = histories.masked_fill(~keep[:, None], 0)
        views = self.history_views[history_row].float()
        if not self.training or not (self.args.lambda_behavior or self.args.lambda_semantic):
            neighbor_rows = neighbor_rows[:context.size(0)]
        values = (
            self.history_items[history_row].long(),
            sample.target,
            np.asarray(negatives, dtype=np.int64),
            sample.user,
            sample.cutoff,
            context, views[0], views[1], self.history_views[neighbor_rows],
        )
        if self.training:
            values += (histories, membership, *self._cf_inputs(sample))
        return values


class DualViewGenerator(Generator):
    def _load_dataset(self):
        args = self.args
        data_dir = Path(args.dual_view_data_dir or Path("data") / args.dataset / "handled")
        interactions_path = Path(args.dual_view_interactions or data_dir / "inter_timed.txt")
        artifact_path = Path(args.dual_view_artifact or data_dir / "dual_view_features.pt")
        interactions = load_interactions(interactions_path)
        self.artifact = torch.load(artifact_path, map_location="cpu", weights_only=True, mmap=True)
        artifact = self.artifact
        if artifact.get("version") != 2 or "history_views" not in artifact:
            raise ValueError("User-conditioned adapters require v2 features. Re-run prepare_dual_view export.")
        if artifact["interactions_digest"] != interaction_digest(interactions_path):
            raise ValueError("Re-export dual-view features for the current timestamped interactions")
        if artifact["max_len"] != args.max_len or artifact["augment"] != args.aug:
            raise ValueError("Match --max_len and --aug to the dual-view feature export")
        if args.aug_seq or args.aug_seq_len:
            raise ValueError("Use --aug to generate timestamped prefix examples for the dual-view model")

        train, valid, test = split_interactions(interactions)
        self.examples = make_examples(train, valid, test, args.max_len, args.aug)
        self.timelines = {
            "train": train,
            "valid": train,
            "test": {user: train[user] + valid[user] for user in train},
        }
        self.train = {user: [item for _, item in events] for user, events in train.items()}
        self.valid = {user: [item for _, item in events] for user, events in valid.items()}
        self.test = {user: [item for _, item in events] for user, events in test.items()}
        self.user_num = max(interactions)
        self.item_num = max(artifact["catalog"])
        training = not (args.do_test or args.do_group or args.do_emb)
        self.graph = None
        if training and args.lambda_cf:
            semantic = artifact["item_embeddings"].numpy() if args.cf_edge_weight == "semantic_ratio" else None
            self.graph = ItemCooccurrence(train, semantic, args.cf_rho)
        if training and (not self.examples["train"] or not self.examples["valid"]):
            raise ValueError("Training needs timestamped histories and separate validation targets")
        if not self.examples["test"]:
            raise ValueError("No test examples with a history strictly before the target")

    def make_trainloader(self):
        self.train_dataset = DualViewDataset(
            self.args, "train", self.examples["train"], self.timelines["train"], self.artifact, self.graph
        )
        return DataLoader(
            self.train_dataset,
            batch_size=self.bs,
            shuffle=bool(self.examples["train"]),
            num_workers=self.num_workers,
        )

    def make_evalloader(self, test=False):
        phase = "test" if test else "valid"
        self.eval_dataset = DualViewDataset(
            self.args, phase, self.examples[phase], self.timelines[phase], self.artifact
        )
        return DataLoader(self.eval_dataset, batch_size=100, num_workers=self.num_workers)

    def get_item_pop(self):
        pop = np.zeros(self.item_num + 1)
        counts = Counter(item for items in self.train.values() for item in set(items))
        for item, count in counts.items():
            pop[item] = count
        return pop
