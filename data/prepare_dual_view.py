"""Warm up Item IDs and export frozen, point-in-time dual-view features."""

import argparse
from collections import deque
from itertools import groupby
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dual_view_data import interaction_digest, load_interactions, make_examples, pad_history, split_interactions
from models.behavioral_embedding import (
    BEHAVIOR_PREFIX, BEHAVIOR_SUFFIX, QWEN_EMBEDDING, BehavioralEmbedding, SemanticEmbedding,
    atomic_torch_save, load_embedding_model,
)


# Separate items with a blank line and fields with a single newline.
ITEM_SEPARATOR = "\n\n"


def batches(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def transition_windows(events, max_len):
    items = [item for _, item in events]
    for start in range(0, len(items) - 1, max_len - 1):
        yield items[start:start + max_len]


def warmup(args, train, catalog, digest, device):
    backbone, tokenizer, revision = load_embedding_model(args.model, args.revision, device)
    capacity = args.id_capacity if args.id_capacity is not None else max(50000, len(catalog))
    model = BehavioralEmbedding(
        backbone, tokenizer, catalog, capacity, args.behavior_prompt, args.behavior_suffix
    )
    model.to(device)
    if args.epochs == 0:
        model.save(args.checkpoint, args.model, revision, digest)
        return
    if args.gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.train()

    windows = [
        window for events in train.values() for window in transition_windows(events, args.max_len)
    ]
    if not windows:
        raise ValueError("The training split has no Item-to-Item transitions")
    loader = DataLoader(windows, batch_size=args.batch_size, shuffle=True, collate_fn=list)
    optimizer = torch.optim.AdamW(model.item_table.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for epoch in range(args.epochs):
        total = 0.0
        transitions = 0
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for step, sequences in enumerate(loader, 1):
            count = sum(len(items) - 1 for items in sequences)
            loss = model.ntp_loss(sequences, args.logit_chunk_size, args.ntp_eos)
            (loss * count).backward()
            pending += count
            if step % args.grad_accum_steps == 0 or step == len(loader):
                # Match a single full-batch token mean, including the final incomplete group.
                model.item_table.weight.grad.div_(pending)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            total += loss.detach().item() * count
            transitions += count
        print(f"Epoch {epoch + 1}: item NTP = {total / transitions:.6f}", flush=True)
        model.save(args.checkpoint, args.model, revision, digest)


def item_descriptions(args, catalog):
    id_map = json.loads(args.id_map.read_text(encoding="utf-8"))["id2item"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    descriptions = {}
    missing = 0
    for item in catalog:
        raw_item = str(id_map[str(item)])
        record = metadata.get(raw_item) or {}
        fields = []
        for field in args.item_fields:
            value = record.get(field)
            if value:
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                fields.append(f"{field}: {text}")
        if fields:
            descriptions[item] = "\n".join(fields)
        else:
            missing += 1
            descriptions[item] = "Item description unavailable."
    if missing == len(catalog):
        raise ValueError("None of the selected item fields were found in the catalog metadata")
    if missing:
        print(f"Using the missing-description text for {missing} items.", flush=True)
    return descriptions


def topk_rows(scores, candidates, anchors, k):
    result = torch.zeros((len(anchors), k), dtype=torch.long)
    take = min(scores.size(1), k)
    if take:
        scores[torch.arange(len(anchors)), anchors] = -torch.inf
        scores.masked_fill_(candidates[None, :] == 0, -torch.inf)
        values, indices = scores.topk(take, dim=1)
        result[:, :take] = candidates[indices].masked_fill(~values.isfinite(), 0)
    return result


def build_snapshot_features(
    examples, train, valid, behavior, semantic, descriptions, max_len, batch_size, ks,
    separator=ITEM_SEPARATOR,
):
    """Move the candidate index through cutoffs and encode a history only when it changes."""
    width = behavior.item_table.embedding_dim
    users = {user: index for index, user in enumerate(train)}
    history_users = [0]
    history_items = [pad_history((), max_len)]
    history_rows = {}
    result = {
        phase: {
            "history_row": torch.zeros(len(rows), dtype=torch.long),
            "neighbor_rows": torch.zeros((len(rows), sum(ks)), dtype=torch.long),
        }
        for phase, rows in examples.items()
    }
    # Index both views by the exact visible history, including evaluation and neighbor snapshots.
    history_views = [torch.zeros(2, width, dtype=torch.float16)]

    for phases, include_valid in ((("train", "valid"), False), (("test",), True)):
        timelines = {user: deque(maxlen=max_len) for user in users}
        events = sorted(
            (timestamp, user, order, item)
            for user in users
            for order, (timestamp, item) in enumerate(train[user] + (valid[user] if include_valid else []))
        )
        scheduled = sorted(
            (sample.cutoff, phase, idx, sample)
            for phase in phases for idx, sample in enumerate(examples[phase])
        )
        active_ids = torch.zeros(len(users), dtype=torch.long)
        active_views = torch.zeros((2, len(users), width), dtype=torch.float32)
        cursor = 0

        for cutoff, group in groupby(scheduled, key=lambda entry: entry[0]):
            changed = {}
            while cursor < len(events) and events[cursor][0] < cutoff:
                _, user, _, item = events[cursor]
                timelines[user].append(item)
                changed[user] = None
                cursor += 1
            for chunk in batches(list(changed), batch_size):
                histories = [tuple(timelines[user]) for user in chunk]
                indices = [users[user] for user in chunk]
                active_views[0, indices] = behavior.encode(histories).cpu()
                texts = [separator.join(descriptions[item] for item in history) for history in histories]
                active_views[1, indices] = semantic.encode(texts).cpu()
                for user, history in zip(chunk, histories):
                    key = (user, history)
                    if key not in history_rows:
                        history_rows[key] = len(history_items)
                        history_items.append(pad_history(history, max_len))
                        history_users.append(user)
                        history_views.append(active_views[:, users[user]].half())
                    active_ids[users[user]] = history_rows[key]

            for chunk in batches(list(group), batch_size):
                indices = torch.tensor([users[sample.user] for _, _, _, sample in chunk])
                query = active_views[:, indices]
                neighbors = torch.cat([
                    topk_rows(query[view] @ active_views[view].T, active_ids, indices, k)
                    for view, k in enumerate(ks)
                ], dim=1)
                for row, (_, phase, idx, _) in enumerate(chunk):
                    result[phase]["history_row"][idx] = active_ids[indices[row]]
                    result[phase]["neighbor_rows"][idx] = neighbors[row]
        print(f"Exported neighbor features for {', '.join(phases)}", flush=True)

    return result, torch.tensor(history_users), torch.from_numpy(np.stack(history_items)), torch.stack(history_views)


def export(args, train, valid, test, catalog, digest, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["item_ids"] != catalog or checkpoint["interactions_digest"] != digest:
        raise ValueError("Warmup checkpoint and timestamped interactions belong to different data")
    backbone, tokenizer, revision = load_embedding_model(
        checkpoint["model_name"], checkpoint["revision"], device
    )
    behavior = BehavioralEmbedding(
        backbone, tokenizer, catalog, checkpoint["weight"].size(0), checkpoint["prompt"],
        # Older checkpoints have a prefix only.
        suffix=checkpoint.get("suffix_prompt", ""),
    )
    behavior.item_table.load_state_dict({"weight": checkpoint["weight"]})
    behavior.to(device).requires_grad_(False).eval()
    semantic = SemanticEmbedding(backbone, tokenizer)
    descriptions = item_descriptions(args, catalog)
    item_embeddings = torch.zeros((max(catalog) + 1, behavior.item_table.embedding_dim), dtype=torch.float16)
    for chunk in batches(catalog, args.batch_size):
        item_embeddings[chunk] = semantic.encode([descriptions[item] for item in chunk]).cpu().half()
    print(f"Longest semantic item input: {semantic.longest_input} tokens", flush=True)
    semantic.longest_input = 0

    examples = make_examples(train, valid, test, args.max_len, args.aug)
    ks = (args.behavior_k, args.semantic_k)
    features, history_users, history_items, history_views = build_snapshot_features(
        examples, train, valid, behavior, semantic, descriptions, args.max_len, args.batch_size, ks,
        separator=args.semantic_separator,
    )
    print(f"Longest semantic history input: {semantic.longest_input} tokens", flush=True)
    atomic_torch_save({
        "version": 2,
        "artifact_id": uuid4().hex,
        "interactions_digest": digest,
        "model_name": checkpoint["model_name"],
        "model_revision": revision,
        "item_fields": list(args.item_fields),
        "semantic_truncation": False,
        "behavior_prompt": behavior.prompt,
        "behavior_suffix": behavior.suffix_prompt,
        "semantic_separator": args.semantic_separator,
        "catalog": catalog,
        "max_len": args.max_len,
        "augment": args.aug,
        "ks": list(ks),
        "item_embeddings": item_embeddings,
        "history_users": history_users,
        "history_items": history_items,
        "history_views": history_views,
        "features": features,
    }, args.artifact)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("warmup", "export"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--interactions", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--id-map", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--model", default=QWEN_EMBEDDING)
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--id-capacity", type=int, help="Defaults to max(50000, catalog size)")
    parser.add_argument("--behavior-prompt", default=BEHAVIOR_PREFIX, help="Warmup prefix saved in the checkpoint")
    parser.add_argument("--behavior-suffix", default=BEHAVIOR_SUFFIX, help="Warmup suffix saved in the checkpoint")
    parser.add_argument("--ntp-eos", action="store_true")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--logit-chunk-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3, help="0 exports the initial ID table for ablations")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--max-len", type=int, help="Defaults to 100 for warmup and 50 for export")
    parser.add_argument("--semantic-separator", default=ITEM_SEPARATOR,
                        help="Literal separator between items in a user's text history (export only)")
    parser.add_argument("--item-fields", nargs="+", default=["title", "description", "categories"])
    parser.add_argument("--behavior-k", type=int, default=5)
    parser.add_argument("--semantic-k", type=int, default=5)
    parser.add_argument("--aug", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.max_len is None:
        args.max_len = 100 if args.command == "warmup" else 50
    if args.grad_accum_steps < 1 or args.weight_decay < 0:
        parser.error("Gradient accumulation must be positive and weight decay must be nonnegative")
    if args.id_capacity is not None and args.id_capacity < 1:
        parser.error("ID capacity must be positive")
    if args.max_len < 2 or args.batch_size < 1 or args.epochs < 0:
        parser.error("max-len must be at least two, batch size must be positive and epochs cannot be negative")
    if min(args.behavior_k, args.semantic_k) < 0 or args.lr <= 0 or args.logit_chunk_size < 1:
        parser.error("Top-K counts cannot be negative; learning rate and logit chunk size must be positive")
    args.interactions = args.interactions or args.data_dir / "inter_timed.txt"
    args.checkpoint = args.checkpoint or args.data_dir / "dual_view_warmup.pt"
    args.artifact = args.artifact or args.data_dir / "dual_view_features.pt"
    args.id_map = args.id_map or args.data_dir / "id_map.json"
    args.metadata = args.metadata or args.data_dir / "item2attributes.json"

    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    interactions = load_interactions(args.interactions)
    catalog = sorted({item for events in interactions.values() for _, item in events})
    train, valid, test = split_interactions(interactions)
    digest = interaction_digest(args.interactions)
    device = torch.device(args.device)
    if args.command == "warmup":
        warmup(args, train, catalog, digest, device)
    else:
        export(args, train, valid, test, catalog, digest, device)


if __name__ == "__main__":
    main()
