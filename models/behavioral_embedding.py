"""Frozen Qwen embedding backbone with an Item-only tied NTP head."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint


QWEN_EMBEDDING = "Qwen/Qwen3-Embedding-4B"
# The model card documents 32K; the tokenizer advertises a different length.
QWEN_CONTEXT_LENGTH = 32768
BEHAVIOR_PREFIX = "Find behavioral correlations from the customer's interaction sequence:"
BEHAVIOR_SUFFIX = "Conclude the customer's interest."


def load_embedding_model(name, revision, device):
    from transformers import AutoModel, AutoTokenizer

    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModel.from_pretrained(name, revision=revision, torch_dtype=dtype)
    model.to(device).requires_grad_(False).eval()
    revision = getattr(model.config, "_commit_hash", None) or revision
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    return model, tokenizer, revision


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


class BehavioralEmbedding(nn.Module):
    def __init__(self, backbone, tokenizer, item_ids, capacity,
                 prompt=BEHAVIOR_PREFIX, suffix=BEHAVIOR_SUFFIX):
        super().__init__()
        if not 0 < len(item_ids) <= capacity:
            raise ValueError(f"Expected up to {capacity} catalog IDs, found {len(item_ids)}")
        if len(set(item_ids)) != len(item_ids) or min(item_ids) <= 0:
            raise ValueError("The Item ID mapping must be unique and exclude PAD")
        if tokenizer.eos_token_id is None:
            raise ValueError("Behavioral pooling requires an EOS token from the tokenizer")

        self.backbone = backbone.requires_grad_(False).eval()
        width = backbone.config.hidden_size
        self.item_table = nn.Embedding(capacity, width)
        nn.init.normal_(self.item_table.weight, std=backbone.config.initializer_range)
        self.item_ids = tuple(item_ids)
        self.item_to_class = {item: index for index, item in enumerate(item_ids)}
        self.prompt = prompt
        self.suffix_prompt = suffix
        self.prefix = tokenizer.encode(prompt, add_special_tokens=False)
        self.suffix = tokenizer.encode(suffix, add_special_tokens=False)
        self.eos = tokenizer.eos_token_id

    def _hidden(self, sequences, append_eos):
        input_layer = self.backbone.get_input_embeddings()
        device = self.item_table.weight.device
        # Keep EOS last so the user readout sees the complete instruction.
        text_ids = self.prefix + self.suffix + ([self.eos] if append_eos else [])
        text = input_layer(torch.tensor(text_ids, device=device, dtype=torch.long))
        prefix, suffix = text[:len(self.prefix)], text[len(self.prefix):]

        rows = []
        for items in sequences:
            classes = torch.tensor(
                [self.item_to_class[item] for item in items], device=device, dtype=torch.long
            )
            item_vectors = self.item_table(classes).to(input_layer.weight.dtype)
            rows.append(torch.cat([prefix, item_vectors, suffix]))
        lengths = torch.tensor([len(row) for row in rows], device=device)
        embeds = pad_sequence(rows, batch_first=True)
        mask = torch.arange(embeds.size(1), device=device)[None, :] < lengths[:, None]
        outputs = self.backbone(inputs_embeds=embeds, attention_mask=mask.long(), use_cache=False)
        return outputs.last_hidden_state, lengths

    def ntp_loss(self, sequences, logit_chunk_size=128, append_eos=False):
        sequences = [items for items in sequences if len(items) > 1]
        if not sequences or logit_chunk_size < 1:
            raise ValueError("NTP needs a transition and a positive logit chunk size")
        hidden, _ = self._hidden([items[:-1] for items in sequences], append_eos)
        # Only item positions predict the next ID. Causal attention hides the suffix here.
        prefix_len = len(self.prefix)
        next_vectors = torch.cat([
            hidden[row, prefix_len:prefix_len + len(items) - 1]
            for row, items in enumerate(sequences)
        ])
        targets = torch.tensor([
            self.item_to_class[item] for items in sequences for item in items[1:]
        ], device=next_vectors.device)
        active_weights = self.item_table.weight[:len(self.item_ids)]

        def chunk_loss(vectors, weights, labels):
            logits = F.linear(vectors.to(weights.dtype), weights)
            return F.cross_entropy(logits.float(), labels, reduction="sum")

        losses = [
            checkpoint(chunk_loss, vectors, active_weights, labels, use_reentrant=False)
            for vectors, labels in zip(next_vectors.split(logit_chunk_size), targets.split(logit_chunk_size))
        ]
        return torch.stack(losses).sum() / targets.numel()

    @torch.inference_mode()
    def encode(self, sequences):
        hidden, lengths = self._hidden(sequences, append_eos=True)
        return F.normalize(hidden[torch.arange(len(lengths), device=hidden.device), lengths - 1].float(), dim=-1)

    def save(self, path, model_name, revision, interactions_digest):
        atomic_torch_save({
            "weight": self.item_table.weight.detach().cpu(),
            "item_ids": list(self.item_ids),
            "model_name": model_name,
            "revision": revision,
            "prompt": self.prompt,
            "suffix_prompt": self.suffix_prompt,
            "interactions_digest": interactions_digest,
        }, path)


class SemanticEmbedding:
    def __init__(self, backbone, tokenizer):
        self.backbone = backbone.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.longest_input = 0

    @torch.inference_mode()
    def encode(self, texts):
        device = self.backbone.get_input_embeddings().weight.device
        batch = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        length = batch.attention_mask.size(1)
        if (self.longest_input <= QWEN_CONTEXT_LENGTH < length
                and getattr(self.backbone, "name_or_path", None) == QWEN_EMBEDDING):
            warnings.warn(
                f"Semantic input has {length} tokens, beyond the documented 32K context of "
                f"{QWEN_EMBEDDING}. Encoding without truncation may exhaust GPU memory.",
                RuntimeWarning, stacklevel=2,
            )
        self.longest_input = max(self.longest_input, length)
        batch = batch.to(device)
        hidden = self.backbone(**batch, use_cache=False).last_hidden_state
        positions = torch.arange(hidden.size(1), device=device)
        last = positions.masked_fill(batch.attention_mask == 0, -1).amax(dim=1)
        return F.normalize(hidden[torch.arange(len(texts), device=device), last].float(), dim=-1)
