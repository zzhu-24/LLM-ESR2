"""Check input templates and checkpoint compatibility without downloading Qwen."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from data import prepare_dual_view as prepare
from models.behavioral_embedding import BehavioralEmbedding, SemanticEmbedding, QWEN_EMBEDDING


class CausalBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4, initializer_range=0.1)
        self.table = nn.Embedding(12, 4)

    def get_input_embeddings(self):
        return self.table

    def forward(self, attention_mask, use_cache, inputs_embeds=None, input_ids=None):
        if inputs_embeds is None:
            inputs_embeds = self.table(input_ids)
        self.inputs = inputs_embeds
        self.mask = attention_mask
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class TokenBatch(dict):
    @property
    def attention_mask(self):
        return self["attention_mask"]

    def to(self, device):
        return TokenBatch({key: value.to(device) for key, value in self.items()})


class StubTokenizer:
    eos_token_id = 11

    def __init__(self):
        self.texts = []

    def __call__(self, texts, *, padding, truncation, return_tensors):
        assert padding and not truncation and return_tensors == "pt"
        self.texts.extend(texts)
        # One token per character and a final token, with right padding.
        rows = [torch.tensor([1] * len(text) + [self.eos_token_id]) for text in texts]
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        return TokenBatch(input_ids=ids, attention_mask=ids.ne(0).long())

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return {
            "Find behavioral correlations from the customer's interaction sequence:": [1, 2],
            "Conclude the customer's interest.": [3, 4, 5],
            "": [],
        }[text]


class TemplateTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.backbone = CausalBackbone()
        self.tokens = StubTokenizer()
        self.items = [10, 20, 30]
        self.model = BehavioralEmbedding(self.backbone, self.tokens, self.items, 5)

    def test_ntp_uses_only_item_positions(self):
        loss = self.model.ntp_loss([[10, 20, 30], [20, 10]])
        vocab = self.backbone.table.weight
        ids = self.model.item_table.weight[:3]
        torch.testing.assert_close(self.backbone.inputs[0], torch.cat([vocab[1:3], ids[:2], vocab[3:6]]))
        self.assertEqual(self.backbone.mask.sum(1).tolist(), [7, 6])
        prefix = vocab[1:3].sum(0)
        states = prefix + torch.stack([ids[0], ids[0] + ids[1], ids[1]])
        expected = F.cross_entropy(states @ ids.T, torch.tensor([1, 2, 0]))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(self.model.ntp_loss([[10, 20, 30], [20, 10]], append_eos=True), expected)
        loss.backward()
        self.assertGreater(self.model.item_table.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(vocab.grad)

    def test_behavior_readout_is_after_suffix_at_last_valid_eos(self):
        vectors = self.model.encode([[10, 20], [30]])
        vocab = self.backbone.table.weight
        ids = self.model.item_table.weight
        self.assertEqual(self.backbone.mask.sum(1).tolist(), [8, 7])
        torch.testing.assert_close(self.backbone.inputs[1, :7], torch.cat([
            vocab[1:3], ids[2:3], vocab[3:6], vocab[11:12]
        ]))
        expected = vocab[1:6].sum(0) + vocab[11] + torch.stack([ids[0] + ids[1], ids[2]])
        torch.testing.assert_close(vectors, F.normalize(expected, dim=-1))

    def test_full_item_and_history_and_padded_readout(self):
        semantic = SemanticEmbedding(self.backbone, self.tokens)
        item = "x" * 600
        history = prepare.ITEM_SEPARATOR.join(["abc" * 5] * 50)
        vectors = semantic.encode([item, history, "abc"])
        self.assertEqual(self.backbone.mask.sum(1).tolist(), [601, 849, 4])
        self.assertEqual(semantic.longest_input, 849)
        torch.testing.assert_close(vectors[2], semantic.encode(["abc"])[0])
        self.assertEqual(semantic.longest_input, 849)

    def test_qwen_context_warning_does_not_truncate(self):
        self.backbone.name_or_path = QWEN_EMBEDDING
        semantic = SemanticEmbedding(self.backbone, self.tokens)
        with self.assertWarnsRegex(RuntimeWarning, "32769 tokens"):
            semantic.encode(["a" * 32768])
        self.assertEqual(self.backbone.mask.size(1), 32769)

    def test_new_and_legacy_checkpoints_and_semantic_boundaries(self):
        with TemporaryDirectory() as folder, patch.object(
            prepare, "load_embedding_model", return_value=(self.backbone, self.tokens, "test")
        ):
            calls = self.tokens.texts
            args = prepare.parse_args(["warmup", "--data-dir", folder, "--epochs", "0", "--id-capacity", "5"])
            train = {1: [(1, 10), (2, 20), (3, 30)]}
            device = torch.device("cpu")
            prepare.warmup(args, train, self.items, "digest", device)
            saved = torch.load(args.checkpoint, weights_only=True)
            self.assertTrue(saved["prompt"] and saved["suffix_prompt"])
            self.assertEqual(saved["prompt"], self.model.prompt)
            self.assertEqual(saved["suffix_prompt"], self.model.suffix_prompt)
            args = prepare.parse_args(["export", "--data-dir", folder])
            args.id_map.write_text(json.dumps({"id2item": {str(i): i for i in self.items}}))
            args.metadata.write_text(json.dumps({i: {"title": str(i), "description": "abc"} for i in self.items}))
            for legacy, boundary in [(False, "\n\n"), (True, "[SEP]")]:
                if legacy:
                    saved.pop("suffix_prompt")
                    saved["prompt"] = ""
                    torch.save(saved, args.checkpoint)
                    args = prepare.parse_args(["export", "--data-dir", folder, "--semantic-separator", boundary])
                calls.clear()
                prepare.export(args, train, {1: []}, {1: []}, self.items, "digest", device)
                artifact = torch.load(Path(args.artifact), weights_only=True)
                self.assertEqual(artifact["behavior_suffix"], "" if legacy else self.model.suffix_prompt)
                self.assertEqual(artifact["behavior_prompt"], saved["prompt"])
                self.assertEqual(artifact["semantic_separator"], boundary)
                self.assertEqual(calls[:3], [f"title: {i}\ndescription: abc" for i in self.items])
                self.assertIn(boundary.join(calls[:2]), calls)
                self.assertFalse(artifact["semantic_truncation"])
                self.assertNotIn("semantic_max_tokens", artifact)
                self.assertFalse(hasattr(args, "semantic_max_tokens"))
