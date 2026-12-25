"""Run with python -m unittest discover -s tests in the dual-view environment."""

import unittest

import numpy as np
import torch

from data.dual_view_data import ItemCooccurrence, make_examples
from data.prepare_dual_view import build_snapshot_features, parse_args as prepare_args
from generators.dual_view import DualViewDataset
from main import parse_args
from models.dual_view import DualViewSASRec


def options(*extra):
    return parse_args(["--model_name", "llmesr_dual_view", "--dataset", "beauty2014", *extra])


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.train = {1: [(1, 1), (2, 2), (3, 2), (4, 3), (5, 4)], 2: [(2, 3), (6, 2)]}
        self.emb = np.array([[0, 0], [3, 0], [1, 0], [3, 4], [-1, 0], [0, 1]], np.float16)
        self.graph = ItemCooccurrence(self.train, self.emb)

    def test_ratio_before_sampling(self):
        # Two co-occurrences vs. one; both neighbors have frequency two at cutoff 5.
        row = np.array([2., 1.]) / np.sqrt((1 + 1e-8) * (2 + 1e-8))
        row /= row.max() + 1e-8
        row /= np.array([1., 0.6]) + 1e-8
        row /= row.sum()
        actual = dict(self.graph._semantic_row(1, 5))
        self.assertEqual(set(actual), {2, 3})
        np.testing.assert_allclose([actual[2], actual[3]], row, rtol=1e-6)
        self.assertAlmostEqual(self.graph.pairs([1], 5, 1, 1)[0][2], row[0])
        self.assertEqual(self.graph.count(1, 2, 3), 1)
        self.assertEqual(self.graph.count(1, 2, 5), 2)
        self.assertEqual(self.graph.count(2, 2, 5), 0)
        self.assertEqual(ItemCooccurrence(self.train).count(1, 2, 5), 1)

    def test_cutoff_popularity_and_negative_cosine(self):
        row = dict(self.graph._semantic_row(1, 6))
        self.assertAlmostEqual(sum(row.values()), 1.0)
        self.assertGreater(row[4], 0.999999)
        later = dict(self.graph._semantic_row(1, 7))
        self.assertLess(later[2], row[2])
        self.assertNotIn(4, dict(self.graph._semantic_row(1, 5)))
        self.assertEqual(self.graph._semantic_row(1, 2), [])
        self.assertEqual(self.graph._semantic_row(5, 10), [])

    def test_same_counts_prefer_lower_similarity(self):
        graph = ItemCooccurrence({1: [(1, 1), (2, 2), (3, 3)]}, self.emb)
        row = dict(graph._semantic_row(1, 4))
        self.assertGreater(row[3], row[2])
        self.assertNotIn(4, row)
        self.assertEqual(graph.pairs([1], 4, 1, 1)[0][1], 3)


class DualViewTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.args = options()
        self.model = DualViewSASRec(torch.randn(11, 8), torch.device("cpu"), self.args, "test").eval()

    def test_defaults_and_overrides(self):
        args = self.args
        self.assertEqual((args.cf_edge_weight, args.cf_rho, args.cf_max_pairs, args.cf_negatives,
                          args.cf_temperature), ("semantic_ratio", 0.5, 16, 64, 0.1))
        self.assertEqual((args.hidden_size, args.num_heads, args.ffn_size, args.fusion_dim), (128, 4, 512, 256))
        self.assertEqual((args.max_len, args.neighbor_max_len, args.train_batch_size, args.train_neg),
                         (50, 20, 256, 5))
        self.assertEqual((args.lambda_behavior, args.lambda_semantic, args.lr, args.context_lr),
                         (0.01, 0.01, 2e-4, 1e-3))
        self.assertEqual((args.ts_user, args.ts_item), (7, 6))
        self.assertTrue(args.detach_neighbors)
        self.assertFalse(options("--no-detach_neighbors").detach_neighbors)
        self.assertEqual(options("--dual_view_context", "none").lr, 1e-3)
        self.assertEqual(options("--lr", "0.0003").lr, 0.0003)
        self.assertEqual(options("--lambda_consistency", "0").lambda_semantic, 0)
        self.assertEqual(options("--lambda_behavior", "0").lambda_semantic, 0.01)
        self.assertEqual(parse_args([]).hidden_size, 64)
        warmup = prepare_args(["warmup", "--data-dir", "."])
        export = prepare_args(["export", "--data-dir", "."])
        self.assertEqual((warmup.max_len, warmup.lr, warmup.batch_size, warmup.grad_accum_steps),
                         (100, 1e-4, 4, 8))
        self.assertEqual((export.max_len, export.behavior_k, export.semantic_k), (50, 5, 5))

    def test_overlap_and_recent_history(self):
        artifact = {"catalog": [], "features": {"train": {}}, "history_items": torch.arange(120).view(4, 30),
                    "history_views": torch.zeros(4, 2, 8), "history_users": torch.arange(4), "ks": [2, 2]}
        data = DualViewDataset(self.args, "train", [], {}, artifact)
        histories, views, rows = data._history_batch(torch.tensor([1, 2, 2, 3]))
        self.assertEqual(rows.tolist(), [1, 2, 3, 0])
        self.assertEqual(histories.shape, (4, 20))
        self.assertEqual(histories[0].tolist(), list(range(40, 60)))
        self.assertEqual(views.int().tolist(), [[1, 0], [1, 1], [0, 1], [0, 0]])

    def test_view_means_and_stop_gradient(self):
        seq = torch.tensor([[[0, 1], [1, 2]], [[3, 4], [0, 0]]])
        views = torch.tensor([[[1, 1], [1, 0]], [[0, 1], [0, 0]]], dtype=torch.bool)
        features = torch.randn(2, 2, 2, 8)
        users = torch.randn(2, 128, requires_grad=True)
        with torch.no_grad():
            neighbors = self.model._encode(seq[views.any(-1)], self.model._fuse(*features[views.any(-1)].unbind(1)))
            a, b, c = (neighbors - users[[0, 0, 1]]).square().mean(-1)
        losses, count = self.model._consistency_loss(users, seq, views, features)
        self.assertEqual(count, 3)
        torch.testing.assert_close(losses, torch.stack([(a + b) / 2, (a + c) / 2]))
        losses.sum().backward()
        self.assertGreater(users.grad.norm().item(), 0)
        self.assertIsNone(self.model.adapter.weight.grad)
        self.args.detach_neighbors = False
        self.model._consistency_loss(users, seq, views, features)[0].sum().backward()
        self.assertGreater(self.model.adapter.weight.grad.norm().item(), 0)
        empty, count = self.model._consistency_loss(users, seq, torch.zeros_like(views), features)
        self.assertEqual((empty.tolist(), count), ([0.0, 0.0], 0))

    def test_gradient_reaches_both_attention_layers(self):
        raw = torch.tensor([[1, 2], [2, 3]])
        context = torch.tensor([[[3, 4]], [[0, 0]]])
        features = torch.randn(2, 1, 2, 8)
        fusion = torch.randn(2, self.args.fusion_dim)
        users = self.model._encode(raw, fusion, context, features)
        self.assertTrue(torch.isfinite(users).all())
        torch.testing.assert_close(users[1], self.model._encode(raw, fusion)[1], atol=1e-5, rtol=1e-5)
        loss, _ = self.model._consistency_loss(users, context, context.ne(0), features)
        loss.sum().backward()
        tokens = self.model.collab_tokens
        self.assertGreater(tokens.query_attention.in_proj_weight.grad.norm().item(), 0)
        self.assertGreater(tokens.extra_layers[0]["attention"].in_proj_weight.grad.norm().item(), 0)

    def test_adapter_matches_explicit_concatenation(self):
        b, s = torch.randn(2, 8), torch.randn(2, 8)
        f = self.model._fuse(b, s)
        torch.testing.assert_close(f, self.model.fusion(torch.cat((b * s, b, s), dim=-1)))
        ids = torch.tensor([[2, 4, 0], [2, 3, 4]])
        actual = self.model._items(ids, f)
        joint = torch.cat((self.model.item_embeddings[ids], f[:, None].expand(-1, 3, -1)), dim=-1)
        expected = self.model.adapter(joint).masked_fill(ids.eq(0).unsqueeze(-1), 0)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.allclose(actual[0, 0], actual[1, 0]))
        torch.testing.assert_close(self.model._items(ids[:, 0], f), actual[:, 0])

    def test_gate_ablation_leaves_both_adapter_views_active(self):
        b, s = torch.randn(2, 8), torch.randn(2, 8)
        f = self.model._fuse(b, s)
        ids = torch.tensor([[1, 2], [3, 4]])
        kwargs = dict(seq=ids, context_seq=ids.new_empty(2, 0, 2),
                      neighbor_features=torch.empty(2, 0, 2, 8), u_behavior=b, u_semantic=s)
        pairs = ids.unsqueeze(1)
        weights = torch.ones(2, 1)
        neg = torch.tensor([[[5, 6]], [[7, 8]]])
        scores = self.model.predict(**kwargs, item_indices=ids)
        for view, left, right in (("both", b, s), ("behavior", b, s * 0), ("semantic", b * 0, s)):
            self.args.cf_gate_view = view
            loss, _, gate = self.model._cf_loss(b, s, f, pairs, weights, neg)
            self.assertTrue(loss.isfinite())
            expected = self.model.cf_gate(self.model._fuse(left, right)).squeeze(-1).sigmoid()
            torch.testing.assert_close(gate, expected)
            torch.testing.assert_close(self.model.predict(**kwargs, item_indices=ids), scores)
        self.args.lambda_cf = self.args.lambda_behavior = self.args.lambda_semantic = 0
        rec = self.model(**kwargs, pos=ids[:, 0], neg=ids[:, 1:], cf_pairs=pairs,
                         cf_weights=weights, cf_neg=neg, neighbor_seq=None, neighbor_views=None)
        rec.backward()
        self.assertGreater(self.model.fusion.weight.grad.norm(), 0)
        self.assertGreater(self.model.adapter.weight.grad[:, 8:].norm(), 0)
        self.assertIsNone(self.model.cf_gate.weight.grad)

    def test_export_and_predict_all_splits(self):
        class Encoder:
            item_table = torch.nn.Embedding(11, 8)

            def encode(self, sequences):
                return torch.tensor([[float(row[-1])] * 8 for row in sequences])

        train = {1: [(1, 1), (3, 2)], 2: [(1, 4), (2, 5)]}
        valid, test = {1: [(4, 3)], 2: [(4, 6)]}, {1: [(5, 7)], 2: [(5, 8)]}
        examples = make_examples(train, valid, test, 4, False)
        catalog = list(range(1, 11))
        features, users, items, snapshots = build_snapshot_features(
            examples, train, valid, Encoder(), Encoder(), {i: str(i) for i in catalog}, 4, 2, (1, 1))
        artifact = dict(features=features, history_users=users, history_items=items,
                        history_views=snapshots, ks=[1, 1], catalog=catalog)
        self.args.train_neg = self.args.test_neg = 2
        for phase, last in (("train", 1), ("valid", 2), ("test", 3)):
            timeline = {u: train[u] + (valid[u] if phase == "test" else []) for u in train}
            data = DualViewDataset(self.args, phase, examples[phase], timeline, artifact)
            batch = next(iter(torch.utils.data.DataLoader(data, batch_size=2)))
            inputs = dict(zip(data.var_name, batch, strict=True))
            self.assertEqual(inputs["u_behavior"][0, 0].item(), last)
            self.assertEqual(inputs["u_semantic"][0, 0].item(), last)
            self.assertEqual(inputs["neighbor_features"][0, 0, 0, 0], inputs["context_seq"][0, 0, -1])
            scores = self.model.predict(**inputs, item_indices=inputs["neg"])
            self.assertEqual(scores.shape, (2, 2))
            self.assertTrue(scores.isfinite().all())
            if phase == "train":
                loss = self.model(**inputs)
                self.assertTrue(loss.isfinite())
                loss.backward()

    def test_cf_uses_valid_weight_mass(self):
        views = torch.randn(1, 8)
        pairs = torch.tensor([[[1, 2], [1, 3], [1, 4]]])
        negatives = torch.tensor([[[5, 6], [6, 7], [0, 0]]])

        def cf(weights):
            return self.model._cf_loss(views, views, self.model._fuse(views, views), pairs, torch.tensor([weights]), negatives)[0]

        expected = 0.25 * cf([1., 0., 0.]) + 0.75 * cf([0., 1., 0.])
        torch.testing.assert_close(cf([0.1, 0.3, 0.6]), expected)
        self.assertEqual(cf([0., 0., 1.]).item(), 0)


if __name__ == "__main__":
    unittest.main()
