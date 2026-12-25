"""Semantic Item Adapter, collaborative SASRec, and its auxiliary objectives."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from models.DualLLMSRS import CollaborativeTokenGenerator
from models.SASRec import SASRecBackbone


class DualViewSASRec(nn.Module):
    def __init__(self, item_embeddings, device, args, artifact_id):
        super().__init__()
        self.args = args
        self.artifact_id = artifact_id
        self.hidden_size = args.hidden_size
        self.register_buffer("item_embeddings", item_embeddings, persistent=False)
        embedding_dim = item_embeddings.shape[1]
        self.adapter = nn.Linear(embedding_dim + args.fusion_dim, self.hidden_size)
        self.fusion = nn.Linear(3 * embedding_dim, args.fusion_dim)
        self.cf_gate = nn.Linear(args.fusion_dim, 1)
        self.pos_emb = nn.Embedding(args.max_len + 1, self.hidden_size, padding_idx=0)
        self.emb_dropout = nn.Dropout(args.dropout_rate)
        self.backbone = SASRecBackbone(device, args, ffn_size=args.ffn_size)
        self.collab_tokens = None
        if args.dual_view_context != "none" and args.collab_token_num:
            self.collab_tokens = CollaborativeTokenGenerator(
                self.hidden_size, args.collab_token_num, args.num_heads, args.dropout_rate, layers=args.collab_layers
            )
        self.loss_metrics = {}

    def get_extra_state(self):
        return {"artifact_id": self.artifact_id}

    def set_extra_state(self, state):
        if state["artifact_id"] != self.artifact_id:
            raise ValueError("Use the frozen feature artifact associated with this checkpoint")

    def _fuse(self, behavior, semantic):
        dtype = self.fusion.weight.dtype
        behavior, semantic = behavior.to(dtype), semantic.to(dtype)
        return self.fusion(torch.cat((behavior * semantic, behavior, semantic), dim=-1))

    def _items(self, ids, fusion):
        # Linear([e_i, f_u]) = W_e e_i + W_f f_u + bias. Project each distinct item
        # once, avoiding a [batch, pairs, negatives, 2816] concatenation.
        distinct_ids, rows = torch.unique(ids, return_inverse=True)
        semantic = F.embedding(distinct_ids, self.item_embeddings, padding_idx=0)
        width = semantic.size(-1)
        weight = self.adapter.weight
        items = F.linear(semantic.to(weight.dtype), weight[:, :width], self.adapter.bias)
        shift = F.linear(fusion, weight[:, width:])
        # Broadcast the shared shift over the item axis, if present.
        if ids.ndim == fusion.ndim:
            shift = shift.unsqueeze(-2)
        return (items[rows] + shift).masked_fill(ids.eq(0).unsqueeze(-1), 0)

    def _sequence_embeddings(self, ids, fusion):
        positions = ids.ne(0).long().cumsum(dim=-1).masked_fill(ids == 0, 0)
        return self.emb_dropout(self._items(ids, fusion) * self.hidden_size**0.5 + self.pos_emb(positions))

    def _encode(self, seq, fusion, context_seq=None, neighbor_features=None):
        item_valid = seq.ne(0)
        tokens = self._sequence_embeddings(seq, fusion)
        prefix_len = 0
        input_mask = item_valid
        if self.collab_tokens is not None and context_seq is not None and context_seq.size(1):
            # Each neighbor uses its own snapshot, even when retrieved in both views.
            context_fusion = self._fuse(*neighbor_features.unbind(dim=-2))
            memory = self._sequence_embeddings(context_seq, context_fusion).flatten(1, 2)
            memory_valid = context_seq.flatten(1).ne(0)
            prefix = self.collab_tokens(memory, memory_valid)
            prefix_len = prefix.size(1)
            prefix_valid = memory_valid.any(dim=1, keepdim=True).expand(-1, prefix_len)
            tokens = torch.cat((prefix, tokens), dim=1)
            input_mask = torch.cat((prefix_valid, item_valid), dim=1)

        hidden = self.backbone(tokens, input_mask, causal=True)
        item_positions = torch.arange(seq.size(1), device=seq.device)
        last_item = item_positions.masked_fill(~item_valid, -1).amax(dim=1)
        readout = hidden[torch.arange(len(seq), device=seq.device), last_item.clamp_min(0) + prefix_len]
        return readout.masked_fill(last_item[:, None] < 0, 0)

    def get_user_emb(self, seq, context_seq, u_behavior, u_semantic, neighbor_features, **kwargs):
        return self._encode(seq, self._fuse(u_behavior, u_semantic), context_seq, neighbor_features)

    def predict(self, seq, item_indices, context_seq, u_behavior, u_semantic, neighbor_features, **kwargs):
        fusion = self._fuse(u_behavior, u_semantic)
        users = self._encode(seq, fusion, context_seq, neighbor_features)
        return (self._items(item_indices, fusion) * users[:, None, :]).sum(dim=-1)

    def _consistency_loss(self, users, neighbor_seq, neighbor_views, neighbor_features):
        sample_ids, neighbor_ids = neighbor_views.any(dim=-1).nonzero(as_tuple=True)
        if not sample_ids.numel():
            return users.new_zeros(2), 0
        neighbor_context = torch.no_grad() if self.args.detach_neighbors else nullcontext()
        with neighbor_context:
            features = neighbor_features[sample_ids, neighbor_ids]
            neighbors = self._encode(neighbor_seq[sample_ids, neighbor_ids], self._fuse(*features.unbind(1)))
        per_neighbor = (users[sample_ids] - neighbors).square().mean(dim=-1)
        # A shared neighbor is encoded once but contributes to both view-specific means.
        membership = neighbor_views[sample_ids, neighbor_ids].to(users.dtype)
        totals = users.new_zeros(len(users), 2).index_add(0, sample_ids, per_neighbor[:, None] * membership)
        counts = users.new_zeros(len(users), 2).index_add(0, sample_ids, membership)
        per_user = totals / counts.clamp_min(1)
        losses = per_user.sum(0) / counts.gt(0).sum(0).clamp_min(1)
        return losses, sample_ids.numel()

    def _cf_loss(self, behavior, semantic, fusion, pairs, weights, negatives):
        pair_mask = weights.gt(0) & negatives.ne(0).any(dim=-1)
        sample_ids, pair_ids = pair_mask.nonzero(as_tuple=True)
        if not sample_ids.numel():
            return behavior.new_zeros(()), 0, None

        pair_fusion = fusion[sample_ids]
        pair_vectors = F.normalize(self._items(pairs[sample_ids, pair_ids], pair_fusion).float(), dim=-1)
        left, right = pair_vectors.unbind(dim=1)
        neg_ids = negatives[sample_ids, pair_ids]
        neg_vectors = F.normalize(self._items(neg_ids, pair_fusion).float(), dim=-1)
        positive_logits = (left * right).sum(dim=-1) / self.args.cf_temperature
        negative_logits = (left[:, None, :] * neg_vectors).sum(dim=-1) / self.args.cf_temperature
        negative_logits = negative_logits.masked_fill(neg_ids == 0, -torch.inf)
        logits = torch.cat((positive_logits[:, None], negative_logits), dim=1)
        loss_by_pair = torch.logsumexp(logits, dim=1) - positive_logits
        weighted = loss_by_pair * weights[sample_ids, pair_ids]
        totals = weighted.new_zeros(len(behavior)).scatter_add(0, sample_ids, weighted)
        if self.args.cf_edge_weight == "semantic_ratio":
            mass = totals.new_zeros(len(behavior)).scatter_add(0, sample_ids, weights[sample_ids, pair_ids])
            eligible = mass > 0
            per_user = totals[eligible] / (mass[eligible] + 1e-8)
        else:
            counts = torch.bincount(sample_ids, minlength=len(behavior))
            eligible = counts > 0
            per_user = totals[eligible] / counts[eligible]

        if self.args.disable_cf_gate:
            return per_user.mean(), sample_ids.numel(), None
        # Single-view ablations affect the gate only, never the shared adapter.
        gate_fusion = fusion[eligible]
        if self.args.cf_gate_view == "behavior":
            gate_fusion = self._fuse(behavior[eligible], torch.zeros_like(semantic[eligible]))
        elif self.args.cf_gate_view == "semantic":
            gate_fusion = self._fuse(torch.zeros_like(behavior[eligible]), semantic[eligible])
        gate_logits = self.cf_gate(gate_fusion).squeeze(-1).float()
        gate = gate_logits.sigmoid()
        if self.args.cf_gate_reduction == "normalized":
            loss = (gate * per_user).sum() / (gate.sum() + 1e-8)
        else:
            target = self.args.cf_gate_target
            loss = (gate * per_user).mean() + self.args.cf_gate_penalty * (gate.mean() - target).square()
        return loss, sample_ids.numel(), gate

    def forward(
        self, seq, pos, neg, context_seq, neighbor_seq, u_behavior, u_semantic,
        cf_pairs, cf_weights, cf_neg, neighbor_views, neighbor_features, **kwargs,
    ):
        fusion = self._fuse(u_behavior, u_semantic)
        users = self._encode(seq, fusion, context_seq, neighbor_features)
        positive = (users * self._items(pos, fusion)).sum(dim=-1)
        negative = (users[:, None, :] * self._items(neg, fusion)).sum(dim=-1)
        rec = F.binary_cross_entropy_with_logits(positive, torch.ones_like(positive))
        rec = rec + F.binary_cross_entropy_with_logits(negative, torch.zeros_like(negative))

        view_losses, neighbor_count = users.new_zeros(2), 0
        if self.args.lambda_behavior or self.args.lambda_semantic:
            view_losses, neighbor_count = self._consistency_loss(users, neighbor_seq, neighbor_views, neighbor_features)
        consistency = self.args.lambda_behavior * view_losses[0] + self.args.lambda_semantic * view_losses[1]
        cf, pair_count, gate = users.new_zeros(()), 0, None
        if self.args.lambda_cf:
            cf, pair_count, gate = self._cf_loss(u_behavior, u_semantic, fusion, cf_pairs, cf_weights, cf_neg)

        self.loss_metrics = {
            "rec": rec.detach(),
            "cf": cf.detach(),
            "consistency": consistency.detach(),
            "consistency_behavior": view_losses[0].detach(),
            "consistency_semantic": view_losses[1].detach(),
            "cf_pairs": pair_count,
            "consistency_neighbors": neighbor_count,
        }
        if gate is not None:
            gate = gate.detach()
            self.loss_metrics.update(
                gate_mean=gate.mean(), gate_std=gate.std(unbiased=False),
                gate_min=gate.amin(), gate_max=gate.amax(),
            )
        return rec + self.args.lambda_cf * cf + consistency
