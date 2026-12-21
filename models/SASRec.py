# here put the import lib
import numpy as np
import os
import torch
import torch.nn as nn
import pickle
from models.BaseModel import BaseSeqModel
from models.utils import PointWiseFeedForward



class SASRecBackbone(nn.Module):

    def __init__(self, device, args, ffn_size=None) -> None:
        
        super().__init__()

        self.dev = device
        self.attention_layernorms = torch.nn.ModuleList() # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)

        for _ in range(args.trm_num):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer =  torch.nn.MultiheadAttention(args.hidden_size,
                                                            args.num_heads,
                                                            args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_size, args.dropout_rate, ffn_size)
            self.forward_layers.append(new_fwd_layer)

    
    def forward(self, seqs, log_seqs, *, causal=False):

        #timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.dev)
        timeline_mask = (log_seqs == 0)
        seqs = seqs * ~timeline_mask.unsqueeze(-1)

        tl = seqs.shape[1] # time dim len for enforce causality
        attention_options = {}
        if causal:
            diagonal = torch.eye(tl, dtype=torch.bool, device=seqs.device)
            future = torch.ones_like(diagonal).triu(diagonal=1)
            blocked = future[None] | timeline_mask[:, None, :]
            # Each padded query retains its self slot so that it never has an empty softmax.
            blocked = blocked & ~(timeline_mask[:, :, None] & diagonal[None])
            attention_options = {
                "attn_mask": blocked.repeat_interleave(self.attention_layers[0].num_heads, dim=0),
                "need_weights": False,
            } if self.attention_layers else {}

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)
            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](Q, seqs, seqs, **attention_options)
            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs = seqs * ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        return log_feats



class SASRec(BaseSeqModel):
    
    def __init__(self, user_num, item_num, device, args):
        
        super(SASRec, self).__init__(user_num, item_num, device, args)

        # self.user_num = user_num
        # self.item_num = item_num
        # self.dev = device

        self.item_emb = torch.nn.Embedding(self.item_num+2, args.hidden_size, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.max_len+100, args.hidden_size) # TO IMPROVE
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        self.backbone = SASRecBackbone(device, args)

        self.loss_func = torch.nn.BCEWithLogitsLoss()

        # self.filter_init_modules = []
        self._init_weights()

        self.enable_id = args.enable_id

    def _get_embedding(self, log_seqs):

        item_seq_emb = self.item_emb(log_seqs)

        return item_seq_emb


    def log2feats(self, log_seqs, positions):
        '''Get the representation of given sequence'''
        seqs = self._get_embedding(log_seqs)
        seqs *= self.item_emb.embedding_dim ** 0.5
        seqs += self.pos_emb(positions.long())
        seqs = self.emb_dropout(seqs)

        log_feats = self.backbone(seqs, log_seqs)
        return log_feats


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs): # for training        
        '''Used to calculate pos and neg logits for loss'''
        log_feats = self.log2feats(seq, positions) # (bs, max_len, hidden_size)
        log_feats = log_feats[:, -1, :].unsqueeze(1) # (bs, hidden_size)

        pos_embs = self._get_embedding(pos.unsqueeze(1)) # (bs, 1, hidden_size)
        neg_embs = self._get_embedding(neg) # (bs, neg_num, hidden_size)

        pos_logits = torch.mul(log_feats, pos_embs).sum(dim=-1) # (bs, 1)
        neg_logits = torch.mul(log_feats, neg_embs).sum(dim=-1) # (bs, neg_num)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.dev), torch.zeros(neg_logits.shape, device=self.dev)
        indices = (pos != 0)    # do not calculate the padding units
        pos_loss, neg_loss = self.loss_func(pos_logits[indices], pos_labels[indices]), self.loss_func(neg_logits[indices], neg_labels[indices])
        loss = pos_loss + neg_loss

        return loss # loss


    def predict(self,
                seq, 
                item_indices, 
                positions,
                **kwargs): # for inference
        '''Used to predict the score of item_indices given log_seqs'''
        if self.enable_id:
            _, id_log_feats, llm_log_feats = self.log2feats(seq, positions)
            log_feats = torch.cat([id_log_feats, llm_log_feats], dim=-1)
        else:
            log_feats = self.log2feats(seq, positions) # user_ids hasn't been used yet
        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste
        item_embs = self._get_embedding(item_indices) # (U, I, C)
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)

        return logits # preds # (U, I)
    

    def get_user_emb(self,
                     seq,
                     positions,
                     **kwargs):
        if self.enable_id:
            _, id_log_feats, llm_log_feats = self.log2feats(seq, positions)
            return id_log_feats[:, -1, :] , llm_log_feats[:, -1, :]
        else:
            log_feats = self.log2feats(seq, positions) # user_ids hasn't been used yet
            final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste
            return final_feat


class LLMAdapterSASRec(SASRec):
    """SASRec that replaces the trainable item-ID table with frozen LLM embeddings.

    Only the two-layer projection adapter and the regular SASRec parameters are
    trainable.  The adapter layout intentionally matches the first projection
    used by the existing LLM-enhanced training models in this repository.
    """

    def __init__(self, user_num, item_num, device, args):
        super().__init__(user_num, item_num, device, args)

        # The ID embedding created by SASRec is not part of this model.
        del self.item_emb

        embedding_path = os.path.join(
            "data", args.dataset, "handled", "itm_emb_np.pkl"
        )
        with open(embedding_path, "rb") as embedding_file:
            llm_item_emb = np.asarray(pickle.load(embedding_file), dtype=np.float32)

        if llm_item_emb.ndim != 2:
            raise ValueError(
                f"Expected a 2-D LLM item embedding matrix, got {llm_item_emb.shape}."
            )
        if llm_item_emb.shape[0] < self.item_num:
            raise ValueError(
                "LLM item embedding count does not match the interaction data: "
                f"{llm_item_emb.shape[0]} < {self.item_num}."
            )
        llm_item_emb = llm_item_emb[:self.item_num]

        # Item IDs start at 1; 0 is padding and item_num + 1 is the mask token.
        zero_row = np.zeros((1, llm_item_emb.shape[1]), dtype=np.float32)
        llm_item_emb = np.concatenate([zero_row, llm_item_emb, zero_row], axis=0)
        self.llm_item_emb = nn.Embedding.from_pretrained(
            torch.from_numpy(llm_item_emb), freeze=True, padding_idx=0
        )

        adapter_hidden_size = max(1, llm_item_emb.shape[1] // 2)
        self.adapter = nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], adapter_hidden_size),
            nn.Linear(adapter_hidden_size, args.hidden_size),
        )

        self.filter_init_modules = ["llm_item_emb"]
        self._init_weights()

    def _get_embedding(self, item_ids):
        return self.adapter(self.llm_item_emb(item_ids))

    def log2feats(self, log_seqs, positions):
        seqs = self._get_embedding(log_seqs)
        seqs *= self.adapter[-1].out_features ** 0.5
        seqs += self.pos_emb(positions.long())
        seqs = self.emb_dropout(seqs)
        return self.backbone(seqs, log_seqs)



class SASRec_seq(SASRec):

    def __init__(self, user_num, item_num, device, args):

        super().__init__(user_num, item_num, device, args)
        self.enable_id = args.enable_id


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs):    
         
        '''apply the seq-to-seq loss'''
        if self.enable_id:
            _, id_log_feats, llm_log_feats = self.log2feats(seq, positions)
            log_feats = torch.cat([id_log_feats, llm_log_feats], dim=-1)
        else:
            log_feats = self.log2feats(seq, positions)
        pos_embs = self._get_embedding(pos) # (bs, max_seq_len, hidden_size)
        neg_embs = self._get_embedding(neg) # (bs, max_seq_len, hidden_size)

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.dev), torch.zeros(neg_logits.shape, device=self.dev)
        indices = (pos != 0)    # do not calculate the padding units
        pos_loss, neg_loss = self.loss_func(pos_logits[indices], pos_labels[indices]), self.loss_func(neg_logits[indices], neg_labels[indices])
        loss = pos_loss + neg_loss

        return loss



