from pathlib import Path

import torch

from models.behavioral_embedding import atomic_torch_save
from models.dual_view import DualViewSASRec
from trainers.sequence_trainer import SeqTrainer


class DualViewTrainer(SeqTrainer):
    def _create_model(self):
        artifact = self.generator.artifact
        self.model = DualViewSASRec(
            artifact["item_embeddings"], self.device, self.args, artifact["artifact_id"]
        ).to(self.device)

    def _set_optimizer(self):
        shared, context = [], []
        for name, parameter in self.model.named_parameters():
            (context if name.startswith("collab_tokens.") else shared).append(parameter)
        groups = [{"params": shared, "lr": self.args.lr}]
        if context:
            groups.append({"params": context, "lr": self.args.context_lr})
        self.optimizer = torch.optim.AdamW(groups, weight_decay=self.args.l2)

    @torch.inference_mode()
    def save_user_emb(self):
        output_dir = Path(self.args.output_dir)
        checkpoint = torch.load(output_dir / "pytorch_model.bin", map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        users, cutoffs, embeddings = [], [], []
        for batch in self.test_loader:
            inputs = self._prepare_eval_inputs(tuple(t.to(self.device) for t in batch))
            embeddings.append(self.model.get_user_emb(**inputs).cpu())
            users.append(inputs["user_id"].cpu())
            cutoffs.append(inputs["cutoff"].cpu())
        path = output_dir / "dual_view_user_embeddings.pt"
        atomic_torch_save({
            "user_ids": torch.cat(users),
            "cutoffs": torch.cat(cutoffs),
            "embeddings": torch.cat(embeddings),
        }, path)
        self.logger.info("Saved dual-view user vectors to %s", path)
