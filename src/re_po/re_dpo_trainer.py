from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import PreTrainedModel
from trl import DPOConfig, DPOTrainer

from .rpo_math import compute_updated_eta


@dataclass
class ReDPOConfig(DPOConfig):
    num_annotators: int = field(default=1)
    eta_init: float = field(default=0.9)
    eta_update_rate: float = field(default=0.1)
    use_batched_m_step: bool = field(default=True)
    eta_update_every_n_steps: int = field(default=10)


class ReDPOTrainer(DPOTrainer):
    _tag_names = ["trl", "re-dpo"]

    def __init__(
        self,
        model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
        ref_model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
        args: Optional[ReDPOConfig] = None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        tokenizer: Optional[Any] = None,
        model_init_kwargs: Optional[Dict[str, Any]] = None,
        ref_model_init_kwargs: Optional[Dict[str, Any]] = None,
        peft_config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if args is None:
            raise ValueError("ReDPOTrainer requires ReDPOConfig args")

        self.eta_update_rate = args.eta_update_rate
        self.use_batched_m_step = args.use_batched_m_step
        self.eta_update_every_n_steps = args.eta_update_every_n_steps

        super().__init__(
            model=model,
            ref_model=ref_model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            model_init_kwargs=model_init_kwargs,
            ref_model_init_kwargs=ref_model_init_kwargs,
            peft_config=peft_config,
            **kwargs,
        )
        if self._signature_columns is not None and "annotator_id" not in self._signature_columns:
            self._signature_columns.append("annotator_id")

        if self.accelerator.is_main_process:
            initial_eta = torch.full((args.num_annotators,), args.eta_init, dtype=torch.float32)
        else:
            initial_eta = torch.empty(args.num_annotators, dtype=torch.float32)

        initial_eta = initial_eta.to(self.accelerator.device)
        if self.accelerator.num_processes > 1:
            torch.distributed.broadcast(initial_eta, src=0)

        self.eta = initial_eta
        self.agreement_sums_buffer = torch.zeros(args.num_annotators, device=self.accelerator.device)
        self.annotator_counts_buffer = torch.zeros(args.num_annotators, device=self.accelerator.device)
        self._stored_metrics = defaultdict(lambda: defaultdict(list))

    @torch.no_grad()
    def _m_step(self, agreement_weights: torch.Tensor, annotator_ids: torch.Tensor) -> None:
        n_annotators = self.eta.numel()

        local_agreement = torch.bincount(
            annotator_ids,
            weights=agreement_weights.squeeze(-1),
            minlength=n_annotators,
        ).to(self.accelerator.device)
        local_counts = torch.bincount(annotator_ids, minlength=n_annotators).to(self.accelerator.device)

        if self.use_batched_m_step:
            self.agreement_sums_buffer.add_(local_agreement)
            self.annotator_counts_buffer.add_(local_counts)
            if (self.state.global_step + 1) % self.eta_update_every_n_steps != 0:
                return
            aggr_sums = self.agreement_sums_buffer
            aggr_counts = self.annotator_counts_buffer
        else:
            aggr_sums = local_agreement
            aggr_counts = local_counts

        if self.accelerator.num_processes > 1:
            aggr_sums = self.accelerator.reduce(aggr_sums, reduction="sum")
            aggr_counts = self.accelerator.reduce(aggr_counts, reduction="sum")

        self.eta.data.copy_(
            compute_updated_eta(
                prev_eta=self.eta,
                agreement_sums=aggr_sums,
                annotator_counts=aggr_counts,
                eta_update_rate=self.eta_update_rate,
            )
        )

        if self.use_batched_m_step:
            self.agreement_sums_buffer.zero_()
            self.annotator_counts_buffer.zero_()

    def _re_dpo_loss(self, reward_diffs: torch.Tensor, agreement_weights: torch.Tensor) -> torch.Tensor:
        weighted_log_probs = (
            agreement_weights * F.logsigmoid(reward_diffs).view(-1, 1)
            + (1 - agreement_weights) * F.logsigmoid(-reward_diffs).view(-1, 1)
        )
        return -weighted_log_probs.mean()

    def get_batch_loss_metrics(
        self,
        model: nn.Module,
        inputs: Dict[str, Any],
        train_eval: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        policy_output = self.concatenated_forward(model, inputs)
        policy_chosen_logps = policy_output["chosen_logps"]
        policy_rejected_logps = policy_output["rejected_logps"]

        if "ref_chosen_logps" in inputs and "ref_rejected_logps" in inputs:
            ref_chosen_logps = inputs["ref_chosen_logps"]
            ref_rejected_logps = inputs["ref_rejected_logps"]
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(inputs)

        reward_diffs = self.beta * (
            (policy_chosen_logps - ref_chosen_logps) - (policy_rejected_logps - ref_rejected_logps)
        )

        annotator_ids = inputs.get(
            "annotator_id",
            torch.zeros(inputs["chosen_input_ids"].shape[0], device=self.accelerator.device, dtype=torch.long),
        ).view(-1)

        with torch.no_grad():
            p_chosen = torch.sigmoid(reward_diffs)
            sample_eta = self.eta[annotator_ids].view(-1, 1)
            prob_observed = sample_eta * p_chosen.view(-1, 1) + (1.0 - sample_eta) * (1.0 - p_chosen.view(-1, 1))
            agreement_weights = sample_eta * p_chosen.view(-1, 1) / (prob_observed + 1e-10)

            if self.is_in_train:
                self._m_step(agreement_weights.detach(), annotator_ids)

        loss = self._re_dpo_loss(reward_diffs, agreement_weights)

        prefix = "eval_" if train_eval == "eval" else ""
        metrics: Dict[str, Any] = {}

        with torch.no_grad():
            chosen_rewards = self.beta * (policy_chosen_logps.detach() - ref_chosen_logps.detach())
            rejected_rewards = self.beta * (policy_rejected_logps.detach() - ref_rejected_logps.detach())
            acc = (chosen_rewards > rejected_rewards).float()
            margins = chosen_rewards - rejected_rewards

            all_acc = self.accelerator.gather_for_metrics(acc)
            all_margins = self.accelerator.gather_for_metrics(margins)
            all_aw = self.accelerator.gather_for_metrics(agreement_weights.squeeze(-1))

            metrics[f"{prefix}rewards/accuracies"] = all_acc.mean().item()
            metrics[f"{prefix}rewards/margins"] = all_margins.mean().item()
            metrics[f"{prefix}em/agreement_weights_mean"] = all_aw.mean().item()
            metrics[f"{prefix}em/agreement_weights_std"] = all_aw.std().item()

            if self.accelerator.is_main_process:
                for i, eta_val in enumerate(self.eta):
                    metrics[f"eta/annotator_{i}"] = eta_val.item()

        return loss, metrics
