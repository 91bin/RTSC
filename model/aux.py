"""LensAuxLoss: InfoNCE / triplet contrastive + optional reconstruction on tokenizer output.

Also provides sup_triplet (supervised triplet with same-date/different-label negatives),
ported from timeseries_cl/0327 ft_master_triplet. sup_triplet uses backbone embeddings
(not tokenizer output) so the classifier needs to run backbone twice (anchor + augmented).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LensAuxLoss(nn.Module):
    def __init__(
        self,
        d_model: int,
        feature_dim: int,
        mode: str,
        noise_std: float,
        n_negs: int,
        temperature: float,
        lambda_nce: float,
        lambda_recon: float,
        triplet_margin: float = 0.2,
        view_feature_dropout: float = 0.0,
        view_time_mask_prob: float = 0.0,
        return_distance_threshold: float = 1.0,
        noise_distribution: str = "gaussian",
        noise_nu: float = 4.0,
        neg_selection: str = "same_date_binary",
        neg_nu: float = 4.0,
        neg_scale: float = 1.0,
        neg_p_threshold: float = 0.05,
        pos_selection: str = "noise_view",
        pos_nu: float = 4.0,
        pos_scale: float = 1.0,
        pos_p_threshold: float = 0.1,
        lambda_adaptive: bool = False,
        noise_location: str = "input",
    ):
        super().__init__()
        self.mode = mode
        self.noise_std = noise_std
        self.n_negs = max(1, n_negs)
        self.temperature = temperature
        # Adaptive lambda: learnable softplus-parameterized scalar so the model
        # can self-adjust how much the contrastive loss contributes. Fixed mode
        # keeps the legacy float behavior.
        if lambda_adaptive:
            init_lambda = max(float(lambda_nce), 1e-4)
            # inverse softplus: log(exp(x) - 1)
            init_raw = math.log(math.expm1(init_lambda))
            self.log_lambda_raw = nn.Parameter(torch.tensor(float(init_raw)))
            self._fixed_lambda_nce = None
        else:
            self.log_lambda_raw = None
            self._fixed_lambda_nce = float(lambda_nce)
        # Where to inject positive-view noise: 'input' (before tokenizer),
        # 'token' (after tokenizer), or 'hidden_prepool' (after the attention
        # encoder but before temporal pooling).
        if noise_location not in ("input", "token", "hidden_prepool"):
            raise ValueError(
                "noise_location must be 'input', 'token', or 'hidden_prepool', "
                f"got {noise_location}"
            )
        self.noise_location = noise_location
        self.lambda_recon = lambda_recon
        self.triplet_margin = triplet_margin
        self.view_feature_dropout = float(view_feature_dropout)
        self.view_time_mask_prob = float(view_time_mask_prob)
        self.return_distance_threshold = float(return_distance_threshold)
        if noise_distribution not in ("gaussian", "student_t"):
            raise ValueError(f"noise_distribution must be gaussian or student_t, got {noise_distribution}")
        self.noise_distribution = noise_distribution
        self.noise_nu = float(noise_nu)
        if neg_selection not in ("same_date_binary", "student_t_tail", "random_inbatch", "return_distance"):
            raise ValueError(
                f"neg_selection must be 'same_date_binary', 'student_t_tail', 'random_inbatch', or 'return_distance', got {neg_selection}"
            )
        self.neg_selection = neg_selection
        self.neg_nu = float(neg_nu)
        self.neg_scale = float(neg_scale)
        self.neg_p_threshold = float(neg_p_threshold)
        # Precompute the two-tailed critical value x_crit such that
        # P(|T| > x_crit | df=nu) = neg_p_threshold. During forward we just
        # compare |Δr / scale| > x_crit, which avoids running a Student-t
        # CDF on-device every step.
        if neg_selection == "student_t_tail":
            from scipy.stats import t as _scipy_t
            self._neg_x_crit = float(_scipy_t.ppf(1.0 - self.neg_p_threshold * 0.5, df=self.neg_nu))
        else:
            self._neg_x_crit = 0.0

        if pos_selection not in ("noise_view", "student_t_center"):
            raise ValueError(
                f"pos_selection must be 'noise_view' or 'student_t_center', got {pos_selection}"
            )
        self.pos_selection = pos_selection
        self.pos_nu = float(pos_nu)
        self.pos_scale = float(pos_scale)
        self.pos_p_threshold = float(pos_p_threshold)
        # x_pos_crit: any |Δr/scale| < x_pos_crit corresponds to a two-tailed
        # central-mass probability P(|T| < x_pos_crit | df=pos_nu) = pos_p_threshold.
        # x_pos_crit = t.ppf((1 + pos_p_threshold) / 2, df=pos_nu).
        if pos_selection == "student_t_center":
            from scipy.stats import t as _scipy_t
            self._pos_x_crit = float(_scipy_t.ppf(0.5 + self.pos_p_threshold * 0.5, df=self.pos_nu))
        else:
            self._pos_x_crit = 0.0
        if mode in ("recon", "both"):
            self.decoder = nn.Linear(d_model, feature_dim)
        else:
            self.decoder = None

    @property
    def lambda_nce(self):
        """Effective contrastive loss weight.

        Fixed mode: returns the stored float. Adaptive mode: returns
        softplus(log_lambda_raw) as a differentiable scalar tensor.
        """
        if self.log_lambda_raw is not None:
            return nn.functional.softplus(self.log_lambda_raw)
        return self._fixed_lambda_nce

    def _sample_noise(self, ref: torch.Tensor) -> torch.Tensor:
        """Sample additive noise of the same shape as ref, scaled by noise_std.

        For student_t, we sample from StudentT(df=nu) then multiply by noise_std.
        Note the sample variance of StudentT(df=nu) is nu/(nu-2), so the effective
        additive std is noise_std * sqrt(nu/(nu-2)) — user should account for that
        when comparing against gaussian at the same noise_std.
        """
        if self.noise_distribution == "gaussian":
            return torch.randn_like(ref) * self.noise_std
        # student_t
        dist = torch.distributions.StudentT(df=self.noise_nu)
        sample = dist.sample(ref.shape).to(ref.device)
        return sample * self.noise_std

    def augment_tokens(self, z: torch.Tensor) -> torch.Tensor:
        """Token-space positive-view augmentation (noise_location='token').

        Applies additive noise on tokenizer output (B, T, S, d_model). Only
        supports the noise term; feature-dropout / time-mask are input-space
        semantics that do not translate to token space.
        """
        if self.view_feature_dropout > 0 or self.view_time_mask_prob > 0:
            raise ValueError(
                "noise_location='token' does not support view_feature_dropout / view_time_mask_prob; "
                "set both to 0 or use noise_location='input'."
            )
        if self.noise_std <= 0:
            return z
        return z + self._sample_noise(z)

    def augment_hidden(self, z: torch.Tensor) -> torch.Tensor:
        """Post-encoder, pre-pooling positive-view augmentation."""
        if self.view_feature_dropout > 0 or self.view_time_mask_prob > 0:
            raise ValueError(
                "noise_location='hidden_prepool' does not support view_feature_dropout / "
                "view_time_mask_prob; set both to 0."
            )
        if self.noise_std <= 0:
            return z
        return z + self._sample_noise(z)

    def augment_view(self, x: torch.Tensor) -> torch.Tensor:
        """Apply noise + feature dropout + time mask to x (B, T, S, F).

        Ported from timeseries_cl/0327's apply_stock_augmentation. Feature and time
        masks are drawn per-(batch, stock) so each stock/date pair gets its own
        random augmentation. Feature dropout uses inverted-dropout rescaling.
        """
        aug = x.clone()
        if self.noise_std > 0:
            aug = aug + self._sample_noise(aug)
        if self.view_feature_dropout > 0:
            B, T, S, F = aug.shape
            keep = (torch.rand(B, 1, S, F, device=aug.device) > self.view_feature_dropout).to(aug.dtype)
            scale = keep.mean().clamp_min(1e-2).reciprocal()
            aug = aug * keep * scale
        if self.view_time_mask_prob > 0:
            B, T, S, F = aug.shape
            keep = (torch.rand(B, T, S, 1, device=aug.device) > self.view_time_mask_prob).to(aug.dtype)
            aug = aug * keep
        return aug

    def _distance_neg_mask(
        self,
        norm_return: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a negative mask from return distances.

        Two selection strategies (controlled by self.neg_selection):

        - "same_date_binary" (legacy): same batch-date + |Δr|>return_distance_threshold.
        - "student_t_tail": drop same-date constraint. Model return distance as a
          Student-t random variable, keep pairs whose two-tailed survival probability
          P(|Δr/scale| > observed | ν) < neg_p_threshold — i.e., pairs in the tail
          of a heavy-tailed reference distribution.

        Returns (neg_mask, valid_flat) where neg_mask has shape (BS, BS) with
        the diagonal zeroed, and valid_flat is a (BS,) bool of cells that both
        (a) have a valid mask, and (b) have a finite norm_return.
        """
        B, S = norm_return.shape
        device = norm_return.device
        r_flat = norm_return.reshape(B * S)
        m_flat = mask.reshape(B * S).bool()
        valid = m_flat & torch.isfinite(r_flat)

        both_valid = valid.unsqueeze(0) & valid.unsqueeze(1)
        r_safe = torch.where(valid, r_flat, torch.zeros_like(r_flat))
        delta = (r_safe.unsqueeze(0) - r_safe.unsqueeze(1)).abs()

        if self.neg_selection == "same_date_binary":
            idx = torch.arange(B * S, device=device)
            b_idx = idx // S
            same_date = b_idx.unsqueeze(0) == b_idx.unsqueeze(1)
            far_enough = delta > self.return_distance_threshold
            neg_mask = same_date & both_valid & far_enough
        elif self.neg_selection == "random_inbatch":
            # No return-distance / date gating: every valid non-self cell is a
            # negative candidate. Batch-hard mining downstream picks the hardest.
            neg_mask = both_valid
        elif self.neg_selection == "return_distance":
            # Cross-date, cross-stock allowed. Fixed |Δr/scale| threshold — no
            # Student-t (or any other) distribution assumption. Uses the same
            # return_distance_threshold parameter as same_date_binary but applied
            # to the standardized (Δr / scale) magnitude instead of raw Δr, and
            # without the same-date constraint. Any cell whose standardized return
            # gap exceeds the threshold is a negative candidate.
            standardized = delta / max(self.neg_scale, 1e-8)
            far_enough = standardized > self.return_distance_threshold
            neg_mask = both_valid & far_enough
        else:  # "student_t_tail" — cross-date, cross-stock allowed
            # Precomputed critical value x_crit: any |Δr/scale| > x_crit corresponds
            # to two-tailed survival prob < neg_p_threshold under Student-t(df=neg_nu).
            standardized = delta / max(self.neg_scale, 1e-8)
            tail_neg = standardized > self._neg_x_crit
            neg_mask = both_valid & tail_neg

        neg_mask.fill_diagonal_(False)
        return neg_mask, valid

    def _distance_pos_mask(
        self,
        norm_return: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-date, cross-stock positives whose |Δr/scale| falls in the
        central mass of a Student-t(pos_nu) reference (P(|T| < x_pos_crit) <
        pos_p_threshold). Diagonal excluded.
        """
        B, S = norm_return.shape
        r_flat = norm_return.reshape(B * S)
        m_flat = mask.reshape(B * S).bool()
        valid = m_flat & torch.isfinite(r_flat)
        both_valid = valid.unsqueeze(0) & valid.unsqueeze(1)
        r_safe = torch.where(valid, r_flat, torch.zeros_like(r_flat))
        delta = (r_safe.unsqueeze(0) - r_safe.unsqueeze(1)).abs()
        standardized = delta / max(self.pos_scale, 1e-8)
        close_pos = standardized < self._pos_x_crit
        pos_mask = both_valid & close_pos
        pos_mask.fill_diagonal_(False)
        return pos_mask, valid

    def compute_distance_triplet(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        norm_return: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Batch-hard triplet with return-distance negatives.

        Positive strategy is controlled by self.pos_selection:
        - "noise_view" (default): positive_embeddings arg holds the noise-augmented
          view. sim_ap = <a_i, p_i>.
        - "student_t_center": positive_embeddings is ignored. For each anchor we
          pick a "hardest positive" from batch cells whose |Δr/scale| falls in the
          central mass of a Student-t reference — using batch-hard mining
          (lowest sim among valid positive candidates).
        """
        B, S, d = anchor_embeddings.shape
        device = anchor_embeddings.device
        zero = anchor_embeddings.sum() * 0.0

        a = nn.functional.normalize(anchor_embeddings.reshape(B * S, d), dim=-1)

        neg_mask, valid = self._distance_neg_mask(norm_return, mask)

        if self.pos_selection == "student_t_center":
            pos_mask, _ = self._distance_pos_mask(norm_return, mask)
            valid_anchor = valid & neg_mask.any(dim=1) & pos_mask.any(dim=1)
            if not bool(valid_anchor.any()):
                return zero, {
                    "dist_triplet": zero.detach(),
                    "dist_triplet_valid_frac": torch.tensor(0.0, device=device),
                    "dist_triplet_neg_frac": torch.tensor(0.0, device=device),
                    "dist_triplet_pos_frac": torch.tensor(0.0, device=device),
                }
            sim_aa = a @ a.t()
            hardest_neg = sim_aa.masked_fill(~neg_mask, -float("inf")).max(dim=1).values
            # "hardest positive" = positive candidate with lowest similarity —
            # standard batch-hard convention.
            hardest_pos = sim_aa.masked_fill(~pos_mask, float("inf")).min(dim=1).values
            losses = nn.functional.relu(hardest_neg - hardest_pos + self.triplet_margin)
            contrast = losses[valid_anchor].mean()
            return contrast, {
                "dist_triplet": contrast.detach(),
                "dist_triplet_valid_frac": valid_anchor.float().mean().detach(),
                "dist_triplet_neg_frac": neg_mask.float().mean().detach(),
                "dist_triplet_pos_frac": pos_mask.float().mean().detach(),
            }

        # noise_view path (default)
        valid_anchor = valid & neg_mask.any(dim=1)
        if not bool(valid_anchor.any()):
            return zero, {
                "dist_triplet": zero.detach(),
                "dist_triplet_valid_frac": torch.tensor(0.0, device=device),
                "dist_triplet_neg_frac": torch.tensor(0.0, device=device),
            }
        sim_aa = a @ a.t()
        hardest_neg = sim_aa.masked_fill(~neg_mask, -float("inf")).max(dim=1).values
        p = nn.functional.normalize(positive_embeddings.reshape(B * S, d), dim=-1)
        pos_sim = (a * p).sum(-1)
        losses = nn.functional.relu(hardest_neg - pos_sim + self.triplet_margin)
        contrast = losses[valid_anchor].mean()
        return contrast, {
            "dist_triplet": contrast.detach(),
            "dist_triplet_valid_frac": valid_anchor.float().mean().detach(),
            "dist_triplet_neg_frac": neg_mask.float().mean().detach(),
        }

    def compute_distance_infonce(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        norm_return: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Softmax-CE InfoNCE with return-distance negatives.

        Positive strategy is controlled by self.pos_selection (same as
        compute_distance_triplet).
        """
        B, S, d = anchor_embeddings.shape
        device = anchor_embeddings.device
        zero = anchor_embeddings.sum() * 0.0

        a = nn.functional.normalize(anchor_embeddings.reshape(B * S, d), dim=-1)
        neg_mask, valid = self._distance_neg_mask(norm_return, mask)

        if self.pos_selection == "student_t_center":
            pos_mask, _ = self._distance_pos_mask(norm_return, mask)
            valid_anchor = valid & neg_mask.any(dim=1) & pos_mask.any(dim=1)
            if not bool(valid_anchor.any()):
                return zero, {
                    "dist_nce": zero.detach(),
                    "dist_nce_valid_frac": torch.tensor(0.0, device=device),
                    "dist_nce_neg_frac": torch.tensor(0.0, device=device),
                    "dist_nce_pos_frac": torch.tensor(0.0, device=device),
                }
            sim_all = a @ a.t()
            # Use hardest positive = lowest similarity in pos_mask, mirroring
            # the triplet path.
            sim_ap = sim_all.masked_fill(~pos_mask, float("inf")).min(dim=1, keepdim=True).values
            sim_an = sim_all.masked_fill(~neg_mask, float("-inf"))
            logits = torch.cat([sim_ap, sim_an], dim=-1) / self.temperature
            log_prob_pos = logits[:, 0] - torch.logsumexp(logits, dim=-1)
            losses = -log_prob_pos
            contrast = losses[valid_anchor].mean()
            return contrast, {
                "dist_nce": contrast.detach(),
                "dist_nce_valid_frac": valid_anchor.float().mean().detach(),
                "dist_nce_neg_frac": neg_mask.float().mean().detach(),
                "dist_nce_pos_frac": pos_mask.float().mean().detach(),
            }

        # noise_view path (default)
        p = nn.functional.normalize(positive_embeddings.reshape(B * S, d), dim=-1)
        valid_anchor = valid & neg_mask.any(dim=1)
        if not bool(valid_anchor.any()):
            return zero, {
                "dist_nce": zero.detach(),
                "dist_nce_valid_frac": torch.tensor(0.0, device=device),
                "dist_nce_neg_frac": torch.tensor(0.0, device=device),
            }
        sim_ap = (a * p).sum(-1, keepdim=True)
        sim_an = a @ a.t()
        sim_an = sim_an.masked_fill(~neg_mask, float("-inf"))
        logits = torch.cat([sim_ap, sim_an], dim=-1) / self.temperature
        log_prob_pos = logits[:, 0] - torch.logsumexp(logits, dim=-1)
        losses = -log_prob_pos
        contrast = losses[valid_anchor].mean()
        return contrast, {
            "dist_nce": contrast.detach(),
            "dist_nce_valid_frac": valid_anchor.float().mean().detach(),
            "dist_nce_neg_frac": neg_mask.float().mean().detach(),
        }

    def compute_supervised_infonce(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Supervised InfoNCE mirroring sup_triplet's pos/neg construction.

        Positive = the augmented view of the same cell.
        Negatives = same-date cells with disagreeing labels (masked-off cells excluded).

        Loss form: softmax cross-entropy where the row is
        [anchor·positive, anchor·other_1, anchor·other_2, ...] / temperature,
        with non-negative entries set to -inf so they contribute nothing. The
        target is index 0 (the positive column). Only anchors that (a) are valid
        and (b) have at least one valid negative contribute to the loss.
        """
        B, S, d = anchor_embeddings.shape
        device = anchor_embeddings.device
        zero = anchor_embeddings.sum() * 0.0

        a = nn.functional.normalize(anchor_embeddings.reshape(B * S, d), dim=-1)
        p = nn.functional.normalize(positive_embeddings.reshape(B * S, d), dim=-1)

        y_flat = y.reshape(B * S)
        m_flat = mask.reshape(B * S).bool()

        idx = torch.arange(B * S, device=device)
        b_idx = idx // S
        same_date = b_idx.unsqueeze(0) == b_idx.unsqueeze(1)
        both_valid = m_flat.unsqueeze(0) & m_flat.unsqueeze(1)
        diff_label = y_flat.unsqueeze(0) != y_flat.unsqueeze(1)
        neg_mask = same_date & both_valid & diff_label
        neg_mask.fill_diagonal_(False)

        valid_anchor = m_flat & neg_mask.any(dim=1)
        if not bool(valid_anchor.any()):
            return zero, {
                "sup_nce": zero.detach(),
                "sup_nce_valid_frac": torch.tensor(0.0, device=device),
                "sup_nce_neg_frac": torch.tensor(0.0, device=device),
            }

        sim_ap = (a * p).sum(-1, keepdim=True)                          # (BS, 1)
        sim_an = a @ a.t()                                              # (BS, BS)
        sim_an = sim_an.masked_fill(~neg_mask, float("-inf"))
        logits = torch.cat([sim_ap, sim_an], dim=-1) / self.temperature  # (BS, 1+BS)

        log_prob_pos = logits[:, 0] - torch.logsumexp(logits, dim=-1)
        losses = -log_prob_pos
        contrast = losses[valid_anchor].mean()
        return contrast, {
            "sup_nce": contrast.detach(),
            "sup_nce_valid_frac": valid_anchor.float().mean().detach(),
            "sup_nce_neg_frac": neg_mask.float().mean().detach(),
        }

    def compute_supervised_triplet(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Supervised batch-hard triplet.

        anchor_embeddings, positive_embeddings: (B, S, d_model) — pooled backbone
            outputs for the two views.
        y: (B, S) — binary labels (0/1). Meaningful only where mask=True.
        mask: (B, S) — bool, True where the label is valid.

        Negative mask: same-date cells whose label disagrees with the anchor's.
        Batch-hard: pick the negative with the highest anchor-to-anchor similarity.
        Loss: ReLU(hardest_neg_sim - anchor_positive_sim + margin), averaged over
        valid anchors that have at least one negative candidate.
        """
        B, S, d = anchor_embeddings.shape
        device = anchor_embeddings.device
        zero = anchor_embeddings.sum() * 0.0

        a = nn.functional.normalize(anchor_embeddings.reshape(B * S, d), dim=-1)
        p = nn.functional.normalize(positive_embeddings.reshape(B * S, d), dim=-1)

        y_flat = y.reshape(B * S)
        m_flat = mask.reshape(B * S).bool()

        idx = torch.arange(B * S, device=device)
        b_idx = idx // S
        same_date = b_idx.unsqueeze(0) == b_idx.unsqueeze(1)          # (BS, BS)
        both_valid = m_flat.unsqueeze(0) & m_flat.unsqueeze(1)
        diff_label = y_flat.unsqueeze(0) != y_flat.unsqueeze(1)
        neg_mask = same_date & both_valid & diff_label
        neg_mask.fill_diagonal_(False)

        valid_anchor = m_flat & neg_mask.any(dim=1)
        if not bool(valid_anchor.any()):
            return zero, {
                "sup_triplet": zero.detach(),
                "sup_triplet_valid_frac": torch.tensor(0.0, device=device),
                "sup_triplet_neg_frac": torch.tensor(0.0, device=device),
            }

        sim_aa = a @ a.t()                                             # (BS, BS)
        hardest_neg = sim_aa.masked_fill(~neg_mask, -float("inf")).max(dim=1).values
        pos_sim = (a * p).sum(-1)
        losses = nn.functional.relu(hardest_neg - pos_sim + self.triplet_margin)
        contrast = losses[valid_anchor].mean()
        return contrast, {
            "sup_triplet": contrast.detach(),
            "sup_triplet_valid_frac": valid_anchor.float().mean().detach(),
            "sup_triplet_neg_frac": neg_mask.float().mean().detach(),
        }

    def forward(
        self,
        x: torch.Tensor,
        tokenizer: nn.Module,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        breakdown: dict[str, torch.Tensor] = {}
        zero = x.new_zeros(())
        contrast_term = zero
        recon_term = zero

        if self.mode in ("infonce", "triplet", "nce_tri", "both"):
            x_pos = x + self._sample_noise(x)
            z_pos = tokenizer(x_pos)
            x_neg = x.flip(dims=[1])
            z_neg = tokenizer(x_neg)

            a = nn.functional.normalize(tokens.mean(dim=1).reshape(-1, tokens.size(-1)), dim=-1)
            p = nn.functional.normalize(z_pos.mean(dim=1).reshape(-1, z_pos.size(-1)), dim=-1)
            n0 = nn.functional.normalize(z_neg.mean(dim=1).reshape(-1, z_neg.size(-1)), dim=-1)

            sim_ap = (a * p).sum(-1)
            sim_neg_list = [(a * n0).sum(-1)]
            for k in range(1, self.n_negs):
                shift = k % max(n0.size(0), 1)
                if shift == 0:
                    shift = 1
                sim_neg_list.append((a * torch.roll(n0, shifts=shift, dims=0)).sum(-1))

            sim_neg_stack = torch.stack(sim_neg_list, dim=-1)
            sim_neg_hard = sim_neg_stack.max(dim=-1).values

            if self.mode == "triplet":
                contrast_term = nn.functional.relu(
                    self.triplet_margin - sim_ap + sim_neg_hard
                ).mean()
                breakdown["triplet"] = contrast_term
            elif self.mode == "nce_tri":
                # combined InfoNCE + triplet on the same anchor/positive/negative views
                logits = torch.stack([sim_ap] + sim_neg_list, dim=-1) / self.temperature
                target = torch.zeros(logits.size(0), dtype=torch.long, device=x.device)
                nce_loss = nn.functional.cross_entropy(logits, target)
                tri_loss = nn.functional.relu(
                    self.triplet_margin - sim_ap + sim_neg_hard
                ).mean()
                contrast_term = nce_loss + tri_loss
                breakdown["nce"] = nce_loss
                breakdown["triplet"] = tri_loss
            else:
                logits = torch.stack([sim_ap] + sim_neg_list, dim=-1) / self.temperature
                target = torch.zeros(logits.size(0), dtype=torch.long, device=x.device)
                contrast_term = nn.functional.cross_entropy(logits, target)
                breakdown["nce"] = contrast_term

        if self.mode in ("recon", "both"):
            assert self.decoder is not None
            x_hat = self.decoder(tokens)
            recon_term = nn.functional.mse_loss(x_hat, x)
            breakdown["recon"] = recon_term

        total = self.lambda_nce * contrast_term + self.lambda_recon * recon_term
        return total, breakdown
