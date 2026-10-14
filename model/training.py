"""Train/eval loops for the DTML classification task."""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, matthews_corrcoef
from torch import nn
from torch.utils.data import DataLoader

from bundles import DTMLPanelBundle
from data import make_dtml_loader
from features import (
    build_feature_attention_mask,
    build_stock_attention_mask,
)
from heads import StockDirectionClassifier
from losses import (
    masked_bce_with_logits,
    masked_mse_return,
    masked_student_t_nll,
    rank_mask_by_return,
    student_t_prob_positive,
    supervised_contrastive_stock_loss,
)
from metrics import ranking_portfolio_metrics
from utils import seed_everything

def _val_staggered_ar_ls(val_prob: np.ndarray, val_mask: np.ndarray, val_raw_y: np.ndarray,
                          K: int = 10, HOLD: int = 10, COST_BPS: float = 30.0) -> tuple[float, float]:
    """Compute (long_only_AR, long_short_AR) via staggered top-K portfolio on val split.
    Uses per-cell probabilities as ranking scores. Returns annualized returns after cost."""
    T = val_prob.shape[0]
    cost_rate = COST_BPS / 10000.0

    def _long_only():
        subs_cum = []
        for off in range(HOLD):
            rebs, prev_w = [], {}
            for t in range(off, T - HOLD + 1, HOLD):
                m = val_mask[t] & np.isfinite(val_raw_y[t]) & np.isfinite(val_prob[t])
                if int(m.sum()) < K:
                    continue
                idx = np.flatnonzero(m)
                top = idx[np.argsort(-val_prob[t, idx])[:K]]
                g = float(np.mean(val_raw_y[t, top]))
                w = {int(a): 1.0 / K for a in top}
                if cost_rate > 0:
                    all_a = set(w) | set(prev_w)
                    one_way = 0.5 * sum(abs(w.get(a, 0.0) - prev_w.get(a, 0.0)) for a in all_a)
                    g -= cost_rate * one_way
                prev_w = w; rebs.append(g)
            if rebs:
                cum = float(np.prod([1.0 + r for r in rebs])) - 1.0
                subs_cum.append(cum)
        if not subs_cum:
            return float("nan")
        pc = float(np.mean(subs_cum))
        return (1 + pc) ** (252.0 / T) - 1.0 if pc > -1.0 else float("nan")

    def _long_short():
        subs_cum = []
        for off in range(HOLD):
            rebs, prev_wL, prev_wS = [], {}, {}
            for t in range(off, T - HOLD + 1, HOLD):
                m = val_mask[t] & np.isfinite(val_raw_y[t]) & np.isfinite(val_prob[t])
                if int(m.sum()) < 2 * K:
                    continue
                idx = np.flatnonzero(m)
                order = np.argsort(val_prob[t, idx])
                bot = idx[order[:K]]
                top = idx[order[-K:]]
                long_ret = float(np.mean(val_raw_y[t, top]))
                short_ret = -float(np.mean(val_raw_y[t, bot]))
                gross = long_ret + short_ret
                wL_new = {int(a): 1.0 / K for a in top}
                wS_new = {int(a): 1.0 / K for a in bot}
                all_L = set(wL_new) | set(prev_wL)
                all_S = set(wS_new) | set(prev_wS)
                one_way_L = 0.5 * sum(abs(wL_new.get(a, 0.0) - prev_wL.get(a, 0.0)) for a in all_L)
                one_way_S = 0.5 * sum(abs(wS_new.get(a, 0.0) - prev_wS.get(a, 0.0)) for a in all_S)
                cost = cost_rate * (one_way_L + one_way_S)
                rebs.append(gross - cost)
                prev_wL, prev_wS = wL_new, wS_new
            if rebs:
                cum = float(np.prod([1.0 + r for r in rebs])) - 1.0
                subs_cum.append(cum)
        if not subs_cum:
            return float("nan")
        pc = float(np.mean(subs_cum))
        return (1 + pc) ** (252.0 / T) - 1.0 if pc > -1.0 else float("nan")

    return _long_only(), _long_short()


@torch.no_grad()
def evaluate_dtml(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    threshold: float = 0.5,
    amp: bool = True,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    head_type = getattr(model, "head_type", "bce")
    loss_sum = 0.0
    cell_count = 0
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    from contextlib import nullcontext
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp and device.type == "cuda"
        else nullcontext()
    )
    for xb, yb, rb, mb, _nb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        rb = rb.to(device, non_blocking=True)
        mb = mb.to(device, non_blocking=True)
        with autocast_ctx:
            main, _aux_loss, _aux_breakdown = model(xb)
            if head_type == "t_nll":
                mu, sigma, nu = main
                loss = masked_student_t_nll(mu, sigma, nu, rb, mb)
            elif head_type == "mse_return":
                loss = masked_mse_return(main, rb, mb)
            else:
                loss = masked_bce_with_logits(main, yb, mb, pos_weight)
        if head_type == "t_nll":
            prob_np = student_t_prob_positive(
                mu.float().detach().cpu().numpy(),
                sigma.float().detach().cpu().numpy(),
                nu.float().detach().cpu().numpy(),
            )
        elif head_type == "mse_return":
            # Predicted return itself is the ranking score. For binary
            # accuracy/MCC we treat sign(pred) as the class prediction, so
            # store the raw predicted return in the "prob" slot and let the
            # >= threshold path (default 0.0) recover a binary label.
            prob_np = main.float().detach().cpu().numpy()
        else:
            # Match baseline: sigmoid in the autocast dtype (bf16 when amp is on),
            # then cast to fp32. Applying .float() BEFORE sigmoid would give
            # slightly different values near probability=0.5, flipping y_pred and
            # shifting MCC even when the loss agrees to 16 decimals.
            prob_np = torch.sigmoid(main).float().detach().cpu().numpy()
        valid_count = int(mb.sum().detach().cpu())
        loss_sum += float(loss.detach().cpu()) * valid_count
        cell_count += valid_count
        probs.append(prob_np)
        labels.append(yb.detach().cpu().numpy())
        masks.append(mb.detach().cpu().numpy().astype(bool))

    prob_arr = np.concatenate(probs, axis=0)
    label_arr = np.concatenate(labels, axis=0)
    mask_arr = np.concatenate(masks, axis=0)
    y_true = label_arr[mask_arr].astype(np.int64)
    y_prob = prob_arr[mask_arr]
    y_pred = (y_prob >= threshold).astype(np.int64)
    metrics = {
        "loss": loss_sum / max(1, cell_count),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "pred_positive_rate": float(y_pred.mean()) if len(y_pred) else float("nan"),
        "prob_mean": float(y_prob.mean()) if len(y_prob) else float("nan"),
        "threshold": float(threshold),
    }
    return metrics, prob_arr, label_arr, mask_arr


def train_dtml_seed(
    bundle: DTMLPanelBundle,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, object]]:
    seed_everything(seed)
    feature_attn_mask, feature_mask_meta = build_feature_attention_mask(bundle.x_train, args)
    stock_attn_mask, stock_mask_meta = build_stock_attention_mask(bundle.x_train, args)
    model = StockDirectionClassifier(
        bundle.feature_dim,
        bundle.n_stocks,
        bundle.seq_len,
        args,
        feature_attn_mask=feature_attn_mask,
        stock_attn_mask=stock_attn_mask,
    ).to(device)
    head_type = getattr(model, "head_type", "bce")
    train_loader = make_dtml_loader(
        bundle.x_train, bundle.y_train, bundle.raw_y_train, bundle.mask_train,
        args.dtml_batch_size, True, seed, norm_return=bundle.norm_return_train,
    )
    val_loader = make_dtml_loader(
        bundle.x_val, bundle.y_val, bundle.raw_y_val, bundle.mask_val,
        args.dtml_eval_batch_size, False, seed, norm_return=bundle.norm_return_val,
    )
    test_loader = make_dtml_loader(
        bundle.x_test, bundle.y_test, bundle.raw_y_test, bundle.mask_test,
        args.dtml_eval_batch_size, False, seed, norm_return=bundle.norm_return_test,
    )

    positives = float(bundle.y_train[bundle.mask_train].sum())
    negatives = float(bundle.mask_train.sum() - positives)
    pos_weight_value = negatives / positives if positives > 0 else 1.0
    # Set runtime scale on market_prior_head based on train positive rate.
    if getattr(model, "market_prior_head", None) is not None:
        train_positive_rate_val = (positives / float(bundle.mask_train.sum())
                                    if bundle.mask_train.sum() > 0 else 0.0)
        floor = float(getattr(args, "market_prior_train_positive_rate_floor", 0.0))
        if floor > 0.0 and train_positive_rate_val < floor:
            model.market_prior_head.runtime_scale = float(getattr(args, "market_prior_train_positive_rate_low_scale", 1.0))
        else:
            model.market_prior_head.runtime_scale = 1.0
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Match baseline: compute the fixed threshold band's value from
    # train_positive_rate and use it as the per-epoch validation threshold.
    # Without this the training-time val_mcc is measured at 0.5 while baseline
    # measures at 0.455 (for our band), causing best_epoch selection to
    # diverge even though model outputs are bit-identical.
    from threshold import fixed_threshold_for_train_rate
    train_positive_rate_val = (positives / float(bundle.mask_train.sum())
                                if bundle.mask_train.sum() > 0 else 0.0)
    _bands = getattr(args, "dtml_train_rate_fixed_threshold_bands", []) or []
    _fixed_thr, _fixed_band = fixed_threshold_for_train_rate(_bands, train_positive_rate_val)
    if _fixed_thr is not None and getattr(args, "dtml_threshold_mode", "fixed").endswith("_clipped"):
        _fixed_thr = float(np.clip(_fixed_thr, args.dtml_threshold_min, args.dtml_threshold_max))
    validation_threshold = _fixed_thr if _fixed_thr is not None else 0.5

    use_amp = bool(getattr(args, "amp", False)) and device.type == "cuda"

    def _autocast():
        # bfloat16 autocast on CUDA when AMP is enabled, otherwise nullcontext.
        # Bfloat16 has fp32's exponent range so we do NOT wrap in GradScaler
        # (unlike default float16 autocast).
        from contextlib import nullcontext
        if use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    # ---- Stage 1: contrastive-only warmup ----
    two_stage = bool(getattr(args, "two_stage", False))
    stage1_epochs = int(getattr(args, "stage1_epochs", 0)) if two_stage else 0
    if two_stage:
        if getattr(model, "lens_aux", None) is None:
            raise ValueError("--two-stage requires --aux-lens-mode != none")
        print(f"[stage1] contrastive-only warmup for {stage1_epochs} epochs", flush=True)
        for epoch in range(1, stage1_epochs + 1):
            model.train()
            for xb, yb, rb, mb, nb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                nb = nb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with _autocast():
                    _main, aux_loss, _ = model(xb, y=yb, mask=mb, norm_return=nb)
                    if aux_loss is None:
                        raise RuntimeError("stage 1 expects aux_loss to be produced")
                    loss = aux_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        # Freeze backbone (and market_gate) for stage 2. Head + market_prior stay trainable.
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        if getattr(model, "market_gate", None) is not None:
            for p in model.market_gate.parameters():
                p.requires_grad_(False)
        # Suspend aux so stage 2 skips the extra backbone forward.
        model.suspend_aux = True
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
        print(f"[stage2] backbone frozen, training head only", flush=True)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_mcc = -2.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    # Optional multi-criterion validation selection: track additional best states for
    # long-only AR and long-short AR (in addition to the primary MCC-based selection).
    multi_val_select = bool(getattr(args, "val_selection_multi", False))
    best_ar_state: dict[str, torch.Tensor] | None = None
    best_ls_ar_state: dict[str, torch.Tensor] | None = None
    best_val_ar = -float("inf")
    best_val_ls_ar = -float("inf")
    best_ar_epoch = 0
    best_ls_ar_epoch = 0
    val_sel_K = int(getattr(args, "val_selection_top_k", 10))
    val_sel_hold = int(getattr(args, "val_selection_hold", 10))
    val_sel_cost_bps = float(getattr(args, "val_selection_cost_bps", 30.0))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cells = 0
        total_aux_sum = 0.0
        total_aux_batches = 0
        for xb, yb, rb, mb, nb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            rb = rb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)
            nb = nb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                main, aux_loss, _aux_breakdown = model(xb, y=yb, mask=mb, norm_return=nb)
                if head_type == "t_nll":
                    mu, sigma, nu = main
                    loss = masked_student_t_nll(mu, sigma, nu, rb, mb)
                elif head_type == "mse_return":
                    loss = masked_mse_return(main, rb, mb)
                else:
                    keep_pct = float(getattr(args, "bce_rank_keep_pct", 0.0))
                    bce_mask = rank_mask_by_return(rb, mb, keep_pct) if keep_pct > 0.0 else mb
                    loss = masked_bce_with_logits(main, yb, bce_mask, pos_weight)
                # Legacy supervised contrastive on pooled stock embeddings.
                sup_weight = float(getattr(args, "contrastive_loss_weight", 0.0))
                if sup_weight > 0.0:
                    sup_emb = getattr(model, "last_stock_embeddings", None)
                    if sup_emb is not None:
                        contrastive_loss = supervised_contrastive_stock_loss(
                            sup_emb,
                            yb,
                            mb,
                            float(getattr(args, "contrastive_temperature", 0.1)),
                            int(getattr(args, "contrastive_max_tokens", 1024)),
                            str(getattr(args, "contrastive_loss_mode", "global")),
                        )
                        loss = loss + sup_weight * contrastive_loss
                if aux_loss is not None:
                    loss = loss + aux_loss
                    total_aux_sum += float(aux_loss.detach().cpu())
                    total_aux_batches += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            valid_count = int(mb.sum().detach().cpu())
            total_loss += float(loss.detach().cpu()) * valid_count
            total_cells += valid_count

        val_metrics, _val_prob, _val_label, _val_mask = evaluate_dtml(
            model, val_loader, device, pos_weight,
            threshold=validation_threshold, amp=use_amp,
        )
        train_loss = total_loss / max(1, total_cells)
        train_aux_loss = total_aux_sum / max(1, total_aux_batches) if total_aux_batches else 0.0
        # Log adaptive λ (softplus of learnable raw) once per epoch — used to
        # verify empirically whether the naïve L_bce + λ·L_tri formulation
        # actually collapses λ→0 under gradient descent.
        lambda_val = None
        if getattr(model, "lens_aux", None) is not None:
            lam = model.lens_aux.lambda_nce
            lambda_val = float(lam.detach()) if hasattr(lam, "detach") else float(lam)
            print(f"[epoch {epoch}] lambda_nce={lambda_val:.6f} train_aux_loss={train_aux_loss:.6f}", flush=True)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_aux_loss": float(train_aux_loss),
                "lambda_nce": lambda_val,
                "val_loss": val_metrics["loss"],
                "val_mcc": val_metrics["mcc"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )
        improved = (val_metrics["mcc"] > best_val_mcc) or (
            math.isclose(val_metrics["mcc"], best_val_mcc) and val_metrics["loss"] < best_val_loss
        )
        if improved:
            best_val_mcc = val_metrics["mcc"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Multi-criterion validation selection: also track best-AR and best-LS-AR states.
        if multi_val_select:
            val_ar_epoch, val_ls_ar_epoch = _val_staggered_ar_ls(
                _val_prob, _val_mask, bundle.raw_y_val,
                K=val_sel_K, HOLD=val_sel_hold, COST_BPS=val_sel_cost_bps,
            )
            if np.isfinite(val_ar_epoch) and val_ar_epoch > best_val_ar:
                best_val_ar = float(val_ar_epoch)
                best_ar_epoch = epoch
                best_ar_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if np.isfinite(val_ls_ar_epoch) and val_ls_ar_epoch > best_val_ls_ar:
                best_val_ls_ar = float(val_ls_ar_epoch)
                best_ls_ar_epoch = epoch
                best_ls_ar_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            history[-1]["val_ar"] = float(val_ar_epoch)
            history[-1]["val_ls_ar"] = float(val_ls_ar_epoch)

        # Patience checked *after* all selectors have logged this epoch.
        if not improved and epochs_without_improvement >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    train_eval_loader = make_dtml_loader(
        bundle.x_train, bundle.y_train, bundle.raw_y_train, bundle.mask_train,
        args.dtml_eval_batch_size, False, seed, norm_return=bundle.norm_return_train,
    )
    # First pass eval at the default 0.5 threshold to gather predictions.
    train_probe, _tp, _tl, _tm = evaluate_dtml(model, train_eval_loader, device, pos_weight, amp=use_amp)
    val_probe, _vp, _vl, _vm = evaluate_dtml(model, val_loader, device, pos_weight, amp=use_amp)
    test_probe, test_prob, test_label, test_mask = evaluate_dtml(model, test_loader, device, pos_weight, amp=use_amp)

    # Compute selected threshold using the flat probability arrays.
    from threshold import compute_selected_threshold
    train_positive_rate = float(bundle.y_train[bundle.mask_train].mean()) if bundle.mask_train.any() else float("nan")
    train_mask_flat = bundle.mask_train.reshape(-1)
    train_label_flat = bundle.y_train.reshape(-1)[train_mask_flat].astype(np.int64)
    val_label_flat = _vl.reshape(-1)[_vm.reshape(-1)].astype(np.int64)
    val_prob_flat = _vp.reshape(-1)[_vm.reshape(-1)]
    train_prob_flat = _tp.reshape(-1)[_tm.reshape(-1)]
    selected_threshold, threshold_metric, threshold_score = compute_selected_threshold(
        args,
        train_positive_rate=train_positive_rate,
        train_prob_flat=train_prob_flat,
        train_label_flat=train_label_flat,
        val_prob_flat=val_prob_flat,
        val_label_flat=val_label_flat,
    )
    if head_type == "mse_return":
        # For a regression head the "prob" slot holds the predicted return.
        # The natural sign-based decision rule is `predicted_return > 0` → up,
        # so override to threshold=0. Portfolio ranking (top-K by score) is
        # unaffected by this — it only touches accuracy/MCC/pred_positive_rate.
        selected_threshold = 0.0
        threshold_metric = "mse_return_sign"
        threshold_score = float("nan")
    # Re-evaluate using selected threshold for final metrics.
    train_metrics, _train_prob, _train_label, _train_mask = evaluate_dtml(
        model, train_eval_loader, device, pos_weight, threshold=selected_threshold, amp=use_amp,
    )
    val_metrics, _val_prob, _val_label, _val_mask = evaluate_dtml(
        model, val_loader, device, pos_weight, threshold=selected_threshold, amp=use_amp,
    )
    test_metrics, test_prob, test_label, test_mask = evaluate_dtml(
        model, test_loader, device, pos_weight, threshold=selected_threshold, amp=use_amp,
    )

    flat_mask = test_mask.reshape(-1)
    groups = np.repeat(bundle.date_test, bundle.n_stocks)[flat_mask]
    assets = np.tile(np.arange(bundle.n_stocks, dtype=np.int64), len(bundle.date_test))[flat_mask]
    rank_metrics = ranking_portfolio_metrics(
        scores=test_prob.reshape(-1)[flat_mask],
        actual=bundle.ret_test.reshape(-1)[flat_mask],
        groups=groups,
        assets=assets,
        labels=test_label.reshape(-1)[flat_mask],
        cost_bps=args.cost_bps,
        annualization=args.dtml_annualization,
        top_frac=args.top_frac,
    )
    test_metrics.update(rank_metrics)
    meta: dict[str, object] = {
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_mcc": best_val_mcc,
        "best_val_loss": best_val_loss,
        "pos_weight": pos_weight_value,
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "adapter": "panel_binary_classifier" if head_type == "bce" else "panel_student_t",
        "head_type": head_type,
        "selected_threshold": float(selected_threshold),
        "threshold_metric": threshold_metric,
        "threshold_score": float(threshold_score),
        "train_positive_rate": float(train_positive_rate),
        **{f"mask/{k}": v for k, v in feature_mask_meta.items()},
        **{f"mask/{k}": v for k, v in stock_mask_meta.items()},
    }
    if getattr(args, "save_test_predictions", False):
        meta["test_predictions"] = _collect_split_predictions(
            model, head_type, bundle,
            train_eval_loader, val_loader, test_loader,
            device, amp=use_amp,
        )
        # Multi-criterion: also emit test predictions for best-AR and best-LS-AR states.
        if multi_val_select:
            meta["best_ar_epoch"] = best_ar_epoch
            meta["best_ls_ar_epoch"] = best_ls_ar_epoch
            meta["best_val_ar"] = float(best_val_ar) if best_val_ar != -float("inf") else float("nan")
            meta["best_val_ls_ar"] = float(best_val_ls_ar) if best_val_ls_ar != -float("inf") else float("nan")
            for suffix, alt_state in (("bestAR", best_ar_state), ("bestLSAR", best_ls_ar_state)):
                if alt_state is None:
                    continue
                model.load_state_dict(alt_state)
                model.to(device)
                meta[f"test_predictions_{suffix}"] = _collect_split_predictions(
                    model, head_type, bundle,
                    train_eval_loader, val_loader, test_loader,
                    device, amp=use_amp,
                )
            # Restore MCC-best state so downstream inspection sees the primary model.
            if best_state is not None:
                model.load_state_dict(best_state)
                model.to(device)
    return train_metrics, val_metrics, test_metrics, meta


@torch.no_grad()
def _collect_split_predictions(
    model: nn.Module,
    head_type: str,
    bundle: DTMLPanelBundle,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    amp: bool = True,
) -> dict[str, np.ndarray]:
    """Capture per-cell predictions for ALL three splits so downstream analyses
    (consensus median fallback, ambiguity, IC, portfolio metrics) can be done
    without retraining.

    Output keys use split-prefixed names:
      train_prob, train_label, train_mask, train_raw_y (+ train_logit for bce
      or train_mu/sigma/nu for tNLL)
      val_*, test_*
    Plus test_date_indices for reference.
    """
    from contextlib import nullcontext
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp and device.type == "cuda"
        else nullcontext()
    )

    def _collect_one(loader):
        probs, logits, mus, sigmas, nus, labels, raw_ys, masks = [], [], [], [], [], [], [], []
        for xb, yb, rb, mb, _nb in loader:
            xb = xb.to(device, non_blocking=True)
            with autocast_ctx:
                main, _aux_loss, _aux_breakdown = model(xb)
            if head_type == "t_nll":
                mu, sigma, nu = main
                mu_np = mu.float().detach().cpu().numpy()
                sigma_np = sigma.float().detach().cpu().numpy()
                nu_np = nu.float().detach().cpu().numpy()
                prob_np = student_t_prob_positive(mu_np, sigma_np, nu_np)
                mus.append(mu_np)
                sigmas.append(sigma_np)
                nus.append(nu_np)
            elif head_type == "mse_return":
                # Predicted return itself is the ranking score (higher=long).
                pred_np = main.float().detach().cpu().numpy()
                prob_np = pred_np  # store predicted return in prob slot
                logits.append(pred_np.astype(np.float32))  # keep raw pred in logit slot too
            else:
                # Match baseline evaluate_dtml: sigmoid in the autocast dtype
                # (bf16) and then cast to fp32 for the numpy dump.
                prob_np = torch.sigmoid(main).float().detach().cpu().numpy()
                logit_np = main.float().detach().cpu().numpy()
                logits.append(logit_np.astype(np.float32))
            probs.append(prob_np.astype(np.float32))
            labels.append(yb.numpy().astype(np.float32))
            raw_ys.append(rb.numpy().astype(np.float32))
            masks.append(mb.numpy().astype(bool))
        result = {
            "prob": np.concatenate(probs, axis=0),
            "label": np.concatenate(labels, axis=0),
            "raw_y": np.concatenate(raw_ys, axis=0),
            "mask": np.concatenate(masks, axis=0),
        }
        if head_type == "t_nll":
            result["mu"] = np.concatenate(mus, axis=0)
            result["sigma"] = np.concatenate(sigmas, axis=0)
            result["nu"] = np.concatenate(nus, axis=0)
        else:
            result["logit"] = np.concatenate(logits, axis=0)
        return result

    model.eval()
    train_arr = _collect_one(train_loader)
    val_arr = _collect_one(val_loader)
    test_arr = _collect_one(test_loader)

    out: dict[str, np.ndarray] = {"test_date_indices": bundle.date_test.astype(np.int64)}
    for split_name, arr in (("train", train_arr), ("val", val_arr), ("test", test_arr)):
        for k, v in arr.items():
            out[f"{split_name}_{k}"] = v
    return out

