"""按回合隔离训练和验证数据，保存验证似然最优的运动观测器。"""

import hashlib
import json
import math
from pathlib import Path

from .dataset import MotionWindowDataset
from .model import heteroscedastic_motion_loss
from .run_io import new_run, read_config, write_manifest


INIT_MODES = ("from_scratch", "from_airio_backbone", "joint_rl_finetune_planned")


def _epoch(model, loader, device, loss_weights, optimizer=None, max_batches=None):
    import torch

    model.train(optimizer is not None)
    count = stationary_count = covered = 0
    loss_sum = nll_sum = squared_error_sum = stationary_speed_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            pred = model(batch["features"], batch.get("policy_latent"))
            loss, nll = heteroscedastic_motion_loss(pred, batch, **loss_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("运动观测器损失出现非有限数值")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                residual_sq = (pred["vel_body"] - batch["vel_body"]).square()
                stationary = batch["zupt"].reshape(-1).bool()
                size = len(stationary)
                count += size
                loss_sum += float(loss.detach()) * size
                nll_sum += float(nll.detach()) * size
                squared_error_sum += float(residual_sq.sum())
                stationary_count += int(stationary.sum())
                stationary_speed_sum += float(pred["vel_body"][stationary].norm(dim=-1).sum())
                # 三维高斯 95% 椭球对应三个自由度的卡方分位数。
                mahalanobis_sq = (residual_sq * (-pred["logvar_vel"]).exp()).sum(-1)
                covered += int((mahalanobis_sq <= 7.814727903251179).sum())
    return {"loss": loss_sum / count, "nll": nll_sum / count,
            "vel_rmse_mps": math.sqrt(squared_error_sum / count),
            "cov_95_coverage": covered / count, "zupt_windows": stationary_count,
            "zupt_vel_norm": stationary_speed_sum / stationary_count if stationary_count else None,
            "windows": count}


def train_observer(dataset_dir, output_dir, config_path, init_mode=None, smoke=False,
                   device="cuda", airio_checkpoint=None):
    """训练并保存参数、最佳轮验证指标与可核对的训练收据。"""
    config = read_config(config_path)
    options = config["training"]
    init_mode = init_mode or config.get("init_mode", "from_scratch")
    if init_mode == "joint_rl_finetune_planned":
        raise NotImplementedError("联合强化学习微调预留，当前训练入口只支持监督训练")
    if init_mode not in INIT_MODES:
        raise ValueError(f"未知初始化模式 {init_mode}")
    import torch
    from torch.utils.data import DataLoader
    from .model import HeteroscedasticProprioNet

    torch.manual_seed(options["seed"])
    split_args = {key: options[key] for key in ("window_size", "val_fraction", "seed", "use_latent")}
    train = MotionWindowDataset(dataset_dir, split="train", **split_args)
    val = MotionWindowDataset(dataset_dir, split="val", **split_args)
    if len(train) == 0 or len(val) == 0:
        raise ValueError("训练和验证分区均须至少含一个完整窗口")
    sample = train[0]
    model_args = {**config["model"], "input_dim": sample["features"].shape[-1],
                  "latent_dim": sample["policy_latent"].shape[-1] if options["use_latent"] else 0,
                  "airio_encoder": init_mode == "from_airio_backbone"}
    model = HeteroscedasticProprioNet(**model_args)
    transfer = None
    if model_args["airio_encoder"]:
        source = airio_checkpoint or options.get("airio_checkpoint")
        if not source:
            raise ValueError("from_airio_backbone 需要 --airio-checkpoint")
        source = Path(source).expanduser().resolve()
        keys = model.load_airio_backbone(source)
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        transfer = {"checkpoint": str(source), "sha256": digest, "loaded_keys": keys}
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"])
    weights = {key: options[key] for key in ("calibration_weight", "zupt_weight", "slip_weight")}
    train_loader = DataLoader(train, batch_size=options["batch_size"], shuffle=True)
    val_loader = DataLoader(val, batch_size=options["batch_size"])
    epochs = min(3, options["epochs"]) if smoke else options["epochs"]
    if epochs < 1:
        raise ValueError("epochs 必须为正整数")
    out = new_run(output_dir)
    best_nll = math.inf
    history = []
    for epoch in range(1, epochs + 1):
        fit = _epoch(model, train_loader, device, weights, optimizer, 8 if smoke else None)
        score = _epoch(model, val_loader, device, weights)
        history.append({"epoch": epoch, "train": fit, "val": score})
        if score["nll"] < best_nll:
            best_nll = score["nll"]
            metrics = {"best_epoch": epoch, "val_vel_rmse_mps": score["vel_rmse_mps"],
                       "val_nll": score["nll"], "cov_95_coverage": score["cov_95_coverage"],
                       "zupt_vel_norm": score["zupt_vel_norm"], "zupt_windows": score["zupt_windows"]}
            torch.save({"model_state_dict": model.state_dict(), "model_args": model_args,
                        "window_size": options["window_size"], "epoch": epoch, "init_mode": init_mode},
                       out / "best.pt")
    metrics["history"] = history
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    write_manifest(out, config, init_mode=init_mode, airio_transfer=transfer,
                   dataset_dir=str(Path(dataset_dir).resolve()), config_path=str(Path(config_path).resolve()),
                   device=str(device), torch_version=str(torch.__version__), smoke=smoke,
                   train_episode_ids=list(train.episode_ids), val_episode_ids=list(val.episode_ids),
                   train_windows=len(train), val_windows=len(val), best_epoch=metrics["best_epoch"],
                   outputs=["best.pt", "metrics.json"], status="completed")
    return metrics
