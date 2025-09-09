# training.py
import os
import math
import time
import argparse
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.StudentTeacherModel import TeacherAgePredictor, StudentAgePredictor


# =========================
# Losses & Metrics
# =========================
def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Per-sample NLL of y under N(mu, var). Shapes: y, mu, logvar -> [B]
    """
    return 0.5 * (logvar + (y - mu) ** 2 / (logvar.exp() + 1e-8))

def kl_student_to_teacher(mu_s, logvar_s, mu_t, logvar_t) -> torch.Tensor:
    """
    KL( N_s || stopgrad(N_t) ) per-sample, grads only to student.
    """
    mu_t = mu_t.detach()
    logvar_t = logvar_t.detach()
    var_s = logvar_s.exp()
    var_t = logvar_t.exp()
    return 0.5 * ((logvar_t - logvar_s) + (var_s + (mu_s - mu_t) ** 2) / (var_t + 1e-8) - 1.0)

import torch.nn as nn

def huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """
    pred, target: [B] in RAW YEARS
    delta: Huber transition point (1.0 is a good default)
    """
    return nn.SmoothL1Loss(beta=delta, reduction="mean")(pred, target)


@torch.no_grad()
def batch_metrics(y, mu, logvar, mean_age=56.65, std_age=13.23) -> Dict[str, float]:
    """
    y, mu, logvar are all in NORMALIZED space (z-scores).
    Returns metrics in YEARS (for MAE/RMSE) and raw-space NLL.
    """
    # --- errors in z-space ---
    err_z  = (mu - y).abs()                     # [B]
    mse_z  = (mu - y).pow(2)                    # [B]
    rmse_z = torch.sqrt(mse_z.mean())           # scalar

    # --- scale to years (no + mean!) ---
    mae_years  = (err_z.mean() * std_age).item()
    rmse_years = (rmse_z * std_age).item()

    # --- NLL ---
    # z-space Gaussian NLL per sample:
    nll_z = 0.5 * (logvar + (y - mu)**2 / (logvar.exp() + 1e-8))
    # change-of-variables: y_raw = mu*std + mean  => NLL_raw = NLL_z + log(std_age)
    nll_years = (nll_z + math.log(std_age)).mean().item()

    return {"mae": mae_years, "rmse": rmse_years, "nll": nll_years}



# =========================
# Train / Eval helpers
# =========================
@dataclass
class TrainCfg:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    mixed_precision: bool = True
    log_every: int = 100
    ckpt_dir: str = "./checkpoints"
    ckpt_name: str = "student_best.pt"  # or teacher_best.pt depending on loop

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


# =========================
# Teacher training (NLL)
# =========================
def train_teacher(
    teacher: TeacherAgePredictor,
    train_loader,
    val_loader=None,
    cfg: TrainCfg = TrainCfg(),
    device: Optional[torch.device] = None,
    save_best: bool = True,
) -> Dict[str, float]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher.to(device)
    teacher.train()

    opt = torch.optim.AdamW(teacher.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.mixed_precision)

    best_val = float("inf")
    _ensure_dir(cfg.ckpt_dir)
    start = time.time()

    for ep in range(1, cfg.epochs + 1):
        running = {"loss": 0.0}
        
        for step, batch in enumerate(tqdm(train_loader, total=100, desc=f"Epoch {ep}"), 1):
            if step > 100:
                break
            batch = _to_device(batch, device)
            ecg: torch.Tensor = batch["ecg"]          # [B, 5000, 12]
            age: torch.Tensor = batch["age"].squeeze(-1)  # [B]

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.mixed_precision):
                mu_t, logvar_t, _ = teacher(ecg, age)
                loss = huber_loss(mu_t, age, delta=1.0)       # Huber on RAW years

            scaler.scale(loss).backward()
            if cfg.grad_clip is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()

            running["loss"] += loss.item()

            if step % cfg.log_every == 0:
                print(f"[Teacher][Epoch {ep}] step {step} loss {running['loss']/cfg.log_every:.4f}")
                running["loss"] = 0.0

        # ---- validation ----
        if val_loader is not None:
            teacher.eval()
            val_nll = 0.0
            val_mae = 0.0
            val_rmse = 0.0
            n = 0

            sum_y = 0.0
            sum_mu = 0.0
            sum_y2 = 0.0
            sum_mu2 = 0.0
            sum_y_mu = 0.0
            sse = 0.0

            MAX_VAL_STEPS = 100
            with torch.no_grad():
                for step, batch in enumerate(tqdm(val_loader, total=MAX_VAL_STEPS, desc=f"[VAL] Epoch {ep}"), 1):
                    if step > MAX_VAL_STEPS:
                        break
                    batch = _to_device(batch, device)
                    ecg = batch["ecg"]
                    age = batch["age"].squeeze(-1)
                    mu_t, logvar_t, _ = teacher(ecg, age)
                    m = batch_metrics(age, mu_t, logvar_t)
                    bs = age.size(0)
                    val_nll += m["nll"] * bs
                    val_mae += m["mae"] * bs
                    val_rmse += (m["rmse"] ** 2) * bs  # we'll sqrt later
                    n += bs

                    y = age.double()
                    mu = mu_t.double()
                    sum_y     += y.sum().item()
                    sum_mu    += mu.sum().item()
                    sum_y2    += (y * y).sum().item()
                    sum_mu2   += (mu * mu).sum().item()
                    sum_y_mu  += (y * mu).sum().item()
                    sse       += ((mu - y) ** 2).sum().item()

            denom = max(1, n)
            val_nll /= max(1, n)
            val_mae /= max(1, n)
            val_rmse = math.sqrt(val_rmse / max(1, n))

            # --- Pearson r ---
            # r = (sum(y*mu) - sum(y)sum(mu)/N) / sqrt( (sum(y^2)-sum(y)^2/N) * (sum(mu^2)-sum(mu)^2/N) )
            num = (sum_y_mu - (sum_y * sum_mu) / denom)
            den_left  = (sum_y2  - (sum_y  * sum_y ) / denom)
            den_right = (sum_mu2 - (sum_mu * sum_mu) / denom)
            denom_r = math.sqrt(max(den_left, 1e-12) * max(den_right, 1e-12))
            pearson_r = num / denom_r if denom_r > 0 else float("nan")

            # --- R^2 ---
            # SST = sum((y - mean_y)^2) = sum(y^2) - sum(y)^2/N
            sst = den_left
            r2 = 1.0 - (sse / max(sst, 1e-12))

            print(f"[Teacher][Epoch {ep}] VAL nll {val_nll:.4f} | mae {val_mae:.3f} | rmse {val_rmse:.3f} | r {pearson_r:.3f} | R2 {r2:.3f}")
            if save_best and val_nll < best_val:
                best_val = val_nll
                path = os.path.join(cfg.ckpt_dir, "teacher_best.pt")
                torch.save({"model": teacher.state_dict()}, path)
                print(f"Saved best teacher to {path}")
            teacher.train()

    dur = time.time() - start
    print(f"[Teacher] Done in {dur/60:.1f} min")
    return {"best_val_nll": best_val}


# =========================
# Student distillation
# =========================
@dataclass
class KDWeights:
    sup: float = 1.0      # student supervised NLL (if labels present)
    kd: float = 1.0       # KL(student || teacher)
    feat: float = 0.1     # MSE(student_fused, teacher_pooled)

def distill_student(
    teacher: TeacherAgePredictor,
    student: StudentAgePredictor,
    train_loader,
    val_loader=None,
    cfg: TrainCfg = TrainCfg(ckpt_name="student_best.pt"),
    kd_w: KDWeights = KDWeights(),
    device: Optional[torch.device] = None,
    save_best: bool = True,
) -> Dict[str, float]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.to(device).train()
    opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.mixed_precision)

    best_val = float("inf")
    _ensure_dir(cfg.ckpt_dir)
    start = time.time()

    for ep in range(1, cfg.epochs + 1):
        running = {"loss": 0.0, "kd": 0.0, "sup": 0.0, "feat": 0.0}
        for step, batch in enumerate(tqdm(train_loader, total=100, desc=f"Epoch {ep}"), 1):
            if step > 100:
                break
            batch = _to_device(batch, device)
            ecg: torch.Tensor = batch["ecg"]               # [B,5000,12]
            age: Optional[torch.Tensor] = batch.get("age", None)
            if age is not None:
                age = age.squeeze(-1)                      # [B]

            # Teacher forward (no grads)
            with torch.no_grad():
                # Teacher needs an age to produce mu/logvar. If your distill pool is unlabeled,
                # pass a placeholder (teacher won't be updated anyway). If you truly have no ages,
                # consider distilling only on labeled data OR remove supervised term here.
                a_for_teacher = age if age is not None else torch.zeros(ecg.size(0), device=device)
                mu_t, logvar_t, feats_t = teacher(ecg, a_for_teacher.unsqueeze(-1))

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.mixed_precision):
                mu_s, logvar_s, feats_s = student(ecg)

                loss_kd = kl_student_to_teacher(mu_s, logvar_s, mu_t, logvar_t).mean()
                loss = kd_w.kd * loss_kd
                running["kd"] += loss_kd.item()

                # Optional supervised term (if labels exist)
                if age is not None and kd_w.sup > 0.0:
                    #loss_sup = gaussian_nll(age, mu_s, logvar_s).mean()
                    loss_sup = huber_loss(mu_s, age, delta=1.0)
                    loss = loss + kd_w.sup * loss_sup
                    running["sup"] += loss_sup.item()

                # Optional feature matching: student fused vs teacher pooled (both [B,D])
                if kd_w.feat > 0.0 and ("fused" in feats_s) and ("pooled" in feats_t):
                    loss_feat = F.mse_loss(feats_s["fused"], feats_t["pooled"].detach())
                    loss = loss + kd_w.feat * loss_feat
                    running["feat"] += loss_feat.item()

            scaler.scale(loss).backward()
            if cfg.grad_clip is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()

            running["loss"] += loss.item()

            if step % cfg.log_every == 0:
                denom = float(cfg.log_every)
                print(
                    f"[Student][Epoch {ep}] step {step} "
                    f"loss {running['loss']/denom:.4f} | "
                    f"kd {running['kd']/denom:.4f} | "
                    f"sup {running['sup']/denom:.4f} | "
                    f"feat {running['feat']/denom:.4f}"
                )
                running = {"loss": 0.0, "kd": 0.0, "sup": 0.0, "feat": 0.0}

        # ---- validation ----
        if val_loader is not None:
            student.eval()
            val_nll = 0.0
            val_mae = 0.0
            val_rmse = 0.0
            n = 0
            
            sum_y = 0.0
            sum_mu = 0.0
            sum_y2 = 0.0
            sum_mu2 = 0.0
            sum_y_mu = 0.0
            sse = 0.0

            MAX_VAL_STEPS = 100
            with torch.no_grad():
                for step, batch in enumerate(tqdm(val_loader, total=MAX_VAL_STEPS, desc=f"[VAL] Epoch {ep}"), 1):
                    if step > MAX_VAL_STEPS:
                        break
                    batch = _to_device(batch, device)
                    ecg = batch["ecg"]
                    age = batch["age"].squeeze(-1)
                    mu_s, logvar_s, _ = student(ecg)
                    m = batch_metrics(age, mu_s, logvar_s)
                    bs = age.size(0)
                    val_nll += m["nll"] * bs
                    val_mae += m["mae"] * bs
                    val_rmse += (m["rmse"] ** 2) * bs
                    n += bs

                    y = age.double()
                    mu = mu_s.double()
                    sum_y     += y.sum().item()
                    sum_mu    += mu.sum().item()
                    sum_y2    += (y * y).sum().item()
                    sum_mu2   += (mu * mu).sum().item()
                    sum_y_mu  += (y * mu).sum().item()
                    sse       += ((mu - y) ** 2).sum().item()

            denom = max(1, n)        
            val_nll /= max(1, n)
            val_mae /= max(1, n)
            val_rmse = math.sqrt(val_rmse / max(1, n))

            # Pearson r
            num = (sum_y_mu - (sum_y * sum_mu) / denom)
            den_left  = (sum_y2  - (sum_y  * sum_y ) / denom)
            den_right = (sum_mu2 - (sum_mu * sum_mu) / denom)
            denom_r = math.sqrt(max(den_left, 1e-12) * max(den_right, 1e-12))
            pearson_r = num / denom_r if denom_r > 0 else float("nan")

            # R^2
            sst = max(den_left, 1e-12)
            r2 = 1.0 - (sse / sst)

            print(f"[Student][Epoch {ep}] VAL nll {val_nll:.4f} | mae {val_mae:.3f} | rmse {val_rmse:.3f} | r {pearson_r:.3f} | R2 {r2:.3f}")
            if save_best and val_nll < best_val:
                best_val = val_nll
                path = os.path.join(cfg.ckpt_dir, cfg.ckpt_name)
                torch.save({"model": student.state_dict()}, path)
                print(f"Saved best student to {path}")
            student.train()

    dur = time.time() - start
    print(f"[Student] Done in {dur/60:.1f} min")
    return {"best_val_nll": best_val}

'''
# =========================
# Minimal CLI (optional)
# =========================
def get_argparser():
    ap = argparse.ArgumentParser(description="Teacher-Student ECG age training")
    ap.add_argument("--mode", choices=["teacher", "student"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-dir", type=str, default="./checkpoints")
    ap.add_argument("--resume", type=str, default="")
    # KD weights
    ap.add_argument("--lambda-sup", type=float, default=1.0)
    ap.add_argument("--lambda-kd", type=float, default=1.0)
    ap.add_argument("--lambda-feat", type=float, default=0.1)
    return ap

def main():
    """
    Plug your own dataloaders here. They must yield dicts with:
      "ecg": [B,5000,12], "age": [B,1]
    Example:
        train_loader, val_loader = build_your_loaders(...)
    """
    args = get_argparser().parse_args()

    # --- you: replace this with your real loaders ---
    raise SystemExit("Attach your train/val DataLoaders here and call train_teacher(...) or distill_student(...)")

    # Example skeleton:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # cfg = TrainCfg(
    #     epochs=args.epochs, lr=args.lr, weight_decay=args.wd,
    #     mixed_precision=not args.no_amp, log_every=args.log_every,
    #     ckpt_dir=args.ckpt_dir
    # )
    #
    # if args.mode == "teacher":
    #     teacher = TeacherAgePredictor()
    #     # teacher.set_age_stats(mean, std)  # optional
    #     train_teacher(teacher, train_loader, val_loader, cfg=cfg)
    # elif args.mode == "student":
    #     # load frozen teacher
    #     teacher = TeacherAgePredictor()
    #     ckpt_t = torch.load(os.path.join(args.ckpt_dir, "teacher_best.pt"), map_location="cpu")
    #     teacher.load_state_dict(ckpt_t["model"])
    #     for p in teacher.parameters(): p.requires_grad_(False)
    #
    #     student = StudentAgePredictor()
    #     kd_w = KDWeights(sup=args.lambda_sup, kd=args.lambda_kd, feat=args.lambda_feat)
    #     distill_student(teacher, student, train_loader, val_loader, cfg=cfg, kd_w=kd_w)

if __name__ == "__main__":
    main()

'''
