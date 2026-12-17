"""Entraînement v2 du modèle A : accumulation de gradients, compteurs séparés, checkpoints
atomiques vérifiés, reprise, meilleur modèle selon un critère de restauration (pas la MSE du bruit).
Limite documentée : la reprise n'est PAS strictement identique à une exécution continue
(DataLoader recréé avec une graine dérivée du nombre de reprises)."""
import os, re, csv, json, time, random, shutil
from pathlib import Path
import numpy as np
import torch

REQUIRED = ["step", "model_state_dict", "ema_state_dict", "optimizer_state_dict", "scaler_state_dict",
            "torch_rng_state", "numpy_rng_state", "python_rng_state", "config", "history",
            "counters", "splits", "meta"]


def build(cfg, device="cuda:0"):
    """Construit modèle, EMA, optimiseur, scaler. Même graine => mêmes poids initiaux."""
    from models.unet import UNet
    from models.diffusion import GaussianDiffusion
    from training.ema import EMA
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    unet = UNet(in_channels=6, out_channels=3, base_ch=cfg["base_ch"], ch_mults=(1, 2, 4, 4),
                num_res_blocks=2, attn_resolutions=(cfg["patch"] // 8,), image_size=cfg["patch"], dropout=0.0)
    diff = GaussianDiffusion(unet, timesteps=cfg["timesteps"], schedule=cfg["schedule"], clip_x0=True).to(device)
    opt = torch.optim.AdamW(diff.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    ema = EMA(diff, decay=cfg["ema_decay"])
    return diff, ema, opt, scaler


def _np_state():
    s = np.random.get_state()
    return (s[0], torch.from_numpy(s[1].astype(np.int64)), s[2], s[3], s[4])


def restore_rng(ck):
    random.setstate(ck["python_rng_state"])
    s = ck["numpy_rng_state"]
    np.random.set_state((s[0], s[1].cpu().numpy().astype(np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(ck["torch_rng_state"].cpu())
    if torch.cuda.is_available() and ck.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu(), 0)   # ByteTensor CPU


def save_verified(ckpt, path, required=REQUIRED, min_bytes=1_000_000):
    """Écriture atomique : tmp -> contrôle taille -> relecture weights_only -> contrôle étape/clés -> replace."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp)
    size = tmp.stat().st_size
    if size < min_bytes:
        tmp.unlink(); raise RuntimeError(f"checkpoint trop petit ({size} o)")
    chk = torch.load(tmp, map_location="cpu", weights_only=True)
    missing = [k for k in required if k not in chk]
    if missing or chk["step"] != ckpt["step"]:
        tmp.unlink(); raise RuntimeError(f"checkpoint invalide : manquants={missing}")
    del chk
    os.replace(tmp, path)
    return size


def _mirror(src, mirror_dir):
    if mirror_dir is None: return
    mirror_dir = Path(mirror_dir); mirror_dir.mkdir(parents=True, exist_ok=True)
    dst = mirror_dir / Path(src).name; tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    if tmp.stat().st_size != Path(src).stat().st_size:
        tmp.unlink(); raise RuntimeError("copie miroir incomplète")
    os.replace(tmp, dst)


def list_checkpoints(ckdir, tag):
    out = []
    for p in Path(ckdir).glob(f"{tag}_step_*.pt"):
        m = re.fullmatch(rf"{tag}_step_(\d+)\.pt", p.name)
        if m: out.append((int(m.group(1)), p))
    return sorted(out)


def load_checkpoint(path, diffusion, ema, opt, scaler):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    diffusion.load_state_dict(ck["model_state_dict"])
    ema.load_state_dict(ck["ema_state_dict"]); ema.decay = ck.get("ema_decay", ema.decay)
    ema.ema_model.eval()
    for p in ema.ema_model.parameters(): p.requires_grad_(False)
    opt.load_state_dict(ck["optimizer_state_dict"])
    scaler.load_state_dict(ck["scaler_state_dict"])
    restore_rng(ck)
    return ck


def _prune(ckdir, tag, keep_last, protect):
    cks = list_checkpoints(ckdir, tag)
    keep = {p for _, p in cks[-keep_last:]} | {p for s, p in cks if s in set(protect)}
    for _, p in cks:
        if p not in keep: p.unlink()


def _append_csv(path, row):
    new = not Path(path).exists() or Path(path).stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)


def _write_history(path, history):
    if not history: return
    keys = list(dict.fromkeys(k for r in history for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(history)


def train(diffusion, ema, opt, scaler, make_train_loader, eval_fn, out_dir, cfg, splits_id,
          total_updates, accum, phys_bs, eval_every=500, ckpt_every=500, protect=(), keep_last=3,
          criterion="psnr", tag="A", mirror_dir=None, ckpt_minutes=20, max_minutes=None,
          resume=True, device="cuda:0", log=print):
    out = Path(out_dir); ckdir = out / "checkpoints"; ckdir.mkdir(parents=True, exist_ok=True)
    hist_csv, gpu_csv = out / "training_history.csv", out / "gpu_usage.csv"
    dev = torch.device(device)
    step, history, best = 0, [], None
    counters = {"micro_batches": 0, "skipped_amp": 0, "patches_seen": 0, "gpu_seconds": 0.0, "resumes": 0}

    if resume:
        for s_, p_ in reversed(list_checkpoints(ckdir, tag)):
            try:
                ck = load_checkpoint(p_, diffusion, ema, opt, scaler)
                step, history, counters = ck["step"], ck["history"], ck["counters"]
                best = ck["meta"].get("best"); counters["resumes"] += 1
                _write_history(hist_csv, history)       # historique cohérent avec le checkpoint repris
                log(f"Reprise depuis {p_.name} (étape {step}, reprise n°{counters['resumes']})")
                break
            except Exception as e:
                log(f"Checkpoint {p_.name} illisible ({type(e).__name__}) -> essai du précédent")

    loader = make_train_loader(cfg["seed"] + 7919 * counters["resumes"]); it = iter(loader)
    diffusion.train()
    t_start = t_ckpt = time.monotonic()
    run_loss, run_n, win_gpu, win_n, status = 0.0, 0, 0.0, 0, "finished"

    def make_ckpt():
        return {"step": step, "model_state_dict": diffusion.state_dict(), "ema_state_dict": ema.state_dict(),
                "ema_decay": ema.decay, "optimizer_state_dict": opt.state_dict(),
                "scaler_state_dict": scaler.state_dict(), "scheduler_state_dict": None,
                "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": _np_state(),
                "python_rng_state": random.getstate(),
                "cuda_rng_state": torch.cuda.get_rng_state(0) if torch.cuda.is_available() else None,
                "config": cfg, "history": history, "counters": counters, "splits": splits_id,
                "meta": {"tag": tag, "best": best, "torch": str(torch.__version__),
                         "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "dataloader_resume": "non identique : générateur recréé à chaque reprise"}}

    def save_all():
        nonlocal t_ckpt
        path = ckdir / f"{tag}_step_{step}.pt"
        size = save_verified(make_ckpt(), path)
        _mirror(path, mirror_dir); _prune(ckdir, tag, keep_last, protect)
        t_ckpt = time.monotonic()
        return path, size

    while step < total_updates:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True); tot = 0.0
        for _ in range(accum):
            try: low, high = next(it)
            except StopIteration:
                it = iter(loader); low, high = next(it)
            low, high = low.to(dev, non_blocking=True), high.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = diffusion(high, low) / accum
            if not torch.isfinite(loss): raise RuntimeError(f"loss non finie à l'étape {step + 1}")
            scaler.scale(loss).backward(); tot += loss.item()
            counters["micro_batches"] += 1; counters["patches_seen"] += phys_bs
        old = scaler.get_scale()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if scaler.get_scale() < old: counters["skipped_amp"] += 1       # pas ignoré par AMP
        else: ema.update(diffusion)
        step += 1
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        counters["gpu_seconds"] += dt; win_gpu += dt; win_n += 1
        run_loss += tot; run_n += 1

        force = False
        if step % eval_every == 0 or step == total_updates:
            m = eval_fn(diffusion, ema, step)
            row = {"step": step, "train_loss": round(run_loss / run_n, 6),
                   "optimizer_updates": step - counters["skipped_amp"], "skipped_amp": counters["skipped_amp"],
                   "micro_batches": counters["micro_batches"], "patches_seen": counters["patches_seen"],
                   "gpu_seconds": round(counters["gpu_seconds"], 1)}
            row.update(m); history.append(row); _append_csv(hist_csv, row)
            _append_csv(gpu_csv, {"step": step, "gpu_seconds": round(counters["gpu_seconds"], 1),
                                  "sec_per_update_window": round(win_gpu / max(win_n, 1), 4),
                                  "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3)})
            log(" | ".join(f"{k} {v}" for k, v in row.items() if k in ("step", "train_loss", "val_loss", "psnr", "ssim", "gpu_seconds")))
            improved = criterion in m and (best is None or m[criterion] > best["value"])
            if improved: best = {"step": step, "value": float(m[criterion]), "criterion": criterion}
            run_loss, run_n, win_gpu, win_n = 0.0, 0, 0.0, 0
            diffusion.train(); force = True
        else: improved = False

        elapsed_min = (time.monotonic() - t_start) / 60
        stop = max_minutes is not None and elapsed_min >= max_minutes
        if force or step % ckpt_every == 0 or step == total_updates or stop \
                or (time.monotonic() - t_ckpt) / 60 >= ckpt_minutes:
            path, size = save_all()
            log(f"  checkpoint {path.name} ({size / 1e6:.0f} Mo, vérifié)")
            if improved:
                bp = ckdir / f"{tag}_best_ema.pt"
                save_verified({"step": step, "ema_state_dict": ema.state_dict(), "config": cfg,
                               "splits": splits_id, "metrics": m, "best": best, "history": [], "counters": {},
                               "model_state_dict": None, "optimizer_state_dict": None, "scaler_state_dict": None,
                               "torch_rng_state": None, "numpy_rng_state": None, "python_rng_state": None,
                               "meta": {"kind": "inference_only"}}, bp,
                              required=["step", "ema_state_dict", "config", "metrics"])
                _mirror(bp, mirror_dir)
                (out / "best_checkpoint.json").write_text(json.dumps(
                    {**best, "checkpoint": bp.name, "metrics": m, "config": cfg, "splits": splits_id}, indent=2))
                log(f"  nouveau meilleur ({criterion} = {best['value']:.4f}) à l'étape {step}")
        if stop:
            status = "max_minutes"; log("Arrêt propre : durée maximale de session atteinte"); break
    return {"status": status, "step": step, "counters": counters, "best": best}
