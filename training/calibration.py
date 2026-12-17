"""Essais de faisabilité GPU pour la calibration du modèle A (v2)."""
import gc, time
import numpy as np, torch


def run_trial(exp_id, patch, phys_bs, eff_bs, lr, base_ch, n_updates, loaders_fn, metrics,
              n_warmup=5, seed=42, ema_decay=0.995, n_quick=16, quick_steps=10, dev="cuda:0"):
    from models.unet import UNet
    from models.diffusion import GaussianDiffusion
    from models.ddim import ddim_sample
    from training.ema import EMA
    from training.train import validate
    from data.dataset import FixedPatchValidationDataset

    accum = eff_bs // phys_bs
    assert accum * phys_bs == eff_bs
    row = {"exp_id": exp_id, "native_resolution": "600x400", "patch_size": patch,
           "phys_batch": phys_bs, "eff_batch": eff_bs, "accum": accum, "lr": lr, "base_ch": base_ch,
           "updates": n_updates, "amp": True, "ema": ema_decay, "status": "ok", "comment": ""}
    dev = torch.device(dev)
    train_loader = val_loader = diffusion = ema = opt = scaler = None
    try:
        torch.manual_seed(seed); np.random.seed(seed)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        unet = UNet(in_channels=6, out_channels=3, base_ch=base_ch, ch_mults=(1, 2, 4, 4),
                    num_res_blocks=2, attn_resolutions=(patch // 8,), image_size=patch, dropout=0.0)
        diffusion = GaussianDiffusion(unet, timesteps=1000, schedule="linear", clip_x0=True).to(dev)
        row["params"] = sum(p.numel() for p in unet.parameters())
        opt = torch.optim.AdamW(diffusion.parameters(), lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        ema = EMA(diffusion, decay=ema_decay)
        train_loader, val_loader = loaders_fn(patch, phys_bs)
        it = iter(train_loader)

        diffusion.train()
        n_micro = n_skipped = 0
        times, losses = [], []
        for u in range(n_updates):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(accum):
                try: low, high = next(it)
                except StopIteration:
                    it = iter(train_loader); low, high = next(it)
                low, high = low.to(dev, non_blocking=True), high.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = diffusion(high, low) / accum
                if not torch.isfinite(loss): raise RuntimeError("loss non finie")
                scaler.scale(loss).backward(); tot += loss.item(); n_micro += 1
            scale0 = scaler.get_scale()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if scaler.get_scale() < scale0: n_skipped += 1      # pas ignoré par AMP (gradient non fini)
            else: ema.update(diffusion)
            torch.cuda.synchronize()
            if u >= n_warmup: times.append(time.perf_counter() - t0)
            losses.append(tot)
        row["micro_batches"] = n_micro
        row["optimizer_updates"] = n_updates - n_skipped
        row["skipped_amp"] = n_skipped
        row["patches_seen"] = n_micro * phys_bs
        row["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        row["sec_per_update"] = round(float(np.mean(times)), 4)
        row["train_loss_last10"] = round(float(np.mean(losses[-10:])), 5)
        row["est_hours_50k"] = round(row["sec_per_update"] * 50000 / 3600, 2)

        # validation courte : MSE du bruit (102 patches fixes), puis PSNR/SSIM sur n_quick patches
        row["val_loss"] = round(float(validate(diffusion, val_loader, dev, seed=42, max_batches=None)), 5)
        diffusion.eval(); vds = FixedPatchValidationDataset(loaders_fn.splits["validation"], patch)
        ps, ss = [], []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(n_quick):
                low, high = vds[i]
                g = torch.Generator(device=dev).manual_seed(42 + i)
                out = ddim_sample(diffusion, low[None].to(dev), steps=quick_steps, eta=0.0, generator=g)
                ref, pred = metrics.to_unit(high), metrics.to_unit(out[0])
                ps.append(metrics.psnr(ref, pred)); ss.append(metrics.ssim(ref, pred))
        row["psnr"], row["ssim"] = round(float(np.mean(ps)), 3), round(float(np.mean(ss)), 4)
        row["quick_eval_s"] = round(time.perf_counter() - t0, 1)
        row["comment"] = f"PSNR/SSIM : DDIM {quick_steps} pas sur {n_quick} patches, modèle quasi non entraîné (non interprétable)"
    except torch.cuda.OutOfMemoryError as e:
        row["status"] = "OOM"; row["comment"] = "CUDA out of memory : " + str(e).split("\n")[0][:160]
    except Exception as e:
        row["status"] = "ERREUR"; row["comment"] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        del train_loader, val_loader, diffusion, ema, opt, scaler
        gc.collect(); torch.cuda.empty_cache()
    return row
