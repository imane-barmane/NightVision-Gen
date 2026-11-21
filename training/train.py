from pathlib import Path

import torch
from tqdm.auto import tqdm


def train_one_epoch(diffusion, train_loader, optimizer,
                    device, scaler=None, max_steps=None):

    diffusion.train()
    total_loss = 0.0
    steps = 0

    progress = tqdm(train_loader, desc="Entraînement")

    for low, high in progress:

        if max_steps is not None and steps >= max_steps:
            break

        low = low.to(device, non_blocking=True)
        high = high.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda"),
        ):
            loss = diffusion(high, low)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                diffusion.parameters(), max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                diffusion.parameters(), max_norm=1.0
            )
            optimizer.step()

        total_loss += loss.item()
        steps += 1

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(steps, 1)


def save_checkpoint(path, diffusion, optimizer,
                    epoch, step, loss, scaler=None):

    checkpoint = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": diffusion.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    torch.save(checkpoint, path)


@torch.no_grad()
def validate(diffusion, val_loader, device, seed=42,
             max_batches=10):

    diffusion.eval()

    total_loss = 0.0
    count = 0

    # Préserver l'état aléatoire de l'entraînement
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []

    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)

        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        for low, high in val_loader:

            if max_batches is not None and count >= max_batches:
                break

            low = low.to(device)
            high = high.to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda"),
            ):
                loss = diffusion(high, low)

            if not torch.isfinite(loss):
                raise RuntimeError("Loss de validation non finie")

            total_loss += loss.item()
            count += 1

    if count == 0:
        raise ValueError("Aucun lot de validation")

    return total_loss / count


import time
import random
import numpy as np


def train_model(
    diffusion,
    train_loader,
    val_loader,
    optimizer,
    scaler,
    device,
    checkpoint_dir,
    start_step=0,
    total_steps=2000,
    validation_every=200,
    checkpoint_every=200,
    checkpoint_minutes=50,
):

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    diffusion.train()
    global_step = start_step
    data_iterator = iter(train_loader)
    last_checkpoint_time = time.monotonic()

    history = []

    progress = tqdm(
        total=total_steps,
        initial=start_step,
        desc="Model A"
    )

    while global_step < total_steps:

        try:
            low, high = next(data_iterator)

        except StopIteration:
            data_iterator = iter(train_loader)
            low, high = next(data_iterator)

        low = low.to(device, non_blocking=True)
        high = high.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):
            loss = diffusion(high, low)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Loss non finie à l'étape {global_step + 1}"
            )

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                diffusion.parameters(), 1.0
            )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                diffusion.parameters(), 1.0
            )

            optimizer.step()

        global_step += 1
        train_loss = loss.item()

        progress.update(1)
        progress.set_postfix(train_loss=f"{train_loss:.5f}")

        if global_step % validation_every == 0:

            val_loss = validate(
                diffusion,
                val_loader,
                device,
                seed=42,
                max_batches=None
            )

            history.append({
                "step": global_step,
                "train_loss": train_loss,
                "val_loss": val_loss
            })

            print(
                f"Step {global_step} | "
                f"Train: {train_loss:.6f} | "
                f"Validation: {val_loss:.6f}"
            )

            diffusion.train()

        elapsed_minutes = (
            time.monotonic() - last_checkpoint_time
        ) / 60

        should_save = (
            global_step % checkpoint_every == 0
            or elapsed_minutes >= checkpoint_minutes
            or global_step == total_steps
        )

        if should_save:

            checkpoint_path = (
                checkpoint_dir /
                f"model_A_step_{global_step}.pt"
            )

            checkpoint = {
                "step": global_step,
                "model_state_dict": diffusion.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "loss": train_loss,
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": (
                    lambda state: (
                        state[0],
                        torch.from_numpy(state[1].copy()),
                        state[2],
                        state[3],
                        state[4],
                    )
                )(np.random.get_state()),
                "python_rng_state": random.getstate(),
            }

            if device.type == "cuda":
                checkpoint["cuda_rng_state"] = (
                    torch.cuda.get_rng_state_all()
                )

            safe_save_checkpoint(checkpoint, checkpoint_path)

            print(f"Checkpoint : {checkpoint_path.name}")
            last_checkpoint_time = time.monotonic()

    progress.close()

    return history



def safe_save_checkpoint(checkpoint, path):
    """Sauvegarde avec fichier temporaire."""
    from pathlib import Path
    import os
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)
