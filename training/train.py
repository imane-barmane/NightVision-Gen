import csv
import os
from pathlib import Path

import torch
from tqdm.auto import tqdm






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
    ema=None,
):

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    diffusion.train()
    global_step = start_step
    data_iterator = iter(train_loader)
    last_checkpoint_time = time.monotonic()

    history = []

    # Calcul de la loss moyenne entre deux validations
    train_loss_sum = 0.0
    train_loss_count = 0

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
            old_scale = scaler.get_scale()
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

        if ema is not None:
            # Ne pas mettre à jour EMA si AMP a ignoré
            # l'étape à cause d'un gradient non fini.
            optimizer_was_updated = (
                not scaler.is_enabled()
                or scaler.get_scale() >= old_scale
            )

            if optimizer_was_updated:
                ema.update(diffusion)

        global_step += 1
        train_loss = loss.item()

        train_loss_sum += train_loss
        train_loss_count += 1

        progress.update(1)
        progress.set_postfix(train_loss=f"{train_loss:.5f}")

        if global_step % validation_every == 0:

            mean_train_loss = (
                train_loss_sum / train_loss_count
            )

            val_loss = validate(
                diffusion,
                val_loader,
                device,
                seed=42,
                max_batches=None
            )

            history.append({
                "step": global_step,
                "train_loss": mean_train_loss,
                "val_loss": val_loss
            })

            # Enregistrer immédiatement les métriques sur disque

            history_path = checkpoint_dir / "training_history.csv"
            file_exists = history_path.exists()
            needs_header = (
                not file_exists or history_path.stat().st_size == 0
            )

            with history_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["step", "train_loss", "val_loss"]
                )

                if needs_header:
                    writer.writeheader()

                writer.writerow(history[-1])

            print(
                f"Step {global_step} | "
                f"Train: {mean_train_loss:.6f} | "
                f"Validation: {val_loss:.6f}"
            )

            diffusion.train()

            # Réinitialisation pour la période suivante
            train_loss_sum = 0.0
            train_loss_count = 0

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
                "ema_state_dict": (
                    ema.state_dict() if ema is not None else None
                ),
                "ema_decay": (
                    ema.decay if ema is not None else None
                ),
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

            # Sélection automatique du meilleur checkpoint.
            # Le critère reste la MSE de validation du bruit.
            if global_step % validation_every == 0:
                import json
                import shutil

                metadata_path = checkpoint_dir / "best_checkpoint.json"
                best_path = checkpoint_dir / "model_A_best_auto.pt"

                best_loss = float("inf")

                if metadata_path.exists():
                    with metadata_path.open("r", encoding="utf-8") as f:
                        previous_best = json.load(f)
                    best_loss = float(previous_best["val_loss"])

                if float(val_loss) < best_loss:
                    # Copier le checkpoint complet dans un fichier
                    # temporaire puis effectuer un remplacement atomique.
                    temporary_best = checkpoint_dir / "model_A_best_auto.tmp"
                    shutil.copy2(checkpoint_path, temporary_best)
                    os.replace(temporary_best, best_path)

                    best_info = {
                        "step": global_step,
                        "val_loss": float(val_loss),
                        "criterion": "minimum_validation_noise_mse",
                        "checkpoint": "model_A_best_auto.pt"
                    }

                    temporary_json = checkpoint_dir / "best_checkpoint.tmp"
                    with temporary_json.open("w", encoding="utf-8") as f:
                        json.dump(best_info, f, indent=4)

                    os.replace(temporary_json, metadata_path)

                    print(
                        f"Nouveau meilleur checkpoint : {global_step} "
                        f"| Validation MSE : {val_loss:.6f}"
                    )

            # Conserver les trois checkpoints ordinaires récents.
            # Le fichier model_A_best_auto.pt est indépendant
            # et n'est pas concerné par ce nettoyage.
            cleanup_checkpoints(
                checkpoint_dir,
                keep_last=3,
                dry_run=False
            )

            print(f"Checkpoint : {checkpoint_path.name}")
            last_checkpoint_time = time.monotonic()

    progress.close()

    return history



def safe_save_checkpoint(checkpoint, path):
    """Sauvegarde avec fichier temporaire."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def restore_ema(ema, checkpoint):
    """Restaure les poids EMA d'un checkpoint."""

    ema_state = checkpoint.get("ema_state_dict")

    if ema_state is None:
        # Compatibilité avec les anciens checkpoints.
        # L'EMA démarre avec les poids actuels du modèle.
        ema.ema_model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        print(
            "Ancien checkpoint sans EMA : "
            "initialisation à partir du modèle."
        )
    else:
        ema.load_state_dict(ema_state)

        saved_decay = checkpoint.get("ema_decay")
        if saved_decay is not None:
            ema.decay = saved_decay

        print("Poids EMA restaurés.")

    ema.ema_model.eval()

    for param in ema.ema_model.parameters():
        param.requires_grad_(False)


def load_training_checkpoint(
    checkpoint_path,
    diffusion,
    optimizer,
    scaler,
    ema=None,
    device="cpu",
):
    """Restaure les états d'entraînement depuis un checkpoint fiable."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    diffusion.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    if ema is not None:
        restore_ema(ema, checkpoint)

    start_step = checkpoint["step"]

    # Restaurer les états aléatoires après le chargement
    # des modèles et de l'optimiseur.
    restore_rng_states(checkpoint)

    print(f"Checkpoint chargé : étape {start_step}")

    return start_step, checkpoint




def restore_cuda_rng_compatible(states):
    """Restaure les états CUDA sous forme de ByteTensors CPU."""
    if states is None or not torch.cuda.is_available():
        return

    if isinstance(states, torch.Tensor):
        states = [states]

    converted_states = []

    for state in states:
        if isinstance(state, torch.Tensor):
            state = state.detach().to(
                device="cpu",
                dtype=torch.uint8
            )
        else:
            state = torch.as_tensor(
                state,
                dtype=torch.uint8,
                device="cpu"
            )

        converted_states.append(state.contiguous())

    torch.cuda.set_rng_state_all(converted_states)

def restore_rng_states(checkpoint):
    """Restaure les états aléatoires sauvegardés."""


    # Python
    if "python_rng_state" in checkpoint:
        random.setstate(
            checkpoint["python_rng_state"]
        )

    # NumPy
    if "numpy_rng_state" in checkpoint:
        state = checkpoint["numpy_rng_state"]

        # Les checkpoints récents stockent
        # le tableau NumPy sous forme de tenseur.
        if isinstance(state[1], torch.Tensor):
            state = (
                state[0],
                state[1].cpu().numpy(),
                state[2],
                state[3],
                state[4],
            )

        np.random.set_state(state)

    # PyTorch CPU
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

    # PyTorch CUDA
    if (
        torch.cuda.is_available()
        and "cuda_rng_state" in checkpoint
    ):
        saved_states = checkpoint["cuda_rng_state"]

        if len(saved_states) == torch.cuda.device_count():
            restore_cuda_rng_compatible(saved_states)
        else:
            print(
                "Attention : nombre de GPU différent. "
                "État CUDA non restauré."
            )

    print("États aléatoires restaurés.")


def preview_checkpoint_cleanup(checkpoint_dir, keep_last=3):
    """Affiche les checkpoints anciens sans les supprimer."""
    import re

    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = []

    for path in checkpoint_dir.glob("model_A_step_*.pt"):
        match = re.fullmatch(
            r"model_A_step_(\\d+)\\.pt",
            path.name
        )
        if match:
            checkpoints.append((int(match.group(1)), path))

    checkpoints.sort(key=lambda item: item[0])

    to_keep = checkpoints[-keep_last:]
    to_remove = checkpoints[:-keep_last]

    print("À conserver :", [p.name for _, p in to_keep])
    print("Candidats à supprimer :", [p.name for _, p in to_remove])

    return [p for _, p in to_remove]


def cleanup_checkpoints(
    checkpoint_dir,
    keep_last=3,
    protected_steps=None,
    dry_run=True,
):
    """Conserve les derniers checkpoints et les étapes protégées."""
    import re

    checkpoint_dir = Path(checkpoint_dir)
    protected_steps = set(protected_steps or [])

    checkpoints = []

    for path in checkpoint_dir.glob("model_A_step_*.pt"):
        match = re.fullmatch(
            r"model_A_step_(\d+)\.pt",
            path.name
        )

        if match:
            checkpoints.append((int(match.group(1)), path))

    checkpoints.sort(key=lambda item: item[0])

    recent = {p for _, p in checkpoints[-keep_last:]}
    protected = {
        p for step, p in checkpoints
        if step in protected_steps
    }

    to_keep = recent | protected
    to_remove = [
        p for _, p in checkpoints
        if p not in to_keep
    ]

    print("Checkpoints conservés :", sorted(p.name for p in to_keep))
    print("Candidats à supprimer :", [p.name for p in to_remove])

    if dry_run:
        print("Simulation uniquement : aucun fichier supprimé.")
    else:
        for path in to_remove:
            path.unlink()
        print("Nettoyage terminé.")

    return to_remove
