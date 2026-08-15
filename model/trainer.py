"""Training.

Fixes carried over from the previous version:

* ``BCEWithLogitsLoss`` on logits instead of sigmoid + ``BCELoss``. The old
  combination is numerically unstable and its manual weighting was inverted --
  ``pos_weight`` came out at 0.575, which *down*-weighted positives on a set
  that already had more positives than negatives. That is a large part of why
  the model stopped responding to the user.
* Arrays are memory-mapped, so a 2 GB training set is not held in RAM twice.
* Mixed precision and worker processes on CUDA.
* Metrics stream to the UI through a :class:`~jobs.runner.JobContext`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from model.architecture import WakeWordAdvanced  # noqa: E402
from utils.audio_utils import frontend_from_config, load_config  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.runtime import torch_threads  # noqa: E402

logger = get_logger("model.trainer")


class MemmapDataset(Dataset):
    """Reads samples from a ``.npy`` on disk instead of loading it whole."""

    def __init__(self, x_path: Path, y_path: Path):
        self.x_path = x_path
        self.y = np.load(y_path).astype(np.float32)
        self._x: Optional[np.ndarray] = None

    def _array(self) -> np.ndarray:
        # Opened lazily so each DataLoader worker gets its own handle.
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
        return self._x

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        x = torch.from_numpy(np.array(self._array()[index], dtype=np.float32))
        return x, torch.tensor([self.y[index]], dtype=torch.float32)


class WakeWordTrainer:
    """Trains the wake word model and writes every evaluation artefact."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = load_config(config_path)
        self.train_cfg = self.config["training"]

        self.models_dir = Path(self.config["paths"]["models_dir"])
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(self.config["paths"]["data_dir"]) / "processed"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(self.train_cfg.get("use_amp", True)) and self.device.type == "cuda"

        # bfloat16 where the GPU supports it. float16 has a max of 65504, and
        # the 5120-wide projection after the conv stack overflows it -- the
        # first run of this model produced NaN losses from epoch one. bfloat16
        # has float32's exponent range, so it cannot overflow here, and it
        # needs no gradient scaler.
        self.amp_dtype = torch.float16
        if self.use_amp and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16

        # The global BLAS limit is right for inference and dataset building;
        # CPU training genuinely benefits from more threads.
        torch_threads()

        logger.info(
            "Device: %s%s", self.device,
            f" ({torch.cuda.get_device_name(0)})" if self.device.type == "cuda" else "",
        )

    # ------------------------------------------------------------------

    def _loaders(self) -> tuple[DataLoader, DataLoader]:
        for name in ("X_train", "y_train", "X_val", "y_val"):
            if not (self.data_dir / f"{name}.npy").exists():
                raise FileNotFoundError(
                    f"{self.data_dir / name}.npy is missing. Build the dataset first."
                )

        train_set = MemmapDataset(self.data_dir / "X_train.npy", self.data_dir / "y_train.npy")
        val_set = MemmapDataset(self.data_dir / "X_val.npy", self.data_dir / "y_val.npy")

        batch_size = int(self.train_cfg["batch_size"])
        workers = int(self.train_cfg.get("num_workers", 0)) if self.device.type == "cuda" else 0

        # Worker processes crash the run on Windows: torch aborts with an
        # unhandled C++ exception mid-training, taking every epoch with it.
        # There is nothing to gain here anyway -- samples come from a local
        # memory-mapped array and the GPU is the bottleneck -- so the default
        # is in-process loading, and anyone who wants workers must opt in.
        if sys.platform == "win32" and workers > 0:
            logger.warning(
                "num_workers=%d on Windows is unstable with memory-mapped data; "
                "loading in-process instead", workers,
            )
            workers = 0

        common = {
            "batch_size": batch_size,
            "num_workers": workers,
            "pin_memory": self.device.type == "cuda" and workers > 0,
            "persistent_workers": workers > 0,
        }
        return (
            DataLoader(train_set, shuffle=True, drop_last=False, **common),
            DataLoader(val_set, shuffle=False, **common),
        )

    def _pos_weight(self, y: np.ndarray) -> torch.Tensor:
        """Weight positives by the true class ratio, scaled by config.

        ``pos_weight = n_negative / n_positive`` is the standard correction.
        The previous code produced 0.575 on a positive-heavy set, i.e. it
        penalised the model for firing.
        """
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        if n_pos <= 0:
            weight = 1.0
        else:
            weight = (n_neg / n_pos) * float(self.train_cfg.get("pos_weight_scale", 1.0))
        weight = float(np.clip(weight, 0.1, 20.0))
        logger.info(
            "Class balance: %d positive / %d negative -> pos_weight %.3f",
            int(n_pos), int(n_neg), weight,
        )
        return torch.tensor([weight], device=self.device)

    # ------------------------------------------------------------------

    def train(self, ctx=None, resume: bool = True) -> dict:
        train_loader, val_loader = self._loaders()
        y_train = train_loader.dataset.y

        if ctx:
            ctx.log(f"Device: {self.device}")
            ctx.log(
                f"Train {len(train_loader.dataset)} | Val {len(val_loader.dataset)} samples"
            )

        model = WakeWordAdvanced(self.config).to(self.device)
        n_params = sum(p.numel() for p in model.parameters())
        if ctx:
            ctx.log(f"Model: {n_params:,} parameters")

        criterion = nn.BCEWithLogitsLoss(pos_weight=self._pos_weight(y_train))
        optimizer = optim.AdamW(
            model.parameters(), lr=float(self.train_cfg["learning_rate"]), weight_decay=1e-4
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min",
            factor=float(self.train_cfg["lr_factor"]),
            patience=int(self.train_cfg["lr_patience"]),
        )
        # A gradient scaler exists only to keep float16 gradients out of
        # subnormal range; bfloat16 does not need one.
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype is torch.float16
        )

        if ctx and self.use_amp:
            ctx.log(f"Mixed precision: {str(self.amp_dtype).replace('torch.', '')}")

        epochs = int(self.train_cfg["epochs"])
        patience_limit = int(self.train_cfg["early_stop_patience"])
        best_val = float("inf")
        patience = 0
        history: dict[str, list] = {
            k: [] for k in ("loss", "val_loss", "accuracy", "val_accuracy", "auc", "val_auc", "lr")
        }

        best_path = self.models_dir / "best_model.pt"
        resume_path = self.models_dir / "checkpoint.pt"
        start_epoch = 0

        # A crash mid-run used to lose everything. Resume picks up from the
        # last completed epoch instead.
        if resume and resume_path.exists():
            try:
                state = torch.load(resume_path, map_location=self.device, weights_only=False)
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                history = state["history"]
                best_val = state["best_val"]
                patience = state["patience"]
                start_epoch = state["epoch"]
                message = f"Resuming from epoch {start_epoch} (best val loss {best_val:.4f})"
                logger.info(message)
                if ctx:
                    ctx.log(message)
            except Exception as exc:
                logger.warning("Could not resume from %s: %s", resume_path, exc)

        for epoch in range(start_epoch, epochs):
            if ctx:
                ctx.check_cancelled()

            t0 = time.time()
            train_loss, train_acc, train_auc = self._run_epoch(
                model, train_loader, criterion, optimizer, scaler, ctx, epoch, epochs
            )
            val_loss, val_acc, val_auc = self._run_epoch(
                model, val_loader, criterion, None, scaler, ctx, epoch, epochs
            )

            lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)

            for key, value in (
                ("loss", train_loss), ("val_loss", val_loss),
                ("accuracy", train_acc), ("val_accuracy", val_acc),
                ("auc", train_auc), ("val_auc", val_auc), ("lr", lr),
            ):
                history[key].append(value)

            logger.info(
                "Epoch %03d/%d | loss %.4f acc %.4f auc %.4f || val_loss %.4f "
                "val_acc %.4f val_auc %.4f | %.1fs",
                epoch + 1, epochs, train_loss, train_acc, train_auc,
                val_loss, val_acc, val_auc, time.time() - t0,
            )

            if ctx:
                ctx.metric("epochs", {
                    "epoch": epoch + 1,
                    "loss": round(train_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "accuracy": round(train_acc, 5),
                    "val_accuracy": round(val_acc, 5),
                    "auc": round(train_auc, 5),
                    "val_auc": round(val_auc, 5),
                    "lr": lr,
                    "seconds": round(time.time() - t0, 1),
                })
                ctx.progress(
                    (epoch + 1) / epochs, "training",
                    f"Epoch {epoch + 1}/{epochs} — val loss {val_loss:.4f}, "
                    f"val AUC {val_auc:.4f}",
                )

            if val_loss < best_val:
                best_val = val_loss
                patience = 0
                torch.save(model.state_dict(), best_path)
                if ctx:
                    ctx.log(f"New best model at epoch {epoch + 1} (val loss {val_loss:.4f})")
            else:
                patience += 1

            torch.save({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_val": best_val,
                "patience": patience,
            }, resume_path)

            if patience >= patience_limit:
                if ctx:
                    ctx.log(f"Early stopping after {epoch + 1} epochs")
                break

        model.load_state_dict(torch.load(best_path, map_location=self.device, weights_only=True))
        torch.save(model.state_dict(), self.models_dir / "final_model.pt")
        resume_path.unlink(missing_ok=True)

        if ctx:
            ctx.progress(0.94, "evaluating", "Evaluating on the held-out test set")
        evaluation = self.evaluate(model, ctx)

        self._plot_history(history)
        (self.models_dir / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

        return {
            "history": history,
            "evaluation": evaluation,
            "parameters": n_params,
            "epochs_run": len(history["loss"]),
            "device": str(self.device),
        }

    def _run_epoch(self, model, loader, criterion, optimizer, scaler, ctx, epoch, epochs):
        training = optimizer is not None
        model.train(training)

        total_loss = 0.0
        n = 0
        skipped = 0
        preds: list[np.ndarray] = []
        targets: list[np.ndarray] = []

        for step, (x, y) in enumerate(loader):
            if ctx is not None and step % 50 == 0:
                ctx.check_cancelled()

            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            with torch.set_grad_enabled(training):
                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                    logits = model(x)
                    loss = criterion(logits, y)

                # One bad batch would otherwise poison every reported metric
                # for the rest of the run, and the weights with it.
                if not torch.isfinite(loss):
                    skipped += 1
                    continue

                if training:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()

            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            preds.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
            targets.append(y.detach().cpu().numpy())

        if skipped:
            message = f"Skipped {skipped} batches with a non-finite loss"
            logger.warning(message)
            if ctx:
                ctx.log(message)

        if not preds:
            raise RuntimeError("Every batch produced a non-finite loss; training cannot proceed")

        y_pred = np.concatenate(preds).ravel()
        y_true = np.concatenate(targets).ravel()

        accuracy = accuracy_score(y_true, y_pred >= 0.5)
        try:
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            roc_auc = float(auc(fpr, tpr))
        except ValueError:
            roc_auc = float("nan")

        return total_loss / max(n, 1), float(accuracy), roc_auc

    # ------------------------------------------------------------------

    def predict(self, model, x_path: Path, batch_size: int = 256) -> np.ndarray:
        model.eval()
        data = np.load(x_path, mmap_mode="r")
        out = []
        with torch.no_grad():
            for i in range(0, len(data), batch_size):
                batch = torch.from_numpy(np.array(data[i:i + batch_size], dtype=np.float32))
                logits = model(batch.to(self.device))
                out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out).ravel()

    def _choose_threshold(self, y_true, y_prob, fpr, thresholds,
                          fpr_target: float = 0.01) -> tuple[float, bool]:
        """Pick an operating point that favours precision, honestly.

        An always-on detector that fires at random is far more annoying than
        one that occasionally needs a second try, so the first choice is the
        lowest threshold whose false-positive rate stays under ``fpr_target``.

        When no usable threshold reaches that -- which happens when the model
        saturates near 1.0 and a few percent of negatives score high -- the
        old code clipped to 0.99 and silently reported an operating point it
        had not actually achieved. Instead, fall back to maximising F0.5,
        which weights precision over recall, and say so.

        Note this is a *per-window* rate on a deliberately hard, heavily
        augmented test set. It is not false accepts per hour; for that, run
        the streaming evaluation in model/eval.py.
        """
        usable = (thresholds >= 0.05) & (thresholds <= 0.95)

        strict = np.where((fpr <= fpr_target) & usable)[0]
        if len(strict):
            return float(thresholds[strict[-1]]), True

        candidates = thresholds[usable]
        if not len(candidates):
            return 0.5, False

        best_score, best_threshold = -1.0, 0.5
        for threshold in candidates:
            predicted = y_prob >= threshold
            tp = float((predicted & (y_true == 1)).sum())
            fp = float((predicted & (y_true == 0)).sum())
            fn = float((~predicted & (y_true == 1)).sum())
            if tp == 0:
                continue
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            # F0.5 -- precision counts about twice as much as recall.
            f_beta = 1.25 * precision * recall / (0.25 * precision + recall)
            if f_beta > best_score:
                best_score, best_threshold = f_beta, float(threshold)

        logger.warning(
            "No threshold in [0.05, 0.95] reaches a %.0f%% false-positive rate on the "
            "test set; using the best precision-weighted point (%.3f) instead. "
            "Run the real-world evaluation to see what this means per hour.",
            fpr_target * 100, best_threshold,
        )
        return best_threshold, False

    def evaluate(self, model=None, ctx=None) -> dict:
        """Score the held-out test set and pick an operating threshold."""
        if model is None:
            model = WakeWordAdvanced(self.config).to(self.device)
            model.load_state_dict(
                torch.load(self.models_dir / "best_model.pt",
                           map_location=self.device, weights_only=True)
            )

        x_path = self.data_dir / "X_test.npy"
        if not x_path.exists():
            return {}

        y_true = np.load(self.data_dir / "y_test.npy")
        y_prob = self.predict(model, x_path)

        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_auc = float(auc(fpr, tpr))

        optimal, fpr_target_met = self._choose_threshold(y_true, y_prob, fpr, thresholds)
        idx = int(np.argmin(np.abs(thresholds - optimal)))

        y_pred = (y_prob >= optimal).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        report = classification_report(
            y_true, y_pred, target_names=["Negative", "Positive"], zero_division=0
        )
        matrix = confusion_matrix(y_true, y_pred)

        (self.models_dir / "evaluation_report.txt").write_text(
            f"{report}\n\nthreshold: {optimal:.4f}\nAUC: {roc_auc:.4f}\n", encoding="utf-8"
        )
        (self.models_dir / "optimal_threshold.json").write_text(
            json.dumps({
                "optimal_threshold": optimal,
                "auc": roc_auc,
                "fpr_at_threshold": float(fpr[idx]),
                "tpr_at_threshold": float(tpr[idx]),
                "fpr_target_met": fpr_target_met,
                "note": (
                    "Per-window rate on the augmented test set, not false "
                    "accepts per hour. Run the real-world evaluation for that."
                ),
            }, indent=2),
            encoding="utf-8",
        )

        self._plot_roc(fpr, tpr, roc_auc, optimal, idx)
        self._plot_confusion(matrix)

        result = {
            "auc": round(roc_auc, 5),
            "threshold": round(optimal, 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
            "precision": round(float(precision), 5),
            "recall": round(float(recall), 5),
            "f1": round(float(f1), 5),
            "false_positive_rate": round(float(fpr[idx]), 5),
            "fpr_target_met": fpr_target_met,
            "confusion_matrix": matrix.tolist(),
            "test_samples": int(len(y_true)),
            "frontend": frontend_from_config(self.config),
        }
        (self.models_dir / "evaluation.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

        if ctx:
            ctx.log(
                f"Test AUC {roc_auc:.4f} | precision {precision:.3f} | "
                f"recall {recall:.3f} | threshold {optimal:.3f}"
            )
            if not fpr_target_met:
                ctx.log(
                    "This test set is deliberately hard, so the window-level "
                    "false-positive rate looks high. Run the real-world "
                    "evaluation to see false triggers per hour."
                )
        logger.info("\n%s", report)
        return result

    # -- plots -------------------------------------------------------------

    def _plot_history(self, history: dict) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle("Training history", fontsize=15, fontweight="bold")

        for ax, metric in zip(axes.flatten(), ["loss", "accuracy", "auc"]):
            ax.plot(history[metric], label=f"train {metric}", linewidth=2)
            ax.plot(history[f"val_{metric}"], label=f"val {metric}", linewidth=2, linestyle="--")
            ax.set_title(metric)
            ax.set_xlabel("epoch")
            ax.legend()
            ax.grid(alpha=0.3)

        axes.flatten()[3].plot(history["lr"], color="tab:orange", linewidth=2)
        axes.flatten()[3].set_title("learning rate")
        axes.flatten()[3].set_xlabel("epoch")
        axes.flatten()[3].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.models_dir / "training_history.png", dpi=140)
        plt.close(fig)

    def _plot_roc(self, fpr, tpr, roc_auc, threshold, idx) -> None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, linewidth=2.5, label=f"ROC (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.scatter([fpr[idx]], [tpr[idx]], color="crimson", zorder=5,
                   label=f"operating point ({threshold:.3f})")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title("ROC curve")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.models_dir / "roc_curve.png", dpi=140)
        plt.close(fig)

    def _plot_confusion(self, matrix) -> None:
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        ax.set_title("Confusion matrix")
        fig.colorbar(im)
        labels = ["Negative", "Positive"]
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        plt.tight_layout()
        plt.savefig(self.models_dir / "confusion_matrix.png", dpi=140)
        plt.close(fig)

    # -- legacy shim -------------------------------------------------------

    def load_data(self) -> None:
        """Kept for older call sites; data is memory-mapped on demand now."""
        self.X_test = np.load(self.data_dir / "X_test.npy", mmap_mode="r")
        self.y_test = np.load(self.data_dir / "y_test.npy")
