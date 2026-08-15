"""
Model training orchestrator in PyTorch.
Handles loading data, training loops, and generating evaluation metrics.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, accuracy_score
)

from model.architecture import build_crnn_attention_model
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("model.trainer")

class WakeWordTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.config_path = config_path
        self.models_dir = Path(self.config["paths"]["models_dir"])
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(self.config["paths"]["data_dir"]) / "processed"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

    def load_data(self):
        logger.info("Loading dataset...")
        self.X_train = np.load(self.data_dir / "X_train.npy")
        self.y_train = np.load(self.data_dir / "y_train.npy")
        self.X_val = np.load(self.data_dir / "X_val.npy")
        self.y_val = np.load(self.data_dir / "y_val.npy")
        self.X_test = np.load(self.data_dir / "X_test.npy")
        self.y_test = np.load(self.data_dir / "y_test.npy")
        
        logger.info(f"Train: {self.X_train.shape} | Val: {self.X_val.shape} | Test: {self.X_test.shape}")
        
    def _compute_pos_weight(self):
        n_pos = self.y_train.sum()
        n_neg = len(self.y_train) - n_pos
        pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
        return torch.tensor([pos_weight], dtype=torch.float32).to(self.device)

    def train(self) -> dict:
        logger.info("--- Starting PyTorch model training ---")
        self.load_data()
        
        model = build_crnn_attention_model(self.config_path).to(self.device)
        
        train_cfg = self.config["training"]
        batch_size = train_cfg["batch_size"]
        
        train_dataset = TensorDataset(torch.tensor(self.X_train, dtype=torch.float32), 
                                      torch.tensor(self.y_train, dtype=torch.float32).unsqueeze(1))
        val_dataset = TensorDataset(torch.tensor(self.X_val, dtype=torch.float32), 
                                    torch.tensor(self.y_val, dtype=torch.float32).unsqueeze(1))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        pos_weight = self._compute_pos_weight()
        criterion = nn.BCELoss(reduction='none')
        
        def weighted_bceloss(pred, target):
            loss = criterion(pred, target)
            weight = torch.where(target == 1, pos_weight, torch.tensor(1.0).to(self.device))
            return (loss * weight).mean()

        optimizer = optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=train_cfg["lr_factor"], patience=train_cfg["lr_patience"], verbose=True)
        
        epochs = train_cfg["epochs"]
        early_stop_patience = train_cfg["early_stop_patience"]
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [], 'auc': [], 'val_auc': []}
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            train_preds, train_targets = [], []
            
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                optimizer.zero_grad()
                y_pred = model(X_batch)
                loss = weighted_bceloss(y_pred, y_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * X_batch.size(0)
                train_preds.extend(y_pred.detach().cpu().numpy())
                train_targets.extend(y_batch.cpu().numpy())
                
            train_loss /= len(train_loader.dataset)
            train_acc = accuracy_score(np.array(train_targets), np.array(train_preds) >= 0.5)
            fpr, tpr, _ = roc_curve(np.array(train_targets), np.array(train_preds))
            train_auc = auc(fpr, tpr)
            
            model.eval()
            val_loss = 0.0
            val_preds, val_targets = [], []
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    y_pred = model(X_batch)
                    loss = weighted_bceloss(y_pred, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
                    val_preds.extend(y_pred.cpu().numpy())
                    val_targets.extend(y_batch.cpu().numpy())
                    
            val_loss /= len(val_loader.dataset)
            val_acc = accuracy_score(np.array(val_targets), np.array(val_preds) >= 0.5)
            fpr, tpr, _ = roc_curve(np.array(val_targets), np.array(val_preds))
            val_auc = auc(fpr, tpr)
            
            history['loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['accuracy'].append(train_acc)
            history['val_accuracy'].append(val_acc)
            history['auc'].append(train_auc)
            history['val_auc'].append(val_auc)
            
            logger.info(f"Epoch {epoch+1:03d}/{epochs} | Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f} || Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), self.models_dir / "best_model.pt")
                logger.info(f"  --> Saved best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    logger.info("Early stopping triggered")
                    break
                    
        model.load_state_dict(torch.load(self.models_dir / "best_model.pt", weights_only=True))
        torch.save(model.state_dict(), self.models_dir / "final_model.pt")
        
        self._evaluate(model)
        self._plot_training_history(history)
        self._plot_roc_curve(model)
        self._plot_confusion_matrix(model)
        
        return {}

    def _evaluate(self, model):
        logger.info("--- Evaluating on test set ---")
        model.eval()
        X_test_tensor = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            y_pred_prob = []
            for i in range(0, len(X_test_tensor), 128):
                y_pred_prob.append(model(X_test_tensor[i:i+128]).cpu().numpy())
            y_pred_prob = np.concatenate(y_pred_prob).flatten()
            
        y_pred = (y_pred_prob >= 0.5).astype(int)
        
        report = classification_report(self.y_test, y_pred, target_names=["Negative", "Positive"])
        logger.info(f"\n{report}")
        
        with open(self.models_dir / "evaluation_report.txt", "w") as f:
            f.write(f"{report}\n")
            
        acc = accuracy_score(self.y_test, y_pred)
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        logger.info(f"Test Accuracy: {acc:.4f} | Test AUC: {roc_auc:.4f}")

    def _plot_training_history(self, history):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Training History (PyTorch)", fontsize=16, fontweight="bold")
        
        for ax, metric in zip(axes.flatten(), ["loss", "accuracy", "auc"]):
            ax.plot(history[metric], label=f"Train {metric}", linewidth=2)
            ax.plot(history[f"val_{metric}"], label=f"Val {metric}", linewidth=2, linestyle="--")
            ax.set_title(metric.capitalize(), fontsize=12)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.models_dir / "training_history.png", dpi=150)
        plt.close()

    def _plot_roc_curve(self, model):
        model.eval()
        X_test_tensor = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_pred_prob = []
            for i in range(0, len(X_test_tensor), 128):
                y_pred_prob.append(model(X_test_tensor[i:i+128]).cpu().numpy())
            y_pred_prob = np.concatenate(y_pred_prob).flatten()
            
        fpr, tpr, thresholds = roc_curve(self.y_test, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, linewidth=2.5, label=f"ROC (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.models_dir / "roc_curve.png", dpi=150)
        plt.close()
        
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = float(thresholds[optimal_idx])
        logger.info(f"ROC AUC: {roc_auc:.4f} | Optimal threshold: {optimal_threshold:.4f}")
        
        with open(self.models_dir / "optimal_threshold.json", "w") as f:
            json.dump({"optimal_threshold": optimal_threshold, "auc": float(roc_auc)}, f, indent=2)

    def _plot_confusion_matrix(self, model):
        model.eval()
        X_test_tensor = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_pred_prob = []
            for i in range(0, len(X_test_tensor), 128):
                y_pred_prob.append(model(X_test_tensor[i:i+128]).cpu().numpy())
            y_pred_prob = np.concatenate(y_pred_prob).flatten()
            
        y_pred = (y_pred_prob >= 0.5).astype(int)
        cm = confusion_matrix(self.y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title("Confusion Matrix")
        fig.colorbar(im)
        
        labels = ["Negative", "Positive"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
                
        plt.tight_layout()
        plt.savefig(self.models_dir / "confusion_matrix.png", dpi=150)
        plt.close()
