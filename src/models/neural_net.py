"""PyTorch feedforward network with focal loss for class imbalance."""

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset


class FocalLoss(nn.Module):
    """Focal loss — down-weights easy negatives, focuses on hard examples."""

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - pt) ** self.gamma * bce
        return loss.mean()


class FraudNet(nn.Module):
    """3-layer feedforward with dropout and batch norm."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def evaluate_torch(model, dataloader, device) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate model, return metrics + predictions."""
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(y_batch.numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auprc": average_precision_score(y_true, y_prob),
    }
    return metrics, y_pred, y_true


def train_neural_net(
    splits: dict,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> FraudNet:
    """Train FraudNet with focal loss, log to MLflow."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare dataloaders
    def make_loader(X, y, shuffle=False):
        ds = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(splits["X_train"], splits["y_train"], shuffle=True)
    val_loader = make_loader(splits["X_val"], splits["y_val"])
    test_loader = make_loader(splits["X_test"], splits["y_test"])

    input_dim = splits["X_train"].shape[1]
    model = FraudNet(input_dim).to(device)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    best_auprc = 0
    best_state = None

    with mlflow.start_run(run_name="fraud_net"):
        mlflow.log_params(
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "focal_alpha": 0.75,
                "focal_gamma": 2.0,
                "device": str(device),
            }
        )

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            val_metrics, _, _ = evaluate_torch(model, val_loader, device)
            scheduler.step(val_metrics["auprc"])

            mlflow.log_metrics(
                {
                    "train_loss": epoch_loss / len(train_loader),
                    "val_auprc": val_metrics["auprc"],
                    "val_f1": val_metrics["f1"],
                },
                step=epoch,
            )

            if val_metrics["auprc"] > best_auprc:
                best_auprc = val_metrics["auprc"]
                best_state = model.state_dict().copy()

            if (epoch + 1) % 5 == 0:
                print(
                    f"Epoch {epoch+1}/{epochs} — loss: {epoch_loss/len(train_loader):.4f} "
                    f"— val AUPRC: {val_metrics['auprc']:.4f}"
                )

        # Restore best and evaluate on test
        model.load_state_dict(best_state)
        test_metrics, y_pred, y_true = evaluate_torch(model, test_loader, device)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        # Save model
        mlflow.pytorch.log_model(model, "model")

        print("\n=== FraudNet Results ===")
        print(f"Best val AUPRC: {best_auprc:.4f}")
        print(f"Test metrics: {test_metrics}")
        print(classification_report(y_true, y_pred, target_names=["legit", "fraud"]))

    return model
