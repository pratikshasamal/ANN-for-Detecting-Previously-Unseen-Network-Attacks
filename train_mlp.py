"""
train_mlp.py - Backpropagation baseline (PyTorch MLP) on the KNOWN classes only.

Usage:
    .venv\\Scripts\\python -m pip install torch
    .venv\\Scripts\\python train_mlp.py

Reads  ./processed/data.npz   (made by preprocess.py)
Writes ./models/mlp.pt        (weights + architecture)
       ./results/mlp_results.json  (metrics for the Streamlit app / report)
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

SEED = 42
EPOCHS = 40
BATCH = 256
LR = 1e-3
PATIENCE = 6          # stop if validation loss doesn't improve for this many epochs
HIDDEN = (128, 64)
DROPOUT = 0.2

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ----------------------------- data -------------------------------------
d = np.load("processed/data.npz")
meta = json.load(open("processed/meta.json"))
classes = meta["known_classes"]
X_train, y_train = d["X_train"], d["y_train"].astype("int64")
X_val, y_val = d["X_val"], d["y_val"].astype("int64")
X_test, y_test = d["X_test"], d["y_test"].astype("int64")
n_features, n_classes = X_train.shape[1], len(classes)
print(f"Features: {n_features} | Classes: {classes}")
print(f"Train {X_train.shape[0]:,} | Val {X_val.shape[0]:,} | Test {X_test.shape[0]:,}")

# class weights (inverse frequency) so BruteForce is not drowned out
counts = np.bincount(y_train, minlength=n_classes)
weights = counts.sum() / (n_classes * counts)
print("Class weights:", dict(zip(classes, np.round(weights, 2))))


# ----------------------------- model ------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_out, p):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


model = MLP(n_features, HIDDEN, n_classes, DROPOUT)
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
opt = torch.optim.Adam(model.parameters(), lr=LR)

Xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train)
Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)


def predict_proba(X, bs=20000):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.from_numpy(X[i:i + bs])), dim=1))
    return torch.cat(out).numpy()


# ----------------------------- training ---------------------------------
history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val, best_state, bad = float("inf"), None, 0
t0 = time.time()
print("\nEpoch  train_loss  val_loss  val_acc")
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xt))
    total = 0.0
    for i in range(0, len(Xt), BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()
        loss = loss_fn(model(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    train_loss = total / len(Xt)

    model.eval()
    with torch.no_grad():
        logits = model(Xv)
        val_loss = loss_fn(logits, yv).item()
        val_acc = (logits.argmax(1) == yv).float().mean().item()
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    print(f"{epoch:>5}  {train_loss:>10.4f}  {val_loss:>8.4f}  {val_acc:>7.4f}")

    if val_loss < best_val - 1e-4:
        best_val, bad = val_loss, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break
print(f"Training time: {time.time() - t0:.0f}s")
model.load_state_dict(best_state)

# ----------------------------- evaluation -------------------------------
proba_test = predict_proba(X_test)
pred_test = proba_test.argmax(1)
print("\n=== Test set (known classes) ===")
print(classification_report(y_test, pred_test, target_names=classes, digits=4))
cm = confusion_matrix(y_test, pred_test)
print("Confusion matrix (rows = true, cols = predicted):")
print(cm)

# how the MLP alone treats the unseen attack: it is forced to pick a known class
ps = d["X_ps_test"]
fb = d["X_fri_benign"]
proba_ps = predict_proba(ps)
proba_fb = predict_proba(fb)
ps_pred = proba_ps.argmax(1)
print("\n=== PortScan (unseen) through the MLP alone ===")
for i, c in enumerate(classes):
    print(f"  labelled as {c:<11}: {(ps_pred == i).sum():>5} ({(ps_pred == i).mean():.1%})")
print(f"  mean confidence on PortScan:   {proba_ps.max(1).mean():.3f}")
print(f"  mean confidence on known test: {proba_test.max(1).mean():.3f}")
print(f"  Friday benign labelled Benign: {(proba_fb.argmax(1) == 0).mean():.1%}")

# ----------------------------- save -------------------------------------
torch.save({"state_dict": best_state, "n_in": n_features, "hidden": HIDDEN,
            "n_out": n_classes, "dropout": DROPOUT, "classes": classes},
           "models/mlp.pt")
results = {
    "classes": classes,
    "history": history,
    "test_accuracy": float((pred_test == y_test).mean()),
    "test_macro_f1": float(f1_score(y_test, pred_test, average="macro")),
    "classification_report": classification_report(y_test, pred_test, target_names=classes,
                                                    output_dict=True),
    "confusion_matrix": cm.tolist(),
    "portscan_through_mlp": {
        "label_share": {c: float((ps_pred == i).mean()) for i, c in enumerate(classes)},
        "mean_confidence": float(proba_ps.max(1).mean()),
    },
    "friday_benign_as_benign": float((proba_fb.argmax(1) == 0).mean()),
}
json.dump(results, open("results/mlp_results.json", "w"), indent=2)
print("\nSaved models/mlp.pt and results/mlp_results.json")