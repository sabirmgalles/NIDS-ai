"""Entraînement du modèle de détection d'intrusions sur NSL-KDD (vraies données).

    python -m training.train                       # PyTorch (deep learning) -> models/nids.onnx
    python -m training.train --backend sklearn     # repli sans PyTorch (MLP scikit-learn)

Sorties (dossier models/) :
    nids.onnx          modèle exporté (entrée float32 [N, F], sortie "probabilities" [N, 5])
    preprocessor.json  vocabulaire one-hot + moyenne/écart-type (même code qu'à l'inférence)
    metrics.json       métriques SUR LE JEU DE TEST OFFICIEL KDDTest+ (jamais vu à l'entraînement)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from nids.data import CLASSES, Preprocessor, find_dataset, load_nsl_kdd

OUT = Path("models")


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def evaluate(y_true, proba, latency_ms_per_flow):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    y_pred = proba.argmax(1)
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=range(len(CLASSES)), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    normal = y_true == 0
    fpr = float((y_pred[normal] != 0).mean())               # trafic normal classé attaque
    dr = float((y_pred[~normal] != 0).mean())               # attaque détectée (peu importe la famille)
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f.mean()),
        "false_positive_rate": fpr,
        "detection_rate": dr,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "inference_ms_per_flow": latency_ms_per_flow,
    }


# --------------------------------------------------------------------------- PyTorch
def train_torch(Xtr, ytr, Xval, yval, args):
    import torch
    import torch.nn as nn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_in, n_out = Xtr.shape[1], len(CLASSES)

    def block(i, o, p):
        return [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(p)]

    net = nn.Sequential(*block(n_in, 256, 0.3), *block(256, 128, 0.3), *block(128, 64, 0.2), nn.Linear(64, n_out)).to(dev)

    counts = np.bincount(ytr, minlength=n_out).astype(np.float64)
    w = (counts.sum() / (n_out * counts)) ** 0.5               # racine : compense U2R/R2L sans exploser
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.05)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(Xtr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=steps)

    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
    Xv = torch.tensor(Xval, device=dev)
    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) < 2:      # BatchNorm exige > 1 échantillon
                continue
            xb, yb = Xt[idx].to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            pred = net(Xv).argmax(1).cpu().numpy()
        # macro-F1 de validation : on optimise aussi les classes rares, pas seulement l'accuracy
        f1 = np.mean([_f1(yval, pred, c) for c in range(n_out)])
        print(f"epoch {ep + 1:02d}/{args.epochs}  loss={tot / len(Xt):.4f}  val_macroF1={f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break
    net.load_state_dict(best_state)
    net.eval().cpu()

    class WithSoftmax(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.softmax(self.m(x), dim=1)

    dummy = torch.zeros(2, n_in)
    torch.onnx.export(
        WithSoftmax(net).eval(), dummy, str(OUT / "nids.onnx"),
        input_names=["input"], output_names=["probabilities"],
        dynamic_axes={"input": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    return f"PyTorch MLP 256-128-64 (BatchNorm+Dropout, {sum(p.numel() for p in net.parameters())} paramètres)"


def _f1(y, p, c):
    tp = np.sum((p == c) & (y == c))
    fp = np.sum((p == c) & (y != c))
    fn = np.sum((p != c) & (y == c))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


# --------------------------------------------------------------------------- sklearn (repli)
def train_sklearn(Xtr, ytr, Xval, yval, args):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.neural_network import MLPClassifier

    rng = np.random.default_rng(args.seed)
    target = max(5000, int(np.bincount(ytr).max() * 0.1))      # sur-échantillonne les classes rares
    parts = []
    for c in range(len(CLASSES)):
        idx = np.nonzero(ytr == c)[0]
        if len(idx) < target:
            idx = np.concatenate([idx, rng.choice(idx, target - len(idx), replace=True)])
        parts.append(idx)
    sel = rng.permutation(np.concatenate(parts))
    clf = MLPClassifier(hidden_layer_sizes=(256, 128, 64), early_stopping=True, max_iter=args.epochs,
                        n_iter_no_change=args.patience, random_state=args.seed, verbose=False)
    clf.fit(Xtr[sel], ytr[sel])
    onx = convert_sklearn(clf, initial_types=[("input", FloatTensorType([None, Xtr.shape[1]]))],
                          options={id(clf): {"zipmap": False}}, target_opset=17)
    (OUT / "nids.onnx").write_bytes(onx.SerializeToString())
    return "scikit-learn MLP 256-128-64 (repli sans PyTorch)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "sklearn"], default="torch")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    OUT.mkdir(exist_ok=True)
    train_p, test_p = find_dataset(args.data_dir)
    print(f"train={train_p}  test={test_p}")
    df_tr, df_te = load_nsl_kdd(train_p), load_nsl_kdd(test_p)

    pre = Preprocessor.fit(df_tr)                      # fit sur le TRAIN uniquement (pas de fuite)
    pre.save(OUT / "preprocessor.json")
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    X, y = pre.transform(df_tr), df_tr["family"].map(cls_idx).to_numpy()
    Xte, yte = pre.transform(df_te), df_te["family"].map(cls_idx).to_numpy()
    print(f"features={pre.n_features}  train={len(X)}  test={len(Xte)}  "
          f"classes(train)={dict(zip(CLASSES, np.bincount(y, minlength=5).tolist()))}")

    # validation stratifiée pour l'early stopping (le test officiel n'est JAMAIS utilisé pour choisir le modèle)
    rng = np.random.default_rng(args.seed)
    val_mask = np.zeros(len(X), dtype=bool)
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.nonzero(y == c)[0])
        val_mask[idx[: max(1, int(0.1 * len(idx)))]] = True
    Xtr, ytr, Xval, yval = X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]

    t0 = time.time()
    desc = (train_torch if args.backend == "torch" else train_sklearn)(Xtr, ytr, Xval, yval, args)
    train_s = time.time() - t0

    # évaluation via ONNX Runtime = exactement ce que fera le backend en production
    from nids.model import OnnxClassifier
    clf = OnnxClassifier(OUT / "nids.onnx")
    t0 = time.perf_counter()
    proba = clf.predict_proba(Xte)
    ms = (time.perf_counter() - t0) * 1000 / len(Xte)
    m = evaluate(yte, proba, round(ms, 4))
    m.update({"model": desc, "train_seconds": round(train_s, 1), "n_features": pre.n_features,
              "dataset": "NSL-KDD (KDDTrain+ → KDDTest+)", "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2))
    print(f"\n{desc}\nTEST KDDTest+ : accuracy={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
          f"FPR={m['false_positive_rate']:.4f}  detection={m['detection_rate']:.4f}  {ms:.4f} ms/flux")


if __name__ == "__main__":
    main()
