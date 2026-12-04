"""Chargement NSL-KDD + prétraitement 100% numpy (utilisé à l'entraînement ET à l'inférence,
donc aucune divergence train/serve et le backend n'a pas besoin de scikit-learn)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
COLUMNS = FEATURES + ["label", "difficulty"]

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

_ATTACK_FAMILY = {
    "normal": "Normal",
    **{a: "DoS" for a in ["neptune", "smurf", "back", "teardrop", "pod", "land", "apache2",
                          "udpstorm", "processtable", "mailbomb"]},
    **{a: "Probe" for a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]},
    **{a: "R2L" for a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
                          "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
                          "httptunnel", "sendmail", "named", "worm"]},
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack",
                          "xterm", "ps"]},
}


def load_nsl_kdd(path):
    """Lit un fichier NSL-KDD (séparateur virgule OU tabulation, détecté automatiquement)."""
    path = Path(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    sep = "," if first.count(",") > first.count("\t") else "\t"
    df = pd.read_csv(path, sep=sep, header=None, names=COLUMNS)
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    df["family"] = df["label"].map(_ATTACK_FAMILY)
    unknown = df["family"].isna()
    if unknown.any():  # attaque absente de la table : on la range en DoS plutôt que de crasher
        df.loc[unknown, "family"] = "DoS"
    return df


class Preprocessor:
    """one-hot (vocabulaire figé sur le train) + log1p des colonnes à longue traîne + standardisation."""

    def __init__(self, vocab, log_cols, mean, std):
        self.vocab = {k: list(v) for k, v in vocab.items()}
        self.log_cols = list(log_cols)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self._log_idx = np.array([NUMERIC.index(c) for c in self.log_cols], dtype=int)
        self._cat_index = {c: {v: i for i, v in enumerate(self.vocab[c])} for c in CATEGORICAL}
        self.feature_names = list(NUMERIC) + [f"{c}={v}" for c in CATEGORICAL for v in self.vocab[c]]

    @property
    def n_features(self):
        return len(self.feature_names)

    @classmethod
    def fit(cls, df):
        vocab = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}
        num = df[NUMERIC].to_numpy(dtype=np.float64)
        log_cols = [c for c, mx in zip(NUMERIC, num.max(axis=0)) if mx > 1000]
        li = [NUMERIC.index(c) for c in log_cols]
        num[:, li] = np.log1p(np.clip(num[:, li], 0, None))
        return cls(vocab, log_cols, num.mean(axis=0), num.std(axis=0) + 1e-6)

    def transform(self, df):
        n = len(df)
        num = df[NUMERIC].to_numpy(dtype=np.float32, copy=True)
        num[:, self._log_idx] = np.log1p(np.clip(num[:, self._log_idx], 0, None))
        num = (num - self.mean) / self.std
        blocks = [num]
        for c in CATEGORICAL:  # valeur inconnue -> vecteur nul (robuste aux nouveaux services)
            oh = np.zeros((n, len(self.vocab[c])), dtype=np.float32)
            idx = df[c].astype(str).map(self._cat_index[c])
            ok = idx.notna().to_numpy()
            oh[np.nonzero(ok)[0], idx[ok].astype(int).to_numpy()] = 1.0
            blocks.append(oh)
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def save(self, path):
        Path(path).write_text(json.dumps({
            "vocab": self.vocab, "log_cols": self.log_cols,
            "mean": self.mean.tolist(), "std": self.std.tolist()}))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["vocab"], d["log_cols"], d["mean"], d["std"])


ROOT = Path(__file__).resolve().parent.parent


def _roots(data_dir=None):
    r = [Path(data_dir)] if data_dir else []
    return r + [ROOT / "data", ROOT / "data" / "real_nsl_kdd_full", ROOT, ROOT.parent, Path("data"), Path(".")]


def find_test_file(data_dir=None):
    for r in _roots(data_dir):
        for n in ("KDDTest+.txt", "KDDTest.txt"):
            if (r / n).exists():
                return r / n
    raise FileNotFoundError("KDDTest+.txt introuvable : place-le dans le dossier data/.")


def find_train_file(path=None):
    if path and Path(path).exists():
        return Path(path)
    for r in _roots():
        for n in ("KDDTrain+.txt", "KDDTrain.txt"):
            if (r / n).exists():
                return r / n
    raise FileNotFoundError("KDDTrain+.txt introuvable")


def find_dataset(data_dir=None):
    """Cherche KDDTrain+/KDDTest+ (ou KDDTrain/KDDTest) dans les emplacements usuels du projet."""
    for r in _roots(data_dir):
        for tr, te in [("KDDTrain+.txt", "KDDTest+.txt"), ("KDDTrain.txt", "KDDTest.txt")]:
            if (r / tr).exists() and (r / te).exists():
                return r / tr, r / te
    raise FileNotFoundError("KDDTrain+.txt / KDDTest+.txt introuvables (utilise --data-dir).")


# --------------------------------------------------------------------------- import de fichiers utilisateur
_LABEL_ALIASES = ("label", "class", "classe", "attack", "attack_type")
_IP_ALIASES = ("src_ip", "source_ip", "ip")
_FAMILY_BY_NAME = {c.lower(): c for c in CLASSES}
_FAMILY_LOWER = {k.lower(): v for k, v in _ATTACK_FAMILY.items()}


def _to_family(v):
    v = str(v).strip().strip(".").lower()
    return _FAMILY_BY_NAME.get(v) or _FAMILY_LOWER.get(v)       # None si inconnu -> pas de vérité terrain


def parse_flows(raw: bytes, max_rows: int = 300_000):
    """Lit un fichier de flux (CSV/TSV/;, avec ou sans en-tête). Retourne (DataFrame, info).
    Formats acceptés : 41 colonnes (features NSL-KDD), +label (42), +label+difficulty (43),
    ou en-tête avec les noms de colonnes (label et src_ip optionnels)."""
    text = raw.decode("utf-8-sig", errors="ignore")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    if not first:
        raise ValueError("fichier vide")
    sep = max([",", "\t", ";"], key=first.count)
    if first.count(sep) == 0:
        raise ValueError("séparateur introuvable : virgule, tabulation ou point-virgule attendu")
    try:
        if "duration" in first.lower():
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, skipinitialspace=True)
            df.columns = [c.strip().lower() for c in df.columns]
            missing = [c for c in FEATURES if c not in df.columns]
            if missing:
                raise ValueError("colonnes manquantes : " + ", ".join(missing[:6]) + ("…" if len(missing) > 6 else ""))
        else:
            df = pd.read_csv(io.StringIO(text), sep=sep, header=None, dtype=str)
            n = df.shape[1]
            if n == 41:
                df.columns = FEATURES
            elif n == 42:
                df.columns = FEATURES + ["label"]
            elif n >= 43:
                df = df.iloc[:, :43]
                df.columns = FEATURES + ["label", "difficulty"]
            else:
                raise ValueError(f"{n} colonnes trouvées ; il en faut 41 (features NSL-KDD), +1 label optionnel")
    except pd.errors.ParserError as ex:
        raise ValueError(f"fichier illisible : {ex}")
    if len(df) > max_rows:
        raise ValueError(f"trop de lignes ({len(df)}), maximum {max_rows}")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    bad = df[NUMERIC].isna().any(axis=1)
    dropped = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    if df.empty:
        raise ValueError("aucune ligne valide (valeurs numériques manquantes ou illisibles)")
    lab = next((c for c in _LABEL_ALIASES if c in df.columns), None)
    if lab:
        df["label"] = df[lab].astype(str)
        df["family"] = df[lab].map(_to_family)
        if df["family"].notna().sum() == 0:
            df = df.drop(columns=["family"])
            lab = None
    ip = next((c for c in _IP_ALIASES if c in df.columns), None)
    if ip and ip != "src_ip":
        df["src_ip"] = df[ip]
    info = {"rows": len(df), "dropped": dropped, "has_labels": "family" in df.columns, "has_ip": "src_ip" in df.columns}
    return df, info
