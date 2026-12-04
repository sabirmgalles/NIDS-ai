"""Génère les jeux de test du dossier datasets/ à partir de NSL-KDD (reproductible).

    python -m tools.make_datasets [--train KDDTrain+.txt] [--test21 KDDTest-21.txt]

Les "résultats attendus" de datasets/index.json sont calculés avec le modèle actuel (models/nids.onnx) :
relance ce script après un ré-entraînement pour les mettre à jour.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nids.data import FEATURES, Preprocessor, find_test_file, find_train_file, load_nsl_kdd
from nids.model import OnnxClassifier
from nids.data import CLASSES

OUT = Path("datasets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=None)
    ap.add_argument("--test21", default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    pre, clf = Preprocessor.load("models/preprocessor.json"), OnnxClassifier("models/nids.onnx")
    test = load_nsl_kdd(find_test_file())
    entries = []

    def evaluate(df):
        if "family" not in df.columns:
            return None
        proba = clf.predict_proba(pre.transform(df))
        pred = proba.argmax(1)
        y = df["family"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        normal = y == 0
        r = {"accuracy": round(float((pred == y).mean()), 3)}
        if (~normal).any():
            r["detection_rate"] = round(float((pred[~normal] != 0).mean()), 3)
        if normal.any():
            r["false_positive_rate"] = round(float((pred[normal] != 0).mean()), 3)
        return r

    def save(fname, df, title, desc, labels=True, ip=False, raw_tab=False):
        df = df.reset_index(drop=True)
        cols = FEATURES + (["label"] if labels else []) + (["src_ip"] if ip else [])
        if raw_tab:   # format NSL-KDD d'origine : tabulation, sans en-tête, 43 colonnes
            d = df[FEATURES + ["label", "difficulty"]]
            d.to_csv(OUT / fname, sep="\t", header=False, index=False)
        else:
            df[cols].to_csv(OUT / fname, index=False)
        entries.append({"file": fname, "title": title, "description": desc, "rows": len(df),
                        "size_kb": round((OUT / fname).stat().st_size / 1024), "labeled": labels,
                        "expected": evaluate(df) if labels else None, "url": f"/datasets/{fname}"})

    def pick(df, n):
        return df.sample(n=min(n, len(df)), random_state=1)

    save("01_mixte_1000.csv", pick(test, 1000), "Mixte (1 000 flux)",
         "Échantillon aléatoire de KDDTest+ : trafic normal + toutes les familles d'attaques. Premier test idéal.")
    save("02_normal_seulement_500.csv", pick(test[test.family == "Normal"], 500), "Trafic normal uniquement",
         "Aucune attaque. Sert à mesurer les FAUX POSITIFS (un bon modèle ne doit presque rien signaler).")
    save("03_dos_500.csv", pick(test[test.family == "DoS"], 500), "Attaques DoS",
         "Déni de service (neptune, smurf, back…). Une partie des attaques du test n'existe pas à l'entraînement, donc tout n'est pas détecté.")
    save("04_probe_500.csv", pick(test[test.family == "Probe"], 500), "Attaques Probe (scan)",
         "Balayage de ports / reconnaissance (satan, ipsweep, nmap…).")
    save("05_r2l_500.csv", pick(test[test.family == "R2L"], 500), "Attaques R2L",
         "Accès distant illicite (guess_passwd, warezmaster…). Famille difficile : beaucoup sont manquées.")
    save("06_u2r_67.csv", test[test.family == "U2R"], "Attaques U2R (toutes)",
         "Élévation de privilèges. Très rare (67 flux dans tout KDDTest+) et très difficile.")

    # sans labels, avec IP sources : cas "vrai capteur"
    d = pick(test, 300).copy()
    pool = [f"203.0.113.{i}" for i in range(10, 20)] + [f"10.0.0.{i}" for i in range(20, 30)]
    d["src_ip"] = rng.choice(pool, len(d))
    save("07_sans_labels_avec_ip_300.csv", d, "Sans labels + adresses IP",
         "Aucune colonne label : le modèle prédit sans vérité terrain (pas de précision calculée). Contient src_ip.",
         labels=False, ip=True)

    # démo prévention : une IP attaquante unique
    cand = test[test.family == "DoS"].copy()
    proba = clf.predict_proba(pre.transform(cand))
    cand = cand[(proba.argmax(1) == 1) & (proba.max(1) >= 0.95)]
    atk, ok = pick(cand, 60).copy(), pick(test[test.family == "Normal"], 40).copy()
    atk["src_ip"] = "203.0.113.77"
    ok["src_ip"] = [f"10.0.1.{i}" for i in rng.integers(10, 200, len(ok))]
    save("08_demo_blocage_ip.csv", pd.concat([atk, ok]).sample(frac=1, random_state=3), "Démo blocage IP (IPS)",
         "60 attaques DoS venant de 203.0.113.77 + 40 flux normaux internes. Mode « Rejouer en live » : l'IP est bloquée (onglet Blocages).",
         ip=True)

    t21 = Path(a.test21) if a.test21 else next((p for p in (Path("data/KDDTest-21.txt"), Path("../ids_project/KDDTest-21.txt"), Path("KDDTest-21.txt")) if p.exists()), None)
    if t21:
        save("09_difficile_test21_2000.csv", pick(load_nsl_kdd(t21), 2000), "Difficile (KDDTest-21)",
             "Sous-ensemble volontairement difficile de NSL-KDD : les scores y sont nettement plus bas, c'est normal.")
    save("10_KDDTest_complet_22544.csv", test, "KDDTest+ complet (22 544 flux)",
         "Le jeu de test officiel entier. Les chiffres doivent correspondre à ceux de la section « Modèle & évaluation ».")
    try:
        tr = load_nsl_kdd(find_train_file(a.train))
        save("11_train_echantillon_5000.csv", pick(tr, 5000), "Échantillon du jeu d'ENTRAÎNEMENT (5 000)",
             "Données déjà vues par le modèle : scores artificiellement élevés. À comparer avec 10 pour voir l'écart train/test.")
    except FileNotFoundError:
        print("KDDTrain+.txt introuvable : fichier 11 ignoré")
    save("12_format_original_tab_300.txt", pick(test, 300), "Format NSL-KDD d'origine (TSV)",
         "Tabulations, sans en-tête, 43 colonnes (label + difficulty) : prouve que l'import accepte le format brut.", raw_tab=True)

    (OUT / "index.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["JEUX DE TEST NIDS-AI", "=" * 20, "",
             "Dashboard > « Importer des données » : choisis un fichier puis « Analyser » (rapide) ou « Rejouer en live ».", ""]
    for e in entries:
        exp = e["expected"]
        lines += [f"{e['file']}  ({e['rows']} lignes, {e['size_kb']} Ko)", f"   {e['description']}",
                  "   Résultat attendu avec le modèle fourni : " + (", ".join(f"{k}={v}" for k, v in exp.items()) if exp else "pas de labels"), ""]
    lines += ["Formats acceptés pour tes propres fichiers : CSV/TSV/; avec en-tête (41 features NSL-KDD, + label, + src_ip optionnels)",
              "ou sans en-tête (41 / 42 / 43 colonnes)."]
    (OUT / "LISEZMOI.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(entries)} fichiers dans {OUT}/")


if __name__ == "__main__":
    main()
