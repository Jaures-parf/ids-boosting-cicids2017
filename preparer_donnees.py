"""Prépare CICIDS2017 pour les notebooks : nettoyage, découpage 70/15/15 et standardisation.

Usage : python preparer_donnees.py <dossier des 8 CSV MachineLearningCSV> [dossier de sortie]

Étapes (mêmes effectifs que le journal du projet : 2 830 743 flux au départ, 2 496 544 à la fin) :
  1. retrait des lignes avec valeurs manquantes ou infinies ;
  2. valeurs négatives impossibles ramenées à 0 ;
  3. conversion en float32, puis retrait des doublons exacts ;
  4. retrait des flux identiques portant des étiquettes différentes ;
  5. retrait des variables constantes ou identiques à une autre ;
  6. découpage stratifié sur les 15 étiquettes (graine 42), standardisation ajustée sur le train.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

GRAINE = 42
FAMILLES = {
    "BENIGN": "BENIGN", "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS", "DDoS": "DDoS", "PortScan": "PortScan", "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce", "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack", "Bot": "Bot", "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed"}
ORDRE = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Infiltration", "Heartbleed"]
# -1 est une valeur légitime ici : « fenêtre TCP absente »
NEGATIFS_PERMIS = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}


def charger(dossier):
    fichiers = sorted(Path(dossier).glob("*.csv"))
    if not fichiers:
        sys.exit(f"Aucun CSV dans {dossier}")
    morceaux = []
    for f in fichiers:
        d = pd.read_csv(f, encoding="cp1252", encoding_errors="replace", low_memory=False)
        d.columns = d.columns.str.strip()
        morceaux.append(d)
    df = pd.concat(morceaux, ignore_index=True)
    # « Web Attack ï¿½ Brute Force » devient « Web Attack - Brute Force »
    df["Label"] = df["Label"].str.strip().str.replace(r"^Web Attack\W+(?=\w)", "Web Attack - ", regex=True)
    df["Label"] = df["Label"].str.replace(r"^Web Attack - .*?(Brute Force|XSS|Sql Injection)$",
                                          r"Web Attack - \1", regex=True)
    inconnues = set(df["Label"].dropna()) - set(FAMILLES)
    if inconnues:
        sys.exit(f"Étiquettes inconnues : {inconnues}")
    return df


def nettoyer(df):
    X = [c for c in df.columns if c != "Label"]
    journal = []

    def noter(etape, raison, avant, apres):
        journal.append({"Étape": etape, "Raison": raison, "Lignes supprimées": avant - apres,
                        "Lignes restantes": apres})

    n = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    noter("NaN / infinis", "Division par une durée nulle", n, len(df))

    colonnes = [c for c in X if c not in NEGATIFS_PERMIS]
    df[colonnes] = df[colonnes].clip(lower=0)
    noter("Valeurs négatives", "Artefacts de capture ramenés à 0", len(df), len(df))

    df[X] = df[X].astype(np.float32)          # avant la recherche des doublons, sinon des flux deviennent égaux après
    n = len(df)
    df = df.drop_duplicates()
    noter("Doublons exacts", "Évite la fuite entre train et test", n, len(df))

    n = len(df)
    df = df[~df.duplicated(subset=X, keep=False)]     # après l'étape 3, un doublon restant a une autre étiquette
    noter("Conflits d'étiquette", "Flux ambigus, impossibles à apprendre", n, len(df))

    constantes = [c for c in X if df[c].nunique() <= 1]
    reste = [c for c in X if c not in constantes]
    empreintes, doubles = {}, []
    for c in reste:
        cle = pd.util.hash_pandas_object(df[c], index=False).sum()
        jumelle = next((a for a in empreintes.get(cle, []) if np.array_equal(df[a], df[c])), None)
        if jumelle:
            doubles.append(c)
        else:
            empreintes.setdefault(cle, []).append(c)
    df = df.drop(columns=constantes + doubles).reset_index(drop=True)
    print(f"Variables retirées : {len(constantes)} constantes, {len(doubles)} identiques à une autre")
    return df, pd.DataFrame(journal)


def main(source, sortie="processed"):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    brut = charger(source)
    n_brut = len(brut)
    df, journal = nettoyer(brut)
    del brut
    variables = [c for c in df.columns if c != "Label"]
    ids = {l: i for i, l in enumerate(sorted(FAMILLES))}
    ids_fam = {f: i for i, f in enumerate(ORDRE)}
    df["Label_id"] = df["Label"].map(ids)
    df["Label_category"] = df["Label"].map(FAMILLES)
    df["Label_category_id"] = df["Label_category"].map(ids_fam)
    df["Label_binary"] = (df["Label"] != "BENIGN").astype(int)

    train, reste = train_test_split(df, test_size=0.30, stratify=df["Label"], random_state=GRAINE)
    val, test = train_test_split(reste, test_size=0.50, stratify=reste["Label"], random_state=GRAINE)
    echelle = StandardScaler().fit(train[variables])
    for nom, d in [("train", train), ("val", val), ("test", test)]:
        d.reset_index(drop=True).to_parquet(sortie / f"{nom}.parquet")
        s = d.copy()
        s[variables] = echelle.transform(d[variables]).astype(np.float32)
        s.reset_index(drop=True).to_parquet(sortie / f"{nom}_scaled.parquet")

    journal.to_csv(sortie / "journal_nettoyage.csv", index=False, encoding="utf-8-sig")
    meta = {"n_lignes_initiales": n_brut, "n_lignes_nettoyees": len(df), "features": variables, "label_ids": ids,
            "category_ids": ids_fam, "label_to_category": FAMILLES, "seed": GRAINE,
            "split": "70/15/15 stratifié sur Label (15 classes)",
            "taille_ensembles": {"train": len(train), "val": len(val), "test": len(test)}}
    (sortie / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(journal.to_string(index=False))
    print("Ensembles :", meta["taille_ensembles"], "|", len(variables), "variables")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
