"""Briques de l'IDS : modèles de base, quatre méthodes d'ensemble et règle de décision commune.

Conventions : la classe 0 est le trafic normal (BENIGN) ; toute matrice de probabilités P a une ligne
par flux et une colonne par classe.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

EPS = 1e-12


# ------------------------------------------------------------------ K-Means : écart au trafic normal
def choisir_kmeans(X_normal, X_val, attaque_val, ks=(4, 8, 12, 16, 24, 32), graine=42):
    """Ajuste un K-Means par k sur le trafic normal et garde celui qui a la meilleure AUC en validation."""
    essais = {}
    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=graine).fit(X_normal)
        essais[k] = (roc_auc_score(attaque_val, km.transform(X_val).min(axis=1)), km)
    k = max(essais, key=lambda c: essais[c][0])
    return essais[k][1], {c: auc for c, (auc, _) in essais.items()}


def ajouter_distances(km, X):
    """Ajoute aux variables les distances aux centroïdes et la distance au plus proche."""
    D = km.transform(X).astype(np.float32)
    return np.hstack([X, D, D.min(axis=1, keepdims=True)])


# ------------------------------------------------------------------ Random Forest en trois plis
def aligner(P, classes, K):
    """Remet les colonnes dans l'ordre 0..K-1, même si un pli ne contient pas toutes les classes."""
    out = np.zeros((len(P), K))
    out[:, classes] = P
    return out


def foret_hors_echantillon(X, y, autres, K, plis=3, arbres=100, graine=42):
    """Entraîne une forêt par pli. Renvoie les prédictions hors échantillon de X et,
    pour chaque ensemble de `autres`, la moyenne des prédictions des forêts."""
    hors = np.zeros((len(X), K))
    moyennes = [np.zeros((len(A), K)) for A in autres]
    decoupe = StratifiedKFold(plis, shuffle=True, random_state=graine)
    for i_app, i_hors in decoupe.split(X, y):
        rf = RandomForestClassifier(n_estimators=arbres, max_features="sqrt", class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=graine).fit(X[i_app], y[i_app])
        hors[i_hors] = aligner(rf.predict_proba(X[i_hors]), rf.classes_, K)
        for M, A in zip(moyennes, autres):
            M += aligner(rf.predict_proba(A), rf.classes_, K) / plis
    return hors, moyennes


# ------------------------------------------------------------------ CNN-LSTM
class CNNLSTM(nn.Module):
    """Deux convolutions 1D (64 et 128 filtres), un LSTM bidirectionnel (128 unités par sens), une couche dense."""

    def __init__(self, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.sortie = nn.Linear(256, n_classes)

    def forward(self, x):
        z = self.conv(x.unsqueeze(1)).transpose(1, 2)
        _, (h, _) = self.lstm(z)
        return self.sortie(torch.cat([h[-2], h[-1]], dim=1))


def predire(modele, X, lot=8192):
    modele.eval()
    appareil = next(modele.parameters()).device
    with torch.no_grad():
        return np.vstack([torch.softmax(modele(torch.as_tensor(X[i:i + lot]).to(appareil)), 1).cpu().numpy()
                          for i in range(0, len(X), lot)]).astype(np.float64)


def entrainer_cnn_lstm(X, y, X_val, y_val, K, poids_flux=None, epoques=10, patience=2, lot=2048, graine=42):
    """AdamW, entropie croisée pondérée par 1/√effectif, arrêt anticipé sur le F1 macro de validation.
    Avec `poids_flux`, les flux de chaque époque sont tirés selon ces poids (étape de boosting)."""
    torch.manual_seed(graine)
    alea = np.random.default_rng(graine)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele = CNNLSTM(K).to(appareil)
    effectifs = np.bincount(y, minlength=K)
    w = np.where(effectifs > 0, 1 / np.sqrt(np.maximum(effectifs, 1)), 0)
    perte = nn.CrossEntropyLoss(torch.tensor(w / w[w > 0].mean(), dtype=torch.float32, device=appareil))
    opt = torch.optim.AdamW(modele.parameters(), lr=1e-3)
    meilleur, etat, attente, historique = -1.0, None, 0, []
    for _ in range(epoques):
        ordre = (alea.permutation(len(X)) if poids_flux is None
                 else alea.choice(len(X), len(X), p=poids_flux / poids_flux.sum()))
        modele.train()
        for i in range(0, len(ordre), lot):
            b = ordre[i:i + lot]
            opt.zero_grad()
            perte(modele(torch.as_tensor(X[b]).to(appareil)), torch.as_tensor(y[b]).to(appareil)).backward()
            opt.step()
        score = f1_score(y_val, predire(modele, X_val).argmax(1), average="macro", zero_division=0)
        historique.append(score)
        if score > meilleur:
            meilleur, etat, attente = score, copy.deepcopy(modele.state_dict()), 0
        else:
            attente += 1
            if attente > patience:
                break
    modele.load_state_dict(etat)
    return modele, historique


# ------------------------------------------------------------------ Quatre méthodes d'ensemble
def cascade(P1, P2_attaque):
    """Étage 1 : normal ou attaque. Étage 2 : famille d'attaque. P(c) = P1(attaque) x P2(c)."""
    P = np.empty((len(P1), P2_attaque.shape[1] + 1))
    P[:, 0] = P1[:, 0]
    P[:, 1:] = (1 - P1[:, 0])[:, None] * P2_attaque
    return P


def vote_pondere(P1, P2, w):
    return w * P1 + (1 - w) * P2


def entrainer_stacking(P1_val, P2_val, y_val):
    """Régression logistique multinomiale sur les log-probabilités, apprise sur la validation (blending)."""
    Z = np.log(np.clip(np.hstack([P1_val, P2_val]), 1e-6, 1))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Z, y_val)


def predire_stacking(meta, P1, P2, K):
    P = meta.predict_proba(np.log(np.clip(np.hstack([P1, P2]), 1e-6, 1)))
    return aligner(P, meta.classes_, K)


def alpha_samme(erreur, K, nu=0.5):
    """Poids d'un modèle dans AdaBoost SAMME (Zhu et al., 2009), avec taux d'apprentissage nu."""
    erreur = np.clip(erreur, EPS, 1 - EPS)
    return nu * (np.log((1 - erreur) / erreur) + np.log(K - 1))


def poids_boosting(mal_classe, alpha):
    """Multiplie par exp(alpha) le poids des flux mal classés, puis normalise."""
    w = np.where(mal_classe, np.exp(alpha), 1.0)
    return w / w.sum()


def combiner_boosting(P1, P2, a1, a2):
    return (a1 * P1 + a2 * P2) / (a1 + a2)


# ------------------------------------------------------------------ Règle de décision commune
def choisir_seuil(P_val, attaque_val):
    """Seuil sur 1 - P(BENIGN) qui maximise le F1 de détection en validation."""
    precision, rappel, seuils = precision_recall_curve(attaque_val, 1 - P_val[:, 0])
    f1 = 2 * precision * rappel / np.maximum(precision + rappel, EPS)
    return float(seuils[f1[:-1].argmax()])


def decider(P, seuil):
    """Normal si la probabilité d'attaque est sous le seuil, sinon famille d'attaque la plus probable."""
    return np.where(1 - P[:, 0] < seuil, 0, 1 + P[:, 1:].argmax(axis=1))
