"""Vérifie les formules d'ensemble, y compris contre les valeurs publiées dans le rapport."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ids_ensemble as ids

N_TRAIN, N_ERREURS, K = 1_747_580, 1_279, 9


def test_alpha_samme_retrouve_le_rapport():
    assert ids.alpha_samme(N_ERREURS / N_TRAIN, K) == pytest.approx(4.65, abs=0.005)


def test_les_flux_mal_classes_recoivent_7_pourcent_du_poids():
    faux = np.zeros(N_TRAIN, bool)
    faux[:N_ERREURS] = True
    w = ids.poids_boosting(faux, ids.alpha_samme(N_ERREURS / N_TRAIN, K))
    assert w.sum() == pytest.approx(1)
    assert w[faux].sum() == pytest.approx(0.07, abs=0.005)


def test_poids_du_second_modele():
    P1, P2 = np.eye(2)[[0]], np.eye(2)[[1]]
    assert ids.combiner_boosting(P1, P2, 4.65, 2.34)[0, 1] == pytest.approx(0.33, abs=0.01)


def test_cascade_donne_une_distribution_et_garde_la_detection():
    rng = np.random.default_rng(0)
    P1, P2 = rng.dirichlet(np.ones(K), 50), rng.dirichlet(np.ones(K - 1), 50)
    P = ids.cascade(P1, P2)
    assert np.allclose(P.sum(1), 1)
    assert np.allclose(P[:, 0], P1[:, 0])


def test_regle_de_decision():
    P = np.array([[0.9, 0.06, 0.04], [0.6, 0.1, 0.3], [0.1, 0.8, 0.1]])
    assert ids.decider(P, 0.3).tolist() == [0, 2, 1]


def test_seuil_separe_des_scores_separables():
    P = np.array([[0.99, 0.01], [0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    y = np.array([0, 0, 1, 1])
    assert (ids.decider(P, ids.choisir_seuil(P, y)) == y).all()


def test_aligner_complete_les_classes_absentes():
    P = ids.aligner(np.array([[0.4, 0.6]]), np.array([0, 2]), 3)
    assert P.tolist() == [[0.4, 0.0, 0.6]]


def test_dimensions_du_cnn_lstm():
    assert ids.CNNLSTM(K)(torch.zeros(4, 65)).shape == (4, K)
