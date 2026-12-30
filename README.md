# Détection d'intrusion : quatre façons de combiner les modèles

[English version](README.en.md)

**Cascade, vote, stacking ou boosting : à modèles égaux, laquelle manque le moins d'attaques ? Le boosting réduit les attaques manquées de 19 % par rapport au meilleur modèle seul, au prix de 36 fausses alertes de plus sur 310 731 flux normaux.**

![Les modèles de base et les quatre architectures comparées](figures/architectures.png)

## Le problème

Un système de détection d'intrusion a deux façons de se tromper : manquer une attaque, ou alerter pour rien. La première coûte en général plus cher. Ce projet compare quatre méthodes d'ensemble sur ces deux erreurs, avec les mêmes modèles, les mêmes données et la même règle de décision.

## La démarche

1. **Données** : CICIDS2017, 2 496 544 flux réseau après nettoyage, neuf classes (trafic normal et huit familles d'attaques).
2. **Trois familles de modèles** : K-Means (non supervisé), forêt aléatoire (supervisé) et CNN-LSTM (apprentissage profond).
3. **Une idée simple et payante** : la distance d'un flux aux groupes de trafic normal trouvés par K-Means devient une variable de la forêt. Ses erreurs baissent de 17 %.
4. **Quatre ensembles** comparés sur 374 482 flux de test, jamais utilisés pour les réglages.

## Les résultats

| Méthode | Attaques manquées | Fausses alertes | F1 détection | F1 macro, 9 classes |
|---|---|---|---|---|
| Référence : forêt + K-Means | 112 | **108** | **0,9983** | 0,883 |
| Cascade | 112 | **108** | **0,9983** | 0,878 |
| Vote pondéré | 112 | 114 | 0,9982 | 0,883 |
| Stacking | 100 | 125 | 0,9982 | 0,888 |
| **Boosting (retenu)** | **91** | 144 | 0,9982 | **0,899** |

*Entraînement complet sur 1 747 580 flux. Source : [rapport du projet](rapport/rapport.pdf).*

Les quatre méthodes ont le même F1 de détection à 0,0001 près. Elles se distinguent par le **type** d'erreur, et c'est ce qui a guidé le choix : le boosting fait réapprendre au second modèle les flux que le premier a mal classés.

## Les limites

- L'avance du boosting en F1 macro vient surtout d'un seul flux d'Infiltration : elle n'est pas statistiquement établie.
- La famille Bot reste mal reconnue (F1 de 0,78 à 0,81).
- Le découpage est aléatoire : les scores seraient plus bas sur un autre réseau.
- 59 flux du test (0,016 %) ont un jumeau dans l'entraînement. Le rapport indique qu'il n'y en a aucun ; cette vérification a été faite après sa remise.

## Le code de ce dépôt

Le code est une **réécriture faite d'après le rapport**, plus courte et testée. Les tests vérifient notamment que les formules du boosting redonnent les valeurs publiées (α₁ = 4,65, et 33 % du poids final pour le second modèle).

Le notebook est exécuté sur un échantillon de 150 000 flux d'entraînement, sans carte graphique. **Ses chiffres diffèrent donc de ceux du tableau**, qui viennent de l'entraînement complet. Sur cet échantillon, l'avantage du boosting n'est pas reproduit : il manque 278 attaques, contre 201 pour la référence. Le CNN-LSTM, qui compte pour un tiers de sa décision, a besoin de plus de données. Le notebook compare les deux situations.

Quelques détails du réseau absents du rapport, comme la taille des filtres, ont été choisis lors de la réécriture.

## Lancer le projet

1. Télécharger `MachineLearningCSV.zip` depuis la [page officielle de CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) et l'extraire dans `donnees_brutes/`.
2. Lancer :

```bash
pip install -r requirements.txt
python preparer_donnees.py donnees_brutes
jupyter notebook ids_quatre_ensembles.ipynb
python -m pytest tests          # sans les données
```

Pour l'entraînement complet, mettre `N_ENTRAINEMENT = None` dans le notebook (carte graphique conseillée).

## Contenu

| Élément | Rôle |
|---|---|
| `ids_quatre_ensembles.ipynb` | Expérience complète, avec les sorties sur l'échantillon |
| `ids_ensemble.py` | Modèles de base, quatre ensembles, règle de décision |
| `preparer_donnees.py` | Nettoyage, découpage et standardisation |
| `tests/` | 8 tests sur les formules et les cas limites |
| `rapport/rapport.pdf` | Rapport complet du projet |
| `figures/` | Schéma, figures du rapport et de l'échantillon |

## Contexte

Projet réalisé en équipe de quatre, cours CYB6063, Université du Québec en Outaouais, automne 2026. J'ai participé à toutes les étapes : dans l'équipe, chacun a travaillé sur l'ensemble du projet pour en maîtriser toute la chaîne.

**Compétences :** Python, PyTorch, scikit-learn, CNN-LSTM, boosting (SAMME), stacking, K-Means, classes déséquilibrées, tests unitaires, cybersécurité.
