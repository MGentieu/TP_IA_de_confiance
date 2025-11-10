import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Tuple, List
import warnings

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

import numpy as np
from typing import Dict, Tuple, List
from sklearn.ensemble import RandomForestRegressor

# ---------- Étape 1 : configuration & entraînement minimal ----------

def make_rf_config(n_estimators=200, max_depth=20, min_samples_leaf=5, seed=0):
    """
    Construit un dict d'hyperparamètres standardisés pour le RF.
    (Utile pour fixer un contrat reproductible dans le TP.)
    """
    return dict(n_estimators=n_estimators,max_depth=max_depth,min_samples_leaf=min_samples_leaf,bootstrap=True,random_state=seed,n_jobs=-1,)

def fit_rf(Xtr: np.ndarray, ytr: np.ndarray,params) -> RandomForestRegressor:
    """
    Entraîne un RandomForestRegressor avec :
      - bootstrap=True
      - n_estimators, max_depth, min_samples_leaf paramétrables
      - random_state=seed, n_jobs=-1
    Retourne le modèle entraîné.
    """
    # --- Début de votre code ---
    rf = RandomForestRegressor(**params)
    rf.fit(Xtr, ytr)
    return rf


# ---------- Étape 2 : id de feuilles pour un arbre donné ----------

def get_leaf_ids_for_tree(estimator, X: np.ndarray) -> np.ndarray:
    """
    À COMPLÉTER :
    Retourne les ids de feuilles visitées par X dans 'estimator'.
    Indice : utiliser estimator.apply(X)  -> shape (n_samples,)
    Code attendu :
    """
    #leaf_ids = A compléter : faire appel à la fonction apply de du tree estimator pour connaitre dans quelle feuille tombe chaque sample
    return leaf_ids
    raise NotImplementedError("Compléter get_leaf_ids_for_tree")

# ---------- Étape 2 : id de feuilles pour un arbre donné ----------

def inspect_leaf(X: np.ndarray, y: np.ndarray, leaf_ids: np.ndarray, leaf_id: int):
    """
    À COMPLÉTER :
    Retourne pour une leaf donnée :
      - stats : (mean, var, count)
      - X_leaf, y_leaf : points tombés dans cette feuille
    """
    # récupérer les indices appartenant à la feuille
    #idx = A compléter : récuperer les indices des éléments qui sont tombé dans la leaf leaf_id en utilisant la fonction np.where
    

    # points de la feuille
    #X_leaf = A compléter : selectionner les features X des éléments idx
    #y_leaf = A compléter : selectionner les tragets y des éléments idx

    # stats (même logique que compute_leaf_stats_from_ids)
    #count = compter le nombre d'élement tombé dans la leaf
    #mean = calculer leurs moyenne
    #var  = calculer leurs variance

    return (mean, var, count), X_leaf, y_leaf

# ---------- Étape 3 : stats intra-feuille (moyenne, variance, effectif) ----------

def compute_leaf_stats_from_ids(y: np.ndarray, leaf_ids: np.ndarray) -> Dict[int, Tuple[float, float, int]]:
    """
    À COMPLÉTER :
    Agrège les statistiques pour chaque leafs de leafs_ids

    """
    stats = {}
    # Pour chaque feuille
    for lid in np.unique(leaf_ids):
        (mean, var, count), _, _ # A completer : faire appelle à la fonction inspect_leaf pour récupérer la moyenne et la variance.
        stats[int(lid)] = (mean, var, count)
    return stats
    raise NotImplementedError("Compléter compute_leaf_stats_from_ids")


def leaf_stats_for_tree_step(estimator, X_tr: np.ndarray, y_tr: np.ndarray) -> Dict[int, Tuple[float, float, int]]:
    """
    À COMPLÉTER :
    Récupère les statistiques de chaque leafs d'un arbre (estimator)
    """

    #leaf_ids = : A completer : Utiliser la fonction get_leaf_ids_for_tree sur l'estimateur pour récuperer toutes les feuilles
    #dict_stats = : A completer : Utiliser la fonction compute_leaf_stats_from_ids sur toutes les feuilles 
    return dict_stats


# ---------- Étape 4 : stats pour toutes les arbres ----------

def build_per_tree_leaf_stats(rf: RandomForestRegressor, X_tr: np.ndarray, y_tr: np.ndarray):
    """
    À COMPLÉTER :
    Boucle sur rf.estimators_ et appelle leaf_stats_for_tree_step.
    """
    #list_dict_stats = A completer appliquer la fonction leaf_stats_for_tree_step pour chaque arbre du random forest
    return list_dict_stats
    raise NotImplementedError("Compléter build_per_tree_leaf_stats")


# ---------- Étape 5 : prédiction locale d'un arbre (μ_t, σ²_ale_t) ----------

def predict_one_tree_local(estimator, stats_t: Dict[int, Tuple[float, float, int]], X_new: np.ndarray):
    """
    À COMPLÉTER :
    Pour sample de X_new, récupere la feuille, puis (mean, var) dans stats_t.
    Retour : mu_t (n,), var_ale_t (n,)
    """
    #leaf_ids = : A completer on récupère les indices des éléments dans lequel est tombé chaque sample de X_new avec la fonction estimator.apply()
    mu_t = np.zeros(X_new.shape[0])
    var_ale_t = np.zeros(X_new.shape[0])
    #pred_fallback = A completer : on récupère la prédiction des samples avec la méthode predict

    # Pour chaque indices de feuilles de chaque sample
    for i, lid in enumerate(leaf_ids):
        if int(lid) in stats_t:
            # Si la feuille est dans le dictionnaire de stat de feuille.
            
            #m, v, c = A completer : recupérer la moyenne,variance,count stocké dans stats_t
            mu_t[i] = m
            var_ale_t[i] = v
        else:
            mu_t[i] = pred_fallback[i]
            var_ale_t[i] = 0.0
    return mu_t, var_ale_t
    raise NotImplementedError("Compléter predict_one_tree_local")


# ---------- Étape 6 : agrégation inter-arbres (μ, Var_ale, Var_epi, Var_tot) ----------

def aggregate_across_trees(mu_mat: np.ndarray, var_ale_mat: np.ndarray):
    """
    À COMPLÉTER :
    Aggrege les statistiques entre arbres d'une forets
    """
    #mu_mean = A completer : faire la moyenne par sample des prédictions de chaque arbre stocké dans le matrice mu_mat
    #var_ale = A completer : faire la moyenne par sample des variance de chaque arbre pour chaque élément stocké dans var_ale_mat
    #var_epi = A completer : faire la variance par sample des moyennes de chaque arbre pour chaque élément stocké dans mu_mat
    #var_tot = A completer : Additioné la variance aleatoric et epistemic.
    return mu_mean, var_ale, var_epi, var_tot
    raise NotImplementedError("Compléter aggregate_across_trees")


# ---------- Étape 7 : wrapper 'prédire avec UQ' en s'appuyant sur 5 & 6 ----------

def predict_with_uncertainty(rf: RandomForestRegressor,
                             per_tree_stats: List[Dict[int, Tuple[float, float, int]]],
                             X_new: np.ndarray):
    """
    À COMPLÉTER :
    Realise la prevision avec uncertitude en exploitant le modèle et la liste précalculer de dictionaires de statisiques de chaques feuilles de chaques arbres de la forêt.
    Retour : mu_mean, var_ale, var_epi, var_tot, mu_mat, var_ale_mat
    """
    T = len(rf.estimators_)
    n = X_new.shape[0]
    mu_mat = np.zeros((n, T))
    var_ale_mat = np.zeros((n, T))

    # Pour chaque arbre : 
    for t, est in enumerate(rf.estimators_):
        #mu_t, var_t = A completer : utiliser predict_one_tree_local sur l'estimateur est en lui fournissant sont dictionnaire de stats contenue dans per_tree_stats
        mu_mat[:, t] = mu_t
        var_ale_mat[:, t] = var_t
    # mu_mean, var_ale, var_epi, var_tot = A completer :  utiliser la fonction d'aggregation inter arbre : aggregate_across_trees
    return mu_mean, var_ale, var_epi, var_tot, mu_mat, var_ale_mat

# ---------- Étape 10 : évaluation de couverture ----------

def predictive_interval_coverage(y_true: np.ndarray, mu: np.ndarray, var_tot: np.ndarray, alpha: float = 0.05):
    """
    Calcule la couverture empirique de l'intervalle prédictif (1-alpha)
    basé sur mu ± z * sqrt(var_tot), z ~ 1.96 pour alpha=0.05.
    Retour : coverage in [0,1], (lower, upper)
    """
    from scipy.stats import norm
    z = float(norm.ppf(1 - alpha/2))
    std = np.sqrt(np.maximum(var_tot, 0.0))
    lower = mu - z * std
    upper = mu + z * std
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))
    return coverage, lower, upper