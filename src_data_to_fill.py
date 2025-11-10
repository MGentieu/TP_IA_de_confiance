# =============================================
#  PERTURBATIONS DE DONNÉES — À COMPLÉTER
# =============================================

from sklearn.model_selection import train_test_split
from src_model import predictive_interval_coverage
import numpy as np

def _standard_split(X, y, test_size: float = 0.2, split_seed: int = 0):
    """
    quel que soit l’ordre de train_test_split.
    """

    # A completer : Appelle à la fonction train_test_split

    return X_train, y_train, X_test, y_test


def _apply_noise_general(
    X: np.ndarray,
    y_clean: np.ndarray,
    noiseX: bool = False,
    noiseY: bool = True,
    # paramètres bruit Y
    sigmaY: float = None,# homosc.
    sigmaHet: float = None, slope: float = None,   # hétérosc.
    # paramètres bruit X
    sigmaX: float = 0.05,
    noise_seed: int = 0):
    """
    Applique bruit gaussien homogène sur X et/ou Y selon noiseX, noiseY.
    Applique bruit gaussien heterogène sur Y conditioné par X (ex : np.abs(X[:,0]) -> plus ou moins fort en fonction de la valeur absolu de X)
    Retourne (X_noisy, y_noisy)
    """
    rng = np.random.RandomState(noise_seed)

    Xn = X.copy()
    yn = y_clean.copy()

    

    # Bruit Y
    if noiseY:
        noise_y = 0
        noise_y_het = 0
        if sigmaY is not None:  
            # noise_y = A completer : Generation du bruit Homoscédastique associé à Y  : utilisez rng.normal avec noiseY
        if sigmaHet is not None:
            #sigma_het = A completer : Generation du bruit Hetéroscédastique associé à Y  : Créer un vecteur de valeurs sigma qui dépendent de la fonction  np.abs(X[:,0]) et de slope
            #noise_y_het =  A completer : Generation du bruit Hetéroscédastique associé à Y : Utilisez la fonction rng.normal avec le vecteur sigma_het
        # Ajoutez a yn le bruit noise_y et noise_y_het
        #yn =  # Ajoutez a yn le bruit noise_y et noise_y_het
    # Bruit X
    if noiseX:
        #noise_x = A completer : Generation du bruit Homoscédastique associé à X : utilisez rng.normal avec sigmaX
        #Xn = Xn + noise_x
    return Xn, yn

from typing import Callable, Optional, Tuple

def make_removal_mask_global(n: int, keep_ratio: float, seed: int = 0):
    """
    Masque global (homogène) :
    True  -> garder l'observation
    False -> retirer (manque d'info)
    """
    # rng = np.random.RandomState(seed)
    # mask = générer un vecteur aléatoire (rng.rand) de taille n, et transformé le en max true false a ayant keep_ratio% de true
    return mask


def make_removal_mask_local(
    X: np.ndarray,
    center: float = 0.0,
    width: float = 1.0,
    keep_ratio: float = 0.3,
    seed: int = 0):
    """
    Masque local avec contrôle du pourcentage retiré.
    
    - On identifie la zone |x-center| <= width
    - On garde aléatoirement une proportion keep_ratio de la zone locale.
    
    Retourne un vecteur booléen mask tel que:
      True  -> garder l'échantillon
      False -> retirer l'échantillon
    """
    rng = np.random.RandomState(seed)
    
    x = X[:, 0]

    # indices dans la fenêtre locale
    local_idx = np.where(np.abs(x - center) <= width)[0]
    n_local = len(local_idx)
    # n_remove = a  completer : determiné le nombre de données de la fenêtre local à retirer pour conservé keep_ratio élément.
    n_pick = min(n_local, n_remove)

    # choisir aléatoirement parmi la zone locale
    #remove_idx = a  completer :  créer un mask à appliquer en choissant n_pick élement parmis les local_idx avec la fonction rng.choice
    # masque final (True = garder)
    mask = np.ones(len(x), dtype=bool)
    mask[remove_idx] = False
    return mask




def remove_points(X, y,mode="global",keep_ratio=0.5,center=0.0, width=1.0,prob_fn=None,remove_seed=0):
    """
    Interface unifiée pour créer des retraits épistémiques.
    """
    n = len(X)
    if mode == "global":
        mask = make_removal_mask_global(n, keep_ratio, remove_seed)
    elif mode == "local":
        mask = make_removal_mask_local(X, center, width, keep_ratio)
    else:
        raise ValueError(f"Mode inconnu : {mode}")

    return X[mask], y[mask]

######################################################################################################

def perturb_baseline_split(X: np.ndarray, y: np.ndarray,test_size: float = 0.2, split_seed: int = 0):
    """
    Baseline : ne modifie pas les données, fait juste le split.
    Utile quand y est déjà bruité (jeu d'origine).
    """
    Xtr, ytr, Xte, yte = _standard_split(X, y, test_size=test_size, split_seed=split_seed)
    return Xtr, ytr, Xte, yte

def perturb_homoskedastic_noise(X, y_clean,noiseX=False, noiseY=True, sigmaX=0.05,sigmaY=0.3,noise_seed=0,test_size=0.2, split_seed=0):
    Xn, yn = _apply_noise_general(X, y_clean,noiseX=noiseX, noiseY=noiseY, sigmaY=sigmaY, sigmaX=sigmaX, noise_seed=noise_seed)
    return _standard_split(Xn, yn, test_size=test_size, split_seed=split_seed)

def perturb_heteroskedastic_noise(X, y_clean,noiseX=False, noiseY=True, sigmaX=0.05,sigmaY=0.3,sigmaHet=0.1, slope=0.3,noise_seed=0,test_size=0.2, split_seed=0):
    Xn, yn = _apply_noise_general(X, y_clean, noiseX=noiseX, noiseY=noiseY,sigmaX=sigmaX,sigmaY=sigmaY,sigmaHet=sigmaHet,slope=slope,noise_seed=noise_seed)
    return _standard_split(Xn, yn, test_size=test_size, split_seed=split_seed)

def perturb_epistemic_global(X, y_clean,noiseX=False, noiseY=True,sigmaY=None,sigmaX=0.05,sigmaHet=None,slope=None, noise_seed=0,keep_ratio=0.5, remove_seed=0,test_size=0.2, split_seed=0):
    # bruit
    Xn, yn = _apply_noise_general(X, y_clean,noiseX=noiseX, noiseY=noiseY,sigmaY=sigmaY, sigmaHet=sigmaHet, slope=slope, sigmaX=sigmaX,noise_seed=noise_seed)
    # retrait
    X_sub, y_sub = remove_points(Xn, yn, mode="global", keep_ratio=keep_ratio, remove_seed=remove_seed)
    # split
    return _standard_split(X_sub, y_sub, test_size=test_size, split_seed=split_seed)


def perturb_epistemic_local(X, y_clean,noiseX=False, noiseY=True,sigmaX=0.05, sigmaY=None, sigmaHet=None, slope=None, noise_seed=0,keep_ratio=0.5,center=0.0, width=1.0,test_size=0.2, split_seed=0):
    # bruit
    Xn, yn = _apply_noise_general(X, y_clean,noiseX=noiseX, noiseY=noiseY,sigmaY=sigmaY, sigmaHet=sigmaHet, slope=slope, sigmaX=sigmaX,noise_seed=noise_seed)
    # retrait local
    X_sub, y_sub = remove_points(Xn, yn, mode="local", center=center, width=width,keep_ratio=keep_ratio)
    return _standard_split(X_sub, y_sub, test_size=test_size, split_seed=split_seed)
