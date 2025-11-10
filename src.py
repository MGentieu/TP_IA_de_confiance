# ============================
# source.py — TP UQ avec Random Forest (régression)
# ============================
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Tuple, List

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from src_model import fit_rf,build_per_tree_leaf_stats,predict_with_uncertainty,predictive_interval_coverage

## Visualisation 

def visualize_dataset(
    X: np.ndarray,
    y: np.ndarray,
    y_true_fn=None,
    sigma_fn=None,
    x_grid: np.ndarray | None = None,
    title: str = "Visualisation des données",
    show_sigma_band: bool = True,
    point_size: int = 16,
    alpha_points: float = 0.6,
):
    """
    Visualise un jeu (X, y), optionnellement avec la vraie fonction f(x)
    et un bandeau d'hétéroscédasticité (±2*sigma(x)).

    Paramètres
    ----------
    X, y : données (X: (n,1), y: (n,))
    y_true_fn : callable x->f(x) pour tracer la courbe de vérité terrain si dispo (ex: f_true)
    sigma_fn  : callable x->sigma(x) pour tracer un bandeau ±2*sigma autour de f(x)
    x_grid    : grille pour les courbes (sinon auto: linspace de min(X) à max(X))
    title     : titre du plot
    show_sigma_band : si True et si (y_true_fn & sigma_fn) fournis, trace le bandeau ±2*sigma
    point_size, alpha_points : style des points

    Remarques
    ---------
    - Aucune dépendance à scikit-learn ici; purement visuel.
    - Compatible avec n’importe quelles données 1D (X.shape[1]==1).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    X = np.asarray(X).reshape(-1, 1)
    y = np.asarray(y).reshape(-1)

    if x_grid is None:
        x_min, x_max = float(np.min(X)), float(np.max(X))
        x_pad = 0.05 * (x_max - x_min + 1e-9)
        x_grid = np.linspace(x_min - x_pad, x_max + x_pad, 400).reshape(-1, 1)

    plt.figure(figsize=(9, 4.8))
    plt.scatter(X[:, 0], y, s=point_size, alpha=alpha_points, label="Données", zorder=5)

    if y_true_fn is not None:
        f_vals = y_true_fn(x_grid[:, 0])
        plt.plot(x_grid[:, 0], f_vals, lw=2.2, label="f(x) (vérité)", zorder=10)

        if sigma_fn is not None and show_sigma_band:
            sig = sigma_fn(x_grid[:, 0])
            upper = f_vals + 2.0 * sig
            lower = f_vals - 2.0 * sig
            plt.fill_between(
                x_grid[:, 0], lower, upper,
                alpha=0.15, label="±2 σ(x) (attendu)", zorder=0
            )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.legend(loc="best")
    plt.show()


def visualize_train_test_split(
    Xtr: np.ndarray, ytr: np.ndarray,
    Xte: np.ndarray, yte: np.ndarray,
    y_true_fn=None, sigma_fn=None,
    x_grid: np.ndarray | None = None,
    title: str = "Train/Test split",
    show_sigma_band: bool = True,
    xlim=None, ylim=None,   # <-- AJOUT
):
    import numpy as np
    import matplotlib.pyplot as plt

    if x_grid is None:
        x_min = float(min(np.min(Xtr), np.min(Xte)))
        x_max = float(max(np.max(Xtr), np.max(Xte)))
        x_pad = 0.05 * (x_max - x_min + 1e-9)
        x_grid = np.linspace(x_min - x_pad, x_max + x_pad, 400).reshape(-1, 1)

    plt.figure(figsize=(9, 4.8))
    plt.scatter(Xtr[:, 0], ytr, s=16, alpha=0.7, label="Train", zorder=5)
    plt.scatter(Xte[:, 0], yte, s=20, alpha=0.9, marker="x", label="Test", zorder=6)

    if y_true_fn is not None:
        f_vals = y_true_fn(x_grid[:, 0])
        plt.plot(x_grid[:, 0], f_vals, lw=2.2, label="f(x) (vérité)", zorder=10)

        if sigma_fn is not None and show_sigma_band:
            sig = sigma_fn(x_grid[:, 0])
            upper = f_vals + 2.0 * sig
            lower = f_vals - 2.0 * sig
            plt.fill_between(
                x_grid[:, 0], lower, upper,
                alpha=0.15, label="±2 σ(x) (attendu)", zorder=0
            )

    plt.xlabel("x"); plt.ylabel("y"); plt.title(title); plt.legend(loc="best")

    # <-- APPLIQUER LES LIMITES ICI, AVANT show()
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------
# 0) Génération de données jouets et outils généraux
# ------------------------------------------------------

def f_true(x: np.ndarray) -> np.ndarray:
    """Fonction cible (lissée, non-linéaire)."""
    return np.sin(x) + 0.5*np.cos(2*x)

def sigma_hetero(x: np.ndarray, sigma0: float = 0.2, slope: float = 0.3) -> np.ndarray:
    """Écart-type hétéroscédastique : croît avec |x|."""
    x = np.asarray(x).reshape(-1)
    return sigma0 + slope*np.abs(x)

def make_base_dataset(
    n: int = 400,
    low: float = -4.0,
    high: float = 4.0,
    seed: int = 42,
    *,
    noiseY: bool = True,       # comme chez les élèves
    noiseX: bool = False,      # optionnel (rarement utile ici)
    sigmaY: float = None,      # bruit homoscédastique si fourni
    sigma0: float = 0.1,       # bruit de base en hétéro
    slope: float = 0.3         # pente de l'hétéro
):
    """
    Jeu de données de base cohérent avec les perturbations des élèves.
    - X ~ Uniform(low, high)
    - y = f_true(X) + bruit gaussien optionnel
    - bruit homoscédastique si sigmaY est donné
    - bruit hétéroscédastique sinon (sigma0 + slope*|x|)
    """
    rng = np.random.RandomState(seed)
    # 1) Tirage des X
    X = rng.uniform(low, high, size=(n, 1))
    # 2) Vraie fonction
    y_clean = f_true(X[:, 0])
    # 3) Ajout du bruit (aligné avec les méthodes étudiantes)
    if noiseY:
        if sigmaY is not None:
            # Homoscédastique
            noise = rng.normal(0.0, sigmaY, size=n)
        else:
            # Hétéroscédastique
            sigma_x = sigma0 + slope * np.abs(X[:, 0])
            noise = rng.normal(0.0, sigma_x, size=n)
    else:
        noise = 0.0
    y = y_clean + noise
    # 4) Optionnel : bruit sur X comme dans perturbs
    if noiseX:
        X = X + rng.normal(0.0, sigma0, size=X.shape)
    return X, y


def train_test_split_base(X, y, test_size: float = 0.2, seed: int = 0):
    return train_test_split(X, y, test_size=test_size, random_state=seed)


# ------------------------------------------------------
# 2) Perturbations de données (bruits & retraits)
# ------------------------------------------------------

def add_noise_homoskedastic(y_clean: np.ndarray, sigma: float = 0.3, seed: int | None = None):
    """Bruit aléatorique homoscédastique : N(0, sigma^2)."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    return y_clean + rng.normal(scale=sigma, size=y_clean.shape)

def add_noise_heteroskedastic(X: np.ndarray, y_clean: np.ndarray, sigma0: float = 0.15, slope: float = 0.25, seed: int | None = None):
    """Bruit aléatorique hétéroscédastique : sigma(x) = sigma0 + slope*|x|."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    sig = sigma0 + slope*np.abs(X.squeeze())
    return y_clean + rng.normal(scale=sig, size=y_clean.shape)

def remove_points_uniform(X: np.ndarray, y: np.ndarray, keep_ratio: float = 0.5, seed: int | None = None):
    """Retire uniformément une fraction 1-keep_ratio des points."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    n = len(X)
    keep = rng.rand(n) < keep_ratio
    return X[keep], y[keep]

def remove_points_window(X: np.ndarray, y: np.ndarray, x_center: float = 0.0, width: float = 1.0):
    """Retire les points dont x ∈ [x_center - width, x_center + width]."""
    x = X.squeeze()
    mask = (x < (x_center - width)) | (x > (x_center + width))
    return X[mask], y[mask]

# ------------------------------------------------------
# 3) Visualisation & pipeline d’exécution
# ------------------------------------------------------

def plot_with_epistemic_color(x_grid: np.ndarray,
                              mu: np.ndarray,
                              var_epi: np.ndarray,
                              var_tot: np.ndarray | None = None,
                              title: str = ""):
    """Trace la prédiction moyenne et colorie chaque point par l'incertitude épistémique (vert→rouge)."""
    v = np.maximum(var_epi, 0.0)
    v_norm = (v - np.min(v)) / (np.max(v) - np.min(v) + 1e-12)

    plt.figure(figsize=(9, 4.8))
    sc = plt.scatter(x_grid.squeeze(), mu, c=v_norm, cmap='RdYlGn_r', s=12, label="Prédiction (couleur = épistémique)")
    cbar = plt.colorbar(sc)
    cbar.set_label("Épistémique (faible → forte)")

    if var_tot is not None:
        std = np.sqrt(np.maximum(var_tot, 0.0))
        plt.fill_between(
            x_grid.squeeze(), mu - 1.96*std, mu + 1.96*std,
            alpha=0.15, label="±1.96σ (total)"
        )

    plt.title(title)
    plt.xlabel("x"); plt.ylabel("y"); plt.legend(loc="best")
    plt.tight_layout(); plt.show()

def plot_results_with_test(
    x_grid: np.ndarray,
    mu: np.ndarray,
    var_epi: np.ndarray,
    var_tot: np.ndarray,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    y_true_fn=None,
    title: str = "",
    xlim=None, ylim=None,
    # --- NOUVEAU ---
    color_mode: str = "raw_epi",  # "raw_epi" (ancien) ou "epi_z_test"
    var_epi_test: np.ndarray | None = None,
    z_clip: float = 3.0,
    robust: bool = True,
    log_transform: bool = True,
):
    """
    Visualise :
    - prédiction moyenne (ligne bleue)
    - bande ±1.96 sqrt(var_tot)
    - points train & test
    - fonction vraie (si fournie)
    - couleur de la courbe :
        * "raw_epi"    : min/max normalisés (comme avant)
        * "epi_z_test" : z-score vs distribution des var_epi sur les points TEST
                         (rouge ~ z >= 2)
    """
    # --- Normalisation couleur ---
    if color_mode == "epi_z_test" and (var_epi_test is not None):
        # z-score robuste log-space
        z = zscore_against_reference(
            var_epi, var_epi_test,
            robust=True,
            log_transform=True
        )
        print(z.min(),z.max())
        # seuil visuel p.ex. ±3σ
        z_clip = 4.0          # seuil rouge = 3σ
        z_pos  = np.maximum(z, 0.0)      # on ignore z négatif (pas rouge car incertitude faible)
        v_norm = np.minimum(1.0, z_pos / z_clip)

        cbar_label = "Epistemic z-score vs TEST (±3σ scale)"
        print('yop')
    
    else:
        # fallback (used only if someone forces color_mode="raw_epi")
        v = np.maximum(var_epi, 0.0)
        v_norm = (v - np.min(v)) / (np.max(v) - np.min(v) + 1e-12)
        cbar_label = "Epistemic (min–max)"


    # --- Figure ---
    plt.figure(figsize=(10, 5))
    plt.scatter(Xtr[:,0], ytr, s=2, alpha=0.5, label="Train", zorder=2)
    plt.scatter(Xte[:,0], yte, s=2, marker="x", label="Test", zorder=3)

    if y_true_fn is not None:
        y_true_vals = y_true_fn(x_grid[:,0])
        plt.plot(x_grid[:,0], y_true_vals, lw=2.2, alpha=0.9, label="f(x) (true)", zorder=4,color='black')

    std = np.sqrt(np.maximum(var_tot, 0.0))
    plt.fill_between(x_grid[:,0], mu - 1.96*std, mu + 1.96*std,
                     alpha=0.15, label="IC 95% (variance totale)", zorder=1)

    # ligne moyenne
    plt.plot(x_grid[:,0], mu, color="blue", lw=2.3, label="Prédiction moyenne (RF)", zorder=6)

    # halo violet
    plt.scatter(x_grid[:,0], mu, facecolors='none', edgecolors='blue',
                s=60, linewidths=1.2, zorder=7, label="Halo épistémique")

    # points colorés par incertitude (v_norm issu de la branche choisie)
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=0.0, vmax=1.0)
    sc = plt.scatter(x_grid[:,0], mu, c=v_norm,norm=norm,  cmap="RdYlGn_r",s=22, zorder=8, label="Prediction (couleur)")
    cbar = plt.colorbar(sc)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["0σ", "2σ", "≥4σ"])
    cbar.set_label(f"Incertitude épistémique (0→{z_clip}σ)")

    if xlim is not None: plt.xlim(xlim)
    if ylim is not None: plt.ylim(ylim)

    plt.title(title); plt.xlabel("x"); plt.ylabel("y")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()

@dataclass
class ScenarioConfig:
    name: str
    rf_kwargs: dict

def compute_global_limits(Xtr, ytr, Xte, yte, x_grid, mu, std=None, margin=0.1):
    """
    Calcule les limites globales des axes pour synchroniser les 3 plots.
    std : écart-type total pour élargir la zone (optionnel si disponible)
    margin : ratio pour ajouter un padding esthétique
    """
    # points
    ys = np.concatenate([ytr, yte])
    xs = np.concatenate([Xtr[:, 0], Xte[:, 0]])

    # modèle
    ys = np.concatenate([ys, mu])
    xs = np.concatenate([xs, x_grid[:, 0]])

    # si incertitude disponible, on prend ± 2 std
    if std is not None:
        ys = np.concatenate([ys, mu + 2 * std, mu - 2 * std])

    # limites brutes
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # marge
    dx = (x_max - x_min) * margin
    dy = (y_max - y_min) * margin

    return (x_min - dx, x_max + dx), (y_min - dy, y_max + dy)

def plot_model_basic(x_grid: np.ndarray, mu: np.ndarray, title: str = "",
                     xlim=None, ylim=None):
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(9, 4.6))
    plt.plot(x_grid[:, 0], mu, color="blue", lw=2.3, label="Prédiction moyenne (RF)")
    plt.title(title if title else "Prédiction moyenne (sans autres informations)")
    plt.xlabel("x"); plt.ylabel("y")
    plt.legend(loc="best")

    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)

    plt.tight_layout()
    plt.show()


def run_pipeline(Xtr: np.ndarray, ytr: np.ndarray,
                 x_grid: np.ndarray,
                 scen: ScenarioConfig,
                 Xte: np.ndarray | None = None,
                 yte: np.ndarray | None = None,
                 return_details: bool = False):

    # fallback test set
    if Xte is None or yte is None:
        Xte, yte = Xtr, ytr

    # Fit & UQ
    rf = fit_rf(Xtr, ytr, scen.rf_kwargs)
    per_tree_stats = build_per_tree_leaf_stats(rf, Xtr, ytr)

    # --- Prédictions GRID (pour affichage des courbes) ---
    mu, var_ale, var_epi, var_tot, *_ = predict_with_uncertainty(rf, per_tree_stats, x_grid)
    std = np.sqrt(np.maximum(var_tot, 0.0))

    # --- Prédictions TEST (pour z-score épistémique robuste) ---
    mu_te, var_ale_te, var_epi_te, var_tot_te, *_ = predict_with_uncertainty(rf, per_tree_stats, Xte)
    # Compute global axis limits
    xlim, ylim = compute_global_limits(Xtr, ytr, Xte, yte, x_grid, mu, std)

    # === PLOT 1 — DATA ===
    visualize_train_test_split(
        Xtr, ytr, Xte, yte, y_true_fn=f_true,
        title=f"{scen.name} · Données (train/test)",
        xlim=xlim, ylim=ylim
    )

    # === PLOT 2 — MODEL ONLY ===
    plot_model_basic(
        x_grid, mu,
        title=f"{scen.name} · Prédiction moyenne",
        xlim=xlim, ylim=ylim
    )

    # === PLOT 3 — FULL UQ ===
    plot_results_with_test(
        x_grid, mu, var_epi, var_tot,
        Xtr, ytr, Xte, yte,
        y_true_fn=f_true,
        title=f"{scen.name} · UQ complète (coloration z-score vs TEST)",
        xlim=xlim, ylim=ylim,
        color_mode="epi_z_test",
        var_epi_test=var_epi_te,
        z_clip=3.0,        # clip visuel ; au-delà, même rouge
        robust=True,
        log_transform=True)

    # === METRICS : RMSE + couverture des intervalles ===
    # Train
    mu_tr, _, _, var_tot_tr, *_ = predict_with_uncertainty(rf, per_tree_stats, Xtr)
    rmse_tr = float(np.sqrt(np.mean((ytr - mu_tr)**2)))
    std_tr = np.sqrt(np.maximum(var_tot_tr, 0.0))
    cov_tr, _, _ = predictive_interval_coverage(y_true=ytr, mu=mu_tr, var_tot=var_tot_tr)

    # Test
    mu_te, _, _, var_tot_te, *_ = predict_with_uncertainty(rf, per_tree_stats, Xte)
    rmse_te = float(np.sqrt(np.mean((yte - mu_te)**2)))
    std_te = np.sqrt(np.maximum(var_tot_te, 0.0))
    cov_te, _, _ = predictive_interval_coverage(y_true=yte, mu=mu_te, var_tot=var_tot_te)

    print(f"\n📊 {scen.name} — METRICS")
    print(f"   Train RMSE        : {rmse_tr:.4f}")
    print(f"   Test  RMSE        : {rmse_te:.4f}")
    print(f"   Train coverage 95%: {cov_tr*100:.2f}%")
    print(f"   Test  coverage 95%: {cov_te*100:.2f}%")

    # Résumé
    summary = dict(
        scenario=scen.name,
        ale_mean=float(np.mean(var_ale)),
        epi_mean=float(np.mean(var_epi)),
        epi_share_mean=float(np.mean(var_epi / (var_ale + var_epi + 1e-12))),
        rmse_train=rmse_tr, rmse_test=rmse_te,
        cov_train=cov_tr, cov_test=cov_te,
    )

    if return_details:
        summary["details"] = dict(mu=mu, var_ale=var_ale, var_epi=var_epi, var_tot=var_tot)

    return summary
# ------------------------------------------------------
# 4) Aides pour le TP
# ------------------------------------------------------

def make_reference_splits(n: int = 400, seed_data: int = 42, seed_split: int = 0):
    """Prépare un split réutilisable + versions 'propres' (sans bruit)."""
    X, y = make_base_dataset(n=n, seed=seed_data)
    Xtr, Xte, ytr, yte = train_test_split_base(X, y, test_size=0.2, seed=seed_split)
    y_clean = f_true(X[:, 0])
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split_base(X, y_clean, test_size=0.2, seed=seed_split)
    return (Xtr, Xte, ytr, yte), (Xc_tr, Xc_te, yc_tr, yc_te)

def make_grid(low: float = -4.5, high: float = 4.5, n: int = 400):
    return np.linspace(low, high, n).reshape(-1, 1)

def zscore_against_reference(values: np.ndarray,
                             ref: np.ndarray,
                             robust: bool = True,
                             log_transform: bool = True,
                             eps: float = 1e-12) -> np.ndarray:
    """
    Standardise 'values' par rapport à la distribution 'ref' (z-score).
    - Optionnel: log-transform (stabilise les variances >0)
    - Optionnel: version robuste (médiane + MAD*1.4826)
    Retourne un vecteur z (même shape que values).
    """
    v = np.asarray(values).astype(float).ravel()
    r = np.asarray(ref).astype(float).ravel()

    if log_transform:
        v = np.log(v + eps)
        r = np.log(r + eps)

    if robust:
        m = np.median(r)
        mad = np.median(np.abs(r - m)) + eps
        s = 1.4826 * mad
    else:
        m = np.mean(r)
        s = np.std(r) + eps

    z = (v - m) / s
    return z