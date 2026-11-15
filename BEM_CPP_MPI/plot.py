'''
Affichage de la solution BEM calculée en C++ (champ diffracté u+),
comparaison avec la solution exacte et erreur point par point
'''

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, hankel1

# Chemins robustes relatifs à l'emplacement du script Python
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / 'results'
CPP_FILE = RESULTS_DIR / 'numerical_cpp.csv'
OUT_IMG = RESULTS_DIR / 'solution_cpp.png'

R = 1.0   # rayon du disque
K = 5.0   # nombre d'onde (doit être identique à celui du C++)

# --------------------------------------------------------------
# Lecture : colonnes x, y, re, im
# --------------------------------------------------------------
if not CPP_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {CPP_FILE}. Avez-vous exécuté le programme C++ ?")

data = np.loadtxt(CPP_FILE, delimiter=',', skiprows=1)
x, y = data[:, 0], data[:, 1]
u_num = data[:, 2] + 1j * data[:, 3]

# --------------------------------------------------------------
# Solution exacte : u+(r,theta) = -sum_{m>=0} eps_m (-i)^m J_m(kR)/H_m(kR) H_m(kr) cos(m theta)
# --------------------------------------------------------------
def u_exact(x, y, k, a, n_modes):
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    ka, kr = k * a, k * r
    sol = np.zeros_like(r, dtype=complex)
    for m in range(n_modes + 1):
        coeff = (-1j) ** m * jv(m, ka) / hankel1(m, ka)
        eps = 1.0 if m == 0 else 2.0
        sol -= eps * coeff * hankel1(m, kr) * np.cos(m * theta)
    return sol

N_MODES = int(K * R) + 40
u_ex = u_exact(x, y, K, R, N_MODES)

# Vérification de la solution exacte : u+ + u_inc doit être ~0 sur le cercle
th = np.linspace(0, 2 * np.pi, 50)
dirichlet = np.abs(u_exact(R * np.cos(th), R * np.sin(th), K, R, N_MODES)
                   + np.exp(-1j * K * R * np.cos(th))).max()
print(f"condition de Dirichlet (exacte)  : {dirichlet:.2e}")

# --------------------------------------------------------------
# Erreur
# --------------------------------------------------------------
diff = np.abs(u_num - u_ex)
print(f"erreur absolue max               : {diff.max():.3e}")
print(f"erreur absolue moyenne           : {diff.mean():.3e}")
print(f"erreur relative globale (norme 2): {np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex):.3e}")

# --------------------------------------------------------------
# Reconstruction de la grille régulière (les points du disque sont absents -> NaN)
# --------------------------------------------------------------
xs, ys = np.unique(x), np.unique(y)
ix = np.searchsorted(xs, x)
iy = np.searchsorted(ys, y)
X, Y = np.meshgrid(xs, ys)

def to_grid(values):
    g = np.full((len(ys), len(xs)), np.nan, dtype=values.dtype)
    g[iy, ix] = values
    return np.ma.masked_invalid(g)

num_grid  = to_grid(u_num)
ex_grid   = to_grid(u_ex)
diff_grid = to_grid(diff)
logd_grid = to_grid(np.log10(diff + 1e-30))

# --------------------------------------------------------------
# Figure : ligne 1 = BEM, ligne 2 = exact et erreur
# --------------------------------------------------------------
vmax = max(np.abs(num_grid.real).max(), np.abs(num_grid.imag).max())
mod_max = max(np.abs(num_grid).max(), np.abs(ex_grid).max())

fig, axs = plt.subplots(2, 3, figsize=(17, 10))
panels = [
    (axs[0, 0], num_grid.real,      r'Re($u^+$) BEM',          'RdBu_r',  -vmax, vmax),
    (axs[0, 1], num_grid.imag,      r'Im($u^+$) BEM',          'RdBu_r',  -vmax, vmax),
    (axs[0, 2], np.abs(num_grid),   r'$|u^+|$ BEM',            'viridis', 0, mod_max),
    (axs[1, 0], np.abs(ex_grid),    r'$|u^+|$ exacte',         'viridis', 0, mod_max),
    (axs[1, 1], diff_grid,          r'$|u_{BEM} - u_{exact}|$', 'magma',  0, None),
    (axs[1, 2], logd_grid,          r'$\log_{10}|u_{BEM} - u_{exact}|$', 'magma', None, None),
]

theta = np.linspace(0, 2 * np.pi, 400)
for ax, field, title, cmap, vmin, vmx in panels:
    im = ax.pcolormesh(X, Y, field, cmap=cmap, vmin=vmin, vmax=vmx, shading='auto')
    ax.fill(R * np.cos(theta), R * np.sin(theta), color='lightgray', zorder=3)   # disque
    ax.set_title(title)
    ax.set_aspect('equal')
    fig.colorbar(im, ax=ax, shrink=0.8)

fig.suptitle('Champ diffracté par un disque : BEM (C++) vs solution exacte')
fig.tight_layout()
fig.savefig(OUT_IMG, dpi=150)
print(f"Graphique sauvegardé dans : {OUT_IMG}")
plt.show()
