'''
Compare la solution numérique BEM calculée en Python et en C++ sur la même grille
'''

import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
import matplotlib.pyplot as plt

# Mêmes paramètres que dans le C++
k = 5
MESH_SIZE = 40
R = 1
N_Q = 5
X0_INTERVAL = (-10, 10)
X1_INTERVAL = (-10, 10)
RESOLUTION = 250
CPP_FILE = 'results/numerical_cpp.csv'

# Solution Python
segments = mesh_to_segments(mesh_disk(MESH_SIZE, R))
u_inc = lambda x: np.exp(-1j*k*np.linalg.norm(x)*np.cos(np.atan2(x[1], x[0])))
G = lambda x, y: green_hdd(x, y, k)
p_vector = p_numerical_hdd(segments, G, N_Q, k, u_inc)

x0 = np.linspace(*X0_INTERVAL, RESOLUTION)
x1 = np.linspace(*X1_INTERVAL, RESOLUTION)
X, Y = np.meshgrid(x0, x1)
mask = X**2 + Y**2 > R*R
points = np.stack([X[mask], Y[mask]], axis=-1)

numerical_py = np.array([
    apply_integral_representation_constant_interpolation(pt, G, N_Q, segments, p_vector)
    for pt in points
])

# Solution C++
data = np.loadtxt(CPP_FILE, delimiter=',', skiprows=1)
cpp_xy = data[:, :2]
numerical_cpp = data[:, 2] + 1j*data[:, 3]

# Les deux grilles doivent être identiques point par point
assert cpp_xy.shape == points.shape, f"nombre de points différent : {cpp_xy.shape} vs {points.shape}"
assert np.allclose(cpp_xy, points, atol=1e-12), "les points d'évaluation ne coïncident pas"

# Écarts
diff = np.abs(numerical_cpp - numerical_py)
print(f"écart absolu max       : {diff.max():.3e}")
print(f"écart relatif max      : {(diff / np.abs(numerical_py)).max():.3e}")
print(f"écart relatif global   : {np.linalg.norm(numerical_cpp - numerical_py) / np.linalg.norm(numerical_py):.3e}")

# Mise en forme sur la grille
def to_grid(values, dtype=complex):
    g = np.full(X.shape, np.nan, dtype=dtype)
    g[mask] = values
    return np.ma.masked_invalid(g)

py_grid, cpp_grid = to_grid(numerical_py), to_grid(numerical_cpp)
diff_grid = to_grid(np.log10(diff + 1e-30), dtype=float)

vmin = min(py_grid.real.min(), py_grid.imag.min())
vmax = max(py_grid.real.max(), py_grid.imag.max())

fig, axs = plt.subplots(2, 3, figsize=(16, 10))
panels = [
    (axs[0, 0], py_grid.real,  'Re (Python)'),
    (axs[0, 1], cpp_grid.real, 'Re (C++)'),
    (axs[1, 0], py_grid.imag,  'Im (Python)'),
    (axs[1, 1], cpp_grid.imag, 'Im (C++)'),
]
for ax, field, title in panels:
    im = ax.pcolormesh(X, Y, field, cmap='plasma', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_box_aspect(1)
    fig.colorbar(im, ax=ax, shrink=0.8)

im = axs[0, 2].pcolormesh(X, Y, diff_grid, cmap='viridis')
axs[0, 2].set_title(r'$\log_{10}|u_{C++} - u_{Python}|$')
axs[0, 2].set_box_aspect(1)
fig.colorbar(im, ax=axs[0, 2], shrink=0.8)
axs[1, 2].axis('off')

fig.suptitle('Comparaison BEM : Python vs C++')
fig.tight_layout()
fig.savefig('results/compare_cpp_python.png', dpi=150)