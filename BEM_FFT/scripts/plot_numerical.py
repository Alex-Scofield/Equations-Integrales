'''
Plot numerical approximation of HDD with explicit expression of p
'''

import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
import matplotlib.pyplot as plt


# Problem and simulation constants
k = 5
MESH_SIZE = 50000
R = 1 # Radius of disk
N_Q = 4 # degree of quadrature
X0_INTERVAL = (-10, 10)
X1_INTERVAL = (-10, 10)
RESOLUTION = 75


# Consstruct disk boundary and calculate p there
segments = mesh_to_segments(mesh_disk(MESH_SIZE, R))
u_inc = lambda x: np.exp(-1j*k*np.linalg.norm(x)*np.cos(np.atan2(x[1], x[0])))
#p_vector = p_numerical_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

p_vector = p_fft_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

# Construct grid for evaluation
x0 = np.linspace(*X0_INTERVAL, RESOLUTION)
x1 = np.linspace(*X1_INTERVAL, RESOLUTION)
X, Y = np.meshgrid(x0, x1)
mask = X**2 + Y**2 > R*R
points = np.stack([X[mask], Y[mask]], axis=-1)


# Compute numerical solution everywhere in the grid
numerical_solution_hdd = np.array([apply_integral_representation_constant_interpolation(point, lambda x, y: green_hdd(x, y, k), N_Q, segments, p_vector) for point in points])


# Format solution into grid
sol_grid = np.full(X.shape, np.nan, dtype=complex)
sol_grid[mask] = numerical_solution_hdd
sol_masked = np.ma.masked_invalid(sol_grid)


# Plot
vmin = min(sol_masked.real.min(), sol_masked.imag.min())
vmax = max(sol_masked.real.max(), sol_masked.imag.max())

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

im0 = axs[0].pcolormesh(X, Y, sol_masked.real, cmap='plasma', vmin=vmin, vmax=vmax)
axs[0].set_title('Re(numerical solution)')
axs[0].set_box_aspect(aspect=1)

im1 = axs[1].pcolormesh(X, Y, sol_masked.imag, cmap='plasma', vmin=vmin, vmax=vmax)
axs[1].set_title('Im(numerical solution)')
axs[1].set_box_aspect(aspect=1)

fig.colorbar(im1, ax=axs)

fig.suptitle(f'Numerical simulation N={MESH_SIZE}')
fig.savefig('results/cplot_complete_numerical_hdd.png')

