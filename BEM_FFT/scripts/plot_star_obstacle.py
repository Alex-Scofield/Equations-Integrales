'''
Plot numerical approximation of HDD on a star obstacle
'''

import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path


def mesh_star(N, r_out=1.0, r_in=0.4, n_points=5, phase=np.pi/2):
    '''
    Returns N ordered points of a star boundary, each as np.array([x, y]),
    sampled uniformly in arclength and ordered counter-clockwise
    '''
    tips = np.linspace(phase, phase + 2*np.pi, n_points, endpoint=False)
    v = np.stack([r_out*np.cos(tips), r_out*np.sin(tips)], axis=-1)
    w = np.stack([r_in*np.cos(tips + np.pi/n_points),
                  r_in*np.sin(tips + np.pi/n_points)], axis=-1)
    vertices = np.empty((2*n_points, 2))
    vertices[0::2], vertices[1::2] = v, w

    directions = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(directions, axis=1)
    breakpoints = np.concatenate([[0.0], np.cumsum(lengths)])

    t = np.linspace(0, breakpoints[-1], N, endpoint=False)
    i = np.clip(np.searchsorted(breakpoints, t, side="right") - 1, 0, len(directions) - 1)
    u = (t - breakpoints[i]) / lengths[i]
    points = vertices[i] + u[:, None] * directions[i]

    return [np.array(point) for point in points]


# Problem and simulation constants
k = 5
MESH_SIZE = 100
N_TIPS = 5 # Number of star tips
R = 1 # Outer radius of the star
R_IN = 0.4 # Inner radius of the star
N_Q = 4 # degree of quadrature
X0_INTERVAL = (-10, 10)
X1_INTERVAL = (-10, 10)
RESOLUTION = 200


# Consstruct star boundary and calculate p there
boundary = np.array(mesh_star(MESH_SIZE, R, R_IN, N_TIPS))
segments = mesh_to_segments(boundary)
u_inc = lambda x: np.exp(-1j*k*np.linalg.norm(x)*np.cos(np.atan2(x[1], x[0])))
#p_vector = p_numerical_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

p_vector = p_fft_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

# Construct grid for evaluation, keeping the points outside the star only
x0 = np.linspace(*X0_INTERVAL, RESOLUTION)
x1 = np.linspace(*X1_INTERVAL, RESOLUTION)
X, Y = np.meshgrid(x0, x1)
star = Path(boundary)
inside = star.contains_points(np.stack([X.ravel(), Y.ravel()], axis=-1)).reshape(X.shape)
mask = ~inside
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

# Draw the star boundary on top of the solution
outline = np.vstack([boundary, boundary[:1]])
for ax in axs:
    ax.plot(outline[:, 0], outline[:, 1], color='k', lw=1.5)
    ax.set_aspect('equal')

fig.suptitle(f'Numerical simulation N={MESH_SIZE}')
fig.savefig('results/cplot_star_obstacle.png')
