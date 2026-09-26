import sys
sys.path.append('.')
from BEM.utilities import *
import matplotlib.pyplot as plt
import numpy as np

RESOLUTION = 200

x = np.linspace(-10, 10, RESOLUTION)
y = np.linspace(-10, 10, RESOLUTION)

tmpx = x
x = x[x**2 + y**2 > 1]
y = y[tmpx**2 + y**2 > 1]

X, Y = np.meshgrid(x, y)

R = np.sqrt(X**2 + Y**2)
THETA = np.atan2(Y, X)

sols = explicit_hdd(100, 1, 5, R, THETA)

vmin = min(sols.real.min(), sols.imag.min())
vmax = max(sols.real.max(), sols.imag.max())

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

im0 = axs[0].pcolormesh(X, Y, sols.real, cmap='plasma', vmin=vmin, vmax=vmax)
axs[0].set_title("Re(explicit solution)")
axs[0].set_box_aspect(aspect=1)

im1 = axs[1].pcolormesh(X, Y, sols.imag, cmap='plasma', vmin=vmin, vmax=vmax)
axs[1].set_title("Im(explicit solution)")
axs[1].set_box_aspect(aspect=1)

fig.colorbar(im1, ax=axs)

fig.suptitle(r'Explicit solution')

fig.savefig('results/cplot_explicit_hdd.png')

