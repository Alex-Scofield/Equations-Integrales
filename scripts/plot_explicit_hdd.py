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
THETA = np.atan(Y / X)

sols = explicit_hdd(100, 1, 1, R, THETA)

fig, ax = plt.subplots(1, 2) 

ax[0].pcolor(X, Y, sols.real, cmap='plasma')
ax[1].pcolor(X, Y, sols.imag, cmap='plasma')

ax[0].set_box_aspect(aspect=1)
ax[0].set_title("Re(explicit solution)")
ax[1].set_box_aspect(aspect=1)
ax[1].set_title("Im(explicit solution)")

fig.savefig("results/cplot_explicit_hdd.png")

