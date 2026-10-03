import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter
from tqdm import tqdm

N_Q = 3
k = 5

u_inc = lambda x: np.exp(-1j*k*np.cos(np.atan2(x[1], x[0])))


ns = np.logspace(2, 5, 40)
ts = []
for i in tqdm(range(len(ns))):
    point = np.array([np.random.rand() * 20 - 10, np.random.rand() * 20 - 10])
    start = perf_counter()
    segments = mesh_to_segments(mesh_disk(int(ns[i]),1))
    p_vector = p_fft_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)
    result = apply_integral_representation_constant_interpolation(point, lambda x, y: green_hdd(x, y, k), N_Q, segments, p_vector)
    ts.append(perf_counter()-start)

fig = plt.figure()
ax = fig.subplots(1, 1)

ax.plot(ns, ts)
ax.set_xlabel("N")
ax.set_ylabel("t(s)")
ax.set_title("Complexité du BEM avec FFT")
fig.savefig("results/complexity_fft.png")

