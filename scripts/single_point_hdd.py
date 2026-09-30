import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
from time import perf_counter


N = int(sys.argv[1])
N_Q = 3
k = 5
R = 1
EXPLICIT_DEGREE = 8

print("SEGMENT GEN")
segments = mesh_to_segments(mesh_disk(N, R))
u_inc = lambda x: np.exp(-1j*k*np.linalg.norm(x)*np.cos(np.atan2(x[1], x[0])))
p_vector = p_numerical_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

point = np.array([-10, 10])

print("START")
start = perf_counter()
result = apply_integral_representation_constant_interpolation(point, lambda x, y: green_hdd(x, y, k), N_Q, segments, p_vector)
print(f"N = {N} done in {perf_counter() - start:.2f} s")

exact = explicit_hdd(EXPLICIT_DEGREE, R, k, np.linalg.norm(point), np.arctan2(point[1], point[0]))

print(f"ERROR = {np.abs(exact - result)}")

