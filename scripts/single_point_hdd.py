import sys
sys.path.append(".")

from BEM.bem import *
from BEM.utilities import *
import numpy as np
from time import perf_counter


N = int(sys.argv[1])
N_Q = 5
k = 5
EXPLICIT_DEGREE = 80

print("SEGMENT GEN")
segments = mesh_to_segments(mesh_disk(N,1))
u_inc = lambda x: np.exp(-1j*k*np.cos(np.atan2(x[1], x[0])))

print("CALCULATE P")
p_vector = p_fft_hdd(segments, lambda x, y: green_hdd(x, y, k), N_Q, k, u_inc)

# p_cartesian = lambda x: p_explicit_hdd(np.atan2(x[1], x[0]), k, 1, 100)
# p_vector = p_eval_segments(segments, p_cartesian)


point = np.array([-10, -10])
print(f"POINT = {point}")

print("START")
start = perf_counter()
result = apply_integral_representation_constant_interpolation(point, lambda x, y: green_hdd(x, y, k), N_Q, segments, p_vector)
print(f"N = {N} done in {perf_counter() - start:.2f} s")

exact = explicit_hdd(EXPLICIT_DEGREE, 1, k, np.linalg.norm(point), np.arctan2(point[1], point[0]))

print(f"RESULTAT = {result}")
print(f"ERROR  REAL = {np.max(np.abs(exact.real - result.real))}")
print(f"ERROR  IMAG = {np.max(np.abs(exact.imag - result.imag))}")
print(f"ERROR  ABS = {np.max(np.abs(exact - result))}")



