'''
Convergence rates of the BEM approximation of the explicit solution of the
Helmholtz equation outside a disk with Dirichlet boundary conditions.
'''

import sys
sys.path.append('.')

from BEM.bem import * 
from BEM.utilities import *

import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

EXPLICIT_DEGREE = 30
OBSTACLE_DISK_RADIUS = 1
k = 5
P_VECTOR_APPROX_DEGREE = 10
EVAL_POINTS = 20


def eval_circle(R):
    '''
    Returns the EVAL_POINTS evaluation points, as an (EVAL_POINTS, 2) array, on the circle of radius R
    '''
    angles = np.linspace(0, 2*np.pi, EVAL_POINTS, endpoint=False)
    return np.stack([R*np.cos(angles), R*np.sin(angles)], axis=1)


def relative_linf_error(exact, numerical):
    '''
    Relative L-infinity error between two sets of values sampled at the same points
    '''
    return np.max(np.abs(exact - numerical)) / np.max(np.abs(exact))


def error_tensor_p_explicit(N_vals, n_q_vals, R_vals):
    '''
    Returns the error tensor of relative L-infinity errors, indexed as [N, n_q, R].
    '''

    points = [eval_circle(R) for R in R_vals]
    exact = [explicit_hdd(EXPLICIT_DEGREE, OBSTACLE_DISK_RADIUS, k,
                          np.linalg.norm(pts, axis=1), np.arctan2(pts[:, 1], pts[:, 0]))
             for pts in points]

    p_cartesian = lambda x: p_explicit_hdd(np.atan2(x[1], x[0]), k, OBSTACLE_DISK_RADIUS, P_VECTOR_APPROX_DEGREE)
    green = lambda x, y: green_hdd(x, y, k)

    errors = np.empty(shape=(len(N_vals), len(n_q_vals), len(R_vals)))
    for i, N in enumerate(N_vals):
        N_start = perf_counter()

        segments = mesh_to_segments(mesh_disk(N, OBSTACLE_DISK_RADIUS))
        p_vector = p_eval_segments(segments, p_cartesian)

        for j, n_q in enumerate(n_q_vals):
            for l, R in enumerate(R_vals):
                numerical = np.array([apply_integral_representation_constant_interpolation(
                    x, green, n_q, segments, p_vector) for x in points[l]])
                errors[i, j, l] = relative_linf_error(exact[l], numerical)

        print(f"N = {N} done in {perf_counter() - N_start:.2f} s")

    return errors

def error_tensor(N_vals, n_q_vals, R_vals):
    '''
    Returns the error tensor of relative L-infinity errors, indexed as [N, n_q, R].
    '''

    points = [eval_circle(R) for R in R_vals]
    exact = [explicit_hdd(EXPLICIT_DEGREE, OBSTACLE_DISK_RADIUS, k,
                          np.linalg.norm(pts, axis=1), np.arctan2(pts[:, 1], pts[:, 0]))
             for pts in points]

    green = lambda x, y: green_hdd(x, y, k)
    u_inc = lambda x: np.exp(-1j*k*np.linalg.norm(x)*np.cos(np.atan2(x[1], x[0])))

    errors = np.empty(shape=(len(N_vals), len(n_q_vals), len(R_vals)))
    for i, N in enumerate(N_vals):
        N_start = perf_counter()

        segments = mesh_to_segments(mesh_disk(N, OBSTACLE_DISK_RADIUS))

        for j, n_q in enumerate(n_q_vals):
            for l, R in enumerate(R_vals):
                p_vector = p_numerical_hdd(segments, green, n_q, k, u_inc)
                numerical = np.array([apply_integral_representation_constant_interpolation(
                    x, green, n_q, segments, p_vector) for x in points[l]])
                errors[i, j, l] = relative_linf_error(exact[l], numerical)

        print(f"N = {N} done in {perf_counter() - N_start:.2f} s")

    return errors



N = [10 * i for i in range(2, 15)]
n_q = [2*i + 1 for i in range(1, 6)]
R = [2 + 4 * i for i in range(0, 15)]

print("Calculating error tensor...")
start = perf_counter()
errors = error_tensor(N, n_q, R)
print(f"Errors calculated in {perf_counter() - start:.2f} s")

# Fixed slices for the figures
N_fixed = [20, 80, 140]
n_q_fixed = [3, 7, 11]
R_fixed = [2, 10, 58]

N_idx = [N.index(Nf) for Nf in N_fixed]
n_q_idx = [n_q.index(n_qf) for n_qf in n_q_fixed]
R_idx = [R.index(Rf) for Rf in R_fixed]

# Shared y-limits for every panel of every figure: the three plots are slices of the same
# tensor, so one common scale keeps them directly comparable and stops per-panel autoscale
# from stretching a flat curve into a fake trend.
ERROR_YLIM = (errors.min() / 2, errors.max() * 2)



###########
## PLOTS ##
###########


# Variable R
fig, ax = plt.subplots(len(N_fixed), len(n_q_fixed), sharey=True, figsize=(12, 9))
for i in range(len(N_fixed)):
    for j in range(len(n_q_fixed)):
        ax[i][j].plot(R, errors[N_idx[i], n_q_idx[j], :], linestyle="--", marker="x")
        ax[i][j].set_title(rf"$N$ = {N_fixed[i]}, $n_q$ = {n_q_fixed[j]}")
        ax[i][j].set_yscale("log")
        ax[i][j].set_ylim(ERROR_YLIM)

fig.suptitle(r"Error as a function of $R$; log scale on $y$ axis")
plt.tight_layout()
fig.savefig("results/convergence_rates_variable_R_hdd_explicit_p.png")


# Variable n_q
fig, ax = plt.subplots(len(N_fixed), len(R_fixed), sharey=True, figsize=(12, 9))
for i in range(len(N_fixed)):
    for j in range(len(R_fixed)):
        ax[i][j].plot(n_q, errors[N_idx[i], :, R_idx[j]], linestyle="--", marker="x")
        ax[i][j].set_title(rf"$N$ = {N_fixed[i]}, $R$ = {R_fixed[j]}")
        ax[i][j].set_yscale("log")
        ax[i][j].set_ylim(ERROR_YLIM)

fig.suptitle(r"Error as a function of $n_q$; log scale on $y$ axis")
plt.tight_layout()
fig.savefig("results/convergence_rates_variable_nq_hdd_explicit_p.png")


# Variable N
fig, ax = plt.subplots(len(R_fixed), len(n_q_fixed), sharey=True, figsize=(12, 9))
for i in range(len(R_fixed)):
    for j in range(len(n_q_fixed)):
        ax[i][j].plot(N, errors[:, n_q_idx[j], R_idx[i]], linestyle="--", marker="x")
        ax[i][j].set_title(rf"$R$ = {R_fixed[i]}, $n_q$ = {n_q_fixed[j]}")
        ax[i][j].set_xscale("log")
        ax[i][j].set_yscale("log")
        ax[i][j].set_ylim(ERROR_YLIM)

fig.suptitle(r"Error as a function of $N$; loglog scale")
plt.tight_layout()
fig.savefig("results/convergence_rates_variable_N_hdd_explicit_p.png")
