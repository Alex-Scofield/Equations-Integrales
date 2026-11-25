'''
BEM solver prototype
'''

import numpy as np
from functools import lru_cache

GAMMA_EULER = 0.5772156649

@lru_cache(maxsize=None)
def gauss_legendre(n):
    '''
    Returns the n Gauss-Legendre roots and weights on [-1, 1], as a pair of read-only arrays
    Cached, as computing them is expensive compared to the quadrature itself
    '''
    roots, weights = np.polynomial.legendre.leggauss(n)
    roots.flags.writeable = False
    weights.flags.writeable = False
    return roots, weights

def segment_quadrature(f, n, a, b):
    '''
    Approximates integral of f over the line segment joining a to b, by a Gauss Legendre quadrature of degree n
    '''
    roots, weights = gauss_legendre(n)
    interpolation_points = np.array([(a+b) / 2 + r / 2 * (b-a) for r in roots])
    interpolation_values = np.array([f(ip) for ip in interpolation_points])
    seg_length = np.linalg.norm(b - a) / 2
    return (weights@interpolation_values) * seg_length

def green_segment_quadrature(G, x, n_q, a, b):
    '''
    Returns a quadrature of G in y, of degree n_q, for a given x for a linear element with endpoints a and b
    '''
    return segment_quadrature(lambda y: G(x, y), n_q, a, b)

def green_element_matrix(G, x, n_q, segments):
    A = np.array([green_segment_quadrature(G, x, n_q, segment[0], segment[1]) for segment in segments])
    return A.T

def apply_integral_representation_constant_interpolation(x, G, n_q, segments, p):
    return green_element_matrix(G, x, n_q, segments) @ p

def p_eval_segments(segments, p):
    '''
    Returns p evaluated in the center of each segment
    '''
    return np.array([p((segment[1] + segment[0]) / 2) for segment in segments])


def A_construction_p_hdd(segments, G, n_q, k):
    N = len(segments)
    A = np.zeros((N, N), dtype=complex)
    
    c = 1j/4 - 1/ (2*np.pi) * (np.log(k/2) + GAMMA_EULER)
    for i in range(N):
        for j in range(N):
            if i != j:
                internal_func = lambda x: green_segment_quadrature(G, x, n_q, segments[i][0], segments[i][1])
                A[i,j] = segment_quadrature(internal_func, n_q, segments[j][0], segments[j][1])

        he =  np.dot(segments[i][1] - segments[i][0], segments[i][1] - segments[i][0]) 
        A[i, i] = c *he -1 / (2*np.pi) * (he * he * np.log(he) - 1.5 * he * he)

        F = lambda x, y: G(x, y) + 1 / (2*np.pi) * np.log(np.linalg.norm(x - y)) - c if np.linalg.norm(x - y) > 1e-13 else 0
        first_quad = lambda x: segment_quadrature(lambda y: F(x, y), n_q, segments[i][0], segments[i][1])
        second_quad = segment_quadrature(first_quad, n_q, segments[i][0], segments[i][1])
        A[i, i] += second_quad

    return A

def rhs_construction_p_hdd(segments, n_q, u_inc):
    return np.array([-segment_quadrature(u_inc, n_q, segment[0], segment[1]) for segment in segments])

def p_numerical_hdd(segments, G, n_q, k, u_inc):
    return np.linalg.solve(A_construction_p_hdd(segments, G, n_q, k), rhs_construction_p_hdd(segments, n_q, u_inc))

def p_fft_hdd(segments, G, n_q, k, u_inc):
    b = rhs_construction_p_hdd(segments, n_q, u_inc)
    
    c = 1j/4 - 1/ (2*np.pi) * (np.log(k/2) + GAMMA_EULER)
    he =  np.dot(segments[0][1] - segments[0][0], segments[0][1] - segments[0][0]) 
    cA = np.zeros(len(segments), dtype=complex)
    cA[0] = c *he -1 / (2*np.pi) * (he * he * np.log(he) - 1.5 * he * he)
    F = lambda x, y: G(x, y) + 1 / (2*np.pi) * np.log(np.linalg.norm(x - y)) - c if np.linalg.norm(x-y) > 1e-13 else 0
    first_quad = lambda x: segment_quadrature(lambda y: F(x, y), n_q, segments[0][0], segments[0][1])
    second_quad = segment_quadrature(first_quad, n_q, segments[0][0], segments[0][1])
    cA[0] += second_quad

    for i in range(1, len(segments)):
        internal_func = lambda x: green_segment_quadrature(G, x, n_q, segments[i][0], segments[i][1])
        cA[i] = segment_quadrature(internal_func, n_q, segments[0][0], segments[0][1])



    fb = np.fft.fft(b)
    fcA = np.fft.fft(cA)

    return np.fft.ifft(np.divide(fb, fcA))

