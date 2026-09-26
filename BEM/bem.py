'''
BEM solver prototype
'''

import numpy as np
from functools import lru_cache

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

