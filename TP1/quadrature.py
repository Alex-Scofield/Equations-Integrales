import numpy as np

def quad(f, n):
    roots, weights = np.polynomial.legendre.leggauss(n) 
    return weights@np.array([f(r) for r in roots])

def quadseg(f, n, a, b):
    roots, weights = np.polynomial.legendre.leggauss(n)
    interpolation_points = np.array([(a+b) / 2 + r / 2 * (b-a) for r in roots])
    interpolation_values = np.array([f(ip) for ip in interpolation_points])
    seg_length = np.linalg.norm(b - a) / 2
    return (weights@interpolation_values) * seg_length

