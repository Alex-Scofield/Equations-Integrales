import numpy as np
import matplotlib.pyplot as plt

def quad(f, n):
    roots, weights = np.polynomial.legendre.leggauss(n) 
    return weights@np.array([f(r) for r in roots])

Pgen = lambda deg, x: np.sum([d*x**d for d in range(deg)])
Pgenp = lambda deg, x: np.sum([d*x**(d+1) / (d+1) for d in range(deg)])

def test_accuracy(f, fp, n):
    return quad(f, n) - (np.abs(fp(1) - fp(-1)))

for n in range(2, 8):
    print("=" * 5 + f"[N = {n}]" + 5*"=")
    for deg in range(2, 11):
        print(f"Deg = {deg} ; n = {n}, accuracy = {test_accuracy(lambda x: Pgen(deg, x), lambda x: Pgenp(deg, x), n)}")
