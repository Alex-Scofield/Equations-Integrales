import numpy as np
from quadrature import *

Pgen = lambda deg, x: np.sum([d*x**d for d in range(deg)])
Pgenp = lambda deg, x: np.sum([d*x**(d+1) / (d+1) for d in range(deg)])

def test_accuracy(f, fp, n):
    return quad(f, n) - (np.abs(fp(1) - fp(-1)))

for n in range(2, 8):
    print("=" * 5 + f"[N = {n}]" + 5*"=")
    for deg in range(2, 11):
        print(f"Deg = {deg} ; n = {n}, accuracy = {test_accuracy(lambda x: Pgen(deg, x), lambda x: Pgenp(deg, x), n)}")

g = lambda x: x[0] + x[1]
print("QUADRATURE SEGMENT : ", quadseg(g, 5, np.array([0, 0]), np.array([1, 1])))


