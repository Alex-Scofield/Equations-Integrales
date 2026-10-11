import math
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

def rang_faible_random(N,M,r,seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((M, r)) @ rng.standard_normal((r, N))


Ns = np.linspace(100,1000,num=50)
r = 50
vals = []

for N in Ns:
    vals.append(sp.linalg.svdvals(rang_faible_random(int(N),int(N),r))[0])

plt.plot(Ns,vals,"o-")
plt.title("Evolution majeur valeur de la matrix en fonction de N")
plt.xlabel("N")
plt.ylabel("Valeur SDV maximal")
plt.show()

plt.plot(np.linspace(1,1000,num=1000),sp.linalg.svdvals(rang_faible_random(int(N),int(N),500)),"o")
plt.title("Valeurs de SDV pour une matrice NxN")
plt.xlabel("N")
plt.ylabel("Valeurs SDV")
plt.show()

def svd_trunc(A, eps):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tail = np.sqrt(np.cumsum((s** 2)[::-1])[::-1])
    tail = np.append(tail, 0.0)
    nf = np.sqrt(np.sum(s**2))
    r = int(np.argmax(tail <= eps * nf))
    return U[:, :r]*s[:r], Vt[:r,:].T

err_real = []
ks = np.arange(42, 1000)

for k in ks:
    A = rang_faible_random(40,50,k,seed=10)
    U, V = svd_trunc(A, eps=0.001)
    err_real.append(np.linalg.norm(A - U @ V.T) / np.linalg.norm(A))

plt.semilogy(ks,err_real,"o-")
plt.title("Erreur de la SDV tronquée en fonction du rank")
plt.xlabel("Rank")
plt.ylabel("Erreur")
plt.show()