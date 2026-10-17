import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

def rang_faible_random(N,M,r,seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((M, r)) @ rng.standard_normal((r, N))


# Ns = np.linspace(100,1000,num=50)
# r = 50
# vals = []

# for N in Ns:
#     vals.append(sp.linalg.svdvals(rang_faible_random(int(N),int(N),r))[0])

# plt.plot(Ns,vals,"o-")
# plt.title("Evolution majeur valeur de la matrix en fonction de N")
# plt.xlabel("N")
# plt.ylabel("Valeur SDV maximal")
# plt.show()

# plt.plot(np.linspace(1,1000,num=1000),sp.linalg.svdvals(rang_faible_random(int(N),int(N),500)),"o")
# plt.title("Valeurs de SDV pour une matrice NxN")
# plt.xlabel("N")
# plt.ylabel("Valeurs SDV")
# plt.show()

def svd_trunc(A, eps):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tail = np.sqrt(np.cumsum((s** 2)[::-1])[::-1])
    tail = np.append(tail, 0.0)
    nf = np.sqrt(np.sum(s**2))
    r = int(np.argmax(tail <= eps * nf))
    return U[:, :r]*s[:r], Vt[:r,:].T

# err_real = []
# ks = np.arange(42, 1000)

# for k in ks:
#     A = rang_faible_random(40,50,k,seed=10)
#     U, V = svd_trunc(A, eps=0.001)
#     err_real.append(np.linalg.norm(A - U @ V.T) / np.linalg.norm(A))

# plt.semilogy(ks,err_real,"o-")
# plt.title("Erreur de la SDV tronquée en fonction du rank")
# plt.xlabel("Rank")
# plt.ylabel("Erreur")
# plt.show()


def aca_full(A,eps):
    A = np.asarray(A)
    m, n = A.shape
    kmax = min(m, n)

    R = A.astype(complex if np.iscomplexobj(A) else float)
    normA = np.linalg.norm(A) 
    U = np.zeros((m, 0), dtype=R.dtype)
    V = np.zeros((n, 0), dtype=R.dtype)
    hist = [np.linalg.norm(R) / normA]

    for _ in range(kmax):
        if hist[-1] <= eps:
            break
        i, j = np.unravel_index(np.argmax(np.abs(R)), R.shape)
        delta = R[i, j]
        if delta == 0:
            break
        u = R[:, j] / delta
        v = R[i, :].copy()
        R -= np.outer(u, v)
        U = np.column_stack([U, u])
        V = np.column_stack([V, v])
        hist.append(np.linalg.norm(R) / normA)
    return U, V, hist

# rng = np.random.default_rng(0)
# A_exact = rang_faible_random(100, 100, 20)                 # rango exacto 20

# rango numérico: A = Q1 diag(s) Q2^T con s_i = 10^(-0.4 i)
# Q1, _ = np.linalg.qr(rng.standard_normal((100, 100)))
# Q2, _ = np.linalg.qr(rng.standard_normal((100, 100)))
# s_num = 10.0 ** (-0.4 * np.arange(100))
# A_num = (Q1 * s_num) @ Q2.T

# fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
# for a, A, titulo in zip(ax, [A_exact, A_num], ["rang exacte r = 20", "rang numérique"]):
#     kmax = 60
#     nA = np.linalg.norm(A)

#     ACA completo: eps=0 para que no pare por tolerancia
#     U, V, _ = aca_full(A, 0.0)                     # hist ya no se usa
#     kmax_aca = min(kmax, U.shape[1])
#     ks_aca = np.arange(kmax_aca + 1)

#     Error explícito: ||A - U_k V_k^T||_F / ||A||_F  (k = 0 da U_0 V_0^T = 0 -> error 1)
#     err_aca = [np.linalg.norm(A - U[:, :k] @ V[:, :k].T) / nA for k in ks_aca]

#     SVD truncada (óptima)
#     s = np.linalg.svd(A, compute_uv=False)
#     ks_svd = np.arange(0, kmax + 1)
#     err_svd = [np.sqrt(np.sum(s[k:] ** 2)) / np.linalg.norm(s) for k in ks_svd]

#     a.semilogy(ks_svd, np.maximum(err_svd, 1e-17), "k-", label="SVD tronquée")
#     a.semilogy(ks_aca, np.maximum(err_aca, 1e-17), "o", ms=3, label="ACA pivot complet")
#     a.set_title(titulo); a.set_xlabel("rang"); a.set_ylabel("‖A − A_k‖_F / ‖A‖_F")
#     a.legend()

# plt.tight_layout(); plt.show()

def aca_pp(A,eps):
    #Étape 1: Chercher le pivote just sur une ligne/colonne
    A = np.asarray(A)
    m, n = A.shape
    kmax = m
    
    rowindexes = np.arange(kmax)
    columnindexes = []
    np.random.shuffle(rowindexes)

    normA = np.linalg.norm(A) 
    U = np.zeros(m)
    V = np.zeros(n)
    histU = []
    histV = []

    for ik in (rowindexes):
        R_row = A[ik] - sum(histU[l][ik]*histV[l] for l in range(len(histU)))
        jk = 0
        Valmax = 0
        for j in range (len(R_row)):
            if jk not in columnindexes:
                if Valmax < np.abs(R_row[j]):
                    jk = j
                    Valmax = np.abs(R_row[j])
  
        columnindexes.append(jk)

        delta = R_row[jk]
        if delta == 0:
            break
        U = (A[:,jk] - sum(histU[l]*histV[l][jk] for l in range(len(histU)))) / delta
        V = R_row

        histU.append(U)
        histV.append(V)

        normA = np.sqrt(normA**2+(np.linalg.norm(U)*np.linalg.norm(V))**2+
                        2*U@V*sum(histU[i]@histV[i] for i in range (len(histU)-1)))
        if (np.linalg.norm(U) * np.linalg.norm(V) <= eps*normA):
            break

    return histU, histV

def A_reconstruction(A,eps):
    histU,histV = aca_pp(A,eps)
    return np.sum(np.outer(histU[i],histV[i]) for i in range (len(histU)))

N = 1000
A = rang_faible_random(N,N,int(N/5))

AA = A_reconstruction(A,10**(-1))
plt.plot(np.arange(N),np.linalg.svdvals(AA))
plt.show()

print(np.linalg.norm(AA-A))