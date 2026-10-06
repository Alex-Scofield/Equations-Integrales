import math
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

def rang_faible_random(N,r):
    A = np.random.rand(N,N)
    for i in range (N-r):
        A[i] = A[-1]*np.random.rand()
    return A

def rang_faible(N,r):
    col1 = np.random.rand(N)
    A = np.zeros((N,N))
    for i in range(N):
        A[i,:] = col1
    for i in range (r):
        A[i,i] = -A[i,i]+np.random.rand()
    return A

Ns = np.linspace(100,1000,num=50)
r = 50
vals = []

for N in Ns:
    vals.append(sp.linalg.svdvals(rang_faible_random(int(N),r))[0])

plt.plot(Ns,vals)
plt.show()