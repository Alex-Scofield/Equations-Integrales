import numpy as np
from quadrature import *
from scipy.special import hankel1 as H
import cmath

k=1
taille=3
gamma = np.array([
                    [[1,2],[2,3]],
                    [[3,4],[4,5]],
                    [[5,6],[7,8]] ])
p_e=np.array([1,2,3])
n_q=3
x=np.array([[3,4],[5,6]])

def G(x,y):
    return (1j/4)*H(0,k*np.linalg.norm(x-y))

def A():
    A=np.empty(taille,dtype=complex)
    B=np.empty(taille,dtype=complex)
    for i in range(0,taille):
        A[i]=quad_green(G,x[0],n_q,gamma[i,0],gamma[i,1])
        B[i]=quad_green(G,x[1],n_q,gamma[i,0],gamma[i,1])
    return np.matrix([A,B])

A=A()
u=A@p_e

print(u)
