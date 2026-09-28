import numpy as np
import os
import sys 
chemin="/Users/romain/Documents/GitHub/Equations-Integrales/BEM"
sys.path.append(chemin)
import bem as bem

def b(n_q,gamma,uinc):
    """return a vector of size $N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    return np.array([-bem.segement_quadrature(uinc, n_q, a, b) for (a,b) in gamma])

def Atp2(n_q,gamma):
    """return a matrix of size $N\times N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    A=np.matrix(n_q,n_q)
    for e in range(0,n_q-1):
        for i in range(0,n_q-1):
            A[e,i]=bem.green_segment_quadrature(bem.green_segment_quadrature(G, x, n_q, gamma[0,i], gamma[1,i]),y,n_q, gamma[0,e], gamma[1,e])
    return A

def Atp2_q5(n_q,gamma):
    """return a matrix of size $N\times N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    A=np.matrix(n_q,n_q)
    for e in range(0,n_q-1):
        for i in range(0,n_q-1):
            if i!=e:
                A[e,i]=bem.green_segment_quadrature(bem.green_segment_quadrature(G, x, n_q, gamma[0,i], gamma[1,i]),y,n_q, gamma[0,e], gamma[1,e])
            else:
                te=(gamma[1,i]-gamma[0,i])/np.linalg.norm(gamma[1,i]-gamma[0,i])
                A[e,i]=bem.green_segment_quadrature(-(1/2*np.pi)*((lambda x:gamma[1,i]-x)*te*np.log(np.linalg.norm())),x,n_q, gamma[0,e], gamma[1,e])
    return A

