import numpy as np
import os
import sys 
chemin = r"C:\Users\ricar\Desktop\Master\Bloc 1\Redes\COMPARTIDO\Equations-Integrales\BEM"
sys.path.append(chemin)

import bem

gamma_euler=0.5772156649

def b(n_q,gamma,uinc):
    """return a vector of size $N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    return np.array([-bem.segement_quadrature(uinc, n_q, a, b) for (a,b) in gamma])

def Atp2(n_q,gamma):
    """return a matrix of size $N\times N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    A=np.zeros(n_q,n_q)
    for e in range(0,n_q-1):
        for i in range(0,n_q-1):
            A[e,i]=bem.green_segment_quadrature(bem.green_segment_quadrature(G, x, n_q, gamma[0,i], gamma[1,i]),y,n_q, gamma[0,e], gamma[1,e])
    return A

def Atp2_q5(k,n_q,gamma):
    """return a matrix of size $N\times N$ where $N$ is the the number of of bounded domain in the mesh of $\Gamma$"""
    A=np.zeros(n_q,n_q)
    for e in range(0,n_q-1):
        for i in range(0,n_q-1):
            if i!=e:
                A[e,i]=bem.green_segment_quadrature(bem.green_segment_quadrature(G, x, n_q, gamma[0,i], gamma[1,i]),y,n_q, gamma[0,e], gamma[1,e])
            
        c=  (1j/4)-(1/(2*np.pi)*(np.log(k/2))+gamma_euler) 
        A[e,e]=c*(gamma[1,e]-gamma[0,e])*(gamma[1,e]-gamma[0,e])
    return A

