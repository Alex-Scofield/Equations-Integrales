'''
This file implements validation code for the core solver
'''

import numpy as np
from scipy.special import hankel1, jv



####################
## MESH UTILITIES ##
####################


def mesh_disk(N, R):
    '''
    Returns N 1d elements of a disk of radius R in the format [a, b] with a and b the endpoints of the element
    '''
    angles = np.linspace(0,2*np.pi,N,endpoint=False)
    return [np.array([R*np.cos(angle), R*np.sin(angle)]) for angle in angles]


def mesh_to_segments(points):
    '''
    Returns a list of segments from an order list of points defining a 1D mesh
    '''
    segments = [[points[i], points[i + 1]] for i in range(len(points) - 1)]
    segments.append([points[-1], points[0]])
    return segments



#######################
## GREEN'S FUNCTIONS ##
#######################


green_hdd = lambda x, y, k: (1j/4)*hankel1(0, k * np.linalg.norm(x - y))



###################################################################################################
## EXPLICIT SOLUTION FOR HELMHOLTZ EQUATION OUTSIDE OF A DISK WITH DIRICHLET BOUNDARY CONDITIONS ##
###################################################################################################

# hdd for Helmholtz disk Dirichlet

def trace_normale(theta,k,a,N):
    # k == nº d'ondes
    # a == rayon du disque
    # N == entier de troncature
    # theta == angle ou on evalue
    # Retourne la solution analytique du trace normale
    q = 0
    for n in range(-N, N + 1):
        coeff = -(-1j)**n*jv(n,k*a)/hankel1(n,k*a)*(k/2)*(hankel1(n-1, k*a)-hankel1(n+1, k*a))   
        q += coeff*np.exp(1j*n*theta)
    return q


def onde_incident(r,theta,k):
    # k == norme du vecteur d'ondes
    # (r,theta) == point où on calcule la solution 
    # Retourne l'onde incident
    return np.exp(-1j*k*r*np.cos(theta))


def p_explicit_hdd(theta, k, a, N):
    # k == nº d'ondes
    # a == rayon du disque
    # N == entier de troncature
    # theta == angle ou on evalue
    # Retourne la derivée totale (p au poly)
    return -trace_normale(theta,k,a,N)+1j*k*np.cos(theta)*onde_incident(a,theta,k)


def coeff_explicit_hdd(N,a,k):
    # N == mode de troncature de la serie
    # a == rayon du disque
    # k == norme du vecteur d'ondes
    # Retourne les coefficients de l'onde reffracté trounqué au mode N
    coeffs_pos = [] #Coefficients 0 et cas positifs
    coeffs_neg = [] #Coefficient negatifs
    for i in range (N+1):
        if (i==0):
            Hp = hankel1(i,k*a)
            Jp = jv(i,k*a)
            coeffs_pos.append(-(-1j)**i* Jp/Hp)
        else:
            Hp = hankel1(i,k*a)
            Jp = jv(i,k*a)
            Hn = hankel1(-i,k*a)
            Jn = jv(-i,k*a)
            coeffs_pos.append(-(-1j)**(i)* Jp/Hp)
            coeffs_neg.append(-(-1j)**(-i)* Jn/Hn)
    return coeffs_pos, coeffs_neg

def explicit_hdd(N,a,k,r,theta):
    # N == mode de troncature de la serie
    # a == rayon du disque
    # k == norme du vecteur d'ondes
    # (r,theta) == point où on calcule la solution
    # Retourne l'onde reffracté trounqué au mode N au point (r,theta)
    coeff_pos, coeff_neg = coeff_explicit_hdd(N,a,k)
    sol = 0
    for i in range (len(coeff_pos)):
        if (i==0):
            sol += coeff_pos[0]*hankel1(i,k*r)
        else:
            sol += coeff_pos[i]*hankel1(i,k*r)*np.exp(1j*i*theta)
            sol += coeff_neg[i-1]*hankel1(-i,k*r)*np.exp(1j*(-i)*theta)
    return sol

