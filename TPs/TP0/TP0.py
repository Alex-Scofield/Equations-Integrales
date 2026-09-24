import math
import numpy as np
import scipy.stats as scs
import matplotlib.pyplot as plt
import numpy.random as rd
from time import time
import pandas as pd
import matplotlib.cm as cm
from scipy.special import jv, hankel1 #Fonctions de Bessel et Hankerl

##################################################
#1. Solution analytique et troncature de la serie
##################################################

def coeff_sol_tronque(N,a,k):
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

def sol_trunque(N,a,k,r,theta):
    # N == mode de troncature de la serie
    # a == rayon du disque
    # k == norme du vecteur d'ondes
    # (r,theta) == point où on calcule la solution
    # Retourne l'onde reffracté trounqué au mode N au point (r,theta)
    coeff_pos, coeff_neg = coeff_sol_tronque(N,a,k)
    sol = 0
    for i in range (len(coeff_pos)):
        if (i==0):
            sol += coeff_pos[0]*hankel1(i,k*r)
        else:
            sol += coeff_pos[i]*hankel1(i,k*r)*np.exp(1j*i*theta)
            sol += coeff_neg[i-1]*hankel1(-i,k*r)*np.exp(1j*(-i)*theta)
    return sol

def onde_incident(r,theta,k):
    # k == norme du vecteur d'ondes
    # (r,theta) == point où on calcule la solution 
    # Retourne l'onde incident
    return np.exp(-1j*k*r*np.cos(theta))

def test_borde(N_list,a,k,theta):
    # N_list == list de modes de troncature de la serie
    # a == rayon du disque
    # k == norme du vecteur d'ondes
    # theta == point où on calcule la norme
    # Retourne la norme de la somme entre onde incident et reffracté
    # Si le code marche bien, ça approche zéro
    u_inc = onde_incident(a,theta,k)
    errs = []
    for N in N_list:
        u_plus = sol_trunque(N,a,k,a,theta)
        errs.append(np.abs(u_inc+u_plus))
    return errs

def test_ka(ka_list):
    # ka_list == list de valeurs du ka à tester
    # Retourne une liste de valeurs de N tq on arrive au precision d'ordinateur
    eps = 10**(-13)
    a = 1
    N = 5
    N_list = []
    err = 10
    for k in ka_list:
        u_inc = onde_incident(a,0,k)
        while(err>eps):
            N += 1
            u_plus = sol_trunque(N,a,k,a,0)
            err = np.abs(u_inc+u_plus)
        N_list.append(N)
        N = 5
        err = 10
    return N_list

def formule_fit(ka):
    # ka == produit k*a
    # Retourne un valeur "optimal" de N pour un certain ka
    ka = np.asarray(ka)
    a = 0.0008
    b = 0.6243
    c = -8.0511
    return ((-b+np.sqrt(b**2-4*a*(c-ka)))/(2*a)).astype(int)

#Comportement de N en fixant ka=1
# N_list = [1,5,10,50,100,150]
# k = 1
# a = 1
# theta_list = [0,np.pi/4,np.pi/2,np.pi,3*np.pi/2]

# for theta in theta_list:
#     errs = test_borde(N_list,a,k,theta)
#     plt.loglog(N_list,errs,"o--",label=f"θ={theta}")
#     plt.xlabel("N")
#     plt.ylabel("$|u_{inc}+u^+|$")
#     plt.title("Test de correction de la implementation (ka = 1)")
# plt.legend()
# plt.show()

# Evolution de N optimal en fonction de ka
# ka_list = [0,1,2,3,4,5,10,20,30,50,75,100,150,200]
# Nfit_list = formule_fit(ka_list)
# print(Nfit_list)
# N_list = test_ka(ka_list)
# print(N_list)
# plt.plot(ka_list,N_list,"o-",label="Points testés")
# plt.plot(ka_list,Nfit_list,label="Formule ajustée")
# plt.xlabel("ka")
# plt.ylabel("N")
# plt.title("Evolution de N optimal en fonction de ka")
# plt.legend()
# plt.show()

##################################################
#2. Mallaige du bord du disc
##################################################

def mesh_disque(N,R):
    # N == nº de points
    # R == rayon du disque
    # Output: points du maillage
    angles = np.linspace(0,2*np.pi,N,endpoint=False) #Angles des points
    return [R*np.cos(angles),R*np.sin(angles)] #Coordonnés des points

#Graphique - comprobation des rayons
# coords = mesh_disque(100,1)
# plt.plot(coords[0],coords[1],"o--", label="Rayon = 1")
# coords = mesh_disque(100,2)
# plt.plot(coords[0],coords[1],"o--", label="Rayon = 2")
# coords = mesh_disque(100,5)
# plt.plot(coords[0],coords[1],"o--", label="Rayon = 5")
# plt.xlabel("x")
# plt.ylabel("y")
# plt.title("Maillages du disques")
# plt.legend()
# plt.show()

def milieux_normales_longeur(N, R):
    # N == nº de points
    # R == rayon du disque
    # Output: milieux des segments, normales exterieures unitaires, longueurs
    angles = np.linspace(0,2*np.pi,N,endpoint=False)
    theta_mid = angles+np.pi/N         
    milieux = np.array([R*np.cos(theta_mid),R*np.sin(theta_mid)])
    normales = np.array([np.cos(theta_mid),np.sin(theta_mid)])
    longueur = 2*np.pi*R/N
    return milieux,normales,longueur

# Test du maillage complet avec des normales
# N = 100
# R = 1
# coords = mesh_disque(N, R)
# milieux, normales, longueur = milieux_normales_longeur(N, R)

# plt.plot(coords[0],coords[1],"o-",color="tab:blue",label="Noeuds / segments")
# #plt.plot(milieux[0],milieux[1],"s", color="tab:orange", markersize=5, label="Milieux des segments")
# plt.quiver(milieux[0], milieux[1], normales[0], normales[1],
#            color="tab:red", scale=12, width=0.005, label="Normales exterieures")
# plt.xlabel("x")
# plt.ylabel("y")
# plt.title(f"Maillage du disque (N={N}, R={R}) avec normales exterieures")
# plt.legend(loc="upper right")
# plt.show()

##################################################
#3. Calcul du trace normale
##################################################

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

def aprox_trace_normale(h,a,k,theta,N):
    # k == nº d'ondes
    # a == rayon du disque
    # N == entier de troncature
    # theta == angle ou on evalue
    # h == constant d' apoximation de la derivée
    # Retourne la solution approximée du trace normale
    return (sol_trunque(N,a,k,a+h,theta)-sol_trunque(N,a,k,a-h,theta))/(2*h)

def check_order_2_varying_k(hs,ks,theta=0.0):
    # hs == array de valeurs de h
    # ks == array de valeursde ka
    # theta == valeur de theta fixé à l'évaluation
    # Retourne les eurreurs d'ordre 2 de la solution approximée
    ref = []
    for h in hs:
        ref.append(h**2)
    errs = []
    for k in ks:
        N = formule_fit(k)
        q = trace_normale(theta,k,1,N)
        for h in hs:
            qapp = aprox_trace_normale(h,1,k,theta,N)
            errs.append(np.abs(q-qapp))
        plt.loglog(hs,errs,"o-",label=f"ka={k}")
        errs = []
    plt.loglog(hs,ref,label="Pente 2") #Reference
    plt.xlabel("h")
    plt.ylabel("|q-q_{app}|")
    plt.legend()
    plt.title(f"Comprobation order 2 avec θ={theta} constante")
    plt.show()

def check_order_2_varying_theta(hs,thetas,k=50):
    # hs == array de valeurs de h
    # k == valeurs de ka fixé a l'évaluation
    # thetas == array de valeurs de theta
    # Retourne les eurreurs d'ordre 2 de la solution approximée
    ref = []
    for h in hs:
        ref.append(h**2)
    errs = []
    N = formule_fit(k)
    for theta in thetas:
        q = trace_normale(theta,k,1,N)
        for h in hs:
            qapp = aprox_trace_normale(h,1,k,theta,N)
            errs.append(np.abs(q-qapp))
        plt.loglog(hs,errs,"o-",label=f"θ={theta}")
        errs = []
    plt.loglog(hs,ref,label="Pente 2") #Reference
    plt.xlabel("h")
    plt.ylabel("|q-q_{app}|")
    plt.legend()
    plt.title(f"Comprobation order 2 avec ka={k} constante")
    plt.show()

# Comprobation des calculs
# ks = [10,50,100,1000]
# thetas= [0,np.pi/4,np.pi/2,np.pi,7*np.pi/8]
# hs = [10**(-2),10**(-3),10**(-4),10**(-5),10**(-6)]
# check_order_2_varying_k(hs,ks)
# check_order_2_varying_theta(hs,thetas)

##################################################
#4. Construction de la donnée qui sera utilisée dans le TP1.
##################################################

def derivée_totale_au_bord(theta,k,a,N):
    # k == nº d'ondes
    # a == rayon du disque
    # N == entier de troncature
    # theta == angle ou on evalue
    # Retourne la derivée totale (p au poly)
    return -trace_normale(theta,k,a,N)+1j*k*np.cos(theta)*onde_incident(a,theta,k)

#Graphique
# a = 10
# k = 20
# N = 10000
# x = np.linspace(-np.pi,np.pi,N)
# p = derivée_totale_au_bord(x,k,a,formule_fit(k*a))

# plt.plot(x,p.real,label="Partie réele")
# plt.plot(x,p.imag,label = "Partie imaginaire")
# plt.xlabel("θ")
# plt.legend()
# plt.title(f"Derivée totale au bord (k={k},a={a})")
# plt.show()
