import numpy as np
import matplotlib.pyplot as plt
import os
import colorsys



# Définition du type de données structuré correspondant EXACTEMENT à la struct DOF du C++
# 2 doubles (pos_x, pos_y) et 1 int (index). Sous un OS 64-bit, un int fait 4 octets
# mais est aligné sur 8 octets (padding), la structure fait donc 24 octets au total.
dof_dt = np.dtype([
    ('pos_x', np.float64),
    ('pos_y', np.float64),
    ('index', np.int32),
    ('_padding', np.int32) # Alignement mémoire C++ automatique
])

fichier_bin = "arbre_feuilles.bin"

if not os.path.exists(fichier_bin):
    raise FileNotFoundError(f"Le fichier '{fichier_bin}' n'existe pas. Lancez d'abord le code C++.")

# Lecture du fichier binaire
with open(fichier_bin, "rb") as f:
    # 1. Lire le nombre total de feuilles (uint64_t = 8 octets)
    nb_feuilles = np.fromfile(f, dtype=np.uint64, count=1)[0]
    print(f"Nombre total de feuilles détectées : {nb_feuilles}")
    
    feuilles_data = []
    
    # 2. Lire chaque feuille séquentiellement
    for _ in range(nb_feuilles):
        taille_feuille = np.fromfile(f, dtype=np.uint64, count=1)[0]
        # Lire le bloc de DOFs correspondant à cette feuille
        dofs = np.fromfile(f, dtype=dof_dt, count=int(taille_feuille))
        feuilles_data.append(dofs)

# --- CONFIGURATION DU TRACÉ MATPLOTLIB ---
plt.figure(figsize=(9, 9))
ax = plt.subplot(111, aspect='equal')

# Génération de couleurs distinctes et éclatantes
# On génère 'nb_feuilles' teintes également réparties entre 0 et 1
nb_feuilles = len(feuilles_data)
couleurs = []
for i in range(nb_feuilles):
    # Teinte répartie, Saturation forte (0.9), Luminosité excellente (0.9)
    rgb = colorsys.hsv_to_rgb(i / nb_feuilles, 0.9, 0.9)
    couleurs.append(rgb)

# Mélange pseudo-aléatoire pour éviter que deux feuilles voisines 
# dans le tableau aient une teinte trop proche
np.random.seed(42)  # Fixe la graine pour avoir le même rendu à chaque run
np.random.shuffle(couleurs)

# Affichage géométrique
for idx, feuilles in enumerate(feuilles_data):
    ax.scatter(
        feuilles['pos_x'], 
        feuilles['pos_y'], 
        color=couleurs[idx], 
        s=25,
        label=f"Feuille {idx}" if nb_feuilles <= 8 else "" # Légende uniquement si peu de feuilles
    )

ax.set_title(f"Visualisation des {nb_feuilles} feuilles lues depuis le C++")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.grid(True, linestyle='--', alpha=0.5)

if nb_feuilles <= 8:
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# plt.figure(figsize=(9, 9))
# ax = plt.subplot(111, aspect='equal')
# cmap = plt.get_cmap('gist_rainbow')

# # Affichage géométrique
# for idx, feuilles in enumerate(feuilles_data):
#     # Si l'indice est pair -> Vert, si impair -> Magenta
#     couleur_alt = 'limegreen' if idx % 2 == 0 else 'darkmagenta'
    
#     ax.scatter(
#         feuilles['pos_x'], 
#         feuilles['pos_y'], 
#         color=couleur_alt, 
#         s=25
#     )
# ax.set_title(f"Visualisation des {nb_feuilles} feuilles lues depuis le C++")
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.grid(True, linestyle='--', alpha=0.5)

# plt.show()
