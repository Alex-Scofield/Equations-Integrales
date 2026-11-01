import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

fichier_bin = "partition_hmatrice.bin"

# Chemin de sortie pour l'image PNG
output_png = "/Users/romain/Documents/GitHub/Equations-Integrales/Opti_low_rank/hmatrice_structure.png"


if not os.path.exists(fichier_bin):
    raise FileNotFoundError(f"Le fichier '{fichier_bin}' est introuvable. Lancez d'abord le code C++.")

# 1. Lecture de la structure des blocs
with open(fichier_bin, "rb") as f:
    nb_blocs = int(np.fromfile(f, dtype=np.uint64, count=1)[0])
    
    blocs = []
    max_index = 0
    
    for _ in range(nb_blocs):
        row_min = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        row_max = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        col_min = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        col_max = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        admissible = bool(np.fromfile(f, dtype=np.bool_, count=1)[0])
        
        blocs.append((row_min, row_max, col_min, col_max, admissible))
        max_index = max(max_index, row_max, col_max)

# 2. Dessin du partitionnement (Damier matriciel)
fig, ax = plt.subplots(figsize=(10, 10))
N_total = max_index + 1

for row_min, row_max, col_min, col_max, admissible in blocs:
    largeur = col_max - col_min + 1
    hauteur = row_max - row_min + 1
    
    # Couleur : Bleu pour le Rang faible (Admissible), Rouge pour le Rang plein (Proche)
    couleur = 'royalblue' if admissible else 'crimson'
    alpha_val = 0.6 if admissible else 0.8
    
    # Création du rectangle graphique
    # L'index 0,0 est positionné en haut à gauche
    rect = patches.Rectangle(
        (col_min, row_min), 
        largeur, 
        hauteur, 
        edgecolor='black', 
        facecolor=couleur, 
        linewidth=0.5, 
        alpha=alpha_val
    )
    ax.add_patch(rect)

# Mise en forme du graphique matriciel
ax.set_xlim(0, N_total)
ax.set_ylim(N_total, 0) # Inversion de l'axe Y pour l'indexation de matrice standard
ax.set_aspect('equal')

ax.set_title(f"Structure de Partitionnement de la H-Matrice\n(Total : {nb_blocs} Blocs | N = {N_total} DOFs)")
ax.set_xlabel("Indices des Colonnes (m)")
ax.set_ylabel("Indices des Lignes (n)")

# Ajout des légendes
proche_patch = patches.Patch(color='crimson', alpha=0.8, label='Bloc Proche (Rang Plein / Direct)')
lointain_patch = patches.Patch(color='royalblue', alpha=0.6, label='Bloc Lointain (Rang Faible / Compressible)')
ax.legend(handles=[proche_patch, lointain_patch], loc='upper right')

plt.title(f"Partitionnement H-Matrice ($\eta$ = 1.0)", fontsize=14, pad=15)
plt.xlabel("Index Colonnes", fontsize=12)
plt.ylabel("Index Lignes", fontsize=12)

# Sauvegarde au format PNG et fermeture de la figure
plt.savefig(output_png, bbox_inches='tight', format='png')
plt.close()

print(f"Image enregistrée avec succès sous : {output_png}")
