
import os
import colorsys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle, Patch
from matplotlib.collections import PatchCollection


# =========================================================
# CONFIGURATION
# =========================================================

CONFIGURATIONS = [
    "circle_median",
    "circle_middle",
    "circle_mixte",

    "square_median",
    "square_middle",
    "square_mixte",

    "random_square_median",
    "random_square_middle",
    "random_square_mixte",

    "square_shuffled_median",
    "square_shuffled_middle",
    "square_shuffled_mixte"
]

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


# =========================================================
# GENERATION DES COULEURS ALEATOIRES
# =========================================================

def generate_random_colors(n, seed=42):

    rng = np.random.default_rng(seed)

    colors = []

    for i in range(n):

        hue = rng.random()
        saturation = rng.uniform(0.65, 0.95)
        value = rng.uniform(0.75, 1.0)

        color = colorsys.hsv_to_rgb(
            hue,
            saturation,
            value
        )

        colors.append(color)

    return colors


# =========================================================
# RECHERCHE DES FICHIERS CSV
# =========================================================

def find_file(filename):

    path = Path(filename)

    if path.exists():
        return path

    return None


# =========================================================
# AFFICHAGE DU MAILLAGE ET DES FEUILLES
# =========================================================

def plot_mesh(name):

    filename = find_file(name + "_dofs.csv")

    if filename is None:
        print(f"Fichier absent : {name}_dofs.csv")
        return False

    df = pd.read_csv(filename)

    fig, ax = plt.subplots(figsize=(10, 10))

    leaf_ids = sorted(df["leaf_id"].unique())

    # Une couleur aléatoire par feuille
    colors = generate_random_colors(
        len(leaf_ids),
        seed=42
    )

    color_map = {
        leaf_id: colors[i]
        for i, leaf_id in enumerate(leaf_ids)
    }

    # -----------------------------------------------------
    # Contour géométrique
    # -----------------------------------------------------

    # On utilise original_index pour retrouver l'ordre
    # géométrique initial, même pour random_square.

    df_ordered = df.sort_values("original_index")

    x = df_ordered["x"].to_numpy()
    y = df_ordered["y"].to_numpy()

    ax.plot(
        np.append(x, x[0]),
        np.append(y, y[0]),
        color="black",
        linewidth=0.5,
        alpha=0.35,
        zorder=1
    )

    # -----------------------------------------------------
    # Boîtes englobantes des feuilles
    # -----------------------------------------------------

    for leaf_id in leaf_ids:

        leaf = df[df["leaf_id"] == leaf_id]

        xmin = leaf["x"].min()
        xmax = leaf["x"].max()

        ymin = leaf["y"].min()
        ymax = leaf["y"].max()

        rectangle = Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            fill=False,
            edgecolor=color_map[leaf_id],
            linewidth=1.0,
            alpha=0.9,
            zorder=2
        )

        ax.add_patch(rectangle)

    # -----------------------------------------------------
    # Points colorés par feuille
    # -----------------------------------------------------

    for leaf_id in leaf_ids:

        leaf = df[df["leaf_id"] == leaf_id]

        ax.scatter(
            leaf["x"],
            leaf["y"],
            color=color_map[leaf_id],
            s=13,
            edgecolors="black",
            linewidths=0.15,
            zorder=3
        )

    # -----------------------------------------------------
    # Mise en forme
    # -----------------------------------------------------

    ax.set_title(
        f"Maillage et feuilles : {name}\n"
        f"{len(df)} DOFs - {len(leaf_ids)} feuilles"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{name}_mesh.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Maillage genere : {name}_mesh.png")

    return True


# =========================================================
# AFFICHAGE DE LA PARTITION DE LA H-MATRICE
# =========================================================

def plot_matrix(name):

    filename = find_file(name + "_matrix.csv")

    if filename is None:
        print(f"Fichier absent : {name}_matrix.csv")
        return False

    df = pd.read_csv(filename)

    fig, ax = plt.subplots(figsize=(11, 11))

    admissible_patches = []
    non_admissible_patches = []

    # -----------------------------------------------------
    # Création des rectangles
    # -----------------------------------------------------

    for _, block in df.iterrows():

        row_min = int(block["row_min"])
        row_max = int(block["row_max"])

        col_min = int(block["col_min"])
        col_max = int(block["col_max"])

        width = col_max - col_min + 1
        height = row_max - row_min + 1

        rectangle = Rectangle(
            (col_min, row_min),
            width,
            height
        )

        if int(block["admissible"]) == 1:
            admissible_patches.append(rectangle)
        else:
            non_admissible_patches.append(rectangle)

    # -----------------------------------------------------
    # Blocs non-admissibles : bleu foncé
    # -----------------------------------------------------

    if non_admissible_patches:

        collection_blue = PatchCollection(
            non_admissible_patches,
            facecolor="#172554",
            edgecolor="black",
            linewidth=0.12,
            alpha=1.0
        )

        ax.add_collection(collection_blue)

    # -----------------------------------------------------
    # Blocs admissibles : jaune vif
    # -----------------------------------------------------

    if admissible_patches:

        collection_yellow = PatchCollection(
            admissible_patches,
            facecolor="#FACC15",
            edgecolor="black",
            linewidth=0.12,
            alpha=1.0
        )

        ax.add_collection(collection_yellow)

    # -----------------------------------------------------
    # Mise en forme
    # -----------------------------------------------------

    N = max(
        int(df["row_max"].max()),
        int(df["col_max"].max())
    ) + 1

    ax.set_xlim(0, N)
    ax.set_ylim(N, 0)

    ax.set_aspect("equal")

    ax.set_xlabel("Indice colonne")
    ax.set_ylabel("Indice ligne")

    ax.set_title(
        f"Partition de la H-matrice : {name}\n"
        f"{len(admissible_patches)} blocs admissibles - "
        f"{len(non_admissible_patches)} blocs non-admissibles"
    )

    legend_elements = [
        Patch(
            facecolor="#FACC15",
            edgecolor="black",
            label="Admissible"
        ),
        Patch(
            facecolor="#172554",
            edgecolor="black",
            label="Non-admissible"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper right"
    )

    ax.grid(False)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{name}_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Matrice generee : {name}_matrix.png")

    return True


# =========================================================
# EXECUTION ET SUPPRESSION DES CSV
# =========================================================

for name in CONFIGURATIONS:

    print("\n" + "=" * 55)
    print(f"Traitement de : {name}")
    print("=" * 55)

    dofs_file = find_file(name + "_dofs.csv")
    matrix_file = find_file(name + "_matrix.csv")

    # Génération des deux figures
    mesh_ok = plot_mesh(name)
    matrix_ok = plot_matrix(name)

    # On supprime les CSV uniquement si les deux figures
    # ont été générées correctement.
    if mesh_ok and matrix_ok:

        for filename in [dofs_file, matrix_file]:

            if filename is not None and filename.exists():
                filename.unlink()
                print(f"CSV supprime : {filename}")

    else:
        print("Attention : CSV conserves car une figure manque.")


# =========================================================
# FIN
# =========================================================

print("\n" + "=" * 55)
print("TOUTES LES CONFIGURATIONS ONT ETE TRAITEES.")
print(f"Figures disponibles dans : {PLOTS_DIR}/")
print("=" * 55)
