import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_h_matrix(filename, output_png="hmatrice_structure.png"):
    fig, ax = plt.subplots(figsize=(8, 8))
    max_val = 0
    
    with open(filename, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            
            # Lecture des 5 colonnes
            min_x, max_x, min_y, max_y, est_admissible = map(int, line.split())
            max_val = max(max_val, max_x, max_y)
            
            width = max_x - min_x + 1
            height = max_y - min_y + 1
            
            # Sélection de la couleur selon le type
            # 1 = Admissible (Bleu), 0 = Incompressible (Rouge)
            color = '#66b2ff' if est_admissible == 1 else '#ff6666'
            
            rect = patches.Rectangle((min_x, min_y), width, height, 
                                     linewidth=1.2, edgecolor='black', 
                                     facecolor=color)
            ax.add_patch(rect)
            
    ax.set_xlim(0, max_val + 1)
    ax.set_ylim(0, max_val + 1)
    ax.set_aspect('equal')
    ax.invert_yaxis() 
    
    # Légende personnalisée
    legend_elements = [
        patches.Patch(facecolor='#66b2ff', edgecolor='black', label='Admissible (Low-Rank / Bleu)'),
        patches.Patch(facecolor='#ff6666', edgecolor='black', label='Incompressible (Full-Rank / Rouge)')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.title("Partitionnement de la H-Matrix (Rouge vs Bleu)")
    plt.xlabel("Indices Cible Y")
    plt.ylabel("Indices Source X")
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    
    # --- SAUVEGARDE EN PNG ---
    # dpi=300 garantit une image nette pour vos rapports de TP
    # bbox_inches='tight' empêche le rognage des axes ou de la légende
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"Image enregistrée avec succès sous : {output_png}")
    
    # Facultatif : vous pouvez commenter plt.show() si vous exécutez le script 
    # en boucle ou à distance et que vous ne voulez pas ouvrir de fenêtre
    plt.show()

if __name__ == "__main__":
    plot_h_matrix("matrix_partition.txt")
