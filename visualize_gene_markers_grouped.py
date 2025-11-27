import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Define the gene markers with their cluster information and ranks
markers_data = {
    'Cthrc1': {
        'up': {1: 10, 8: 14},
        'down': {4: 2, 9: 7, 10: 11, 12: 50},
        'go_terms': ['Development', 'Regulation']
    },
    'Ccn1': {
        'up': {1: 94, 5: 98},
        'down': {},
        'go_terms': ['Development', 'Regulation']
    },
    'Igf1': {
        'up': {0: 37, 3: 52},
        'down': {5: 3, 7: 17, 10: 24, 11: 47},
        'go_terms': ['Development', 'Regulation']
    },
    'Il6': {
        'up': {6: 32},
        'down': {},
        'go_terms': ['Development', 'Regulation']
    },
    'Il6st': {
        'up': {0: 88, 3: 26},
        'down': {1: 77},
        'go_terms': ['Development', 'Regulation']
    },
    'Fbn2': {
        'up': {1: 38, 8: 27},
        'down': {0: 70, 4: 26, 9: 66},
        'go_terms': ['Development', 'Regulation']
    },
    'Gdf10': {
        'up': {0: 74},
        'down': {},
        'go_terms': ['Development', 'Regulation']
    },
    'Lrrc17': {
        'up': {7: 30, 8: 35},
        'down': {4: 67, 10: 42, 12: 34},
        'go_terms': ['Development', 'Regulation']
    },
    'Cebpb': {
        'up': {3: 29, 6: 33},
        'down': {1: 98, 2: 74},
        'go_terms': ['Development', 'Regulation']
    },
    'Ifi204': {
        'up': {6: 64},
        'down': {},
        'go_terms': ['Development', 'Regulation']
    },
    'Ctnnbip1': {
        'up': {5: 92},
        'down': {},
        'go_terms': ['Development', 'Regulation']
    },
    'Tnn': {
        'up': {1: 4, 8: 90},
        'down': {},
        'go_terms': ['Fate Commitment']
    },
    'Sfrp1': {
        'up': {3: 3},
        'down': {},
        'go_terms': ['Negative Regulation']
    },
    'Tnfaip6': {
        'up': {6: 2},
        'down': {},
        'go_terms': ['Negative Regulation']
    },
    'Igfbp5': {
        'up': {0: 15, 11: 69},
        'down': {},
        'go_terms': ['Fate Commitment', 'Negative Regulation']
    }
}

# Define GO term groups
go_term_groups = {
    'Development/Regulation': ['Development', 'Regulation'],
    'Fate Commitment': ['Fate Commitment'],
    'Negative Regulation': ['Negative Regulation']
}

# Function to calculate weight from rank (lower rank = higher weight)
def rank_to_weight(rank):
    """Convert rank to weight. Lower rank (e.g., #1) gets higher weight"""
    return 100.0 / rank

# Create matrix for each GO term group
n_clusters = 13
go_terms = list(go_term_groups.keys())
n_go_terms = len(go_terms)

# Initialize matrices
up_matrix = np.zeros((n_clusters, n_go_terms))
down_matrix = np.zeros((n_clusters, n_go_terms))

# Fill matrices with weighted values
for marker, info in markers_data.items():
    marker_go_terms = info['go_terms']

    # Find which GO term groups this marker belongs to
    for go_idx, (go_group_name, go_group_terms) in enumerate(go_term_groups.items()):
        # Check if marker's GO terms overlap with this group
        if any(term in go_group_terms for term in marker_go_terms):
            # Add upregulated values
            for cluster, rank in info['up'].items():
                weight = rank_to_weight(rank)
                up_matrix[cluster, go_idx] += weight

            # Add downregulated values
            for cluster, rank in info['down'].items():
                weight = rank_to_weight(rank)
                down_matrix[cluster, go_idx] += weight

# Normalize to create intensity values
# Combine up and down into a single diverging scale
max_val = max(up_matrix.max(), down_matrix.max())
combined_matrix = up_matrix - down_matrix  # Positive = upregulated, Negative = downregulated

# Create figure
fig, ax = plt.subplots(figsize=(12, 10))

# Create custom colormap: Green (down) -> White (neutral) -> Purple (up)
colors = ['#00FF00', '#90EE90', '#FFFFFF', '#DDA0DD', '#9370DB']
n_bins = 256
cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)

# Create heatmap
vmax = np.abs(combined_matrix).max()
im = ax.imshow(combined_matrix, cmap=cmap, aspect='auto', vmin=-vmax, vmax=vmax)

# Set ticks and labels
ax.set_xticks(np.arange(n_go_terms))
ax.set_yticks(np.arange(n_clusters))
ax.set_xticklabels(go_terms, fontsize=12, fontweight='bold')
ax.set_yticklabels([f'Cluster {i}' for i in range(n_clusters)], fontsize=11)

# Add value annotations in each cell
for i in range(n_clusters):
    for j in range(n_go_terms):
        up_val = up_matrix[i, j]
        down_val = down_matrix[i, j]

        if up_val > 0 or down_val > 0:
            text_parts = []
            if up_val > 0:
                text_parts.append(f'↑{up_val:.1f}')
            if down_val > 0:
                text_parts.append(f'↓{down_val:.1f}')

            text = '\n'.join(text_parts)

            # Determine text color based on background
            cell_value = combined_matrix[i, j]
            text_color = 'white' if abs(cell_value) > vmax * 0.5 else 'black'

            ax.text(j, i, text, ha='center', va='center',
                   color=text_color, fontsize=8, fontweight='bold')

# Add gridlines
ax.set_xticks(np.arange(n_go_terms + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(n_clusters + 1) - 0.5, minor=True)
ax.grid(which='minor', color='gray', linestyle='-', linewidth=1)

# Add colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Weighted Expression Score\n(Upregulated ← → Downregulated)',
               rotation=270, labelpad=30, fontsize=10, fontweight='bold')

# Labels and title
ax.set_xlabel('GO Term Groups', fontsize=13, fontweight='bold')
ax.set_ylabel('Clusters', fontsize=13, fontweight='bold')
ax.set_title('Gene Marker Expression by GO Term Groups\n(Weighted by Rank & Gene Count)',
             fontsize=14, fontweight='bold', pad=20)

# Add legend for arrows
legend_elements = [
    mpatches.Patch(facecolor='#9370DB', edgecolor='black', label='Upregulated (Purple)'),
    mpatches.Patch(facecolor='#00FF00', edgecolor='black', label='Downregulated (Green)'),
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.15, 1), fontsize=10)

# Add note about weighting
note_text = ("Note: Color intensity reflects both the number of genes\n"
             "and their ranking (lower rank = higher weight).\n"
             "Values shown: ↑ upregulated score, ↓ downregulated score")
plt.figtext(0.5, -0.02, note_text, ha='center', fontsize=9, style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()
plt.savefig('/home/user/NLP/gene_markers_heatmap_grouped.png', dpi=300, bbox_inches='tight')
print("Grouped heatmap saved as 'gene_markers_heatmap_grouped.png'")

# Print summary
print("\n" + "="*80)
print("WEIGHTED EXPRESSION SCORES BY GO TERM GROUP")
print("="*80)
for j, go_term in enumerate(go_terms):
    print(f"\n{go_term}:")
    for i in range(n_clusters):
        up_val = up_matrix[i, j]
        down_val = down_matrix[i, j]
        if up_val > 0 or down_val > 0:
            status = []
            if up_val > 0:
                status.append(f"↑{up_val:.1f}")
            if down_val > 0:
                status.append(f"↓{down_val:.1f}")
            print(f"  Cluster {i}: {', '.join(status)}")

plt.show()
