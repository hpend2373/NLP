import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

# Define the gene markers and their cluster information
markers_data = {
    'Cthrc1': {
        'up': [1, 8],
        'down': [4, 9, 10, 12],
        'go_terms': ['Development', 'Regulation']
    },
    'Ccn1': {
        'up': [1, 5],
        'down': [],
        'go_terms': ['Development', 'Regulation']
    },
    'Igf1': {
        'up': [0, 3],
        'down': [5, 7, 10, 11],
        'go_terms': ['Development', 'Regulation']
    },
    'Il6': {
        'up': [6],
        'down': [],
        'go_terms': ['Development', 'Regulation']
    },
    'Il6st': {
        'up': [0, 3],
        'down': [1],
        'go_terms': ['Development', 'Regulation']
    },
    'Fbn2': {
        'up': [1, 8],
        'down': [0, 4, 9],
        'go_terms': ['Development', 'Regulation']
    },
    'Gdf10': {
        'up': [0],
        'down': [],
        'go_terms': ['Development', 'Regulation']
    },
    'Lrrc17': {
        'up': [7, 8],
        'down': [4, 10, 12],
        'go_terms': ['Development', 'Regulation']
    },
    'Cebpb': {
        'up': [3, 6],
        'down': [1, 2],
        'go_terms': ['Development', 'Regulation']
    },
    'Ifi204': {
        'up': [6],
        'down': [],
        'go_terms': ['Development', 'Regulation']
    },
    'Ctnnbip1': {
        'up': [5],
        'down': [],
        'go_terms': ['Development', 'Regulation']
    },
    'Tnn': {
        'up': [1, 8],
        'down': [],
        'go_terms': ['Fate Commitment']
    },
    'Sfrp1': {
        'up': [3],
        'down': [],
        'go_terms': ['Negative Regulation']
    },
    'Tnfaip6': {
        'up': [6],
        'down': [],
        'go_terms': ['Negative Regulation']
    },
    'Igfbp5': {
        'up': [0, 11],
        'down': [],
        'go_terms': ['Fate Commitment', 'Negative Regulation']
    }
}

# Create the data matrix
n_clusters = 13  # Clusters 0-12
markers = list(markers_data.keys())
n_markers = len(markers)

# Initialize matrix with 0 (no change)
# 1 = upregulated (purple), -1 = downregulated (green), 0 = no change (white)
data_matrix = np.zeros((n_clusters, n_markers))

# Fill the matrix
for marker_idx, (marker, info) in enumerate(markers_data.items()):
    for cluster in info['up']:
        data_matrix[cluster, marker_idx] = 1
    for cluster in info['down']:
        data_matrix[cluster, marker_idx] = -1

# Create figure
fig, ax = plt.subplots(figsize=(16, 8))

# Define colors: green for downregulated, white for no change, purple for upregulated
colors = ['#00FF00', '#FFFFFF', '#9370DB']  # Green, White, Purple
cmap = ListedColormap(colors)

# Create heatmap
im = ax.imshow(data_matrix, cmap=cmap, aspect='auto', vmin=-1, vmax=1)

# Set ticks and labels
ax.set_xticks(np.arange(n_markers))
ax.set_yticks(np.arange(n_clusters))
ax.set_xticklabels(markers, rotation=45, ha='right', fontsize=10)
ax.set_yticklabels([f'Cluster {i}' for i in range(n_clusters)], fontsize=10)

# Add GO term annotations on top
go_term_positions = {}
for idx, (marker, info) in enumerate(markers_data.items()):
    go_terms_str = ', '.join(info['go_terms'])
    if go_terms_str not in go_term_positions:
        go_term_positions[go_terms_str] = []
    go_term_positions[go_terms_str].append(idx)

# Add GO term labels above the plot
ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks(np.arange(n_markers))
ax2.set_xticklabels([', '.join(markers_data[m]['go_terms']) for m in markers],
                     rotation=45, ha='left', fontsize=8, style='italic')

# Add gridlines
ax.set_xticks(np.arange(n_markers + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(n_clusters + 1) - 0.5, minor=True)
ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

# Add legend
legend_elements = [
    mpatches.Patch(facecolor='#9370DB', edgecolor='black', label='Upregulated (↑)'),
    mpatches.Patch(facecolor='#FFFFFF', edgecolor='black', label='No Change'),
    mpatches.Patch(facecolor='#00FF00', edgecolor='black', label='Downregulated (↓)')
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.15, 1))

# Labels
ax.set_xlabel('Gene Markers', fontsize=12, fontweight='bold')
ax.set_ylabel('Clusters', fontsize=12, fontweight='bold')
ax.set_title('Gene Marker Expression Pattern Across Clusters',
             fontsize=14, fontweight='bold', pad=60)

plt.tight_layout()
plt.savefig('/home/user/NLP/gene_markers_heatmap.png', dpi=300, bbox_inches='tight')
print("Heatmap saved as 'gene_markers_heatmap.png'")
plt.show()

# Print summary
print("\n" + "="*80)
print("SUMMARY OF GENE MARKER EXPRESSION")
print("="*80)
for marker, info in markers_data.items():
    print(f"\n{marker} - GO Terms: {', '.join(info['go_terms'])}")
    if info['up']:
        print(f"  ↑ Upregulated in: Clusters {', '.join(map(str, info['up']))}")
    if info['down']:
        print(f"  ↓ Downregulated in: Clusters {', '.join(map(str, info['down']))}")
