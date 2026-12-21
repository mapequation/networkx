"""
==================================
Community Detection using Infomap
==================================

Infomap finds communities as groups of nodes in which a random walker tends to
stay for a long time. It searches for the partition that minimizes the map
equation, the length of a code that describes the walker's trajectory.

This example compares Infomap with Louvain on a ring of cliques, a standard
example of the resolution limit of modularity, and then shows the multilevel
hierarchy that :func:`~networkx.algorithms.community.infomap_partitions`
returns.
"""

import matplotlib.pyplot as plt
import networkx as nx


def draw_partition(G, partition, pos, ax, title):
    # Nodes of a ring of cliques are numbered around the ring, so ordering the
    # communities by their smallest node gives neighbors different colors.
    node_color = {}
    for i, community in enumerate(sorted(partition, key=min)):
        for node in community:
            node_color[node] = f"C{i % 10}"
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=40, node_color=[node_color[node] for node in G]
    )
    ax.set_title(title)
    ax.set_axis_off()


# %%
# Flat communities on a ring of cliques
# -------------------------------------
# A ring of 30 cliques of five nodes, each clique joined to the next by a
# single link. The cliques are the natural communities. Modularity
# optimization merges neighboring cliques on rings this large, while the
# map equation keeps them apart.

R = nx.ring_of_cliques(30, 5)
pos = nx.kamada_kawai_layout(R)

infomap = nx.community.infomap_communities(R, seed=1, num_trials=5)
louvain = nx.community.louvain_communities(R, seed=1)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, (name, partition) in zip(
    axes, [("Infomap", infomap), ("Louvain", louvain)], strict=True
):
    codelength = nx.community.map_equation(R, partition)
    draw_partition(
        R,
        partition,
        pos,
        ax,
        f"{name}: {len(partition)} communities\nmap equation {codelength:.2f} bits",
    )
fig.tight_layout()
plt.show()

# %%
# A multilevel hierarchy
# ----------------------
# ``infomap_partitions`` searches for a hierarchy instead of a flat partition
# and yields one partition per level, from the coarsest to the finest. On a
# ring of 12 cliques of six nodes it places the cliques in larger groups of
# neighboring cliques.

H = nx.ring_of_cliques(12, 6)
pos = nx.kamada_kawai_layout(H)
levels = list(nx.community.infomap_partitions(H, seed=0, num_trials=10))

fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 5))
for depth, (ax, level) in enumerate(zip(axes, levels, strict=True), start=1):
    draw_partition(H, level, pos, ax, f"Level {depth}: {len(level)} modules")
fig.tight_layout()
plt.show()
