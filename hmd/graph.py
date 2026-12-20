import numpy as np
import torch


def build_graph(similarities, context_triples, device):
    sizes = [len(a) for a in similarities]
    offsets = np.cumsum([0] + sizes[:-1])
    edges = []
    for axis, sim in enumerate(similarities):
        src, dst = np.nonzero(sim > 0)
        edges.append((src + offsets[axis], dst + offsets[axis], sim[src, dst]))
    for left, right in [(0, 1), (0, 2), (1, 2)]:
        pairs = np.unique(context_triples[:, [left, right]], axis=0)
        src, dst = pairs[:, 0] + offsets[left], pairs[:, 1] + offsets[right]
        edges.append((src, dst, np.ones(len(src), dtype=np.float32)))
        edges.append((dst, src, np.ones(len(src), dtype=np.float32)))
    relations = []
    global_indices, global_weights = [], []
    for src, dst, w in edges:
        # Relation-wise symmetric degree normalization controls relation scale.
        source_degree = np.bincount(src, weights=w, minlength=sum(sizes))
        target_degree = np.bincount(dst, weights=w, minlength=sum(sizes))
        w = w / np.sqrt(np.maximum(source_degree[src] * target_degree[dst], 1e-12))
        index = torch.as_tensor(np.stack([dst, src]), dtype=torch.long, device=device)
        weight = torch.as_tensor(w, dtype=torch.float32, device=device)
        matrix = torch.sparse_coo_tensor(index, weight, (sum(sizes), sum(sizes)), check_invariants=True).coalesce()
        relations.append(matrix)
        global_indices.append(index)
        global_weights.append(weight)
    index = torch.cat(global_indices, dim=1)
    values = torch.cat(global_weights)
    combined = torch.sparse_coo_tensor(index, values, (sum(sizes), sum(sizes)), check_invariants=True).coalesce()
    # All same-type edges are symmetric; cross-type edges occur in both directions.
    degree = torch.zeros(sum(sizes), device=device).scatter_add_(0, combined.indices()[0], combined.values())
    row, col = combined.indices()
    normalized = combined.values() / (degree[row].clamp_min(1e-12) * degree[col].clamp_min(1e-12)).sqrt()
    spectral = torch.sparse_coo_tensor(combined.indices(), normalized, combined.shape, check_invariants=True).coalesce()
    return relations, spectral
