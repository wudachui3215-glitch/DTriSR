import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity


def normalize_graph(a):
    a = np.maximum((a + a.T) / 2, 0).astype(np.float32)
    np.fill_diagonal(a, 0)
    row_sum = a.sum(axis=1, keepdims=True)
    p = a / np.maximum(row_sum, 1e-12) / 2
    np.fill_diagonal(p, 0.5)
    return p


def knn(a, k, normalize=False):
    a = a.copy()
    np.fill_diagonal(a, 0)
    k = min(k, len(a) - 1)
    idx = np.argpartition(a, -k, axis=1)[:, -k:]
    selected = np.zeros_like(a)
    np.put_along_axis(selected, idx, np.take_along_axis(a, idx, axis=1), axis=1)
    if normalize:
        np.fill_diagonal(selected, 1)
        return selected / np.maximum(selected.sum(axis=1, keepdims=True), 1e-12)
    return np.maximum(selected, selected.T)


def snf(views, k, iterations):
    """SNF-style cross-view diffusion with KNN transition matrices."""
    p = [normalize_graph(v) for v in views]
    transitions = [knn(v, k, normalize=True) for v in views]
    for _ in range(iterations):
        updated = []
        for i, s in enumerate(transitions):
            other = sum(p[j] for j in range(len(p)) if j != i) / (len(p) - 1)
            updated.append(normalize_graph(s @ other @ s.T))
        p = updated
    fused = sum(p) / len(p)
    return (fused + fused.T) / 2


def build_similarity_graphs(features, config):
    graphs = []
    descriptions = []
    for axis, x in enumerate(features):
        cosine = np.clip(cosine_similarity(x), 0, 1).astype(np.float32)
        if axis == 2:
            other = np.clip(x, 0, 1).copy()
            names = ["cosine_of_disease_semantic_profiles", "provided_disease_semantic_similarity"]
        else:
            distances = pairwise_distances(x, metric="euclidean").astype(np.float32)
            k = min(config["snf_k"], len(x) - 1)
            local = np.partition(distances, k, axis=1)[:, 1:k + 1].mean(axis=1)
            scale = (local[:, None] + local[None, :] + distances) / 3
            other = np.exp(-(distances ** 2) / np.maximum(2 * scale ** 2, 1e-12))
            names = ["attribute_cosine", "attribute_local_gaussian_kernel"]
        fused = snf([cosine, other], config["snf_k"], config["snf_iterations"])
        graphs.append(knn(fused, config["graph_k"]).astype(np.float32))
        descriptions.append({"node_type": ["miRNA", "drug", "disease"][axis], "views": names,
                             "independent_functional_view": False,
                             "note": "Two mathematical views of available attributes; no external gene functional evidence"})
    return graphs, descriptions
