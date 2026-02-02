import torch
import torch.nn.functional as F


def cosine_similarity_feature(f1, f2):
    """
    Compute cosine similarity between two feature maps
    f1, f2: Tensor [B, C, H, W]
    Returns: scalar similarity value
    """

    # Flatten feature maps
    f1 = f1.flatten()
    f2 = f2.flatten()

    # Cosine similarity
    sim = F.cosine_similarity(f1, f2, dim=0)
    return sim.item()


def layerwise_similarity(features_a, features_b):
    """
    Compare feature dictionaries layer-by-layer
    """

    results = {}
    for k in features_a.keys():
        sim = cosine_similarity_feature(features_a[k], features_b[k])
        results[k] = sim

    return results
