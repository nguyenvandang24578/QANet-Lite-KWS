import torch.nn.functional as F


def cross_entropy_with_targets(logits, targets):
    """Cross entropy for class indices, one-hot labels, or Mixup distributions."""
    if targets.ndim == 1:
        return F.cross_entropy(logits.float(), targets.long())

    # Keep fractional targets; float32 also stabilizes log-softmax under AMP.
    # Explicit soft-label CE supports the older PyTorch versions used on Jetson.
    log_probs = F.log_softmax(logits.float(), dim=1)
    return -(targets.float() * log_probs).sum(dim=1).mean()
