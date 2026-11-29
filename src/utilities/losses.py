import torch
import torch.nn.functional as F


def cross_entropy_with_targets(logits, targets):
    """Cross entropy for class indices, one-hot labels, or Mixup distributions."""
    if targets.ndim == 1:
        return F.cross_entropy(logits.float(), targets.long())

    # Keep fractional targets; float32 also stabilizes log-softmax under AMP.
    # Explicit soft-label CE supports the older PyTorch versions used on Jetson.
    log_probs = F.log_softmax(logits.float(), dim=1)
    return -(targets.float() * log_probs).sum(dim=1).mean()


def legacy_argmax_cross_entropy(logits, targets):
    """REPRODUCES A KNOWN BUG of the original training code (paper v1 numbers).

    Original code: CrossEntropyLoss(logits, argmax(labels.long())). With Mixup,
    labels are fractional (e.g. 0.3 / 0.7), `.long()` truncates them to all zeros
    and argmax then returns class 0, so ~half of the training samples are trained
    towards class 0. Only enabled with --legacy_label_bug True, for comparison runs.
    """
    if targets.ndim == 1:
        return F.cross_entropy(logits, targets.long())
    return F.cross_entropy(logits, torch.argmax(targets.long(), dim=1))
