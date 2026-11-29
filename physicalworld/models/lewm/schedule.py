"""Paper update-based warmup/cosine using the native PyTorch scheduler."""
import math
from torch.optim.lr_scheduler import LambdaLR


def warmup_updates(total_updates, warmup_fraction):
    """Return the number of linear warmup updates: ``warmup_fraction`` of the updates, at least one."""
    return max(1, int(warmup_fraction * total_updates))


def warmup_cosine(optimizer, total_updates, warmup_fraction):
    """Linear warmup over :func:`warmup_updates` updates, then a cosine decay to zero at ``total_updates``."""
    if total_updates < 1:
        raise ValueError("Training requires at least one optimizer update")
    warmup = warmup_updates(total_updates, warmup_fraction)
    def multiplier(step):
        if step < warmup:
            return step / warmup
        return (1 + math.cos(math.pi * (step - warmup)/max(1, total_updates - warmup))) / 2
    return LambdaLR(optimizer, multiplier)
