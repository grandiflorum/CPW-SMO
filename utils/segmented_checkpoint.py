from typing import Callable, List, Sequence, TypeVar

from torch import Tensor
from torch.utils.checkpoint import checkpoint

T = TypeVar("T")

def chunked(items: Sequence[T], size: int) -> List[List[T]]:
    items = list(items)
    if not items:
        return []
    if size is None or size <= 0 or size >= len(items):
        return [items]
    return [items[i:i + size] for i in range(0, len(items), size)]


def checkpointed_sum(
    chunks: Sequence[Sequence[T]],
    fn: Callable[[Sequence[T]], Tensor],
    *,
    use_checkpoint: bool = True,
) -> Tensor:
    total: Tensor = None
    for chunk in chunks:
        out = checkpoint(fn, chunk, use_reentrant=False) if use_checkpoint else fn(chunk)
        total = out if total is None else total + out
    if total is None:
        raise ValueError("checkpointed_sum requires at least one chunk")
    return total
