from collections.abc import Sequence


def index_batches(texts: Sequence[str], indices: Sequence[int], batch_chars: int) -> list[list[int]]:
    """Group `indices` in order, closing a batch after the text that brings its total to `batch_chars`.

    An oversized text closes the batch it joins. Indices need not be contiguous.
    """
    batches: list[list[int]] = []
    current: list[int] = []
    running = 0
    for i in indices:
        current.append(i)
        running += len(texts[i])
        if running >= batch_chars:
            batches.append(current)
            current = []
            running = 0
    if current:
        batches.append(current)
    return batches
