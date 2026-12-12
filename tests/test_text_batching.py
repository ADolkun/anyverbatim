import pytest

from anyverbatim.text.batching import index_batches


@pytest.mark.parametrize(
    ("lengths", "indices", "limit", "expected"),
    [
        ([10, 10, 10, 10], [0, 1, 2, 3], 20, [[0, 1], [2, 3]]),
        ([10, 10, 10], [0, 1, 2], 25, [[0, 1, 2]]),
        ([5, 200, 5], [0, 1, 2], 50, [[0, 1], [2]]),
        ([200], [0], 50, [[0]]),
        ([10, 99, 10, 10], [0, 2, 3], 20, [[0, 2], [3]]),
        ([], [], 20, []),
    ],
)
def test_a_batch_closes_after_the_text_that_reaches_the_limit(
    lengths: list[int], indices: list[int], limit: int, expected: list[list[int]]
) -> None:
    assert index_batches(["x" * n for n in lengths], indices, limit) == expected
