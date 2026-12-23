def find_similar(fingerprints: pd.Series, others: pd.Series) -> np.ndarray:
    """Find samples that are almost the same as one of the others.

    Args:
        fingerprints: Fingerprints of some samples.
        others: Fingerprints that they are compared with.

    Returns:
        For each of the first samples, how many of the others are similar.
    """
    length = int(max(fingerprints.str.len().max(), others.str.len().max()))

    def bits(values: pd.Series) -> np.ndarray:
        rows = [list(bytes.fromhex(value.ljust(length, "0"))) for value in values.fillna("")]
        table = np.array(rows, dtype=np.uint8).reshape(len(rows), length // 2)
        return np.unpackbits(table, axis=1).astype(np.int32)

    first, second = bits(fingerprints), bits(others)
    usable, limit = second.any(axis=1), DIFFERENT_SHARE * first.shape[1]
    counts = np.zeros(len(first), dtype=int)
    for start in range(0, len(first), 1000):
        rows = first[start : start + 1000]
        equal_ones = rows @ second.T
        different = rows.sum(axis=1)[:, None] + second.sum(axis=1)[None, :] - 2 * equal_ones
        counts[start : start + 1000] = ((different <= limit) & usable).sum(axis=1)
    return np.where(first.any(axis=1), counts, 0)
