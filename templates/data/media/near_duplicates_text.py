def find_similar(fingerprints: pd.Series, others: pd.Series) -> np.ndarray:
    """Find samples that are almost the same as one of the others.

    Args:
        fingerprints: Fingerprints of some samples.
        others: Fingerprints that they are compared with.

    Returns:
        For each of the first samples, how many of the others are similar.
    """
    counts = others[others.fillna("") != ""].value_counts()
    return np.asarray(fingerprints.map(counts).fillna(0), dtype=int)
