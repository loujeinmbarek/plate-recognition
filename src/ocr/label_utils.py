def lev1(a, b):
    """True if the two strings differ by at most one edit."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            if len(a) == len(b):
                i += 1
                j += 1
            elif len(a) > len(b):
                i += 1
            else:
                j += 1
    edits += (len(a) - i) + (len(b) - j)
    return edits <= 1


def group_texts(texts):
    """Texts within one edit of each other share a group id (same physical plate)."""
    texts = sorted(set(texts))
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if lev1(texts[i], texts[j]):
                parent[find(i)] = find(j)
    return {t: find(i) for i, t in enumerate(texts)}