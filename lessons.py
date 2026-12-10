"""Reads lesson files: 'user: ...' starts a question, 'ilpho: ...' starts the answer, and every line after
it (code, lists, blank lines inside code) belongs to the answer until the next 'user:' line."""


def read_pairs(path):
    out, q, a, mode = [], None, None, None
    for line in open(path, encoding="utf-8").read().replace("\r", "").split("\n"):
        if line.startswith("user:"):
            if q is not None and a is not None:
                out.append((q.rstrip(), a.rstrip()))
            q, a, mode = line, None, "q"
        elif line.startswith("ilpho:") and mode == "q":
            a, mode = line, "a"
        elif mode == "q":
            q += "\n" + line
        elif mode == "a":
            a += "\n" + line
    if q is not None and a is not None:
        out.append((q.rstrip(), a.rstrip()))
    seen, uniq = set(), []
    for p in out:                                   # exact duplicates would just be over-weighted
        if p not in seen:
            seen.add(p); uniq.append(p)
    return uniq
