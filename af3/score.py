"""CA RMSD of a predicted PDB against a reference, after Kabsch superposition, plus the chain
check every fold tool here asserts (consecutive CA about 3.8 A).

    python3 af3/score.py <predicted.pdb> [reference.pdb] [reference chain]
    python3 af3/score.py <predicted.pdb> <reference.pdb> A,D    # a complex

For a complex, pair predicted chains in order of first CA appearance with the listed reference
chains. Fit all of them together (two chains can each be right and placed wrongly), then fit
each chain alone. Only the first model in each file is used.
"""
import math
import sys

# 🔴 NUMPY WHERE THERE IS ONE, AND THE SAME ARITHMETIC BY HAND WHERE THERE IS NOT. Every Mac in this tree runs
# the system python3 from the Command Line Tools, which has no numpy and cannot be given one without installing
# into a managed interpreter - so this script raised `ModuleNotFoundError` there and took two whole gates with
# it: `metal/af2/gate.py` reported "unscored: No module named numpy" on all seven cases, and
# `metal/af3/gate.py` printed `RMSD   -` on nineteen and called every one of them MOVED, which reads as a moved
# fold rather than an absent scorer. The arrays here are a few hundred alpha carbons; the only real work is a
# 3 x 3 SVD, and Kabsch needs its singular VALUES alone (the rotation never appears in the RMSD). Same precedent as
# `cpp/featurise/jsnum.h`'s `__APPLE__` branch for `to_chars`.
try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def _centre(v):
    n = len(v)
    c = [sum(r[k] for r in v) / n for k in range(3)]
    return [[r[k] - c[k] for k in range(3)] for r in v]


def _singular_values(h):
    """One-sided Jacobi on three columns. Forming H^T H loses small singular values on long thin chains."""
    cols = list(zip(*h))
    for _ in range(12):
        changed = False
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = cols[i], cols[j]
            aa = sum(x * x for x in a)
            bb = sum(y * y for y in b)
            ab = sum(x * y for x, y in zip(a, b))
            if not math.isfinite(aa + bb):
                raise ValueError("non-finite matrix")
            if abs(ab) <= 1e-15 * math.sqrt(aa) * math.sqrt(bb):
                continue
            angle = 0.5 * math.atan2(2 * ab, aa - bb)
            c, s = math.cos(angle), math.sin(angle)
            cols[i] = [c * x + s * y for x, y in zip(a, b)]
            cols[j] = [c * y - s * x for x, y in zip(a, b)]
            changed = True
        if not changed:
            break
    return sorted((math.hypot(*col) for col in cols), reverse=True)


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _median(xs):
    v = sorted(xs)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _steps(order):
    for xyz in order:
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError("non-finite coordinates")
    steps = [math.dist(order[i], order[i + 1]) for i in range(len(order) - 1)]
    if not all(math.isfinite(s) for s in steps):
        raise ValueError("non-finite CA-CA step")
    return steps


def _parse_ca_coords(line, path, chain, res_tag):
    raw = line.rstrip("\r\n")
    if len(raw) < 54:
        raise ValueError(f"truncated CA ATOM record in {path}: chain {chain!r} residue {res_tag}")
    fields = (raw[30:38], raw[38:46], raw[46:54])
    xyz = []
    for idx, field in enumerate(fields):
        try:
            val = float(field)
        except ValueError as exc:
            raise ValueError(
                f"invalid CA coordinate {field!r} in {path}: chain {chain!r} residue {res_tag}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(f"non-finite coordinates in {path}: chain {chain!r} residue {res_tag}")
        nxt = raw[38 + 8 * idx : 39 + 8 * idx]
        if nxt and (nxt.isdigit() or nxt == ".") and field and (field[-1].isdigit() or field[-1] == "."):
            dot = field.find(".")
            if dot < 0 or dot > 4:
                raise ValueError(
                    f"shifted CA coordinate columns in {path}: chain {chain!r} residue {res_tag}"
                )
        xyz.append(val)
    tail = raw[54:]
    if tail.strip():
        for label, tok in (("occupancy", raw[54:60].strip()), ("B-factor", raw[60:66].strip())):
            if tok:
                try:
                    v = float(tok)
                except ValueError as exc:
                    raise ValueError(
                        f"shifted/invalid CA {label} {tok!r} in {path}: chain {chain!r} residue {res_tag}"
                    ) from exc
                if not math.isfinite(v):
                    raise ValueError(
                        f"non-finite CA {label} {tok!r} in {path}: chain {chain!r} residue {res_tag}"
                    )
        if raw[66:72].strip():
            raise ValueError(
                f"shifted CA tail columns in {path}: chain {chain!r} residue {res_tag}"
            )
    return xyz


def _ca_chains(path):
    """CA records by chain in order of first appearance, from the first model only."""
    chains = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            if len(line) < 27 or line[26] in "\r\n":
                raise ValueError(f"truncated CA ATOM record in {path}: missing chain or residue columns")
            out = chains.setdefault(line[21], {})
            number = int(line[22:26])
            key = (number, line[26]) if line[26] != " " else number
            if key in out:
                continue          # an alternate location: the first one counts
            res_tag = f"{number}{line[26].strip()}"
            out[key] = (line[17:20], _parse_ca_coords(line, path, line[21], res_tag))
    return chains


def ca(path, chain=None):
    """{residue number (with insertion code if present): (name, xyz)} for one chain."""
    chains = _ca_chains(path)
    return next(iter(chains.values()), {}) if chain is None else chains.get(chain, {})


def paired(pred, ref):
    """CA pairs by aligning the two chains' residue-name sequences (a gap or a numbering jump in
    the reference shifts no residue), and the predicted chain's CAs in order."""
    import difflib
    # Stable sort keeps insertions at the same number in file order.
    def number(k):
        return k[0] if isinstance(k, tuple) else k
    pk, rk = sorted(pred, key=number), sorted(ref, key=number)
    match = difflib.SequenceMatcher(None, [pred[k][0] for k in pk], [ref[k][0] for k in rk], autojunk=False)
    pairs = [(pk[a + i], rk[b + i]) for a, b, size in match.get_matching_blocks() for i in range(size)]
    p = [pred[i][1] for i, _ in pairs]
    r = [ref[j][1] for _, j in pairs]
    return (np.array(p) if np is not None else p, np.array(r) if np is not None else r,
            [pred[k][1] for k in pk])


def kabsch_rmsd(p, q):
    if len(p) == 0 or len(p) != len(q):
        raise ValueError(f"cannot compute RMSD on mismatched or empty arrays ({len(p)} vs {len(q)})")
    if np is not None:
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("non-finite coordinates")
        p = p - p.mean(0)
        q = q - q.mean(0)
        u, s, vt = np.linalg.svd(p.T @ q)
        d = np.sign(np.linalg.det(u @ vt))
        r = u @ np.diag([1, 1, d]) @ vt
        return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))
    # 🔴 THE SINGULAR VALUES ALONE, because the rotation cancels out of the residual:
    # `N rmsd^2 = sum|p|^2 + sum|q|^2 - 2 (s1 + s2 + sign(det H) s3)` for `H = p^T q`.
    if not (all(math.isfinite(v) for row in p for v in row) and all(math.isfinite(v) for row in q for v in row)):
        raise ValueError("non-finite coordinates")
    p, q = _centre(p), _centre(q)
    n = len(p)
    h = [[sum(p[t][i] * q[t][j] for t in range(n)) for j in range(3)] for i in range(3)]
    sv = _singular_values(h)
    if _det3(h) < 0:
        sv[2] = -sv[2]
    sq = sum(v * v for r in p for v in r) + sum(v * v for r in q for v in r)
    val = (sq - 2 * sum(sv)) / n
    if not math.isfinite(val):
        raise ValueError("non-finite RMSD")
    return math.sqrt(max(0.0, val))


def main():
    refChains = sys.argv[3].split(",") if len(sys.argv) > 3 else [None]
    if len(refChains) > 1:
        pred = _ca_chains(sys.argv[1])
        ref = _ca_chains(sys.argv[2])
        if len(pred) < len(refChains):
            raise ValueError(f"predicted PDB has {len(pred)} CA chains, fewer than {len(refChains)} requested")
        ps, rs, alone = [], [], []
        for chain, rc in zip(pred.values(), refChains):
            if rc not in ref:
                raise ValueError(f"no CA records for reference chain {rc!r} in the first model")
            pk, rk, order = paired(chain, ref[rc])
            steps = _steps(order)
            median = f"{_median(steps):.3f}" if steps else "-"
            alone.append(f"{rc} {kabsch_rmsd(pk, rk):.3f} A over {len(pk)} (CA-CA median {median})")
            ps.append(pk); rs.append(rk)
        cat = (lambda xs: np.concatenate(xs)) if np is not None else (lambda xs: [r for x in xs for r in x])
        print(f"complex CA RMSD {kabsch_rmsd(cat(ps), cat(rs)):.3f} A over "
              f"{sum(len(x) for x in ps)}; alone: " + ", ".join(alone))
        sys.exit(0)
    p, r, chainOrder = paired(ca(sys.argv[1]), ca(sys.argv[2] if len(sys.argv) > 2 else "fixtures/6mrr-crystal.pdb",
                                                  refChains[0]))
    steps = _steps(chainOrder)
    stats = f"{_median(steps):.3f} min {min(steps):.3f} max {max(steps):.3f}" if steps else "- min - max -"
    print(f"CA RMSD {kabsch_rmsd(p, r):.3f} A over {len(p)}   CA-CA median {stats}")


if __name__ == "__main__":
    main()
