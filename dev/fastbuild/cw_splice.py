#!/usr/bin/env python3
"""Helper of cw_stages.sh for the host compile that runs beside the device compile (CFW_PARHOST=1).

nvcc's host compile includes <unit>.fatbin.c, which holds the device binary as ONE top-level asm statement (.quad
lines) and nothing else that depends on it. gcc copies a top-level asm to its assembly as it is, so cc1plus can run on
a fatbin.c without the data, and the data can be put into the assembly afterwards:

    cw_splice.py skeleton REAL.fatbin.c OUT        the fatbin.c without its data: one marker asm, array length left out
    cw_splice.py splice HOST.s REAL.fatbin.c SKELETON OUT.s
        HOST.s was compiled from SKELETON in place of the real fatbin.c; put the real asm text where the marker is.

splice exits 1, and writes no OUT.s, unless REAL.fatbin.c is exactly SKELETON plus data and the marker is in HOST.s
exactly once; cw_stages.sh then compiles the host side the way nvcc does.

    cw_splice.py repath FROM TO IN OUT             IN with every FROM read as TO, byte for byte (a path in a stub.c)
"""
import os, re, sys, tempfile
MARK = 'CFW_FATBIN_PLACEHOLDER'

def parts(path):
    s = open(path).read()
    a = s.index('asm(\n'); b = s.index(');\n', a)
    body = s[a + 5:b]
    if re.sub(r'"(?:[^"\\]|\\.)*"', '', body).strip():
        raise ValueError('the asm statement is not only string literals')
    rest, n = re.subn(r'(extern const unsigned long long fatbinData)\[\d+\];', r'\1[];', s[b + 3:])
    if n != 1:
        raise ValueError('no fatbinData declaration')
    return s[:a] + 'asm("%s");\n' % MARK + rest, body

def write(path, chunks):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or '.')
    with os.fdopen(fd, 'w') as f:
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)

def main():
    if sys.argv[1] == 'skeleton':
        write(sys.argv[3], [parts(sys.argv[2])[0]])
        return 0
    if sys.argv[1] == 'repath':
        a, b, src, dst = (os.fsencode(x) for x in sys.argv[2:6])
        with open(src, 'rb') as f:
            data = f.read()
        with open(dst, 'wb') as f:
            f.write(data.replace(a, b))
        return 0
    host, real, skeleton, out = sys.argv[2:6]
    skel, body = parts(real)
    if skel != open(skeleton).read():
        raise ValueError('fatbin.c is not the skeleton plus data')
    txt = ''.join(m[1:-1] for m in re.findall(r'"(?:[^"\\]|\\.)*"', body))
    esc = set(re.findall(r'\\(.)', txt))
    if not esc <= {'n', '"'}:
        raise ValueError('escapes other than \\n and \\" in the asm text: %r' % sorted(esc))
    txt = txt.replace('\\n', '\n').replace('\\"', '"')
    s = open(host).read(); m = '\t%s\n' % MARK
    if s.count(m) != 1 or s.count(MARK) != 1:
        raise ValueError('marker not exactly once in the assembly')
    i = s.index(m)
    # (gcc writes a top-level asm as: a tab unless the text starts with one, the text, a newline)
    write(out, [s[:i], '' if txt.startswith('\t') else '\t', txt, '\n', s[i + len(m):]])
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        sys.stderr.write('cw_splice: %s\n' % e); sys.exit(1)
