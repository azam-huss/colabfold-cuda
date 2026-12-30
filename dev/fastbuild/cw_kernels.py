#!/usr/bin/env python3
"""dev/fastbuild/cw_kernels.py: the device code of one unit compiled kernel by kernel (CFW_KERNELS=1; run by cw_stages.sh).

  cw_kernels.py build IR.ll OUT.ptx --store DIR --work DIR --cicc CICC --llvm-as LLVM-AS --opts 'BACK END OPTIONS'
                      --keybase TEXT [--jobs N] [--only FILE] [--keys FILE] [--keep]
  cw_kernels.py check FILE.ptx          parse FILE.ptx and write it back from its parts; exit 0 when the bytes are the same
  cw_kernels.py compare A.ptx B.ptx     the definitions of two PTX files of one unit, by name: how many are the same
                                        bytes, the same but for their position numbers, different. Exit 0 when both
                                        hold the same names and the same module-level declarations.

IR.ll is the unit's device code as text: the bitcode that cicc's front end writes (cw_frontend.sh), without its debug
metadata (opt -strip-debug), disassembled by the llvm-dis of cicc's own LLVM (7.0.1 below compute_100). cicc compiles that
module as a whole, on one thread: 226-236 s for af3.cu's 2,115 kernels. Here every ROOT - a function named in @llvm.used
(the kernels) or one that is not internal - is compiled as a module of its own:
   1. cut: the module's text reduced to the root and everything it reaches (functions, global variables, declarations,
      named types, attribute groups, metadata), in the module's order and not rewritten - but for @llvm.used and
      !nvvm.annotations, which lose the entries of what is not kept. Always kept: the unnamed global variables (their
      numbers must stay dense) and the variables in @llvm.used (the ones the host reads or writes).
   2. key = sha256(key base, back-end options, the kept items in the module's order, each with its attribute groups
      and metadata written out in place of their numbers). So the key says what the compiler is given and in which
      order, and nothing about where in the unit it stands or how other code is numbered. (Unnamed globals keep their
      numbers in the key: a root that names one is compiled again when an earlier one is added. A distinct metadata
      node is written by its content, and the key says which of the ones written are one and the same node. And the
      order is the module's: an edit after which the unit names a builtin or a global EARLIER than before moves that
      declaration, and every kernel that uses it gets another key - one line in the LAST=16 instances of
      flash90_4x4_8_tu.cu's template that reads blockIdx gave all 394 kernels of the unit other keys, 290 of them
      for the place of one `declare`.)
   3. a root whose key is in the store is not compiled; the others go through llvm-as and
      `cicc -libnvvm <options>`, cicc's own back end, --jobs of them side by side (and, in a build, no more for all
      units together than fastbuild.sh's CFW_KSLOTN slots - environment CFW_KSLOTS), and are stored.
   4. OUT.ptx is written from the parts: one header, the module-level declarations of all parts (each once), the
      definitions in the order of the unit's IR, which is the order NVVM writes them in. In a definition only what
      NVVM numbers by position is rewritten: the index in $L__BB<i>_ and __local_depot<i>, and the call-sequence
      counter in "// callseq" comments. A unit whose kernels each come out the same alone as beside the others is
      then the plain compile's PTX byte for byte (73 of the 75 small units of cf-af3, sm_89, CUDA 12.8).
What this is not: the PTX of a plain compile. NVVM optimises across the functions of a module, so a kernel compiled
alone can come out with other code than beside the unit's other kernels (af3.cu at sm_89: 39 of its 2,118
definitions differ). Each part is a correct compile of the same source with the same options; the whole is a
function of the source and the toolkit, not of what was built before.
Refused (exit 3, a line that says why, nothing written; the caller then compiles the unit as always):
   - a top-level line of the IR that is not one of the kinds read here (module asm, comdat, alias, ifunc, ...)
   - a variable that is internal, can be written, is not in @llvm.used and is named by a function outside the
     kernel's own cut (or by another variable): compiled without the code that writes it, its loads would be folded
     to its initial value. (A function's own static or __shared__ variable is named by that function alone.)
   - such a variable that is not shared memory and is reached from two kernels (a helper's own static variable):
     each part is optimised as if it were all the code there is, so a part that only writes the variable loses the
     store and a part that only reads it gets the initial value
   - an unnamed variable that is not a private or internal constant, a thread-local variable
   - a function that two parts define with other code (a helper NVVM did not inline, specialised for its callers),
     a module-level name declared in two ways, parts with other headers, a label NVVM numbers in a way not known here
   - a text in the IR that NVVM keeps for the labels it numbers in the PTX (__local_depot, $L__)
   - any llvm-as or cicc that fails, or a part that comes back without the kernel it was compiled for
Exit 0: OUT.ptx written, one line of counts and times printed. Exit 2: wrong call. Exit 3: refused."""
import sys, os, re, hashlib, zlib, time, subprocess, threading, signal, fcntl, random
from concurrent.futures import ThreadPoolExecutor, as_completed

class Refuse(Exception): pass

NAME = rb'(?:"[^"]*"|[-a-zA-Z$._0-9]+)'
GREF = re.compile(rb'@(' + NAME + rb')'); TREF = re.compile(rb'%(' + NAME + rb')')
MREF = re.compile(rb'!(\d+)'); AREF = re.compile(rb'#(\d+)')
CANON = re.compile(rb'"[^"]*"|#(\d+)|!(\d+)')          # (a string is matched first and left as it is)
P_DN = re.compile(rb'\x01(\d+)\x01')                    # (mdx's mark of a distinct metadata node)
LINKAGES = (b'private', b'internal', b'available_externally', b'linkonce', b'weak', b'common', b'appending', b'extern_weak',
            b'linkonce_odr', b'weak_odr', b'external')
KNOWN_NAMED_MD = (b'nvvmir.version', b'nvvm.annotations', b'llvm.module.flags', b'llvm.ident')

class Module:
    """The unit's IR as text, indexed. items: [kind, name, start, end] in the module's order; kinds:
       H header line, T named type, G global variable, F function definition, D declaration, A attribute group,
       N named metadata, M numbered metadata."""
    def __init__(self, buf):
        # (the labels that NVVM numbers by position are renumbered in the PTX by their text (assemble): a name, a
        #  string or an inline-asm statement of the unit that holds such a text would be renumbered with them)
        for w in (b'__local_depot', b'$L__', b'\x01'):
            if w in buf: raise Refuse('the IR holds the text %r, which is kept for what NVVM numbers in the PTX' % w.decode('latin-1'))
        self.buf = buf; n = len(buf); items = []; pos = 0
        while pos < n:
            e = buf.find(b'\n', pos)
            if e < 0: e = n - 1
            c = buf[pos:pos + 1]
            if c == b'd' and buf.startswith(b'define ', pos):
                end = buf.find(b'\n}\n', pos)
                if end >= 0: end += 3
                elif buf.endswith(b'\n}', pos): end = n
                else: raise Refuse('a function definition without its end')
                m = GREF.search(buf, pos, e + 1)
                if not m: raise Refuse('a function definition without a name')
                items.append(('F', m.group(1), pos, end)); pos = end; continue
            if c == b'\n' or c == b';': pass                                    # blank lines, comments
            elif c == b'%':
                eq = buf.find(b' = type ', pos, e + 1)
                if eq <= pos + 1: raise Refuse('a type definition the reader does not know: ' + buf[pos:min(e + 1, pos + 60)].decode('latin-1'))
                items.append(('T', buf[pos + 1:eq], pos, e + 1))
            elif c == b'@':
                eq = buf.find(b' = ', pos, e + 1)
                if eq <= pos + 1: raise Refuse('a global the reader does not know: ' + buf[pos:min(e + 1, pos + 60)].decode('latin-1'))
                items.append(('G', buf[pos + 1:eq], pos, e + 1))
            elif c == b'd' and buf.startswith(b'declare ', pos):
                m = GREF.search(buf, pos, e + 1)
                if not m: raise Refuse('a declaration without a name')
                items.append(('D', m.group(1), pos, e + 1))
            elif c == b'a' and buf.startswith(b'attributes #', pos):
                eq = buf.find(b' = ', pos + 12, e + 1)
                if eq < 0 or not buf[pos + 12:eq].isdigit():
                    raise Refuse('an attribute group the reader does not know: ' + buf[pos:min(e + 1, pos + 60)].decode('latin-1'))
                items.append(('A', buf[pos + 12:eq], pos, e + 1))
            elif c == b'!':
                eq = buf.find(b' = ', pos, e + 1)
                if eq <= pos + 1: raise Refuse('a metadata line the reader does not know')
                nm = buf[pos + 1:eq]; items.append(('M' if nm.isdigit() else 'N', nm, pos, e + 1))
            elif buf.startswith(b'target ', pos) or buf.startswith(b'source_filename ', pos): items.append(('H', b'', pos, e + 1))
            else: raise Refuse('a top-level line of the IR that is not read here: ' + buf[pos:pos + 60].decode('latin-1'))
            pos = e + 1
        self.items = items
        self.F = {}; self.G = {}; self.T = {}; self.M = {}; self.D = {}; self.A = {}
        for i, x in enumerate(items):
            d = {'F': self.F, 'G': self.G, 'T': self.T, 'M': self.M, 'D': self.D, 'A': self.A}.get(x[0])
            if d is not None:
                if x[1] in d: raise Refuse('two definitions of ' + x[1].decode('latin-1')[:80])
                d[x[1]] = i
        self._refs = {}; self._local = {}; self._mdx = {}; self._clo = {}; self._dn = {}
        self._used(); self._guards()
        # (kept in every cut: the header lines and the named metadata but !nvvm.annotations, with what they name)
        self._hn = []; self._hnmd = []; self._annot = None
        for i, x in enumerate(items):
            if x[0] == 'H': self._hn.append(i)
            elif x[0] == 'N':
                if x[1] == b'nvvm.annotations': self._annot = i
                else: self._hn.append(i); self._hnmd.extend(self.refs(i)[3])

    def text(self, i):
        x = self.items[i]; t = self.buf[x[2]:x[3]]
        return t if t.endswith(b'\n') else t + b'\n'

    def _used(self):
        """@llvm.used: its elements; the roots; the variables the host can reach."""
        self.used_i = self.G.get(b'llvm.used'); self.uelems = []; self.unames = []; self.uhead = self.utail = b''
        for g in self.G:
            if g.startswith(b'llvm.') and g != b'llvm.used': raise Refuse('the global ' + g.decode('latin-1') + ', which is not read here')
        if self.used_i is not None:
            ut = self.text(self.used_i)
            try: a = ut.index(b'] [') + 3; b = ut.rindex(b']')
            except ValueError: raise Refuse('@llvm.used is not a list')
            body = ut[a:b]; depth = 0; st = 0; q = False
            for i, ch in enumerate(body):
                if ch == 34: q = not q                                   # (a quoted name)
                elif q: pass
                elif ch in b'([{<': depth += 1
                elif ch in b')]}>': depth -= 1
                elif ch == 44 and depth == 0: self.uelems.append(body[st:i].strip()); st = i + 1
            self.uelems.append(body[st:].strip()); self.utail = ut[b:]
            for el in self.uelems:
                m = GREF.search(el)
                if not m or (m.group(1) not in self.F and m.group(1) not in self.G): raise Refuse('an entry of @llvm.used that is not defined in the unit')
                self.unames.append(m.group(1))
        self.hostvars = [u for u in self.unames if u in self.G]
        inused = set(self.unames)
        roots = []
        for x in self.items:
            if x[0] != 'F': continue
            line = self.buf[x[2]:self.buf.index(b'\n', x[2])]
            internal = line.startswith(b'define internal ') or line.startswith(b'define private ')
            if x[1] in inused or not internal: roots.append(x[1])
        self.roots = roots

    def _guards(self):
        inused = set(self.unames); self.always = set(self.hostvars); self.guarded = set(); self.persist = set(); self.reach = {}
        for g, i in self.G.items():
            if g == b'llvm.used': continue
            t = self.text(i); w = t[t.index(b' = ') + 3:].split(None, 12); link = None; kind = None; aspace = b'0'
            for tok in w:
                if tok in LINKAGES: link = tok
                elif tok.startswith(b'addrspace('): aspace = tok[10:tok.index(b')')]
                elif tok.startswith(b'thread_local'): raise Refuse('a thread-local variable: ' + g.decode('latin-1')[:80])
                elif tok in (b'global', b'constant'): kind = tok; break
                elif tok in (b'alias', b'ifunc'): raise Refuse('an alias or ifunc: ' + g.decode('latin-1')[:80])
            if kind is None: raise Refuse('a global the reader does not know: ' + g.decode('latin-1')[:80])
            local = link in (b'private', b'internal'); declared = link in (b'external', b'extern_weak')
            if g.isdigit():
                if not (local and kind == b'constant'): raise Refuse('an unnamed variable that is not a private constant: @' + g.decode())
                self.always.add(g)
            elif local and kind == b'global' and g not in inused:
                self.guarded.add(i)
                if aspace != b'3': self.persist.add(i)          # (not shared memory: it outlives a launch)
            elif not local and not declared: self.always.add(g)          # (defined here for other code to see: in every cut, as in the whole)
        # who names a guarded variable (closure() asks that all of them are in the cut)
        self.users = {}
        if self.guarded:
            for j, x in enumerate(self.items):
                if x[0] not in 'FG' or j == self.used_i: continue
                for g in self.refs(j)[0] & self.guarded:
                    if x[0] == 'G': raise Refuse('the address of the variable ' + self.items[g][1].decode('latin-1')[:80] + ', which can be written, is in another variable')
                    self.users.setdefault(g, set()).add(j)
        for nm in (x[1] for x in self.items if x[0] == 'N'):
            if nm not in KNOWN_NAMED_MD: raise Refuse('named metadata that is not read here: !' + nm.decode('latin-1')[:60])

    def refs(self, i):
        """(functions and globals, declarations, types, metadata, attribute groups) that item i names"""
        r = self._refs.get(i)
        if r is None:
            x = self.items[i]; b = self.buf; s, e = x[2], x[3]
            names = set(GREF.findall(b, s, e))
            g = set(self.F[m] for m in names if m in self.F) | set(self.G[m] for m in names if m in self.G)
            d = set(self.D[m] for m in names if m in self.D)
            t = set(self.T[m] for m in set(TREF.findall(b, s, e)) if m in self.T)
            md = set(self.M[m] for m in set(MREF.findall(b, s, e)) if m in self.M)
            a = set(self.A[m] for m in set(AREF.findall(b, s, e)) if m in self.A) if x[0] in 'FD' else set()
            g.discard(i); t.discard(i); md.discard(i)
            r = self._refs[i] = (g, d, t, md, a)
        return r

    def closure(self, root):
        """the items of the module cut to one root, as sorted indices; and the entries kept of @llvm.used and of
        !nvvm.annotations"""
        r = self._clo.get(root)
        if r is not None: return r
        F, G, items = self.F, self.G, self.items
        fg = set(); mk = set(); annot = self._annot
        keep = set(self._hn); work = [F[root]] + [G[g] for g in self.always] + self._hnmd
        # what a kept function, variable or metadata node names is kept: functions, variables, metadata
        while work:
            w = work.pop(); k = items[w][0]
            if k == 'M':
                if w in mk: continue
                mk.add(w)
            else:
                if w in fg: continue
                fg.add(w)
            rr = self.refs(w); work.extend(rr[0] - fg); work.extend(rr[3] - mk)
        # a variable that is internal and can be written: all the code that names it must be here. Compiled without
        # the function that writes it, a load of it is folded to its initial value.
        for g in fg & self.guarded:
            if not self.users.get(g, set()) <= fg:
                raise Refuse('the variable ' + items[g][1].decode('latin-1')[:80] + ' is internal, can be written, is not in @llvm.used and is also used by code outside this kernel: compiled without that code, its loads could be folded to its initial value')
        # ... and one that outlives a launch (not shared memory) must be one kernel's: each part is optimised as if it
        # were all the code there is, so of two kernels compiled apart the one that only writes it would lose the
        # store and the one that only reads it would get the initial value.
        for g in fg & self.persist:
            if self.reach.setdefault(g, root) != root:
                raise Refuse('the variable ' + items[g][1].decode('latin-1')[:80] + ' can be written, is not shared memory and is used by two kernels: compiled apart, a store in one would not reach a load in the other')
        # an annotation is kept when everything it names is
        keep_annot = []
        if annot is not None:
            for nid in MREF.findall(self.buf, items[annot][2], items[annot][3]):
                if nid not in self.M: raise Refuse('!nvvm.annotations names a node that is not there')
                mi = self.M[nid]
                if self.refs(mi)[0] <= fg:
                    keep_annot.append(nid); mwork = [mi]
                    while mwork:
                        w = mwork.pop()
                        if w in mk: continue
                        mk.add(w); rr = self.refs(w)
                        if not rr[0] <= fg: raise Refuse('metadata of a kept annotation names a function that is cut')
                        mwork.extend(rr[3] - mk)
        ue = [el for el, u in zip(self.uelems, self.unames) if (F.get(u) in fg or G.get(u) in fg)]
        dk = set(); tk = set(); ak = set(); twork = []
        for i in list(fg) + list(mk):
            rr = self.refs(i); dk |= rr[1]
        for i in list(fg) + list(dk): ak |= self.refs(i)[4]
        for i in list(fg) + list(dk) + list(mk): twork.extend(self.refs(i)[2])
        for el in ue: twork.extend(self.T[m] for m in TREF.findall(el) if m in self.T)
        while twork:
            w = twork.pop()
            if w in tk: continue
            tk.add(w); twork.extend(self.refs(w)[2] - tk)
        if self.used_i is not None: keep.add(self.used_i)
        if annot is not None: keep.add(annot)
        r = self._clo[root] = (sorted(keep | fg | dk | tk | mk | ak), ue, keep_annot, annot)
        return r

    def cut_text(self, root):
        idx, ue, ka, annot = self.closure(root); o = []
        for i in idx:
            x = self.items[i]
            if i == self.used_i:
                if ue: o.append(b'@llvm.used = appending global [%d x i8*] [' % len(ue) + b', '.join(ue) + self.utail)
            elif i == annot: o.append(b'!nvvm.annotations = !{' + b', '.join(b'!' + n for n in ka) + b'}\n')
            elif x[0] == 'F': o.append(b'\n'); o.append(self.text(i))
            else: o.append(self.text(i))
        return b''.join(o)

    # --- the key ---
    def mdx(self, nid, seen=()):
        """a metadata node written out, by content: its number is not in it. A reference back to a node that is being
        written is !up<how many levels>. A distinct node is one thing wherever it is named, and two with the same
        content are two: each is marked \\x01<its number>\\x01 here, and key() says which of them are the same node."""
        if not seen and nid in self._mdx: return self._mdx[nid]
        i = self.M.get(nid)
        if i is None: return b'!' + nid
        t = self.text(i); v = t[t.index(b' = ') + 3:].rstrip(b'\n'); path = seen + (nid,)
        def sub(m):
            if m.group(2) is None: return m.group(0)
            n = m.group(2)
            return b'!up%d' % (len(path) - 1 - path.index(n)) if n in path else b'!{' + self.mdx(n, path) + b'}'
        r = CANON.sub(sub, v)
        if v.startswith(b'distinct '): r = b'\x01' + nid + b'\x01' + r
        if not seen: self._mdx[nid] = r
        return r

    def canon(self, t):
        def sub(m):
            if m.group(1) is not None:
                i = self.A.get(m.group(1))
                if i is None: return m.group(0)
                a = self.text(i); return b'#{' + a[a.index(b' = ') + 3:].rstrip(b'\n') + b'}'
            if m.group(2) is not None: return b'!{' + self.mdx(m.group(2)) + b'}'
            return m.group(0)
        return CANON.sub(sub, t)

    def local(self, i):
        """(sha256 of the item written by content, the distinct metadata nodes in it in the order they stand)"""
        h = self._local.get(i)
        if h is None:
            x = self.items[i]; c = self.canon(self.text(i)); dn = ()
            if b'\x01' in c: dn = tuple(P_DN.findall(c)); c = P_DN.sub(b'', c)
            h = self._local[i] = hashlib.sha256(x[0].encode() + b'\0' + c).digest(); self._dn[i] = dn
        return h

    def key(self, root, base):
        idx, ue, ka, annot = self.closure(root); h = hashlib.sha256(base); dn = []
        j = -1
        for i in idx:
            k = self.items[i][0]
            if k in 'AM': continue                                      # written out where they are named
            j += 1                                                      # (the place among the items that are hashed)
            if i == self.used_i: h.update(b'U\0' + b', '.join(ue) + b'\0')
            elif i == annot:
                c = b', '.join(b'!{' + self.mdx(n) + b'}' for n in ka)
                if b'\x01' in c: dn.extend((j, q, n) for q, n in enumerate(P_DN.findall(c))); c = P_DN.sub(b'', c)
                h.update(b'N\0' + c + b'\0')
            else:
                h.update(self.local(i)); d = self._dn[i]
                if d: dn.extend((j, q, n) for q, n in enumerate(d))
        # which of the distinct nodes written above are one and the same node: only a node that stands twice in
        # this cut says anything (cicc's front end writes loop IDs, each named once)
        if dn:
            cnt = {}
            for _, _, n in dn: cnt[n] = cnt.get(n, 0) + 1
            num = {}
            for j, q, n in dn:
                if cnt[n] > 1: h.update(b'D\0%d %d %d\0' % (j, q, num.setdefault(n, len(num))))
        return h.hexdigest()

# ---------------------------------------------------------------- PTX
P_DEF = re.compile(rb'^(?:\.visible |\.weak |\.extern )*\.(entry|func)\b')
P_DEFNAME = re.compile(rb'^(?:\.visible |\.weak |\.extern )*\.(?:entry|func)\s*(?:\([^)]*\)\s*)?([A-Za-z_$][\w$.]*)')
P_GLOBL = re.compile(rb'^\t// \.globl\t(\S+)$'); P_DEM = re.compile(rb'^// (\S+) has been demoted$')
# (these two texts are NVVM's alone: a unit whose IR holds either is refused before anything is compiled, Module.__init__)
P_BB = re.compile(rb'\$L__BB(\d+)_'); P_DEPOT = re.compile(rb'__local_depot(\d+)'); P_CALLSEQ = re.compile(rb'// callseq (\d+)')
P_LABEL = re.compile(rb'\$L__(?!BB\d+_)')

def ptx_parse(b):
    """(head, tokens, tail): head = the text through the blank line after .address_size; tokens = (kind, name, text) with
    kind in 'def' (a .func or .entry with a body), 'decl' (a statement that ends with ';'), 'globl' (NVVM's
    "// .globl NAME" line), 'demoted', 'blank', 'note' (any other comment line). head + the tokens' text == b."""
    lines = b.split(b'\n'); n = len(lines); i = 0
    if lines and lines[-1] == b'': n -= 1; end_nl = True
    else: end_nl = False
    while i < n and not lines[i].startswith(b'.address_size'): i += 1
    if i >= n: raise Refuse('PTX without .address_size')
    i += 1
    if i < n and lines[i] == b'': i += 1
    head = b'\n'.join(lines[:i]) + b'\n'; toks = []
    def tx(a, z): return b'\n'.join(lines[a:z]) + b'\n'
    while i < n:
        l = lines[i]
        if l == b'': toks.append(('blank', b'', b'\n')); i += 1; continue
        if not l.startswith(b'.'):
            m = P_GLOBL.match(l)
            if m: toks.append(('globl', m.group(1), l + b'\n'))
            else:
                m = P_DEM.match(l)
                if m: toks.append(('demoted', m.group(1), l + b'\n'))
                elif l.startswith(b'//') or l.startswith(b'\t//'): toks.append(('note', b'', l + b'\n'))
                else: raise Refuse('a line of PTX outside a definition that is not read here: ' + l[:60].decode('latin-1'))
            i += 1; continue
        j = i
        if P_DEF.match(l):
            m = P_DEFNAME.match(l)
            if not m: raise Refuse('a PTX function without a name: ' + l[:60].decode('latin-1'))
            isdef = False
            while j < n:
                if lines[j] == b'{': isdef = True; break
                if lines[j].rstrip().endswith(b';'): break
                j += 1
            if j >= n: raise Refuse('a PTX function without its end')
            if isdef:
                # (an inline-asm statement can put a } in column 0: what stands between NVVM's two comment lines is skipped)
                while j < n and lines[j] != b'}':
                    if lines[j] == b'\t// begin inline asm':
                        while j < n and lines[j] != b'\t// end inline asm': j += 1
                    j += 1
                if j >= n: raise Refuse('a PTX definition without its end')
                toks.append(('def', m.group(1), tx(i, j + 1)))
            else: toks.append(('decl', m.group(1), tx(i, j + 1)))
        else:
            while j < n and not lines[j].rstrip().endswith(b';'): j += 1
            if j >= n: raise Refuse('a PTX statement without its end')
            first = l.split(b'=')[0].split(b'[')[0]; names = re.findall(rb'[A-Za-z_$][\w$.]*', first)
            toks.append(('decl', names[-1] if names else b'?', tx(i, j + 1)))
        i = j + 1
    if not end_nl:          # (the file did not end with a newline: the last token got one too many)
        if toks:
            k, nm, t = toks[-1]; toks[-1] = (k, nm, t[:-1])
        else:
            head = head[:-1]
    return head, toks

def ptx_norm(t):
    """a definition with what NVVM numbers by position written as @"""
    t = P_DEPOT.sub(b'__local_depot@', P_BB.sub(b'$L__BB@_', t)); c = P_CALLSEQ.findall(t)
    if c:
        base = min(int(x) for x in c); t = P_CALLSEQ.sub(lambda m: b'// callseq @%d' % (int(m.group(1)) - base), t)
    return t

class Part:
    """one compile's PTX: head, the module-level tokens (before the first definition), the definitions"""
    def __init__(self, b):
        self.head, toks = ptx_parse(b); self.mod = []; self.defs = []; self.globl = {}; first = None
        for k, nm, t in toks:
            if k == 'globl': self.globl[nm] = t
            elif k == 'def':
                if first is None: first = nm
                self.defs.append((nm, t))
            elif k in ('decl', 'demoted', 'note'):
                if first is not None and k == 'decl': raise Refuse('a PTX declaration after the first definition')
                if first is None: self.mod.append((k, nm, t))
            # (blank lines are not kept: they are written again)
        for nm, t in self.defs:
            if len(set(P_BB.findall(t))) > 1 or len(set(P_DEPOT.findall(t))) > 1: raise Refuse('a PTX definition with two position numbers')
            if P_LABEL.search(t): raise Refuse('a PTX label that NVVM numbers in a way not known here')

P_SPLIT = re.compile(rb'_\$_\d+$')
def assemble(parts, where=None):
    """one PTX from the parts. where: name -> position in the unit's IR; with it the definitions and the module-level
    lines are put in the order NVVM writes them for the whole unit - the IR's order, what is not in the IR (libdevice's
    functions and tables) last - so that a unit whose kernels come out the same alone is the plain compile's PTX byte
    for byte. A single part comes out as NVVM wrote it either way."""
    if not parts: raise Refuse('no parts')
    head = parts[0].head; mod = []; seen = {}; names = {}; defs = []; dnorm = {}; shared = 0
    for p in parts:
        if p.head != head: raise Refuse('parts with other PTX headers')
        for k, nm, t in p.mod:
            if t in seen: continue
            if k == 'decl':
                if nm in names: raise Refuse('the module-level name ' + nm.decode('latin-1')[:80] + ' is declared in two ways')
                names[nm] = t
            seen[t] = 1; mod.append(t)
        for nm, t in p.defs:
            nt = ptx_norm(t)
            if nm in dnorm:
                if dnorm[nm] != nt: raise Refuse('the function ' + nm.decode('latin-1')[:80] + ' has other code in two parts')
                shared += 1; continue
            dnorm[nm] = nt; defs.append((nm, t, p.globl.get(nm, b'')))
    if where is not None and len(parts) > 1:
        far = 1 << 62
        def at(nm):
            x = where.get(nm)
            return where.get(b'"' + nm + b'"') if x is None else x
        defs = [d for _, _, d in sorted((far if at(d[0]) is None else at(d[0]), i, d) for i, d in enumerate(defs))]
        # module level, as NVVM orders it: the prototypes of the functions that are only declared, then of the ones
        # defined; the unit's variables; libdevice's tables; the elements of the variables NVVM split (NAME_$_<n>)
        kind = {t: (k, nm) for p in parts for k, nm, t in p.mod}
        def mkey(i_t):
            i, t = i_t; k, nm = kind[t]; x = at(nm)
            if k == 'decl' and P_DEF.match(t): return (0 if t.startswith(b'.extern') else 1, far if x is None else x, 0, i)
            if x is not None: return (2, x, 0, i)
            m = P_SPLIT.search(nm); px = at(nm[:m.start()]) if m else None
            return (3, far, 0, i) if px is None else (4, px, int(nm[m.start() + 3:]), i)
        mod = [t for _, t in sorted(enumerate(mod), key=mkey)]
    out = [head]; cs = 0
    if defs: out.append(defs[0][2])
    out.extend(mod)
    if defs: out.append(b'\n')
    for i, (nm, t, g) in enumerate(defs):
        if i: out.append(g)
        t = P_DEPOT.sub(b'__local_depot%d' % i, P_BB.sub(b'$L__BB%d_' % i, t))
        c = []
        for v in P_CALLSEQ.findall(t):
            if v not in c: c.append(v)
        if c:
            mp = {v: cs + j for j, v in enumerate(c)}; cs += len(c)
            t = P_CALLSEQ.sub(lambda m: b'// callseq %d' % mp[m.group(1)], t)
        out.append(t)
    if defs: out.append(b'\n')
    return b''.join(out), len(defs), len(mod), shared

# ---------------------------------------------------------------- the store, the compiles
def store_get(store, key):
    try: raw = open(os.path.join(store, key[:2], key + '.z'), 'rb').read()
    except OSError: return None
    try:
        tag, sha, z = raw.split(b'\n', 2); b = zlib.decompress(z)
        if tag != b'CFWK1' or hashlib.sha256(b).hexdigest().encode() != sha: return None
        return b
    except Exception: return None

def store_put(store, key, b):
    d = os.path.join(store, key[:2]); t = os.path.join(d, '%s.z.%d' % (key, os.getpid()))
    try:
        os.makedirs(d, exist_ok=True)
        with open(t, 'wb') as f: f.write(b'CFWK1\n' + hashlib.sha256(b).hexdigest().encode() + b'\n' + zlib.compress(b, 1))
        os.replace(t, os.path.join(d, key + '.z'))
    except OSError:
        try: os.unlink(t)
        except OSError: pass

class Runner:
    """llvm-as and cicc's back end for one root at a time, on threads (the work is in the two programs). stop():
    no further program is started and the ones that run are killed - when one root failed, the unit is refused."""
    def __init__(self, M, work, cicc, llvm_as, opts, keep):
        self.M = M; self.work = work; self.cicc = cicc; self.llvm_as = llvm_as; self.opts = opts; self.keep = keep
        self.lock = threading.RLock(); self.live = set(); self.stopped = False
        # (the build's limit for all its units together, fastbuild.sh: CFW_KSLOTN lock files in CFW_KSLOTS)
        self.slots = os.environ.get('CFW_KSLOTS') or None
        self.asked = self.slots is not None; self.nolimit = 0     # (compiles that ran without the limit they were given)
        try: self.nslots = max(1, int(os.environ.get('CFW_KSLOTN', '0')))
        except ValueError: self.nslots = 0
        if self.nslots < 1 or not (self.slots and os.path.isdir(self.slots)): self.slots = None
    def slot(self):
        """a lock on one of the build's slot files, held while one kernel is compiled: build.sh compiles many units
        side by side, and each has as many threads here as there are CPUs. A file that is free is taken, else one
        is waited for. None (no slots given, or they cannot be locked): no limit but --jobs - a lock that fails
        does not stop the compile, since a unit refused for it would be compiled as a whole on one thread, which
        is slower than any overlap; build() says in its line of counts how many ran so (no_build_limit=)."""
        if not self.slots:
            if self.asked:
                with self.lock: self.nolimit += 1
            return None
        fd = None
        try:
            order = list(range(self.nslots)); random.shuffle(order)
            for i in order:
                fd = os.open(os.path.join(self.slots, '%d' % i), os.O_RDWR | os.O_CREAT, 0o600)
                try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); return fd
                except OSError: os.close(fd); fd = None
            fd = os.open(os.path.join(self.slots, '%d' % order[0]), os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX); return fd
        except OSError:
            if fd is not None:
                try: os.close(fd)
                except OSError: pass
            with self.lock: self.nolimit += 1
            return None
    def run(self, cmd):
        with self.lock:
            if self.stopped: return None, b''
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); self.live.add(p)
        try: out = p.communicate()[0]
        finally:
            with self.lock: self.live.discard(p)
        return p.returncode, out
    def stop(self):
        with self.lock:
            self.stopped = True
            for p in self.live:
                try: p.kill()
                except OSError: pass
    def compile(self, n, root):
        """one root: cut, llvm-as, cicc's back end. Returns (number, error or None, PTX bytes, seconds, cicc's messages)."""
        base = os.path.join(self.work, '%d' % n); fd = self.slot(); t0 = time.time()
        try:
            if self.stopped: return n, 'stopped', None, 0.0, b''
            with open(base + '.ll', 'wb') as f: f.write(self.M.cut_text(root))
            rc, out = self.run([self.llvm_as, base + '.ll', '-o', base + '.bc'])
            if rc != 0 or not os.path.exists(base + '.bc'): return n, 'llvm-as: ' + (' '.join(out.decode('latin-1').split())[:300] or 'exit %s' % rc), None, 0.0, b''
            rc, out = self.run([self.cicc, '-libnvvm'] + self.opts + [base + '.bc', '-o', base + '.ptx'])
            if rc != 0 or not os.path.exists(base + '.ptx'): return n, 'cicc: ' + (' '.join(out.decode('latin-1').split())[:300] or 'exit %s' % rc), None, 0.0, b''
            with open(base + '.ptx', 'rb') as f: b = f.read()
            if not self.keep:
                for s in ('.ll', '.bc', '.ptx'):
                    try: os.unlink(base + s)
                    except OSError: pass
            return n, None, b, time.time() - t0, out
        except Refuse as e: return n, str(e), None, 0.0, b''
        except Exception as e: return n, 'error: %r' % (e,), None, 0.0, b''
        finally:
            if fd is not None:
                try: os.close(fd)
                except OSError: pass

def build(a):
    t0 = time.time()
    with open(a['ir'], 'rb') as f: M = Module(f.read())
    t1 = time.time()
    opts = a['opts'].split()
    base = b'cfw-kernel 1\0' + a['keybase'].encode() + b'\0' + ' '.join(opts).encode() + b'\0' + hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).digest()
    roots = M.roots
    for r in roots: M.closure(r)          # (all of them, also with --only: what is refused is refused for the unit)
    if a.get('only'):
        want = set(l.split(b'\t')[0].strip() for l in open(a['only'], 'rb') if l.strip()); roots = [r for r in roots if r in want]
    if not roots:
        # (a unit without device code of its own, or with none for this architecture: the module as it is, one compile)
        if a.get('only'): raise Refuse('none of the kernels asked for is in the unit')
        key = hashlib.sha256(base + b'whole\0' + M.buf).hexdigest(); b = store_get(a['store'], key); hit = b is not None
        if not hit:
            os.makedirs(a['work'], exist_ok=True); w = os.path.join(a['work'], 'whole')
            for cmd in ([a['llvm_as'], a['ir'], '-o', w + '.bc'], [a['cicc'], '-libnvvm'] + opts + [w + '.bc', '-o', w + '.ptx']):
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if r.returncode != 0: raise Refuse('%s: %s' % (os.path.basename(cmd[0]), ' '.join(r.stdout.decode('latin-1').split())[:300]))
                sys.stderr.write(r.stdout.decode('latin-1'))
            with open(w + '.ptx', 'rb') as f: b = f.read()
        tmp = a['out'] + '.%d' % os.getpid()
        with open(tmp, 'wb') as f: f.write(b)
        os.replace(tmp, a['out'])
        if not hit: store_put(a['store'], key, b)
        print('kernels=0 from_store=0 compiled=0 jobs=1 definitions=0 declarations=0 shared_functions=0 ptx_bytes=%d total_s=%.1f (no kernel in the unit: the module as it is)' % (len(b), time.time() - t0))
        return
    keys = [M.key(r, base) for r in roots]
    if a.get('keys'):
        with open(a['keys'], 'wb') as f: f.write(b''.join(r + b'\t' + k.encode() + b'\n' for r, k in zip(roots, keys)))
    t2 = time.time()
    got = {}; miss = []
    for n, k in enumerate(keys):
        b = store_get(a['store'], k)
        if b is None: miss.append(n)
        else: got[n] = b
    t3 = time.time(); cpu = 0.0; said = []; nolimit = 0
    if miss:
        os.makedirs(a['work'], exist_ok=True)
        run = Runner(M, a['work'], a['cicc'], a['llvm_as'], opts, a.get('keep'))
        # (the largest first: the ones that take longest start first)
        size = lambda n: sum(M.items[i][3] - M.items[i][2] for i in M.closure(roots[n])[0] if M.items[i][0] == 'F')
        jobs = sorted(miss, key=size, reverse=True) if len(miss) > 1 else miss
        nj = max(1, min(a['jobs'], len(jobs))); bad = None
        # (a signal that ends this script ends the programs it started too; one the caller has had ignored - SIGINT
        #  under cw_stages.sh, which leaves that to the build - stays ignored)
        for sg in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            if signal.getsignal(sg) != signal.SIG_IGN: signal.signal(sg, lambda *_: (run.stop(), os._exit(1)))
        with ThreadPoolExecutor(nj) as pool:
            futs = [pool.submit(run.compile, n, roots[n]) for n in jobs]
            for f in as_completed(futs):
                if f.cancelled(): continue
                n, err, b, c, msg = f.result()
                if err:
                    if bad is None:
                        bad = '%s: %s' % (roots[n].decode('latin-1')[:80], err); run.stop()
                        for g in futs: g.cancel()          # (what has not started does not start)
                    continue
                got[n] = b; cpu += c
                if msg.strip() and msg not in said: said.append(msg)
        if bad is not None: raise Refuse(bad)
        nolimit = run.nolimit
    t4 = time.time()
    parts = []; used = set(M.unames)
    for n in range(len(roots)):
        try: parts.append(Part(got[n]))
        except Refuse as e: raise Refuse('%s: %s' % (roots[n].decode('latin-1')[:80], e))
        # (what @llvm.used names - a kernel - must be in what came back for it, from cicc or from the store)
        nm = roots[n][1:-1] if roots[n][:1] == b'"' else roots[n]
        if roots[n] in used and not any(d == nm for d, _ in parts[-1].defs): raise Refuse('%s: the PTX of this part does not define it' % roots[n].decode('latin-1')[:80])
    where = {}
    for d in (M.D, M.G, M.F): where.update(d)          # (name -> index of the item in the module's text)
    text, ndef, nmod, shared = assemble(parts, where)
    tmp = a['out'] + '.%d' % os.getpid()
    with open(tmp, 'wb') as f: f.write(text)
    os.replace(tmp, a['out'])
    for n in miss: store_put(a['store'], keys[n], got[n])          # (stored when the whole unit came through)
    t5 = time.time()
    for m in said: sys.stderr.write(m.decode('latin-1'))
    print('kernels=%d from_store=%d compiled=%d jobs=%d definitions=%d declarations=%d shared_functions=%d ptx_bytes=%d read_s=%.1f keys_s=%.1f store_s=%.1f compile_s=%.1f compile_cpu_s=%.0f assemble_s=%.1f total_s=%.1f'
          % (len(roots), len(roots) - len(miss), len(miss), a['jobs'], ndef, nmod, shared, len(text), t1 - t0, t2 - t1, t3 - t2, t4 - t3, cpu, t5 - t4, t5 - t0)
          + (' no_build_limit=%d' % nolimit if nolimit else ''))

def compare(pa, pb):
    A = Part(open(pa, 'rb').read()); B = Part(open(pb, 'rb').read()); da = dict(A.defs); db = dict(B.defs)
    both = [n for n, _ in A.defs if n in db]
    same = [n for n in both if da[n] == db[n]]; renum = [n for n in both if da[n] != db[n] and ptx_norm(da[n]) == ptx_norm(db[n])]
    diff = [n for n in both if ptx_norm(da[n]) != ptx_norm(db[n])]
    only_a = [n for n in da if n not in db]; only_b = [n for n in db if n not in da]
    ma = set(t for _, _, t in A.mod); mb = set(t for _, _, t in B.mod)
    print('compare: %d and %d definitions: %d the same bytes, %d the same but for their position numbers, %d different; %d only in the first, %d only in the second; module-level declarations %d and %d, %s'
          % (len(da), len(db), len(same), len(renum), len(diff), len(only_a), len(only_b), len(ma), len(mb), 'the same set' if ma == mb else 'NOT the same set'))
    for n in diff[:40]: print('different: ' + n.decode('latin-1'))
    return 0 if not only_a and not only_b and ma == mb else 1

def main(v):
    if len(v) == 4 and v[1] == 'compare': return compare(v[2], v[3])
    if len(v) == 3 and v[1] == 'check':
        b = open(v[2], 'rb').read(); text = assemble([Part(b)])[0]
        print('check: %d bytes, %s' % (len(b), 'the same bytes from its parts' if text == b else 'NOT the same bytes from its parts')); return 0 if text == b else 1
    if len(v) < 4 or v[1] != 'build': sys.stderr.write(__doc__); return 2
    a = {'ir': v[2], 'out': v[3], 'jobs': len(os.sched_getaffinity(0))}; i = 4
    while i < len(v):
        o = v[i]
        if o == '--keep': a['keep'] = True; i += 1; continue
        if o not in ('--store', '--work', '--cicc', '--llvm-as', '--opts', '--keybase', '--jobs', '--only', '--keys') or i + 1 >= len(v): sys.stderr.write(__doc__); return 2
        a[o[2:].replace('-', '_')] = v[i + 1]; i += 2
    for k in ('store', 'work', 'cicc', 'llvm_as', 'opts', 'keybase'):
        if k not in a: sys.stderr.write(__doc__); return 2
    a['jobs'] = max(1, int(a['jobs']))
    build(a); return 0

if __name__ == '__main__':
    try: sys.exit(main(sys.argv))
    except Refuse as e: print('refused: %s' % e); sys.exit(3)
