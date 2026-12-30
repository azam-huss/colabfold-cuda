#!/bin/bash
# test_gate.sh - the tests of cw_gate.sh. Needs a real nvcc and its host gcc on PATH:
#   bash dev/fastbuild/test_gate.sh
# Prints ok / FAIL a case; exit 1 on any FAIL. No GPU is used (nvcc --dryrun and gcc only).
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/cw_gate.sh" || exit 1
fail=0
ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }

# pass NAME ARG...: cw_gate_args returns 1 and prints nothing
pass() {
  local name=$1 r rc; shift
  r=$(cw_gate_args "$@"); rc=$?
  if [ $rc = 1 ] && [ -z "$r" ]; then ok "cached: $name"; else bad "cached: $name (returned $rc, printed '$r')"; fi
}
# hand NAME WANT ARG...: cw_gate_args returns 0 and prints one line that contains WANT
hand() {
  local name=$1 want=$2 r rc; shift 2
  r=$(cw_gate_args "$@"); rc=$?
  if [ $rc = 0 ] && [ -n "$r" ] && [ "$(wc -l <<< "$r")" = 1 ] && [[ $r == *"$want"* ]]; then ok "handed off: $name  [$r]"
  else bad "handed off: $name (returned $rc, printed '$r', wanted '$want')"; fi
}
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS DEPENDENCIES_OUTPUT SUNPRO_DEPENDENCIES COMPILER_PATH GCC_EXEC_PREFIX
PROFILE_VARS="INCLUDES SYSTEM_INCLUDES LIBRARIES CUDAFE_FLAGS PTXAS_FLAGS NVVM_FLAGS OCG_FLAGS NV_NVVM_VERSION"   # nvcc's own variables, which it also takes from the environment
unset $PROFILE_VARS

echo "== cw_gate_args: the argument vectors recorded from build.sh (vectors/*.txt, one call a line, tab-separated)"
if [ -d "$here/vectors" ]; then
# file | what every call in it must give | for a hand-off, what its reason must contain
while IFS='|' read -r file want word; do
  n=0; wrong=""
  while IFS=$'\t' read -r -a v; do
    case ${v[0]-} in ''|'#'*) continue ;; esac
    n=$((n+1)); r=$(cw_gate_args "${v[@]}"); rc=$?
    if [ "$want" = cached ]; then [ $rc = 1 ] && [ -z "$r" ] || wrong="${wrong:-rc=$rc '$r' for: ${v[*]}}"
    else [ $rc = 0 ] && [[ $r == *"$word"* ]] || wrong="${wrong:-rc=$rc '$r' for: ${v[*]}}"; fi
  done < "$here/vectors/$file.txt"
  if [ $n -gt 0 ] && [ -z "$wrong" ]; then ok "$file: $n distinct calls, all $want${word:+ [$word]}  [$(sed -n '1s/^# //p' "$here/vectors/$file.txt")]"
  else bad "$file: $n calls; $wrong"; fi
done <<'EOF'
native-sm89|cached|
native-sm75|cached|
native-sm80|cached|
native-sm86|cached|
native-sm90a|cached|
native-sm100a|cached|
native-sm120a|cached|
define|cached|
ccbin|cached|
env-append|cached|
archs-89|cached|
archs-80-define|cached|
archs-90|handed off|more than one architecture: -gencode arch=compute_90,code=compute_90
archs-many|handed off|more than one architecture: -gencode arch=compute_80,code=sm_80
archs-blackwell|handed off|more than one architecture: -gencode arch=compute_100a,code=sm_100a
incremental|handed off|argument not on the cache whitelist: -MD
incremental-recheck|handed off|argument not on the cache whitelist: -M
incremental-version|handed off|argument not on the cache whitelist: --version
link|handed off|argument
EOF
else echo "skip  no vectors/ beside this script (the recorded calls are not part of the tree): this part is not run"; fi

echo "== cw_gate_args: by hand"
B=(-O1 -std=c++17 -Xptxas --split-compile=0 --default-stream per-thread --use_fast_math -I/t/inc -DLF_TLS=thread_local)
A=(-arch=sm_89); F=(-c src/unit.cu -o /t/cf-unit.o)
pass "build.sh's line" "${B[@]}" "${A[@]}" "${F[@]}"
pass "-arch sm_89 in two words" "${B[@]}" -arch sm_89 "${F[@]}"
pass "one -gencode, sm_90a" "${B[@]}" -gencode arch=compute_90a,code=sm_90a "${F[@]}"
pass "one -gencode, sm_89" "${B[@]}" -gencode arch=compute_89,code=sm_89 "${F[@]}"
pass "--archs=89: --threads 0, sm_89 and compute_89" "${B[@]}" --threads 0 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 "${F[@]}"
pass "--threads 0 with -arch=sm_89" "${B[@]}" --threads 0 "${A[@]}" "${F[@]}"
pass "-U and -isystem" "${B[@]}" "${A[@]}" -UFOO -isystem /t/sys "${F[@]}"
pass "a directory with a space" "${A[@]}" "-I/t/my inc" -c "/t/my src/unit.cu" -o "/t/my obj/unit.o"
NVCC_APPEND_FLAGS="-DFOO -DBAR=1" pass "NVCC_APPEND_FLAGS=-DFOO -DBAR=1" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_PREPEND_FLAGS=$'-DFOO\t-arch=sm_89' pass "NVCC_PREPEND_FLAGS with a tab, the only architecture" "${B[@]}" "${F[@]}"

hand "-Xcompiler -g3" "-Xcompiler -g3" "${B[@]}" "${A[@]}" -Xcompiler -g3 "${F[@]}"
hand "-Xcompiler @resp" "@resp" "${B[@]}" "${A[@]}" -Xcompiler @resp "${F[@]}"
hand "-Xcompiler -specs=f" "-Xcompiler -specs=f" "${B[@]}" "${A[@]}" -Xcompiler -specs=f "${F[@]}"
hand "-Xcompiler -flto" "-Xcompiler -flto" "${B[@]}" "${A[@]}" -Xcompiler -flto "${F[@]}"
hand "-Xcompiler -Xassembler,--defsym=x=1" "-Xcompiler -Xassembler,--defsym=x=1" "${B[@]}" "${A[@]}" -Xcompiler -Xassembler,--defsym=x=1 "${F[@]}"
hand "-MD -MF x.d" "-MD" "${B[@]}" "${A[@]}" -MD -MF x.d "${F[@]}"
hand "--time t.txt" "--time t.txt" "${B[@]}" "${A[@]}" --time t.txt "${F[@]}"
hand "--keep" "--keep" "${B[@]}" "${A[@]}" --keep "${F[@]}"
hand "-save-temps" "-save-temps" "${B[@]}" "${A[@]}" -save-temps "${F[@]}"
hand "-g" ": -g" "${B[@]}" "${A[@]}" -g "${F[@]}"
hand "-G" ": -G" "${B[@]}" "${A[@]}" -G "${F[@]}"
hand "-lineinfo" "-lineinfo" "${B[@]}" "${A[@]}" -lineinfo "${F[@]}"
hand "-optf f" "-optf f" "${B[@]}" "${A[@]}" -optf f "${F[@]}"
hand "--threads auto" "--threads auto" "${B[@]}" --threads auto "${A[@]}" "${F[@]}"
hand "--threads=0 in one word" "--threads=0" "${B[@]}" --threads=0 "${A[@]}" "${F[@]}"
hand "--archs=90: compute_90a and compute_90" "more than one architecture: -gencode arch=compute_90,code=compute_90" "${B[@]}" --threads 0 -gencode arch=compute_90a,code=sm_90a -gencode arch=compute_90,code=compute_90 "${F[@]}"
hand "--archs=\"80 89\": two cards" "more than one architecture: -gencode arch=compute_89,code=sm_89" "${B[@]}" --threads 0 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 "${F[@]}"
hand "-gencode= in one word (build.sh does not pass it)" "-gencode=arch=compute_89,code=sm_89" "${B[@]}" -gencode=arch=compute_89,code=sm_89 "${F[@]}"
hand "-Xptxas -v" "-Xptxas -v" -O1 -std=c++17 "${A[@]}" -Xptxas -v "${F[@]}"
hand "two -gencode" "more than one architecture: -gencode arch=compute_80,code=sm_80" "${B[@]}" -gencode arch=compute_89,code=sm_89 -gencode arch=compute_80,code=sm_80 "${F[@]}"
hand "the same code=sm_ -gencode twice" "more than one architecture: -gencode arch=compute_89,code=sm_89" "${B[@]}" -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=sm_89 "${F[@]}"
hand "the same code=compute_ -gencode twice" "given twice: -gencode arch=compute_89,code=compute_89" "${B[@]}" -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 -gencode arch=compute_89,code=compute_89 "${F[@]}"
hand "-arch plus -gencode" "more than one architecture: -gencode arch=compute_80,code=sm_80" "${B[@]}" "${A[@]}" -gencode arch=compute_80,code=sm_80 "${F[@]}"
hand "-arch plus -gencode of the same card" "more than one architecture: -gencode arch=compute_89,code=compute_89" "${B[@]}" "${A[@]}" -gencode arch=compute_89,code=compute_89 "${F[@]}"
hand "-gencode plus -arch" "more than one architecture: -arch=sm_89" "${B[@]}" -gencode arch=compute_89,code=sm_89 "${A[@]}" "${F[@]}"
hand "two -arch" "more than one architecture: -arch=sm_80" "${B[@]}" "${A[@]}" -arch=sm_80 "${F[@]}"
hand "no architecture" "no target architecture" "${B[@]}" "${F[@]}"
hand "-arch=sm_90a (two device compiles)" "-arch=sm_90a" "${B[@]}" -arch=sm_90a "${F[@]}"
hand "only code=compute_89 (PTX, no code=sm_)" "no target architecture" "${B[@]}" -gencode arch=compute_89,code=compute_89 "${F[@]}"
hand "-gencode with two different numbers" "code=sm_89" "${B[@]}" -gencode arch=compute_80,code=sm_89 "${F[@]}"
hand "two inputs" "more than one input file: other.cu" "${B[@]}" "${A[@]}" "${F[@]}" other.cu
hand "no input" "no input file" "${B[@]}" "${A[@]}" -c -o x.o
hand "a .cpp input (nvcc: host compiler only, nothing preprocessed apart)" "unit.cpp" "${B[@]}" "${A[@]}" -c unit.cpp -o x.o
hand "no -c" "no -c" "${B[@]}" "${A[@]}" unit.cu -o x.o
hand "no -o" "no -o" "${B[@]}" "${A[@]}" -c unit.cu
hand "-ounit.o in one word (an nvcc error)" "-ounit.o" "${B[@]}" "${A[@]}" -c unit.cu -ounit.o
hand "-E" ": -E" "${B[@]}" "${A[@]}" -E "${F[@]}"
hand "-O3" "-O3" -O3 "${A[@]}" "${F[@]}"
hand "-I dir in two words" "-I /t/inc" "${A[@]}" -I /t/inc "${F[@]}"
hand "an unknown option --frobnicate" "--frobnicate" "${B[@]}" "${A[@]}" --frobnicate "${F[@]}"
hand "@file" "@file" "${B[@]}" "${A[@]}" @file "${F[@]}"
hand "-o @file" "@file" "${B[@]}" "${A[@]}" -c unit.cu -o @file
hand "a \$ in a -D value" '-DH=$HOME' "${B[@]}" "${A[@]}" '-DH=$HOME' "${F[@]}"
hand "a quote in a -D value" '-DQ="a b"' "${B[@]}" "${A[@]}" '-DQ="a b"' "${F[@]}"
hand "a ; in the input's name" "a;b.cu" "${B[@]}" "${A[@]}" -c "a;b.cu" -o x.o
hand "an empty argument" "empty argument" "${B[@]}" "${A[@]}" "" "${F[@]}"
NVCC_APPEND_FLAGS="-gencode arch=compute_80,code=sm_80" hand "NVCC_APPEND_FLAGS=-gencode arch=compute_80,code=sm_80" "more than one architecture: -gencode arch=compute_80,code=sm_80 (in NVCC_APPEND_FLAGS)" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_APPEND_FLAGS="-arch=sm_80" hand "NVCC_APPEND_FLAGS=-arch=sm_80 (replaces the command line's)" "-arch=sm_80 (in NVCC_APPEND_FLAGS)" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_PREPEND_FLAGS="-optf f" hand "NVCC_PREPEND_FLAGS=-optf f" "-optf f (in NVCC_PREPEND_FLAGS)" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_APPEND_FLAGS=-lineinfo hand "NVCC_APPEND_FLAGS=-lineinfo" "-lineinfo (in NVCC_APPEND_FLAGS)" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_APPEND_FLAGS="-o other.o" hand "NVCC_APPEND_FLAGS=-o other.o (replaces the output)" "-o other.o (in NVCC_APPEND_FLAGS)" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_APPEND_FLAGS='-DQ="a b"' hand "NVCC_APPEND_FLAGS with a quote" "NVCC_APPEND_FLAGS" "${B[@]}" "${A[@]}" "${F[@]}"
NVCC_APPEND_FLAGS=$'-DA\n-DB' hand "NVCC_APPEND_FLAGS with a newline" "NVCC_APPEND_FLAGS" "${B[@]}" "${A[@]}" "${F[@]}"
DEPENDENCIES_OUTPUT=x hand "DEPENDENCIES_OUTPUT=x" "DEPENDENCIES_OUTPUT" "${B[@]}" "${A[@]}" "${F[@]}"
SUNPRO_DEPENDENCIES=x hand "SUNPRO_DEPENDENCIES=x" "SUNPRO_DEPENDENCIES" "${B[@]}" "${A[@]}" "${F[@]}"
DEPENDENCIES_OUTPUT= hand "DEPENDENCIES_OUTPUT set and empty" "DEPENDENCIES_OUTPUT" "${B[@]}" "${A[@]}" "${F[@]}"
for v in $PROFILE_VARS; do
  export "$v=-DZZ=1"; hand "$v=-DZZ=1 in the environment" "nvcc adds its words to the compiler's commands: $v" "${B[@]}" "${A[@]}" "${F[@]}"
  export "$v="; hand "$v set and empty" "nvcc adds its words to the compiler's commands: $v" "${B[@]}" "${A[@]}" "${F[@]}"
  unset "$v"
done
pass "build.sh's line again, those variables unset" "${B[@]}" "${A[@]}" "${F[@]}"

T=$(mktemp -d "${TMPDIR:-/tmp}/cw-gate-test.XXXXXXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
ms() { echo $(( $(date +%s%N) / 1000000 )); }

echo "== cw_gate_ii"
# ii NAME WANT FILE...: WANT is "clean" (returns 1, prints nothing) or a word the one reason line must contain
ii() {
  local name=$1 want=$2 r rc; shift 2
  r=$(cw_gate_ii "$@"); rc=$?
  if [ "$want" = clean ]; then [ $rc = 1 ] && [ -z "$r" ] && ok "clean: $name" || bad "clean: $name (returned $rc, printed '$r')"
  elif [ $rc = 0 ] && [ "$(wc -l <<< "$r")" = 1 ] && [[ $r == *"$want"* ]]; then ok "handed off: $name  [$r]"
  else bad "handed off: $name (returned $rc, printed '$r', wanted '$want')"; fi
}
printf '%s\n' '# 1 "unit.cu"' 'namespace std { template<class A, class B> bool includes(A, A, B, B); }' \
  'extern int f(int) __asm__ ("" "f_renamed");' 'int g(int x) { return f(x) + 1; }' > "$T/clean.ii"
{ cat "$T/clean.ii"; echo 'asm(".incbin \"blob.bin\"");'; } > "$T/incbin.ii"
{ cat "$T/clean.ii"; echo '__asm__("\t.include \"other.s\"\n");'; } > "$T/include.ii"
{ cat "$T/clean.ii"; echo 'asm("\x2eincbin \"blob.bin\"");'; } > "$T/escaped.ii"
ii "a file without a directive" clean "$T/clean.ii"
ii "two files without" clean "$T/clean.ii" "$T/clean.ii"
ii 'asm(".incbin \"blob.bin\"")' "incbin" "$T/incbin.ii"
ii "the directive in the second file" "$T/incbin.ii, line 5" "$T/clean.ii" "$T/incbin.ii"
ii '__asm__(".include ...")' ".include" "$T/include.ii"
ii 'asm("\x2eincbin ...")' "incbin" "$T/escaped.ii"
ii "a file that is not there" "cannot read" "$T/clean.ii" "$T/missing.ii"
ii "no file" "no preprocessed file"
yes 'static inline int f_0123456789(int x) { return x * 3 + 1; }  // ordinary preprocessed text' | head -c 100000000 > "$T/big.ii"
t0=$(ms); r=$(cw_gate_ii "$T/big.ii"); rc=$?; t1=$(ms)
[ $rc = 1 ] && [ $((t1-t0)) -lt 5000 ] && ok "100 MB without a directive: clean in $((t1-t0)) ms" || bad "100 MB file: returned $rc after $((t1-t0)) ms"
echo 'asm(".incbin \"blob.bin\"");' >> "$T/big.ii"
t0=$(ms); r=$(cw_gate_ii "$T/big.ii"); rc=$?; t1=$(ms)
[ $rc = 0 ] && ok "100 MB with .incbin as its last line: handed off in $((t1-t0)) ms" || bad "100 MB file with .incbin: returned $rc"
rm -f "$T/big.ii"

echo "== cw_key_extra (the host-compile command of a real nvcc --dryrun)"
command -v nvcc > /dev/null && command -v gcc > /dev/null || { bad "nvcc and gcc must be on PATH"; exit 1; }
mkdir -p "$T/inc" "$T/tmp" "$T/wrap" "$T/cp"; export TMPDIR=$T/tmp
echo '__global__ void k(float *p) { p[0] = 1.0f; }' > "$T/unit.cu"
dry=$(cd "$T" && nvcc --dryrun -O1 -std=c++17 -arch=sm_89 -I"$T/inc" -c unit.cu -o unit.o 2>&1 | sed -n 's/^#\$ //p')
cmd=$(grep -E '^[^ ]+ .* -c .*cudafe1\.cpp' <<< "$dry" | tail -n 1)
[ -n "$cmd" ] && ok "dry run: $cmd" || { bad "no host-compile command in the dry run"; exit 1; }
hdr=$(sed -n 's/^INCLUDES="-I\(.*\)" *$/\1/p' <<< "$dry")/fatbinary_section.h   # the toolkit's own
[ -f "$hdr" ] || { bad "toolkit header not found: $hdr"; exit 1; }

k0=$(cw_key_extra "$cmd"); rc=$?
[ $rc = 0 ] && [ "$(wc -l <<< "$k0")" = 6 ] && [[ $(sed -n 1p <<< "$k0") =~ ^compiler\ /.*\ [0-9]+\ [0-9]+$ ]] && [[ $(sed -n 2p <<< "$k0") == "as /"* ]] &&
  [[ $(sed -n 3p <<< "$k0") == "cc1plus /"* ]] && [ "$(sed -n 4p <<< "$k0")" = "COMPILER_PATH unset" ] && [ "$(sed -n 5p <<< "$k0")" = "GCC_EXEC_PREFIX unset" ] &&
  [[ $(sed -n 6p <<< "$k0") =~ ^late-headers\ [0-9a-f]{64}$ ]] && ok "plain gcc: six key lines" || bad "plain gcc (returned $rc)"
sed 's/^/        /' <<< "$k0"
[ "$(cw_key_extra "$cmd")" = "$k0" ] && ok "a second call gives the same lines" || bad "a second call gives other lines"
[ -z "$(ls -A "$TMPDIR")" ] && ok "nothing left in TMPDIR" || bad "left in TMPDIR: $(ls -A "$TMPDIR")"

printf '%s\n' '#!/bin/bash' "exec $(type -P gcc) \"\$@\"" > "$T/wrap/gcc"; chmod +x "$T/wrap/gcc"
r=$(PATH=$T/wrap:$PATH cw_key_extra "$cmd"); rc=$?
[ $rc = 2 ] && [[ $r == *"not an ELF program"*"$T/wrap/gcc" ]] && ok "a wrapper script named gcc first on PATH: returns 2  [$r]" || bad "wrapper script on PATH (returned $rc, printed '$r')"
r=$(cw_key_extra "\"$T/wrap/gcc\" ${cmd#* }"); rc=$?
[ $rc = 2 ] && [[ $r == *"not an ELF program"* ]] && ok "a wrapper script as the compiler word (NVCC_CCBIN): returns 2" || bad "wrapper script as compiler word (returned $rc, printed '$r')"
r=$(cw_key_extra "no-such-compiler ${cmd#* }"); rc=$?
[ $rc = 2 ] && [[ $r == *"no-such-compiler"* ]] && ok "a compiler that is not on PATH: returns 2  [$r]" || bad "missing compiler (returned $rc, printed '$r')"

k=$(COMPILER_PATH=$T/cp cw_key_extra "$cmd"); rc=$?
[ $rc = 0 ] && [ "$k" != "$k0" ] && grep -q -x "COMPILER_PATH=$T/cp" <<< "$k" && ok "COMPILER_PATH set: other key lines" || bad "COMPILER_PATH set (returned $rc)"
printf '%s\n' '#!/bin/bash' "exec $(gcc -print-prog-name=as) \"\$@\"" > "$T/cp/as"; chmod +x "$T/cp/as"
r=$(COMPILER_PATH=$T/cp cw_key_extra "$cmd"); rc=$?
[ $rc = 2 ] && [[ $r == *"as that the host compiler runs is not an ELF program"*"$T/cp/as" ]] && ok "COMPILER_PATH with a wrapper script as the assembler: returns 2  [$r]" || bad "script as (returned $rc, printed '$r')"
cp "$(readlink -f "$(gcc -print-prog-name=as)")" "$T/cp/as"
k=$(COMPILER_PATH=$T/cp cw_key_extra "$cmd"); rc=$?
[ $rc = 0 ] && grep -q "^as $T/cp/as " <<< "$k" && ok "COMPILER_PATH with a real as of its own: returns 0, the as line names it" || bad "COMPILER_PATH's real as (returned $rc): $(sed -n 2p <<< "$k")"
rm "$T/cp/as"
printf '%s\n' '#!/bin/bash' "exec $(gcc -print-prog-name=cc1plus) \"\$@\"" > "$T/cp/cc1plus"; chmod +x "$T/cp/cc1plus"
r=$(COMPILER_PATH=$T/cp cw_key_extra "$cmd"); rc=$?
[ $rc = 2 ] && [[ $r == *"cc1plus that the host compiler runs is not an ELF program"*"$T/cp/cc1plus" ]] && ok "COMPILER_PATH with a wrapper script as cc1plus: returns 2  [$r]" || bad "script cc1plus (returned $rc, printed '$r')"
rm "$T/cp/cc1plus"
k=$(GCC_EXEC_PREFIX=$T/none/ cw_key_extra "$cmd")
[ "$k" != "$k0" ] && ok "GCC_EXEC_PREFIX set: other key lines (or a hand-off)" || bad "GCC_EXEC_PREFIX set: same lines"

{ cat "$hdr"; echo '/* shadow */'; } > "$T/inc/fatbinary_section.h"
k=$(cw_key_extra "$cmd"); rc=$?
[ $rc = 0 ] && [ "$(sed -n 6p <<< "$k")" != "$(sed -n 6p <<< "$k0")" ] && [ "$(sed -n 1,5p <<< "$k")" = "$(sed -n 1,5p <<< "$k0")" ] &&
  ok "a shadowing fatbinary_section.h in a -I directory: other late-headers hash" || bad "shadow header: hash not changed (returned $rc)"
echo '/* edited */' >> "$T/inc/fatbinary_section.h"
[ "$(cw_key_extra "$cmd" | sed -n 6p)" != "$(sed -n 6p <<< "$k")" ] && ok "the shadow header edited: other hash again" || bad "edited shadow header: same hash"
rm "$T/inc/fatbinary_section.h"
[ "$(cw_key_extra "$cmd")" = "$k0" ] && ok "the shadow removed: the first lines again" || bad "shadow removed: other lines"
mkdir "$T/inc/crt"
for h in crt/host_runtime.h math_constants.h builtin_types.h; do   # (the last two are included by toolkit headers)
  { cat "$(dirname "$hdr")/$h"; echo '/* shadow */'; } > "$T/inc/$h"
  [ "$(cw_key_extra "$cmd" | sed -n 6p)" != "$(sed -n 6p <<< "$k0")" ] && ok "a shadowing $h in a -I directory: other hash" || bad "shadow $h: same hash"
  rm "$T/inc/$h"
done
rmdir "$T/inc/crt"
cp "$hdr" "$TMPDIR/fatbinary_section.h"
r=$(cw_key_extra "$cmd"); rc=$?
[ $rc = 2 ] && [[ $r == *"$TMPDIR/fatbinary_section.h" ]] && ok "fatbinary_section.h in TMPDIR: returns 2  [$r]" || bad "header in TMPDIR (returned $rc, printed '$r')"
rm "$TMPDIR/fatbinary_section.h"
r=$(cw_key_extra "${cmd/-m64/-m64 \"-DX=\$HOME\"}"); rc=$?
[ $rc = 2 ] && ok "a \$ in the command: returns 2  [$r]" || bad "\$ in the command (returned $rc)"
r=$(cw_key_extra "${cmd/.cudafe1.cpp/.cpp}"); rc=$?
[ $rc = 2 ] && ok "not a .cudafe1.cpp compile: returns 2  [$r]" || bad "other source (returned $rc)"

# the probe file against reality: the headers a real host compile opens are the ones hashed
if command -v strace > /dev/null; then
  mkdir "$T/kd"
  ( cd "$T" && nvcc -O1 -std=c++17 -arch=sm_89 -I"$T/inc" --keep --keep-dir kd -c unit.cu -o unit.o > /dev/null 2>&1 &&
    real=$(nvcc --dryrun -O1 -std=c++17 -arch=sm_89 -I"$T/inc" --keep --keep-dir kd -c unit.cu -o unit.o 2>&1 | sed -n 's/^#\$ //p' | grep -E '^[^ ]+ .* -c .*cudafe1\.cpp' | tail -n 1) &&
    eval "strace -f -e trace=open,openat -o '$T/strace.txt' $real" )
  # (compared as resolved paths: gcc shortens the path of a header it takes for a system header
  # (-fcanonical-system-headers), so the real compile can open <toolkit>/include/x.h where the probe, which has no
  # system header's line markers, opens the same file as <toolkit>/bin/../include/x.h)
  resolved() ( cd "$T" && while IFS= read -r f; do readlink -f -- "$f"; done | LC_ALL=C sort -u )
  grep -v -e ENOENT -e /usr/include/stdc-predef.h "$T/strace.txt" 2>/dev/null | grep -o -E '"[^"]*\.h(pp)?"' | tr -d '"' | resolved > "$T/opened.txt"
  _cw_gate_late_headers "$(type -P gcc)" $(sed -e 's/ -c / /; s/ "[^"]*cudafe1.cpp".*//; s/^[^ ]* //; s/"//g' <<< "$cmd") | resolved > "$T/hashed.txt"
  [ -s "$T/opened.txt" ] && cmp -s "$T/opened.txt" "$T/hashed.txt" && ok "a real host compile (strace) opens the $(wc -l < "$T/hashed.txt") headers that are hashed, and no other" ||
    bad "headers opened by a real host compile and headers hashed differ: $(diff "$T/opened.txt" "$T/hashed.txt" | tr '\n' ' ')"
else
  echo "skip  no strace: the hashed headers are not compared with a real host compile"
fi

t0=$(ms); for i in 1 2 3 4 5 6 7 8 9 10; do cw_key_extra "$cmd" > /dev/null; done; t1=$(ms)
echo "time  cw_key_extra: $(( (t1-t0) / 10 )) ms a call (10 calls)"

[ $fail = 0 ] && echo "ALL OK" || echo "SOME FAILED"
exit $fail
