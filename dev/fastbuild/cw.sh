#!/bin/bash
# dev/fastbuild/cw.sh <nvcc's arguments>: what build.sh finds as "nvcc" when it is run through
# dev/fastbuild/fastbuild.sh (read that header first: what the tool is for, its modes, requirements and limits).
#
# A call without -c and without a .cu file goes to the real nvcc as it is. A compile is answered from the object
# cache, or compiled here stage by stage and stored, only when it has the ONE shape this tool knows; every other
# compile is the plain `exec nvcc "$@"` - its own PID, the caller's TMPDIR and streams, nothing stored - with a
# PASS line in the log that says why. Two checks, both positive lists:
#   - the arguments, with the words of NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS: cw_gate.sh's cw_gate_args, the
#     list of what build.sh passes for one architecture
#   - `nvcc --dryrun` of the call (made without --threads, with which the dry run of CUDA 12.4 and 12.8 stops after
#     two lines), every line of it:
#       exactly the seven stage commands of one architecture, in nvcc's order: gcc -E (host), cudafe++, gcc -E
#       (device), cicc, ptxas, fatbinary, gcc -c; beside them only nvcc's NAME=value lines and its rm of the
#       temp .fatbin
#       every command a line that a shell reads back as its words (cw_safe, cw_frontend.sh)
#       no debug or line information for the device code (cw_lineinfo), and on the gcc lines no debug, dependency,
#       profile or dump option (cw_hostopt: a second look, after cw_gate_args, at what reached the compiler)
# Then, in this order:
#   1. the two preprocess commands are run as printed (stages 0 and 2; the second reads the source, not cudafe++'s
#      output, so it does not have to wait for it)
#      A preprocessed file with an assembler directive that reads another file (.incbin, .include; cw_gate_ii)
#      ends it here: the plain call.
#   2. object key = sha256(key base [fastbuild.sh], working directory, the whole dry run - with the temp directory
#                          and the PID read out of it -, sha256 of each of the two preprocessed files, the arguments,
#                          cw_gate.sh's cw_key_extra: the host compiler's own files and the toolkit headers that the
#                          host compile reads after the preprocess)
#   3. in the object cache: the object is copied, and what the compile printed is printed.
#      not there: cw_stages.sh compiles on FROM THOSE TWO FILES, into a file in this compile's temp directory, and
#      that file is stored under the key that was made from them and then copied to nvcc's -o (to a temp name
#      beside it, and renamed). No source of the tree is read again after step 1, so an edit during the build
#      cannot put the object of one source under the key of another; the headers that the host compile still
#      opens (toolkit headers that nvcc's generated code includes) are in the key through cw_key_extra.
#   The object is not stored, and the plain nvcc call is made instead (FALLBACK in the log), when a stage fails -
#   the plain call then prints nvcc's own messages and gives its exit status -, when the temp directory's name is
#   found in the object, and when the output file cannot be written.
# CFW_MODE=verify: steps 1 and 2 the same, then the plain nvcc call for real, and its object is compared with the
# cached one (VERIFY-OK, VERIFY-MISMATCH; VERIFY-NEW when the cache has none). Nothing is stored in verify mode.
#
# The PID. nvcc writes its PID into the names of its temp files (tmpxft_<pid as 8 hex digits>_...), and the name of
# the host file it compiles, tmpxft_<pid>_00000000-6_<unit>.cudafe1.cpp, ends up as a FILE symbol in the object: two
# plain compiles of the same source differ in those eight digits, and in nothing else. Here the stages run under
# the names of an nvcc that is PID 1 (written into the dry run), in a temp directory of this compile's own, so every
# cached object is the PID-1 object, with and without namespaces. verify's plain call is PID 1 of its own PID
# namespace where one can be made (CFW_NS=user: unshare -U -r -p -f; root: unshare -p -f), and whole files are
# compared; where none can be made (CFW_NS=none) it has its own PID and the files are compared with the eight
# digits blanked in both. Either way it has a temp directory of its own, inside this compile's.
#
# Log lines (CFW_LOG): HIT, MISS (compiled in stages and stored), PASS and FALLBACK (the plain call, with the reason),
# BAD (a cached object that cannot be read or does not match its recorded sha256), VERIFY-OK, VERIFY-MISMATCH,
# VERIFY-NEW, VERIFY-FAILED, and from cw_stages.sh DEV-HIT, DEV-MISS, DEV-NOKEY, DEV-NOSTORE, DEV-BAD,
# PARHOST-FALLBACK, PARHOST-RESTART, STAGED and, with CFW_KERNELS=1, KERNELS-OFF and KERNELS-REFUSED (a unit whose
# device code was compiled as a whole after all, with the reason).
here="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${CFW_KEYBASE:-}" ] || [ -z "${CFW_PATH:-}" ] || [ -z "${CFW_LOG:-}" ]; then       # (not under fastbuild.sh)
  [ -n "${CFW_REAL_NVCC:-}" ] || { echo "cw.sh: this is run by dev/fastbuild/fastbuild.sh" >&2; exit 127; }
  exec "$CFW_REAL_NVCC" "$@"
fi
# Ctrl-C. build.sh starts its compiles as background jobs, and bash starts those with SIGINT and SIGQUIT ignored; a
# shell cannot trap a signal that was ignored when it started. So that the traps below work there as they do
# elsewhere, this script, when it finds SIGINT ignored, starts itself again, once, with both at their default:
# through env where it knows --default-signal (coreutils 8.31), else through python3 - which ignores SIGPIPE and
# SIGXFSZ when it starts and, in the C locale, puts LC_CTYPE=C.UTF-8 into the environment: the two signals and
# LC_CTYPE are put back as they were found, so that a compile has the environment and the signals it would have
# without this. (SIGQUIT is not asked about: bash ignores it for itself in every case, and a shell that was
# started so can still trap it. That python3 runs is fastbuild.sh's check.)
if [ -z "${CFW_SIGDFL:-}" ]; then
  ign=""; while read -r k v; do [ "$k" != SigIgn: ] || { ign=$v; break; }; done 2> /dev/null < "/proc/$$/status"
  if [[ $ign =~ ^[0-9a-f]+$ ]] && (( 16#${ign: -1} & 2 )); then
    export CFW_SIGDFL=1
    if env --default-signal=INT,QUIT true 2> /dev/null; then exec env --default-signal=INT,QUIT "$BASH" "$0" "$@"
    elif command -v python3 > /dev/null; then
      exec python3 -I -S -c 'import os, signal, sys
m = int(sys.argv[1], 16)
for s in (signal.SIGPIPE, signal.SIGXFSZ): signal.signal(s, signal.SIG_IGN if m >> (s - 1) & 1 else signal.SIG_DFL)
for s in (signal.SIGINT, signal.SIGQUIT): signal.signal(s, signal.SIG_DFL)
if sys.argv[2]: os.environ["LC_CTYPE"] = sys.argv[3]
else: os.environ.pop("LC_CTYPE", None)
os.execv(sys.argv[4], sys.argv[4:])' "$ign" "${LC_CTYPE+set}" "${LC_CTYPE-}" "$BASH" "$0" "$@"
    fi
  fi
fi
unset CFW_SIGDFL
export PATH="$CFW_PATH"          # (the caller's own PATH: the real nvcc, and the gcc it runs)
. "$here/cw_frontend.sh"; . "$here/cw_gate.sh"
cache=$CFW_CACHE; log=$CFW_LOG; mode=${CFW_MODE:-use}
case "${CFW_NS:-none}" in user) ns=(unshare -U -r -p -f --kill-child) ;; root) ns=(unshare -p -f --kill-child) ;; *) ns=() ;; esac
ms() { echo $(( $(date +%s%N) / 1000000 )); }
note() { printf '%s\n' "$*" >> "$log"; }
compile=""; dry=(); prev=""; unit="?"
for a in "$@"; do
  if [ -n "$prev" ]; then prev=""; continue; fi
  case "$a" in --threads|-t) prev=1; continue ;; --threads=*|-t=*) continue ;; -c) compile=1 ;; *.cu) unit=$(basename "$a"); compile=1 ;; esac
  dry+=("$a")
done
[ -n "$compile" ] || exec nvcc "$@"
# the arguments and the environment first (cw_gate.sh): a call with anything in it that is not known to be safe to
# cache is not looked at any further
if why=$(cw_gate_args "$@"); then note "PASS $unit (${why:-arguments that are not known here}: the plain nvcc call, nothing stored)"; exec nvcc "$@"; fi
t0=$(ms)
tmpd=$(mktemp -d "${TMPDIR:-/tmp}/cfw.XXXXXX") || { note "PASS $unit (no temp directory: the plain nvcc call, nothing stored)"; exec nvcc "$@"; }
# What takes time runs as a background child that this shell waits for (held), so that SIGINT, SIGQUIT, SIGTERM and
# SIGHUP are acted on at once: the child and all it started are ended (cw_stop: they are background jobs, so the
# first two are ignored in them), the temp directory is removed, and the exit status is 128 + the signal's number.
sp=""
held() { "$@" & sp=$!; wait $sp; local r=$?; sp=""; return $r; }
onsig() { trap - INT QUIT TERM HUP; cw_stop "$sp"; exit $((128 + $1)); }
# (the temp names beside the output while an object is delivered, and in the cache while one is stored: gone with
#  this shell, whatever ends it)
dtmp=""; ctmp=""
trap 'rm -rf "$tmpd"; [ -z "$dtmp" ] || rm -f "$dtmp"; [ -z "$ctmp" ] || rm -f "$ctmp.bin.$r" "$ctmp.out.$r" "$ctmp.meta.$r"' EXIT
trap 'onsig 2' INT; trap 'onsig 3' QUIT; trap 'onsig 15' TERM; trap 'onsig 1' HUP
# the plain call, as without this tool; nothing of it is stored
plain() { note "$1 $unit ($2: the plain nvcc call, nothing stored)"; shift 2; rm -rf "$tmpd"; trap - EXIT; exec nvcc "$@"; }
pass() { plain PASS "$@"; }
M=$tmpd/m; W=$tmpd/w; pobj=$tmpd/o/CFW.o          # (pobj: this compile's object, before it is stored and delivered)
mkdir -p "$M" "$tmpd/f" "$tmpd/h" "$tmpd/o" "$W" || pass "no temp directory" "$@"
# --- the dry run, and whether this is the shape that is known ---
TMPDIR="$M" nvcc "${dry[@]}" --dryrun > "$W/dry.out" 2> "$W/dry.raw" && [ ! -s "$W/dry.out" ] || pass "the dry run failed" "$@"
sed -E 's/tmpxft_[0-9a-f]{8}_/tmpxft_00000001_/g' "$W/dry.raw" > "$W/dry.txt"
c=(); : > "$W/env"
while IFS= read -r l; do
  [[ $l == '#$ '* ]] || pass "nvcc has something to say about this call (${l:0:60})" "$@"
  l=${l#'#$ '}
  if [[ $l =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then printf '%s\n' "$l" >> "$W/env"
  elif x=${l%"${l##*[! ]}"} && [[ $x == "rm $M/"*.fatbin || $x == "rm \"$M/"*".fatbin\"" ]]; then :          # (nvcc's rm of one temp file)
  else c+=("$l"); fi
done < "$W/dry.txt"
[ ${#c[@]} = 7 ] || pass "the dry run has ${#c[@]} stage commands, and one architecture has 7" "$@"
[[ ${c[0]} == "gcc "*" -E "* && ${c[0]} != *" -D__CUDA_ARCH__="* && ${c[1]} == "cudafe++ "* && ${c[2]} == "gcc "*" -E "* && ${c[2]} == *" -D__CUDA_ARCH__="* &&
   ( ${c[3]} == '"$CICC_PATH/cicc" '* || ${c[3]} == "cicc "* ) && ${c[4]} == "ptxas "* && ${c[5]} == "fatbinary "* && ${c[6]} == "gcc "*" -c "* ]] ||
  pass "the stage commands are not the seven this tool knows (another host compiler than gcc, or other stages)" "$@"
for x in "${c[@]}"; do cw_safe "$x" || pass "a stage command that cannot be run from its printed line (${x%% *}: a \$, \`, ', backslash or unquoted special character)" "$@"; done
! cw_lineinfo "${c[3]}" "${c[4]}" || pass "debug or line information for the device code" "$@"
for i in 0 2 6; do why=$(cw_hostopt "${c[$i]}") || pass "$why" "$@"; done
# the files the stages hand to each other: each must be the one the next stage reads
last() { [[ $1 =~ \ -o\ \"([^\"]*)\"\ *$ ]] && printf '%s' "${BASH_REMATCH[1]}"; }
ii0=$(last "${c[0]}"); ii2=$(last "${c[2]}"); obj=$(last "${c[6]}")
[ -n "$ii0" ] && [ -n "$ii2" ] && [ -n "$obj" ] && [ "$(dirname "$ii0")" = "$M" ] && [ "$(dirname "$ii2")" = "$M" ] &&
  [ "$(cw_count "${c[0]}" "$M/")" = 1 ] && [ "$(cw_count "${c[2]}" "$M/")" = 1 ] && [[ ${c[1]} == *" \"$ii0\" "* || ${c[1]} == *" \"$ii0\"" ]] && [[ ${c[3]} == *" \"$ii2\" "* ]] ||
  pass "the stage commands do not hand their files on as this tool expects" "$@"
[ ! -L "$obj" ] || pass "the output is a symbolic link" "$@"          # (nvcc writes through it; a rename would replace it)
[ ! -e "$obj" ] || [ -f "$obj" ] || pass "the output is not a regular file" "$@"
x=$(grep -o -E -- '--orig_src_file_name "[^"]*"' <<< "${c[1]}" | cut -d'"' -f2); [ -z "$x" ] || unit=$(basename "$x")
# The host compile writes to a file of this compile's own, not to nvcc's -o: what is hashed and stored is then a
# file that no other compile can write (two compiles with other keys and one output path, at once), and the output
# gets a complete object in one rename.
o1=" -o \"$obj\""; o2=" -o \"$pobj\""; [ "$(cw_count "${c[6]}" "$o1")" = 1 ] || pass "the host compile's output is not named once on its line" "$@"
printf '%s\n' "${c[@]:0:6}" "${c[6]/"$o1"/$o2}" > "$W/cmds"
deliver() { dtmp="$obj.cfw$$"; { cat "$1" > "$dtmp" && mv -f "$dtmp" "$obj"; } 2> /dev/null || { rm -f "$dtmp"; dtmp=""; return 1; }; dtmp=""; }   # (a new file: its mode is the umask's)
# --- stages 0 and 2: the preprocessed source, host and device; their output (stdout and stderr together) to o.N ---
stage() { ( while IFS= read -r l; do export "${l%%=*}=${l#*=}"; done < "$W/env"; export TMPDIR="$M"; eval "${c[$1]}" > "$W/o.$1" 2>&1 ); }
held stage 0 && held stage 2 && [ -s "$ii0" ] && [ -s "$ii2" ] || plain FALLBACK "a preprocess stage failed" "$@"
if why=$(cw_gate_ii "$ii0" "$ii2"); then pass "${why:-a preprocessed file that reads another file when it is assembled}" "$@"; fi
# (what the host compile is besides its line: the compiler's files, and the toolkit headers it reads after the preprocess)
extra=$( while IFS= read -r l; do export "${l%%=*}=${l#*=}"; done < "$W/env"; export TMPDIR="$M"; cw_key_extra "${c[6]}" ) || pass "${extra:-the host compiler could not be identified}" "$@"
txt=$(< "$W/dry.txt"); txt=${txt//"$M"/@TMP@}
key=$( printf '%s\0' obj3 "$CFW_KEYBASE" "$PWD" "$(sha256sum < "$ii0" | cut -d' ' -f1)" "$(sha256sum < "$ii2" | cut -d' ' -f1)" "$txt" "$extra" "$#" "$@" | sha256sum | cut -d' ' -f1 )
ent=$cache/${key:0:2}/$key; t1=$(ms)
# (the PID digits of nvcc's temp names blanked: what is compared where the one nvcc call cannot be PID 1)
blank() { LC_ALL=C sed -E 's/tmpxft_[0-9a-f]{8}_/tmpxft_00000000_/g' "$1" | sha256sum | cut -d' ' -f1; }
# --- verify: the plain call for real, compared with what the cache holds; nothing stored ---
if [ "$mode" = verify ]; then
  # (in a temp directory that no other call has: as PID 1 all such calls use the same temp names, and whatever ends
  #  this compile, nvcc's temp files go with the directory)
  mkdir -p "$tmpd/one" && held env TMPDIR="$tmpd/one" "${ns[@]}" nvcc "$@"; rc=$?
  t2=$(ms)
  if [ $rc != 0 ] || [ ! -f "$obj" ]; then note "VERIFY-FAILED $unit rc=$rc (the plain nvcc call failed)"
  elif [ ! -s "$ent.meta" ] || [ ! -f "$ent.bin" ]; then note "VERIFY-NEW $unit key=${key:0:16} (not in the cache: nothing to compare, nothing stored)"
  else
    how=""; if [ ${#ns[@]} != 0 ]; then sum=$(sha256sum < "$obj" | cut -d' ' -f1); want=$(sha256sum < "$ent.bin" | cut -d' ' -f1)
    else sum=$(blank "$obj"); want=$(blank "$ent.bin"); how=" (PID digits blanked)"; fi
    if [ "$sum" = "$want" ]; then note "VERIFY-OK $unit key=${key:0:16} compile_s=$(( (t2-t1)/1000 ))$how"
    else note "VERIFY-MISMATCH $unit key=${key:0:16} cached=$want fresh=$sum$how"; fi
  fi
  exit $rc
fi
# --- a hit ---
if [ -s "$ent.meta" ] && [ -f "$ent.bin" ]; then
  want=$(sed -n 's/^sha256 //p' "$ent.meta")
  # (a copy is checked, and the copy is what is delivered)
  if [ -z "$want" ] || ! cat "$ent.bin" > "$pobj" 2> /dev/null; then note "BAD $unit key=${key:0:16} (the cached object cannot be copied to the temp directory: compiling)"
  elif [ "$(sha256sum < "$pobj" | cut -d' ' -f1)" != "$want" ]; then note "BAD $unit key=${key:0:16} (cached object does not match its recorded sha256: compiling)"
  else
    deliver "$pobj" || plain FALLBACK "the output file cannot be written" "$@"
    [ -f "$ent.out" ] && cat "$ent.out"
    note "HIT $unit key=${key:0:16} pp_ms=$((t1-t0)) copy_ms=$(( $(ms)-t1 )) saved_s=$(sed -n 's/^compile_s //p' "$ent.meta")"
    exit 0
  fi
  rm -f "$pobj"
fi
# --- a miss: the stages after the preprocess, from the files that were hashed ---
export CFW_UNIT=$unit CFW_DEVCACHE=$cache/dev
held bash "$here/cw_stages.sh" "$tmpd"; rc=$?
[ $rc = 0 ] && [ -f "$pobj" ] && [ -s "$pobj" ] || plain FALLBACK "the staged compile ended with $rc" "$@"
if LC_ALL=C grep -q -F -e "$(basename "$tmpd")" "$pobj"; then plain FALLBACK "the temp directory's name is in the object" "$@"; fi
cat "$W"/o.[0-6] > "$W/out" 2> /dev/null; t2=$(ms)
sum=$(sha256sum < "$pobj" | cut -d' ' -f1); r=$$.$RANDOM; ctmp=$ent
mkdir -p "$cache/${key:0:2}" && cp "$pobj" "$ent.bin.$r" && cp "$W/out" "$ent.out.$r" &&
  { printf 'sha256 %s\ncompile_s %s\nunit %s\ncwd %s\ndate %s\nargs' "$sum" "$(( (t2-t1)/1000 ))" "$unit" "$PWD" "$(date +%FT%T)"; printf ' %q' "$@"; echo; } > "$ent.meta.$r" &&
  mv -f "$ent.bin.$r" "$ent.bin" && mv -f "$ent.out.$r" "$ent.out" && mv -f "$ent.meta.$r" "$ent.meta" || rm -f "$ent.bin.$r" "$ent.out.$r" "$ent.meta.$r"
ctmp=""
deliver "$pobj" || plain FALLBACK "the output file cannot be written" "$@"
cat "$W/out"
note "MISS $unit key=${key:0:16} pp_ms=$((t1-t0)) compile_s=$(( (t2-t1)/1000 )) bytes=$(stat -c %s "$pobj")"
exit 0
