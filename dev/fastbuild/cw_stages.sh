#!/bin/bash
# dev/fastbuild/cw_stages.sh DIR: the stages of one nvcc compile after the preprocess, with the device cache between
# them. Run by cw.sh for a compile that is not in the object cache. cw.sh has made the dry run, checked its shape
# (DIR/w/cmds: the seven stage commands; DIR/w/env: nvcc's NAME=value lines) and run the two preprocess commands,
# so the preprocessed files in DIR/m are the ones its key was made from, and everything here reads those: no source
# of the tree is opened again. (The host compile still opens headers: the ones that nvcc's generated stub.c and
# fatbin.c include - crt/host_runtime.h, fatbinary_section.h and what those include, fifteen toolkit headers and
# /usr/include/stdc-predef.h with CUDA 12.8 -, looked for beside the generated file, then in each -I, then in the
# toolkit. cw_gate.sh's cw_key_extra has put them into the object key, each file that the compiler opens for them,
# and DIR/m, where the generated file is, holds nvcc's temp files and nothing else.)
# The seventh command's output is not nvcc's -o: cw.sh has put a file of this compile's own there (DIR/o), and it
# is cw.sh that stores and delivers it. Nothing here writes to the caller's output.
# The commands are run as printed, so the object is the one nvcc makes. Two things in them were chosen by cw.sh and
# not by nvcc: the temp directory (DIR/m) and the PID in the temp names, written as 00000001 - the names of an nvcc
# that runs as PID 1.
#   1. cudafe++                                                               as nvcc
#   2. cicc, then ptxas: started at once, in the background                  as nvcc
#   3. meanwhile cicc's front end alone (cw_frontend.sh), in DIR/f under the same file names. It writes the stub.c
#      that the host compile includes, and the unit's device code as LLVM bitcode: the IR that cicc compiles in 2.
#        device key = sha256(key base, the cicc, ptxas and fatbinary commands, module id, the #pragma lines of the
#                            preprocessed source, cw_irkey.sh's hash of that bitcode without its debug metadata)
#      The debug metadata is where the bitcode holds the line of every function, so that host code above device
#      code would change it; LLVM's opt takes it out, and nothing else is taken out or rewritten. In the device
#      cache: 2 is stopped, its PTX and cubin come from the cache, and what ptxas printed then is printed again. Not
#      there: 2 runs to its end and is stored - if its stub.c is the one the front end alone wrote, which is
#      compared on every miss.
#      The stub.c of a large unit names itself (# 1 "<its path>", 342 times in af3.cu's), so the front end's, written
#      in DIR/f, is compared and used with DIR/f/ read as DIR/m/: then it is cicc's own, byte for byte.
#      No key, and so no device cache: without opt (CFW_OPT), when opt cannot read the bitcode, with
#      --device-syntax-only in CFW_FE_OPTS (no code in the bitcode), and for a compile with debug or line information
#      (cw_lineinfo; cw.sh does not send one here).
#      The options of the back end and of ptxas (-ftz, -fmad, -prec_div, -O, ...) are not in the IR: they are in the
#      key as nvcc's cicc and ptxas commands, whole.
#      The front end and opt are raced against 2 and killed when they lose or run too long (below, CFW_FE_TIMEOUT).
#      CFW_KERNELS=1 (fastbuild.sh, "The kernel mode"): 2 is not started. When the device cache does not hold the
#      unit, cw_kernels.py compiles the front end's IR kernel by kernel with cicc's back end and writes the PTX,
#      ptxas runs as printed, and the stub.c is the front end's. That PTX is not 2's, byte for byte, for every unit:
#      the mode has a key base of its own. A unit it cannot take is compiled by 2 after all (below, at devstart).
#   4. fatbinary, then the host compile (gcc -c)                              as nvcc
#   CFW_PARHOST=1, device code not cached: the host compile does not wait for 2. cc1plus runs beside it (nvcc's host
#   command with -S for -c, on a copy in DIR/h) with the front end's stub.c and a fatbin.c without its data; when
#   the real fatbin.c is there, its data are put into the assembly (cw_splice.py) and the assembler is run by nvcc's
#   host command again, whole, with the assembly as its input and -x assembler for -x c++ - so that what the command
#   says to the assembler (-Wa,...) is said. Any doubt (a host command in which those words are not found exactly
#   once, another stub.c, another fatbin.c frame, marker not found) and the host compile is done as in 4. This needs
#   the front end, not opt. From a unit's second compile on it does not wait for the front end either: cc1plus is
#   started right after 1 on the stub.c of the unit's last compile, and is kept only when the front end then writes
#   the same bytes (below, at hoststart) - then also when the device code comes from the cache.
# Exit 0: object written, to the seventh command's output; what the stages printed is in DIR/w/o.1 to o.6. Anything
# else: cw.sh makes the plain nvcc call, which prints the error of a failed compile.
here="$(cd "$(dirname "$0")" && pwd)"; D=$1; M=$D/m; F=$D/f; H=$D/h; B=$D/w
. "$here/cw_frontend.sh"
exec 9>> "$CFW_LOG" || exit 9
export TMPDIR="$M"          # (as under nvcc, whose tools inherit its TMPDIR; the front end and the host track get their own)
# The background parts stay in the caller's process group, so a signal to the group reaches them. To end one here:
# cw_stop (cw_frontend.sh) - only when all of it is gone are files put where it wrote. (This script is itself a
# background job of cw.sh, so SIGINT and SIGQUIT are ignored in it and in what it starts: on those two it is cw.sh
# that ends all of this, with cw_stop.)
dev=""; fepid=""; hostpid=""
trap 'cw_stop "$dev"; cw_stop "$fepid"; cw_stop "$hostpid"' EXIT
trap 'exit 130' INT TERM HUP
ms() { echo $(( $(date +%s%N) / 1000000 )); }
while IFS= read -r l; do export "${l%%=*}=${l#*=}"; done < "$B/env"
mapfile -t c < "$B/cmds"; [ ${#c[@]} = 7 ] || exit 3
q() { grep -o -E -- "$1" <<< "$2" | head -n 1 | cut -d'"' -f2; }
ptx=$(q ' -o "[^"]*\.ptx" *$' "${c[3]}"); cubin=$(q ' -o "[^"]*\.cubin"' "${c[4]}"); mid=$(q '--module_id_file_name "[^"]*"' "${c[3]}")
stub=$(q '--stub_file_name "[^"]*"' "${c[3]}"); ii=$(q ' "[^"]*\.cpp1\.ii" -o ' "${c[3]}")
fb=$(q '--embedded-fatbin="[^"]*"' "${c[5]}"); obj=$(grep -o -E -- ' -o "[^"]*"' <<< "${c[6]}" | tail -n 1 | cut -d'"' -f2); cpp=$(q ' "[^"]*\.cudafe1\.cpp" -o ' "${c[6]}")
for v in "$ptx" "$cubin" "$mid" "$stub" "$ii" "$fb" "$cpp"; do [ -n "$v" ] && [ "$(dirname "$v")" = "$M" ] || exit 3; done
[ -n "$obj" ] && [ -s "$ii" ] || exit 3
run() { eval "${c[$1]}" > "$B/o.$1" 2>&1; }
t0=$(ms)
run 1 || exit 1
t1=$(ms)
devstart() { bash -c 'eval "$1" > "$3/o.3" 2>&1 && date +%s%N > "$3/t.cicc" && eval "$2" > "$3/o.4" 2>&1' _ "${c[3]}" "${c[4]}" "$B" & dev=$!; }
# CFW_KERNELS=1: cicc is not started on the whole unit. When the front end alone has written the unit's IR and the
# device cache does not hold it, cw_kernels.py compiles each kernel as a module of its own with cicc's back end
# (`cicc -libnvvm`), side by side, keeps each under a key of its own (CFW_DEVCACHE/k) and writes one PTX from them;
# ptxas then runs as nvcc printed it. The stub.c is the front end's. That PTX is NOT the one a plain compile makes
# (cw_kernels.py's header says how it differs), so this mode has a key base of its own (fastbuild.sh): nothing it
# stores is ever found by a build without it. Whenever it cannot be done - a cicc line with a word cw_backend does
# not know, no IR from the front end, cw_kernels.py refusing the unit - the unit is compiled as a whole, as always.
kern=""; kfe=""; kbe=""; kline=""
if [ "${CFW_KERNELS:-0}" = 1 ]; then
  if x=$(cw_backend "${c[3]}"); then kern=1; kfe=$(sed -n 1p <<< "$x"); kbe=$(sed -n 2p <<< "$x")
  else echo "KERNELS-OFF $CFW_UNIT (a word on the cicc line that the kernel mode does not know: ${x:0:80}; compiled as a whole)" >&9; fi
fi
[ -n "$kern" ] || devstart
# CFW_PARHOST=1, the host compile beside the device compile: nvcc's host command twice - with -S, on copies in DIR/h
# of the three files it reads (the .cpp, a stub.c, the fatbin.c without its data), and, later, as the assembler's
# call. Taken only when each word that is changed is there once.
#   hoststart STUB.c      starts it (hostpid, th0); false when the host command cannot be split so
skel=$CFW_DEVCACHE/skeleton.${CFW_KEYBASE:0:16}.c; hs=""; as=""; th0=0; th1=0
hoststart() {
  local o1=" -o \"$obj\"" o2=" -o \"$H/CFW-host.s\"" i1="\"$cpp\"" i2="\"$B/full.s\""
  [ "$(cw_count "${c[6]}" " -c ")" = 1 ] && [ "$(cw_count "${c[6]}" " -x c++ ")" = 1 ] && [ "$(cw_count "${c[6]}" "$o1")" = 1 ] && [ "$(cw_count "${c[6]}" "$i1")" = 1 ] &&
    rm -f "$H"/* && cp "$cpp" "$H/" && cp "$1" "$H/$(basename "$stub")" && cp "$skel" "$H/$(basename "$fb")" || return 1
  hs=${c[6]/"$o1"/$o2}; hs=${hs/ -c / -S }; hs=${hs//"$M/"/$H/}; as=${c[6]/ -x c++ / -x assembler }; as=${as/"$i1"/$i2}
  TMPDIR="$H" bash -c 'eval "$1" && date +%s%N > "$2/CFW-host.t"' _ "$hs" "$H" > "$B/o.6" 2>&1 & hostpid=$!; th0=$(ms)
}
# It needs the stub.c, which the front end writes at its end (af3.cu: 24 s). A device edit seldom changes the stub.c
# (it holds the kernels' launch code, not their bodies), so the stub.c of this unit's last compile is kept
# (CFW_DEVCACHE/stub, the temp directory's name taken out) and cc1plus is started on it at once. When the front end is
# done its stub.c is compared: the same bytes, and the host compile is already that far; other bytes, or no stub.c from
# the front end, and it is stopped and started again as before. Nothing of it is used that was not compared.
# (kept under nvcc's host command without this compile's temp directory: the unit and its options)
spec=""; spk=$CFW_DEVCACHE/stub/$(printf '%s\0' "$CFW_KEYBASE" "$(grep -o -E -- '--orig_src_file_name "[^"]*"' <<< "${c[3]}")" "${c[6]//"$D/"/}" | sha256sum | cut -c1-32)
if [ "${CFW_PARHOST:-0}" = 1 ] && [ -s "$skel" ] && [ -s "$spk" ] && python3 "$here/cw_splice.py" repath "@CFW-M@/" "$M/" "$spk" "$B/spstub" 2> /dev/null; then
  hoststart "$B/spstub" && spec=1
fi
# The front end alone, on copies of its two inputs in DIR/f, and then opt on its bitcode. Without CFW_KERNELS they
# never hold the build up: they are raced against 2. If cicc + ptxas are done first (CFW_FE_RACE=0: not this, for the self-test's tiny
# units), or CFW_FE_TIMEOUT seconds pass (default 120: af3.cu's front end takes 23 s and opt 4 s, beside 226 s of
# cicc, and a unit that needs four times that is not worth a core), they are killed, there is no key, nothing is
# stored and nothing they wrote is used - the stub.c is then cicc's own, and the host compile comes after it, as in 4.
#   feok: the front end's stub.c may be used (CFW_PARHOST, a device hit)     key: and there is a device key
key=""; hit=""; why=""; feok=""; noir=""; festub=$F/$(basename "$stub"); lims=${CFW_FE_TIMEOUT:-120}; opt=${CFW_OPT:-opt}
# (kernel mode: the opt of cicc's own LLVM, and its output is kept; and nothing is raced there - the front end is the
#  way to the device code, not a second copy of it - so the limit is only against a front end that hangs: 1800 s)
sbc=""; [ -z "$kern" ] || { opt=$CFW_KLLVM/opt; sbc=$F/CFW-fe.s.bc; lims=${CFW_FE_TIMEOUT:-1800}; }
lim=$(( lims * 1000 ))
! cw_lineinfo "${c[3]}" "${c[4]}" || why="debug or line information on the cicc or ptxas line"
command -v "$opt" > /dev/null || noir="no opt here (CFW_OPT), so no hash of the device code"
case " $CFW_FE_OPTS " in *syntax-only*) noir="--device-syntax-only in CFW_FE_OPTS, so no code in the front end's bitcode" ;; esac
# (without a key the front end alone is good for CFW_PARHOST only)
[ -n "$why" ] || [ -z "$noir" ] || [ "${CFW_PARHOST:-0}" = 1 ] || why=$noir
[ -n "$why" ] || fe=$(CFW_FE_OPTS="$CFW_FE_OPTS${kfe:+ $kfe}" cw_frontend "${c[3]//"$M/"/$F/}" "$F/CFW-fe.bc") || why="no -arch in the cicc command"
if [ -z "$why" ]; then
  cp "$ii" "$mid" "$F/" || exit 1
  TMPDIR="$F" bash -c 'eval "$1" || exit 1; [ -n "$4" ] || bash "$2" "$3" "$5" "$6" > "$3.sha" 2> /dev/null; exit 0' _ "$fe" "$here/cw_irkey.sh" "$F/CFW-fe.bc" "$noir" "$opt" "$sbc" > "$B/o.fe" 2>&1 & fepid=$!
  while kill -0 $fepid 2> /dev/null; do
    if [ -n "$dev" ] && [ "${CFW_FE_RACE:-1}" = 1 ] && ! kill -0 $dev 2> /dev/null; then why="cicc + ptxas finished before the front end alone and opt"; break; fi
    if [ $(( $(ms) - t1 )) -ge $lim ]; then why="the front end alone and opt ran past $lims s"; break; fi
    sleep 0.1
  done
  # what must be there: exit 0, bitcode (the front end exits 0 on options it rejects, having written nothing) and a
  # stub.c that is complete - it ends with the call that registers the device binary; for a key, opt's hash as well
  if [ -n "$why" ]; then cw_stop "$fepid"; r=$?; fepid=""; [ $r = 0 ] || exit 1
  elif ! wait $fepid; then why="the front end alone failed"
  elif [ "$(head -c 2 "$F/CFW-fe.bc" 2> /dev/null)" != BC ]; then why="the front end alone wrote no bitcode (cw_frontend.sh)"
  elif ! tail -n 5 "$festub" 2> /dev/null | grep -q '__cudaRegisterBinary'; then why="the front end's stub.c does not end with its registration call"
  elif ! python3 "$here/cw_splice.py" repath "$F/" "$M/" "$festub" "$B/festub" 2> /dev/null; then why="no stub.c from the front end alone"
  else
    feok=1; ir=$(cat "$F/CFW-fe.bc.sha" 2> /dev/null)
    if [ -n "$noir" ]; then why=$noir
    elif [ ${#ir} != 64 ]; then why="$opt could not read the front end's bitcode (cw_irkey.sh)"
    else key=$( { printf '%s\0' "dev6" "$CFW_KEYBASE" "$CFW_FE_OPTS" "${c[3]//"$M/"/}" "${c[4]//"$M/"/}" "${c[5]//"$M/"/}" "$ir"; cat "$mid"; grep -E '^[[:space:]]*#[[:space:]]*pragma' "$ii"; } | sha256sum | cut -d' ' -f1 )
    fi
  fi
  fepid=""
fi
if [ -n "$kern" ] && { [ -z "$key" ] || [ ! -s "$sbc" ]; }; then
  echo "KERNELS-OFF $CFW_UNIT (${why:-no IR of the unit from the front end alone}; compiled as a whole)" >&9; kern=""; devstart
fi
if [ -n "$spec" ] && { [ -z "$feok" ] || ! cmp -s "$B/festub" "$B/spstub"; }; then
  cw_stop "$hostpid"; r=$?; hostpid=""; spec=""; [ $r = 0 ] || exit 1
  echo "PARHOST-RESTART $CFW_UNIT ($([ -n "$feok" ] && echo "the stub.c is not the one of the last build" || echo "no stub.c from the front end alone"): the host compile that was started on the last one is dropped)" >&9
fi
t2=$(ms); ent=$CFW_DEVCACHE/${key:0:2}/$key; sfx=$$.$RANDOM
if [ -n "$key" ] && [ -s "$ent.meta" ]; then
  if zstd -d -q -f "$ent.ptx.zst" -o "$B/hit.ptx" 2> /dev/null && zstd -d -q -f "$ent.cubin.zst" -o "$B/hit.cubin" 2> /dev/null &&
     [ "$(sha256sum < "$B/hit.ptx" | cut -d' ' -f1)" = "$(sed -n 's/^ptx //p' "$ent.meta")" ] && [ "$(sha256sum < "$B/hit.cubin" | cut -d' ' -f1)" = "$(sed -n 's/^cubin //p' "$ent.meta")" ]; then
    # (the device compile is stopped and gone before anything is put where it wrote; what it left half written is
    #  replaced by the front end's complete stub.c)
    cw_stop "$dev"; r=$?; dev=""; [ $r = 0 ] || exit 1
    rm -f "$ptx" "$cubin" "$stub" && mv -f "$B/hit.ptx" "$ptx" && mv -f "$B/hit.cubin" "$cubin" && mv -f "$B/festub" "$stub" || exit 1
    # (cicc's messages are the front end's of this source; ptxas's are the ones of the compile that was stored)
    hit=1; rm -f "$B/o.3" "$B/o.4"; cp "$B/o.fe" "$B/o.3"; if [ -f "$ent.ptxas.out" ]; then cp "$ent.ptxas.out" "$B/o.4"; else : > "$B/o.4"; fi
    echo "DEV-HIT $CFW_UNIT key=${key:0:16} ir=${ir:0:16} cudafe_ms=$((t1-t0)) frontend_opt_ms=$((t2-t1)) unpack_ms=$(( $(ms)-t2 )) saved_s=$(sed -n 's/^device_s //p' "$ent.meta")" >&9
  else echo "DEV-BAD $CFW_UNIT key=${key:0:16} (cached PTX or cubin does not match its sha256: compiling)" >&9; fi
fi
par=""
if [ -z "$hit" ]; then
  if [ "${CFW_PARHOST:-0}" = 1 ] && [ -n "$feok" ] && [ -s "$skel" ] && [ -z "$hostpid" ]; then
    # (the stub.c with cicc's bytes, see 3)
    hoststart "$B/festub" || echo "PARHOST-FALLBACK $CFW_UNIT (a host command this cannot split: host compile as nvcc does it)" >&9
  fi
  if [ -n "$kern" ]; then
    # (the text of the IR, the kernels, then ptxas as nvcc printed it: one background job, ended like the device compile)
    ( "$CFW_KLLVM/llvm-dis" "$sbc" -o "$F/CFW-fe.s.ll" > "$B/o.k" 2>&1 &&
      python3 "$here/cw_kernels.py" build "$F/CFW-fe.s.ll" "$ptx" --store "$CFW_DEVCACHE/k" --work "$D/k" --cicc "$CICC_PATH/cicc" --llvm-as "$CFW_KLLVM/llvm-as" \
        --opts "$kbe" --keybase "$CFW_KEYBASE" ${CFW_KJOBS:+--jobs "$CFW_KJOBS"} >> "$B/o.k" 2>&1 &&
      date +%s%N > "$B/t.cicc" && eval "${c[4]}" > "$B/o.4" 2>&1 ) & dev=$!
    wait $dev; r=$?; dev=""
    if [ $r = 0 ]; then
      kline=$(grep -m 1 '^kernels=' "$B/o.k"); rm -f "$stub"; cp "$B/festub" "$stub" && { cat "$B/o.fe"; grep -v '^kernels=' "$B/o.k" || true; } > "$B/o.3" || exit 1
    else
      if [ -s "$B/t.cicc" ]; then x="ptxas failed on the PTX of the kernel mode"; else x=$(grep -m 1 '^refused: ' "$B/o.k" | cut -c10-300); [ -n "$x" ] || x=$(tail -n 1 "$B/o.k" | cut -c1-300); fi
      echo "KERNELS-REFUSED $CFW_UNIT (${x:-cw_kernels.py failed}; compiled as a whole)" >&9
      kern=""; rm -f "$ptx" "$cubin" "$B/t.cicc"; devstart; wait $dev; r=$?; dev=""; [ $r = 0 ] || exit 1
    fi
  else
    wait $dev; r=$?; dev=""; [ $r = 0 ] || exit 1          # (dev: reaped, so not a process to stop when this ends)
  fi
  t5=$(ms); t4=$(( $(cat "$B/t.cicc") / 1000000 ))
fi
t6=$(ms)
run 5 || exit 1
t7=$(ms)
[ -s "$skel" ] || { mkdir -p "$CFW_DEVCACHE" && python3 "$here/cw_splice.py" skeleton "$fb" "$skel.$sfx" 2> /dev/null && mv -f "$skel.$sfx" "$skel"; }
if [ -z "$hit" ]; then
  if [ -n "$feok" ] && ! cmp -s "$stub" "$B/festub"; then echo "DEV-NOSTORE $CFW_UNIT (the front end alone wrote another stub.c than cicc: compiled, nothing stored)" >&9; feok=""
  elif [ -z "$key" ]; then echo "DEV-NOKEY $CFW_UNIT ($why: compiled, nothing stored) cicc_s=$(( (t4-t1)/1000 )) ptxas_s=$(( (t5-t4)/1000 ))" >&9
  else
    # (what ptxas printed, -Xptxas -v say, is kept with the entry when it is small, and a line in its place when not)
    if [ "$(stat -c %s "$B/o.4")" -le 65536 ]; then cp "$B/o.4" "$B/ptxas.out"; else echo "(ptxas printed $(stat -c %s "$B/o.4") bytes when this device code was compiled; not kept in the device cache)" > "$B/ptxas.out"; fi
    mkdir -p "$CFW_DEVCACHE/${key:0:2}" && zstd -q -3 -T4 -f "$ptx" -o "$ent.ptx.zst.$sfx" && zstd -q -3 -T4 -f "$cubin" -o "$ent.cubin.zst.$sfx" && cp "$B/ptxas.out" "$ent.ptxas.out.$sfx" &&
      { printf 'ptx %s\ncubin %s\ndevice_s %s\ncicc_s %s\nptxas_s %s\nunit %s\ndate %s\n' "$(sha256sum < "$ptx" | cut -d' ' -f1)" "$(sha256sum < "$cubin" | cut -d' ' -f1)" "$(( (t5-t1)/1000 ))" "$(( (t4-t1)/1000 ))" "$(( (t5-t4)/1000 ))" "$CFW_UNIT" "$(date +%FT%T)" > "$ent.meta.$sfx"; } &&
      mv -f "$ent.ptx.zst.$sfx" "$ent.ptx.zst" && mv -f "$ent.cubin.zst.$sfx" "$ent.cubin.zst" && mv -f "$ent.ptxas.out.$sfx" "$ent.ptxas.out" && mv -f "$ent.meta.$sfx" "$ent.meta" ||
      rm -f "$ent.ptx.zst.$sfx" "$ent.cubin.zst.$sfx" "$ent.ptxas.out.$sfx" "$ent.meta.$sfx"
    echo "DEV-MISS $CFW_UNIT key=${key:0:16} ir=${ir:0:16} cudafe_ms=$((t1-t0)) frontend_opt_ms=$((t2-t1)) cicc_s=$(( (t4-t1)/1000 )) ptxas_s=$(( (t5-t4)/1000 ))${kline:+ BY KERNEL: $kline}" >&9
  fi
fi
t8=$(ms)
if [ -n "$hostpid" ]; then
  if wait $hostpid && th1=$(( $(cat "$H/CFW-host.t") / 1000000 )) && [ -n "$feok" ] && python3 "$here/cw_splice.py" splice "$H/CFW-host.s" "$fb" "$skel" "$B/full.s" 2>> "$B/o.6" &&
     eval "$as" >> "$B/o.6" 2>&1; then par=1
  else echo "PARHOST-FALLBACK $CFW_UNIT (host compile as nvcc does it)" >&9; rm -f "$obj"; fi
  hostpid=""
fi
[ -n "$par" ] || run 6 || exit 1
# (the stub.c for the next compile of this unit to start its host compile on)
if [ "${CFW_PARHOST:-0}" = 1 ]; then
  mkdir -p "$CFW_DEVCACHE/stub" && python3 "$here/cw_splice.py" repath "$M/" "@CFW-M@/" "$stub" "$spk.$sfx" 2> /dev/null && mv -f "$spk.$sfx" "$spk" || rm -f "$spk.$sfx"
fi
echo "STAGED $CFW_UNIT fatbinary_ms=$((t7-t6)) host_compile_s=$(( ($(ms)-t8)/1000 ))${par:+ (beside the device compile${spec:+, started on the stub.c of the last build}: cc1plus $(( (th1-th0)/1000 )) s, then splice + as)} total_s=$(( ($(ms)-t0)/1000 ))" >&9
exit 0
