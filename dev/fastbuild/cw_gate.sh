# cw_gate.sh - the fail-closed gate of the nvcc compile cache. Source it: it only defines functions.
#
# A call is cached only when everything about it is on the positive list below. Anything else is handed to plain
# nvcc untouched, never cached, with one reason line. (A black list does not work: too many options and environment
# variables make the compiler read or write a file that the cache key does not cover, for example -Xcompiler @file,
# -Xcompiler -specs=FILE, --time FILE, -MD, --keep, COMPILER_PATH, DEPENDENCIES_OUTPUT.)
#
#   cw_gate_args "$@"        the argument vector of the nvcc call (and the environment)
#                            returns 0 and prints one reason line: hand off.  returns 1, prints nothing: may be cached.
#   cw_gate_ii FILE...       the preprocessed files
#                            returns 0 and prints one reason line: hand off.  returns 1, prints nothing: may be cached.
#   cw_key_extra 'COMMAND'   the host-compile command as `nvcc --dryrun` prints it, without the leading "#$ "
#                            returns 0 and prints key material, one item a line.  returns 2 and prints one reason
#                            line: hand off.
#
# The whitelist of cw_gate_args. "build.sh:N" is line N of build.sh at upstream head 550f5539; the forms were also
# recorded from real runs of it, with a script named nvcc first on PATH that wrote down its arguments: every port,
# for this machine's card and with --archs=, --define= and --incremental. Checked with nvcc of CUDA 12.8.1.
#
#   argument                              from
#   -O1                                   build.sh:417,425
#   -std=c++17                            build.sh:417,425
#   -arch=sm_NN                           build.sh:86      this machine's card; NN digits only (-arch=sm_90a is two
#                                                          device compiles, and build.sh:90 does not pass it)
#   -arch sm_NN                           the same option in two words (nvcc: same commands)
#   -gencode arch=compute_X,code=sm_X     build.sh:90,110  this machine's card when it is sm_90a, sm_100a, sm_120a
#                                         build.sh:101     --archs=: X is NN or NNa, the same X twice
#   -gencode arch=compute_X,code=compute_X  build.sh:105   --archs=: the PTX of the last card
#   --threads N                           build.sh:98      --archs= (build.sh passes 0); N a number
#   -Xptxas --split-compile=0             build.sh:122     no other -Xptxas value
#   --default-stream per-thread           build.sh:418,426
#   --use_fast_math                       build.sh:346     af3, af2
#   -I<dir>                               build.sh:124 (CUPTI), 422 (af2's relax_lib.cu)
#   -D<name>[=<value>]                    build.sh:36 (--define=), 424 (-DLF_TLS=thread_local)
#   -U<name>   -isystem <dir>             not from build.sh; as -I and -D, all their effect is in the preprocessed files
#   -c                                    build.sh:309
#   <file>.cu                             build.sh:309     exactly one
#   -o <file>                             build.sh:309     exactly one ("-o<file>" is an nvcc error)
#
# One architecture, which is one device compile: EITHER one -arch and no -gencode, OR -gencode only, all with the same
# arch=compute_X, exactly one of them code=sm_X and at most one code=compute_X. That is build.sh without --archs
# and with --archs=NN for one card that is not 90, 100 or 120 ("--archs=89": --threads 0, sm_89 and the PTX of
# compute_89). With two architectures nvcc preprocesses and compiles the device code once for each.
# build.sh also passes these, and they are handed off: --archs= with two cards or with 90, 100, 120 (compute_90a and
# compute_90 are two architectures), -M / -MD -MT -MF (--incremental, build.sh:314,321), the link (build.sh:444).
#
# NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS (measured, 12.8.1): nvcc splits them at spaces and tabs (not at newlines; a
# double quote groups words and stays in the word; a backslash is a fatal error), puts the PREPEND words before its
# arguments and the APPEND words after them. A second -arch replaces the first (the last one counts, with a warning);
# a -gencode is ADDED to the architectures there are, -arch's too. So their words go through the same list, in
# nvcc's order, and count for the one-architecture rule.
#
# nvcc's own variables: nvcc also takes the variables of its nvcc.profile, and a few more, from the ENVIRONMENT, and
# puts their words on the commands it runs, where no list of arguments sees them: INCLUDES=@file or
# INCLUDES=-specs=FILE reach every gcc command, PTXAS_FLAGS="--options-file FILE" reaches ptxas. Measured with
# 12.8.1 and 13.0.88: every name the dry run prints, the profile has or the nvcc program contains was set in the
# environment, and the dry run compared. These changed it, and each of them set, even empty, is a hand-off:
#   INCLUDES  SYSTEM_INCLUDES (13.0)  -> the gcc commands        CUDAFE_FLAGS -> cudafe++ and cicc
#   PTXAS_FLAGS  OCG_FLAGS  -> ptxas and fatbinary               NVVM_FLAGS   -> cicc
#   LIBRARIES  NV_NVVM_VERSION  -> a "#$ NAME=" line of the dry run only (taken up all the same)
# (Also taken from the environment and not handed off: NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS, above; NVCC_CCBIN,
# the compiler, which is the first word of the dry run's gcc commands and is identified by cw_key_extra.)
# This check is in cw_gate_args only, which must be called on the environment the build has: the dry run prints
# nvcc's own "#$ INCLUDES=..." lines, and a caller that has exported those would be handed off every time.

cw_gate_args() {
  local v a next i n
  local -a all=() from=() words=()
  local inputs=0 nc=0 no=0 arch="" gen="" sm="" ptx=""
  local re_arch='^-arch[= ]sm_[0-9]+$' re_gencode='^-gencode arch=compute_([0-9]+a?),code=(sm|compute)_([0-9]+a?)$'

  for v in DEPENDENCIES_OUTPUT SUNPRO_DEPENDENCIES; do   # gcc writes a dependency file a cache hit would not
    [ -z "${!v+x}" ] || { echo "environment variable is set, the compiler writes a dependency file: $v"; return 0; }
  done
  # nvcc's own variables (see the top of this file): their words go onto its commands past the whitelist
  for v in INCLUDES SYSTEM_INCLUDES LIBRARIES CUDAFE_FLAGS PTXAS_FLAGS NVVM_FLAGS OCG_FLAGS NV_NVVM_VERSION; do
    [ -z "${!v+x}" ] || { echo "environment variable is set, nvcc adds its words to the compiler's commands: $v"; return 0; }
  done

  # the vector as nvcc sees it: NVCC_PREPEND_FLAGS, the arguments, NVCC_APPEND_FLAGS
  for v in NVCC_PREPEND_FLAGS - NVCC_APPEND_FLAGS; do
    if [ "$v" = - ]; then
      for a in "$@"; do all+=("$a"); from+=(""); done
      continue
    fi
    case ${!v-} in *[\"\'\\]*|*[!$'\t'[:print:]]*)
      echo "environment variable has a quote, backslash or control character, cannot split it as nvcc does: $v"; return 0 ;;
    esac
    IFS=$' \t' read -r -a words <<< "${!v-}"
    for a in ${words[@]+"${words[@]}"}; do all+=("$a"); from+=(" (in $v)"); done
  done
  n=${#all[@]}

  # every word, option or value. The dry run prints values inside double quotes and the wrapper runs that text with a
  # shell: \ $ ` " would not arrive as nvcc passes them.
  i=0
  while [ "$i" -lt "$n" ]; do
    a=${all[i]}
    case $a in
      @*) echo "argument starts with @ (a response file): $a${from[i]}"; return 0 ;;
      *[\"\\\$\`]*|*[[:cntrl:]]*) echo "argument has a \" \\ \$ \` or control character: $a${from[i]}"; return 0 ;;
    esac
    i=$((i+1))
  done

  i=0
  while [ "$i" -lt "$n" ]; do
    a=${all[i]}; v=${from[i]}; next=${all[i+1]-}; i=$((i+1))
    case $a in
      -O1|-std=c++17|--use_fast_math) ;;
      -I?*|-D?*|-U?*) ;;
      -c) nc=$((nc+1)); [ "$nc" = 1 ] || { echo "argument given twice: -c$v"; return 0; } ;;
      -o)
        [ "$i" -lt "$n" ] && [ -n "$next" ] && [ "${next#-}" = "$next" ] || { echo "-o without a file name$v"; return 0; }
        no=$((no+1)); [ "$no" = 1 ] || { echo "more than one output file: -o $next$v"; return 0; }
        i=$((i+1)) ;;
      -isystem)
        [ "$i" -lt "$n" ] && [ -n "$next" ] && [ "${next#-}" = "$next" ] || { echo "-isystem without a directory$v"; return 0; }
        i=$((i+1)) ;;
      -Xptxas)
        [ "$next" = --split-compile=0 ] || { echo "argument not on the cache whitelist: -Xptxas $next$v"; return 0; }
        i=$((i+1)) ;;
      --default-stream)
        [ "$next" = per-thread ] || { echo "argument not on the cache whitelist: --default-stream $next$v"; return 0; }
        i=$((i+1)) ;;
      --threads)
        case $next in ''|*[!0-9]*) echo "argument not on the cache whitelist: --threads $next$v"; return 0 ;; esac
        i=$((i+1)) ;;
      -arch|-arch=*)
        [ "$a" != -arch ] || { a="$a $next"; i=$((i+1)); }
        [[ $a =~ $re_arch ]] || { echo "argument not on the cache whitelist: $a$v"; return 0; }
        [ -z "$arch$gen" ] || { echo "more than one architecture: $a$v"; return 0; }
        arch=$a ;;
      -gencode)
        a="$a $next"; i=$((i+1))
        # BASH_REMATCH: 1 the X of arch=compute_X, 2 sm or compute, 3 the X of code=
        [[ $a =~ $re_gencode ]] && [ "${BASH_REMATCH[1]}" = "${BASH_REMATCH[3]}" ] || { echo "argument not on the cache whitelist: $a$v"; return 0; }
        [ -z "$arch" ] && { [ -z "$gen" ] || [ "$gen" = "${BASH_REMATCH[1]}" ]; } || { echo "more than one architecture: $a$v"; return 0; }
        gen=${BASH_REMATCH[1]}
        if [ "${BASH_REMATCH[2]}" = sm ]; then
          [ -z "$sm" ] || { echo "more than one architecture: $a$v"; return 0; }
          sm=1
        else
          [ -z "$ptx" ] || { echo "argument given twice: $a$v"; return 0; }
          ptx=1
        fi ;;
      -*)
        # (named with its value: -X<tool> always has one; another option when the next word is not an option or the input)
        case $a in -X*) a="$a $next" ;; *) case $next in ''|-*|*.cu) ;; *) a="$a $next" ;; esac ;; esac
        echo "argument not on the cache whitelist: $a$v"; return 0 ;;
      *.cu)
        # (the file's name is part of nvcc's temp file names, which the dry run prints without quotes)
        case ${a##*/} in *[!A-Za-z0-9_.+-]*) echo "input file name has a character other than A-Z a-z 0-9 _ . + -: $a$v"; return 0 ;; esac
        inputs=$((inputs+1)); [ "$inputs" = 1 ] || { echo "more than one input file: $a$v"; return 0; } ;;
      *) echo "argument not on the cache whitelist: ${a:-(an empty argument)}$v"; return 0 ;;
    esac
  done

  [ "$inputs" = 1 ] || { echo "no input file (one .cu file is needed)"; return 0; }
  [ "$nc" = 1 ] || { echo "not a compile to an object file: no -c"; return 0; }
  [ "$no" = 1 ] || { echo "no output file: no -o FILE"; return 0; }
  [ -n "$arch$sm" ] || { echo "no target architecture: no -arch=sm_NN and no -gencode arch=compute_X,code=sm_X"; return 0; }
  return 1
}

# An assembler directive that reads a file (.incbin, .include) inside asm("...") is not in the preprocessed text and
# not in the key. One fixed-string grep a file, which stops at the first hit. "incbin" without its dot, so that
# "\x2eincbin" is seen too; ".include" with it, because std::includes is in every unit. A hit in a comment or an
# ordinary string only costs a hand-off.
# NOT seen: a directive put together by the compiler or the assembler (".inc" "bin", "\151ncbin", a .macro).
cw_gate_ii() {
  local f hit
  [ $# -gt 0 ] || { echo "no preprocessed file to check"; return 0; }
  for f in "$@"; do
    if hit=$(LC_ALL=C grep -a -m 1 -n -o -F -e incbin -e .include -- "$f" 2>/dev/null); then
      hit=${hit%%$'\n'*}
      echo "assembler directive that reads a file (${hit#*:}) in $f, line ${hit%%:*}"; return 0
    elif [ $? != 1 ]; then
      echo "cannot read the preprocessed file: $f"; return 0
    fi
  done
  return 1
}

# "NAME resolved-path size mtime" of a program file; fails when there is no such file
_cw_gate_file() {
  local p
  p=$(readlink -f -- "$2") && [ -f "$p" ] && printf '%s %s %s\n' "$1" "$p" "$(stat -c '%s %Y' -- "$p")"
}

# The headers the host compile opens AFTER preprocessing, one file a line. The preprocessed text does not show a
# change to them, so they are found and hashed here. nvcc's generated
# <unit>.cudafe1.cpp has  #include "crt/host_runtime.h"  and includes <unit>.cudafe1.stub.c, which has that line again
# (the second time the header takes its other branch: common_functions.h, math_functions.h, math_constants.h ...) and
# includes <unit>.fatbin.c, which has  #include "fatbinary_section.h". The compiler looks for these two beside the
# generated file (the temp directory), then in each -I, then in the toolkit; for the headers they include, beside the
# includer and then in each -I. So a file of the same name in an -I directory replaces the toolkit's.
# Here the compiler runs with the host compile's own options and -E -H over a probe file that has the generated
# files' preprocessor lines, in an empty directory; -H names every file it opens. (Lines as CUDA 12.8.1 and 13.0.88
# write them; test_gate.sh compares the list with the files a real host compile opens.)
#   _cw_gate_late_headers COMPILER OPTION...
_cw_gate_late_headers() {
  local d list rc
  d=$(mktemp -d "${TMPDIR:-/tmp}/cw-gate.XXXXXXXXXX") || return 1
  printf '%s\n' \
    '#define __nv_is_extended_device_lambda_closure_type(X) false' \
    '#define __nv_is_extended_host_device_lambda_closure_type(X) false' \
    '#define __nv_is_extended_device_lambda_with_preserved_return_type(X) false' \
    '#if !defined(__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__)' \
    '#define __CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__' \
    '#endif' \
    '#include "crt/host_runtime.h"' \
    '#define _NV_ANON_NAMESPACE probe' \
    '#define __NV_CUBIN_HANDLE_STORAGE__ static' \
    '#if !defined(__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__)' \
    '#define __CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__' \
    '#endif' \
    '#include "crt/host_runtime.h"' \
    '#ifndef __SKIP_INTERNAL_FATBINARY_HEADERS' \
    '#include "fatbinary_section.h"' \
    '#endif' > "$d/probe.cpp"
  if list=$("$@" -E -H -o /dev/null "$d/probe.cpp" 2>&1); then rc=0; else rc=1; fi
  rm -rf -- "$d"
  [ $rc = 0 ] || return 1
  sed -n 's/^\.\.* //p' <<< "$list"   # -H prints ". file", ".. file included by it", ...
}

# What the object depends on and neither the preprocessed files nor the dry run show:
#   compiler <file> <size> <mtime>    the file the command's first word resolves to on PATH (the dry run has only the
#                                     word, "gcc"). It must be an ELF program: see below.
#   as <file> <size> <mtime>          the assembler that compiler runs. Another assembler can give another object, and
#                                     gcc takes its own or COMPILER_PATH's, not PATH's: it is asked (-print-prog-name).
#                                     It must be an ELF program too.
#   cc1plus <file> <size> <mtime>     the compiler proper, for the same reason, and an ELF program too
#   COMPILER_PATH=<value>             or "COMPILER_PATH unset"; the same for GCC_EXEC_PREFIX. Both change which
#                                     programs and files gcc uses, and the dry run does not print them.
#   late-headers <sha256>             of the sha256sum lines (content and path) of the files above: the host compile
#                                     opens these headers after preprocessing.
# Call it with the PATH and TMPDIR the host compile will have. A file with a late header's name in the temp
# directory itself is not hashed: hand off.
cw_key_extra() {
  local cmd=${1-} c w="" q="" has="" i cc ccfile src="" dir d h t id out
  local -a tok=() args=() files=()

  # the words of the command: split at spaces outside double quotes, quotes removed
  case $cmd in *[\\\$\`\']*|*[[:cntrl:]]*) echo "host compile command has a \\ \$ \` ' or control character"; return 2 ;; esac
  i=0
  while [ "$i" -lt "${#cmd}" ]; do
    c=${cmd:i:1}; i=$((i+1))
    if [ "$c" = '"' ]; then
      has=1; if [ -n "$q" ]; then q=""; else q=1; fi
    elif [ "$c" = ' ' ] && [ -z "$q" ]; then
      [ -z "$has" ] || tok+=("$w"); w=""; has=""
    else
      w+=$c; has=1
    fi
  done
  [ -z "$q" ] || { echo "host compile command has an unclosed quote"; return 2; }
  [ -z "$has" ] || tok+=("$w")

  # the compiler, and its options without -c, -o FILE and the generated source
  cc=${tok[0]-}
  [ -n "$cc" ] || { echo "no host compile command"; return 2; }
  i=1
  while [ "$i" -lt "${#tok[@]}" ]; do
    t=${tok[i]}; i=$((i+1))
    case $t in
      -c) ;;
      -o) i=$((i+1)) ;;
      -*) args+=("$t") ;;
      *.cudafe1.cpp) [ -z "$src" ] || { echo "host compile command has two source files"; return 2; }; src=$t ;;
      *) args+=("$t") ;;
    esac
  done
  [ -n "$src" ] || { echo "host compile command does not compile a .cudafe1.cpp file"; return 2; }

  ccfile=$(type -P -- "$cc") || { echo "host compiler not found on PATH: $cc"; return 2; }
  # (a wrapper script can start another compiler tomorrow without changing itself: its size and time say nothing)
  [ "$(head -c 4 -- "$(readlink -f -- "$ccfile")" 2>/dev/null | od -An -tx1 | tr -d ' \n')" = 7f454c46 ] ||
    { echo "host compiler is not an ELF program (a wrapper script?): $ccfile"; return 2; }
  out=$(_cw_gate_file compiler "$ccfile") || { echo "cannot stat the host compiler: $ccfile"; return 2; }
  for h in as cc1plus; do
    t=$("$ccfile" -print-prog-name=$h 2>/dev/null) || t=""
    case $t in */*) ;; *) t=$(type -P -- "$t") || t="" ;; esac   # (a bare name: the compiler would search PATH)
    id=$(_cw_gate_file "$h" "$t") || { echo "cannot find the $h that the host compiler runs: $ccfile"; return 2; }
    # (as for the compiler: a script in its place can be edited to the same size and time, or start another program)
    [ "$(head -c 4 -- "$(readlink -f -- "$t")" 2>/dev/null | od -An -tx1 | tr -d ' \n')" = 7f454c46 ] ||
      { echo "the $h that the host compiler runs is not an ELF program (a wrapper script?): $t"; return 2; }
    out+=$'\n'$id
  done
  for h in COMPILER_PATH GCC_EXEC_PREFIX; do
    if [ -n "${!h+x}" ]; then out+=$'\n'"$h=${!h}"; else out+=$'\n'"$h unset"; fi
  done

  # the late headers
  case $src in */*) dir=${src%/*} ;; *) dir=. ;; esac
  for d in "$dir" "${TMPDIR:-/tmp}"; do
    for h in crt/host_runtime.h crt/storage_class.h crt/func_macro.h math_constants.h fatbinary_section.h; do
      [ ! -e "$d/$h" ] || { echo "a file with a toolkit header's name is in the compile's temp directory: $d/$h"; return 2; }
    done
  done
  mapfile -t files < <(_cw_gate_late_headers "$ccfile" ${args[@]+"${args[@]}"})
  [ "${#files[@]}" -gt 0 ] || { echo "the host compiler cannot find the toolkit headers of the host compile (crt/host_runtime.h, fatbinary_section.h)"; return 2; }
  h=$(set -o pipefail; sha256sum -- "${files[@]}" | sha256sum) || { echo "cannot read a toolkit header of the host compile"; return 2; }
  printf '%s\nlate-headers %s\n' "$out" "${h%% *}"
  return 0
}
