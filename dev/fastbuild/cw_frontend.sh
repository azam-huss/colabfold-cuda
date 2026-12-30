# dev/fastbuild/cw_frontend.sh: what cw.sh, cw_stages.sh and selftest.sh ask of one of nvcc's stage commands, as
# `nvcc --dryrun` prints it. Sourced, so that all three ask the same thing.
#
#   cw_safe 'a stage command'      true when a shell reads the line back as the words nvcc printed and nothing else
# The stages are run with eval. nvcc puts an argument with a space or a double quote between double quotes (the quote
# as \") and prints the others as they are, so a line is taken only when, outside its quoted parts, it has nothing
# but letters, digits and _@%+=:,./- and, anywhere, no $ (but the "$CICC_PATH/cicc" a cicc line starts with), no `,
# no ' and no backslash that is not before a double quote. Anything else is not run here.
#   cw_hostopt 'a gcc command'     prints why the object cache cannot hold this compile, and is false then
# Options that put the place or the time of the compile into the object or beside it: debug information (the host
# file is compiled under its temp name), dependency and profile files, dumps. Not every such option of gcc is known
# here; cw.sh also looks for the temp directory's name in the object before it stores one.
#   cw_stop PID                    ends a background child of this shell and everything it started
# They are stopped first, from the top down (a stopped process starts nothing), then killed, and waited for until
# none is left: only then is it true that nothing writes any more where they wrote. False when one is still there
# after 20 s.
#   cw_lineinfo 'the cicc command' 'the ptxas command'      true when one of them asks for debug or line information
# The PTX then says where its code stands in the source (.loc), which is exactly what `opt --strip-debug` takes out
# of the IR that the device key hashes. As the options stand on the two lines (CUDA 12.4, 12.8, 13.0): nvcc -G /
# --device-debug is cicc --debug_mode -g -O0 and ptxas -g; nvcc -lineinfo / --generate-line-info is cicc
# -generate-line-info and ptxas --generate-line-info; -Xcicc -g is cicc -g.
#   cw_frontend 'the cicc command' OUT.bc      prints the command that runs cicc's FRONT END ALONE on that unit
# The front end (EDG, "lgenfe") is the part of cicc that parses the preprocessed source. It writes the stub.c that the
# host compile includes, the device code as C (.gpu) and a .c, under the names given on nvcc's line, and to OUT.bc
# the unit's device code as LLVM bitcode: the NVVM IR that the rest of cicc compiles to PTX (cw_irkey.sh hashes it).
# `cicc -lgenfe --emit-llvm-bc` is not a documented interface: it is what the cicc of CUDA 12.4, 12.8 and 13.0 accepts.
#   - the driver's options for the back end are left out (it rejects them, writes nothing and still exits 0 - which
#     is why cw_stages.sh asks for the files, not the exit status): -arch goes in as --nv_arch, -m64 as --m64, and
#     -split-compile <n>, which CUDA 13.0's nvcc adds, is dropped. nvcc's whole cicc line stays part of the device key.
#   - CFW_FE_OPTS: more options for this call, none by default. --device-syntax-only makes the front end stop before
#     it builds the functions' IR: the stub.c, .gpu and .c are the same bytes (af3.cu and small units), the bitcode
#     is then an empty 1.5 kB and there can be no device key - but on a unit so large that the IR is not built
#     within CFW_FE_TIMEOUT it is what still gives CFW_PARHOST its stub.c.
#   cw_backend 'the cicc command'      for CFW_KERNELS=1 (cw_kernels.py): the command's options in two lines
# Line 1: what the front end alone must also be given (--gen_div_approx_ftz, which changes the IR it writes; the
# other back-end options do not). Line 2: the back end's options as `cicc -libnvvm` spells them (-arch=, -ftz=,
# -prec-div=, -prec-sqrt=, -fma=, -fast-math). False, printing the word, when the line holds a word that is not on
# the list here - the cicc line that CUDA 12.4, 12.8 and 13.0 print for build.sh's nvcc call - or lacks one of the four
# numeric options: nothing is left to a default.
: "${CFW_FE_OPTS=}"
shopt -u patsub_replacement 2> /dev/null          # (bash 5.2: an & in a path stays an & in ${x//a/b})
cw_safe() {
  local s=${1#'"$CICC_PATH/cicc" '} t
  case "$s" in *'$'*|*'`'*|*"'"*) return 1 ;; esac
  t=${s//'\"'/}; case "$t" in *'\'*) return 1 ;; esac
  t=$(sed 's/"[^"]*"//g' <<< "$t")
  [[ $t != *'"'* && $t =~ ^[A-Za-z0-9_@%+=:,./\ -]*$ ]]
}
cw_hostopt() {
  local a w; eval "a=( $1 )"          # (a line that cw_safe took)
  for w in "${a[@]:1}"; do
    case "$w" in
      -g0) ;;
      -g*|--g*|-Wa,-g*|-Wa,*,-g*|-Wa,--g*|-Wa,*,--g*) echo "host debug information ($w): the host file is compiled under its temp name"; return 1 ;;
      -M|-MM|-MD|-MMD|-MF|-MT|-MQ|-MP|-MG) echo "a dependency file of the host compiler ($w)"; return 1 ;;
      --coverage|-ftest-coverage|-fprofile-*|-fauto-profile*|-fbranch-probabilities) echo "profile or coverage files of the host compiler ($w)"; return 1 ;;
      -fdump-*|-fstack-usage|-fcallgraph-info*|-save-temps*|-aux-info|-fopt-info*|-fsave-optimization-record*|-frecord-gcc-switches|-frandom-seed*|-ftime-report*|-fmem-report*|-H|-v|-Q)
        echo "an option of the host compiler that writes files or text of its own ($w)"; return 1 ;;
    esac
  done
  return 0
}
cw_tree() { local p; kill -STOP "$1" 2> /dev/null || return 0; for p in $(ps -o pid= --ppid "$1" 2> /dev/null); do cw_tree "$p"; done; echo "$1"; }
cw_stop() {
  local all p n=0; [ -n "${1:-}" ] || return 0
  all=$(cw_tree "$1"); [ -z "$all" ] || kill -KILL $all 2> /dev/null; wait "$1" 2> /dev/null
  for p in $all; do while kill -0 "$p" 2> /dev/null; do n=$((n+1)); [ $n -lt 400 ] || return 1; sleep 0.05; done; done
  return 0
}
cw_count() { local x=${1//"$2"/}; echo $(( (${#1} - ${#x}) / ${#2} )); }          # how often $2 stands in $1
cw_lineinfo() { case " $1 $2 " in *" -g "*|*" -G"*|*debug_mode*|*device-debug*|*lineinfo*|*line-info*|*line_info*) return 0 ;; esac; return 1; }
cw_frontend() {
  local c=$1 arch
  arch=$(grep -o -E -- ' -arch compute_[0-9a-z]+' <<< "$c" | awk '{print $2}'); [ -n "$arch" ] || return 1
  c=$(sed -E 's# -arch compute_[0-9a-z]+##; s# -m64# --m64#; s# --no-version-ident##; s# -ftz=[01]##; s# -prec_div=[01]##; s# -prec_sqrt=[01]##; s# -fmad=[01]##; s# -fast-math##; s# --gen_div_approx_ftz##; s# -split-compile(-extended)?[ =][0-9]+##g; s# -o "[^"]*" *$##' <<< "$c")
  printf '%s\n' "${c%% *} -lgenfe --emit-llvm-bc $CFW_FE_OPTS --nv_arch $arch ${c#* } -o \"$2\""          # (the first word is cicc)
}
cw_backend() {
  local a w i=0 fe="" be="" arch="" n=0 s=${1#'"$CICC_PATH/cicc" '}
  eval "a=( ${s#cicc } )"          # (a line that cw_safe took; without the program's own name)
  while [ $i -lt ${#a[@]} ]; do
    w=${a[$i]}; i=$((i + 1))
    case "$w" in
      --orig_src_file_name|--orig_src_path_name|--include_file_name|--module_id_file_name|--gen_c_file_name|--stub_file_name|--gen_device_file_name|-o) i=$((i + 1)) ;;
      --c++[0-9][0-9]|--gnu_version=[0-9]*|--display_error_number|--allow_managed|-m64|--no-version-ident|-tused|*.cpp1.ii) ;;
      --static-host-stub|--device-hidden-visibility) ;;          # (CUDA 13.0: words of the front end, and they stay on its line)
      # (compute_100 and up: the front end writes LLVM 20 bitcode and the back end is NVVM 20, in CUDA 12.8 and 13.0
      #  alike; cw_kernels.py and the tools it is given read the LLVM 7.0.1 bitcode of compute_75 ... compute_90a)
      -arch) arch=${a[$i]:-}; i=$((i + 1)); [[ $arch =~ ^compute_[0-9]+[a-z]?$ ]] || { echo "-arch $arch"; return 1; }
             w=${arch#compute_}; [ "${w%[a-z]}" -lt 100 ] || { echo "-arch $arch (LLVM 20 bitcode; the kernel mode reads LLVM 7.0.1's)"; return 1; } ;;
      -ftz=[01]) be+=" $w"; n=$((n + 1)) ;;
      -prec_div=[01]) be+=" -prec-div=${w#*=}"; n=$((n + 1)) ;;
      -prec_sqrt=[01]) be+=" -prec-sqrt=${w#*=}"; n=$((n + 1)) ;;
      -fmad=[01]) be+=" -fma=${w#*=}"; n=$((n + 1)) ;;
      -fast-math) be+=" -fast-math" ;;
      --gen_div_approx_ftz) fe="--gen_div_approx_ftz" ;;
      *) echo "$w"; return 1 ;;
    esac
  done
  [ -n "$arch" ] && [ $n = 4 ] || { echo "not each of -arch, -ftz, -prec_div, -prec_sqrt, -fmad once"; return 1; }
  printf '%s\n-arch=%s%s\n' "$fe" "$arch" "$be"
}
