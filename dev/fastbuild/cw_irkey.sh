#!/bin/bash
# dev/fastbuild/cw_irkey.sh FE.bc [OPT [KEEP.bc]]: prints the sha256 that stands for a unit's device code in the device key of
# cw_stages.sh, and exits 0. Exit 1 and nothing printed: no hash (FE.bc is not bitcode, OPT is not there, OPT failed
# or what it wrote is not bitcode) - and then there is no device key.
#   FE.bc   the bitcode cicc's front end writes (cw_frontend.sh): the NVVM IR that cicc's back end compiles
#   OPT     LLVM's opt; default $CFW_OPT, else the opt on the PATH
#   KEEP.bc where the bitcode without its debug metadata is left (CFW_KERNELS: cw_kernels.py compiles from it)
# The only thing in that IR that depends on WHERE in the source the code stands is LLVM's debug metadata
# (DISubprogram, DILocation, ...), which says nothing to a compile without -g. LLVM's own `opt --strip-debug` takes
# exactly that out, and what it writes is hashed. Nothing is parsed or rewritten here; there are no rules about names.
# A stock LLVM reads cicc's bitcode (LLVM 22.1.8 reads CUDA 12.8.1's); an older LLVM may not read a newer toolkit's,
# and then this exits 1. The bytes opt writes depend on its version: opt's path and version are in the key base.
bc=$1; opt=${2:-${CFW_OPT:-opt}}; keep=${3:-}
[ "$(head -c 2 "$bc" 2> /dev/null)" = BC ] || exit 1
command -v "$opt" > /dev/null || exit 1
t=$(mktemp "${TMPDIR:-/tmp}/cw-irkey.XXXXXX") || exit 1
trap 'rm -f "$t"' EXIT
# (--strip-debug with a pass that does nothing: the new pass manager's spelling; -strip-debug: the one of an LLVM
#  that does not know it. opt's own exit status is asked, and that what it wrote is bitcode; then the file is hashed.
#  The file is in TMPDIR and is removed.)
# (with KEEP.bc - the kernel mode, whose opt is LLVM 7.0.1's and whose kernels are compiled from the TEXT of what is
#  kept - the file is written without the records of the order of each value's uses: no text of the IR holds them,
#  and LLVM 7.0.1's opt wrote one input as three different files in eight runs with them, and as one file in
#  sixteen runs without)
if [ -n "$keep" ]; then "$opt" -strip-debug -preserve-bc-uselistorder=false "$bc" -o "$t" 2> /dev/null || exit 1
else "$opt" --strip-debug -passes=no-op-module "$bc" -o "$t" 2> /dev/null || "$opt" -strip-debug "$bc" -o "$t" 2> /dev/null || exit 1; fi
[ "$(head -c 2 "$t" 2> /dev/null)" = BC ] || exit 1
h=$(sha256sum < "$t" | cut -d' ' -f1)
[ ${#h} = 64 ] || exit 1
[ -z "$keep" ] || cp "$t" "$keep" || exit 1
echo "$h"
