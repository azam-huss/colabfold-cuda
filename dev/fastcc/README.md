# fastcc: an object cache for `build.sh`

```
source dev/fastcc/setup.sh ~/fastcc-objects        # puts a caching nvcc first on PATH, in this shell
bash build.sh af3 --archs=90a                      # as usual; "fastcc reused/compiled <unit>" goes to the build log
```

Each `.cu` unit is kept by content: the compiler, its arguments and the text of every file the unit can include. So

- a copied tree or another worktree reuses everything that is the same,
- only project `--define=LF_NAME=VALUE` switches absent from the unit and its headers can be skipped. Token pasting disables that shortcut. All other defines and every `-U` stay in the key,
- several machines can share one folder.

`setup.sh <folder> 90` (or 80, 89, 100, 120) also builds as on that card, on a machine without one; leave out `--archs` then.
`FASTCC_FRESH=1` compiles again and replaces what was kept. The final link always runs.

With `CPATH`, `CPLUS_INCLUDE_PATH` or `C_INCLUDE_PATH` set (even to an empty string), `nvcc` runs directly because the cache cannot track those headers.

`python3 dev/fastcc/kernels.py <program A> <program B>` compares kernel code and constants per GPU target, allowing kernels to move between compilation units.
For builds with the same partition, add `--by-cubin` before the two paths to check which sections occur together, ignoring image and section order.

Another cache, stricter and stage by stage, is in `dev/fastbuild`.
