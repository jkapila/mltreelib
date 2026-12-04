# Part G workspace test crash: corrupted executable

## Observation

On `feat/part-g-conformance` at `3634d7b`, the focused workspace command failed with SIGSEGV:

```sh
cargo test --workspace --test hellinger_maxstat_sporf
```

The failing executable was `target/debug/deps/hellinger_maxstat_sporf-70725600732eb26c`.
Its ELF `.text` section started at file offset `0x2a1540`, with size `0x15c3a27`.
File offsets `0x430000..0x44f000` contained 126,976 consecutive zero bytes inside that executable section.
The damaged region covered tree growth and split functions, including `Grower::make_leaf` and `sporf_split`.
The core-only executable did not contain the corresponding zero region in executable code.

## Recovery and conclusion

We preserved the failing bytes outside the worktree and removed only the generated failing executable.
Running the same focused command relinked it and passed all four tests.
The replacement executable did not contain the original all-zero region.
No source changes, test exclusions, feature changes, or stack-size changes were necessary.

This evidence identifies a corrupted build artifact, not a Part G source or feature-unification defect.
The process that corrupted the artifact remains unknown.
Do not change shared model code to compensate for damaged executable bytes.
GDB was unavailable, so no debugger backtrace was obtained.

## Evidence sources

- Local failing executable and ELF section metadata, inspected on 2026-12-04.
- Core-only executable `target/debug/deps/hellinger_maxstat_sporf-5a049fdbc4c8e49c`.
- Focused command before recovery: exit 101, signal 11, no test result line.
- Identical command after relinking: exit 0, four passed, zero failed, zero ignored.
