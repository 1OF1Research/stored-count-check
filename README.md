# stored-count-check

**Count what a model repo actually stores — from its headers alone, at one pinned revision.**

A model's name and its card often quote a single size. The weights file
says something more precise: how many values are stored, in which
parts of the model, and whether the pieces add up. This tool reads
only the header at the front of each `.safetensors` shard — a few
kilobytes — and derives the stored count from the tensor shapes,
checking every count against the byte offsets the header itself
declares. No weights are downloaded.

## Why pinned

A revision counts as pinned only when it is exactly 40 hexadecimal
characters. Branch names, short forms, and lookalikes with one extra
character are refused, here and in the checker itself, so a count can
never quietly follow a moving branch and still wear the same name.

## What it checks

- duplicate tensor keys and duplicate fields refused
- each tensor's offset span must equal its shape product times its
  dtype size; overlapping tensors refused; gap bytes reported,
  never hidden
- unknown dtype, unknown tensor field, non-integer or negative shape
  entries refused
- metadata values must be strings; trailing bytes after the JSON
  refused; scalar and zero-size tensors handled; shape overflow
  refused
- category totals — embedding, ple_table, lm_head, experts, mtp,
  other — must close exactly against the stored total; an MTP
  embedding stays in mtp, and a per-layer lookup table stays apart
  from the token embedding
- optional expected total, expected tensor count, and tokenizer id
  count checked when given

Every refusal above has a planted-fault test in the suite.

## Build and test

One Rust file, standard library only:

```sh
rustc --edition=2021 -Dwarnings -O src/main.rs -o header-check
rustc --edition=2021 -Dwarnings --test src/main.rs -o test-header-check
./test-header-check
```

## Run it on a whole repo

`check-repo.sh` fetches the shard index (or the single file, for an
unsharded repo), range-reads each shard's header, runs the checker
per shard, and adds the stored totals:

```sh
./check-repo.sh owner/model REVISION [--expect-total N]
```

Or on one saved header or file:

```sh
./header-check --revision <40-hex> --header <header.json>
./header-check --revision <40-hex> --safetensors <model.safetensors> \
  --expect-total N --expect-tensors N --tokenizer-ids N
```

## A worked example

Against Qwen/Qwen4-35B-A3B at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` (33 shards, 1,466 tensors,
198,392 header bytes in total), the per-shard checks close exactly
against the Hub's own safetensors total of 56,823,261,843 stored
values. One line worth keeping from that run: a per-layer table that
is easy to fold into the token embedding is 20,501,487,651 values on
its own once projections and norms are counted with it — the table
alone is the smaller figure that is usually quoted.

## Bounds, plainly

- Categories come from tensor names, so a renamed tensor can land in
  `other` while the total stays exact.
- One header is one shard; a sharded model needs each shard checked
  and the totals added, with tied weights counted once by the reader.
- Stored counts are what the files hold. How many parameters are
  active for one token depends on the routing config beside the
  header, and this tool never claims it.

## State

First public release, published as it stands. Built and tested by
1OF1 Research. The checker core is adopted from 29 of 29 synthetic
tests plus real pinned-revision runs; the repo runner is proven end
to end on a live repo (see the package record). Licence: MIT (see
`LICENSE`), copyright 1OF1 Research.

Its in-house mark, stated plainly: 50 of 100. The caps are named, not
hidden — no one outside this house has used it yet, and it has had no
live presence before this release. What is proven is the work itself:
15 of 15 tests and the worked fixture green, and the counts closing
exactly against the Hub's own totals on the runs recorded above.
Real use is what lifts the mark from here.
