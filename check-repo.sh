#!/bin/sh
# check-repo.sh — run the stored-count checker over every shard of a
# Hugging Face model repo at one pinned revision, fetching only the
# header bytes of each shard (a few KB to a few hundred KB in total).
#
# Usage:
#   ./check-repo.sh owner/model REVISION [--expect-total N]
#
# REVISION must be exactly 40 hexadecimal characters. Branch names
# and short forms are refused, here and in the checker itself, so a
# count can never quietly follow a moving branch.
#
# Needs: curl, python3 (for the index read), and ./header-check built
# from src/main.rs (see README.md).
set -eu

REPO=${1:?usage: check-repo.sh owner/model REVISION [--expect-total N]}
REV=${2:?usage: check-repo.sh owner/model REVISION [--expect-total N]}
EXPECT=${4:-}

case "$REV" in
  *[!0-9a-f]*|"") echo "FAIL revision is not pinned (need exactly 40 hexadecimal characters): $REV" >&2; exit 1 ;;
esac
[ ${#REV} -eq 40 ] || { echo "FAIL revision is not pinned (need exactly 40 hexadecimal characters): $REV" >&2; exit 1; }

[ -x ./header-check ] || { echo "FAIL ./header-check not built — see README.md" >&2; exit 1; }

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

BASE="https://huggingface.co/$REPO/resolve/$REV"

# Shard list: from the index when the repo is sharded, else the
# single model.safetensors.
if curl -sfL "$BASE/model.safetensors.index.json" -o "$WORK/index.json"; then
  SHARDS=$(python3 - "$WORK/index.json" <<'PY'
import json, sys
idx = json.load(open(sys.argv[1]))
print("\n".join(sorted(set(idx["weight_map"].values()))))
PY
)
else
  SHARDS="model.safetensors"
fi

TOTAL=0
for SHARD in $SHARDS; do
  # Header length: first 8 bytes, little-endian.
  curl -sfL -r 0-7 "$BASE/$SHARD" -o "$WORK/len.bin"
  HLEN=$(python3 -c "import sys; print(int.from_bytes(open('$WORK/len.bin','rb').read(), 'little'))")
  curl -sfL -r "8-$((8 + HLEN - 1))" "$BASE/$SHARD" -o "$WORK/header.json"
  echo "== $SHARD (header $HLEN bytes)"
  ./header-check --revision "$REV" --header "$WORK/header.json" | tee "$WORK/out.txt"
  SUM=$(sed -n 's/^stored_total //p' "$WORK/out.txt")
  TOTAL=$((TOTAL + SUM))
done

echo "repo_stored_total $TOTAL"
if [ -n "$EXPECT" ]; then
  [ "$TOTAL" -eq "$EXPECT" ] || { echo "FAIL repo stored total $TOTAL does not match expected $EXPECT" >&2; exit 1; }
  echo "expect-total $EXPECT OK"
fi
echo PASS
