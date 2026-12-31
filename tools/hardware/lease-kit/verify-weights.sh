#!/usr/bin/env bash
# Check checkpoints in LEASE_ROOT/models against pins/models/<name>.sha256, every file, in parallel. On success writes
# LEASE_ROOT/out/verified/<name>.ok holding the sha256 of the list it checked (preflight-check.sh compares it, so a
# stamp from an older list does not count); on failure writes <name>.bad with the failing lines and exits 1.
#   bash verify-weights.sh [name...]     (default: every model in pins/models.tsv)
. "$(dirname "$0")/lease-lib.sh"
P=$(pins_dir) || exit 2
V=$ROOT/out/verified; mkdir -p "$V"
names=("$@"); [ ${#names[@]} -gt 0 ] || mapfile -t names < <(awk '{print $1}' "$P/models.tsv")
rc=0
for n in "${names[@]}"; do
  s=$P/models/$n.sha256
  [ -f "$s" ] || { echo "verify-weights: $n has no pinned list"; rc=1; continue; }
  if [ ! -d "$ROOT/models/$n" ]; then echo "MISSING $ROOT/models/$n" > "$V/$n.bad"; rm -f "$V/$n.ok"; echo "verify-weights: $n missing"; rc=1; continue; fi
  out=$(cd "$ROOT/models/$n" && xargs -P 32 -I{} sh -c 'echo "{}" | sha256sum -c --quiet 2>&1' < "$s")
  if [ -z "$out" ]; then sha256sum < "$s" | cut -c1-64 > "$V/$n.ok"; rm -f "$V/$n.bad"; echo "verify-weights: $n OK ($(wc -l < "$s") files)"
  else printf '%s\n' "$out" > "$V/$n.bad"; rm -f "$V/$n.ok"; echo "verify-weights: $n FAILED: $(head -n 3 "$V/$n.bad" | tr '\n' ' ')"; rc=1; fi
done
exit $rc
