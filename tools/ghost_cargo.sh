#!/bin/bash
# The `cargo` of bar.sh's look by Verus at planted faults (ghost_ask), first on its PATH under that name. verus-mutants plants a fault in a copy of the sources, which has a path of its own, so Verus's cargo builds every crate there anew:
# minutes, for what the check's Verus step has just built beside it. Here a crate is taken from that step's folder when the copy has the same sources of it, and only what holds a fault, and what stands on that, is built.
#   GHOST_CARGO  the real cargo                GHOST_FROM  the build folder of the check's Verus step
#   GHOST_WS     the check's own workspace     GHOST_TO    the build folder of this look
# Cargo runs this file as its compiler wrapper too: then GHOST_DRIVER is Verus's own wrapper.
if [ -z "${GHOST_DRIVER:-}" ]; then
  if [ "${1:-}" = verus ]; then CARGO=$0 exec cargo-verus "$@"; fi  # `cargo verus` would name the real cargo to it
  if [ -n "${RUSTC_WRAPPER:-}" ]; then export GHOST_DRIVER=$RUSTC_WRAPPER RUSTC_WRAPPER=$0; fi
  exec "$GHOST_CARGO" "$@"
fi
export RUSTC_WRAPPER=$GHOST_DRIVER
out="" name="" extra="" externs=() before=""
for x in "$@"; do
  case "$before" in
    --out-dir) out=$x ;;
    --crate-name) name=$x ;;
    --extern) [[ "$x" != *=* ]] || externs+=("${x#*=}") ;;
    -C) [[ "$x" != extra-filename=* ]] || extra=${x#extra-filename=} ;;
  esac
  before=$x
done
[ -n "$out" ] && [ -n "$extra" ] && [[ "$out" == "$GHOST_TO"/* ]] || exec "$GHOST_DRIVER" "$@"
stem=$name$extra from=$GHOST_FROM${out#"$GHOST_TO"} built=$GHOST_TO/built-here
# same: the step's outputs of this crate are there, no source of it and no crate below it is newer than they are, the copy has the same sources, and no crate below it was built here.
same() {
  local f e made
  [ -f "$from/$stem.d" ] || return 1
  made=$(find "$from" -maxdepth 1 \( -name "lib$stem.*" -o -name "$stem" \) -print -quit)
  [ -n "$made" ] || return 1
  while read -r f; do
    [ -f "$f" ] || return 1
    [[ "$f" != /* ]] || continue
    ! [ "$GHOST_WS/$f" -nt "$made" ] && cmp -s "$GHOST_WS/$f" "$f" || return 1
  done < <(sed -n 's/:$//p' "$from/$stem.d")
  for e in ${externs[@]+"${externs[@]}"}; do
    [[ "$e" == "$GHOST_TO"/* ]] || continue
    ! [ -e "$built/$(basename "${e%.*}")" ] && ! [ "$GHOST_FROM${e#"$GHOST_TO"}" -nt "$made" ] || return 1
  done
}
# to_prove: cargo was asked for this very crate and Verus is to prove it (cargo-verus gives a crate that it only builds --no-verify). Such a crate is built here always: what stands ready was never proved.
to_prove() {
  local own
  [ -n "${CARGO_PRIMARY_PACKAGE:-}" ] || return 1
  own=$(env | grep -E "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME:-}-[0-9]" | head -n 1)
  [[ "${own#*=}" != *--no-verify* ]]
}
mkdir -p "$built"
if ! to_prove && same && cp -p --reflink=auto $(find "$from" -maxdepth 1 \( -name "lib$stem.*" -o -name "$stem" -o -name "$stem.d" \)) "$out/"; then
  rm -f "$built/lib$stem"
  echo "$name taken" >> "$GHOST_TO/taken.log"
  exit 0
fi
: > "$built/lib$stem"
echo "$name built" >> "$GHOST_TO/taken.log"
exec "$GHOST_DRIVER" "$@"
