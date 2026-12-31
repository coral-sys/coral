#!/usr/bin/env bash
# On the orchestration host: copy files to the lease node through a caller-given copy command, at most JOBS copies at
# once, and exit non-zero naming every copy that failed.
#   bash upload.sh --put 'CMD' --dest DIR [--jobs N] [--locks DIR] FILE...
# CMD is run as `CMD SRC DIR/<basename SRC>` (for example a wrapper that copies over ssh and checks the digest on the
# node); its exit code is the verdict. A copy that fails is reported, never retried.
# JOBS (default 4) caps the copies running at once, across every upload.sh that shares the slot locks in --locks
# (default TMPDIR/lease-kit-upload-locks): a parallel uploader whose node side keeps a small database fails with
# "database busy" when too many streams run at once, so the cap holds for concurrent callers too.
# Prints "UPLOAD OK <file>" per copy, then "UPLOAD OK n file(s)" (exit 0) or "UPLOAD FAIL <file> rc <rc>" per failed
# copy and "UPLOAD FAIL k of n" (exit 1).
set -u
PUT="" DEST="" JOBS=4 LOCKS=${TMPDIR:-/tmp}/lease-kit-upload-locks FILES=()
while [ $# -gt 0 ]; do
  case $1 in
    --put) PUT=$2; shift 2 ;;
    --dest) DEST=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    --locks) LOCKS=$2; shift 2 ;;
    --) shift; FILES+=("$@"); break ;;
    -*) echo "upload: unknown argument $1" >&2; exit 2 ;;
    *) FILES+=("$1"); shift ;;
  esac
done
[ -n "$PUT" ] && [ -n "$DEST" ] && [ ${#FILES[@]} -gt 0 ] ||
  { echo "usage: upload.sh --put 'CMD' --dest DIR [--jobs N] [--locks DIR] FILE..." >&2; exit 2; }
[[ $JOBS =~ ^[1-9][0-9]*$ ]] || { echo "upload: --jobs must be a positive integer (got '$JOBS')" >&2; exit 2; }
command -v flock > /dev/null || { echo "upload: no flock on PATH: cannot cap concurrent copies" >&2; exit 2; }
for f in "${FILES[@]}"; do [ -f "$f" ] || { echo "upload: $f is not a file" >&2; exit 2; }; done
mkdir -p "$LOCKS" || exit 2
W=$(mktemp -d "${TMPDIR:-/tmp}/upload.XXXXXX") || exit 2
trap 'rm -rf "$W"' EXIT

# one copy, holding slot i % JOBS for its whole run; the slot's lock waits (no copy is started twice)
put() { # put INDEX FILE
  local i=$1 f=$2 rc
  (
    flock 9 || exit 2
    # shellcheck disable=SC2086  # PUT is a command line
    $PUT "$f" "$DEST/$(basename "$f")" > "$W/$i.log" 2>&1
  ) 9>> "$LOCKS/slot$(($1 % JOBS))"
  rc=$?
  echo "$rc" > "$W/$i.rc"
}
pids=()
for i in "${!FILES[@]}"; do put "$i" "${FILES[$i]}" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
bad=0
for i in "${!FILES[@]}"; do
  rc=$(cat "$W/$i.rc" 2> /dev/null || echo missing)
  if [ "$rc" = 0 ]; then echo "UPLOAD OK ${FILES[$i]}"
  else bad=$((bad + 1)); echo "UPLOAD FAIL ${FILES[$i]} rc $rc: $(tail -n 1 "$W/$i.log" 2> /dev/null | cut -c1-200)"; fi
done
if [ $bad -gt 0 ]; then echo "UPLOAD FAIL $bad of ${#FILES[@]}"; exit 1; fi
echo "UPLOAD OK ${#FILES[@]} file(s) -> $DEST"
