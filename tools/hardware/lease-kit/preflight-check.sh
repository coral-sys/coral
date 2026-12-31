#!/usr/bin/env bash
# Fail-closed readiness check of a lease node. Run it after node-build.sh and before the first GPU job.
#   bash preflight-check.sh [--cpu] [--build DIR]... [--models NAME,...|none] [--dry-run CMD]
# Prints one "GAP <check>: <reason>" line per gap and exits 1 if there is any; prints "PREFLIGHT OK" and exits 0
# only when every check holds. Checks:
#   bin.<tool>     curl jq git ninja uv flock sha256sum tar python3 cargo rustc on PATH (+ nvidia-smi nvcc)
#   dir.<name>     LEASE_ROOT/{locks,models,runs,out,up} (locks: LEASE_LOCKS when set); locks.flock: a lock can be
#                  taken there
#   rust           rustc is the pins/toolchain channel
#   git            safe.directory trusts uploaded checkouts; every build's src checkout (if a git one) reads HEAD
#   kit.<file>     the helper scripts and the pins
#   pinned.<lib>   each pinned vendor library has its pins/libs.sha256 digest
#   build.<C12>.*  per build dir: C, bench/ and code/ intact against the stage manifest, every manifest of the target
#                  has its code object, or code/SERVED lists it as absent and not served (code), the server binary bin/coral-server-<C12> (server) with
#                  the record of its build (served), the bench finds its files (bench)
#   vllm.*         the venv's packages at vllm-requirements.txt versions and its ninja reachable on PATH (FlashInfer
#                  JIT is disabled without it and vLLM runs slower)
#   weights.<name> out/verified/<name>.ok matches the current pinned list (verify-weights.sh)
#   gpu.*          nvidia-smi lists GPUs and libcuda.so.1 is on the loader path (skipped with --cpu)
#   dry-run        CMD (run with BUILD set to the first build) exits 0: the hook for a CPU dry run at C
# Builds default to every LEASE_ROOT/coral/<40-hex> dir; LEASE_VENV overrides the venv path.
. "$(dirname "$0")/lease-lib.sh"
CPU=0 MODELS="" DRY="" BUILDS=()
while [ $# -gt 0 ]; do
  case $1 in
    --cpu) CPU=1; shift ;;
    --build) BUILDS+=("$2"); shift 2 ;;
    --models) MODELS=$2; shift 2 ;;
    --dry-run) DRY=$2; shift 2 ;;
    *) echo "preflight: unknown argument $1" >&2; exit 2 ;;
  esac
done
GAPS=0
gap() { echo "GAP $1: $2"; GAPS=$((GAPS + 1)); }
info() { echo "INFO $1: $2"; }

# -- binaries
tools=(curl jq git ninja uv flock sha256sum tar python3 cargo rustc)
[ $CPU = 1 ] || tools+=(nvidia-smi nvcc)
for t in "${tools[@]}"; do
  if [ "$t" = nvcc ] && ! have nvcc && [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]; then continue; fi
  have "$t" || gap "bin.$t" "$t not on PATH (bootstrap-node.sh tools|uv|rust)"
done

# -- dirs and locks
for d in models runs out up; do [ -d "$ROOT/$d" ] || gap "dir.$d" "$ROOT/$d missing (bootstrap-node.sh dirs)"; done
[ -d "$LOCKS" ] || gap dir.locks "$LOCKS missing (bootstrap-node.sh dirs, or LEASE_LOCKS=<an existing lock dir>)"
if [ -d "$LOCKS" ] && have flock; then
  ( exec 9>> "$LOCKS/.preflight" && flock -n 9 ) 2> /dev/null || gap locks.flock "cannot take a lock in $LOCKS: gpulock.sh would refuse"
  rm -f "$LOCKS/.preflight"
fi

# -- kit and pins
for f in lease-lib.sh gpulock.sh node-build.sh verify-weights.sh lease_kit.py vllm-requirements.txt; do
  [ -f "$KIT/$f" ] || gap "kit.$f" "$KIT/$f missing"
done
P=$(pins_dir 2> /dev/null) || { gap kit.pins "no pins in $KIT, no checkout around it and no build source under $ROOT/coral (use the stage-kit.sh kit tar)"; P=""; }

# -- rust
if [ -n "$P" ] && have rustc; then
  ch=$(cat "$P/toolchain")
  rustc --version 2> /dev/null | grep -q "^rustc $ch " || gap rust "rustc is '$(rustc --version 2>&1 | head -n 1)', pinned $ch"
fi

# -- git
if have git; then
  git config --global --get-all safe.directory 2> /dev/null | grep -qxF '*' ||
    gap git.safe "git safe.directory does not trust uploaded checkouts (bootstrap-node.sh tools)"
fi

# -- pinned libraries
if [ -n "$P" ]; then
  while read -r sha lib; do
    got=$(sha256sum < "$PINNED/$lib" 2> /dev/null | cut -c1-64)
    [ "$got" = "$sha" ] || gap "pinned.$lib" "$PINNED/$lib ${got:+has $got, }pinned $sha (bootstrap-node.sh pinned)"
  done < "$P/libs.sha256"
fi

# -- builds
if [ ${#BUILDS[@]} -eq 0 ]; then
  for d in "$ROOT"/coral/*/; do [[ $(basename "$d") =~ ^[0-9a-f]{40}$ ]] && BUILDS+=("${d%/}"); done
fi
[ ${#BUILDS[@]} -gt 0 ] || gap build "no build under $ROOT/coral/<C40> (node-build.sh; pass --build DIR for another layout)"
TARGET=$( [ -n "$P" ] && cat "$P/target" || echo cuda:sm_90)
for R in "${BUILDS[@]}"; do
  b=build.$(basename "$R" | cut -c1-12)
  [ -d "$R" ] || { gap "$b" "$R missing"; continue; }
  [ -f "$R/C" ] || gap "$b.C" "$R/C missing"
  if [ -f "$R/STAGE.sha256" ]; then
    bad=$(cd "$R" && grep -E '  \./(bench|code)/' STAGE.sha256 | sha256sum -c --quiet 2>&1 | grep -E 'FAILED|No such' | head -n 5 | tr '\n' ' ')
    [ -z "$bad" ] || gap "$b.stage" "files differ from the stage manifest: $bad"
  else gap "$b.stage" "$R/STAGE.sha256 missing (not laid out by node-build.sh)"; fi
  if [ -d "$R/src/coral" ]; then
    miss=$("$PY" -I "$KIT/lease_kit.py" code-check "$R/src/coral" "$R/code" --target "$TARGET" 2>&1) ||
      gap "$b.code" "$(echo "$miss" | wc -l) manifest(s) with no object in $R/code: $(echo "$miss" | head -n 3 | tr '\n' ' ')"
    [ -f "$R/code/SERVED" ] && info "$b.code" "$(grep -c '^absent ' "$R/code/SERVED") manifest(s) that no served plan names have no object (listed in $R/code/SERVED)"
    if [ -d "$R/src/.git" ]; then git -C "$R/src" rev-parse HEAD > /dev/null 2>&1 || gap "$b.git" "git refuses $R/src"; fi
  else gap "$b.src" "$R/src/coral missing"; fi
  bc=$(cat "$R/C" 2> /dev/null || basename "$R")   # the build's commit (its dir may be named another way)
  srv=$R/bin/coral-server-${bc:0:12}
  if [ -x "$srv" ]; then
    # A tree without the wrapper has a guard that asks for no record.
    [ -f "$R/src/coral/tools/served_rustc.sh" ] || gap "$b.served" "$R/src/coral has no tools/served_rustc.sh: nothing kept planted controls out of $srv"
    err=$(bash "$R/src/coral/tools/served_build_guard.sh" binary "$srv" "$bc" 2>&1) || gap "$b.served" "$(echo "$err" | head -n 1)"
  else gap "$b.server" "$srv missing (node-build.sh builds it; --no-cargo leaves it, with its .served record, to be placed)"; fi
  if [ -f "$R/bench/bench_openai.py" ]; then
    err=$("$PY" -I "$R/bench/bench_openai.py" preflight 2>&1) || gap "$b.bench" "$(echo "$err" | tail -n 1)"
  else gap "$b.bench" "$R/bench/bench_openai.py missing (stage the whole tests/hardware/bench dir)"; fi
done

# -- vLLM venv
if [ -x "$VENV/bin/python" ]; then
  for pkg in vllm torch flashinfer_python triton ninja; do
    want=$(grep -iE "^${pkg}==" "$KIT/vllm-requirements.txt" | cut -d= -f3)
    [ -n "$want" ] || { gap "vllm.$pkg" "$pkg not in vllm-requirements.txt"; continue; }
    ls -d "$VENV"/lib/python3*/site-packages/"$pkg-$want".dist-info > /dev/null 2>&1 ||
      ls -d "$VENV"/lib/python3*/site-packages/"$pkg-$want"+*.dist-info > /dev/null 2>&1 ||
      gap "vllm.$pkg" "$pkg $want not installed in $VENV (bootstrap-node.sh venv)"
  done
  [ -x "$VENV/bin/ninja" ] || gap vllm.ninja "$VENV/bin/ninja missing: FlashInfer JIT would be disabled"
else gap vllm.venv "$VENV/bin/python missing (bootstrap-node.sh venv)"; fi

# -- weights
if [ -n "$P" ] && [ "$MODELS" != none ]; then
  if [ -n "$MODELS" ]; then names=${MODELS//,/ }; else names=$(awk '{print $1}' "$P/models.tsv"); fi
  for n in $names; do
    [ -f "$P/models/$n.sha256" ] || { gap "weights.$n" "$n is not a pinned model"; continue; }
    want=$(sha256sum < "$P/models/$n.sha256" | cut -c1-64)
    [ "$(cat "$ROOT/out/verified/$n.ok" 2> /dev/null)" = "$want" ] || gap "weights.$n" "not verified against the pinned list (verify-weights.sh $n)"
  done
fi

# -- GPU
if [ $CPU = 0 ]; then
  have nvidia-smi && { nvidia-smi -L > /dev/null 2>&1 || gap gpu.smi "nvidia-smi -L fails"; }
  ldconfig -p 2> /dev/null | grep -q 'libcuda\.so\.1 ' || gap gpu.libcuda "libcuda.so.1 not on the loader path (bootstrap-node.sh ldconfig)"
fi

# -- CPU dry run at C
if [ -n "$DRY" ]; then
  out=$(BUILD=${BUILDS[0]:-} CUDA_VISIBLE_DEVICES= bash -c "$DRY" 2>&1) || gap dry-run "'$DRY' failed: $(echo "$out" | tail -n 1)"
fi

if [ $GAPS -gt 0 ]; then echo "PREFLIGHT FAIL: $GAPS gap(s)"; exit 1; fi
echo "PREFLIGHT OK ($ROOT, ${#BUILDS[@]} build(s)$([ $CPU = 1 ] && echo ', CPU checks only'))"
