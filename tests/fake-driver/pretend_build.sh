# pretend_build.sh, read by run.sh and ../ffi-fakes/served_guard_check.sh: how cargo builds with the fake-driver cfg.
#   "${pretend_cargo[@]}" SUBCOMMAND "${pretend[@]}" ARGS..
# The cfg goes to the crates alone whose Rust text names it, found here: given to every crate (RUSTFLAGS) it would compile every crate a second time, several times as many as name it.
# So the build stands on what the caller's own builds in the target directory have compiled, and none of those is compiled again after it: cargo keeps the
# objects of both apart. What it makes for itself, and the finished programs, are in <target>/fake-driver.
# cargo takes flags by crate as an unstable option only. Its own variable for tests lets it, and it alone: rustc stays the stable one. (RUSTC_BOOTSTRAP is read by build
# scripts, so many crates of the caller's would be compiled again after it.) Without the option cargo ends red. A served build refuses the cfg, the option's variable and the
# server's feature for tests, whatever set them (tools/served_rustc.sh).
# No debug information, unless the caller says otherwise: the check's lane, the prepared builds and main's jobs build so, and with another setting nothing of theirs is found.
# lint_library.sh is a wrapper of every crate's rustc: one of the workspace's alone would keep our crates apart from the caller's.
# Needs $ws and $cfg, the name of the cfg. $cfg_too: a second one, for the programs that a run by hand builds with both (served_by_hand.py). The dependency's feature is named here, for cargo reads a `[target.'cfg(..)']` table of a manifest by RUSTFLAGS alone.
pretend_target=${CARGO_TARGET_DIR:-$ws/target}
pretend_cargo=(env __CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS=nightly CARGO_BUILD_BUILD_DIR="$pretend_target" CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}" RUSTC_WRAPPER="$ws/tests/fake-driver/lint_library.sh" cargo)
pretend=(-Zprofile-rustflags --manifest-path "$ws/Cargo.toml" --target-dir "$pretend_target/fake-driver")
# Every top folder of the workspace but the build's own. A list kept by hand would forget the folder that a crate moves to, and that crate would be built without the cfg.
pretend_tops=()
for d in "$ws"/*/; do
  case ${d%/} in "$ws/target" | "$pretend_target") ;; *) pretend_tops+=("${d%/}") ;; esac
done
pretend_crates() {  # [NAMES]: of the crates that name one of these cfgs, `a\|b`; the fake driver's without a word
  local d
  grep -rlw "${1:-$cfg}" --include='*.rs' "${pretend_tops[@]}" 2> /dev/null | sed 's|/[^/]*$||' | LC_ALL=C sort -u | while IFS= read -r d; do
    while [ "$d" != "$ws" ] && [ ! -f "$d/Cargo.toml" ]; do d=${d%/*}; done
    [ "$d" = "$ws" ] || sed -n 's/^name = "\(.*\)"$/\1/p' "$d/Cargo.toml" | head -n 1
  done | LC_ALL=C sort -u
}
for c in $(pretend_crates "$cfg${cfg_too:+\|$cfg_too}"); do
  for p in dev test; do pretend+=(--config "profile.$p.package.$c.rustflags=[\"--cfg\",\"$cfg\"${cfg_too:+,\"--cfg\",\"$cfg_too\"}]"); done
done
unset c d p
# For the programs of coral-fake-driver: the server's flag that starts it for tests, and the feature without which cargo runs none of those that are empty without the cfg.
pretend_own=(--features coral-fake-driver/only-by-run-sh)
pretend_server=(--features coral-server-command/unverified-test-build "${pretend_own[@]}")
