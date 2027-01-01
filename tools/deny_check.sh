#!/usr/bin/env bash
# Advisory supply-chain report: cargo-deny over the coral workspace with coral/deny.toml (licenses against its
# allow-list, crates at more than one version, banned crates, crate sources, RustSec advisories). It prints the
# findings and always exits 0: nothing fails on them. Without cargo-deny installed it says so and exits 0.
# Run by coral-main-quick (lint-manual's shortest shard) on every push to main.
#
# Usage: coral/tools/deny_check.sh
set -uo pipefail
ws=$(cd "$(dirname "$0")/.." && pwd)
if ! cargo deny --version > /dev/null 2>&1; then
  echo "deny_check: cargo-deny is not installed here (cargo install --locked cargo-deny); skipped, nothing checked"
  exit 0
fi
# cargo-deny reads deny.toml from the workspace root, beside the manifest.
cargo deny --manifest-path "$ws/Cargo.toml" check advisories bans licenses sources
rc=$?
echo "deny_check: cargo deny exited $rc; advisory, this step fails nothing yet"
exit 0
