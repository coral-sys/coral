//! **Flags that a kernel's numbers rest on stand in its build line**, which its manifest records
//! and a rebuild by `tools/kbuild/gfx90a_rebuild.py` compares. No contract says a flag, so a build
//! without one would show only as another object.

const AMD: &str = include_str!("../kernels/gfx90a/manifests/ck_paged_bf16_h128_p16_m128.manifest");

/// Whether the compiler line of `manifest` has `flag`, as a word of its own.
fn has(manifest: &str, flag: &str) -> bool {
    let line = manifest
        .lines()
        .find_map(|l| l.strip_prefix("provenance compiler "));
    line.is_some_and(|l| l.split_whitespace().any(|w| w == flag))
}

/// AMD's paged attention multiplies its running sum at each block of keys by
/// `exp2(scale * old - scale * new)` of the largest score. Where that did not change the factor has
/// to be 1. A compiler that joins a multiplication and the subtraction leaves the rounding error of
/// the other product, and with large scores a text of 131,056 tokens is then off by a tenth.
#[test]
fn amds_attention_is_built_without_joined_operations() {
    assert!(has(AMD, "-ffp-contract=off"));
    // The controls: the line without it, and with the compiler's own rule.
    assert!(!has(
        &AMD.replace(" -ffp-contract=off", ""),
        "-ffp-contract=off"
    ));
    assert!(!has(
        &AMD.replace("-ffp-contract=off", "-ffp-contract=fast"),
        "-ffp-contract=off"
    ));
}
