#![allow(clippy::expect_used, reason = "test helpers fail the test loudly")]
//! What makes no declaration.
use crate::declared::codecs_of;
use crate::binary::BinaryFormat;

/// Two formats of the contract's own with one number: a view that names it names either.
#[test]
fn formats_that_are_mixed_up_make_no_declaration() {
    let format = |name, word| BinaryFormat::new(name, 16, None, Some(name), Some(word));
    let known = codecs_of(&[format("acme/a", 7), format("acme/b", 8)]).expect("two formats");
    // Each number once: of the list, of the codes with a scale, and these two.
    let numbers: std::collections::BTreeSet<u64> = known.iter().map(|k| k.0).collect();
    assert_eq!(numbers.len(), known.len());
    let ids: Vec<_> = known.iter().map(|k| k.1 .0).collect();
    assert!(["coral/bf16", "coral/fp8-e4m3-blk", "acme/a", "acme/b"]
        .iter()
        .all(|id| ids.contains(id)));
    assert!(codecs_of(&[format("acme/a", 7), format("acme/b", 7)]).is_err());
}
