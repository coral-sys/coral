//! Which kernels the notes of a module may name.
use super::stranger;
use crate::calls::PinnedCall;
use crate::checked::{note::LoweringNote, rounded_experts::TiledNote};
use crate::emit::experts::tiled::tests::stand_in;
use crate::emit::experts::tiles::TileSizes;
use crate::ir::Val;

/// A note of V4's experts by `call`; its values are no matter here.
fn noted(call: PinnedCall) -> LoweringNote {
    let v = Val(0);
    LoweringNote::Tiled(TiledNote {
        words: vec![0; 15],
        call,
        sizes: TileSizes {
            rows: 32,
            chosen: 6,
            first: 0,
            count: 32,
            tile: 64,
            moved: 0,
        },
        x: v,
        rounded: v,
        ids: v,
        near: v,
        shares: v,
        weighed: v,
        order: v,
        expert: v,
        begin: v,
        size: v,
        share: v,
        gate_up: v,
        gate_up_scales: v,
        down: v,
        down_scales: v,
        inside: v,
        weight: v,
        product: v,
        value: v,
    })
}

/// **A note of V4's experts names a kernel that the module calls**: one with another digest, or for
/// arrays of another length, is a stranger, and so is any where the module calls none.
#[test]
fn the_experts_note_names_the_modules_own_kernel() {
    let own = stand_in(4);
    let mut other = own.clone();
    other.sha256[31] ^= 1;
    let calls = [own.clone()];
    assert_eq!(stranger(&[noted(own.clone())], &calls), None);
    assert_eq!(
        stranger(&[noted(own.clone()), noted(other)], &calls),
        Some(1)
    );
    assert_eq!(stranger(&[noted(stand_in(12))], &calls), Some(0));
    assert_eq!(stranger(&[noted(own)], &[]), Some(0));
}
