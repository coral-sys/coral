//! What a catalog looks up in a build. Not counted as trusted: a contract has what it takes of a
//! build by its builder (`coral_plan_contract_builders::build`).
use super::early::refuse;
use super::{same, Binary, BinaryScaled, SCALED, SCALED_FROM};

/// Which of the build's parameters is the one of this name. A name that the build does not have is
/// refused: in a `const` that is a compile error.
#[track_caller]
pub const fn place(b: &Binary, name: &str) -> usize {
    let mut i = 0;
    while i < b.params.len() {
        if same(b.params[i].name, name) {
            return i;
        }
        i += 1;
    }
    refuse("the binary has no parameter ", name)
}

/// `b`'s build constant `name`.
#[track_caller]
pub const fn constant(b: &Binary, name: &str) -> usize {
    let mut i = 0;
    while i < b.consts.len() {
        if same(b.consts[i].0, name) {
            return b.consts[i].1;
        }
        i += 1;
    }
    i = 0;
    while i < b.tune.len() {
        if same(b.tune[i].0, name) {
            return b.tune[i].1;
        }
        i += 1;
    }
    refuse("the binary has no whole, non-negative constant ", name)
}

/// The pair of codes and scales whose number is `place`.
pub(crate) fn scaled_at(place: u64) -> Option<&'static BinaryScaled> {
    SCALED.get(usize::try_from(place.checked_sub(SCALED_FROM)?).ok()?)
}
