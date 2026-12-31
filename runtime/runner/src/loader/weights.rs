//! **A weight's tensor among the checked files**: the one listed tensor of the weight's name in all
//! files, of the number format and the shape the model gives for it. Anything else is refused, with
//! the reason.
pub use fault::WeightTensorRefusal;

use coral_collections::same::same;
use super::names::NameIndex;

use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::names::place_is,
    coral_runtime_plugin::plugin::checkpoint::{file::CheckpointFile, nats},
};

/// Why a weight was refused, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data, so the module allows that and holds nothing else.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why no tensor was taken for a weight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeightTensorRefusal {
    /// No file lists a tensor of its name.
    Missing,
    /// Files `first` and `second` both hold a tensor of its name.
    Twice { first: usize, second: usize },
    /// Its tensor's number format is not the one the model gives.
    Format,
    /// Its tensor's shape is not the one the model gives (a transposed tensor included).
    Shape,
}

} // verus!
}

verus! {

/// `found` says where the files before file `g` have a tensor named `name`: there and nowhere else
/// in them, or nowhere.
// verus-lint: allow(bytes): a tensor's name is bytes of its file
#[verifier::opaque]
spec fn found_before<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    name: Seq<u8>,
    g: int,
    found: Option<(usize, usize)>,
) -> bool {
    &&& found matches Some((f, t)) ==> f < g && t < files[f as int].listing().len()
        && files[f as int].listing()[t as int].name == name
    &&& forall|h: int, i: int|
        0 <= h < g && 0 <= i < files[h].listing().len() && (#[trigger] files[h].listing()[i]).name
            == name ==> (found matches Some((f, t)) && f == h && t == i)
}

/// One file more: at most one of `before` and `at` names a tensor, and that is the place.
proof fn lemma_found_next<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    name: Seq<u8>,
    g: usize,
    before: Option<(usize, usize)>,
    at: Option<usize>,
)
    requires
        g < files.len(),
        found_before(files, name, g as int, before),
        place_is(files[g as int].listing(), name, at),
        before is None || at is None,
    ensures
        found_before(
            files,
            name,
            g + 1,
            match at {
                Some(t) => Some((g, t)),
                None => before,
            },
        ),
{
    reveal(found_before);
    reveal(place_is);
}

/// **The tensor `(file, index)` that holds the weight named `name`**: it is the only listed tensor
/// of that name in all files of `ix`, its number format (the file's own text) is `format`, and its
/// dimensions are `shape`.
pub fn find_tensor<F: CheckpointFormat>(
    ix: &NameIndex<F>,
    name: &[u8],
    format: &[u8],
    shape: &[u64],
) -> (r: Result<(usize, usize), WeightTensorRefusal>)
    ensures
        r matches Ok((f, t)) ==> {
            &&& f < ix.files().len()
            &&& t < ix.files()[f as int].listing().len()
            &&& ix.files()[f as int].listing()[t as int].name == name@
            &&& ix.files()[f as int].listing()[t as int].dtype == format@
            &&& ix.files()[f as int].listing()[t as int].shape == nats(shape@)
            &&& forall|g: int, i: int|
                0 <= g < ix.files().len() && 0 <= i < ix.files()[g].listing().len() && (
                #[trigger] ix.files()[g].listing()[i]).name == name@ ==> g == f && i == t
        },
{
    let files = ix.checked();
    let mut found: Option<(usize, usize)> = None;
    let mut g: usize = 0;
    assert(found_before(files@, name@, 0, found)) by {
        reveal(found_before);
    }
    while g < files.len()
        invariant
            g <= files@.len(),
            files@ == ix.files(),
            found_before(files@, name@, g as int, found),
        decreases files@.len() - g,
    {
        let at = ix.in_file(g, name);
        let before = found;
        if let Some(t) = at {
            if let Some((first, _)) = before {
                return Err(WeightTensorRefusal::Twice { first, second: g });
            }
            found = Some((g, t));
        }
        proof {
            lemma_found_next(files@, name@, g, before, at);
        }
        g += 1;
    }
    let Some((f, t)) = found else {
        return Err(WeightTensorRefusal::Missing);
    };
    proof {
        reveal(found_before);
    }
    let entry = files[f].entry(t);
    if !same(entry.dtype.as_slice(), format) {
        return Err(WeightTensorRefusal::Format);
    }
    if !same(entry.shape.as_slice(), shape) {
        return Err(WeightTensorRefusal::Shape);
    }
    Ok((f, t))
}

/// Two lists of numbers are equal: [`same`], for the crates above that may not name its crate.
pub fn same_words(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    same(a, b)
}

} // verus!
#[cfg(test)]
mod tests;
