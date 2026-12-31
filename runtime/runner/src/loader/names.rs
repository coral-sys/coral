//! **The index of tensor names.** A weight is looked up by its tensor's name, and the name must
//! stand once in all files. The index checks once that each file lists its tensors in rising byte
//! order of their names, so each lookup is a binary search in each file. It borrows the files and
//! keeps nothing else.
//!
//! No format promises that order, so a file that lists its tensors otherwise is refused.
use coral_collections::same::same;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::name_order::check_bytes_before;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::{
    name_order::{
        bytes_before, lemma_before_irrefl, lemma_before_trans, lemma_sorted, names_increase,
    },
    GhostTensorEntry,
};

verus! {

/// Each file lists its tensors in rising order of their names.
#[verifier::opaque]
pub(super) closed spec fn files_rise<F: CheckpointFormat>(files: Seq<CheckpointFile<F>>) -> bool {
    forall|f: int| 0 <= f < files.len() ==> names_increase((#[trigger] files[f]).listing())
}

/// `at` says where `list` has a tensor named `name`: there and nowhere else, or nowhere.
// verus-lint: allow(bytes): a tensor's name is bytes of its file
#[verifier::opaque]
pub(super) open spec fn place_is(
    list: Seq<GhostTensorEntry>,
    name: Seq<u8>,
    at: Option<usize>,
) -> bool {
    match at {
        Some(t) => t < list.len() && list[t as int].name == name && forall|i: int|
            0 <= i < list.len() && (#[trigger] list[i]).name == name ==> i == t,
        None => forall|i: int| 0 <= i < list.len() ==> (#[trigger] list[i]).name != name,
    }
}

/// **Checked files, each with its names in rising order.** Only [`NameIndex::build`] makes one.
pub struct NameIndex<'f, F: CheckpointFormat> {
    files: &'f [CheckpointFile<F>],
}

impl<'f, F: CheckpointFormat> NameIndex<'f, F> {
    /// The files.
    pub closed spec fn files(&self) -> Seq<CheckpointFile<F>> {
        self.files@
    }

    /// Every file's names rise.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        files_rise(self.files@)
    }

    /// Every file's names rise, for who asks the same files again.
    pub(super) fn rise_facts(&self)
        ensures
            files_rise(self.files()),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// The index of files whose names were found to rise before.
    pub(super) fn of_rising(files: &'f [CheckpointFile<F>]) -> (r: Self)
        requires
            files_rise(files@),
        ensures
            r.files() == files@,
    {
        NameIndex { files }
    }

    /// The index of `files`, or the first file whose names do not rise.
    pub fn build(files: &'f [CheckpointFile<F>]) -> (r: Result<Self, usize>)
        ensures
            match r {
                Ok(ix) => ix.files() == files@,
                Err(f) => f < files@.len() && !names_increase(files@[f as int].listing()),
            },
    {
        let mut f: usize = 0;
        while f < files.len()
            invariant
                f <= files@.len(),
                forall|g: int| 0 <= g < f ==> names_increase((#[trigger] files@[g]).listing()),
            decreases files@.len() - f,
        {
            if !rises(&files[f]) {
                return Err(f);
            }
            f += 1;
        }
        proof {
            reveal(files_rise);
        }
        Ok(NameIndex { files })
    }

    /// The files, as they were given.
    pub fn checked(&self) -> (r: &'f [CheckpointFile<F>])
        ensures
            r@ == self.files(),
    {
        self.files
    }

    /// Where file `f` has a tensor named `name`.
    pub(super) fn in_file(&self, f: usize, name: &[u8]) -> (at: Option<usize>)
        requires
            f < self.files().len(),
        ensures
            place_is(self.files()[f as int].listing(), name@, at),
    {
        proof {
            use_type_invariant(self);
            reveal(files_rise);
        }
        place_in(&self.files[f], name)
    }
}

/// The file's names rise.
fn rises<F: CheckpointFormat>(file: &CheckpointFile<F>) -> (r: bool)
    ensures
        r == names_increase(file.listing()),
{
    let n = file.count();
    let mut i: usize = 1;
    proof {
        reveal(names_increase);
    }
    while i < n
        invariant
            1 <= i,
            n == file.listing().len(),
            forall|k: int|
                0 <= k && k + 1 < i && k + 1 < n ==> #[trigger] bytes_before(
                    file.listing()[k].name,
                    file.listing()[k + 1].name,
                ),
        decreases n - i,
    {
        if !check_bytes_before(file.entry(i - 1).name.as_slice(), file.entry(i).name.as_slice()) {
            proof {
                reveal(names_increase);
                let k = i - 1;
                assert(!bytes_before(file.listing()[k].name, file.listing()[k + 1].name));
            }
            return false;
        }
        i += 1;
    }
    true
}

/// Where a file whose names rise has a tensor named `name`: a binary search for the first name that
/// does not sort before it.
fn place_in<F: CheckpointFormat>(file: &CheckpointFile<F>, name: &[u8]) -> (at: Option<usize>)
    requires
        names_increase(file.listing()),
    ensures
        place_is(file.listing(), name@, at),
{
    let n = file.count();
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi
        invariant
            lo <= hi <= n,
            n == file.listing().len(),
            names_increase(file.listing()),
            forall|i: int| 0 <= i < lo ==> bytes_before((#[trigger] file.listing()[i]).name, name@),
            forall|i: int|
                hi <= i < n ==> !bytes_before((#[trigger] file.listing()[i]).name, name@),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if check_bytes_before(file.entry(mid).name.as_slice(), name) {
            proof {
                lemma_up_to(file.listing(), name@, mid as int);
            }
            lo = mid + 1;
        } else {
            proof {
                lemma_from(file.listing(), name@, mid as int);
            }
            hi = mid;
        }
    }
    let at = if lo < n && same(file.entry(lo).name.as_slice(), name) {
        Some(lo)
    } else {
        None
    };
    proof {
        lemma_place(file.listing(), name@, lo as int, at);
    }
    at
}

/// If tensor `m` sorts before `name`, so does every one up to it.
proof fn lemma_up_to(list: Seq<GhostTensorEntry>, name: Seq<u8>, m: int)
    requires
        names_increase(list),
        0 <= m < list.len(),
        bytes_before(list[m].name, name),
    ensures
        forall|i: int| 0 <= i <= m ==> bytes_before((#[trigger] list[i]).name, name),
{
    assert forall|i: int| 0 <= i <= m implies bytes_before((#[trigger] list[i]).name, name) by {
        if i < m {
            lemma_sorted(list, i, m);
            lemma_before_trans(list[i].name, list[m].name, name);
        }
    }
}

/// If tensor `m` does not sort before `name`, neither does any one from it on.
proof fn lemma_from(list: Seq<GhostTensorEntry>, name: Seq<u8>, m: int)
    requires
        names_increase(list),
        0 <= m < list.len(),
        !bytes_before(list[m].name, name),
    ensures
        forall|i: int| m <= i < list.len() ==> !bytes_before((#[trigger] list[i]).name, name),
{
    assert forall|i: int| m <= i < list.len() implies !bytes_before(
        (#[trigger] list[i]).name,
        name,
    ) by {
        if m < i && bytes_before(list[i].name, name) {
            lemma_sorted(list, m, i);
            lemma_before_trans(list[m].name, list[i].name, name);
        }
    }
}

/// Only the first tensor that does not sort before `name` can have it as its name.
proof fn lemma_place(list: Seq<GhostTensorEntry>, name: Seq<u8>, lo: int, at: Option<usize>)
    requires
        names_increase(list),
        0 <= lo <= list.len(),
        forall|i: int| 0 <= i < lo ==> bytes_before((#[trigger] list[i]).name, name),
        forall|i: int| lo <= i < list.len() ==> !bytes_before((#[trigger] list[i]).name, name),
        match at {
            Some(t) => t == lo && lo < list.len() && list[lo].name == name,
            None => lo < list.len() ==> list[lo].name != name,
        },
    ensures
        place_is(list, name, at),
{
    reveal(place_is);
    lemma_before_irrefl(name);
    assert forall|i: int| 0 <= i < list.len() && (#[trigger] list[i]).name == name implies i
        == lo by {
        if lo < i {
            lemma_sorted(list, lo, i);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
