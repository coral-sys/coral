//! **The one sentence that is believed of a compiled file** (`file_holds_lines`): each run of it
//! gave arrays that hold what the lines of its text say, as far as that speaks of integers. The
//! compiler, the vendor's library and the chips have to keep it.
//!
//! **That the file then keeps the meaning of our module is proved, and nobody believes it**
//! (`file_keeps_meaning`; `theorem_file_keeps_meaning`, `proofs/text/file_lines.rs`): a step of the
//! module may stand for several lines, and the module says nothing that they do not. It is so for a
//! finished module whose lines these are, in the reading that has of a pinned kernel only what it
//! gives whatever the numbers are that nobody knows. The theorems of
//! `coral-backend-compiled-texts` about one program take `file_keeps_meaning` as a premise: from it
//! and from `meets_unit` ([`crate::meaning::unit`]) follows the backend's statement about a
//! declared program (`program_right` of the crate of the compiled backend). Of a session by its
//! texts that premise is shown from the lines.
//!
//! Both speak of what lines and steps mean. That the text in hand has the lines of the module that
//! was proved is shown by the check of the text (`is_text_of`), for each text that the check took,
//! and is believed of any other.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, lines_say::*, num::*, ops::*, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use vstd::prelude::*;

verus! {

/// One chip's array, as its bytes, row-major.
pub ghost struct ArrayBytes {
    /// The bytes.
    pub bytes: Seq<u8>,
}

/// What one chip was given, or gave: its arrays, in the program's order.
pub ghost struct ChipHolds {
    /// The arrays.
    pub arrays: Seq<ArrayBytes>,
}

/// The bytes of the element at place `x`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn bytes_at(array: Seq<u8>, e: Element, x: int) -> Seq<u8> {
    array.subrange(x * width(e), (x + 1) * width(e))
}

/// What the program starts from when each chip is given these arrays. Nothing is said of a float
/// that comes of an operation, nor of an element that no array has (`has_place`).
#[verifier::opaque]
pub open spec fn given_world(
    p: Program,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    own: RunsOwn,
) -> RunStart {
    let arrays = taken_arrays(p);
    let kinds = those_on(arrays, 0).map_values(|t: int| own_type(arrays[t]));
    RunStart {
        chips: p.chips,
        inputs: Seq::new(
            kinds.len(),
            |v: int|
                |c: int, i: HloIndex|
                    if has_place(p.chips, kinds[v].shape, c, i) {
                        element_of(
                            rd,
                            kinds[v].element,
                            bytes_at(
                                takes[c].arrays[v].bytes,
                                kinds[v].element,
                                flat(kinds[v].shape, i),
                            ),
                        )
                    } else {
                        HloNum::Unknown
                    },
        ),
        exact: false,
        decode: |e: Element, n: int| float_of(rd, e, bytes_of(n, width(e))),
        kernels: rd.kernels,
        own,
    }
}

/// Output `v` of chip `c` holds what the meaning says of it: each integer that is known to the bit,
/// and nothing of a float.
#[verifier::opaque]
pub open spec fn output_kept(
    p: Program,
    rd: ByteReading,
    w: RunStart,
    gives: Seq<ChipHolds>,
    c: int,
    v: int,
) -> bool {
    let kind = own_type(p.gives[those_on(given_arrays(p), c)[v]].array);
    let array = gives[c].arrays[v].bytes;
    &&& array.len() == volume(kind.shape) * width(kind.element)
    &&& forall|i: HloIndex| #[trigger]
        inside(kind.shape, i) ==> holds_element(
            rd,
            kind.element,
            (p.outputs[v](w).at)(c, i),
            bytes_at(array, kind.element, flat(kind.shape, i)),
        )
}

/// **The file keeps the meaning `p`**: each run of it gave arrays that hold what the meaning says,
/// for something that this run has of its own. `file_ran(file, takes, gives)`: the file, given
/// `takes`, may give `gives`, chip by chip.
///
/// Who speaks of one program takes it as a premise. For a file whose text the check took it follows
/// from `file_holds_lines` (`theorem_file_keeps_meaning`).
#[verifier::opaque]
pub open spec fn file_keeps_meaning(
    p: Program,
    rd: ByteReading,
    file: Seq<u8>,
    file_ran: spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool,
) -> bool {
    forall|takes: Seq<ChipHolds>, gives: Seq<ChipHolds>| #[trigger]
        file_ran(file, takes, gives) ==> exists|own: RunsOwn| #[trigger]
            is_own(own) && forall|c: int, v: int|
                0 <= c < p.chips && 0 <= v < those_on(given_arrays(p), c).len()
                    ==> #[trigger] output_kept(p, rd, given_world(p, rd, takes, own), gives, c, v)
}

/// Output `v` of chip `c` holds what the lines of `l` say, whose values are `said`: each integer
/// that is known to the bit, and nothing of a float.
#[verifier::opaque]
pub open spec fn line_output_kept(
    l: Module,
    rd: ByteReading,
    said: Seq<HloValue>,
    gives: Seq<ChipHolds>,
    c: int,
    v: int,
) -> bool {
    let given = given_arrays(l.program());
    let kind = own_type(given[those_on(given, c)[v]]);
    let array = gives[c].arrays[v].bytes;
    &&& array.len() == volume(kind.shape) * width(kind.element)
    &&& forall|i: HloIndex| #[trigger]
        inside(kind.shape, i) ==> holds_element(
            rd,
            kind.element,
            (said[l.outputs@[v].0 as int].at)(c, i),
            bytes_at(array, kind.element, flat(kind.shape, i)),
        )
}

/// A run that was given `takes` gave arrays that hold what the lines say, for this that it has of
/// its own and for these integers that its lines found.
///
/// No line takes anything from what the run has of its own (`lemma_no_line_reads_own`,
/// `proofs/text/own_unread.rs`): it stands here because the start of a run has the field.
#[verifier::opaque]
pub open spec fn lines_held(
    l: Module,
    rd: ByteReading,
    (own, picks): (RunsOwn, LinePicks),
    takes: Seq<ChipHolds>,
    gives: Seq<ChipHolds>,
) -> bool {
    let w = given_world(l.program(), rd, takes, own);
    let said = lines_say(w, picks, specs(l.inputs@), l.calls@, l.steps@);
    is_own(own) && forall|c: int, v: int|
        0 <= c < l.chips && 0 <= v < those_on(given_arrays(l.program()), c).len()
            ==> #[trigger] line_output_kept(l, rd, said, gives, c, v)
}

/// **What is believed of a file compiled from the lines of `l`**, in the reading that says nothing
/// of floats: each run of it gave arrays that hold what the lines say. Where nothing is said of an
/// element that a line reads, the chip has some integer there, and the line works on it; which one,
/// each line may find for itself.
#[verifier::opaque]
pub open spec fn file_holds_lines(
    l: Module,
    rd: ByteReading,
    file: Seq<u8>,
    file_ran: spec_fn(Seq<u8>, Seq<ChipHolds>, Seq<ChipHolds>) -> bool,
) -> bool {
    forall|takes: Seq<ChipHolds>, gives: Seq<ChipHolds>| #[trigger]
        file_ran(file, takes, gives) ==> exists|own: RunsOwn, picks: LinePicks| #[trigger]
            lines_held(l, rd, (own, picks), takes, gives)
}

} // verus!
