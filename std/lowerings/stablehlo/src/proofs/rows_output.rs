//! **An output that a stored row holds** ([`super::rows_left`]): each point of its view is a number
//! that some row of the step brought, at that row's place, and the bytes there read as the item's
//! number. So the output holds the item's row (`lemma_run_output`).
//!
//! It is one statement for a row's codes, its scales, its turned numbers and an index's entry. What
//! they differ in is a condition, each by its name:
//! - `names_run`: where the view's points stand. A view of each row's slot and one of each ended
//!   block both say so. Which stored row an item's points are of is `of_item`: its own row, or for
//!   rows that some items only have, the one that a list gives it;
//! - `row_reads`: that whatever bytes hold the stored elements, the output's codec gives the item's
//!   numbers. So nothing here knows a format.
//!
//! An item without a place has no point, and nothing is asked of it.
#[cfg(verus_keep_ghost)]
use super::{
    bytes::*, compose::*, outputs::*, ports::lemma_one_cell, row_store::*, rows::cell, rows_left::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::*,
    memory::{View, *},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar, Tensor};
use crate::proofs::{array_places::ArrayIn, compose::ProgramLaunch};
use vstd::prelude::*;

verus! {

/// In each launch result `g` of the program is the array `a`.
#[verifier::opaque]
pub open spec fn lies_at(p: Program, k: KernelContract, g: int, a: ArrayIn) -> bool {
    forall|args: Args, m0: Mem| #[trigger]
        launched(p, k, args, m0) ==> args.base.contains_key(a.buffer) && given_at(
            p,
            launch_of(k),
            args,
            m0,
            g,
        ) == Some(a.begins(args))
}

/// Which stored row an item's points are of: launch, item, row.
pub type OfItem = spec_fn(ProgramLaunch, int, int) -> bool;

/// An output that reads a run of the numbers that a row brings.
pub ghost struct StoredRun {
    /// The output.
    pub o: int,
    /// The pool, as the contract has it.
    pub a: ArrayIn,
    /// The first number of a place that the view names.
    pub first: int,
    /// How many it names.
    pub many: int,
    /// Which row is an item's.
    pub of_item: OfItem,
}

/// A point of the view is number `pt[2]` of the run at place `p`, where the item's row `q` is
/// stored.
// verus-lint: allow(no-new-open-spec): the shared words of the statements below
pub open spec fn at_place(
    (u, s, x): (Lowered, RowsLeft, StoredRun),
    r: ProgramLaunch,
    pt: Point,
    (q, p): (int, int),
) -> bool {
    &&& pt[1] == 0 && 0 <= pt[2] < x.many && 0 <= q < s.rows && 0 <= p < s.k.places
    &&& (x.of_item)(r, pt[0], q)
    &&& is_stored_at(s.k, (s.a.slots)(u.start(r)), s.chip, (q, p))
    &&& eval_affine(r.m1, r.args, pt, u.k.outputs[x.o].view.cells[0].offset) == Some(
        x.a.start + (p * s.k.wide + (x.first + pt[2])) * width(x.a.element),
    )
}

/// **The output's view names that run of what is stored**, at the place of each item's row.
#[verifier::opaque]
pub open spec fn names_run(u: Lowered, s: RowsLeft, x: StoredRun) -> bool {
    let v = u.k.outputs[x.o].view;
    &&& x.a.element == s.k.t.element && s.k.first <= x.first && x.first + x.many <= s.k.first
        + s.k.many
    &&& v.cells.len() == 1 && v.cells[0].buffer == x.a.buffer && v.cells[0].dtype.width == width(
        x.a.element,
    )
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|r: ProgramLaunch, pt: Point|
        #![trigger u.happened(r), point_ok(r.m1, r.args, v, pt)]
        u.happened(r) && pt.len() >= 3 && u.item(r, pt[0]) && point_ok(r.m1, r.args, v, pt)
            ==> exists|at: (int, int)| #[trigger] at_place((u, s, x), r, pt, at)
}

/// **Whatever bytes hold the element `n` of type `e`, codec `c` reads the number `q` in them.** It
/// is all that a store asks of a format.
#[verifier::opaque]
pub open spec fn reads_as(rd: ByteReading, (e, c): (Element, CodecId), n: HloNum, q: real) -> bool {
    forall|b: Seq<u8>|
        b.len() == width(e) && #[trigger] holds_element(rd, e, n, b) ==> (rd.codecs.decode)(
            c,
            0,
            seq![b],
        ) == Scalar::Finite(q)
}

/// Whatever bytes hold number `e` of the run in row `q`, codec `c` reads the number `want[e]`.
#[verifier::opaque]
pub open spec fn number_reads(
    (u, s, x): (Lowered, RowsLeft, StoredRun),
    r: ProgramLaunch,
    (c, want): (CodecId, Tensor),
    (q, e): (int, int),
) -> bool {
    let n = cell((s.a.new)(u.start(r)), s.chip, q, x.first + e - s.k.first);
    reads_as(u.rd, (s.k.t.element, c), n, want[e])
}

/// **The run of row `q` reads as the tensor `want`**, number by number.
#[verifier::opaque]
pub open spec fn row_reads(
    (u, s, x): (Lowered, RowsLeft, StoredRun),
    r: ProgramLaunch,
    of: (CodecId, Tensor),
    q: int,
) -> bool {
    of.1.len() == x.many && forall|e: int|
        0 <= e < x.many ==> #[trigger] number_reads((u, s, x), r, of, (q, e))
}

/// One point of the view: it reads the item's number.
proof fn lemma_point_holds(
    (u, s, x): (Lowered, RowsLeft, StoredRun),
    r: ProgramLaunch,
    want: Tensor,
    pt: Point,
)
    requires
        u.happened(r) && u.item(r, pt[0]),
        rows_lie(u.p, s) && leaves_all_rows(u.p, u.rd, u.k, s),
        lies_at(u.p, u.k, s.result, x.a) && names_run(u, s, x),
        forall|q: int| #[trigger]
            (x.of_item)(r, pt[0], q) && 0 <= q < s.rows ==> row_reads(
                (u, s, x),
                r,
                (u.k.outputs[x.o].view.codec, want),
                q,
            ),
        point_ok(r.m1, r.args, u.k.outputs[x.o].view, pt) && pt.len() >= 3,
    ensures
        pt[1] == 0 && 0 <= pt[2] < want.len(),
        view_scalar(u.rd.codecs, r.m1, r.args, u.k.outputs[x.o].view, pt) == Some(
            Scalar::Finite(want[pt[2]]),
        ),
{
    let v = u.k.outputs[x.o].view;
    assert(exists|at: (int, int)| #[trigger] at_place((u, s, x), r, pt, at)) by {
        reveal(names_run);
    }
    let (q, p) = choose|at: (int, int)| #[trigger] at_place((u, s, x), r, pt, at);
    assert(v.cells.len() == 1 && v.cells[0].buffer == x.a.buffer && v.cells[0].dtype.width == width(
        x.a.element,
    ) && x.a.element == s.k.t.element && eval_linear(r.args, pt, v.lane) == Some(0int)
        && s.k.brings(x.first + pt[2])) by {
        reveal(names_run);
    }
    let (b, run) = (
        UnitBytes { p: u.p, k: u.k, rd: u.rd, exact: true },
        ByteLaunch { args: r.args, m0: r.m0, m1: r.m1, own: r.own },
    );
    assert(b.happened(run) && launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
        reveal(UnitBytes::happened);
        reveal(UnitBytes::starts);
    }
    assert(b.element(s.result) == s.k.t.element) by {
        reveal(rows_lie);
    }
    lemma_row_lands(b, s, run, (q, p, x.first + pt[2]));
    assert(r.args.base.contains_key(x.a.buffer) && given_at(
        u.p,
        launch_of(u.k),
        r.args,
        r.m0,
        s.result,
    ) == Some(x.a.begins(r.args))) by {
        reveal(lies_at);
    }
    assert(row_reads((u, s, x), r, (v.codec, want), q));
    assert(number_reads((u, s, x), r, (v.codec, want), (q, pt[2])) && want.len() == x.many) by {
        reveal(row_reads);
    }
    reveal(number_reads);
    reveal(reads_as);
    lemma_one_cell(u.rd.codecs, r.m1, r.args, v, pt);
}

/// **The output holds the item's row**, if the run of each stored row that stands for the item
/// reads as what the item asks for.
pub proof fn lemma_run_output(
    (u, s, x): (Lowered, RowsLeft, StoredRun),
    (r, i): (ProgramLaunch, int),
    want: Tensor,
)
    requires
        u.happened(r) && u.item(r, i) && u.rd.codecs == u.sem.codecs,
        rows_lie(u.p, s) && leaves_all_rows(u.p, u.rd, u.k, s),
        lies_at(u.p, u.k, s.result, x.a) && names_run(u, s, x),
        wanted(u, r, i, x.o) == seq![want],
        forall|q: int| #[trigger]
            (x.of_item)(r, i, q) && 0 <= q < s.rows ==> row_reads(
                (u, s, x),
                r,
                (u.k.outputs[x.o].view.codec, want),
                q,
            ),
    ensures
        u.output_holds(r, i, x.o),
{
    let (v, vals) = (u.k.outputs[x.o].view, seq![want]);
    assert forall|pt: Point| #[trigger]
        point_ok(r.m1, r.args, v, pt) && pt.len() >= 3 && pt[0] == i implies 0 <= pt[1] < vals.len()
        && 0 <= pt[2] < vals[pt[1]].len() && view_scalar(u.rd.codecs, r.m1, r.args, v, pt) == Some(
        Scalar::Finite(vals[pt[1]][pt[2]]),
    ) by {
        lemma_point_holds((u, s, x), r, want, pt);
    }
    assert(output_stored(u.sem.codecs, r.m1, r.args, u.k.outputs[x.o], i, vals));
    reveal(Lowered::output_holds);
}

} // verus!
