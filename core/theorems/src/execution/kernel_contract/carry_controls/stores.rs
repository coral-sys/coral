//! Where the three steps of [`super`] store: three bytes, each its own. In a file of its own,
//! because the proofs before it in a module make a proof cost more.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
use crate::execution::kernel_contract::carry_controls::*;

verus! {

/// The three new states lie in three bytes, no two in one.
pub(in crate::execution::kernel_contract) proof fn lemma_stored_apart(m: Mem)
    ensures
        view_injective(m, piece_args(), byte_at(4, 1)),
{
    hide(point_ok);
    hide(cell_addr);
    let (args, v) = (piece_args(), byte_at(4, 1));
    lemma_form(4, 1);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        assert(p1.len() == 3 && p2.len() == 3) by {
            reveal(point_ok);
        }
        lemma_point(m, 4, 1, p1);
        lemma_point(m, 4, 1, p2);
        if p1[0] == p2[0] {
            assert(p1 =~= p2);
        }
    }
}

/// Their places evaluate.
pub(in crate::execution::kernel_contract) proof fn lemma_stored_defined(m: Mem)
    ensures
        view_defined(m, piece_args(), byte_at(4, 1)),
{
    let (args, v) = (piece_args(), byte_at(4, 1));
    lemma_form(4, 1);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_point(m, 4, 1, pt);
    }
}

/// The clauses about the outputs' storage.
pub(super) proof fn lemma_piece_stores(m: Mem)
    ensures
        view_injective(m, piece_args(), piece(right()).outputs[0].view) && view_defined(
            m,
            piece_args(),
            piece(right()).outputs[0].view,
        ),
{
    lemma_sizes();
    lemma_stored_apart(m);
    lemma_stored_defined(m);
}

} // verus!
