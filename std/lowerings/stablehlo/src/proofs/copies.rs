//! **An output that copies a port holds the port's numbers** (`Lowered::outputs_owed`, for the
//! outputs whose source is no node of the body). The byte half has already shown that such an
//! output reads what the port read ([`crate::proofs::bytes`]); here that is the value which the
//! contract asks of it.
//!
//! The statement speaks of two runs, one whose floats are exact and one of which nothing is said of
//! the floats. The bytes are asked for in the second and the numbers in the first, so what the
//! copies owe is asked in each.
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::nodes_up_to, unit::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{bytes::*, compose::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
use vstd::prelude::*;

verus! {

/// The unit's bytes in the run whose floats are exact.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each copy's proof names
pub open spec fn exact_bytes(u: Lowered) -> UnitBytes {
    UnitBytes { p: u.p, k: u.k, rd: u.rd, exact: true }
}

/// Each member that the view of output `o` has for an item, port `q` has.
#[verifier::opaque]
pub open spec fn has_its_members(u: Lowered, o: int, q: int) -> bool {
    forall|r: ProgramLaunch, pt: Point|
        u.happened(r) && #[trigger] point_ok(r.m1, r.args, u.k.outputs[o].view, pt) && pt.len() >= 3
            && 0 <= pt[0] < item_count(r.m0, r.args, u.k) ==> 0 <= pt[1] < member_count(
            r.m0,
            r.args,
            u.k.inputs[q],
            pt[0],
        )
}

/// **What an output owes that copies a port**: the port is one of the unit's, the output has no
/// member that the port has not, and what it copies lands as the port's integer.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each copy's proof names
pub open spec fn output_copied(u: Lowered, o: int) -> bool {
    &&& 0 <= copy_source(u.k, o) < u.k.inputs.len()
    &&& has_its_members(u, o, copy_source(u.k, o))
    &&& exact_bytes(u).copies_land()
}

/// One element of a copy is the port's number.
proof fn lemma_point_copied(u: Lowered, r: ProgramLaunch, o: int, pt: Point)
    requires
        u.rd.codecs == u.sem.codecs,
        0 <= o < u.k.outputs.len(),
        output_copied(u, o),
        u.happened(r),
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt) && pt.len() >= 3,
        0 <= pt[0] < item_count(r.m0, r.args, u.k),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[copy_source(u.k, o)], pt[0]) is Some,
    ensures
        ({
            let port = u.k.inputs[copy_source(u.k, o)];
            let all: Seq<Tensor> = port_tensors(u.sem.codecs, r.m0, r.args, port, pt[0])->0;
            &&& 0 <= pt[1] < all.len() && 0 <= pt[2] < all[pt[1]].len()
            &&& view_scalar(u.sem.codecs, r.m1, r.args, u.k.outputs[o].view, pt) == Some(
                Scalar::Finite(all[pt[1]][pt[2]]),
            )
        }),
{
    reveal(UnitBytes::copies);
    let (b, q, cx) = (exact_bytes(u), copy_source(u.k, o), u.sem.codecs);
    let (s, port) = (ByteLaunch { args: r.args, m0: r.m0, m1: r.m1, own: r.own }, u.k.inputs[q]);
    assert(b.happened(s)) by {
        reveal(Lowered::happened);
        reveal(UnitBytes::happened);
        reveal(UnitBytes::starts);
    }
    assert(0 <= pt[1] < member_count(r.m0, r.args, port, pt[0])) by {
        reveal(has_its_members);
    }
    assert(member_tensor(cx, r.m0, r.args, port, pt[0], pt[1]) is Some);
    assert(b.copies(s, o, q, pt));
    assert(0 <= pt[2] < member_len(r.args, port.view, pt[0], pt[1]) && exists|g: int, x: int|
     #[trigger]
        b.lands_at(s, o, q, pt, g, x)) by {
        reveal(UnitBytes::copies_land);
    }
    let (g, x) = choose|g: int, x: int| #[trigger] b.lands_at(s, o, q, pt, g, x);
    let t: Tensor = member_tensor(cx, r.m0, r.args, port, pt[0], pt[1])->0;
    assert(elem_at(cx, r.m0, r.args, port, pt[0], pt[1], pt[2]) == Some(Scalar::Finite(t[pt[2]])));
    lemma_landed(b, s, o, q, pt, g, x);
}

/// **An output that copies a port holds the port's value for each item.**
proof fn lemma_copy_holds(u: Lowered, r: ProgramLaunch, i: int, o: int)
    requires
        u.rd.codecs == u.sem.codecs,
        0 <= o < u.k.outputs.len(),
        output_copied(u, o),
        u.happened(r),
        u.item(r, i),
    ensures
        u.output_holds(r, i, o),
{
    let (q, cx) = (copy_source(u.k, o), u.sem.codecs);
    let ins = item_inputs(cx, r.m0, r.args, u.k, i)->0;
    assert(port_tensors(cx, r.m0, r.args, u.k.inputs[q], i) is Some);
    let all: Seq<Tensor> = port_tensors(cx, r.m0, r.args, u.k.inputs[q], i)->0;
    assert(operand_vals(u.k, u.unit(r), ins, i, u.k.outputs[o].source) == all);
    assert forall|pt: Point| #[trigger]
        point_ok(r.m1, r.args, u.k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i implies 0
        <= pt[1] < all.len() && 0 <= pt[2] < all[pt[1]].len() && view_scalar(
        cx,
        r.m1,
        r.args,
        u.k.outputs[o].view,
        pt,
    ) == Some(Scalar::Finite(all[pt[1]][pt[2]])) by {
        lemma_point_copied(u, r, o, pt);
    }
    reveal(Lowered::output_holds);
}

/// **What such an output owes.**
pub proof fn lemma_output_copied(u: Lowered, o: int)
    requires
        u.rd.codecs == u.sem.codecs,
        0 <= o < u.k.outputs.len(),
        output_copied(u, o),
    ensures
        u.output_owed(o),
{
    reveal(Lowered::output_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.request_known(
            r,
            i,
            nodes_up_to(u.k.outputs[o].source),
        ) implies #[trigger] u.output_holds(r, i, o) by {
        lemma_copy_holds(u, r, i, o);
    }
}

} // verus!
