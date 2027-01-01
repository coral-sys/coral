//! **A store of states as a launch leaves it in memory**: a number that the program has at an
//! element of the store stands there as its bytes (`lemma_state_number`), and a view over the store
//! reads it (`lemma_state_reads`). The words of a table that the program does not write are after
//! the launch what they were before (`lemma_word_stays`): a view that finds its unit by such a word
//! is read in the memory that the launch leaves.
//!
//! As [`crate::proofs::stored`] has it for a pool with pages.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_place_of, lemma_points_to, points_to, ArrayIn},
    compose::*,
    states_left::*,
    stored::{
        integer_in, is_argument, lemma_argument_there, lemma_bits_read, lemma_one,
        lemma_reads_element, lies_alone,
    },
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_nonnegative;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The tables
/// Argument `x.0` is a table of so many words at `at`, whole on the chip, and no result goes over
/// it.
#[verifier::opaque]
pub open spec fn is_kept_table(
    p: Program,
    k: KernelContract,
    x: (int, int),
    (at, words): (ArrayIn, u64),
    chip: int,
) -> bool {
    &&& is_argument(p, x, Ty { element: at.element, shape: seq![words] }, chip)
    &&& points_to(launch_of(k), p.takes[x.0].slot, at)
    &&& forall|g: int|
        0 <= g < p.gives.len() ==> (#[trigger] p.gives[g]).into != ResultPlace::InPlace(x.0)
}

/// **Its words are the same after the launch.**
pub(crate) proof fn lemma_word_stays(
    u: Lowered,
    r: ProgramLaunch,
    x: (int, int),
    (at, words): (ArrayIn, u64),
    chip: int,
    i: int,
)
    requires
        u.happened(r),
        is_kept_table(u.p, u.k, x, (at, words), chip),
        0 <= i < words,
    ensures
        integer_in(r.m1, at.begins(r.args), at.element, i) == integer_in(
            r.m0,
            at.begins(r.args),
            at.element,
            i,
        ),
{
    let l = launch_of(u.k);
    let ty = Ty { element: at.element, shape: seq![words] };
    let (a, n) = (at.begins(r.args), width(at.element));
    reveal(is_kept_table);
    assert(launched(u.p, u.k, r.args, r.m0) && same_outside(
        r.m0,
        r.m1,
        given_bytes(u.p, l, r.args, r.m0),
    )) by {
        reveal(Lowered::happened);
        reveal(ran_by);
    }
    assert(0 <= x.0 < u.p.takes.len() && u.p.takes[x.0].array.ty == ty) by {
        reveal(is_argument);
    }
    assert(taken_at(u.p, l, r.args, r.m0, x.0) is Some) by {
        reveal(placed);
    }
    lemma_points_to(l, u.p.takes[x.0].slot, at, r.args, r.m0);
    lemma_one(words, i);
    lemma_argument_there(u.p, u.k, r.args, r.m0, x.0, i);
    let from = addr_plus(a, i * n);
    assert forall|j: int| 0 <= j < n implies r.m1.bytes.contains_key(#[trigger] addr_plus(from, j))
        && r.m0.bytes.contains_key(addr_plus(from, j)) && r.m1.bytes[addr_plus(from, j)]
        == r.m0.bytes[addr_plus(from, j)] by {
        let y = addr_plus(from, j);
        lemma_digits(i as nat, words as nat, j as nat, n);
        lemma_mul_nonnegative(i, n as int);
        assert(array_bytes(a, ty).contains(y));
        assert(!given_bytes(u.p, l, r.args, r.m0).contains(y)) by {
            lemma_not_given(u, r, x.0, y);
        }
        assert(read_bytes(r.m0, from, n) is Some);
        assert(r.m0.bytes.contains_key(y));
        assert(given_bytes(u.p, l, r.args, r.m0).complement().contains(y));
    }
    assert(read_bytes(r.m1, from, n)->0 =~= read_bytes(r.m0, from, n)->0);
}

/// A byte of an argument that no result goes over is none that the program gives.
proof fn lemma_not_given(u: Lowered, r: ProgramLaunch, t: int, y: Addr)
    requires
        launched(u.p, u.k, r.args, r.m0) && 0 <= t < u.p.takes.len(),
        forall|g: int|
            0 <= g < u.p.gives.len() ==> (#[trigger] u.p.gives[g]).into != ResultPlace::InPlace(t),
        ({
            let a = taken_at(u.p, launch_of(u.k), r.args, r.m0, t);
            a is Some && array_bytes(a->0, u.p.takes[t].array.ty).contains(y)
        }),
    ensures
        !given_bytes(u.p, launch_of(u.k), r.args, r.m0).contains(y),
{
    let l = launch_of(u.k);
    reveal(given_bytes);
    reveal(placed);
    assert forall|g: int|
        0 <= g < u.p.gives.len() && (#[trigger] given_at(
            u.p,
            l,
            r.args,
            r.m0,
            g,
        )) is Some implies !array_bytes(
        given_at(u.p, l, r.args, r.m0, g)->0,
        u.p.gives[g].array.ty,
    ).contains(y) by {
        assert(u.p.gives[g].into != ResultPlace::InPlace(t));
        assert(array_bytes(given_at(u.p, l, r.args, r.m0, g)->0, u.p.gives[g].array.ty).disjoint(
            array_bytes(taken_at(u.p, l, r.args, r.m0, t)->0, u.p.takes[t].array.ty),
        ));
    }
}

// ---------------------------------------------------------------- The numbers
/// **A number of the store stands in memory after the launch**, where each output that is the store
/// has its bits there.
pub(crate) proof fn lemma_state_number(
    u: Lowered,
    r: ProgramLaunch,
    s: StoreOfStates,
    i: HloIndex,
    (format, number): (Element, real),
)
    requires
        u.happened(r),
        states_lie(u.p, s) && states_point(u.p, u.k, s),
        inside(s.at.t.shape, i),
        float_format(format) && width(format) == width(s.at.t.element),
        forall|v: int| #[trigger]
            s.is_output(u.p, v) ==> rebitten(
                u.start(r).decode,
                (u.p.outputs[v](u.start(r)).at)(s.chip, i),
                s.at.t.element,
                format,
            ) == HloNum::Real(number),
    ensures
        r.args.base.contains_key(s.at.store.buffer),
        ({
            let n = flat(s.at.t.shape, i);
            let bytes = element_bytes(r.m1, s.at.store.begins(r.args), s.at.t.element, n);
            bytes is Some && float_of(u.rd, format, bytes->0) == HloNum::Real(number)
        }),
{
    let (at, g, l, w) = (s.at, s.result, launch_of(u.k), u.start(r));
    let n = flat(at.t.shape, i);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_states_stand(u.p, u.k, s, r.args, r.m0);
    assert(at.typed() && 0 <= g < u.p.gives.len() && u.p.gives[g].array.ty == at.t && lies_alone(
        u.p,
        g,
        s.chip,
    ) && u.p.gives[g].into == ResultPlace::InPlace(s.store.0)) by {
        reveal(states_lie);
    }
    assert(at.t.element is U16 || at.t.element is U32) by {
        reveal(StatesIn::typed);
    }
    assert(given_at(u.p, l, r.args, r.m0, g) == Some(at.store.begins(r.args)));
    lemma_place_of(at.t.shape, i);
    // Written as the run's own words have it.
    let own = given_at(u.p, l, r.args, r.m0, g)->0;
    let bytes = element_bytes(r.m1, own, u.p.gives[g].array.ty.element, n);
    assert(bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
        left_by(u.p, w, u.rd, g, n, bytes->0, by)) by {
        reveal(Lowered::happened);
        reveal(ran_by);
    }
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(u.p, w, u.rd, g, n, bytes->0, by);
    let out = (u.p.outputs[by.1](w).at)(by.0, by.2);
    assert(by.0 == s.chip && inside(at.t.shape, by.2) && flat(at.t.shape, by.2) == n && s.is_output(
        u.p,
        by.1,
    ) && holds_element(u.rd, at.t.element, out, bytes->0)) by {
        reveal(left_by);
    }
    lemma_place_of(at.t.shape, by.2);
    assert(by.2 == i);
    assert(w.decode == (|e: Element, n: int| float_of(u.rd, e, bytes_of(n, width(e))))) by {
        reveal(world);
    }
    lemma_bits_read(u.rd, w, (at.t.element, format), out, bytes->0, number);
}

/// **A view over the store reads it**, at a point whose cell is that element's.
pub(crate) proof fn lemma_state_reads(
    u: Lowered,
    r: ProgramLaunch,
    s: StoreOfStates,
    v: View,
    pt: Point,
    i: HloIndex,
    (format, number): (Element, real),
)
    requires
        states_lie(u.p, s) && r.args.base.contains_key(s.at.store.buffer),
        v.cells.len() == 1 && v.cells[0].buffer == s.at.store.buffer,
        v.cells[0].dtype.width == width(s.at.t.element) && v.codec == (u.rd.codec)(format),
        eval_linear(r.args, pt, v.lane) == Some(0int),
        eval_affine(r.m1, r.args, pt, v.cells[0].offset) == Some(
            s.at.store.start + flat(s.at.t.shape, i) * width(s.at.t.element),
        ),
        ({
            let n = flat(s.at.t.shape, i);
            let bytes = element_bytes(r.m1, s.at.store.begins(r.args), s.at.t.element, n);
            bytes is Some && float_of(u.rd, format, bytes->0) == HloNum::Real(number)
        }),
    ensures
        view_scalar(u.rd.codecs, r.m1, r.args, v, pt) == Some(Scalar::Finite(number)),
{
    assert(s.at.store.element == s.at.t.element) by {
        reveal(states_lie);
        reveal(StatesIn::typed);
    }
    lemma_reads_element(
        u.rd,
        v,
        (r.m1, r.args),
        pt,
        s.at.store,
        flat(s.at.t.shape, i),
        (format, number),
    );
}

} // verus!
