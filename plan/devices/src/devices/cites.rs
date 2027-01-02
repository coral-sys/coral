//! That a contract cites only what its events touch: its inputs, arguments, body and outputs, each
//! over the reads and writes of its own events.
#[cfg(verus_keep_ghost)]
use super::{
    args_cited, body_cited, inputs_cited, known, lemma_contract_den, lemma_view_den, outputs_cited,
};
use coral_plan_ir::data::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use super::{
    Fail, check_events_ask, check_events_read, check_events_write, cites_unread, stores_unwritten,
};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Every buffer that an affine term loads the contract may cite (`known`).
pub(super) fn check_affine_cites(
    k: &ContractData,
    a: &AffineData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) ==> known(k.den(), b),
{
    let mut x: usize = 0;
    while x < a.words.len()
        invariant
            x <= a.words@.len(),
            forall|y: int|
                0 <= y < x ==> known(k.den(), BufferId((#[trigger] a.words@[y]).1.buffer.0 as nat)),
        decreases a.words@.len() - x,
    {
        if !check_events_read(k, a.words[x].1.buffer.0, steps) && !check_events_ask(
            k,
            a.words[x].1.buffer.0,
            steps,
        ) {
            fail.cause = cites_unread();
            fail.buffer = Some(a.words[x].1.buffer);
            return false;
        }
        x += 1;
    }
    proof {
        assert forall|b: BufferId| #[trigger] affine_uses_buffer(a.den(), b) implies known(
            k.den(),
            b,
        ) by {
            assert(forall|y: int|
                0 <= y < a.den().words.len() && (#[trigger] a.den().words[y]).1.buffer == b ==> b
                    == BufferId(a.words@[y].1.buffer.0 as nat));
        }
    }
    true
}

pub(super) fn check_affines_cite(
    k: &ContractData,
    gs: &[AffineData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> forall|g: int, b: BufferId|
            0 <= g < gs@.len() && #[trigger] affine_uses_buffer(affines_den(gs@)[g], b) ==> known(
                k.den(),
                b,
            ),
{
    let mut x: usize = 0;
    while x < gs.len()
        invariant
            x <= gs@.len(),
            forall|g: int, b: BufferId|
                0 <= g < x && #[trigger] affine_uses_buffer(affines_den(gs@)[g], b) ==> known(
                    k.den(),
                    b,
                ),
        decreases gs@.len() - x,
    {
        assert(affines_den(gs@)[x as int] == gs@[x as int].den());
        if !check_affine_cites(k, &gs[x], steps, fail) {
            return false;
        }
        x += 1;
    }
    true
}

/// Every buffer that the cells' offsets load the contract may cite, and every buffer that they lie
/// in an event of `k` reads (`all`).
pub(super) fn check_cells_cite(
    k: &ContractData,
    cs: &[CellData],
    all: bool,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> forall|c: int, b: BufferId|
            0 <= c < cs@.len() && #[trigger] affine_uses_buffer(cells_den(cs@)[c].offset, b)
                ==> known(k.den(), b),
        ok && all ==> forall|c: int|
            0 <= c < cs@.len() ==> events_read(k.den(), (#[trigger] cells_den(cs@)[c]).buffer),
{
    let mut x: usize = 0;
    while x < cs.len()
        invariant
            x <= cs@.len(),
            forall|c: int, b: BufferId|
                0 <= c < x && #[trigger] affine_uses_buffer(cells_den(cs@)[c].offset, b) ==> known(
                    k.den(),
                    b,
                ),
            all ==> forall|c: int|
                0 <= c < x ==> events_read(k.den(), (#[trigger] cells_den(cs@)[c]).buffer),
        decreases cs@.len() - x,
    {
        assert(cells_den(cs@)[x as int] == cs@[x as int].den());
        if !check_affine_cites(k, &cs[x].offset, steps, fail) {
            return false;
        }
        if all && !check_events_read(k, cs[x].buffer.0, steps) {
            fail.cause = cites_unread();
            fail.buffer = Some(cs[x].buffer);
            return false;
        }
        x += 1;
    }
    true
}

/// Every index word that view `v` loads the contract may cite, and an event of `k` reads every
/// buffer that its cells lie in (`all`).
pub(super) fn check_view_cites(
    k: &ContractData,
    v: &ViewData,
    all: bool,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> forall|b: BufferId| #[trigger] view_loads(v.den(), b) ==> known(k.den(), b),
        ok && all ==> forall|b: BufferId| #[trigger] view_touches(v.den(), b) ==> known(k.den(), b),
        ok && all ==> forall|b: BufferId| #[trigger]
            cells_in(v.den().cells, b) ==> events_read(k.den(), b),
{
    proof {
        lemma_view_den(*v);
    }
    if !check_cells_cite(k, &v.cells, all, steps, fail) || !check_cells_cite(
        k,
        &v.write_units,
        all,
        steps,
        fail,
    ) || !check_affines_cite(k, &v.guards, steps, fail) {
        return false;
    }
    proof {
        let w = v.den();
        assert forall|b: BufferId| #[trigger] view_loads(w, b) implies known(k.den(), b) by {
            if exists|g: int|
                0 <= g < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[g], b) {
                assert(forall|g: int|
                    0 <= g < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[g], b)
                        ==> affine_uses_buffer(affines_den(v.guards@)[g], b));
            } else if exists|c: int|
                0 <= c < w.cells.len() && affine_uses_buffer((#[trigger] w.cells[c]).offset, b) {
                assert(forall|c: int|
                    0 <= c < w.cells.len() && affine_uses_buffer((#[trigger] w.cells[c]).offset, b)
                        ==> affine_uses_buffer(cells_den(v.cells@)[c].offset, b));
            } else {
                assert(forall|c: int|
                    0 <= c < w.write_units.len() && affine_uses_buffer(
                        (#[trigger] w.write_units[c]).offset,
                        b,
                    ) ==> affine_uses_buffer(cells_den(v.write_units@)[c].offset, b));
            }
        }
        if all {
            assert forall|b: BufferId| #[trigger] cells_in(w.cells, b) implies events_read(
                k.den(),
                b,
            ) by {
                assert(forall|c: int|
                    0 <= c < w.cells.len() && (#[trigger] w.cells[c]).buffer == b ==> cells_den(
                        v.cells@,
                    )[c] == w.cells[c]);
            }
            assert forall|b: BufferId| #[trigger] view_touches(w, b) implies known(k.den(), b) by {
                if cells_touch(w.cells, b) {
                    assert(forall|c: int|
                        0 <= c < w.cells.len() && ((#[trigger] w.cells[c]).buffer == b
                            || affine_uses_buffer(w.cells[c].offset, b)) ==> cells_den(v.cells@)[c]
                            == w.cells[c]);
                } else if cells_touch(w.write_units, b) {
                    assert(forall|c: int|
                        0 <= c < w.write_units.len() && ((#[trigger] w.write_units[c]).buffer == b
                            || affine_uses_buffer(w.write_units[c].offset, b)) ==> cells_den(
                            v.write_units@,
                        )[c] == w.write_units[c]);
                } else {
                    assert(forall|g: int|
                        0 <= g < w.guards.len() && affine_uses_buffer(#[trigger] w.guards[g], b)
                            ==> affine_uses_buffer(affines_den(v.guards@)[g], b));
                }
            }
        }
    }
    true
}

/// Every buffer an output's write units lie in is written by an event of `k`.
pub(super) fn check_stored_buffers_written(
    k: &ContractData,
    v: &ViewData,
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> forall|b: BufferId| #[trigger]
            cells_in(v.den().write_units, b) ==> events_write(k.den(), b),
{
    proof {
        lemma_view_den(*v);
    }
    let cs = &v.write_units;
    let mut x: usize = 0;
    while x < cs.len()
        invariant
            x <= cs@.len(),
            *cs == v.write_units,
            forall|c: int|
                0 <= c < x ==> events_write(k.den(), BufferId((#[trigger] cs@[c]).buffer.0 as nat)),
        decreases cs@.len() - x,
    {
        if !check_events_write(k, cs[x].buffer.0, steps) {
            fail.cause = stores_unwritten();
            fail.buffer = Some(cs[x].buffer);
            return false;
        }
        x += 1;
    }
    proof {
        assert forall|b: BufferId| #[trigger] cells_in(v.den().write_units, b) implies events_write(
            k.den(),
            b,
        ) by {
            assert(forall|c: int|
                0 <= c < v.den().write_units.len() && (#[trigger] v.den().write_units[c]).buffer
                    == b ==> v.den().write_units[c] == cs@[c].den());
        }
    }
    true
}

pub(super) fn check_inputs_cite(k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok: bool)
    ensures
        ok ==> inputs_cited(*k),
{
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            forall|y: int, b: BufferId|
                0 <= y < p && #[trigger] cells_in(k.inputs@[y].view.den().cells, b) ==> events_read(
                    k.den(),
                    b,
                ),
            forall|y: int, b: BufferId|
                0 <= y < p && #[trigger] view_touches(k.inputs@[y].view.den(), b) ==> known(
                    k.den(),
                    b,
                ),
            forall|y: int, b: BufferId|
                0 <= y < p && #[trigger] affine_uses_buffer(k.inputs@[y].members.den(), b)
                    ==> known(k.den(), b),
            forall|y: int, g: int, b: BufferId|
                0 <= y < p && 0 <= g < k.inputs@[y].zero@.len() && #[trigger] affine_uses_buffer(
                    affines_den(k.inputs@[y].zero@)[g],
                    b,
                ) ==> known(k.den(), b),
        decreases k.inputs@.len() - p,
    {
        if !check_view_cites(k, &k.inputs[p].view, true, steps, fail) || !check_affine_cites(
            k,
            &k.inputs[p].members,
            steps,
            fail,
        ) || !check_affines_cite(k, &k.inputs[p].zero, steps, fail) {
            return false;
        }
        p += 1;
    }
    true
}

/// The operands' own terms: those of carry operands.
pub(super) fn check_args_cite(
    k: &ContractData,
    args: &[OperandData],
    steps: &mut u64,
    fail: &mut Fail,
) -> (ok: bool)
    ensures
        ok ==> args_cited(*k, args@),
{
    let mut a: usize = 0;
    while a < args.len()
        invariant
            a <= args@.len(),
            forall|y: int, b: BufferId|
                0 <= y < a && #[trigger] operand_loads(args@[y].den(), b) ==> known(k.den(), b),
        decreases args@.len() - a,
    {
        if let OperandData::Carry { cont, .. } = &args[a] {
            if !check_affine_cites(k, cont, steps, fail) {
                return false;
            }
        }
        a += 1;
    }
    true
}

pub(super) fn check_body_cites(k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok: bool)
    ensures
        ok ==> body_cited(*k),
{
    let mut n: usize = 0;
    while n < k.body.len()
        invariant
            n <= k.body@.len(),
            forall|y: int, b: BufferId|
                0 <= y < n && #[trigger] affine_uses_buffer(k.body@[y].len.den(), b) ==> known(
                    k.den(),
                    b,
                ),
            forall|y: int| 0 <= y < n ==> args_cited(*k, #[trigger] k.body@[y].args@),
        decreases k.body@.len() - n,
    {
        if !check_affine_cites(k, &k.body[n].len, steps, fail) || !check_args_cite(
            k,
            k.body[n].args.as_slice(),
            steps,
            fail,
        ) {
            return false;
        }
        n += 1;
    }
    true
}

pub(super) fn check_outputs_cite(k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok: bool)
    ensures
        ok ==> outputs_cited(*k),
{
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|y: int, b: BufferId|
                0 <= y < o && #[trigger] output_loads(k.outputs@[y].den(), b) ==> known(k.den(), b),
            forall|y: int, b: BufferId|
                0 <= y < o && #[trigger] cells_in(k.outputs@[y].view.den().write_units, b)
                    ==> events_write(k.den(), b),
        decreases k.outputs@.len() - o,
    {
        let out = &k.outputs[o];
        if !check_view_cites(k, &out.view, false, steps, fail) || !check_affines_cite(
            k,
            &out.live,
            steps,
            fail,
        ) || !check_stored_buffers_written(k, &out.view, steps, fail) {
            return false;
        }
        proof {
            assert forall|b: BufferId| #[trigger] output_loads(out.den(), b) implies known(
                k.den(),
                b,
            ) by {
                if !view_loads(out.den().view, b) {
                    assert(forall|q: int|
                        0 <= q < out.den().live.len() && affine_uses_buffer(
                            #[trigger] out.den().live[q],
                            b,
                        ) ==> affine_uses_buffer(affines_den(out.live@)[q], b));
                }
            }
        }
        o += 1;
    }
    true
}

/// The outputs' write units give the contract's store rule.
pub(super) proof fn lemma_stores_cited(k: ContractData)
    requires
        outputs_cited(k),
    ensures
        forall|b: BufferId| #[trigger] contract_stores(k.den(), b) ==> events_write(k.den(), b),
{
    lemma_contract_den(k);
    let dk = k.den();
    assert forall|b: BufferId| #[trigger] contract_stores(dk, b) implies events_write(dk, b) by {
        let o = choose|o: int|
            0 <= o < dk.outputs.len() && cells_in((#[trigger] dk.outputs[o]).view.write_units, b);
        assert(dk.outputs[o] == k.outputs@[o].den());
        assert(cells_in(k.outputs@[o].view.den().write_units, b));
    }
}

/// The parts give the contract's citation rule.
pub(super) proof fn lemma_cites(k: ContractData)
    requires
        forall|b: BufferId| #[trigger] affine_uses_buffer(k.items.den(), b) ==> known(k.den(), b),
        inputs_cited(k),
        body_cited(k),
        outputs_cited(k),
    ensures
        cites_its_events(k.den()),
{
    lemma_contract_den(k);
    let dk = k.den();
    assert forall|b: BufferId| #[trigger] contract_cites(dk, b) implies known(dk, b) by {
        if exists|p: int| 0 <= p < dk.inputs.len() && port_loads(#[trigger] dk.inputs[p], b) {
            let p = choose|p: int|
                0 <= p < dk.inputs.len() && port_loads(#[trigger] dk.inputs[p], b);
            let kp = k.inputs@[p];
            assert(dk.inputs[p] == kp.den());
            if view_touches(dk.inputs[p].view, b) {
                assert(view_touches(kp.view.den(), b));
            } else if affine_uses_buffer(dk.inputs[p].members, b) {
                assert(affine_uses_buffer(kp.members.den(), b));
            } else {
                let q = choose|q: int|
                    0 <= q < dk.inputs[p].zero.len() && affine_uses_buffer(
                        #[trigger] dk.inputs[p].zero[q],
                        b,
                    );
                assert(affine_uses_buffer(affines_den(kp.zero@)[q], b));
            }
        } else if exists|n: int|
            0 <= n < dk.body.len() && affine_uses_buffer((#[trigger] dk.body[n]).len, b) {
            let n = choose|n: int|
                0 <= n < dk.body.len() && affine_uses_buffer((#[trigger] dk.body[n]).len, b);
            assert(dk.body[n] == k.body@[n].den());
            assert(affine_uses_buffer(k.body@[n].len.den(), b));
        } else if exists|n: int, a: int|
            0 <= n < dk.body.len() && 0 <= a < dk.body[n].args.len() && operand_loads(
                #[trigger] dk.body[n].args[a],
                b,
            ) {
            let (n, a) = choose|n: int, a: int|
                0 <= n < dk.body.len() && 0 <= a < dk.body[n].args.len() && operand_loads(
                    #[trigger] dk.body[n].args[a],
                    b,
                );
            assert(dk.body[n] == k.body@[n].den());
            assert(args_cited(k, k.body@[n].args@));
            assert(operand_loads(k.body@[n].args@[a].den(), b));
        } else if exists|o: int|
            0 <= o < dk.outputs.len() && output_loads(#[trigger] dk.outputs[o], b) {
            let o = choose|o: int|
                0 <= o < dk.outputs.len() && output_loads(#[trigger] dk.outputs[o], b);
            assert(dk.outputs[o] == k.outputs@[o].den());
        }
    }
    assert forall|p: int, b: BufferId|
        0 <= p < dk.inputs.len() && #[trigger] cells_in(
            dk.inputs[p].view.cells,
            b,
        ) implies events_read(dk, b) by {
        assert(dk.inputs[p] == k.inputs@[p].den());
        assert(cells_in(k.inputs@[p].view.den().cells, b));
    }
    lemma_stores_cited(k);
}

/// The contract's ports, counts, body lengths, carry operands' terms, live guards and output index
/// words are read by its events or told by a fact that they ask for; its output write units are
/// written by them.
pub(super) fn check_cites_own_events(k: &ContractData, steps: &mut u64, fail: &mut Fail) -> (ok:
    bool)
    ensures
        ok ==> cites_its_events(k.den()),
{
    if !check_affine_cites(k, &k.items, steps, fail) || !check_inputs_cite(k, steps, fail)
        || !check_body_cites(k, steps, fail) || !check_outputs_cite(k, steps, fail) {
        return false;
    }
    proof {
        lemma_cites(*k);
    }
    true
}

/// The events part of `lemma_contract_den`, for proofs that read only the events.
pub(super) proof fn lemma_contract_events_den(k: ContractData)
    ensures
        k.den().events.len() == k.events@.len(),
        forall|j: int|
            0 <= j < k.events@.len() ==> #[trigger] k.den().events[j] == k.events@[j].den(),
{
    lemma_contract_den(k);
}

pub(super) proof fn lemma_frame_buffer(f: FrameData, b: u64)
    ensures
        f.den().buffers.contains_key(BufferId(b as nat)) <==> b < f.buffers@.len(),
        b < f.buffers@.len() ==> f.den().buffers[BufferId(b as nat)] == f.buffers@[b as int].den(),
{
    reveal(FrameData::den);
}

} // verus!
