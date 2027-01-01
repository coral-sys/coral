//! **The block table's channel in a GPU's log, from a pass** (`lemma_pass_channel`). A pass is a
//! record of a plan that only proposes. It updates no table, so what its kernels find there are the
//! words that the last noted update left, which are those of the engine's own copy.
//!
//! The walk is the one over the noted updates (`noted::lemma_noted_channel`), all of them, up to
//! the pass's copy: no update stands between the last one and the pass, since each one on the list
//! was noted.
use super::super::super::super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::super::super::super::passed::lemma_passed;
#[cfg(verus_keep_ghost)]
use super::noted::{lemma_noted_channel, noted_ground};
use super::*;
use vstd::prelude::*;

verus! {

/// What a pass and the state before it are to each other, for the table `ti`, whose words some
/// update sent.
spec fn pass_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, ti: int, b: BufferIx) -> bool {
    let p = t.old.path.view();
    &&& t.turned() && passed_out(t, s) && s.copy is None && pass_listed(t) && t.w2.d == t.w.d
        && path_holds(t.new.path.view(), t.w2.d, t.w2.r)
    &&& 0 <= ti < p.tables.len() && p.tables[ti].notes.0.len() > 0 && is_table(
        rows_of(p.update@[ti], Some(p.tables[ti].shape)),
        b,
    )
    &&& kept_stated(p.opened.1.raw) && table_read(p.opened.1.raw, b)
}

/// What the two paths of a pass are to each other: the same tables with the same notes, and one
/// record more, of a plan that updates nothing.
proof fn lemma_pass_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, ti: int, b: BufferIx)
    requires
        pass_ground(t, s, ti, b),
    ensures
        ({
            let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
            let k = p0.lists.2.len() as int;
            &&& t.old.fault is None && path_state(p0, d) && path_state(p1, d) && path_later(p0, p1)
                && p1.tables == p0.tables && p1.update == p0.update && p1.opened == p0.opened
            &&& p0.next == k && 1 <= k && p0.sides.live() && r.invocations.len() == k + 1
                && p1.lists.0.len() == k + 1 && p1.lists.2.len() == k + 1
            &&& forall|q: int|
                0 <= q < k ==> #[trigger] p1.lists.0[q] == p0.lists.0[q] && p1.lists.2[q]
                    == p0.lists.2[q]
            &&& forall|q: int|
                0 <= q < k ==> (#[trigger] p1.lists.0[q]).placed.len() == p1.lists.0[q].ws.len()
            &&& r.invocations[k].plan == s.plan && !is_update(p1, r, k)
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k = p0.lists.2.len() as int;
    lemma_passed(t, s);
    lemma_before(t);
    lemma_path(p0, d, t.w.r);
    lemma_path(p1, d, r);
    lemma_later_parts(p0, p1);
    lemma_lists_len(p1, d, r);
    lemma_record_args(p1, d, r, k);
    assert(p1.lists.2.last() == p1.lists.2[k]);
    assert(p0.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Proposes) by {
        reveal(passed_out);
        reveal(pass_sent);
    }
}

/// **A pass gives the ground of the walk over all noted updates**, up to the pass's copy.
proof fn lemma_pass_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Passing,
    ti: int,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    b: BufferIx,
)
    requires
        pass_ground(t, s, ti, b),
        entry_sent(t, at, qi, c) && qi.0 == t.old.path.view().lists.2.len(),
        copies_ask_none(t.new.path.view(), t.w2.d),
    ensures
        noted_ground(
            ti,
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
            (qi.0, t.old.path.view().tables[ti].notes.0.len() as int),
            b,
        ),
        !is_host(t.w2.d.devices, at.0) && record_pos(t.w2.r, at.0, at.1, qi.0 as nat),
{
    let (p0, p1, d, r, k) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r, qi.0);
    lemma_pass_ground(t, s, ti, b);
    lemma_before(t);
    lemma_notes_kept(p0, d, ti);
    assert(logs_in_order(r)) by {
        lemma_path(p1, d, r);
        lemma_state(p1, d);
        lemma_sides_in_order(&p1.sides, r);
    }
    assert(!is_host(d.devices, at.0)) by {
        reveal(upload_of);
        lemma_upload_on_gpu(p1, d, r, qi);
    }
    lemma_op_stands(r, at);
    let n = p0.tables[ti].notes.0.len() - 1;
    assert(p0.tables[ti].notes.0[n].update.sent.len() >= 0 && p0.tables[ti].notes.1[n] <= k);
    assert forall|q: int| 0 < q <= k && #[trigger] is_update(p1, r, q) implies exists|
        t1: int,
        i: int,
    |
        0 <= t1 < p1.tables.len() && #[trigger] run_of_note(
            p1.tables[t1].notes,
            i,
            q,
            p1.tables[t1].notes.1[i] as int,
        ) by {
        lemma_record_args(p1, d, r, q);
        assert(q < k && p1.lists.2[q] == p0.lists.2[q]);
        let (t1, i) = lemma_noted_record(t, q);
        assert(run_of_note(p1.tables[t1].notes, i, q, p1.tables[t1].notes.1[i] as int));
    }
}

/// **The block table's channel up to a pass's copy**: its content is the words of the last noted
/// update, which the engine's own copy has. Nothing of the pass's plan writes the table, and it is
/// as long as its buffer.
// verus-lint: allow(bytes): the table's bytes, as the channel delivers them
pub(in crate::execution_state) proof fn lemma_pass_channel<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    ti: int,
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Passing,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    b: BufferIx,
) -> (ps: Seq<Patch>)
    requires
        t.turned() && passed_out(t, s) && s.copy is None && pass_listed(t) && t.w2.d == t.w.d,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        entry_sent(t, at, qi, c) && qi.0 == t.old.path.view().lists.2.len(),
        0 <= ti < t.old.path.view().tables.len() && t.old.path.view().tables[ti].notes.0.len() > 0,
        is_table(
            rows_of(t.old.path.view().update@[ti], Some(t.old.path.view().tables[ti].shape)),
            b,
        ),
        t.w2.r.invocations[qi.0].args.base[BufferId(b.0 as nat)].device == at.0,
        kept_stated(t.old.path.view().opened.1.raw) && table_read(
            t.old.path.view().opened.1.raw,
            b,
        ),
        copies_ask_none(t.new.path.view(), t.w2.d),
    ensures
        ({
            let (st, id) = (t.w2.r.invocations[qi.0], BufferId(b.0 as nat));
            let words = t.old.path.view().tables[ti].notes.0.last().update.after;
            let g = StagedRegion { gpu: at.0, at: st.args.base[id], len: (4 * words.len()) as nat };
            &&& channel(t.w2.d, t.w2.r, g, at.1, ps)
            &&& st.args.base.contains_key(id) && never_written(t.w2.d, st.plan, id)
            &&& buffer_bytes(st.args, t.w2.d.plans[st.plan as int].frame, id) == byte_range(
                st.args.base[id],
                (4 * words.len()) as nat,
            )
            &&& content(ps, g.len) matches Some(bs) && holds_words(bs, 0, words.len() as int, words)
        }),
{
    lemma_pass_noted(t, s, ti, at, qi, c, b);
    let n = t.old.path.view().tables[ti].notes.0.len() as int;
    assert(t.new.path.view().tables == t.old.path.view().tables) by {
        lemma_pass_ground(t, s, ti, b);
    }
    lemma_noted_channel(ti, t.new.path.view(), t.w2.d, t.w2.r, (qi.0, n), b, at)
}

} // verus!
