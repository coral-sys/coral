//! **The block table's words in a GPU's log, from a pass** (`lemma_table_passed`). A pass is a
//! record of a plan that only proposes. It updates no table, so what its kernels find there are the
//! words that the last noted update left, which are those of the engine's own copy.
//!
//! The walk is that of a submission (`lemma_runs_table`), over the noted updates alone
//! (`noted_log`). A submission has one update more, this step's, and its token record stands last.
//! Here the pass stands in the place of the last token record: no update stands between the two,
//! since each one on the list was noted.
use super::super::super::super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::super::super::super::passed::lemma_passed;
use super::*;
use vstd::prelude::*;

verus! {

/// The noted updates of table `ti`, up to record `k`, which takes the place of the last one's token
/// record.
spec fn noted_log<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    k: int,
    b: BufferIx,
) -> TableLog {
    let (notes, size) = (p.tables[ti].notes, p.tables[ti].shape);
    let us = notes.0.map_values(|g: StepTableUpdate| g.update);
    let fs = notes.2.map_values(|n: nat| n as int);
    TableLog {
        us,
        ks: notes.1.map_values(|n: nat| n as int).update(notes.1.len() - 1, k),
        fs,
        width: size.1,
        len: size.1 * size.0,
        base: r.invocations[k].args.base[id_of(b)],
        up: |o: (int, int)| up_of(ti, p, r, b, fs[o.0] + o.1, (us[o.0].sent[o.1], us[o.0].after)),
    }
}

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

/// The noted updates are chained, and each run of them went out before the record after them.
proof fn lemma_notes_chained<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    b: BufferIx,
)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && p.tables[ti].notes.0.len() > 0 && p.next
            <= k,
    ensures
        ({
            let g = noted_log(ti, p, r, k, b);
            let n = p.tables[ti].notes.0.len() as int;
            &&& g.us.len() == n && g.ks.len() == n && g.fs.len() == n && g.ks.last() == k
                && updates_chained(g.us, g.width, g.len)
            &&& forall|h: int|
                0 <= h < n ==> #[trigger] g.us[h] == p.tables[ti].notes.0[h].update && g.fs[h]
                    == p.tables[ti].notes.2[h]
            &&& forall|h: int, l: int| 0 <= h < l < n ==> #[trigger] g.ks[h] < #[trigger] g.fs[l]
            &&& forall|h: int|
                0 <= h < n ==> 0 < #[trigger] g.fs[h] && g.fs[h] + g.us[h].sent.len() <= g.ks[h]
                    <= k && g.fs[h] + g.us[h].sent.len() <= p.next
        }),
{
    let g = noted_log(ti, p, r, k, b);
    let (a, e, f) = p.tables[ti].notes;
    let n = a.len() as int;
    lemma_notes_kept(p, d, ti);
    assert forall|h: int| 0 <= h < n implies update_of(#[trigger] g.us[h]) && g.us[h].width
        == g.width && g.us[h].after.len() == g.len && (g.us[h].held <==> h > 0) && (h > 0
        ==> g.us[h].before == g.us[h - 1].after) by {
        assert(g.us[h] == a[h].update);
        if h > 0 {
            assert(g.us[h - 1] == a[h - 1].update);
        }
    }
    assert(0 < g.width) by {
        lemma_table_wide(ti, p, d);
    }
    reveal(updates_chained);
    assert forall|h: int| 0 <= h < n implies 0 < #[trigger] g.fs[h] && g.fs[h] + g.us[h].sent.len()
        <= g.ks[h] <= k && g.fs[h] + g.us[h].sent.len() <= p.next by {
        assert(g.us[h] == a[h].update && g.fs[h] == f[h]);
        assert(h < n - 1 ==> g.ks[h] == e[h]);
    }
    assert forall|h: int, l: int| 0 <= h < l < n implies #[trigger] g.ks[h]
        < #[trigger] g.fs[l] by {
        assert(g.ks[h] == e[h] && g.fs[l] == f[l]);
        assert(a[l].update.sent.len() >= 0 && e[l - 1] < f[l]);
        if h < l - 1 {
            assert(e[h] < e[l - 1]);
        }
    }
}

/// A row of the table has a word.
proof fn lemma_table_wide<B: Backend, K: HostKernel<B>>(ti: int, p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len(),
    ensures
        0 < p.tables[ti].shape.1,
{
    let (raw, us, size) = (p.opened.1.raw, p.update@[ti], p.tables[ti].shape);
    lemma_table_state(ti, p, d);
    assert(us.len() > 0 && update_opened(raw, us[0], size.0, size.1)) by {
        reveal(table_opened);
        reveal(updates_opened);
    }
    reveal(update_opened);
}

/// Each run of the noted updates was sent whole by its own record.
proof fn lemma_noted_run<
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
    b: BufferIx,
    o: (int, int),
) -> (y: (int, int))
    requires
        pass_ground(t, s, ti, b),
        noted_log(ti, t.new.path.view(), t.w2.r, t.old.path.view().lists.2.len() as int, b).has(o),
    ensures
        ({
            let g = noted_log(
                ti,
                t.new.path.view(),
                t.w2.r,
                t.old.path.view().lists.2.len() as int,
                b,
            );
            run_by(t.new.path.view(), t.w2.r, OneLog { table_index: ti, buffer: b, log: g }, o, y)
                && 0 < g.rec(o) < t.old.path.view().lists.2.len()
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k = p0.lists.2.len() as int;
    let g = noted_log(ti, p1, r, k, b);
    lemma_pass_ground(t, s, ti, b);
    lemma_notes_chained(ti, p0, d, r, k, b);
    let (q, run, after, size) = (
        g.rec(o),
        g.us[o.0].sent[o.1],
        g.us[o.0].after,
        p0.tables[ti].shape,
    );
    assert(g.us == noted_log(ti, p0, r, k, b).us && g.fs == noted_log(ti, p0, r, k, b).fs);
    assert(run_right(run, size.1, after) && after.len() == size.1 * size.0 && 0 < size.1) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[o.0]));
    }
    lemma_run_inside(run, size.1, size.0, after);
    let x = lemma_note_given(ti, p0, d, o);
    assert(0 < q < k);
    assert(given_by(ti, p1, q, x, run)) by {
        reveal(given_by);
    }
    let of = (run, after);
    let on = lemma_given_sent(ti, p1, d, r, b, q, (x, run, after));
    assert(sent_on(ti, p1, r, b, q, of, on));
    let y = choose|y: (int, int)| #[trigger] sent_on(ti, p1, r, b, q, of, y);
    assert((g.up)(o) == up_of(ti, p1, r, b, q, of));
    y
}

/// A record of an update plan before the pass is a run of a noted update, so it is one of the log
/// if it is of this table.
proof fn lemma_noted_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, ti: int, b: BufferIx, q: int) -> (o: (
    int,
    int,
))
    requires
        pass_ground(t, s, ti, b),
        0 < q <= t.old.path.view().lists.2.len() && sends_runs(ti, t.new.path.view(), t.w2.r, q),
    ensures
        ({
            let g = noted_log(
                ti,
                t.new.path.view(),
                t.w2.r,
                t.old.path.view().lists.2.len() as int,
                b,
            );
            g.has(o) && g.rec(o) == q
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k = p0.lists.2.len() as int;
    let g = noted_log(ti, p1, r, k, b);
    lemma_pass_ground(t, s, ti, b);
    lemma_record_args(p1, d, r, q);
    assert(is_update(p1, r, q)) by {
        lemma_notes_kept(p1, d, ti);
    }
    assert(q < k && p1.lists.2[q] == p0.lists.2[q]);
    lemma_notes_kept(p0, d, ti);
    let (t1, i) = lemma_noted_record(t, q);
    if t1 != ti {
        let z = lemma_note_run(p0, d, t1, (i, q - p0.tables[t1].notes.2[i]));
        let z1 = choose|z1: int|
            0 <= z1 < p1.update@[ti].len() && (#[trigger] p1.update@[ti][z1]).plan
                == r.invocations[q].plan;
        lemma_plans_apart(p0, d, (ti, z1), (t1, z));
    }
    assert(g.us[i] == p0.tables[ti].notes.0[i].update && g.fs[i] == p0.tables[ti].notes.2[i]);
    (i, q - p0.tables[ti].notes.2[i])
}

/// Such a record sent the rows of one run, by a plan of its table.
proof fn lemma_noted_by<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, ti: int, b: BufferIx, q: int) -> (w: (
    int,
    int,
    int,
))
    requires
        pass_ground(t, s, ti, b),
        0 < q <= t.old.path.view().lists.2.len() && is_update(t.new.path.view(), t.w2.r, q),
    ensures
        updates_by(t.new.path.view(), t.w2.r, q, w),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    lemma_pass_ground(t, s, ti, b);
    lemma_record_args(p1, d, r, q);
    lemma_frame_ints(p1, d, r, q);
    assert(q < p0.lists.2.len() && p1.lists.2[q] == p0.lists.2[q] && p1.lists.0[q]
        == p0.lists.0[q]);
    let (t1, i) = lemma_noted_record(t, q);
    let j = q - p0.tables[t1].notes.2[i];
    let z = lemma_note_run(p0, d, t1, (i, j));
    (t1, z, p0.tables[t1].notes.0[i].update.sent[j].spec_first_row())
}

/// Every record has the table where the pass has it: each has it where the first run's record does.
proof fn lemma_noted_place<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, ti: int, b: BufferIx, q: int)
    requires
        pass_ground(t, s, ti, b),
        0 < q <= t.old.path.view().lists.2.len(),
    ensures
        ({
            let (d, r) = (t.w2.d, t.w2.r);
            let g = noted_log(ti, t.new.path.view(), r, t.old.path.view().lists.2.len() as int, b);
            &&& r.invocations[q].args.base.contains_key(id_of(b))
                && r.invocations[q].args.base[id_of(b)] == g.base
            &&& buffer_bytes(
                r.invocations[q].args,
                d.plans[r.invocations[q].plan as int].frame,
                id_of(b),
            ) == byte_range(g.base, (4 * g.len) as nat)
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k = p0.lists.2.len() as int;
    let g = noted_log(ti, p1, r, k, b);
    lemma_pass_ground(t, s, ti, b);
    lemma_before(t);
    lemma_notes_chained(ti, p0, d, r, k, b);
    let o = (0int, 0int);
    assert(g.has(o)) by {
        assert(g.us == noted_log(ti, p0, r, k, b).us);
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[0]) && !g.us[0].held);
    }
    let on = lemma_noted_run(t, s, ti, b, o);
    let q0 = g.rec(o);
    lemma_one_place(ti, p1, d, r, b, (q0, on.0, on.1), k);
    lemma_one_place(ti, p1, d, r, b, (q0, on.0, on.1), q);
}

/// **The ground of the walk, from a pass.**
proof fn lemma_pass_walk<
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
        t.w2.r.invocations[qi.0].args.base[BufferId(b.0 as nat)].device == at.0,
        copies_ask_none(t.new.path.view(), t.w2.d),
    ensures
        runs_logged(
            ti,
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
            at,
            b,
            noted_log(ti, t.new.path.view(), t.w2.r, qi.0, b),
        ),
{
    let (p0, p1, d, r, k) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r, qi.0);
    let g = noted_log(ti, p1, r, k, b);
    lemma_pass_ground(t, s, ti, b);
    lemma_before(t);
    lemma_notes_chained(ti, p0, d, r, k, b);
    assert(g.us == noted_log(ti, p0, r, k, b).us && g.ks == noted_log(ti, p0, r, k, b).ks && g.fs
        == noted_log(ti, p0, r, k, b).fs);
    assert(logs_in_order(r)) by {
        lemma_path(p1, d, r);
        lemma_state(p1, d);
        lemma_sides_in_order(&p1.sides, r);
    }
    assert(!is_host(d.devices, at.0)) by {
        reveal(upload_of);
        lemma_upload_on_gpu(p1, d, r, qi);
    }
    assert forall|o: (int, int)| #[trigger] g.has(o) implies exists|x: int, n: int| #[trigger]
        run_by(p1, r, OneLog { table_index: ti, buffer: b, log: g }, o, (x, n)) by {
        let y = lemma_noted_run(t, s, ti, b, o);
        assert(run_by(p1, r, OneLog { table_index: ti, buffer: b, log: g }, o, (y.0, y.1)));
    }
    assert forall|q: int| 0 < q <= k && #[trigger] sends_runs(ti, p1, r, q) implies exists|
        o: (int, int),
    | #[trigger]
        g.has(o) && g.rec(o) == q by {
        let o = lemma_noted_listed(t, s, ti, b, q);
    }
    assert forall|q: int| 0 < q <= k implies {
        &&& (#[trigger] r.invocations[q]).args.base.contains_key(id_of(b))
            && r.invocations[q].args.base[id_of(b)] == g.base
        &&& buffer_bytes(
            r.invocations[q].args,
            d.plans[r.invocations[q].plan as int].frame,
            id_of(b),
        ) == byte_range(g.base, (4 * g.len) as nat)
        &&& !is_update(p1, r, q) ==> copies_free(d, r, q)
        &&& is_update(p1, r, q) ==> exists|w: (int, int, int)| #[trigger] updates_by(p1, r, q, w)
    } by {
        lemma_noted_place(t, s, ti, b, q);
        lemma_free_copies(p1, d, r, q);
        if is_update(p1, r, q) {
            let w = lemma_noted_by(t, s, ti, b, q);
        }
    }
    reveal(runs_logged);
}

/// **The GPU's log left the block table's words before a pass's copy**: those of the last noted
/// update, which the engine's own copy has. Nothing of the pass's plan writes the table, and it is
/// as long as its buffer.
pub(in crate::execution_state) proof fn lemma_table_passed<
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
)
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
            &&& buffer_holds_words(log_left(t.w2.d, t.w2.r, at.0, at.1), st.args, b, words)
            &&& st.args.base.contains_key(id) && never_written(t.w2.d, st.plan, id)
            &&& buffer_bytes(st.args, t.w2.d.plans[st.plan as int].frame, id) == byte_range(
                st.args.base[id],
                (4 * words.len()) as nat,
            )
        }),
{
    let (p0, p1, d, r, k) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r, qi.0);
    let g = noted_log(ti, p1, r, k, b);
    lemma_pass_walk(t, s, ti, at, qi, c, b);
    lemma_runs_table(ti, p1, d, r, at, b, g);
    lemma_pass_ground(t, s, ti, b);
    lemma_notes_chained(ti, p0, d, r, k, b);
    assert(g.us == noted_log(ti, p0, r, k, b).us && g.ks == noted_log(ti, p0, r, k, b).ks);
    let n = p0.tables[ti].notes.0.len() - 1;
    assert(g.us.last() == p0.tables[ti].notes.0[n].update && g.ks.last() == k);
    assert(g.len == g.us.last().after.len()) by {
        reveal(updates_chained);
        assert(noted_log(ti, p0, r, k, b).us[n].after.len() == g.len);
    }
    lemma_ground(ti, p1, d, r, at, b, g);
    lemma_place_in(p1, d, r, at, OneLog { table_index: ti, buffer: b, log: g }, k);
    lemma_log_words(d, r, at, g, r.invocations[k].args, b);
    lemma_last_listed(ti, p1, d, r, at, b, g);
    lemma_no_update_leaves(p1, d, r, ti, b, k);
}

} // verus!
