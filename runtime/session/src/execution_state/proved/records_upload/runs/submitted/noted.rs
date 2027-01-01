//! **The block table's channel in a GPU's log, over the noted updates** (`lemma_noted_channel`):
//! up to any place where record `k` stands, the table holds the words of the last noted update
//! before `k`. A pass reads it at its copy (`passed`), and a finished token record at each of its
//! events (`serving_pages`), also on a GPU where the record has no entry.
//!
//! The walk is that of a submission (`lemma_runs_channel`), over the first `m` noted updates
//! (`noted_log`), whose last token record is `k` or before it. Record `k` stands in the place of
//! that token record: no update stands between the two, since each one on the list was noted and
//! the next noted one begins after `k`.
use super::*;
use vstd::prelude::*;

verus! {

/// The first `m` noted updates of table `ti`, up to record `k`, which takes the place of the last
/// one's token record.
pub(in super::super) closed spec fn noted_log<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    km: (int, int),
    b: BufferIx,
) -> TableRuns {
    let ((k, m), notes, size) = (km, p.tables[ti].notes, p.tables[ti].shape);
    let us = notes.0.take(m).map_values(|g: StepTableUpdate| g.update);
    let fs = notes.2.take(m).map_values(|n: nat| n as int);
    TableRuns {
        us,
        ks: notes.1.take(m).map_values(|n: nat| n as int).update(m - 1, k),
        fs,
        width: size.1,
        len: size.1 * size.0,
        base: r.invocations[k].args.base[id_of(b)],
        up: |o: (int, int)| up_of(ti, p, r, b, fs[o.0] + o.1, (us[o.0].sent[o.1], us[o.0].after)),
    }
}

/// **What the walk over the first `m` noted updates of table `ti` up to record `k` reads of a
/// session**: its path and run, the table's buffer `b`, which some plan's entry fact reads, and
/// that every record of an update plan up to `k` is a run of a noted update. The `m`-th update's
/// token record is `k` or before it, and the next noted update begins after `k`.
pub(in crate::execution_state) open spec fn noted_ground<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
) -> bool {
    let ((k, m), notes, raw) = (km, p.tables[ti].notes, p.opened.1.raw);
    &&& path_holds(p, d, r) && path_state(p, d) && raw.den() == d && input_bounds_ok(raw)
        && copies_ok(raw) && entry_words_off_host(d) && kept_stated(raw) && copies_ask_none(p, d)
    &&& events_touch_own_devices(d) && copy_peers_host(d)
    &&& 0 <= ti < p.tables.len() && is_table(rows_of(p.update@[ti], Some(p.tables[ti].shape)), b)
        && table_read(raw, b)
    &&& 0 < m <= notes.0.len() && m <= notes.1.len() && m <= notes.2.len() && notes.1[m - 1] <= k
        && (m < notes.2.len() ==> k < notes.2[m])
    &&& 0 < k < p.lists.0.len() && !is_update(p, r, k)
    &&& forall|q: int|
        0 < q <= k && #[trigger] is_update(p, r, q) ==> exists|t: int, i: int|
            0 <= t < p.tables.len() && #[trigger] run_of_note(
                p.tables[t].notes,
                i,
                q,
                p.tables[t].notes.1[i] as int,
            )
}

/// The first `m` noted updates are chained, and each run of them went out before record `k`.
pub(in super::super) proof fn lemma_notes_chained<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && 0 < km.1 <= p.tables[ti].notes.0.len()
            && p.tables[ti].notes.1[km.1 - 1] <= km.0,
    ensures
        ({
            let (g, m) = (noted_log(ti, p, r, km, b), km.1);
            &&& g.us.len() == m && g.ks.len() == m && g.fs.len() == m && g.ks.last() == km.0
                && updates_chained(g.us, g.width, g.len)
            &&& forall|h: int|
                0 <= h < m ==> #[trigger] g.us[h] == p.tables[ti].notes.0[h].update && g.fs[h]
                    == p.tables[ti].notes.2[h]
            &&& forall|h: int, l: int| 0 <= h < l < m ==> #[trigger] g.ks[h] < #[trigger] g.fs[l]
            &&& forall|h: int|
                0 <= h < m ==> 0 < #[trigger] g.fs[h] && g.fs[h] + g.us[h].sent.len() <= g.ks[h]
                    <= km.0
        }),
{
    lemma_noted_updates(ti, p, d, r, km, b);
    lemma_noted_order(ti, p, d, r, km, b);
}

/// The first `m` noted updates follow one another (`updates_chained`).
proof fn lemma_noted_updates<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && 0 < km.1 <= p.tables[ti].notes.0.len(),
    ensures
        ({
            let (g, m) = (noted_log(ti, p, r, km, b), km.1);
            &&& g.us.len() == m && g.ks.len() == m && g.fs.len() == m && g.ks.last() == km.0
                && updates_chained(g.us, g.width, g.len)
            &&& forall|h: int|
                0 <= h < m ==> #[trigger] g.us[h] == p.tables[ti].notes.0[h].update && g.fs[h]
                    == p.tables[ti].notes.2[h]
        }),
{
    let (g, m) = (noted_log(ti, p, r, km, b), km.1);
    let a = p.tables[ti].notes.0;
    lemma_notes_kept(p, d, ti);
    assert forall|h: int| 0 <= h < m implies update_of(#[trigger] g.us[h]) && g.us[h].width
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
}

/// The runs of each of the first `m` noted updates go out after the token record of the one before,
/// and before their own, which is `k` or before it.
proof fn lemma_noted_order<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && 0 < km.1 <= p.tables[ti].notes.0.len()
            && p.tables[ti].notes.1[km.1 - 1] <= km.0,
    ensures
        ({
            let (g, m) = (noted_log(ti, p, r, km, b), km.1);
            &&& forall|h: int, l: int| 0 <= h < l < m ==> #[trigger] g.ks[h] < #[trigger] g.fs[l]
            &&& forall|h: int|
                0 <= h < m ==> 0 < #[trigger] g.fs[h] && g.fs[h] + g.us[h].sent.len() <= g.ks[h]
                    <= km.0
        }),
{
    let (g, (k, m)) = (noted_log(ti, p, r, km, b), km);
    let (a, e, f) = p.tables[ti].notes;
    lemma_notes_kept(p, d, ti);
    assert forall|h: int| 0 <= h < m implies 0 < #[trigger] g.fs[h] && g.fs[h] + g.us[h].sent.len()
        <= g.ks[h] <= k by {
        assert(g.us[h] == a[h].update && g.fs[h] == f[h]);
        if h < m - 1 {
            assert(g.ks[h] == e[h] && e[h] < e[m - 1]);
        }
    }
    assert forall|h: int, l: int| 0 <= h < l < m implies #[trigger] g.ks[h]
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

/// Each run of the first `m` noted updates was sent whole by its own record, before `k`.
pub(in super::super) proof fn lemma_noted_run<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    o: (int, int),
) -> (y: (int, int))
    requires
        noted_ground(ti, p, d, r, km, b),
        noted_log(ti, p, r, km, b).has(o),
    ensures
        ({
            let g = noted_log(ti, p, r, km, b);
            run_by(p, r, OneLog { table_index: ti, buffer: b, log: g }, o, y) && 0 < g.rec(o) < km.0
        }),
{
    let g = noted_log(ti, p, r, km, b);
    lemma_notes_chained(ti, p, d, r, km, b);
    let (q, run, after, size) = (
        g.rec(o),
        g.us[o.0].sent[o.1],
        g.us[o.0].after,
        p.tables[ti].shape,
    );
    assert(run_right(run, size.1, after) && after.len() == size.1 * size.0 && 0 < size.1) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[o.0]));
    }
    lemma_run_inside(run, size.1, size.0, after);
    let x = lemma_note_given(ti, p, d, o);
    assert(0 < q < km.0);
    lemma_lists_len(p, d, r);
    assert(given_by(ti, p, q, x, run)) by {
        reveal(given_by);
    }
    let of = (run, after);
    let on = lemma_given_sent(ti, p, d, r, b, q, (x, run, after));
    assert(sent_on(ti, p, r, b, q, of, on));
    let y = choose|y: (int, int)| #[trigger] sent_on(ti, p, r, b, q, of, y);
    assert((g.up)(o) == up_of(ti, p, r, b, q, of));
    y
}

/// A record of an update plan up to `k` is a run of a noted update, of one of the first `m` since
/// the next one begins after `k`. `j`: the table and the update.
proof fn lemma_noted_at<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    q: int,
) -> (j: (int, int))
    requires
        noted_ground(ti, p, d, r, km, b),
        0 < q <= km.0 && is_update(p, r, q),
    ensures
        0 <= j.0 < p.tables.len() && run_of_note(
            p.tables[j.0].notes,
            j.1,
            q,
            p.tables[j.0].notes.1[j.1] as int,
        ),
        j.0 == ti ==> j.1 < km.1,
{
    let (t1, i) = choose|t1: int, i: int|
        0 <= t1 < p.tables.len() && #[trigger] run_of_note(
            p.tables[t1].notes,
            i,
            q,
            p.tables[t1].notes.1[i] as int,
        );
    if t1 == ti && i >= km.1 {
        let (a, e, f) = p.tables[ti].notes;
        lemma_notes_kept(p, d, ti);
        let m = km.1;
        assert(f[m] <= f[i]) by {
            if m < i {
                assert(f[m] + a[m].update.sent.len() <= e[m] && e[i - 1] < f[i]);
                if m < i - 1 {
                    assert(e[m] < e[i - 1]);
                }
            }
        }
    }
    (t1, i)
}

/// A record of an update plan of table `ti` up to `k` is a run of the walk's.
proof fn lemma_noted_listed<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    q: int,
) -> (o: (int, int))
    requires
        noted_ground(ti, p, d, r, km, b),
        0 < q <= km.0 && sends_runs(ti, p, r, q),
    ensures
        ({
            let g = noted_log(ti, p, r, km, b);
            g.has(o) && g.rec(o) == q
        }),
{
    let g = noted_log(ti, p, r, km, b);
    lemma_record_args(p, d, r, q);
    assert(is_update(p, r, q)) by {
        lemma_notes_kept(p, d, ti);
    }
    let (t1, i) = lemma_noted_at(ti, p, d, r, km, b, q);
    if t1 != ti {
        let z = lemma_note_run(p, d, t1, (i, q - p.tables[t1].notes.2[i]));
        let z1 = choose|z1: int|
            0 <= z1 < p.update@[ti].len() && (#[trigger] p.update@[ti][z1]).plan
                == r.invocations[q].plan;
        lemma_plans_apart(p, d, (ti, z1), (t1, z));
    }
    lemma_notes_chained(ti, p, d, r, km, b);
    assert(g.us[i] == p.tables[ti].notes.0[i].update && g.fs[i] == p.tables[ti].notes.2[i]);
    (i, q - p.tables[ti].notes.2[i])
}

/// Such a record sent the rows of one run, by a plan of its table.
proof fn lemma_noted_by<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    q: int,
) -> (w: (int, int, int))
    requires
        noted_ground(ti, p, d, r, km, b),
        0 < q <= km.0 && is_update(p, r, q),
    ensures
        updates_by(p, r, q, w),
{
    lemma_record_args(p, d, r, q);
    lemma_frame_ints(p, d, r, q);
    let (t1, i) = lemma_noted_at(ti, p, d, r, km, b, q);
    let j = q - p.tables[t1].notes.2[i];
    let z = lemma_note_run(p, d, t1, (i, j));
    (t1, z, p.tables[t1].notes.0[i].update.sent[j].spec_first_row())
}

/// Every record up to `k` has the table where `k` has it: each has it where the first run's record
/// does.
pub(in super::super) proof fn lemma_noted_place<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    q: int,
)
    requires
        noted_ground(ti, p, d, r, km, b),
        0 < q <= km.0,
    ensures
        ({
            let g = noted_log(ti, p, r, km, b);
            &&& r.invocations[q].args.base.contains_key(id_of(b))
                && r.invocations[q].args.base[id_of(b)] == g.base
            &&& buffer_bytes(
                r.invocations[q].args,
                d.plans[r.invocations[q].plan as int].frame,
                id_of(b),
            ) == byte_range(g.base, (4 * g.len) as nat)
        }),
{
    let g = noted_log(ti, p, r, km, b);
    lemma_notes_chained(ti, p, d, r, km, b);
    let o = (0int, 0int);
    assert(g.has(o)) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[0]) && !g.us[0].held);
    }
    let on = lemma_noted_run(ti, p, d, r, km, b, o);
    let q0 = g.rec(o);
    lemma_lists_len(p, d, r);
    lemma_one_place(ti, p, d, r, b, (q0, on.0, on.1), km.0);
    lemma_one_place(ti, p, d, r, b, (q0, on.0, on.1), q);
}

/// **The ground of the walk, up to where record `k` stands on GPU `at.0`.**
proof fn lemma_noted_walk<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    at: (DeviceId, int),
)
    requires
        noted_ground(ti, p, d, r, km, b),
        !is_host(d.devices, at.0) && record_pos(r, at.0, at.1, km.0 as nat),
        r.invocations[km.0].args.base[BufferId(b.0 as nat)].device == at.0,
    ensures
        runs_logged(ti, p, d, r, at, b, noted_log(ti, p, r, km, b)),
{
    let (g, k) = (noted_log(ti, p, r, km, b), km.0);
    lemma_notes_chained(ti, p, d, r, km, b);
    assert(r.logs.contains_key(at.0) && 0 <= at.1 <= r.logs[at.0].len()) by {
        reveal(record_pos);
    }
    assert(logs_in_order(r)) by {
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_sides_in_order(&p.sides, r);
    }
    assert forall|o: (int, int)| #[trigger] g.has(o) implies exists|x: int, n: int| #[trigger]
        run_by(p, r, OneLog { table_index: ti, buffer: b, log: g }, o, (x, n)) by {
        let y = lemma_noted_run(ti, p, d, r, km, b, o);
        assert(run_by(p, r, OneLog { table_index: ti, buffer: b, log: g }, o, (y.0, y.1)));
    }
    assert forall|q: int| 0 < q <= k && #[trigger] sends_runs(ti, p, r, q) implies exists|
        o: (int, int),
    | #[trigger]
        g.has(o) && g.rec(o) == q by {
        let o = lemma_noted_listed(ti, p, d, r, km, b, q);
    }
    assert forall|q: int| 0 < q <= k implies {
        &&& (#[trigger] r.invocations[q]).args.base.contains_key(id_of(b))
            && r.invocations[q].args.base[id_of(b)] == g.base
        &&& buffer_bytes(
            r.invocations[q].args,
            d.plans[r.invocations[q].plan as int].frame,
            id_of(b),
        ) == byte_range(g.base, (4 * g.len) as nat)
        &&& !is_update(p, r, q) ==> copies_free(d, r, q)
        &&& is_update(p, r, q) ==> exists|w: (int, int, int)| #[trigger] updates_by(p, r, q, w)
    } by {
        lemma_noted_place(ti, p, d, r, km, b, q);
        lemma_free_copies(p, d, r, q);
        if is_update(p, r, q) {
            let w = lemma_noted_by(ti, p, d, r, km, b, q);
        }
    }
    reveal(runs_logged);
}

/// **The block table's channel up to where record `k` stands on GPU `at.0`**: its content is the
/// words of the `m`-th noted update. Nothing of record `k`'s plan writes the table, and the table
/// is as long as its buffer.
// verus-lint: allow(bytes): the table's bytes, as the channel delivers them
pub(in crate::execution_state) proof fn lemma_noted_channel<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    km: (int, int),
    b: BufferIx,
    at: (DeviceId, int),
) -> (ps: Seq<Patch>)
    requires
        noted_ground(ti, p, d, r, km, b),
        !is_host(d.devices, at.0) && record_pos(r, at.0, at.1, km.0 as nat),
        r.invocations[km.0].args.base[BufferId(b.0 as nat)].device == at.0,
    ensures
        ({
            let (st, id) = (r.invocations[km.0], BufferId(b.0 as nat));
            let words = p.tables[ti].notes.0[km.1 - 1].update.after;
            let g = StagedRegion { gpu: at.0, at: st.args.base[id], len: (4 * words.len()) as nat };
            &&& channel(d, r, g, at.1, ps)
            &&& st.args.base.contains_key(id) && never_written(d, st.plan, id)
            &&& buffer_bytes(st.args, d.plans[st.plan as int].frame, id) == byte_range(
                st.args.base[id],
                (4 * words.len()) as nat,
            )
            &&& content(ps, g.len) matches Some(bs) && holds_words(bs, 0, words.len() as int, words)
        }),
{
    let (k, m) = km;
    let g = noted_log(ti, p, r, km, b);
    lemma_noted_walk(ti, p, d, r, km, b, at);
    let ps = lemma_runs_channel(ti, p, d, r, at, b, g);
    lemma_notes_chained(ti, p, d, r, km, b);
    assert(g.us.last() == p.tables[ti].notes.0[m - 1].update);
    assert(g.len == g.us.last().after.len()) by {
        reveal(updates_chained);
        assert(g.us[m - 1].after.len() == g.len);
    }
    lemma_ground(ti, p, d, r, at, b, g);
    lemma_place_in(p, d, r, at, OneLog { table_index: ti, buffer: b, log: g }, k);
    lemma_lists_len(p, d, r);
    lemma_no_update_leaves(p, d, r, ti, b, k);
    ps
}

} // verus!
