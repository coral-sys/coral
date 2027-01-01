//! **The block table's channel in a GPU's log, from a submission** (`lemma_table_channel`). A step
//! first sends the records of its updates, one table after the other. Each such record is a run of
//! whole rows of a table. Then it sends the token record that reads the tables.
//!
//! The updates are the noted ones, followed by this step's (`log_from`), and each starts from the
//! words of the one before. Each run was sent by its own record (`lemma_runs_sent`), and each
//! record of an update plan sent a run of some table (`lemma_update_by`). Together they give what
//! the walk over the log rests on (`lemma_walk_ground`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use vstd::prelude::*;

pub(in crate::execution_state) mod noted;
pub(in crate::execution_state) mod passed;
pub(in crate::execution_state) mod past;

verus! {

/// Update plan `on.0` sent run `run` by record `q`, and its copy `on.1` is for the table's buffer
/// `b`.
spec fn sent_on<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    b: BufferIx,
    q: int,
    of: (TableRun, Seq<u32>),
    on: (int, int),
) -> bool {
    let u = p.update@[ti][on.0];
    sent_by(ti, p, r, q, (on.0, of.0), of.1) && 0 <= on.1 < u.copies@.len() && u.copies@[on.1].dst
        == b
}

/// The upload of the copy that `sent_on` speaks of, as an occurrence.
spec fn up_of<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    b: BufferIx,
    q: int,
    of: (TableRun, Seq<u32>),
) -> EventRef {
    let on = choose|on: (int, int)| #[trigger] sent_on(ti, p, r, b, q, of, on);
    EventRef { step: q as nat, unit: p.update@[ti][on.0].copies@[on.1].upload as nat, local: 0 }
}

/// The noted updates of table `ti`, followed by this step's. The runs of this step's update are the
/// records from `fk.0` on, and token record `fk.1` follows them.
spec fn log_from<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: (PathView<B, K>, PathView<B, K>),
    r: Run,
    u: TableUpdate,
    fk: (int, int),
    b: BufferIx,
) -> TableRuns {
    let (first, k) = fk;
    let us = p.0.tables[ti].notes.0.map_values(|g: StepTableUpdate| g.update).push(u);
    let ks = p.0.tables[ti].notes.1.map_values(|n: nat| n as int).push(k);
    let fs = p.0.tables[ti].notes.2.map_values(|n: nat| n as int).push(first);
    TableRuns {
        us,
        ks,
        fs,
        width: u.width,
        len: u.after.len() as int,
        base: r.invocations[k].args.base[id_of(b)],
        up: |o: (int, int)| up_of(ti, p.1, r, b, fs[o.0] + o.1, (us[o.0].sent[o.1], us[o.0].after)),
    }
}

/// The records of a submission that matter for table `ti`: the first one of the table's own runs,
/// and the token record.
spec fn own_records<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, ti: int) -> (int, int) {
    let k0 = t.old.path.view().lists.2.len();
    ((k0 + ahead(s.c.updates(), ti)) as int, k0 + s.updates() as int)
}

/// What the session knows before the call: the plans' facts, the path, and that every record was
/// sent whole.
proof fn lemma_before<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned() && t.old.fault is None,
    ensures
        path_holds(t.old.path.view(), t.w.d, t.w.r) && written_right(t.old.written())
            && names_right(t.old.session(), t.w, t.old.path.view().lists.2.len()),
        1 <= t.old.path.view().next && t.old.path.view().next == t.old.path.view().lists.2.len()
            && t.old.path.view().sides.live(),
        ({
            let raw = t.old.path.view().opened.1.raw;
            &&& raw.den() == t.w.d && input_bounds_ok(raw) && copies_ok(raw)
                && entry_words_off_host(t.w.d)
            &&& events_touch_own_devices(t.w.d) && copy_peers_host(t.w.d)
        }),
{
    let p = t.old.path.view();
    assert(t.old.run_holds(t.w) && t.old.state_holds() && t.old.is_run(t.w));
    reveal(ExecutionState::run_holds);
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_written_right();
    t.old.lemma_raw_is_deployment();
    t.old.lemma_verified();
    t.old.lemma_readout_facts();
    t.old.lemma_copies_ok();
    reveal(ExecutionState::is_run);
    reveal(numbers_right);
    t.old.path.lemma_view_opened();
    lemma_path(p, t.w.d, t.w.r);
    lemma_state(p, t.w.d);
    lemma_listed_number(p.host, p.sides, p.lists, t.w.d);
    assert(p.opened.1.raw.den() == t.w.d && readout_facts(p.opened.1.raw)) by {
        reveal(opened_ok);
    }
}

/// Each noted token record comes before the first run of every later update. So it also comes
/// before `first`, where this step's update of the table begins.
proof fn lemma_notes_ordered<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    first: int,
    k: int,
)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && p.next <= first,
    ensures
        ({
            let ks = p.tables[ti].notes.1.map_values(|n: nat| n as int).push(k);
            let fs = p.tables[ti].notes.2.map_values(|n: nat| n as int).push(first);
            forall|h: int, l: int|
                0 <= h < l <= p.tables[ti].notes.0.len() ==> #[trigger] ks[h] < #[trigger] fs[l]
        }),
{
    let ks = p.tables[ti].notes.1.map_values(|n: nat| n as int).push(k);
    let fs = p.tables[ti].notes.2.map_values(|n: nat| n as int).push(first);
    lemma_notes_kept(p, d, ti);
    let (us, b, f) = p.tables[ti].notes;
    assert forall|h: int, l: int| 0 <= h < l <= us.len() implies #[trigger] ks[h]
        < #[trigger] fs[l] by {
        assert(ks[h] == b[h] && update_of(us[h].update));
        if l < us.len() {
            assert(fs[l] == f[l] && update_of(us[l].update));
            assert(b[l - 1] < f[l]);
            if h < l - 1 {
                assert(b[h] < b[l - 1]);
            }
        }
    }
}

/// **The updates are chained**: the noted ones by the path's invariant, and this step's because it
/// starts from the words that the last of them left.
proof fn lemma_updates_chained<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    on: (PathTables, CheckedStep, CheckedStepInvocations),
    k: int,
)
    requires
        path_state(p, d) && p.next == p.lists.2.len() && 1 <= p.next && p.sides.live(),
        build_gives((p, p), (on.0, on.0), on.1, Ok(on.2)),
        table_kept(on.0, p.sides.live(), p.tables),
        0 <= ti < p.tables.len() && on.2.tables()[ti] is Some && k == p.next + all_runs(
            on.2.updates(),
        ).len(),
    ensures
        ({
            let u = on.2.tables()[ti]->Some_0.update;
            let us = p.tables[ti].notes.0.map_values(|g: StepTableUpdate| g.update).push(u);
            let ks = p.tables[ti].notes.1.map_values(|n: nat| n as int).push(k);
            let fs = p.tables[ti].notes.2.map_values(|n: nat| n as int).push(
                (p.next + ahead(on.2.updates(), ti)) as int,
            );
            &&& updates_chained(us, u.width, u.after.len() as int) && ks.len() == us.len()
                && fs.len() == us.len() && u.sent == on.2.updates()@[ti]
            &&& p.tables[ti].shape == (on.2.tables()[ti]->Some_0.rows, u.width) && u.after.len()
                == u.width * on.2.tables()[ti]->Some_0.rows
            &&& words_below(u.after, p.tables[ti].page_count)
            &&& forall|h: int, l: int| 0 <= h < l < us.len() ==> #[trigger] ks[h] < #[trigger] fs[l]
            &&& forall|h: int|
                0 <= h < us.len() ==> 0 < #[trigger] fs[h] && fs[h] + us[h].sent.len() <= ks[h] <= k
        }),
{
    let c = on.2;
    let g = c.tables()[ti]->Some_0;
    let u = g.update;
    let us = p.tables[ti].notes.0.map_values(|g: StepTableUpdate| g.update).push(u);
    let ks = p.tables[ti].notes.1.map_values(|n: nat| n as int).push(k);
    let fs = p.tables[ti].notes.2.map_values(|n: nat| n as int).push(
        (p.next + ahead(c.updates(), ti)) as int,
    );
    lemma_notes_kept(p, d, ti);
    lemma_words_sent(p, on.0, on.1, c, ti);
    lemma_update_next(p, on.0, on.1, c, ti);
    // The table's own runs end where the next table's begin, so they come before the token record.
    lemma_ahead_ends(c.updates(), ti);
    let n = p.tables[ti].notes.0.len() as int;
    assert forall|h: int| 0 <= h < us.len() implies update_of(#[trigger] us[h]) && us[h].width
        == u.width && us[h].after.len() == u.after.len() && (us[h].held <==> h > 0) && (h > 0
        ==> us[h].before == us[h - 1].after) by {
        if h < n {
            assert(us[h] == p.tables[ti].notes.0[h].update);
            if h > 0 {
                assert(us[h - 1] == p.tables[ti].notes.0[h - 1].update);
            }
        } else if n > 0 {
            assert(us[n - 1] == p.tables[ti].notes.0[n - 1].update);
        }
    }
    assert forall|h: int| 0 <= h < us.len() implies 0 < #[trigger] fs[h] && fs[h] + us[h].sent.len()
        <= ks[h] <= k by {
        if h < n {
            assert(ks[h] == p.tables[ti].notes.1[h] && fs[h] == p.tables[ti].notes.2[h] && us[h]
                == p.tables[ti].notes.0[h].update);
        }
    }
    lemma_notes_ordered(ti, p, d, (p.next + ahead(c.updates(), ti)) as int, k);
    reveal(updates_chained);
    assert(0 < u.width);
}

/// Record `q` of the list was given run `run` by update plan `x`, for every GPU's copy.
#[verifier::opaque]
spec fn given_by<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    q: int,
    x: int,
    run: TableRun,
) -> bool {
    let (rec, u) = (p.lists.0[q], p.update@[ti][x]);
    &&& 0 <= x < p.update@[ti].len() && p.lists.2[q].plan == u.plan && run.spec_row_count()
        == u.rows
    &&& frame_args(rec.frame).ints == ints_den(
        run_ints(u, p.tables[ti].shape.1, run.spec_first_row()),
    )
    &&& forall|n: int| 0 <= n < u.copies@.len() ==> inbox_has(rec, #[trigger] u.copies@[n], run)
}

/// Run `o.1` of noted update `o.0` was given to its record.
proof fn lemma_note_given<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    o: (int, int),
) -> (x: int)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len() && 0 <= o.0 < p.tables[ti].notes.0.len() && 0
            <= o.1 < p.tables[ti].notes.0[o.0].update.sent.len(),
    ensures
        given_by(
            ti,
            p,
            p.tables[ti].notes.2[o.0] + o.1,
            x,
            p.tables[ti].notes.0[o.0].update.sent[o.1],
        ),
        words_below(p.tables[ti].notes.0[o.0].update.after, p.tables[ti].page_count),
        0 <= p.tables[ti].notes.2[o.0] + o.1 < p.next,
{
    lemma_notes_kept(p, d, ti);
    lemma_notes_below(p, d, ti);
    assert(words_below(p.tables[ti].notes.0[o.0].update.after, p.tables[ti].page_count));
    let x = lemma_note_run(p, d, ti, o);
    let y = p.lists.0[p.tables[ti].notes.2[o.0] + o.1];
    let run = p.tables[ti].notes.0[o.0].update.sent[o.1];
    assert forall|c: int| 0 <= c < p.update@[ti][x].copies@.len() implies inbox_has(
        y,
        #[trigger] p.update@[ti][x].copies@[c],
        run,
    ) by {
        assert(taken_whole(y, p.update@[ti][x].copies@[c].inbox, run.spec_bytes()));
        reveal(inbox_has);
    }
    reveal(given_by);
    x
}

/// Run `i` of this step's update was given to its record, `k + i`.
proof fn lemma_step_given<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    runs: Seq<TableRun>,
    k: int,
    i: int,
) -> (x: int)
    requires
        runs_given(p.update@[ti], p.tables[ti].shape.1, runs, (p.lists.0, p.lists.2), k),
        0 <= i < runs.len() && k + i < p.lists.2.len(),
    ensures
        given_by(ti, p, k + i, x, runs[i]),
{
    let x = lemma_run_opened(
        p.update@[ti],
        p.tables[ti].shape.1,
        runs,
        (p.lists.0, p.lists.2),
        k,
        i,
    );
    let (y, u) = (p.lists.0[k + i], p.update@[ti][x]);
    assert forall|c: int| 0 <= c < u.copies@.len() implies inbox_has(
        y,
        #[trigger] u.copies@[c],
        runs[i],
    ) by {
        let z = lemma_part_given(y.frame, y.ws, u.copies@[c].inbox, runs[i].spec_bytes());
        reveal(inbox_has);
    }
    reveal(given_by);
    x
}

/// A record that was given a run and was sent whole did send the run, and its plan has a copy for
/// the table's buffer `b`.
proof fn lemma_given_sent<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    b: BufferIx,
    q: int,
    on: (int, TableRun, Seq<u32>),
) -> (y: (int, int))
    requires
        path_holds(p, d, r) && path_state(p, d) && 0 <= q < p.lists.0.len()
            && p.lists.0[q].placed.len() == p.lists.0[q].ws.len(),
        given_by(ti, p, q, on.0, on.1) && 0 <= ti < p.tables.len() && is_table(
            rows_of(p.update@[ti], Some(p.tables[ti].shape)),
            b,
        ),
        0 <= on.1.spec_first_row() && on.1.spec_first_row() + on.1.spec_row_count()
            <= p.tables[ti].shape.0,
        on.1.spec_bytes().len() == 4 * (p.tables[ti].shape.1 * on.1.spec_row_count()),
        run_right(on.1, p.tables[ti].shape.1, on.2) && words_below(on.2, p.tables[ti].page_count),
    ensures
        sent_on(ti, p, r, b, q, (on.1, on.2), y),
{
    lemma_record_args(p, d, r, q);
    lemma_table_state(ti, p, d);
    reveal(given_by);
    assert(sent_by(ti, p, r, q, (on.0, on.1), on.2));
    let c = lemma_copy_of(
        p.opened.1.raw,
        p.update@[ti],
        p.opened.1.load_plan as usize,
        p.tables[ti].shape,
        b,
        on.0,
    );
    (on.0, c)
}

/// **Each run of the updates was sent by its own record**: a noted one as its note says, and this
/// step's as the submission gave it.
proof fn lemma_runs_sent<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    o: (int, int),
) -> (on: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        is_table(
            rows_of(t.old.path.view().update@[ti], Some(t.old.path.view().tables[ti].shape)),
            b,
        ),
        log_from(
            ti,
            (t.old.path.view(), t.new.path.view()),
            t.w2.r,
            s.c.tables()[ti]->Some_0.update,
            own_records(t, s, ti),
            b,
        ).has(o),
    ensures
        ({
            let g = log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            );
            sent_on(
                ti,
                t.new.path.view(),
                t.w2.r,
                b,
                g.rec(o),
                (g.us[o.0].sent[o.1], g.us[o.0].after),
                on,
            )
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    let u = s.c.tables()[ti]->Some_0.update;
    let g = log_from(ti, (p0, p1), r, u, own_records(t, s, ti), b);
    let (q, run, after) = (g.rec(o), g.us[o.0].sent[o.1], g.us[o.0].after);
    lemma_submission_ground(t, s);
    lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k0 + s.updates());
    lemma_lists_len(p1, d, r);
    lemma_later_parts(p0, p1);
    lemma_table_later(p0.tables, p1.tables, ti);
    let size = p0.tables[ti].shape;
    assert(run_right(run, size.1, after) && after.len() == size.1 * size.0 && 0 < size.1) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[o.0]));
    }
    lemma_run_inside(run, size.1, size.0, after);
    let n = p0.tables[ti].notes.0.len() as int;
    let x = if o.0 < n {
        assert(g.us[o.0] == p0.tables[ti].notes.0[o.0].update && g.ks[o.0]
            == p0.tables[ti].notes.1[o.0] && g.fs[o.0] == p0.tables[ti].notes.2[o.0]);
        let x = lemma_note_given(ti, p0, d, o);
        lemma_before(t);
        lemma_lists_len(p0, d, t.w.r);
        assert(p1.lists.0[q] == p0.lists.0[q] && p1.lists.2[q] == p0.lists.2[q]);
        assert(given_by(ti, p1, q, x, run)) by {
            reveal(given_by);
        }
        x
    } else {
        lemma_ahead_ends(s.c.updates(), ti);
        lemma_update_given(p0.update, p0.tables, s.c.updates(), (p1.lists.0, p1.lists.2), k0, ti);
        lemma_step_given(ti, p1, s.c.updates()@[ti], k0 + ahead(s.c.updates(), ti), o.1)
    };
    assert(0 <= q < k0 + s.updates() && p1.lists.0[q].placed.len() == p1.lists.0[q].ws.len());
    lemma_given_sent(ti, p1, d, r, b, q, (x, run, after))
}

/// How the paths before and after a submission relate.
proof fn lemma_submission_ground<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        ({
            let (p0, p1) = (t.old.path.view(), t.new.path.view());
            &&& t.w2.d == t.w.d && t.old.fault is None && path_state(p0, t.w2.d) && path_state(
                p1,
                t.w2.d,
            ) && path_later(p0, p1)
            &&& p0.next == p0.lists.2.len() && 1 <= p0.next && p0.sides.live() && p1.lists.2.len()
                == p0.lists.2.len() + s.updates() + 1
            &&& build_gives((p0, p0), (s.tables.0, s.tables.0), s.g, Ok(s.c)) && table_kept(
                s.tables.0,
                p0.sides.live(),
                p0.tables,
            )
            &&& s.c.updates()@.len() == p0.tables.len() && updates_given(
                p0.update,
                p0.tables,
                s.c.updates(),
                (p1.lists.0, p1.lists.2),
                p0.lists.2.len() as int,
            )
            &&& p1.lists.2[p0.lists.2.len() + s.updates() as int].plan == s.at.plan
        }),
{
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    assert(t.w2.d == t.w.d) by {
        reveal(run_later);
    }
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    lemma_before(t);
    lemma_path(p0, t.w.d, t.w.r);
    lemma_path(p1, t.w2.d, t.w2.r);
    reveal(sent_path);
    reveal(sent_record);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, t.w2.d);
}

/// Before the call, what a record is noted as agrees with the kind of its plan.
proof fn lemma_old_kind<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: int)
    requires
        t.turned() && t.old.fault is None,
        0 <= q < t.old.path.view().lists.2.len(),
    ensures
        record_kind(t.old.kinds@[q])
            == t.old.path.view().opened.0.spec_plans()[t.old.path.view().lists.2[q].plan as int].spec_plan_invocation_kind(),
        t.old.written().kinds == t.old.kinds@,
{
    lemma_before(t);
    let (h, p) = (t.old.session(), t.old.path.view());
    let j = (p.next - 1) as nat;
    assert(kinds_opened_to(h, j)) by {
        lemma_names_right_at(h, t.w, p.lists.2.len(), j);
    }
    lemma_kinds_lines(h, j);
    assert(h.kinds == t.old.kinds@ && h.lists == p.lists && h.opened == p.opened);
}

/// **An old record of an update plan is a run of some noted update**, since every update on the
/// list was noted while the session went on. The result is the table and the update's number in its
/// notes.
proof fn lemma_noted_record<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: int) -> (at: (int, int))
    requires
        t.turned() && t.old.fault is None,
        0 <= q < t.old.path.view().lists.2.len(),
        t.old.path.view().opened.0.spec_plans()[t.old.path.view().lists.2[q].plan as int].spec_plan_invocation_kind() is Update,
    ensures
        0 <= at.0 < t.old.path.view().tables.len(),
        run_of_note(
            t.old.path.view().tables[at.0].notes,
            at.1,
            q,
            t.old.written().kinds.len() as int,
        ),
{
    let x = t.old.written();
    lemma_before(t);
    lemma_old_kind(t, q);
    assert(run_of_some(x.tables, q, x.kinds.len() as int)) by {
        assert(x.kinds[q] is Update);
        reveal(written_right);
        reveal(all_noted);
    }
    reveal(run_of_some);
    choose|t1: int, i: int|
        0 <= t1 < x.tables.len() && #[trigger] run_of_note(
            x.tables[t1].notes,
            i,
            q,
            x.kinds.len() as int,
        )
}

/// The token record runs no update plan.
proof fn lemma_token_plan<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        !is_update(t.new.path.view(), t.w2.r, t.old.path.view().lists.2.len() + s.updates() as int),
{
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    lemma_submission_ground(t, s);
    lemma_later_parts(p0, p1);
    lemma_lists_len(p1, t.w2.d, t.w2.r);
    lemma_record_args(p1, t.w2.d, t.w2.r, p0.lists.2.len() + s.updates() as int);
    assert(record_kind(s.kind)
        == p0.opened.0.spec_plans()[s.at.plan as int].spec_plan_invocation_kind() && (
    s.kind is Tokens || s.kind is OneRequest)) by {
        reveal(sent_record);
    }
}

/// Record `q` is one of this step's updates.
proof fn lemma_update_by_step<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, q: int) -> (w: (
    int,
    int,
    int,
))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        t.old.path.view().lists.2.len() <= q < t.old.path.view().lists.2.len() + s.updates(),
        is_update(t.new.path.view(), t.w2.r, q),
    ensures
        updates_by(t.new.path.view(), t.w2.r, q, w),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    lemma_submission_ground(t, s);
    lemma_before(t);
    lemma_lists_len(p1, d, r);
    lemma_record_args(p1, d, r, q);
    lemma_frame_ints(p1, d, r, q);
    lemma_later_parts(p0, p1);
    let y = lemma_run_from(s.c.updates(), s.c.updates()@.len() as int, q - k0);
    lemma_update_given(p0.update, p0.tables, s.c.updates(), (p1.lists.0, p1.lists.2), k0, y.0);
    let z = lemma_run_opened(
        p0.update@[y.0],
        p0.tables[y.0].shape.1,
        s.c.updates()@[y.0],
        (p1.lists.0, p1.lists.2),
        k0 + ahead(s.c.updates(), y.0),
        y.1,
    );
    lemma_words_sent(p0, s.tables.0, s.g, s.c, y.0);
    lemma_table_later(p0.tables, p1.tables, y.0);
    let (run, g) = (s.c.updates()@[y.0][y.1], s.c.tables()[y.0]->Some_0);
    assert(s.c.tables()[y.0] is Some && run_right(run, g.update.width, g.update.after)) by {
        reveal(step_checked);
        assert(table_checked(s.c.record().made(), y.0, s.c.updates()@[y.0], s.c.tables()[y.0]));
        reveal(table_checked);
        reveal(update_of);
        assert(g.update.sent[y.1] == run);
    }
    lemma_run_inside(run, g.update.width, g.rows, g.update.after);
    (y.0, z, run.spec_first_row())
}

/// Record `q` was on the list before this step: it sent a run of a noted update.
proof fn lemma_update_by_note<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, q: int) -> (w: (
    int,
    int,
    int,
))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        0 < q < t.old.path.view().lists.2.len(),
        is_update(t.new.path.view(), t.w2.r, q),
    ensures
        updates_by(t.new.path.view(), t.w2.r, q, w),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    lemma_submission_ground(t, s);
    lemma_before(t);
    lemma_lists_len(p1, d, r);
    lemma_record_args(p1, d, r, q);
    lemma_frame_ints(p1, d, r, q);
    lemma_later_parts(p0, p1);
    lemma_lists_len(p0, d, t.w.r);
    assert(p1.lists.2[q] == p0.lists.2[q] && p1.lists.0[q] == p0.lists.0[q]);
    let (t1, i) = lemma_noted_record(t, q);
    let j = q - p0.tables[t1].notes.2[i];
    let z = lemma_note_run(p0, d, t1, (i, j));
    lemma_table_later(p0.tables, p1.tables, t1);
    (t1, z, p0.tables[t1].notes.0[i].update.sent[j].spec_first_row())
}

/// **A record of an update plan sends a run of some table**: of a noted update, since every update
/// on the list was noted while the session went on, or of one of this step's.
proof fn lemma_update_by<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, q: int) -> (w: (
    int,
    int,
    int,
))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        0 < q <= t.old.path.view().lists.2.len() + s.updates(),
        is_update(t.new.path.view(), t.w2.r, q),
    ensures
        updates_by(t.new.path.view(), t.w2.r, q, w),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    if q == k0 + s.updates() {
        lemma_submission_ground(t, s);
        lemma_token_plan(t, s);
        (0, 0, 0)
    } else if q >= k0 {
        lemma_update_by_step(t, s, q)
    } else {
        lemma_update_by_note(t, s, q)
    }
}

/// **A record that runs an update plan of table `ti` sent one of the table's runs**: a noted one,
/// since every update on the list was noted while the session went on, or one of this step's.
proof fn lemma_updates_listed<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    q: int,
) -> (o: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        0 < q <= t.old.path.view().lists.2.len() + s.updates(),
        sends_runs(ti, t.new.path.view(), t.w2.r, q),
    ensures
        ({
            let g = log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            );
            g.has(o) && g.rec(o) == q
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    let k = k0 + s.updates();
    if q == k {
        lemma_submission_ground(t, s);
        lemma_lists_len(p1, d, r);
        lemma_record_args(p1, d, r, q);
        lemma_later_parts(p0, p1);
        lemma_table_later(p0.tables, p1.tables, ti);
        lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k);
        lemma_token_plan(t, s);
        lemma_notes_kept(p1, d, ti);
        (0, 0)
    } else if q >= k0 {
        lemma_listed_step(ti, t, s, b, q)
    } else {
        lemma_listed_note(ti, t, s, b, q)
    }
}

/// One of this step's records that runs an update plan of table `ti` sent one of the step's
/// runs of the table.
proof fn lemma_listed_step<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    q: int,
) -> (o: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        0 < q <= t.old.path.view().lists.2.len() + s.updates(),
        sends_runs(ti, t.new.path.view(), t.w2.r, q),
        t.old.path.view().lists.2.len() <= q < t.old.path.view().lists.2.len() + s.updates(),
    ensures
        ({
            let g = log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            );
            g.has(o) && g.rec(o) == q
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    let k = k0 + s.updates();
    let g = log_from(ti, (p0, p1), r, s.c.tables()[ti]->Some_0.update, own_records(t, s, ti), b);
    let n = p0.tables[ti].notes.0.len() as int;
    lemma_submission_ground(t, s);
    lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k);
    lemma_lists_len(p1, d, r);
    lemma_record_args(p1, d, r, q);
    lemma_later_parts(p0, p1);
    lemma_table_later(p0.tables, p1.tables, ti);
    // One of this step's records: it is a run of some table, and by its plan of this one.
    let y = lemma_run_from(s.c.updates(), s.c.updates()@.len() as int, q - k0);
    lemma_update_given(p0.update, p0.tables, s.c.updates(), (p1.lists.0, p1.lists.2), k0, y.0);
    let z = lemma_run_opened(
        p0.update@[y.0],
        p0.tables[y.0].shape.1,
        s.c.updates()@[y.0],
        (p1.lists.0, p1.lists.2),
        k0 + ahead(s.c.updates(), y.0),
        y.1,
    );
    let z1 = choose|z1: int|
        0 <= z1 < p1.update@[ti].len() && (#[trigger] p1.update@[ti][z1]).plan
            == r.invocations[q].plan;
    if y.0 != ti {
        lemma_plans_apart(p0, d, (ti, z1), (y.0, z));
    }
    assert(g.us[n].sent == s.c.updates()@[ti]);
    (n, y.1)
}

/// A noted record that runs an update plan of table `ti` sent one of the noted runs of the table.
proof fn lemma_listed_note<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    q: int,
) -> (o: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        0 < q <= t.old.path.view().lists.2.len() + s.updates(),
        sends_runs(ti, t.new.path.view(), t.w2.r, q),
        q < t.old.path.view().lists.2.len(),
    ensures
        ({
            let g = log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            );
            g.has(o) && g.rec(o) == q
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k0 = p0.lists.2.len() as int;
    let k = k0 + s.updates();
    let g = log_from(ti, (p0, p1), r, s.c.tables()[ti]->Some_0.update, own_records(t, s, ti), b);
    let n = p0.tables[ti].notes.0.len() as int;
    lemma_submission_ground(t, s);
    lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k);
    lemma_lists_len(p1, d, r);
    lemma_record_args(p1, d, r, q);
    lemma_later_parts(p0, p1);
    lemma_table_later(p0.tables, p1.tables, ti);
    assert(p1.lists.2[q] == p0.lists.2[q]);
    assert(is_update(p1, r, q)) by {
        lemma_notes_kept(p1, d, ti);
    }
    lemma_notes_kept(p0, d, ti);
    let (t1, i) = lemma_noted_record(t, q);
    if t1 != ti {
        let z = lemma_note_run(p0, d, t1, (i, q - p0.tables[t1].notes.2[i]));
        let z1 = choose|z1: int|
            0 <= z1 < p1.update@[ti].len() && (#[trigger] p1.update@[ti][z1]).plan
                == r.invocations[q].plan;
        lemma_plans_apart(p0, d, (ti, z1), (t1, z));
    }
    assert(g.us[i] == p0.tables[ti].notes.0[i].update && g.ks[i] == p0.tables[ti].notes.1[i]
        && g.fs[i] == p0.tables[ti].notes.2[i]);
    (i, q - p0.tables[ti].notes.2[i])
}

/// **The table is at one place in every record.** `q0`: a record that sends a run, whose plan says
/// how long the table is.
proof fn lemma_one_place<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    b: BufferIx,
    on: (int, int, int),
    q: int,
)
    requires
        path_holds(p, d, r) && p.opened.1.raw.den() == d && kept_stated(p.opened.1.raw)
            && entry_words_off_host(d),
        table_read(p.opened.1.raw, b),
        0 <= on.0 < r.invocations.len() && 0 <= q < r.invocations.len(),
        0 <= on.1 < p.update@[ti].len() && r.invocations[on.0].plan == p.update@[ti][on.1].plan && 0
            <= ti < p.tables.len(),
        0 <= on.2 < p.update@[ti][on.1].copies@.len() && p.update@[ti][on.1].copies@[on.2].dst == b,
    ensures
        ({
            let (s0, s1) = (r.invocations[on.0], r.invocations[q]);
            &&& s1.args.base.contains_key(id_of(b)) && s1.args.base[id_of(b)] == s0.args.base[id_of(
                b,
            )]
            &&& buffer_bytes(s1.args, d.plans[s1.plan as int].frame, id_of(b)) == byte_range(
                s1.args.base[id_of(b)],
                (4 * (p.tables[ti].shape.1 * p.tables[ti].shape.0)) as nat,
            )
        }),
{
    let (raw, size) = (p.opened.1.raw, p.tables[ti].shape);
    let s0 = r.invocations[on.0];
    lemma_lists_len(p, d, r);
    lemma_record_args(p, d, r, on.0);
    lemma_path(p, d, r);
    lemma_plan_copy(ti, p, d, (on.1, on.2));
    lemma_const_bytes(raw, s0.plan, s0.args, b.0, 4 * (size.1 * size.0));
    reveal(table_read);
    let (v, z) = choose|v: int, z: int|
        0 <= v < raw.plans@.len() && #[trigger] entry_word_buffer(raw, v, z, b.0);
    lemma_homes_kept(p, d);
    lemma_entry_word_kept(
        raw,
        r,
        p.placed,
        p.homes.allocation_ranges_of_plans(),
        p.homes.at_open(),
        (v, z, b.0),
        (q, on.0),
    );
}

/// The device of an upload's entry is no host.
proof fn lemma_upload_on_gpu<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len()
            && p.lists.0[qi.0].ws[qi.1].work is Upload,
    ensures
        !is_host(d.devices, owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner)),
{
    let w = p.lists.0[qi.0].ws[qi.1];
    lemma_item_event(p, d, r, qi);
    reveal(is_upload);
    let e = event_of(d, r, occurrence(qi.0 as nat, w));
    assert(launched_on(e, owner_id(p.sides, w.owner)));
    assert(e.launches[0].device == owner_id(p.sides, w.owner));
}

/// **A submission gives what the walk over the log rests on** (`runs_logged`).
proof fn lemma_walk_ground<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    b: BufferIx,
)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        entry_sent(t, at, qi, c) && qi.0 == t.old.path.view().lists.2.len() + s.updates(),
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
        runs_logged(
            ti,
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
            at,
            b,
            log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            ),
        ),
        updates_chained(
            log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            ).us,
            s.c.tables()[ti]->Some_0.update.width,
            s.c.tables()[ti]->Some_0.update.after.len() as int,
        ),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let (k, u) = (qi.0, s.c.tables()[ti]->Some_0.update);
    let g = log_from(ti, (p0, p1), r, u, own_records(t, s, ti), b);
    lemma_submission_ground(t, s);
    lemma_before(t);
    lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k);
    lemma_later_parts(p0, p1);
    lemma_table_later(p0.tables, p1.tables, ti);
    lemma_lists_len(p1, d, r);
    assert(logs_in_order(r)) by {
        lemma_path(p1, d, r);
        lemma_state(p1, d);
        lemma_sides_in_order(&p1.sides, r);
    }
    assert(!is_host(d.devices, at.0)) by {
        reveal(upload_of);
        lemma_upload_on_gpu(p1, d, r, qi);
    }
    assert(record_pos(r, at.0, at.1, k as nat)) by {
        lemma_op_stands(r, at);
    }
    assert forall|o: (int, int)| #[trigger] g.has(o) implies exists|x: int, n: int| #[trigger]
        run_by(p1, r, OneLog { table_index: ti, buffer: b, log: g }, o, (x, n)) by {
        let y = lemma_run_named(ti, t, s, b, o);
        assert(run_by(p1, r, OneLog { table_index: ti, buffer: b, log: g }, o, (y.0, y.1)));
    }
    assert forall|q: int| 0 < q <= k && #[trigger] sends_runs(ti, p1, r, q) implies exists|
        o: (int, int),
    | #[trigger]
        g.has(o) && g.rec(o) == q by {
        let o = lemma_updates_listed(ti, t, s, b, q);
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
        lemma_place_of(ti, t, s, b, q);
        lemma_free_copies(p1, d, r, q);
        if is_update(p1, r, q) {
            let w = lemma_update_by(t, s, q);
        }
    }
    reveal(runs_logged);
}

/// Run `o` by its plan and copy, as `log_from` names its upload.
proof fn lemma_run_named<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    o: (int, int),
) -> (y: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        is_table(
            rows_of(t.old.path.view().update@[ti], Some(t.old.path.view().tables[ti].shape)),
            b,
        ),
        log_from(
            ti,
            (t.old.path.view(), t.new.path.view()),
            t.w2.r,
            s.c.tables()[ti]->Some_0.update,
            own_records(t, s, ti),
            b,
        ).has(o),
    ensures
        ({
            let g = log_from(
                ti,
                (t.old.path.view(), t.new.path.view()),
                t.w2.r,
                s.c.tables()[ti]->Some_0.update,
                own_records(t, s, ti),
                b,
            );
            run_by(t.new.path.view(), t.w2.r, OneLog { table_index: ti, buffer: b, log: g }, o, y)
        }),
{
    let (p1, r) = (t.new.path.view(), t.w2.r);
    let g = log_from(
        ti,
        (t.old.path.view(), p1),
        r,
        s.c.tables()[ti]->Some_0.update,
        own_records(t, s, ti),
        b,
    );
    let on = lemma_runs_sent(ti, t, s, b, o);
    let of = (g.us[o.0].sent[o.1], g.us[o.0].after);
    assert(sent_on(ti, p1, r, b, g.rec(o), of, on));
    let y = choose|y: (int, int)| #[trigger] sent_on(ti, p1, r, b, g.rec(o), of, y);
    assert((g.up)(o) == up_of(ti, p1, r, b, g.rec(o), of));
    y
}

/// Record `q` has the table where the token record has it: both have it where the first run's
/// record does.
proof fn lemma_place_of<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    b: BufferIx,
    q: int,
)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        is_table(
            rows_of(t.old.path.view().update@[ti], Some(t.old.path.view().tables[ti].shape)),
            b,
        ),
        kept_stated(t.old.path.view().opened.1.raw) && table_read(
            t.old.path.view().opened.1.raw,
            b,
        ),
        0 < q <= t.old.path.view().lists.2.len() + s.updates(),
    ensures
        ({
            let (d, r, u) = (t.w2.d, t.w2.r, s.c.tables()[ti]->Some_0.update);
            let base = r.invocations[t.old.path.view().lists.2.len()
                + s.updates() as int].args.base[id_of(b)];
            &&& r.invocations[q].args.base.contains_key(id_of(b))
                && r.invocations[q].args.base[id_of(b)] == base
            &&& buffer_bytes(
                r.invocations[q].args,
                d.plans[r.invocations[q].plan as int].frame,
                id_of(b),
            ) == byte_range(base, (4 * u.after.len()) as nat)
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let k = p0.lists.2.len() + s.updates() as int;
    let g = log_from(ti, (p0, p1), r, s.c.tables()[ti]->Some_0.update, own_records(t, s, ti), b);
    lemma_submission_ground(t, s);
    lemma_before(t);
    lemma_updates_chained(ti, p0, d, (s.tables.0, s.g, s.c), k);
    lemma_later_parts(p0, p1);
    lemma_table_later(p0.tables, p1.tables, ti);
    lemma_lists_len(p1, d, r);
    let o = (0int, 0int);
    assert(g.has(o)) by {
        reveal(updates_chained);
        reveal(update_of);
        assert(update_of(g.us[0]) && !g.us[0].held);
    }
    let on = lemma_runs_sent(ti, t, s, b, o);
    let q0 = g.rec(o);
    assert(0 <= q0 < r.invocations.len()) by {
        assert(g.fs[0] > 0 && g.fs[0] + g.us[0].sent.len() <= g.ks[0] <= k);
    }
    lemma_one_place(ti, p1, d, r, b, (q0, on.0, on.1), k);
    lemma_one_place(ti, p1, d, r, b, (q0, on.0, on.1), q);
}

/// The copies of a record that runs no update plan ask nothing of memory. Such a record is not the
/// load either.
proof fn lemma_free_copies<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && copies_ask_none(p, d) && 0 < q < p.lists.0.len(),
    ensures
        !is_update(p, r, q) ==> copies_free(d, r, q),
{
    lemma_record_args(p, d, r, q);
    lemma_path(p, d, r);
    assert(r.invocations[q].plan != p.opened.1.load_plan) by {
        reveal(loads_first);
    }
    reveal(copies_ask_none);
    let v = r.invocations[q].plan as int;
    assert(v as nat == r.invocations[q].plan);
}

/// **The block table's channel up to the token record's copy**: its content is the words after
/// the step's update, which list the pages that the block was checked with. The table is at one
/// place in every record, and the token record's plan does not write it.
// verus-lint: allow(bytes): the table's bytes, as the channel delivers them
pub(in crate::execution_state) proof fn lemma_table_channel<
    'a,
    't,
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
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
    b: BufferIx,
) -> (ps: Seq<Patch>)
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        written_right(t.new.written()),
        entry_sent(t, at, qi, c),
        qi.0 == t.old.path.view().lists.2.len() + s.updates(),
        on_list(t, s),
        0 <= ti < t.old.path.view().tables.len() && s.c.tables()[ti] is Some,
        is_table(
            rows_of(t.old.path.view().update@[ti], Some(t.old.path.view().tables[ti].shape)),
            b,
        ),
        t.w2.r.invocations[qi.0].args.base[BufferId(b.0 as nat)].device == at.0,
        kept_stated(t.old.path.view().opened.1.raw),
        table_read(t.old.path.view().opened.1.raw, b),
        copies_ask_none(t.new.path.view(), t.w2.d),
    ensures
        ({
            let (st, words) = (t.w2.r.invocations[qi.0], s.c.tables()[ti]->0.update.after);
            let g = StagedRegion {
                gpu: at.0,
                at: st.args.base[BufferId(b.0 as nat)],
                len: (4 * words.len()) as nat,
            };
            &&& channel(t.w2.d, t.w2.r, g, at.1, ps)
            &&& content(ps, g.len) matches Some(bs) && holds_words(bs, 0, words.len() as int, words)
        }),
        ({
            let st = t.w2.r.invocations[qi.0];
            &&& st.args.base.contains_key(BufferId(b.0 as nat)) && never_written(
                t.w2.d,
                st.plan,
                BufferId(b.0 as nat),
            )
            &&& buffer_bytes(st.args, t.w2.d.plans[st.plan as int].frame, BufferId(b.0 as nat))
                == byte_range(
                st.args.base[BufferId(b.0 as nat)],
                (4 * s.c.tables()[ti]->0.update.after.len()) as nat,
            )
        }),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let (k, u) = (qi.0, s.c.tables()[ti]->Some_0.update);
    let g = log_from(ti, (p0, p1), r, u, own_records(t, s, ti), b);
    lemma_walk_ground(ti, t, s, at, qi, c, b);
    let ps = lemma_runs_channel(ti, p1, d, r, at, b, g);
    assert(g.us.last() == u && g.ks.last() == k);
    lemma_submission_ground(t, s);
    lemma_ground(ti, p1, d, r, at, b, g);
    assert(0 < k);
    lemma_place_in(p1, d, r, at, OneLog { table_index: ti, buffer: b, log: g }, k);
    lemma_token_plan(t, s);
    lemma_last_listed(ti, p1, d, r, at, b, g);
    lemma_no_update_leaves(p1, d, r, ti, b, k);
    ps
}

} // verus!
