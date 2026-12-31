//! What the two passes of `uses` show, in the core's words: the table of a plan (`plan_noted`)
//! gives `host_buffer_users` and `host_buffer_one_use` of each buffer, and the launches' arguments
//! give `launch_off_inboxes`.
use super::*;

verus! {

/// A plan and its table, with all that the passes and `check_plan_host_static` show of them.
#[verifier::opaque]
spec fn table_of(d: DeploymentData, q: int, t: Seq<HostUse>) -> bool {
    &&& input_bounds_ok(d) && 0 <= q < d.plans@.len()
    &&& plan_good(d, q) && plan_noted(d, d.plans@[q], t)
}

/// Buffer `b` of plan `q` is on a host.
pub(super) open spec fn host_buffer(d: DeploymentData, q: int, b: BufferId) -> bool {
    let f = d.den().plans[q].frame;
    f.buffers.contains_key(b) && is_host(d.den().devices, buffer_device(f, b))
}

proof fn lemma_side(d: DeploymentData, e: EventData)
    ensures
        host_run(d.den(), e.den()) <==> side(d, e) == Some(true),
        driver_copy(d.den(), e.den()) <==> side(d, e) == Some(false),
        side(d, e) is Some ==> e.den().launches[0].device == DeviceId(e.launches@[0].device as nat),
{
    lemma_event_den(e);
    if e.launches@.len() == 1 {
        lemma_launch_den(e.launches@[0]);
        assert(e.den().launches[0] == e.launches@[0].den());
    }
}

/// A host buffer is in the plan data's list, and is not off the hosts.
pub(super) proof fn lemma_listed(d: DeploymentData, q: int, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        host_buffer(d, q, b),
    ensures
        b.0 < d.plans@[q].frame.buffers@.len() <= u64::MAX,
        !off_host(d, d.plans@[q].frame, BufferIx(b.0 as u64)),
{
    let f = d.plans@[q].frame;
    lemma_plan_den(d.plans@[q]);
    assert(b.0 < f.buffers@.len()) by {
        reveal(FrameData::den);
    }
    assert(f.buffers.len() == f.buffers@.len());
    if off_host(d, f, BufferIx(b.0 as u64)) {
        lemma_buffer(d, q, b.0 as int);
    }
}

/// Event `(u, j)` of the plan, as data.
pub(super) proof fn lemma_event_here(d: DeploymentData, q: int, u: int, j: int)
    requires
        input_bounds_ok(d),
        plan_good(d, q),
        0 <= q < d.plans@.len(),
        plan_event(d.den(), q as nat, u, j),
    ensures
        ({
            let p = d.plans@[q];
            let k = d.contracts@[p.units@[u].contract.0 as int];
            &&& 0 <= u < p.units@.len() && p.units@[u].contract.0 < d.contracts@.len() && 0 <= j
                < k.events@.len()
            &&& contract_of(d.den(), q as nat, u).events[j] == event_at(d, p, u, j).den()
            &&& event_good(d, p.frame, event_at(d, p, u, j))
        }),
{
    lemma_plan_den(d.plans@[q]);
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    assert(contract_good(d, d.plans@[q].frame, k)) by {
        reveal(plan_good);
    }
    reveal(contract_good);
    assert(k.events@[j] == event_at(d, d.plans@[q], u, j));
}

/// A buffer that the event moves is one it touches.
proof fn lemma_moves(e: EventData, b: BufferId)
    requires
        b.0 <= u64::MAX,
        moves(e, BufferIx(b.0 as u64)),
    ensures
        event_touches(e.den(), b),
{
    lemma_event_den(e);
    let x = BufferIx(b.0 as u64);
    if exists|i: int| 0 <= i < e.reads@.len() && in_cells((#[trigger] e.reads@[i]).cells@, x) {
        let i = choose|i: int|
            0 <= i < e.reads@.len() && in_cells((#[trigger] e.reads@[i]).cells@, x);
        let v = e.reads@[i];
        let k = choose|k: int| 0 <= k < v.cells@.len() && (#[trigger] v.cells@[k]).buffer == x;
        reveal(ViewData::den);
        assert(e.den().reads[i] == v.den());
        assert(v.den().cells[k] == v.cells@[k].den());
        assert(cells_touch(v.den().cells, b));
        assert(view_touches(e.den().reads[i], b));
    } else {
        let i = choose|i: int|
            0 <= i < e.writes@.len() && in_cells((#[trigger] e.writes@[i]).write_units@, x);
        let k = choose|k: int|
            0 <= k < e.writes@[i].write_units@.len() && (
            #[trigger] e.writes@[i].write_units@[k]).buffer == x;
        lemma_writes_buffer(e, i, k, b);
    }
}

/// A term that loads a word of host buffer `b`, when the event moves each host buffer its terms
/// name.
proof fn lemma_term_own(d: DeploymentData, q: int, e: EventData, a: AffineData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        host_buffer(d, q, b),
        words_own(d, d.plans@[q].frame, e, a),
        affine_uses_buffer(a.den(), b),
    ensures
        event_touches(e.den(), b),
{
    lemma_listed(d, q, b);
    let k = choose|k: int|
        0 <= k < a.den().words.len() && (#[trigger] a.den().words[k]).1.buffer == b;
    assert(a.den().words[k].1 == a.words@[k].1.den());
    assert(a.words@[k].1.buffer == BufferIx(b.0 as u64));
    lemma_moves(e, b);
}

/// The same of a guarded term.
proof fn lemma_family_own(
    d: DeploymentData,
    q: int,
    e: EventData,
    gs: Seq<AffineData>,
    v: AffineData,
    b: BufferId,
)
    requires
        0 <= q < d.plans@.len(),
        host_buffer(d, q, b),
        terms_own(d, d.plans@[q].frame, e, gs),
        words_own(d, d.plans@[q].frame, e, v),
        affine_uses_buffer(v.den(), b) || exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
    ensures
        event_touches(e.den(), b),
{
    if affine_uses_buffer(v.den(), b) {
        lemma_term_own(d, q, e, v, b);
    } else {
        let k = choose|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b);
        assert(words_own(d, d.plans@[q].frame, e, gs[k]));
        lemma_term_own(d, q, e, gs[k], b);
    }
}

/// An event that states a fact about a host buffer reads or writes it.
proof fn lemma_states(d: DeploymentData, q: int, t: Seq<HostUse>, e: EventData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        event_good(d, d.plans@[q].frame, e),
        event_noted(d, d.plans@[q].frame, t, e),
        host_buffer(d, q, b),
        event_states(e.den(), b),
    ensures
        event_touches(e.den(), b),
{
    lemma_event_den(e);
    let (c, f) = (e.den(), d.plans@[q].frame);
    if exists|k: int| 0 <= k < c.int_pre.len() && fact_loads(#[trigger] c.int_pre[k], b) {
        let k = choose|k: int| 0 <= k < c.int_pre.len() && fact_loads(#[trigger] c.int_pre[k], b);
        assert(c.int_pre[k] == e.int_pre@[k].den());
        assert(fact_off(d, f, e.int_pre@[k])) by {
            reveal(event_good);
        }
        lemma_fact_off(d, q, e.int_pre@[k], b);
    } else {
        let k = choose|k: int| 0 <= k < c.int_post.len() && fact_loads(#[trigger] c.int_post[k], b);
        let a = e.int_post@[k];
        assert(c.int_post[k] == a.den());
        assert(fact_off(d, f, a) || fact_own(d, f, e, a)) by {
            reveal(event_noted);
        }
        if fact_off(d, f, a) {
            lemma_fact_off(d, q, a, b);
        }
        reveal(AssertData::den);
        match a {
            AssertData::Stores { .. } => {},
            AssertData::AllHold { guards, conclusion, .. } => {
                lemma_family_own(d, q, e, guards@, conclusion, b);
            },
            AssertData::Distinct { guards, value, .. } => {
                lemma_family_own(d, q, e, guards@, value, b);
            },
            AssertData::Apart { left, right } => {
                if affine_uses_buffer(left.value.den(), b) || exists|k: int|
                    0 <= k < affines_den(left.guards@).len() && affine_uses_buffer(
                        #[trigger] affines_den(left.guards@)[k],
                        b,
                    ) {
                    lemma_family_own(d, q, e, left.guards@, left.value, b);
                } else {
                    lemma_family_own(d, q, e, right.guards@, right.value, b);
                }
            },
        }
    }
}

/// Cells that touch host buffer `b`, whose offsets load no host word: one of them lies in it.
proof fn lemma_cells_touch(d: DeploymentData, q: int, cs: Seq<CellData>, b: BufferId) -> (k: int)
    requires
        0 <= q < d.plans@.len(),
        host_buffer(d, q, b),
        cells_touch(cells_den(cs), b),
        forall|k: int|
            0 <= k < cs.len() ==> words_off(d, d.plans@[q].frame, (#[trigger] cs[k]).offset),
    ensures
        0 <= k < cs.len(),
        cs[k].buffer.0 == b.0,
{
    let k = choose|k: int|
        0 <= k < cells_den(cs).len() && ((#[trigger] cells_den(cs)[k]).buffer == b
            || affine_uses_buffer(cells_den(cs)[k].offset, b));
    assert(cells_den(cs)[k] == cs[k].den());
    assert(words_off(d, d.plans@[q].frame, cs[k].offset));
    if affine_uses_buffer(cs[k].offset.den(), b) {
        lemma_loads_off(d, q, cs[k].offset, b);
    }
    k
}

/// A view that touches host buffer `b` has a cell or write unit in it, when none of its terms loads
/// a host word.
proof fn lemma_view_touch(d: DeploymentData, q: int, v: ViewData, b: BufferId) -> (r: (bool, int))
    requires
        0 <= q < d.plans@.len(),
        host_buffer(d, q, b),
        view_touches(v.den(), b),
        terms_off(d, d.plans@[q].frame, v.guards@),
        forall|k: int|
            0 <= k < v.cells@.len() ==> words_off(
                d,
                d.plans@[q].frame,
                (#[trigger] v.cells@[k]).offset,
            ),
        forall|k: int|
            0 <= k < v.write_units@.len() ==> words_off(
                d,
                d.plans@[q].frame,
                (#[trigger] v.write_units@[k]).offset,
            ),
    ensures
        r.0 ==> 0 <= r.1 < v.cells@.len() && v.cells@[r.1].buffer.0 == b.0,
        !r.0 ==> 0 <= r.1 < v.write_units@.len() && v.write_units@[r.1].buffer.0 == b.0,
{
    reveal(ViewData::den);
    if cells_touch(v.den().cells, b) {
        (true, lemma_cells_touch(d, q, v.cells@, b))
    } else if cells_touch(v.den().write_units, b) {
        (false, lemma_cells_touch(d, q, v.write_units@, b))
    } else {
        lemma_guards_loads_off(d, q, v.guards@, b);
        (true, 0)
    }
}

/// The write views' own buffer, in the core's words.
proof fn lemma_writes_buffer(e: EventData, i: int, k: int, b: BufferId)
    requires
        0 <= i < e.writes@.len(),
        0 <= k < e.writes@[i].write_units@.len(),
        e.writes@[i].write_units@[k].buffer.0 == b.0,
    ensures
        event_writes_buffer(e.den(), b),
        event_touches(e.den(), b),
{
    lemma_event_den(e);
    reveal(event_writes_buffer);
    reveal(ViewData::den);
    let v = e.den().writes[i];
    assert(v == e.writes@[i].den());
    assert(v.write_units[k] == e.writes@[i].write_units@[k].den());
    assert(coral_spec::execution::plan_verifier::cells_in(v.write_units, b));
    assert(cells_touch(v.write_units, b));
    assert(view_touches(v, b));
}

/// The table knows how an event uses a host buffer that it touches.
proof fn lemma_touched(d: DeploymentData, q: int, t: Seq<HostUse>, e: EventData, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        t.len() == d.plans@[q].frame.buffers@.len(),
        event_noted(d, d.plans@[q].frame, t, e),
        host_buffer(d, q, b),
        event_touches(e.den(), b),
    ensures
        side(d, e) matches Some(h) && flag(t, b.0 as int, h, event_writes_buffer(e.den(), b)) && (
        if h {
            host_device_of(t, b.0 as int) == Some(e.launches@[0].device)
        } else {
            &&& card_is(t, b.0 as int, e.launches@[0].device)
            &&& event_writes_buffer(e.den(), b) || goes_up(d, d.plans@[q].frame, e) || stays_in(
                t,
                b.0 as int,
            )
        }),
{
    lemma_event_den(e);
    lemma_listed(d, q, b);
    reveal(event_noted);
    let (f, c, x) = (d.plans@[q].frame, e.den(), BufferIx(b.0 as u64));
    let w = event_writes_buffer(c, b);
    if w && side(d, e) is Some {
        reveal(event_writes_buffer);
        reveal(write_noted);
        reveal(ViewData::den);
        let i = choose|i: int|
            0 <= i < c.writes.len() && coral_spec::execution::plan_verifier::cells_in(
                #[trigger] c.writes[i].write_units,
                b,
            );
        let v = e.writes@[i];
        assert(c.writes[i] == v.den());
        let k = choose|k: int|
            0 <= k < v.den().write_units.len() && (#[trigger] v.den().write_units[k]).buffer == b;
        assert(v.den().write_units[k] == v.write_units@[k].den());
        assert(v.write_units@[k].buffer == x);
    } else if exists|k: int| 0 <= k < c.reads.len() && view_touches(#[trigger] c.reads[k], b) {
        let i = choose|k: int| 0 <= k < c.reads.len() && view_touches(#[trigger] c.reads[k], b);
        let v = e.reads@[i];
        assert(c.reads[i] == v.den());
        reveal(read_noted);
        let (cell, k) = lemma_view_touch(d, q, v, b);
        assert(if cell {
            v.cells@[k].buffer == x
        } else {
            v.write_units@[k].buffer == x
        });
    } else {
        let i = choose|k: int| 0 <= k < c.writes.len() && view_touches(#[trigger] c.writes[k], b);
        let v = e.writes@[i];
        assert(c.writes[i] == v.den());
        reveal(write_noted);
        let (cell, k) = lemma_view_touch(d, q, v, b);
        if cell {
            assert(v.cells@[k].buffer == x);
            if side(d, e) is Some && in_cells(v.write_units@, x) {
                let m = choose|m: int|
                    0 <= m < v.write_units@.len() && (#[trigger] v.write_units@[m]).buffer == x;
                lemma_writes_buffer(e, i, m, b);
            }
        } else {
            assert(v.write_units@[k].buffer == x);
            lemma_writes_buffer(e, i, k, b);
        }
    }
}

/// What the table says of an event that names host buffer `b`.
proof fn lemma_named(d: DeploymentData, q: int, t: Seq<HostUse>, at: (int, int), b: BufferId)
    requires
        table_of(d, q, t),
        names_host_buffer(d.den(), q as nat, at.0, at.1, b),
    ensures
        host_buffer(d, q, b),
        ({
            let e = contract_of(d.den(), q as nat, at.0).events[at.1];
            let h = host_run(d.den(), e);
            &&& h != driver_copy(d.den(), e) && event_touches(e, b)
            &&& flag(t, b.0 as int, h, event_writes_buffer(e, b))
            &&& h ==> host_device_of(t, b.0 as int) is Some && e.launches[0].device == DeviceId(
                host_device_of(t, b.0 as int)->Some_0 as nat,
            )
            &&& !h && !event_writes_buffer(e, b) && !t[b.0 as int].stays ==> writes_device_buffer(
                d.den(),
                q as nat,
                e,
            )
            &&& !h && !t[b.0 as int].several_copy_devices ==> (t[b.0 as int].card matches Some(c)
                && e.launches[0].device == DeviceId(c as nat))
        }),
{
    reveal(table_of);
    reveal(names_host_buffer);
    let p = d.plans@[q];
    lemma_event_here(d, q, at.0, at.1);
    let e = event_at(d, p, at.0, at.1);
    lemma_side(d, e);
    assert(event_noted(d, p.frame, t, e) && t.len() == p.frame.buffers@.len()) by {
        reveal(plan_noted);
        reveal(contract_noted);
        reveal(table_true);
        let k = d.contracts@[p.units@[at.0].contract.0 as int];
        assert(contract_noted(d, p.frame, t, k));
        assert(e == k.events@[at.1]);
    }
    if event_states(e.den(), b) {
        lemma_states(d, q, t, e, b);
    }
    lemma_touched(d, q, t, e, b);
    if goes_up(d, p.frame, e) {
        lemma_goes_up(d, q, e);
    }
}

/// An event that stores into a buffer off the hosts, in the core's words.
proof fn lemma_goes_up(d: DeploymentData, q: int, e: EventData)
    requires
        0 <= q < d.plans@.len(),
        goes_up(d, d.plans@[q].frame, e),
    ensures
        writes_device_buffer(d.den(), q as nat, e.den()),
{
    let f = d.plans@[q].frame;
    let (v, k) = choose|v: int, k: int|
        0 <= v < e.writes@.len() && 0 <= k < e.writes@[v].write_units@.len() && off_host(
            d,
            f,
            (#[trigger] e.writes@[v].write_units@[k]).buffer,
        );
    let b = e.writes@[v].write_units@[k].buffer;
    lemma_writes_buffer(e, v, k, BufferId(b.0 as nat));
    lemma_buffer(d, q, b.0 as int);
    reveal(writes_device_buffer);
}

/// A writer that the table names, in the core's words.
proof fn lemma_written(d: DeploymentData, q: int, t: Seq<HostUse>, b: BufferId, host: bool)
    requires
        table_of(d, q, t),
        host_buffer(d, q, b),
        flag(t, b.0 as int, host, true),
    ensures
        host_buffer_written(d.den(), q as nat, b, host),
{
    reveal(table_of);
    lemma_listed(d, q, b);
    let p = d.plans@[q];
    let at = if host {
        t[b.0 as int].filled->Some_0
    } else {
        t[b.0 as int].landed->Some_0
    };
    assert(writer_at(d, p, at, b.0 as int, host)) by {
        reveal(plan_noted);
        reveal(table_true);
        assert(host_use_true(d, p, t[b.0 as int], b.0 as int));
    }
    reveal(writer_at);
    let (u, j, e) = (at.0 as int, at.1 as int, event_at(d, p, at.0 as int, at.1 as int));
    lemma_plan_den(p);
    lemma_unit_contract(d, q, u);
    lemma_contract_den(d.contracts@[p.units@[u].contract.0 as int]);
    assert(plan_event(d.den(), q as nat, u, j));
    assert(contract_of(d.den(), q as nat, u).events[j] == e.den());
    let i = choose|k: int|
        0 <= k < e.writes@.len() && in_cells(
            (#[trigger] e.writes@[k]).write_units@,
            BufferIx(b.0 as u64),
        );
    let k = choose|k: int|
        0 <= k < e.writes@[i].write_units@.len() && (#[trigger] e.writes@[i].write_units@[k]).buffer
            == BufferIx(b.0 as u64);
    lemma_writes_buffer(e, i, k, b);
    lemma_side(d, e);
    assert(names_host_buffer(d.den(), q as nat, u, j, b)) by {
        reveal(names_host_buffer);
    }
    reveal(host_buffer_written);
}

/// An event that the row of a copied buffer stands for names the buffer.
proof fn lemma_copied(d: DeploymentData, q: int, t: Seq<HostUse>, b: BufferId) -> (at: (int, int))
    requires
        table_of(d, q, t),
        host_buffer(d, q, b),
        flag(t, b.0 as int, false, false),
    ensures
        names_host_buffer(d.den(), q as nat, at.0, at.1, b),
{
    reveal(table_of);
    lemma_listed(d, q, b);
    let (p, x) = (d.plans@[q], BufferIx(b.0 as u64));
    let at = choose|at: (usize, usize)| #[trigger] toucher_at(d, p, at, b.0 as int, false);
    assert(toucher_at(d, p, at, b.0 as int, false)) by {
        reveal(plan_noted);
        reveal(table_true);
        assert(host_use_true(d, p, t[b.0 as int], b.0 as int));
    }
    reveal(toucher_at);
    let (u, j, e) = (at.0 as int, at.1 as int, event_at(d, p, at.0 as int, at.1 as int));
    lemma_plan_den(p);
    lemma_unit_contract(d, q, u);
    lemma_contract_den(d.contracts@[p.units@[u].contract.0 as int]);
    assert(plan_event(d.den(), q as nat, u, j));
    assert(contract_of(d.den(), q as nat, u).events[j] == e.den());
    lemma_names_cell(e, b);
    reveal(names_host_buffer);
    (u, j)
}

/// A buffer with a cell of the event's views is one that the event touches.
proof fn lemma_names_cell(e: EventData, b: BufferId)
    requires
        b.0 <= u64::MAX,
        names_cell(e, BufferIx(b.0 as u64)),
    ensures
        event_touches(e.den(), b),
{
    lemma_event_den(e);
    reveal(ViewData::den);
    let x = BufferIx(b.0 as u64);
    if exists|k: int|
        0 <= k < e.reads@.len() && (in_cells((#[trigger] e.reads@[k]).cells@, x) || in_cells(
            e.reads@[k].write_units@,
            x,
        )) {
        let i = choose|k: int|
            0 <= k < e.reads@.len() && (in_cells((#[trigger] e.reads@[k]).cells@, x) || in_cells(
                e.reads@[k].write_units@,
                x,
            ));
        let v = e.reads@[i];
        assert(e.den().reads[i] == v.den());
        if in_cells(v.cells@, x) {
            lemma_in_cells(v.cells@, b);
        } else {
            lemma_in_cells(v.write_units@, b);
        }
        assert(view_touches(e.den().reads[i], b));
    } else {
        let i = choose|k: int|
            0 <= k < e.writes@.len() && in_cells((#[trigger] e.writes@[k]).cells@, x);
        let v = e.writes@[i];
        assert(e.den().writes[i] == v.den());
        lemma_in_cells(v.cells@, b);
        assert(view_touches(e.den().writes[i], b));
    }
}

proof fn lemma_in_cells(cs: Seq<CellData>, b: BufferId)
    requires
        b.0 <= u64::MAX,
        in_cells(cs, BufferIx(b.0 as u64)),
    ensures
        cells_touch(cells_den(cs), b),
{
    let k = choose|k: int| 0 <= k < cs.len() && (#[trigger] cs[k]).buffer == BufferIx(b.0 as u64);
    assert(cells_den(cs)[k] == cs[k].den());
}

/// The size and the row of a placed buffer, in the core's words.
proof fn lemma_placed(d: DeploymentData, q: int, b: int, at: (u64, i64))
    requires
        0 <= q < d.plans@.len(),
        placed(d, d.plans@[q].frame, b, at),
    ensures
        host_buffer(d, q, BufferId(b as nat)),
        buffer_device(d.den().plans[q].frame, BufferId(b as nat)) == DeviceId(at.0 as nat),
        forall|a: Args| #[trigger]
            args_ok(d.den(), q as nat, a) ==> (buffer_span(
                a,
                d.den().plans[q].frame,
                d.den().plans[q].frame.buffers[BufferId(b as nat)],
            ) matches Some(s) && s.1 - s.0 == at.1),
{
    reveal(placed);
    lemma_buffer(d, q, b);
    lemma_plan_den(d.plans@[q]);
    let (f, g, i) = (d.plans@[q].frame, d.den().plans[q].frame, BufferId(b as nat));
    let (x, al) = (f.buffers@[b], f.allocs@[f.buffers@[b].alloc as int]);
    assert(g.buffers[i] == x.den() && g.allocs[x.den().alloc] == al.den()) by {
        reveal(FrameData::den);
    }
    let (ts, k) = (al.den().tiles, x.first as nat);
    assert(ts[k as int] == al.tiles@[k as int].den());
    assert forall|a: Args| #[trigger] args_ok(d.den(), q as nat, a) implies (buffer_span(
        a,
        g,
        g.buffers[i],
    ) matches Some(s) && s.1 - s.0 == at.1) by {
        assert(buffer_span(a, g, g.buffers[i]) is Some);
        reveal_with_fuel(tile_offset, 2);
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        assert(eval_linear(a, Seq::empty(), ts[k as int]) == Some(at.1 as int));
        assert(tile_offset(a, ts, k + 1) is Some);
    }
}

/// A buffer that the table and the frame list as one that the copies of one card alone use, in the
/// core's words.
proof fn lemma_lone(d: DeploymentData, q: int, t: Seq<HostUse>, x: Lone, out: bool)
    requires
        table_of(d, q, t),
        listed_lone(d, q, t, x, out),
    ensures
        lone(d, x, out),
{
    let (dd, b, h) = (d.den(), BufferId(x.buffer as nat), t[x.buffer as int]);
    assert(0 <= q < d.plans@.len()) by {
        reveal(table_of);
    }
    lemma_placed(d, q, x.buffer as int, (x.host_device, x.size));
    assert(copies_only(dd, q as nat, b, DeviceId(x.card as nat), out)) by {
        reveal(copies_only);
        if out {
            lemma_written(d, q, t, b, false);
            reveal(host_buffer_written);
        } else {
            let at = lemma_copied(d, q, t, b);
            assert(names_host_buffer(dd, q as nat, at.0, at.1, b));
        }
        assert forall|u: int, j: int| #[trigger] names_host_buffer(dd, q as nat, u, j, b) implies {
            let e = contract_of(dd, q as nat, u).events[j];
            driver_copy(dd, e) && e.launches[0].device == DeviceId(x.card as nat) && event_touches(
                e,
                b,
            ) && event_writes_buffer(e, b) == out && (out || writes_device_buffer(dd, q as nat, e))
        } by {
            lemma_named(d, q, t, (u, j), b);
        }
    }
    reveal(lone);
}

/// The buffers that a plan adds to a list are what the list says of them.
pub(super) proof fn lemma_all_lone(
    d: DeploymentData,
    q: int,
    t: Seq<HostUse>,
    was: Seq<Lone>,
    now: Seq<Lone>,
    out: bool,
)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        plan_good(d, q),
        plan_noted(d, d.plans@[q], t),
        all_lone(d, was, out),
        was.is_prefix_of(now),
        forall|i: int| was.len() <= i < now.len() ==> listed_lone(d, q, t, #[trigger] now[i], out),
    ensures
        all_lone(d, now, out),
{
    reveal(all_lone);
    assert(table_of(d, q, t)) by {
        reveal(table_of);
    }
    assert forall|i: int| 0 <= i < now.len() implies lone(d, #[trigger] now[i], out) by {
        if i < was.len() {
            assert(now[i] == was[i]);
        } else {
            lemma_lone(d, q, t, now[i], out);
        }
    }
}

/// **The buffer `x` is a kept source**: the readbacks of its card fill `y`, on its host row and of
/// its size.
pub(super) proof fn lemma_fits(d: DeploymentData, x: Lone, y: Lone)
    requires
        lone(d, x, false),
        lone(d, y, true),
        x.card == y.card && x.host_device == y.host_device && x.size == y.size,
        can_run(d.den(), y.plan as nat),
    ensures
        kept_source(d.den(), x.plan as nat, BufferId(x.buffer as nat)),
{
    reveal(lone);
    let (dd, b) = (d.den(), BufferId(x.buffer as nat));
    let s = ReadbackBuffer {
        dev: DeviceId(x.card as nat),
        q: y.plan as nat,
        b: BufferId(y.buffer as nat),
    };
    assert(same_size(dd, x.plan as nat, b, s.q, s.b)) by {
        reveal(same_size);
    }
    assert(copies_fit(dd, x.plan as nat, b, s)) by {
        reveal(copies_fit);
    }
    reveal(kept_source);
}

/// Once `x` is on the list too, it has the buffers up to that of `x`.
pub(super) proof fn lemma_listed_next(q: int, t: Seq<HostUse>, b: int, was: Seq<Lone>, x: Lone)
    requires
        needs_listed_below(q, t, b, was),
        x.plan == q && x.buffer == b,
    ensures
        needs_listed_below(q, t, b + 1, was.push(x)),
{
    reveal(needs_listed_below);
    let now = was.push(x);
    assert forall|y: int|
        0 <= y < b + 1 && (#[trigger] t[y]).copy_reads && t[y].filled is None implies exists|i: int|

        0 <= i < now.len() && (#[trigger] now[i]).plan == q && now[i].buffer == y by {
        if y == b {
            assert(now[was.len() as int] == x);
        } else {
            let i = choose|i: int|
                0 <= i < was.len() && (#[trigger] was[i]).plan == q && was[i].buffer == y;
            assert(now[i] == was[i]);
        }
    }
}

/// A buffer that uploads of the plan read and nothing there writes is a kept source.
proof fn lemma_needed(d: DeploymentData, q: int, t: Seq<HostUse>, needs: Seq<Lone>, b: BufferId)
    requires
        needs_listed(q, t, needs),
        all_kept(d.den(), needs),
        flag(t, b.0 as int, false, false),
        t[b.0 as int].filled is None,
    ensures
        kept_source(d.den(), q as nat, b),
{
    reveal(needs_listed_below);
    reveal(all_kept);
    let i = choose|i: int|
        0 <= i < needs.len() && (#[trigger] needs[i]).plan == q && needs[i].buffer == b.0;
    assert(BufferId(needs[i].buffer as nat) == b);
}

proof fn lemma_users(d: DeploymentData, q: int, t: Seq<HostUse>, needs: Seq<Lone>, b: BufferId)
    requires
        table_of(d, q, t),
        needs_listed(q, t, needs) && all_kept(d.den(), needs),
    ensures
        host_buffer_users(d.den(), q as nat, b),
{
    reveal(host_buffer_users);
    let dd = d.den();
    assert forall|u: int, j: int| #[trigger] names_host_buffer(dd, q as nat, u, j, b) implies {
        let e = contract_of(dd, q as nat, u).events[j];
        &&& host_run(dd, e) || driver_copy(dd, e)
        &&& event_touches(e, b)
        &&& driver_copy(dd, e) && !event_writes_buffer(e, b) ==> host_buffer_written(
            dd,
            q as nat,
            b,
            true,
        ) || kept_source(dd, q as nat, b)
    } by {
        lemma_named(d, q, t, (u, j), b);
        let h = t[b.0 as int];
        assert(one_use(h)) by {
            reveal(table_of);
            reveal(plan_noted);
        }
        if h.copy_reads && h.filled is Some {
            lemma_written(d, q, t, b, true);
        } else if h.copy_reads {
            lemma_needed(d, q, t, needs, b);
        }
    }
}

proof fn lemma_one_use(d: DeploymentData, q: int, t: Seq<HostUse>, b: BufferId)
    requires
        table_of(d, q, t),
    ensures
        host_buffer_one_use(d.den(), q as nat, b),
{
    reveal(host_buffer_one_use);
    let dd = d.den();
    assert forall|u: int, j: int, u2: int, j2: int|
        #![trigger names_host_buffer(dd, q as nat, u, j, b), names_host_buffer(dd, q as nat, u2, j2, b)]
        names_host_buffer(dd, q as nat, u, j, b) && names_host_buffer(
            dd,
            q as nat,
            u2,
            j2,
            b,
        ) implies {
        let (e, e2) = (
            contract_of(dd, q as nat, u).events[j],
            contract_of(dd, q as nat, u2).events[j2],
        );
        &&& (host_run(dd, e) <==> host_run(dd, e2)) <==> (event_writes_buffer(e, b)
            <==> event_writes_buffer(e2, b))
        &&& host_run(dd, e) && host_run(dd, e2) ==> e.launches[0].device == e2.launches[0].device
    } by {
        lemma_named(d, q, t, (u, j), b);
        lemma_named(d, q, t, (u2, j2), b);
        let h = t[b.0 as int];
        assert(one_use(h)) by {
            reveal(table_of);
            reveal(plan_noted);
        }
    }
}

/// A launch with good arguments has no pointer into an inbox.
proof fn lemma_launch(d: DeploymentData, q: int, t: Seq<HostUse>, needs: Seq<Lone>, l: LaunchData)
    requires
        table_of(d, q, t),
        needs_listed(q, t, needs) && all_kept(d.den(), needs),
        launch_good(d, d.plans@[q].frame, t, l),
    ensures
        launch_off_inboxes(d.den(), q as nat, l.den()),
{
    assert(0 <= q < d.plans@.len()) by {
        reveal(table_of);
    }
    reveal(launch_off_inboxes);
    reveal(launch_good);
    let (dd, f) = (d.den(), d.den().plans[q].frame);
    lemma_launch_den(l);
    assert(l.den().slots == l.args@.map_values(|a: ArgData| a.den())) by {
        reveal(LaunchData::den);
    }
    assert forall|i: int|
        0 <= i < l.den().slots.len() && !is_host(dd.devices, l.den().device) implies (
    #[trigger] l.den().slots[i] matches ArgSlot::Ptr { buffer, .. } ==> (f.buffers.contains_key(
        buffer,
    ) && is_host(dd.devices, buffer_device(f, buffer)) ==> host_buffer_written(
        dd,
        q as nat,
        buffer,
        true,
    ) || host_buffer_written(dd, q as nat, buffer, false) || kept_source(
        dd,
        q as nat,
        buffer,
    ))) by {
        let a = l.args@[i];
        assert(l.den().slots[i] == a.den());
        assert(arg_good(d, d.plans@[q].frame, t, a));
        if let ArgData::Ptr { buffer, .. } = a {
            let b = BufferId(buffer.0 as nat);
            if host_buffer(d, q, b) {
                assert(0 <= q < d.plans@.len() && t.len() == d.plans@[q].frame.buffers@.len()) by {
                    reveal(table_of);
                    reveal(plan_noted);
                    reveal(table_true);
                }
                lemma_listed(d, q, b);
                let h = t[b.0 as int];
                if h.filled is Some {
                    lemma_written(d, q, t, b, true);
                } else if h.landed is Some {
                    lemma_written(d, q, t, b, false);
                } else {
                    lemma_needed(d, q, t, needs, b);
                }
            }
        }
    }
}

pub(super) proof fn lemma_plan_uses(d: DeploymentData, q: int, t: Seq<HostUse>, needs: Seq<Lone>)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
        plan_good(d, q),
        plan_noted(d, d.plans@[q], t),
        needs_listed(q, t, needs) && all_kept(d.den(), needs),
        forall|u: int|
            0 <= u < d.plans@[q].units@.len() ==> contract_args_good(
                d,
                d.plans@[q].frame,
                t,
                d.contracts@[(#[trigger] d.plans@[q].units@[u]).contract.0 as int],
            ),
    ensures
        plan_uses(d.den(), q as nat),
{
    reveal(plan_uses);
    let dd = d.den();
    assert(table_of(d, q, t)) by {
        reveal(table_of);
    }
    assert forall|b: BufferId| #[trigger]
        host_buffer_users(dd, q as nat, b) && host_buffer_one_use(dd, q as nat, b) by {
        lemma_users(d, q, t, needs, b);
        lemma_one_use(d, q, t, b);
    }
    assert forall|u: int, j: int, l: int|
        #![trigger contract_of(dd, q as nat, u).events[j].launches[l]]
        plan_event(dd, q as nat, u, j) && 0 <= l < contract_of(
            dd,
            q as nat,
            u,
        ).events[j].launches.len() implies launch_off_inboxes(
        dd,
        q as nat,
        contract_of(dd, q as nat, u).events[j].launches[l],
    ) by {
        lemma_event_here(d, q, u, j);
        let p = d.plans@[q];
        let k = d.contracts@[p.units@[u].contract.0 as int];
        let e = event_at(d, p, u, j);
        lemma_event_den(e);
        assert(contract_args_good(d, p.frame, t, k));
        assert(launch_good(d, p.frame, t, k.events@[j].launches@[l])) by {
            reveal(contract_args_good);
        }
        lemma_launch(d, q, t, needs, e.launches@[l]);
        assert(e.den().launches[l] == e.launches@[l].den());
    }
}

pub(super) proof fn lemma_uses(d: DeploymentData)
    requires
        forall|q: nat| q < d.plans@.len() ==> #[trigger] plan_uses(d.den(), q),
    ensures
        host_buffers_have_one_use(d.den()),
        inboxes_off_drivers(d.den()),
{
    let dd = d.den();
    assert(dd.plans.len() == d.plans@.len());
    assert(host_buffers_have_one_use(dd)) by {
        reveal(host_buffers_have_one_use);
        assert forall|q: nat, b: BufferId| q < dd.plans.len() implies #[trigger] host_buffer_users(
            dd,
            q,
            b,
        ) && host_buffer_one_use(dd, q, b) by {
            assert(plan_uses(dd, q));
            reveal(plan_uses);
        }
    }
    assert(inboxes_off_drivers(dd)) by {
        reveal(inboxes_off_drivers);
        reveal(plan_uses);
        assert forall|q: nat, u: int, j: int, l: int|
            #![trigger contract_of(dd, q, u).events[j].launches[l]]
            q < dd.plans.len() && plan_event(dd, q, u, j) && 0 <= l < contract_of(
                dd,
                q,
                u,
            ).events[j].launches.len() implies launch_off_inboxes(
            dd,
            q,
            contract_of(dd, q, u).events[j].launches[l],
        ) by {
            assert(plan_uses(dd, q));
        }
    }
}

} // verus!
