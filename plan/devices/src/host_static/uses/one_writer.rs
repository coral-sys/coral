//! **One writer a host byte** (`host_buffer_one_writer`): two events of a plan that write one host
//! byte are one event. The check refuses a second writer of a host buffer, and two host buffers on
//! one tile. The runner's choice of a slot does not matter: admitted arguments keep two buffers'
//! slots apart.
//!
//! The table of `uses` is of contracts, and one contract may run in several units; a writer here is
//! a unit and an event, so this is a pass of its own: a row a buffer for its writer, then the tile
//! runs of the host buffers, pair by pair.
use super::*;
#[cfg(verus_keep_ghost)]
use super::sound::{host_buffer, lemma_event_here, lemma_listed};
use coral_plan_ir::place::*;

verus! {

/// The refusal cause of a host buffer that two events of a plan write.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TWO_WRITERS: &'static str = "two events of a plan write one host buffer";

/// The refusal cause of two host buffers of a plan whose tile runs in one allocation overlap.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SHARED_TILES: &'static str = "two host buffers of a plan share a tile of one allocation";

/// **Two writers of one host byte in a plan are one event**: if events `e1` and `e2` (a unit and an
/// event) of plan `q` write host buffers `b1` and `b2` whose bytes at an admitted argument share a
/// byte, the events are one.
// verus-lint: allow(no-new-open-spec): the check's conclusion, read by the slots' order in the engine
#[verifier::opaque]
pub open spec fn host_buffer_one_writer(d: Deployment) -> bool {
    forall|q: nat, e1: (int, int), e2: (int, int), b1: BufferId, b2: BufferId, args: Args, x: Addr|
        #![trigger event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b1), event_writes_buffer(contract_of(d, q, e2.0).events[e2.1], b2), buffer_bytes(args, d.plans[q as int].frame, b1).contains(x), buffer_bytes(args, d.plans[q as int].frame, b2).contains(x)]
        q < d.plans.len() && plan_event(d, q, e1.0, e1.1) && plan_event(d, q, e2.0, e2.1)
            && args_ok(d, q, args) && is_host(d.devices, buffer_device(d.plans[q as int].frame, b1))
            && is_host(d.devices, buffer_device(d.plans[q as int].frame, b2))
            && event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b1) && event_writes_buffer(
            contract_of(d, q, e2.0).events[e2.1],
            b2,
        ) && buffer_bytes(args, d.plans[q as int].frame, b1).contains(x) && buffer_bytes(
            args,
            d.plans[q as int].frame,
            b2,
        ).contains(x) ==> e1 == e2
}

/// **Two host buffers of a plan share no byte** at arguments that the plan admits, whoever reads or
/// writes them: a byte that a copy reads out of one buffer is written by no event that writes
/// another.
// verus-lint: allow(no-new-open-spec): opaque: the check's second conclusion, read by the order of a host cache slot's uses
#[verifier::opaque]
pub open spec fn host_buffers_apart(d: Deployment) -> bool {
    forall|q: nat, b1: BufferId, b2: BufferId, args: Args, x: Addr|
        #![trigger args_ok(d, q, args), buffer_bytes(args, d.plans[q as int].frame, b1).contains(x), buffer_bytes(args, d.plans[q as int].frame, b2).contains(x)]
        q < d.plans.len() && args_ok(d, q, args) && on_host(d, q, b1) && on_host(d, q, b2)
            && buffer_bytes(args, d.plans[q as int].frame, b1).contains(x) && buffer_bytes(
            args,
            d.plans[q as int].frame,
            b2,
        ).contains(x) ==> b1 == b2
}

/// Plan `q` has buffer `b`, on a host.
// verus-lint: allow(no-new-open-spec): two lookups of the frame, a word of `host_buffers_apart`
pub open spec fn on_host(d: Deployment, q: nat, b: BufferId) -> bool {
    let f = d.plans[q as int].frame;
    f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b))
}

/// The writer of each buffer, as far as the pass has come.
type Writers = Seq<Option<(usize, usize)>>;

/// The table names event `at` as the writer of `b`, unless the buffer is on no host.
spec fn known(
    d: DeploymentData,
    f: FrameData,
    t: Writers,
    at: (usize, usize),
    b: BufferIx,
) -> bool {
    off_host(d, f, b) || b.0 >= t.len() || t[b.0 as int] == Some(at)
}

#[verifier::opaque]
spec fn view_known(
    d: DeploymentData,
    f: FrameData,
    t: Writers,
    at: (usize, usize),
    v: ViewData,
) -> bool {
    forall|m: int|
        0 <= m < v.write_units@.len() ==> known(d, f, t, at, (#[trigger] v.write_units@[m]).buffer)
}

#[verifier::opaque]
spec fn event_known(
    d: DeploymentData,
    f: FrameData,
    t: Writers,
    at: (usize, usize),
    e: EventData,
) -> bool {
    forall|k: int| 0 <= k < e.writes@.len() ==> view_known(d, f, t, at, #[trigger] e.writes@[k])
}

/// The table knows the writers among the events of unit `u` before event `n`.
#[verifier::opaque]
spec fn unit_known(d: DeploymentData, p: PlanData, t: Writers, u: int, n: int) -> bool {
    forall|j: int|
        0 <= j < n ==> event_known(
            d,
            p.frame,
            t,
            (u as usize, j as usize),
            #[trigger] event_at(d, p, u, j),
        )
}

/// Table `b` keeps every writer that table `a` names.
spec fn keeps(a: Writers, b: Writers) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() && a[i] is Some ==> #[trigger] b[i] == a[i]
}

/// The two buffers are not both on a host, or share no tile.
spec fn pair_apart(d: DeploymentData, f: FrameData, b1: int, b2: int) -> bool {
    let (x, y) = (f.buffers@[b1], f.buffers@[b2]);
    ||| off_host(d, f, BufferIx(b1 as u64))
    ||| off_host(d, f, BufferIx(b2 as u64))
    ||| x.alloc != y.alloc || x.first + x.count <= y.first || y.first + y.count <= x.first
}

/// The pairs of buffers with the larger one below `n` are apart.
#[verifier::opaque]
spec fn pairs_apart(d: DeploymentData, f: FrameData, n: int) -> bool {
    forall|b1: int, b2: int| 0 <= b2 < b1 < n ==> #[trigger] pair_apart(d, f, b1, b2)
}

proof fn lemma_event_keeps(
    d: DeploymentData,
    f: FrameData,
    a: Writers,
    b: Writers,
    at: (usize, usize),
    e: EventData,
    n: int,
)
    requires
        keeps(a, b),
        forall|k: int| 0 <= k < n ==> view_known(d, f, a, at, #[trigger] e.writes@[k]),
    ensures
        forall|k: int| 0 <= k < n ==> view_known(d, f, b, at, #[trigger] e.writes@[k]),
{
    assert forall|k: int| 0 <= k < n implies view_known(d, f, b, at, #[trigger] e.writes@[k]) by {
        assert(view_known(d, f, a, at, e.writes@[k]));
        reveal(view_known);
        let v = e.writes@[k];
        assert forall|m: int| 0 <= m < v.write_units@.len() implies known(
            d,
            f,
            b,
            at,
            (#[trigger] v.write_units@[m]).buffer,
        ) by {
            assert(known(d, f, a, at, v.write_units@[m].buffer));
        }
    }
}

proof fn lemma_unit_keeps(d: DeploymentData, p: PlanData, a: Writers, b: Writers, u: int, n: int)
    requires
        keeps(a, b),
        unit_known(d, p, a, u, n),
    ensures
        unit_known(d, p, b, u, n),
{
    reveal(unit_known);
    assert forall|j: int| 0 <= j < n implies event_known(
        d,
        p.frame,
        b,
        (u as usize, j as usize),
        #[trigger] event_at(d, p, u, j),
    ) by {
        let e = event_at(d, p, u, j);
        assert(event_known(d, p.frame, a, (u as usize, j as usize), e));
        reveal(event_known);
        lemma_event_keeps(d, p.frame, a, b, (u as usize, j as usize), e, e.writes@.len() as int);
    }
}

/// Note event `at` as the writer of the host buffers that `v` stores into; else a buffer with
/// another writer.
fn note_view(
    d: &DeploymentData,
    f: &FrameData,
    t: &mut Vec<Option<(usize, usize)>>,
    at: (usize, usize),
    v: &ViewData,
    steps: &mut u64,
) -> (r: Result<(), u64>)
    ensures
        keeps(old(t)@, final(t)@),
        r is Ok ==> view_known(*d, *f, final(t)@, at, *v),
{
    let mut m: usize = 0;
    while m < v.write_units.len()
        invariant
            m <= v.write_units@.len(),
            keeps(old(t)@, t@),
            forall|i: int|
                0 <= i < m ==> known(*d, *f, t@, at, (#[trigger] v.write_units@[i]).buffer),
        decreases v.write_units@.len() - m,
    {
        *steps = steps.saturating_add(1);
        let b = v.write_units[m].buffer.0;
        if b < t.len() as u64 && !check_buffer_off_host(d, f, b) {
            match t[b as usize] {
                None => t.set(b as usize, Some(at)),
                Some(w) => {
                    if w.0 != at.0 || w.1 != at.1 {
                        return Err(b);
                    }
                },
            }
        }
        m += 1;
    }
    proof {
        reveal(view_known);
    }
    Ok(())
}

/// Note the writers of unit `u`; else the event and the buffer that has another writer.
fn note_unit_writers(
    d: &DeploymentData,
    p: &PlanData,
    t: &mut Vec<Option<(usize, usize)>>,
    u: usize,
    steps: &mut u64,
) -> (r: Result<(), (usize, u64)>)
    requires
        u < p.units@.len() && p.units@[u as int].contract.0 < d.contracts@.len(),
    ensures
        keeps(old(t)@, final(t)@),
        r is Ok ==> unit_known(
            *d,
            *p,
            final(t)@,
            u as int,
            d.contracts@[p.units@[u as int].contract.0 as int].events@.len() as int,
        ),
{
    let listed = d.contracts.len();
    let c = p.units[u].contract.0 as usize;
    assert(c < listed && c as int == p.units@[u as int].contract.0 as int);
    let es = &d.contracts[c].events;
    proof {
        reveal(unit_known);
    }
    let mut j: usize = 0;
    while j < es.len()
        invariant
            *es == d.contracts@[p.units@[u as int].contract.0 as int].events,
            j <= es@.len(),
            keeps(old(t)@, t@),
            unit_known(*d, *p, t@, u as int, j as int),
        decreases es@.len() - j,
    {
        let e = &es[j];
        let ghost a = t@;
        let mut k: usize = 0;
        while k < e.writes.len()
            invariant
                k <= e.writes@.len(),
                keeps(old(t)@, t@),
                keeps(a, t@),
                forall|i: int|
                    0 <= i < k ==> view_known(*d, p.frame, t@, (u, j), #[trigger] e.writes@[i]),
            decreases e.writes@.len() - k,
        {
            let ghost b = t@;
            if let Err(x) = note_view(d, &p.frame, t, (u, j), &e.writes[k], steps) {
                return Err((j, x));
            }
            proof {
                lemma_event_keeps(*d, p.frame, b, t@, (u, j), *e, k as int);
            }
            k += 1;
        }
        proof {
            lemma_unit_keeps(*d, *p, a, t@, u as int, j as int);
            assert(event_known(*d, p.frame, t@, (u, j), *e)) by {
                reveal(event_known);
            }
            assert(event_at(*d, *p, u as int, j as int) == *e);
            reveal(unit_known);
        }
        j += 1;
    }
    Ok(())
}

/// Every two host buffers of `f` lie on tile runs that do not overlap; else a pair that does.
fn check_buffer_pairs_apart(d: &DeploymentData, f: &FrameData, steps: &mut u64) -> (r: Result<
    (),
    (usize, usize),
>)
    ensures
        r is Ok ==> pairs_apart(*d, *f, f.buffers@.len() as int),
{
    proof {
        reveal(pairs_apart);
    }
    let mut b1: usize = 0;
    while b1 < f.buffers.len()
        invariant
            b1 <= f.buffers@.len(),
            forall|i: int, k: int| 0 <= k < i < b1 ==> #[trigger] pair_apart(*d, *f, i, k),
        decreases f.buffers@.len() - b1,
    {
        *steps = steps.saturating_add(1);
        if !check_buffer_off_host(d, f, b1 as u64) {
            let mut b2: usize = 0;
            while b2 < b1
                invariant
                    b2 <= b1 < f.buffers@.len(),
                    forall|k: int| 0 <= k < b2 ==> #[trigger] pair_apart(*d, *f, b1 as int, k),
                decreases b1 - b2,
            {
                *steps = steps.saturating_add(1);
                let (x, y) = (&f.buffers[b1], &f.buffers[b2]);
                if x.alloc == y.alloc && (x.first as u128) + (x.count as u128) > y.first as u128
                    && (y.first as u128) + (y.count as u128) > x.first as u128
                    && !check_buffer_off_host(d, f, b2 as u64) {
                    return Err((b1, b2));
                }
                b2 += 1;
            }
        }
        b1 += 1;
    }
    Ok(())
}

/// Plan `q`'s part of `host_buffer_one_writer`.
#[verifier::opaque]
spec fn plan_one_writer(d: Deployment, q: nat) -> bool {
    forall|e1: (int, int), e2: (int, int), b1: BufferId, b2: BufferId, args: Args, x: Addr|
        #![trigger event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b1), event_writes_buffer(contract_of(d, q, e2.0).events[e2.1], b2), buffer_bytes(args, d.plans[q as int].frame, b1).contains(x), buffer_bytes(args, d.plans[q as int].frame, b2).contains(x)]
        plan_event(d, q, e1.0, e1.1) && plan_event(d, q, e2.0, e2.1) && args_ok(d, q, args)
            && is_host(d.devices, buffer_device(d.plans[q as int].frame, b1)) && is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b2),
        ) && event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b1) && event_writes_buffer(
            contract_of(d, q, e2.0).events[e2.1],
            b2,
        ) && buffer_bytes(args, d.plans[q as int].frame, b1).contains(x) && buffer_bytes(
            args,
            d.plans[q as int].frame,
            b2,
        ).contains(x) ==> e1 == e2
}

/// The table names the event as the writer of each host buffer that it writes.
proof fn lemma_writer_known(d: DeploymentData, q: int, t: Writers, uj: (int, int), b: BufferId)
    requires
        input_bounds_ok(d),
        plan_good(d, q),
        0 <= q < d.plans@.len(),
        t.len() == d.plans@[q].frame.buffers@.len(),
        forall|u: int|
            0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_known(
                d,
                d.plans@[q],
                t,
                u,
                d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() as int,
            ),
        plan_event(d.den(), q as nat, uj.0, uj.1),
        is_host(d.den().devices, buffer_device(d.den().plans[q].frame, b)),
        event_writes_buffer(contract_of(d.den(), q as nat, uj.0).events[uj.1], b),
    ensures
        host_buffer(d, q, b),
        b.0 < t.len() && t[b.0 as int] == Some((uj.0 as usize, uj.1 as usize)),
        0 <= uj.0 <= usize::MAX && 0 <= uj.1 <= usize::MAX,
{
    let (u, j) = uj;
    let p = d.plans@[q];
    lemma_event_here(d, q, u, j);
    let e = event_at(d, p, u, j);
    assert(unit_known(
        d,
        p,
        t,
        u,
        d.contracts@[p.units@[u].contract.0 as int].events@.len() as int,
    ));
    reveal(unit_known);
    assert(event_known(d, p.frame, t, (u as usize, j as usize), e));
    lemma_event_den(e);
    reveal(event_writes_buffer);
    reveal(ViewData::den);
    let k = choose|k: int|
        0 <= k < e.den().writes.len() && coral_spec::execution::plan_verifier::cells_in(
            #[trigger] e.den().writes[k].write_units,
            b,
        );
    assert(e.den().writes[k] == e.writes@[k].den());
    let m = choose|m: int|
        0 <= m < e.den().writes[k].write_units.len() && (
        #[trigger] e.den().writes[k].write_units[m]).buffer == b;
    assert(e.den().writes[k].write_units[m] == e.writes@[k].write_units@[m].den());
    // A good view's write units lie in listed buffers, on a device or inside their tiles.
    assert(buffer_wf(p.frame, b.0 as int)) by {
        assert(event_good(d, p.frame, e));
        reveal(event_good);
        assert(view_good(d, p.frame, e.writes@[k]));
        reveal(coral_plan_analysis::inside::view_fits);
        reveal(coral_plan_analysis::inside::cells_fit);
        assert(e.writes@[k].write_units@[m].buffer.0 as int == b.0);
    }
    lemma_buffer(d, q, b.0 as int);
    assert(host_buffer(d, q, b));
    lemma_listed(d, q, b);
    reveal(event_known);
    assert(view_known(d, p.frame, t, (u as usize, j as usize), e.writes@[k]));
    reveal(view_known);
    assert(known(d, p.frame, t, (u as usize, j as usize), e.writes@[k].write_units@[m].buffer));
    assert(e.writes@[k].write_units@[m].buffer == BufferIx(b.0 as u64));
    let es = d.contracts@[p.units@[u].contract.0 as int].events;
    assert(p.units@.len() == p.units.len() && es@.len() == es.len());
}

/// Two host buffers of the plan on tile runs that do not overlap share no byte.
proof fn lemma_pair_bytes(d: DeploymentData, q: int, args: Args, b1: BufferId, b2: BufferId)
    requires
        0 <= q < d.plans@.len(),
        pairs_apart(d, d.plans@[q].frame, d.plans@[q].frame.buffers@.len() as int),
        args_ok(d.den(), q as nat, args),
        host_buffer(d, q, b1),
        host_buffer(d, q, b2),
        b1 != b2,
    ensures
        buffer_bytes(args, d.den().plans[q].frame, b1).disjoint(
            buffer_bytes(args, d.den().plans[q].frame, b2),
        ),
{
    let f = d.plans@[q].frame;
    lemma_listed(d, q, b1);
    lemma_listed(d, q, b2);
    reveal(pairs_apart);
    if b1.0 > b2.0 {
        assert(pair_apart(d, f, b1.0 as int, b2.0 as int));
    } else {
        assert(pair_apart(d, f, b2.0 as int, b1.0 as int));
    }
    lemma_plan_den(d.plans@[q]);
    reveal(FrameData::den);
    let g = d.den().plans[q].frame;
    assert(g.buffers[b1] == f.buffers@[b1.0 as int].den() && g.buffers[b2]
        == f.buffers@[b2.0 as int].den());
    assert(tiles_apart(g, b1, b2));
    lemma_tiles_disjoint(d.den(), q as nat, args, b1, b2);
}

fn check_plan_one_writer(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        plan_good(*d, q as int),
    ensures
        r is Ok ==> plan_one_writer(d.den(), q as nat) && pairs_apart(
            *d,
            d.plans@[q as int].frame,
            d.plans@[q as int].frame.buffers@.len() as int,
        ),
{
    let p = &d.plans[q];
    let at = Site { plan: Some(q as u64), ..Site::none() };
    let n = p.frame.buffers.len();
    let mut t: Vec<Option<(usize, usize)>> = Vec::new();
    while t.len() < n
        invariant
            t@.len() <= n,
        decreases n - t@.len(),
    {
        t.push(None);
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            t@.len() == n,
            u <= p.units@.len(),
            forall|i: int|
                0 <= i < u ==> #[trigger] unit_known(
                    *d,
                    *p,
                    t@,
                    i,
                    d.contracts@[p.units@[i].contract.0 as int].events@.len() as int,
                ),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        *steps = steps.saturating_add(1);
        let ghost a = t@;
        if let Err((j, b)) = note_unit_writers(d, p, &mut t, u, steps) {
            let site = Site { unit: Some(UnitIx(u as u64)), ..at };
            return Err(
                Refusal::Failed {
                    rule: Rule::Devices,
                    cause: TWO_WRITERS,
                    site,
                    values: vec![j as i64, b as i64],
                },
            );
        }
        proof {
            assert forall|i: int| 0 <= i < u implies #[trigger] unit_known(
                *d,
                *p,
                t@,
                i,
                d.contracts@[p.units@[i].contract.0 as int].events@.len() as int,
            ) by {
                lemma_unit_keeps(
                    *d,
                    *p,
                    a,
                    t@,
                    i,
                    d.contracts@[p.units@[i].contract.0 as int].events@.len() as int,
                );
            }
        }
        u += 1;
    }
    if let Err((b1, b2)) = check_buffer_pairs_apart(d, &p.frame, steps) {
        return Err(
            Refusal::Failed {
                rule: Rule::Devices,
                cause: SHARED_TILES,
                site: at,
                values: vec![b2 as i64, b1 as i64],
            },
        );
    }
    proof {
        reveal(plan_one_writer);
        let dd = d.den();
        assert forall|
            e1: (int, int),
            e2: (int, int),
            b1: BufferId,
            b2: BufferId,
            args: Args,
            x: Addr,
        |
            #![trigger event_writes_buffer(contract_of(dd, q as nat, e1.0).events[e1.1], b1), event_writes_buffer(contract_of(dd, q as nat, e2.0).events[e2.1], b2), buffer_bytes(args, dd.plans[q as int].frame, b1).contains(x), buffer_bytes(args, dd.plans[q as int].frame, b2).contains(x)]
            plan_event(dd, q as nat, e1.0, e1.1) && plan_event(dd, q as nat, e2.0, e2.1) && args_ok(
                dd,
                q as nat,
                args,
            ) && is_host(dd.devices, buffer_device(dd.plans[q as int].frame, b1)) && is_host(
                dd.devices,
                buffer_device(dd.plans[q as int].frame, b2),
            ) && event_writes_buffer(contract_of(dd, q as nat, e1.0).events[e1.1], b1)
                && event_writes_buffer(contract_of(dd, q as nat, e2.0).events[e2.1], b2)
                && buffer_bytes(args, dd.plans[q as int].frame, b1).contains(x) && buffer_bytes(
                args,
                dd.plans[q as int].frame,
                b2,
            ).contains(x) implies e1 == e2 by {
            lemma_writer_known(*d, q as int, t@, e1, b1);
            lemma_writer_known(*d, q as int, t@, e2, b2);
            if b1 != b2 {
                lemma_pair_bytes(*d, q as int, args, b1, b2);
            }
        }
    }
    Ok(())
}

/// `host_buffers_apart`, from the tile runs of each plan.
proof fn lemma_buffers_apart(d: DeploymentData)
    requires
        forall|i: int|
            0 <= i < d.plans@.len() ==> pairs_apart(
                d,
                (#[trigger] d.plans@[i]).frame,
                d.plans@[i].frame.buffers@.len() as int,
            ),
    ensures
        host_buffers_apart(d.den()),
{
    reveal(host_buffers_apart);
    let dd = d.den();
    assert(dd.plans.len() == d.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    assert forall|q: nat, b1: BufferId, b2: BufferId, args: Args, x: Addr|
        #![trigger args_ok(dd, q, args), buffer_bytes(args, dd.plans[q as int].frame, b1).contains(x), buffer_bytes(args, dd.plans[q as int].frame, b2).contains(x)]
        q < dd.plans.len() && args_ok(dd, q, args) && on_host(dd, q, b1) && on_host(dd, q, b2)
            && buffer_bytes(args, dd.plans[q as int].frame, b1).contains(x) && buffer_bytes(
            args,
            dd.plans[q as int].frame,
            b2,
        ).contains(x) implies b1 == b2 by {
        assert(pairs_apart(
            d,
            d.plans@[q as int].frame,
            d.plans@[q as int].frame.buffers@.len() as int,
        ));
        if b1 != b2 {
            lemma_pair_bytes(d, q as int, args, b1, b2);
        }
    }
}

/// **Every host buffer has at most one writer in a plan, and no two of a plan's host buffers share
/// a byte.** A refusal names the plan, and the unit, its event and the buffer that has a second
/// writer, or the two buffers that share a tile. It builds on `check_host_static`, which runs
/// first.
pub fn check_host_one_writer(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        plans_good(*d),
    ensures
        r is Ok ==> host_buffer_one_writer(d.den()) && host_buffers_apart(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            plans_good(*d),
            q <= d.plans@.len(),
            forall|i: nat| i < q ==> #[trigger] plan_one_writer(d.den(), i),
            forall|i: int|
                0 <= i < q ==> pairs_apart(
                    *d,
                    (#[trigger] d.plans@[i]).frame,
                    d.plans@[i].frame.buffers@.len() as int,
                ),
        decreases d.plans@.len() - q,
    {
        assert(plan_good(*d, q as int));
        check_plan_one_writer(d, q, steps)?;
        q += 1;
    }
    proof {
        reveal(host_buffer_one_writer);
        let dd = d.den();
        assert(dd.plans.len() == d.plans@.len());
        assert forall|
            q: nat,
            e1: (int, int),
            e2: (int, int),
            b1: BufferId,
            b2: BufferId,
            args: Args,
            x: Addr,
        |
            #![trigger event_writes_buffer(contract_of(dd, q, e1.0).events[e1.1], b1), event_writes_buffer(contract_of(dd, q, e2.0).events[e2.1], b2), buffer_bytes(args, dd.plans[q as int].frame, b1).contains(x), buffer_bytes(args, dd.plans[q as int].frame, b2).contains(x)]
            q < dd.plans.len() && plan_event(dd, q, e1.0, e1.1) && plan_event(dd, q, e2.0, e2.1)
                && args_ok(dd, q, args) && is_host(
                dd.devices,
                buffer_device(dd.plans[q as int].frame, b1),
            ) && is_host(dd.devices, buffer_device(dd.plans[q as int].frame, b2))
                && event_writes_buffer(contract_of(dd, q, e1.0).events[e1.1], b1)
                && event_writes_buffer(contract_of(dd, q, e2.0).events[e2.1], b2) && buffer_bytes(
                args,
                dd.plans[q as int].frame,
                b1,
            ).contains(x) && buffer_bytes(args, dd.plans[q as int].frame, b2).contains(x) implies e1
            == e2 by {
            assert(plan_one_writer(dd, q));
            reveal(plan_one_writer);
        }
        lemma_buffers_apart(*d);
    }
    Ok(())
}

} // verus!
