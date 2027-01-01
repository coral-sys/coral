//! **Only the record's upload writes a staged table** (core `only_upload_writes`, which
//! `staged_tables::lemma_staged_at` rests on): in plan `q`, every event but one writes no byte of
//! buffer `b`, at every argument the frame admits and every memory where the event's `int_pre`
//! holds. Decided as the conflict check and the check of the facts' sources decide theirs: each
//! event's write tiles (`event_lists`) against `b`'s tile run (`list_run`), and the region lemmas
//! those rules use (write bytes lie in the write run, `b`'s bytes in its own run, runs with no
//! common tile hold disjoint bytes).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::staged_tables::*;
use coral_plan_ir::bounds::*;
use coral_plan_devices::copy::check_upload;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::upload_in;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::event_tiles::{EventTiles, CAUSE_UNLISTED_PLAN};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::int_pass::*;
use coral_plan_analysis::lists::*;
use coral_plan_ir::place::*;
use coral_plan_analysis::reach_sound::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::unit::{unit_as_step, unit_said};
use coral_plan_dataflow::card_rows::unit::say_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::fact_spans::spans_ok;
use coral_plan_dataflow::fact_spans::{build_card_spans, FactSpans};
use coral_plan_dataflow::card_rows::found::CardTokensData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::CardTokens;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::contracts_named;
use coral_plan_units::key_forms::check_by_blocks;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_port::counts_blocks;
use coral_plan_units::unit_port::find_blocks_counted_lengths;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// **No event of plan `q` writes buffer `b`** (an inbox the host stages before the record): at
/// every argument the frame admits and every memory where its `int_pre` holds, every event of the
/// plan writes no byte of `b`. A word of `b` is then the record's entry word at every position of
/// the record. `only_upload_writes` with no exception. It does not say that the host staged `b`: a
/// device table no event writes passes too, its words whatever the entry memory holds. A use of the
/// entry's word must add where it comes from: `b` lies on a host row and the word is in the
/// record's checked block (`block_checked`).
#[verifier::opaque]
pub open spec fn never_written(d: Deployment, q: nat, b: BufferId) -> bool {
    forall|u3: int, j3: int, args: Args, m: Mem|
        plan_event(d, q, u3, j3) && args_ok(d, q, args) && ints_hold(
            contract_of(d, q, u3).events[j3].int_pre,
            m,
            args,
        ) ==> (#[trigger] views_write_bytes(
            m,
            args,
            contract_of(d, q, u3).events[j3].writes,
        )).disjoint(buffer_bytes(args, d.plans[q as int].frame, b))
}

/// `only_upload_writes` with an exception that is no event (unit -1, event -1) says that no event
/// writes `b`.
proof fn lemma_never_written(d: Deployment, q: nat, b: BufferId)
    requires
        only_upload_writes(d, q, -1, -1, b),
    ensures
        never_written(d, q, b),
{
    reveal(only_upload_writes);
    reveal(never_written);
}

/// Every event of plan `q` but `(u0, j0)` writes no tile of `ts` (through a full listing of its
/// own).
#[verifier::opaque]
pub closed spec fn others_quiet(
    dx: DeploymentData,
    q: int,
    u0: int,
    j0: int,
    ts: Seq<usize>,
) -> bool {
    let p = dx.plans@[q];
    forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j
            < dx.contracts@[p.units@[u].contract.0 as int].events@.len() && !(u == u0 && j == j0)
            ==> #[trigger] event_quiet(p.frame, dx.contracts@[p.units@[u].contract.0 as int], j, ts)
}

/// **The other events quiet gives the core's `only_upload_writes`.**
proof fn lemma_only_upload(dx: DeploymentData, q: int, u0: int, j0: int, ts: Seq<usize>, b: int)
    requires
        den_ok(dx, q),
        0 <= b < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, ts, b),
        others_quiet(dx, q, u0, j0, ts),
    ensures
        only_upload_writes(dx.den(), q as nat, u0, j0, BufferId(b as nat)),
{
    reveal(only_upload_writes);
    reveal(others_quiet);
    reveal(event_quiet);
    reveal(PlanData::den);
    reveal(den_ok);
    let d = dx.den();
    let p = dx.plans@[q];
    assert(d.plans[q] == p.den());
    assert forall|u3: int, j3: int, args: Args, m: Mem|
        plan_event(d, q as nat, u3, j3) && !(u3 == u0 && j3 == j0) && args_ok(d, q as nat, args)
            && ints_hold(contract_of(d, q as nat, u3).events[j3].int_pre, m, args) implies (
    #[trigger] views_write_bytes(m, args, contract_of(d, q as nat, u3).events[j3].writes)).disjoint(
        buffer_bytes(args, d.plans[q].frame, BufferId(b as nat)),
    ) by {
        lemma_den_terms(dx, q, u3, j3);
        let k = dx.contracts@[p.units@[u3].contract.0 as int];
        assert(event_quiet(p.frame, k, j3, ts));
        lemma_quiet_misses_buffer(dx, q, k.events@[j3], ts, b, args, m);
    }
}

fn upload_refusal(
    cause: &'static str,
    q: usize,
    unit: Option<usize>,
    b: usize,
    values: Vec<i64>,
) -> (r: Refusal) {
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit: unit.map(|u| UnitIx(u as u64)),
            contract: None,
            buffer: Some(BufferIx(b as u64)),
            port: None,
            node: None,
        },
        values,
    }
}

/// The lists of every event of plan `q`. Refused by name where one cannot be made, with `b`, the
/// first buffer that they are asked for.
pub fn list_plan_events(d: &DeploymentData, q: usize, b: usize, steps: &mut u64) -> (r: Result<
    EventTiles,
    Refusal,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(t) ==> t.are_of(d.plans@[q as int], d.contracts@),
{
    let Some(t) = EventTiles::of_plan(&d.plans[q], &d.contracts, steps) else {
        return Err(upload_refusal(CAUSE_UNLISTED_PLAN, q, None, b, Vec::new()));
    };
    check_all_listed(&t, q, b)?;
    Ok(t)
}

/// Refuses plan `q` by name where an event has no lists, with `b`, the first buffer that they are
/// asked for.
fn check_all_listed(lists: &EventTiles, q: usize, b: usize) -> (r: Result<(), Refusal>) {
    match lists.first_unlisted() {
        None => Ok(()),
        Some((unit, event)) => Err(
            upload_refusal(
                "an event's tiles cannot be listed",
                q,
                Some(unit),
                b,
                vec![event as i64],
            ),
        ),
    }
}

/// [`find_one_writer`] for one buffer of a plan that nobody has listed.
pub fn check_one_writer(d: &DeploymentData, q: usize, b: usize, steps: &mut u64) -> (r: Result<
    Option<(usize, usize)>,
    Refusal,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Ok(Some((u0, j0))) ==> only_upload_writes(
            d.den(),
            q as nat,
            u0 as int,
            j0 as int,
            BufferId(b as nat),
        ),
        r matches Ok(Some((u0, j0))) ==> u0 < d.plans@[q as int].units@.len(),
        r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b as nat)),
{
    let listed = list_plan_events(d, q, b, steps)?;
    find_one_writer(d, q, b, &listed, steps)
}

/// **The one event of plan `q` that writes buffer `b`**, of any kind, with the proof that no other
/// event writes a byte of it; or `None` with the proof that no event writes it. Refused by name
/// when two events write it.
pub fn find_one_writer(
    d: &DeploymentData,
    q: usize,
    b: usize,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<Option<(usize, usize)>, Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok(Some((u0, j0))) ==> only_upload_writes(
            d.den(),
            q as nat,
            u0 as int,
            j0 as int,
            BufferId(b as nat),
        ),
        r matches Ok(Some((u0, j0))) ==> u0 < d.plans@[q as int].units@.len(),
        r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b as nat)),
{
    proof {
        reveal(tiles_ok);
        reveal(event_quiet);
        reveal(others_quiet);
    }
    let p = &d.plans[q];
    let fr = &p.frame;
    if b >= fr.buffers.len() || !buffer_ok(fr, b) {
        return Err(
            upload_refusal(
                "a staged table names a buffer outside the frame",
                q,
                None,
                b,
                Vec::new(),
            ),
        );
    }
    let t = listed.tiles(Ghost(*p), Ghost(d.contracts@));
    let mut ts: Vec<usize> = Vec::new();
    list_run(fr, &t.bases, t.nt, b, &mut ts, steps);
    proof {
        assert forall|u: int| 0 <= u < p.units@.len() implies (#[trigger] p.units@[u]).contract.0
            < d.contracts@.len() by {
            lemma_bounds_unit(*d, q as int, u);
        }
    }
    let mut found: Option<(usize, usize)> = None;
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            *fr == p.frame,
            tiles_ok(*fr, *t),
            listed.are_of(*p, d.contracts@),
            u <= p.units@.len(),
            forall|u2: int|
                0 <= u2 < p.units@.len() ==> (#[trigger] p.units@[u2]).contract.0
                    < d.contracts@.len(),
            found matches Some((u0, j0)) ==> u0 < u,
            forall|u2: int, j2: int|
                0 <= u2 < u && 0 <= j2 < d.contracts@[p.units@[u2].contract.0 as int].events@.len()
                    && !(found matches Some((u0, j0)) && u2 == u0 && j2 == j0)
                    ==> #[trigger] event_quiet(
                    p.frame,
                    d.contracts@[p.units@[u2].contract.0 as int],
                    j2,
                    ts@,
                ),
        decreases p.units@.len() - u,
    {
        proof {
            reveal(tiles_ok);
            reveal(event_quiet);
        }
        let c = p.units[u].contract.0;
        let nk = d.contracts.len();
        proof {
            assert(p.units@[u as int].contract.0 < d.contracts@.len());
        }
        assert(c < nk as u64);
        let k = &d.contracts[c as usize];
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *p == d.plans@[q as int],
                *fr == p.frame,
                tiles_ok(*fr, *t),
                listed.are_of(*p, d.contracts@),
                u < p.units@.len(),
                c == p.units@[u as int].contract.0,
                *k == d.contracts@[c as int],
                j <= k.events@.len(),
                forall|u2: int|
                    0 <= u2 < p.units@.len() ==> (#[trigger] p.units@[u2]).contract.0
                        < d.contracts@.len(),
                found matches Some((u0, j0)) ==> u0 < u || (u0 == u && j0 < j),
                forall|u2: int, j2: int|
                    0 <= u2 < u && 0 <= j2
                        < d.contracts@[p.units@[u2].contract.0 as int].events@.len() && !(
                    found matches Some((u0, j0)) && u2 == u0 && j2 == j0)
                        ==> #[trigger] event_quiet(
                        p.frame,
                        d.contracts@[p.units@[u2].contract.0 as int],
                        j2,
                        ts@,
                    ),
                forall|j2: int|
                    0 <= j2 < j && !(found matches Some((u0, j0)) && u == u0 && j2 == j0)
                        ==> #[trigger] event_quiet(p.frame, *k, j2, ts@),
            decreases k.events@.len() - j,
        {
            proof {
                reveal(tiles_ok);
                reveal(event_quiet);
            }
            let quiet = listed.check_quiet((u, j), &ts, steps, Ghost(*p), Ghost(d.contracts@));
            if !quiet {
                if let Some((u0, j0)) = found {
                    return Err(
                        upload_refusal(
                            "two events write a staged table's buffer",
                            q,
                            Some(u),
                            b,
                            vec![u0 as i64, j0 as i64, u as i64, j as i64],
                        ),
                    );
                }
                found = Some((u, j));
            }
            j += 1;
        }
        proof {
            assert forall|u2: int, j2: int|
                0 <= u2 < u + 1 && 0 <= j2
                    < d.contracts@[p.units@[u2].contract.0 as int].events@.len() && !(
                found matches Some((u0, j0)) && u2 == u0 && j2
                    == j0) implies #[trigger] event_quiet(
                p.frame,
                d.contracts@[p.units@[u2].contract.0 as int],
                j2,
                ts@,
            ) by {
                if u2 == u {
                    assert(d.contracts@[p.units@[u2].contract.0 as int] == *k);
                }
            }
        }
        u += 1;
    }
    match found {
        Some((u0, j0)) => {
            proof {
                assert(den_ok(*d, q as int)) by {
                    reveal(den_ok);
                }
                assert(others_quiet(*d, q as int, u0 as int, j0 as int, ts@));
                lemma_only_upload(*d, q as int, u0 as int, j0 as int, ts@, b as int);
            }
            Ok(Some((u0, j0)))
        },
        None => {
            proof {
                assert(den_ok(*d, q as int)) by {
                    reveal(den_ok);
                }
                assert(others_quiet(*d, q as int, -1, -1, ts@));
                lemma_only_upload(*d, q as int, -1, -1, ts@, b as int);
                lemma_never_written(d.den(), q as nat, BufferId(b as nat));
            }
            Ok(None)
        },
    }
}

/// **No event of plan `q` writes buffer `b`**, decided by the lists of all plans.
pub fn check_never_written(
    d: &DeploymentData,
    events: &[EventTiles],
    q: usize,
    b: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && plans_listed(*d, events@),
    ensures
        r ==> never_written(d.den(), q as nat, BufferId(b as nat)),
{
    proof {
        reveal(plans_listed);
    }
    matches!(find_one_writer(d, q, b, &events[q], steps), Ok(None))
}

/// **The one event of plan `q` that writes buffer `b`** (a staged table: the record's upload), with
/// the proof that no other event writes a byte of it; or `None` with the proof that no event writes
/// it (an inbox the host staged before the record). Refused by name when two events write it, or
/// when the one writer is not an upload from a host to a device (`upload_in`: a kernel or a
/// readback as the one writer would make a name read a word no upload staged; the plan's copies,
/// `words_equal`, would fail there too).
pub fn find_only_upload(
    d: &DeploymentData,
    q: usize,
    b: usize,
    listed: &EventTiles,
    steps: &mut u64,
) -> (r: Result<Option<(usize, usize)>, Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
    ensures
        r matches Ok(Some((u0, j0))) ==> only_upload_writes(
            d.den(),
            q as nat,
            u0 as int,
            j0 as int,
            BufferId(b as nat),
        ),
        r matches Ok(Some((u0, j0))) ==> u0 < d.plans@[q as int].units@.len() && j0 == 0
            && upload_in(
            d.devices@,
            d.plans@[q as int].frame,
            d.contracts@[d.plans@[q as int].units@[u0 as int].contract.0 as int],
        ),
        r matches Ok(None) ==> never_written(d.den(), q as nat, BufferId(b as nat)),
{
    let w = find_one_writer(d, q, b, listed, steps)?;
    if let Some((u0, j0)) = w {
        let p = &d.plans[q];
        proof {
            lemma_bounds_unit(*d, q as int, u0 as int);
        }
        let c = p.units[u0].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        if j0 != 0 || !check_upload(&d.devices, &p.frame, &d.contracts[c as usize]) {
            return Err(
                upload_refusal(
                    "a staged table's one writer is no upload",
                    q,
                    Some(u0),
                    b,
                    vec![j0 as i64],
                ),
            );
        }
    }
    Ok(w)
}

// ---------------------------------------------------------------- The tables names load
/// Term `a` loads a word from buffer `b`.
pub closed spec fn affine_loads(a: AffineData, b: u64) -> bool {
    exists|k: int| 0 <= k < a.words@.len() && (#[trigger] a.words@[k]).1.buffer.0 == b
}

/// Name `t` loads a word from buffer `b`: its key (group, index, element) or its pin's guards.
pub closed spec fn target_loads(t: TargetData, b: u64) -> bool {
    ||| affine_loads(t.group, b)
    ||| affine_loads(t.index, b)
    ||| affine_loads(t.element, b)
    ||| (t.pin matches Some(pn) && exists|k: int|
        0 <= k < pn.guards@.len() && affine_loads(#[trigger] pn.guards@[k], b))
}

/// A name of binding `bd` loads a word from buffer `b`: its item key, a port's or an output's.
pub closed spec fn binding_loads(bd: BindingData, b: u64) -> bool {
    ||| affine_loads(bd.item_group, b)
    ||| affine_loads(bd.item_index, b)
    ||| exists|i: int| 0 <= i < bd.inputs@.len() && target_loads(#[trigger] bd.inputs@[i], b)
    ||| exists|i: int| 0 <= i < bd.outputs@.len() && target_loads(#[trigger] bd.outputs@[i], b)
}

/// Operand `o` tells through a word of buffer `b` which items it takes values from: the term of a
/// carry operand, or the count or the last item of an extended one.
pub closed spec fn operand_loads(o: OperandData, b: u64) -> bool {
    match o {
        OperandData::Input(_) | OperandData::Body(_) => false,
        OperandData::Carry { init: _, body: _, cont } => affine_loads(cont, b),
        OperandData::Extended { init: _, body: _, count, own } => affine_loads(count, b)
            || affine_loads(own.last, b),
    }
}

/// An operand of contract `k` tells through a word of buffer `b` which items it takes values from:
/// where an item goes on from the item before it, and so takes no member of its port, or how many
/// members it has.
pub closed spec fn carries_load(k: ContractData, b: u64) -> bool {
    exists|y: int, a: int|
        0 <= y < k.body@.len() && 0 <= a < k.body@[y].args@.len() && operand_loads(
            #[trigger] k.body@[y].args@[a],
            b,
        )
}

/// Port `i` of unit `u` in plan `q` counts closed blocks, over the lengths in buffer `l`: the facts
/// of the unit's first event fix that count. `kb` is the unit's contract and names as they stand,
/// or, where the unit has the tokens of one GPU, as the step's (`unit_said`). There the port counts
/// by a table with one place for each token of that GPU, and the facts fix each of those places by
/// the step's tables.
#[verifier::opaque]
pub closed spec fn counts_as_said(
    d: DeploymentData,
    q: int,
    u: int,
    i: int,
    kb: (ContractData, BindingData),
    l: u64,
) -> bool {
    unit_said(d, q, u, kb) && counts_blocks(d.plans@[q].frame, kb.0, kb.1, i, l)
}

/// Every word that port `i` of unit `u` counts its members through is of a table in `ts` (the
/// length table). Or the port counts closed blocks: the facts of the unit's first event fix that
/// count, so it may be a word that an event on the device wrote, and the lengths that the facts
/// name are in `ts` (`counts_as_said`). One use of the count's word is let go so, and no other.
#[verifier::opaque]
pub closed spec fn count_listed(d: DeploymentData, q: int, u: int, i: int, ts: Seq<u64>) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    ||| forall|b: u64| #[trigger] affine_loads(k.inputs@[i].members, b) ==> ts.contains(b)
    ||| exists|kb: (ContractData, BindingData), l: u64| #[trigger]
        counts_as_said(d, q, u, i, kb, l) && ts.contains(l)
}

/// `count_listed` for port `i` of unit `u` in plan `q`, where each table has at most one event that
/// writes it (`table_steady`) in place of being in a list.
#[verifier::opaque]
pub closed spec fn count_steady(d: DeploymentData, q: int, u: int, i: int) -> bool {
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    ||| forall|b: u64| #[trigger]
        affine_loads(k.inputs@[i].members, b) ==> table_steady(d.den(), q as nat, b)
    ||| exists|kb: (ContractData, BindingData), l: u64| #[trigger]
        counts_as_said(d, q, u, i, kb, l) && table_steady(d.den(), q as nat, l)
}

/// **A name of plan `p` loads a word from buffer `b`** (a staged table: the pick table, a page
/// table, the length table): an item key, a port's or an output's name, a pin, or the term of a
/// carry operand. A port's member count is `count_steady`'s.
pub closed spec fn names_load(p: PlanData, ks: Seq<ContractData>, b: u64) -> bool {
    exists|u: int|
        0 <= u < p.units@.len() && (binding_loads(#[trigger] p.units@[u].binding, b)
            || carries_load(ks[p.units@[u].contract.0 as int], b))
}

/// Adds to `out` every buffer that the term `a` loads a word from, if `out` does not hold it yet.
fn add_affine(a: &AffineData, out: &mut Vec<u64>)
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        forall|b: u64| affine_loads(*a, b) ==> final(out)@.contains(b),
{
    let ghost o0 = out@;
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|b: u64| o0.contains(b) ==> out@.contains(b),
            forall|i: int| 0 <= i < k ==> out@.contains(#[trigger] a.words@[i].1.buffer.0),
        decreases a.words@.len() - k,
    {
        let b = a.words[k].1.buffer.0;
        let ghost o1 = out@;
        if !check_contains(out, b) {
            out.push(b);
            proof {
                lemma_push_keeps(o1, b);
                assert(out@ == o1.push(b));
            }
        }
        k += 1;
    }
    proof {
        lemma_loads_listed(*a, out@);
    }
}

/// Pushing keeps what a list holds, and adds the pushed value.
proof fn lemma_push_keeps(o: Seq<u64>, b: u64)
    ensures
        forall|x: u64| o.contains(x) ==> o.push(b).contains(x),
        o.push(b).contains(b),
{
    assert(o.push(b)[o.len() as int] == b);
    assert forall|x: u64| o.contains(x) implies o.push(b).contains(x) by {
        let i = choose|i: int| 0 <= i < o.len() && o[i] == x;
        assert(o.push(b)[i] == x);
    }
}

/// A list that holds every word's buffer holds every buffer the term loads.
proof fn lemma_loads_listed(a: AffineData, out: Seq<u64>)
    requires
        forall|i: int| 0 <= i < a.words@.len() ==> out.contains(#[trigger] a.words@[i].1.buffer.0),
    ensures
        forall|b: u64| affine_loads(a, b) ==> out.contains(b),
{
    assert forall|b: u64| affine_loads(a, b) implies out.contains(b) by {
        let i = choose|i: int| 0 <= i < a.words@.len() && (#[trigger] a.words@[i]).1.buffer.0 == b;
    }
}

/// `v` holds `b`.
fn check_contains(v: &Vec<u64>, b: u64) -> (r: bool)
    ensures
        r == v@.contains(b),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            forall|k: int| 0 <= k < i ==> v@[k] != b,
        decreases v@.len() - i,
    {
        if v[i] == b {
            proof {
                assert(v@[i as int] == b);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Adds to `out` every buffer name `t` loads a word from.
fn add_target(t: &TargetData, out: &mut Vec<u64>)
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        forall|b: u64| target_loads(*t, b) ==> final(out)@.contains(b),
{
    let ghost o0 = out@;
    add_affine(&t.group, out);
    let ghost o1 = out@;
    add_affine(&t.index, out);
    let ghost o2 = out@;
    add_affine(&t.element, out);
    let ghost o3 = out@;
    if let Some(pn) = &t.pin {
        let mut k: usize = 0;
        while k < pn.guards.len()
            invariant
                k <= pn.guards@.len(),
                forall|b: u64| o3.contains(b) ==> out@.contains(b),
                forall|i: int, b: u64|
                    0 <= i < k && #[trigger] affine_loads(pn.guards@[i], b) ==> out@.contains(b),
            decreases pn.guards@.len() - k,
        {
            add_affine(&pn.guards[k], out);
            k += 1;
        }
    }
}

/// Adds to `out` every buffer a name of binding `bd` loads a word from.
fn add_binding(bd: &BindingData, out: &mut Vec<u64>)
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        forall|b: u64| binding_loads(*bd, b) ==> final(out)@.contains(b),
{
    let ghost o0 = out@;
    add_affine(&bd.item_group, out);
    let ghost o1 = out@;
    add_affine(&bd.item_index, out);
    let ghost o2 = out@;
    let mut i: usize = 0;
    while i < bd.inputs.len()
        invariant
            i <= bd.inputs@.len(),
            forall|b: u64| o2.contains(b) ==> out@.contains(b),
            forall|k: int, b: u64|
                0 <= k < i && #[trigger] target_loads(bd.inputs@[k], b) ==> out@.contains(b),
        decreases bd.inputs@.len() - i,
    {
        add_target(&bd.inputs[i], out);
        i += 1;
    }
    let ghost o3 = out@;
    let mut i: usize = 0;
    while i < bd.outputs.len()
        invariant
            i <= bd.outputs@.len(),
            forall|b: u64| o3.contains(b) ==> out@.contains(b),
            forall|k: int, b: u64|
                0 <= k < bd.inputs@.len() && #[trigger] target_loads(bd.inputs@[k], b)
                    ==> o3.contains(b),
            forall|k: int, b: u64|
                0 <= k < i && #[trigger] target_loads(bd.outputs@[k], b) ==> out@.contains(b),
        decreases bd.outputs@.len() - i,
    {
        add_target(&bd.outputs[i], out);
        i += 1;
    }
}

/// Adds to `out` every buffer that an operand of `args` tells through which items it takes values
/// from.
fn add_operands(args: &Vec<OperandData>, out: &mut Vec<u64>)
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        forall|a: int, b: u64|
            0 <= a < args@.len() && #[trigger] operand_loads(args@[a], b) ==> final(out)@.contains(
                b,
            ),
{
    let ghost o0 = out@;
    let mut i: usize = 0;
    while i < args.len()
        invariant
            i <= args@.len(),
            forall|b: u64| o0.contains(b) ==> out@.contains(b),
            forall|a: int, b: u64|
                0 <= a < i && #[trigger] operand_loads(args@[a], b) ==> out@.contains(b),
        decreases args@.len() - i,
    {
        match &args[i] {
            OperandData::Input(_) | OperandData::Body(_) => {},
            OperandData::Carry { init: _, body: _, cont } => add_affine(cont, out),
            OperandData::Extended { init: _, body: _, count, own } => {
                add_affine(count, out);
                add_affine(&own.last, out);
            },
        }
        i += 1;
    }
}

/// What a list has of a port's count, a longer one has.
proof fn lemma_count_kept(d: DeploymentData, q: int, u: int, i: int, o: Seq<u64>, n: Seq<u64>)
    requires
        count_listed(d, q, u, i, o),
        forall|b: u64| o.contains(b) ==> n.contains(b),
    ensures
        count_listed(d, q, u, i, n),
{
    reveal(count_listed);
}

/// The contract of unit `u`.
fn unit_contract(d: &DeploymentData, q: usize, u: usize) -> (k: &ContractData)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
    ensures
        *k == d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int],
{
    let c = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    proof {
        reveal(contracts_named);
        assert(d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len());
    }
    assert(c < nk as u64);
    &d.contracts[c as usize]
}

/// What `say_unit` answers: a unit's contract and names said as the step's.
type SaidUnit = (ContractData, BindingData, CardTokensData);

/// `said`, if there is one, is unit `u` said as the step's.
spec fn said_of(d: DeploymentData, q: int, u: int, said: Option<SaidUnit>) -> bool {
    said matches Some(x) ==> unit_said(d, q, u, (x.0, x.1))
}

/// Unit `u` said as the step's, where a port is named by the ends of blocks and does not count them
/// as it stands. Once for all ports of the unit: each saying looks for every fact of it.
fn say_counting_unit(d: &DeploymentData, q: usize, u: usize, spans: &FactSpans) -> (r: Option<
    SaidUnit,
>)
    requires
        spans_ok(*d, q as int, *spans),
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
    ensures
        said_of(*d, q as int, u as int, r),
{
    proof {
        reveal(unit_said);
    }
    let (f, k, b) = (&d.plans[q].frame, unit_contract(d, q, u), &d.plans[q].units[u].binding);
    let mut i: usize = 0;
    while i < b.inputs.len()
        invariant
            spans_ok(*d, q as int, *spans),
            q < d.plans@.len() && contracts_named(*d, q as int),
            u < d.plans@[q as int].units@.len(),
            forall|kb: (ContractData, BindingData), x: CardTokens| #[trigger]
                unit_as_step(*d, q as int, u as int, kb, x) ==> unit_said(
                    *d,
                    q as int,
                    u as int,
                    kb,
                ),
        decreases b.inputs@.len() - i,
    {
        if check_by_blocks(&b.inputs[i].index) && find_blocks_counted_lengths(
            f,
            k,
            b,
            i,
            &mut 0,
        ).is_none() {
            return say_unit(d, q, u, spans, &mut 0);
        }
        i += 1;
    }
    None
}

/// The lengths after which port `i` of unit `u` counts closed blocks, if it does: of the unit as it
/// stands, or as the step's (`said`).
fn find_counted_lengths(
    d: &DeploymentData,
    q: usize,
    u: usize,
    i: usize,
    said: &Option<SaidUnit>,
) -> (r: Option<u64>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        said_of(*d, q as int, u as int, *said),
    ensures
        r matches Some(l) ==> exists|kb: (ContractData, BindingData)| #[trigger]
            counts_as_said(*d, q as int, u as int, i as int, kb, l),
{
    proof {
        reveal(counts_as_said);
        reveal(unit_said);
    }
    let p = &d.plans[q];
    let x = &p.units[u];
    let k = unit_contract(d, q, u);
    if let Some(l) = find_blocks_counted_lengths(&p.frame, k, &x.binding, i, &mut 0) {
        assert(counts_as_said(*d, q as int, u as int, i as int, (*k, x.binding), l));
        return Some(l);
    }
    let (k2, b2, _tokens) = said.as_ref()?;
    let l = find_blocks_counted_lengths(&p.frame, k2, b2, i, &mut 0)?;
    assert(counts_as_said(*d, q as int, u as int, i as int, (*k2, *b2), l));
    Some(l)
}

/// Adds the tables of the count of port `i` of unit `u`: those that it loads, or the lengths after
/// a count of closed blocks.
fn add_count(
    d: &DeploymentData,
    q: usize,
    u: usize,
    i: usize,
    said: &Option<SaidUnit>,
    out: &mut Vec<u64>,
)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        said_of(*d, q as int, u as int, *said),
        i < unit_ports(d.plans@[q as int], d.contracts@, u as int),
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        count_listed(*d, q as int, u as int, i as int, final(out)@),
{
    let found = find_counted_lengths(d, q, u, i, said);
    proof {
        reveal(count_listed);
    }
    match found {
        Some(lens) => {
            let ghost o = out@;
            if !check_contains(out, lens) {
                out.push(lens);
                proof {
                    lemma_push_keeps(o, lens);
                    assert(out@ == o.push(lens));
                }
            }
            assert(out@.contains(lens));
        },
        None => {
            add_affine(&unit_contract(d, q, u).inputs[i].members, out);
        },
    }
}

/// Adds to `out` every buffer that a port of unit `u` counts its members by (`count_listed`), and
/// every one that an operand of its contract tells through where an item goes on from the item
/// before it.
fn add_members(d: &DeploymentData, q: usize, u: usize, spans: &FactSpans, out: &mut Vec<u64>)
    requires
        spans_ok(*d, q as int, *spans),
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
    ensures
        forall|b: u64| old(out)@.contains(b) ==> final(out)@.contains(b),
        forall|b: u64|
            carries_load(d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int], b)
                ==> final(out)@.contains(b),
        forall|i: int|
            0 <= i < unit_ports(d.plans@[q as int], d.contracts@, u as int)
                ==> #[trigger] count_listed(*d, q as int, u as int, i, final(out)@),
{
    let k = unit_contract(d, q, u);
    let said = say_counting_unit(d, q, u, spans);
    let ghost o0 = out@;
    let mut i: usize = 0;
    while i < k.inputs.len()
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int),
            u < d.plans@[q as int].units@.len(),
            said_of(*d, q as int, u as int, said),
            k.inputs@.len() == unit_ports(d.plans@[q as int], d.contracts@, u as int),
            i <= k.inputs@.len(),
            forall|b: u64| o0.contains(b) ==> out@.contains(b),
            forall|j: int| 0 <= j < i ==> #[trigger] count_listed(*d, q as int, u as int, j, out@),
        decreases k.inputs@.len() - i,
    {
        let ghost o = out@;
        add_count(d, q, u, i, &said, out);
        proof {
            assert forall|j: int| 0 <= j < i implies #[trigger] count_listed(
                *d,
                q as int,
                u as int,
                j,
                out@,
            ) by {
                lemma_count_kept(*d, q as int, u as int, j, o, out@);
            }
        }
        i += 1;
    }
    let ghost o1 = out@;
    let mut y: usize = 0;
    while y < k.body.len()
        invariant
            y <= k.body@.len(),
            forall|b: u64| o1.contains(b) ==> out@.contains(b),
            forall|n: int, a: int, b: u64|
                0 <= n < y && 0 <= a < k.body@[n].args@.len() && #[trigger] operand_loads(
                    k.body@[n].args@[a],
                    b,
                ) ==> out@.contains(b),
        decreases k.body@.len() - y,
    {
        add_operands(&k.body[y].args, out);
        y += 1;
    }
    proof {
        assert forall|i: int| 0 <= i < k.inputs@.len() implies #[trigger] count_listed(
            *d,
            q as int,
            u as int,
            i,
            out@,
        ) by {
            lemma_count_kept(*d, q as int, u as int, i, o1, out@);
        }
    }
}

/// How many ports the contract of unit `u` has.
pub closed spec fn unit_ports(p: PlanData, ks: Seq<ContractData>, u: int) -> int {
    ks[p.units@[u].contract.0 as int].inputs@.len() as int
}

/// Every buffer that a name of plan `q` loads a word from, and every table that a port's count
/// needs (`count_listed`), once each.
pub fn name_tables(d: &DeploymentData, q: usize) -> (r: Vec<u64>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
    ensures
        forall|b: u64| names_load(d.plans@[q as int], d.contracts@, b) ==> r@.contains(b),
        forall|u: int, i: int|
            0 <= u < d.plans@[q as int].units@.len() && 0 <= i < unit_ports(
                d.plans@[q as int],
                d.contracts@,
                u,
            ) ==> #[trigger] count_listed(*d, q as int, u, i, r@),
{
    let p = &d.plans[q];
    let ghost ks = d.contracts@;
    let mut out: Vec<u64> = Vec::new();
    let spans = build_card_spans(d, q, &mut 0);
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            spans_ok(*d, q as int, spans),
            q < d.plans@.len() && contracts_named(*d, q as int),
            *p == d.plans@[q as int] && ks == d.contracts@,
            u <= p.units@.len(),
            forall|k: int, b: u64|
                0 <= k < u && #[trigger] binding_loads(p.units@[k].binding, b) ==> out@.contains(b),
            forall|k: int, b: u64|
                0 <= k < u && #[trigger] carries_load(ks[p.units@[k].contract.0 as int], b)
                    ==> out@.contains(b),
            forall|k: int, i: int|
                0 <= k < u && 0 <= i < unit_ports(*p, ks, k) ==> #[trigger] count_listed(
                    *d,
                    q as int,
                    k,
                    i,
                    out@,
                ),
        decreases p.units@.len() - u,
    {
        let ghost o = out@;
        add_binding(&p.units[u].binding, &mut out);
        add_members(d, q, u, &spans, &mut out);
        proof {
            assert forall|k: int, i: int|
                0 <= k < u + 1 && 0 <= i < unit_ports(*p, ks, k) implies #[trigger] count_listed(
                *d,
                q as int,
                k,
                i,
                out@,
            ) by {
                if k < u {
                    assert(count_listed(*d, q as int, k, i, o));
                    lemma_count_kept(*d, q as int, k, i, o, out@);
                }
            }
        }
        u += 1;
    }
    proof {
        lemma_names_listed(*p, ks, out@);
    }
    out
}

/// A list that holds every buffer that the names and the carry operands of each unit load holds
/// every buffer that a name of the plan loads.
proof fn lemma_names_listed(p: PlanData, ks: Seq<ContractData>, out: Seq<u64>)
    requires
        forall|k: int, b: u64|
            0 <= k < p.units@.len() && #[trigger] binding_loads(p.units@[k].binding, b)
                ==> out.contains(b),
        forall|k: int, b: u64|
            0 <= k < p.units@.len() && #[trigger] carries_load(ks[p.units@[k].contract.0 as int], b)
                ==> out.contains(b),
    ensures
        forall|b: u64| names_load(p, ks, b) ==> out.contains(b),
{
    assert forall|b: u64| names_load(p, ks, b) implies out.contains(b) by {
        if !out.contains(b) {
            assert forall|u: int| 0 <= u < p.units@.len() implies !(binding_loads(
                #[trigger] p.units@[u].binding,
                b,
            ) || carries_load(ks[p.units@[u].contract.0 as int], b)) by {
                assert(!binding_loads(p.units@[u].binding, b));
                assert(!carries_load(ks[p.units@[u].contract.0 as int], b));
            }
            assert(!names_load(p, ks, b));
        }
    }
}

/// **Table `b` of plan `q` holds one word per place for the whole record**: some event `(u0, j0)`
/// is the only one that writes it (`only_upload_writes`, a staged table), or no event writes it
/// (`never_written`, an inbox).
#[verifier::opaque]
pub open spec fn table_steady(d: Deployment, q: nat, b: u64) -> bool {
    ||| exists|u0: int, j0: int| #[trigger] only_upload_writes(d, q, u0, j0, BufferId(b as nat))
    ||| never_written(d, q, BufferId(b as nat))
}

/// If every table of a list is written by one event or by none, so is table `b` of the list.
proof fn lemma_listed_table_steady(d: Deployment, q: nat, ts: Seq<u64>, b: u64)
    requires
        ts.contains(b),
        forall|k: int| 0 <= k < ts.len() ==> table_steady(d, q, #[trigger] ts[k]),
    ensures
        table_steady(d, q, b),
{
    let k = choose|k: int| 0 <= k < ts.len() && ts[k] == b;
    assert(table_steady(d, q, ts[k]));
}

/// A count whose tables are listed is by tables that one event writes, or none, if each of the list
/// is.
proof fn lemma_count_steady(d: DeploymentData, q: int, u: int, i: int, ts: Seq<u64>)
    requires
        count_listed(d, q, u, i, ts),
        forall|k: int| 0 <= k < ts.len() ==> table_steady(d.den(), q as nat, #[trigger] ts[k]),
    ensures
        count_steady(d, q, u, i),
{
    reveal(count_listed);
    reveal(count_steady);
    assert forall|b: u64| #[trigger] ts.contains(b) implies table_steady(d.den(), q as nat, b) by {
        lemma_listed_table_steady(d.den(), q as nat, ts, b);
    }
}

/// **Every table a name loads is written by one event only, or by none** (`only_upload_writes` or
/// `never_written`), in every plan, and every table that a port counts by (`count_steady`): what
/// the staged-bytes lemma rests on.
#[verifier::opaque]
pub open spec fn tables_steady(d: DeploymentData) -> bool {
    &&& forall|q: int, b: u64|
        0 <= q < d.plans@.len() && #[trigger] names_load(d.plans@[q], d.contracts@, b)
            ==> table_steady(d.den(), q as nat, b)
    &&& forall|q: int, u: int, i: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && 0 <= i < unit_ports(
            d.plans@[q],
            d.contracts@,
            u,
        ) ==> #[trigger] count_steady(d, q, u, i)
}

/// `tables_steady` of plan `q`.
spec fn plan_tables_steady(d: DeploymentData, q: int) -> bool {
    &&& forall|b: u64| #[trigger]
        names_load(d.plans@[q], d.contracts@, b) ==> table_steady(d.den(), q as nat, b)
    &&& forall|u: int, i: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= i < unit_ports(d.plans@[q], d.contracts@, u)
            ==> #[trigger] count_steady(d, q, u, i)
}

/// The tables of the list have one writer or none, and the list has every table:
/// `plan_tables_steady`.
proof fn lemma_plan_steady(d: DeploymentData, q: int, ts: Seq<u64>)
    requires
        forall|b: u64| names_load(d.plans@[q], d.contracts@, b) ==> ts.contains(b),
        forall|u: int, j: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= j < unit_ports(d.plans@[q], d.contracts@, u)
                ==> #[trigger] count_listed(d, q, u, j, ts),
        forall|k: int| 0 <= k < ts.len() ==> table_steady(d.den(), q as nat, #[trigger] ts[k]),
    ensures
        plan_tables_steady(d, q),
{
    assert forall|b: u64| #[trigger] names_load(d.plans@[q], d.contracts@, b) implies table_steady(
        d.den(),
        q as nat,
        b,
    ) by {
        lemma_listed_table_steady(d.den(), q as nat, ts, b);
    }
    assert forall|u: int, j: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= j < unit_ports(
            d.plans@[q],
            d.contracts@,
            u,
        ) implies #[trigger] count_steady(d, q, u, j) by {
        lemma_count_steady(d, q, u, j, ts);
    }
}

/// `plan_tables_steady`, decided. Refused by name at the first table two events write.
fn check_plan_tables(d: &DeploymentData, listed: &EventTiles, q: usize, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        listed.are_of(d.plans@[q as int], d.contracts@),
        input_bounds_ok(*d),
    ensures
        r is Ok ==> plan_tables_steady(*d, q as int),
{
    proof {
        assert forall|u: int| 0 <= u < d.plans@[q as int].units@.len() implies (
        #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len() by {
            lemma_bounds_unit(*d, q as int, u);
        }
        reveal(contracts_named);
    }
    let ts = name_tables(d, q);
    if ts.is_empty() {
        proof {
            lemma_plan_steady(*d, q as int, ts@);
        }
        return Ok(());
    }
    check_all_listed(listed, q, ts[0] as usize)?;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            listed.are_of(d.plans@[q as int], d.contracts@),
            i <= ts@.len(),
            forall|k: int| 0 <= k < i ==> table_steady(d.den(), q as nat, #[trigger] ts@[k]),
        decreases ts@.len() - i,
    {
        let b = ts[i];
        if b >= d.plans[q].frame.buffers.len() as u64 {
            return Err(
                upload_refusal(
                    "a name loads a word from a buffer outside the frame",
                    q,
                    None,
                    b as usize,
                    Vec::new(),
                ),
            );
        }
        let w = find_only_upload(d, q, b as usize, listed, steps)?;
        proof {
            reveal(table_steady);
            assert((b as usize) as nat == b as nat);
            if let Some((u0, j0)) = w {
                assert(only_upload_writes(
                    d.den(),
                    q as nat,
                    u0 as int,
                    j0 as int,
                    BufferId(b as nat),
                ));
            }
            assert(table_steady(d.den(), q as nat, b));
        }
        i += 1;
    }
    proof {
        lemma_plan_steady(*d, q as int, ts@);
    }
    Ok(())
}

/// `check_plan_tables`, asked of each plan.
struct PlanTables<'a> {
    d: &'a DeploymentData,
    /// What each event touches.
    lists: Arc<Vec<EventTiles>>,
}

impl PerPartCheck for PlanTables<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        input_bounds_ok(*self.d) && plans_listed(*self.d, self.lists@)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_tables_steady(*self.d, p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(plans_listed);
        }
        check_plan_tables(self.d, &self.lists[p], p, steps)
    }
}

/// Every plan's yes is `tables_steady`.
proof fn lemma_all_steady(all: PlanTables<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
    ensures
        tables_steady(*all.d),
{
    reveal(tables_steady);
    let d = *all.d;
    assert forall|q: int| 0 <= q < d.plans@.len() implies #[trigger] plan_tables_steady(d, q) by {
        reveal(all_answered);
        assert(all.answered(q, yeses[q]));
    }
    assert forall|q: int, b: u64|
        0 <= q < d.plans@.len() && #[trigger] names_load(
            d.plans@[q],
            d.contracts@,
            b,
        ) implies table_steady(d.den(), q as nat, b) by {
        assert(plan_tables_steady(d, q));
    }
    assert forall|q: int, u: int, i: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && 0 <= i < unit_ports(
            d.plans@[q],
            d.contracts@,
            u,
        ) implies #[trigger] count_steady(d, q, u, i) by {
        assert(plan_tables_steady(d, q));
    }
}

/// `tables_steady`, decided. Refused by name at the first table two events write. `hands` ask it of
/// the plans.
pub fn check_staged_tables<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    lists: &Arc<Vec<EventTiles>>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d) && plans_listed(*d, lists@),
    ensures
        r is Ok ==> tables_steady(*d),
{
    let question = PlanTables { d, lists: Arc::clone(lists) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_all_steady(asked, _yeses@);
    }
    Ok(())
}

} // verus!
