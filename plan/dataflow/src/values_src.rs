//! Rule::ReachingDefs, value half: the source of every read, checked
//! (`reach_values::values_src_ok`).
//!
//! For each input port of each unit, and each `Stores` exit fact, the check looks for a verbatim
//! source: the latest earlier unit output, or else an entry fact, whose view and target equal the
//! read's. Every event of every unit between the source and the reader must then miss the read
//! (`values_disjoint`). Equal data denotes equal assertions, so the source is the core's
//! `val_src_ok`, and the units disjoint from it give `vals_quiet` at every argument the frame
//! admits.
//!
//! A read the plan's hints name as pieces (the tiny plan's KV window, a weight read through the
//! load step's fact) is checked from its row (`values_pieces`). A read with no row and no verbatim
//! source may still be an earlier output named without its write units (`values_same::check_same`)
//! or a query named by its row's place (`values_place::check_query`); else it is refused
//! (`CAUSE_NO_SOURCE`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::manual_map,
    reason = "the explicit match is what the proof reads; Option::map takes a closure Verus does not specify"
)]
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use std::sync::Arc;
use coral_graph_ir::steps::*;
use coral_plan_analysis::room::check_scaled_not_negative;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::signed;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Env, EvaluationContext};
use coral_plan_ir::terms::*;
use crate::card_rows::found::check_card_read;
#[cfg(verus_keep_ghost)]
use crate::card_rows::{lemma_part_found, part_found};
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::own_words::found::{check_read_in_own_words, find_own_read};
#[cfg(verus_keep_ghost)]
use crate::own_words::found::lemma_read_through;
use crate::values_pieces::*;
use crate::values_place::check_query;
use crate::values_same::*;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::values_disjoint::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::read_places::name_fits;
use coral_plan_analysis::shared_answers::SharedAnswers;
use crate::values_index::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Causes
/// A unit's contract index is past the deployment's contracts (values: the index).
pub const CAUSE_VALUE_NO_CONTRACT: &'static str =
    "a reading unit names a contract past the deployment's contracts";

/// A unit's binding names fewer input targets than its contract has ports (site port: the binding's
/// count).
pub const CAUSE_VALUE_SHORT_INPUTS: &'static str =
    "a reading unit's binding names fewer inputs than its contract";

/// A port with zero points (a nonempty `zero` list), which this check does not take.
pub const UNSUPPORTED_ZERO_POINTS: &'static str = "zero points";

/// A read whose cells load an index word (a paged read, or the rows a gather picks), with no pieces
/// row in the hints; or the new-row piece of a split read whose source loads one (values: the
/// piece).
pub const CAUSE_WORD_READ: &'static str = "a value read through an index word (paged or picked)";

/// The read view does not stay in its buffers under the frame (`inside::view_fits`).
pub const CAUSE_READ_OUTSIDE: &'static str = "the read leaves its buffers";

/// An index word that the read's name loads may lie outside its table (`read_places::name_fits`).
pub const CAUSE_NAME_OUTSIDE: &'static str = "a name loads an index word outside its table";

/// Refused: a read whose guards say that words of its name are equal to words of another table, but
/// which is not that read in the other words, or whose two tables are not known to have been filled
/// alike before its unit.
pub const CAUSE_OWN_WORDS: &'static str =
    "a read is named by the words of another table that is not known to be the same as its own";

/// No earlier unit output and no entry fact stores the read verbatim.
pub const CAUSE_NO_SOURCE: &'static str =
    "no entry fact or earlier output stores the read verbatim";

/// A unit between the source and the reader may write a buffer the read uses (values: the unit, its
/// event).
pub const CAUSE_WRITER_BETWEEN: &'static str =
    "a unit between the source and the reader writes a buffer the read uses";

/// The same unit, where a question of this start whether a write meets a read was given up: it came
/// to more rows or unknowns than are asked (`overlap::drive::too_large`), or used up its stages. So
/// the plan may be right, and the limit is the place to look at first.
pub const CAUSE_BETWEEN_GIVEN_UP: &'static str =
    "a unit between the source and the reader writes a buffer the read uses, and nobody has shown that it writes elsewhere: a question whether a write meets a read was given up at its limit of 6000 rows, 200 unknowns or its stages";

// ---------------------------------------------------------------- Equal data, equal assertions
// ---------------------------------------------------------------- The plan data, read as the core
// reads it
/// Every unit of plan `q` names a contract of the data.
#[verifier::opaque]
pub open spec fn contracts_named(d: DeploymentData, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> (#[trigger] d.plans@[q].units@[u]).contract.0
            < d.contracts@.len()
}

/// The contract data of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): an index into the plan data that every lemma of this file reads through
pub open spec fn unit_contract(d: DeploymentData, q: int, u: int) -> ContractData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int]
}

/// What the core reads of plan `q` and its unit `u` is the data's denotation.
pub proof fn lemma_unit_den(d: DeploymentData, q: nat, u: int)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= u < d.plans@[q as int].units@.len(),
    ensures
        d.den().plans.len() == d.plans@.len(),
        d.den().plans[q as int].units.len() == d.plans@[q as int].units@.len(),
        d.den().plans[q as int].entry == asserts_den(d.plans@[q as int].entry@),
        d.den().plans[q as int].exit == asserts_den(d.plans@[q as int].exit@),
        d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
        contract_of(d.den(), q, u) == unit_contract(d, q as int, u).den(),
        plan_unit(d.den(), q, u).binding == d.plans@[q as int].units@[u].binding.den(),
{
    reveal(contracts_named);
    reveal(PlanData::den);
    let p = d.plans@[q as int];
    assert(d.den().plans[q as int] == p.den());
    assert(p.den().units[u] == p.units@[u].den());
}

/// Plan `q`'s shape as the core reads it, without a unit.
pub proof fn lemma_plan_den(d: DeploymentData, q: nat)
    requires
        q < d.plans@.len(),
    ensures
        d.den().plans.len() == d.plans@.len(),
        d.den().plans[q as int].units.len() == d.plans@[q as int].units@.len(),
        d.den().plans[q as int].entry == asserts_den(d.plans@[q as int].entry@),
        d.den().plans[q as int].exit == asserts_den(d.plans@[q as int].exit@),
        d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
{
    reveal(PlanData::den);
    assert(d.den().plans[q as int] == d.plans@[q as int].den());
}

// ---------------------------------------------------------------- What the check gives
/// `a`, read before unit `c` of plan `q`, has a verbatim source with no writer between, at every
/// argument.
#[verifier::opaque]
pub open spec fn read_found(dd: Deployment, q: nat, c: int, a: MemAssert) -> bool {
    exists|s: ValSrc| #[trigger]
        val_src_ok(dd, q, c, a, s) && forall|args: Args| #[trigger]
            args_ok(dd, q, args) ==> vals_quiet(dd, q, args, src_lo(s), c, a)
}

/// Input port `p` of unit `u` of plan `q` has its source and takes no zero points.
#[verifier::opaque]
pub open spec fn port_ok(dd: Deployment, q: nat, u: int, p: int) -> bool {
    (read_found(dd, q, u, in_stores(dd, q, u, p)) || pieces_found(dd, q, u, in_stores(dd, q, u, p))
        || part_found(dd, q, u, in_stores(dd, q, u, p))) && contract_of(
        dd,
        q,
        u,
    ).inputs[p].zero.len() == 0
}

/// Input `p` of unit `u` has no point at any argument plan `q` admits: one of its view's bounds is
/// never positive. Such a port stores its named values trivially, so it needs no source
/// (`lemma_empty_direct`).
#[verifier::opaque]
pub open spec fn port_box_empty(dd: Deployment, q: nat, u: int, p: int) -> bool {
    let v = contract_of(dd, q, u).inputs[p].view;
    forall|args: Args, pt: Point|
        #![trigger in_box(args, pt, v.rank, v.bounds), args_ok(dd, q, args)]
        args_ok(dd, q, args) ==> !in_box(args, pt, v.rank, v.bounds)
}

/// The ports with no point, which the value half proves by hand (`values_src_but`'s skip).
// verus-lint: allow(no-new-open-spec): a set of ports as a predicate, the skip argument of values_src_but
pub open spec fn empty_ports(dd: Deployment) -> spec_fn(nat, int, int) -> bool {
    |q: nat, u: int, p: int| port_box_empty(dd, q, u, p)
}

/// Input `p` of unit `u` has its source, or has no point.
#[verifier::opaque]
pub open spec fn port_read_ok(dd: Deployment, q: nat, u: int, p: int) -> bool {
    port_ok(dd, q, u, p) || port_box_empty(dd, q, u, p)
}

/// Exit fact `x` of plan `q`, if a `Stores`, has its source.
#[verifier::opaque]
pub open spec fn exit_ok(dd: Deployment, q: nat, x: int) -> bool {
    (dd.plans[q as int].exit[x] is Stores) ==> (read_found(
        dd,
        q,
        dd.plans[q as int].units.len() as int,
        dd.plans[q as int].exit[x],
    ) || pieces_found(dd, q, dd.plans[q as int].units.len() as int, dd.plans[q as int].exit[x]))
}

/// Every read of plan `q` has its source, and no port takes zero points.
#[verifier::opaque]
pub open spec fn plan_reads_found(dd: Deployment, q: nat) -> bool {
    &&& forall|u: int, p: int|
        0 <= u < dd.plans[q as int].units.len() && 0 <= p < contract_of(dd, q, u).inputs.len()
            ==> #[trigger] port_read_ok(dd, q, u, p)
    &&& forall|x: int| 0 <= x < dd.plans[q as int].exit.len() ==> #[trigger] exit_ok(dd, q, x)
}

/// A port with no point stores its named values at every record the premises admit.
proof fn lemma_empty_direct(dd: Deployment, q: nat, u: int, p: int)
    requires
        port_box_empty(dd, q, u, p),
    ensures
        port_direct(dd, q, u, p),
{
    reveal(port_direct);
    reveal(port_box_empty);
    let port = contract_of(dd, q, u).inputs[p];
    let v = port.view;
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(dd, w, st, env) && entry_fresh(dd, st) && st.plan == q && outputs_before(
            w.codecs,
            dd,
            st,
            env,
            u,
        ) implies port_stored(
        w.codecs,
        entry(st.units[u]),
        st.args,
        st.names,
        port,
        plan_unit(dd, q, u).binding.inputs[p],
        env,
    ) by {
        reveal(invocation_args_ok);
        assert(args_ok(dd, q, st.args));
        assert forall|pt: Point| #[trigger]
            in_box(st.args, pt, v.rank, v.bounds) implies false by {}
    }
}

/// **Every plan's reads found give the value source form**, outside the ports with no point, which
/// are proved by hand.
pub proof fn lemma_values_src(dd: Deployment)
    requires
        forall|q: nat| q < dd.plans.len() ==> #[trigger] plan_reads_found(dd, q),
    ensures
        values_src_but(dd, empty_ports(dd)),
        ports_direct(dd, empty_ports(dd)),
{
    reveal(values_src_but);
    reveal(ports_direct);
    reveal(port_read_ok);
    let skip = empty_ports(dd);
    assert forall|q: nat, u: int, p: int|
        q < dd.plans.len() && 0 <= u < dd.plans[q as int].units.len() && 0 <= p < contract_of(
            dd,
            q,
            u,
        ).inputs.len() && #[trigger] skip(q, u, p) implies port_direct(dd, q, u, p) by {
        lemma_empty_direct(dd, q, u, p);
    }
    reveal(plan_reads_found);
    reveal(port_ok);
    reveal(read_found);
    reveal(port_found_any);
    reveal(port_src_found);
    reveal(exit_found_any);
    reveal(exit_val_found);
    assert forall|q: nat, args: Args, u: int, p: int|
        q < dd.plans.len() && args_ok(dd, q, args) && 0 <= u < dd.plans[q as int].units.len() && 0
            <= p < contract_of(dd, q, u).inputs.len() && !skip(
            q,
            u,
            p,
        ) implies #[trigger] port_found_any(dd, q, args, u, p) by {
        assert(plan_reads_found(dd, q));
        assert(port_read_ok(dd, q, u, p));
        let a = in_stores(dd, q, u, p);
        assert(port_ok(dd, q, u, p));
        if read_found(dd, q, u, a) {
            let s = choose|s: ValSrc| #[trigger]
                val_src_ok(dd, q, u, a, s) && forall|args: Args| #[trigger]
                    args_ok(dd, q, args) ==> vals_quiet(dd, q, args, src_lo(s), u, a);
            lemma_plain_carry(dd, q, args, u, a, s);
            assert(src_carry(dd, q, args, u, a, s, Seq::empty()));
        } else if pieces_found(dd, q, u, a) {
            reveal(pieces_found);
            assert(args_ok(dd, q, args));
        } else {
            reveal(part_found);
            assert(part_found(dd, q, u, a));
            assert(args_ok(dd, q, args));
        }
    }
    assert forall|q: nat, u: int, p: int|
        q < dd.plans.len() && 0 <= u < dd.plans[q as int].units.len() && 0 <= p < contract_of(
            dd,
            q,
            u,
        ).inputs.len() && !skip(q, u, p) implies (#[trigger] contract_of(
        dd,
        q,
        u,
    ).inputs[p]).zero.len() == 0 by {
        assert(plan_reads_found(dd, q));
        assert(port_read_ok(dd, q, u, p));
        assert(port_ok(dd, q, u, p));
    }
    assert forall|q: nat, args: Args, x: int|
        q < dd.plans.len() && args_ok(dd, q, args) && 0 <= x < dd.plans[q as int].exit.len() && (
        dd.plans[q as int].exit[x] is Stores) implies #[trigger] exit_found_any(dd, q, args, x) by {
        assert(plan_reads_found(dd, q));
        let (n, a) = (dd.plans[q as int].units.len() as int, dd.plans[q as int].exit[x]);
        assert(exit_ok(dd, q, x));
        reveal(exit_ok);
        if read_found(dd, q, n, a) {
            let s = choose|s: ValSrc| #[trigger]
                val_src_ok(dd, q, n, a, s) && forall|args: Args| #[trigger]
                    args_ok(dd, q, args) ==> vals_quiet(dd, q, args, src_lo(s), n, a);
            lemma_plain_carry(dd, q, args, n, a, s);
            assert(src_carry(dd, q, args, n, a, s, Seq::empty()));
        } else {
            reveal(pieces_found);
            assert(pieces_found(dd, q, n, a));
            assert(args_ok(dd, q, args));
        }
    }
}

// ---------------------------------------------------------------- Disjoint units
/// No event of units `lo..c` of plan `q` writes the `Stores` `(v, t)`.
#[verifier::opaque]
pub open spec fn units_disjoint(
    d: DeploymentData,
    q: int,
    lo: int,
    c: int,
    v: ViewData,
    t: TargetData,
) -> bool {
    forall|u3: int, j3: int|
        lo <= u3 < c && 0 <= j3 < unit_contract(d, q, u3).events@.len() ==> #[trigger] event_misses(
            d.plans@[q].frame,
            unit_contract(d, q, u3).events@[j3],
            v,
            t,
        )
}

/// Units disjoint from the read give `vals_quiet` at every argument the frame admits.
pub proof fn lemma_units_disjoint(
    d: DeploymentData,
    q: nat,
    lo: int,
    c: int,
    v: ViewData,
    t: TargetData,
)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= lo,
        c <= d.plans@[q as int].units@.len(),
        units_disjoint(d, q as int, lo, c, v, t),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> vals_quiet(
                d.den(),
                q,
                args,
                lo,
                c,
                MemAssert::Stores { view: v.den(), target: t.den() },
            ),
{
    reveal(units_disjoint);
    reveal(vals_quiet);
    reveal(ContractData::den);
    let (dd, a) = (d.den(), MemAssert::Stores { view: v.den(), target: t.den() });
    lemma_plan_den(d, q);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies vals_quiet(
        dd,
        q,
        args,
        lo,
        c,
        a,
    ) by {
        assert forall|u3: int, j3: int|
            lo <= u3 < c && 0 <= j3 < contract_of(
                dd,
                q,
                u3,
            ).events.len() implies #[trigger] writes_miss_at(
            contract_of(dd, q, u3).events[j3],
            args,
            a,
        ) by {
            lemma_unit_den(d, q, u3);
            let k = unit_contract(d, q as int, u3);
            assert(contract_of(dd, q, u3).events[j3] == k.events@[j3].den());
            assert(event_misses(d.plans@[q as int].frame, k.events@[j3], v, t));
            lemma_event_misses(dd, q, args, d.plans@[q as int].frame, k.events@[j3], v, t);
            lemma_miss_at(k.events@[j3].den(), args, a);
        }
    }
}

// ---------------------------------------------------------------- Equal data, the core's source
/// An output whose data equals the read is the core's `Out` source.
pub proof fn lemma_out_src(
    d: DeploymentData,
    q: nat,
    u2: nat,
    o: nat,
    c: int,
    rd: (ViewData, TargetData),
)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        u2 < c,
        c <= d.plans@[q as int].units@.len(),
        o < unit_contract(d, q as int, u2 as int).outputs@.len(),
        o < d.plans@[q as int].units@[u2 as int].binding.outputs@.len(),
        unit_contract(d, q as int, u2 as int).outputs@[o as int].view.den() == rd.0.den(),
        d.plans@[q as int].units@[u2 as int].binding.outputs@[o as int].den() == rd.1.den(),
    ensures
        val_src_ok(
            d.den(),
            q,
            c,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            ValSrc::Out(u2, o),
        ),
{
    let dd = d.den();
    let k = unit_contract(d, q as int, u2 as int);
    lemma_unit_den(d, q, u2 as int);
    reveal(ContractData::den);
    reveal(val_src_ok);
    reveal(out_stores);
    assert(contract_of(dd, q, u2 as int).outputs[o as int] == k.outputs@[o as int].den());
}

/// An entry fact whose data equals the read is the core's `Entry` source.
pub proof fn lemma_entry_src(d: DeploymentData, q: nat, x: nat, c: int, rd: (ViewData, TargetData))
    requires
        q < d.plans@.len(),
        x < d.plans@[q as int].entry@.len(),
        d.plans@[q as int].entry@[x as int].den() == (MemAssert::Stores {
            view: rd.0.den(),
            target: rd.1.den(),
        }),
    ensures
        val_src_ok(
            d.den(),
            q,
            c,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            ValSrc::Entry(x),
        ),
{
    lemma_plan_den(d, q);
    reveal(val_src_ok);
}

/// A data exit fact that is no `Stores`, or whose read has its source, is `exit_ok`.
proof fn lemma_exit_ok(d: DeploymentData, q: nat, x: int)
    requires
        q < d.plans@.len(),
        0 <= x < d.plans@[q as int].exit@.len(),
        (d.plans@[q as int].exit@[x].den() is Stores) ==> (read_found(
            d.den(),
            q,
            d.plans@[q as int].units@.len() as int,
            d.plans@[q as int].exit@[x].den(),
        ) || pieces_found(
            d.den(),
            q,
            d.plans@[q as int].units@.len() as int,
            d.plans@[q as int].exit@[x].den(),
        )),
    ensures
        exit_ok(d.den(), q, x),
{
    lemma_plan_den(d, q);
    reveal(exit_ok);
}

/// A port whose data read has its source is `port_ok`.
proof fn lemma_port_ok(d: DeploymentData, q: nat, u: int, i: int)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= u < d.plans@[q as int].units@.len(),
        0 <= i < unit_contract(d, q as int, u).inputs@.len(),
        i < d.plans@[q as int].units@[u].binding.inputs@.len(),
        unit_contract(d, q as int, u).inputs@[i].zero@.len() == 0,
        read_found(
            d.den(),
            q,
            u,
            MemAssert::Stores {
                view: unit_contract(d, q as int, u).inputs@[i].view.den(),
                target: d.plans@[q as int].units@[u].binding.inputs@[i].den(),
            },
        ) || pieces_found(
            d.den(),
            q,
            u,
            MemAssert::Stores {
                view: unit_contract(d, q as int, u).inputs@[i].view.den(),
                target: d.plans@[q as int].units@[u].binding.inputs@[i].den(),
            },
        ) || part_found(
            d.den(),
            q,
            u,
            MemAssert::Stores {
                view: unit_contract(d, q as int, u).inputs@[i].view.den(),
                target: d.plans@[q as int].units@[u].binding.inputs@[i].den(),
            },
        ),
    ensures
        port_ok(d.den(), q, u, i),
{
    let dd = d.den();
    let k = unit_contract(d, q as int, u);
    lemma_unit_den(d, q, u);
    reveal(ContractData::den);
    reveal(in_stores);
    reveal(port_ok);
    assert(contract_of(dd, q, u).inputs[i] == k.inputs@[i].den());
}

// ---------------------------------------------------------------- One read, checked
/// The refusal of rule ReachingDefs at a unit's port, or (with `unit` `None`) at an exit fact.
fn refuse(q: usize, at: (Option<usize>, usize), cause: &'static str, values: Vec<i64>) -> (r:
    Refusal) {
    let unit = match at.0 {
        Some(u) => Some(UnitIx(u as u64)),
        None => None,
    };
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit,
            contract: None,
            buffer: None,
            port: Some(at.1 as u64),
            node: None,
        },
        values,
    }
}

/// The refusal of a writer between the source and the reader: unit `u`, event `j`.
pub fn refuse_between(q: usize, at: (Option<usize>, usize), u: usize, j: usize) -> (r: Refusal) {
    refuse(q, at, CAUSE_WRITER_BETWEEN, vec![u as i64, j as i64])
}

/// The same where a question was given up (`CAUSE_BETWEEN_GIVEN_UP`).
pub fn refuse_between_given_up(q: usize, at: (Option<usize>, usize), u: usize, j: usize) -> (r:
    Refusal) {
    refuse(q, at, CAUSE_BETWEEN_GIVEN_UP, vec![u as i64, j as i64])
}

/// The refusal of a read that leaves its buffers (`CAUSE_READ_OUTSIDE`).
pub fn refuse_outside(q: usize, at: (Option<usize>, usize)) -> (r: Refusal) {
    refuse(q, at, CAUSE_READ_OUTSIDE, vec![])
}

/// The view's cells load an index word.
pub fn cells_load_word(cs: &Vec<CellData>) -> (r: bool) {
    let mut i: usize = 0;
    while i < cs.len()
        decreases cs@.len() - i,
    {
        if cs[i].offset.words.len() != 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// The contract of unit `u` of plan `q`.
pub fn contract_at(d: &DeploymentData, q: usize, u: usize) -> (k: &ContractData)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        u < d.plans@[q as int].units@.len(),
    ensures
        *k == unit_contract(*d, q as int, u as int),
{
    proof {
        reveal(contracts_named);
        assert(d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len());
    }
    let ci = d.plans[q].units[u].contract.0;
    let n = d.contracts.len();
    proof {
        assert(ci as int == d.plans@[q as int].units@[u as int].contract.0 as int);
        assert((ci as int) < (n as int));
    }
    &d.contracts[ci as usize]
}

/// An output of unit `u2 < c` that stores the read `(v, t)` verbatim.
fn find_out_at(
    d: &DeploymentData,
    q: usize,
    u2: usize,
    c: usize,
    rd: (&ViewData, &TargetData),
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        u2 < c,
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some(o) ==> val_src_ok(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            ValSrc::Out(u2 as nat, o as nat),
        ),
{
    let k = contract_at(d, q, u2);
    let b = &d.plans[q].units[u2].binding;
    let n = if k.outputs.len() < b.outputs.len() {
        k.outputs.len()
    } else {
        b.outputs.len()
    };
    count(steps, n as u64);
    let mut o: usize = 0;
    while o < n
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            u2 < c,
            c <= d.plans@[q as int].units@.len(),
            o <= n,
            n <= k.outputs@.len(),
            n <= b.outputs@.len(),
            *k == unit_contract(*d, q as int, u2 as int),
            *b == d.plans@[q as int].units@[u2 as int].binding,
        decreases n - o,
    {
        if view_eq(&k.outputs[o].view, rd.0) && target_eq(&b.outputs[o], rd.1) {
            proof {
                lemma_out_src(*d, q as nat, u2 as nat, o as nat, c as int, (*rd.0, *rd.1));
            }
            return Some(o);
        }
        o += 1;
    }
    None
}

/// The latest output of a unit before `c` that stores the read `(v, t)` verbatim.
fn find_out(
    d: &DeploymentData,
    q: usize,
    c: usize,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((w, o)) ==> w < c && val_src_ok(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: v.den(), target: t.den() },
            ValSrc::Out(w as nat, o as nat),
        ),
{
    let mut u2 = c;
    while u2 > 0
        invariant
            u2 <= c,
            c <= d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
        decreases u2,
    {
        u2 -= 1;
        count(steps, 1);
        if let Some(o) = find_out_at(d, q, u2, c, (v, t), steps) {
            return Some((u2, o));
        }
    }
    None
}

/// An entry fact that stores the read `(v, t)` verbatim.
fn find_entry(
    d: &DeploymentData,
    q: usize,
    c: usize,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(x) ==> val_src_ok(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: v.den(), target: t.den() },
            ValSrc::Entry(x as nat),
        ),
{
    let p = &d.plans[q];
    count(steps, p.entry.len() as u64);
    let mut x: usize = 0;
    while x < p.entry.len()
        invariant
            x <= p.entry@.len(),
            *p == d.plans@[q as int],
            q < d.plans@.len(),
        decreases p.entry@.len() - x,
    {
        if let AssertData::Stores { view: ev, target: et } = &p.entry[x] {
            if view_eq(ev, v) && target_eq(et, t) {
                proof {
                    reveal(AssertData::den);
                    lemma_entry_src(*d, q as nat, x as nat, c as int, (*v, *t));
                }
                return Some(x);
            }
        }
        x += 1;
    }
    None
}

/// The latest output before unit `c` that stores the read `rd` verbatim, looked up by its node when
/// the plan's sources are indexed (each candidate checked as `find_out_at` checks it), else
/// searched unit by unit.
fn find_out_any(
    d: &DeploymentData,
    q: usize,
    six: &Option<SourceIndex>,
    c: usize,
    rd: (&ViewData, &TargetData),
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((w, o)) ==> w < c && val_src_ok(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            ValSrc::Out(w as nat, o as nat),
        ),
{
    let row = match six {
        Some(x) => x.outs.list(rd.1.node.base.0 as usize),
        None => None,
    };
    let row = match row {
        Some(row) => row,
        None => {
            return find_out(d, q, c, rd.0, rd.1, steps);
        },
    };
    count(steps, add_steps(row.len() as u64, 1));
    let mut j = row.len();
    while j > 0
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            c <= d.plans@[q as int].units@.len(),
            j <= row@.len(),
        decreases j,
    {
        j -= 1;
        let u2 = row[j].0;
        if u2 < c {
            if let Some(o) = find_out_at(d, q, u2, c, rd, steps) {
                return Some((u2, o));
            }
        }
    }
    None
}

/// An entry fact that stores the read `rd` verbatim, looked up by its node when the plan's sources
/// are indexed, else searched fact by fact.
fn find_entry_any(
    d: &DeploymentData,
    q: usize,
    six: &Option<SourceIndex>,
    c: usize,
    rd: (&ViewData, &TargetData),
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(x) ==> val_src_ok(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
            ValSrc::Entry(x as nat),
        ),
{
    let row = match six {
        Some(x) => x.entries.list(rd.1.node.base.0 as usize),
        None => None,
    };
    let row = match row {
        Some(row) => row,
        None => {
            return find_entry(d, q, c, rd.0, rd.1, steps);
        },
    };
    let p = &d.plans[q];
    count(steps, add_steps(row.len() as u64, 1));
    let mut j: usize = 0;
    while j < row.len()
        invariant
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            j <= row@.len(),
        decreases row@.len() - j,
    {
        let x = row[j];
        if x < p.entry.len() {
            if let AssertData::Stores { view: ev, target: et } = &p.entry[x] {
                if view_eq(ev, rd.0) && target_eq(et, rd.1) {
                    proof {
                        reveal(AssertData::den);
                        lemma_entry_src(*d, q as nat, x as nat, c as int, (*rd.0, *rd.1));
                    }
                    return Some(x);
                }
            }
        }
        j += 1;
    }
    None
}

/// Every event of units `span.0..span.1` of plan `q` misses the read `(v, t)`.
pub fn check_between(
    d: &DeploymentData,
    q: usize,
    span: (usize, usize),
    v: &ViewData,
    t: &TargetData,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        span.1 <= d.plans@[q as int].units@.len(),
        view_fits(d.plans@[q as int].frame, *v),
        name_fits(d.plans@[q as int].frame, *v, *t),
    ensures
        r is Ok ==> units_disjoint(*d, q as int, span.0 as int, span.1 as int, *v, *t),
{
    check_units_disjoint(d, q, &None, span, (v, t), at, steps)
}

/// **The read `(v, t)` before unit `c` of plan `q` has a verbatim source, and every unit between
/// misses it**, or it has its value in pieces (`pieces_found`). `at` names the read in a refusal. A
/// read that names its value by another GPU's tables is looked for in its own words (`own_words`).
fn check_read(
    d: &DeploymentData,
    q: usize,
    ix: &PlanIndex,
    c: usize,
    rd: (&ViewData, &TargetData),
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ix.nodes),
        spans_ok(*d, q as int, ix.spans),
        c <= d.plans@[q as int].units@.len(),
        ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r is Ok ==> read_found(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
        ) || pieces_found(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
        ),
{
    let Some((v, t)) = find_own_read(rd.0, rd.1) else {
        return check_read_as_named(d, q, ix, c, rd, at, steps);
    };
    if !check_read_in_own_words(
        d,
        &ReadAt { q, c, at, ns: ix.nodes, spans: &ix.spans },
        (&v, &t),
        rd,
        steps,
    ) {
        return Err(refuse(q, at, CAUSE_OWN_WORDS, vec![]));
    }
    check_read_as_named(d, q, ix, c, (&v, &t), at, steps)?;
    proof {
        reveal(stores_den);
        lemma_read_through(d.den(), q as nat, c as int, stores_den(v, t), stores_den(*rd.0, *rd.1));
    }
    Ok(())
}

/// `check_read`, for a read as its name stands.
fn check_read_as_named(
    d: &DeploymentData,
    q: usize,
    ix: &PlanIndex,
    c: usize,
    rd: (&ViewData, &TargetData),
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ix.nodes),
        spans_ok(*d, q as int, ix.spans),
        c <= d.plans@[q as int].units@.len(),
        ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r is Ok ==> read_found(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
        ) || pieces_found(
            d.den(),
            q as nat,
            c as int,
            MemAssert::Stores { view: rd.0.den(), target: rd.1.den() },
        ),
{
    let (v, t) = rd;
    // A read the plan's hints name as pieces is checked from its row, with no search for a verbatim
    // source (the row is found by halves, so a plan of many such reads stays linear). Each piece
    // checks its own source's words and fit, and the reindex check relates the read to it, so the
    // read's own word and fit tests below are not needed on this path.
    if let Some((g, ps)) = find_pieces(&d.plans[q].hints, at, steps) {
        return check_pieces(
            d,
            &ReadAt { q, c, at, ns: ix.nodes, spans: &ix.spans },
            v,
            t,
            (g, ps),
            &ix.writers,
            steps,
        );
    }
    if cells_load_word(&v.cells) {
        return Err(refuse(q, at, CAUSE_WORD_READ, vec![]));
    }
    if !check_view_fits(&d.plans[q].frame, v, steps) {
        return Err(refuse(q, at, CAUSE_READ_OUTSIDE, vec![]));
    }
    if !name_fits_x(&d.plans[q].frame, v, t, steps) {
        return Err(refuse(q, at, CAUSE_NAME_OUTSIDE, vec![]));
    }
    let ghost (dd, a) = (d.den(), MemAssert::Stores { view: v.den(), target: t.den() });
    let ghost s: ValSrc;
    let lo = match find_out_any(d, q, &ix.sources, c, (v, t), steps) {
        Some((w, o)) => {
            proof {
                s = ValSrc::Out(w as nat, o as nat);
            }
            w + 1
        },
        None => match find_entry_any(d, q, &ix.sources, c, (v, t), steps) {
            Some(x) => {
                proof {
                    s = ValSrc::Entry(x as nat);
                }
                0
            },
            None => {
                if let Some(r) = check_same(
                    d,
                    &ReadAt { q, c, at, ns: ix.nodes, spans: &ix.spans },
                    v,
                    t,
                    &ix.writers,
                    steps,
                ) {
                    r?;
                    proof {
                        reveal(stores_den);
                    }
                    return Ok(());
                }
                if let Some(r) = check_query(
                    d,
                    &ReadAt { q, c, at, ns: ix.nodes, spans: &ix.spans },
                    v,
                    t,
                    &ix.writers,
                    steps,
                ) {
                    r?;
                    proof {
                        reveal(stores_den);
                    }
                    return Ok(());
                }
                return Err(refuse(q, at, CAUSE_NO_SOURCE, vec![]));
            },
        },
    };
    // The writers of the read's tiles only, when the plan's tiles are numbered and the read's
    // buffers all have one.
    check_units_disjoint(d, q, &ix.writers, (lo, c), (v, t), at, steps)?;
    proof {
        reveal(src_lo);
        assert(val_src_ok(dd, q as nat, c as int, a, s) && src_lo(s) == lo as int);
        lemma_units_disjoint(*d, q as nat, lo as int, c as int, *v, *t);
        reveal(read_found);
        assert(val_src_ok(dd, q as nat, c as int, a, s));
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies vals_quiet(
            dd,
            q as nat,
            args,
            src_lo(s),
            c as int,
            a,
        ) by {
            assert(vals_quiet(dd, q as nat, args, lo as int, c as int, a));
        }
    }
    Ok(())
}

/// Bound `k` of port view `v` is never positive over plan `q`'s ranges, so the view has no point.
spec fn empty_bound(d: DeploymentData, q: int, v: ViewData, k: int) -> bool {
    &&& 0 <= k < v.bounds@.len()
    &&& signed(d.plans@[q].frame.params@, v.bounds@[k].den(), -1)
}

/// `port_box_empty`, decided: some bound of the view names parameters only and is never positive
/// over the frame's ranges.
fn check_port_box_empty(d: &DeploymentData, q: usize, v: &ViewData) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> exists|k: int| #[trigger] empty_bound(*d, q as int, *v, k),
{
    let ps = &d.plans[q].frame.params;
    let mut k: usize = 0;
    while k < v.bounds.len()
        invariant
            q < d.plans@.len(),
            *ps == d.plans@[q as int].frame.params,
            k <= v.bounds@.len(),
        decreases v.bounds@.len() - k,
    {
        if check_scaled_not_negative(ps, &v.bounds[k], -1) {
            proof {
                assert(empty_bound(*d, q as int, *v, k as int));
            }
            return true;
        }
        k += 1;
    }
    false
}

/// A never-positive bound of port `p`'s view gives `port_box_empty`.
proof fn lemma_port_box_empty(d: DeploymentData, q: nat, u: int, p: int)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= u < d.plans@[q as int].units@.len(),
        0 <= p < unit_contract(d, q as int, u).inputs@.len(),
        exists|k: int| #[trigger]
            empty_bound(d, q as int, unit_contract(d, q as int, u).inputs@[p].view, k),
    ensures
        port_box_empty(d.den(), q, u, p),
{
    let dd = d.den();
    let v = unit_contract(d, q as int, u).inputs@[p].view;
    let k = choose|k: int| #[trigger] empty_bound(d, q as int, v, k);
    lemma_unit_den(d, q, u);
    assert(contract_of(dd, q, u).inputs[p].view == v.den()) by {
        reveal(ContractData::den);
    }
    assert(v.den().bounds == linears_den(v.bounds@) && v.den().rank == v.rank as nat) by {
        reveal(ViewData::den);
    }
    reveal(port_box_empty);
    reveal(signed);
    let f = d.plans@[q as int].frame;
    let b = v.bounds@[k].den();
    assert forall|args: Args, pt: Point|
        #![trigger in_box(args, pt, v.den().rank, v.den().bounds), args_ok(dd, q, args)]
        args_ok(dd, q, args) implies !in_box(args, pt, v.den().rank, v.den().bounds) by {
        lemma_frame_params(dd, q, args, f);
        assert(eval_linear(args, pt, b) is Some && -1 * eval_linear(args, pt, b)->Some_0 >= 0);
        assert(v.den().bounds[k] == b);
    }
}

/// `check_read` of input `i` of unit `u`. A GPU's read of kept rows, whose plan row names pieces,
/// is asked as the step's, of which it is a part (`card_rows`).
fn check_port_read(
    d: &DeploymentData,
    q: usize,
    ix: &PlanIndex,
    u: usize,
    rd: (&ViewData, &TargetData),
    i: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ix.nodes),
        spans_ok(*d, q as int, ix.spans),
        u <= d.plans@[q as int].units@.len(),
        ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r is Ok ==> ({
            let a = MemAssert::Stores { view: rd.0.den(), target: rd.1.den() };
            read_found(d.den(), q as nat, u as int, a) || pieces_found(
                d.den(),
                q as nat,
                u as int,
                a,
            ) || part_found(d.den(), q as nat, u as int, a)
        }),
{
    let (v, t) = rd;
    let at = (Some(u), i);
    if let Some(row) = find_pieces(&d.plans[q].hints, at, steps) {
        let here = ReadAt { q, c: u, at, ns: ix.nodes, spans: &ix.spans };
        if let Some((v2, t2)) = check_card_read(d, &here, v, t, steps)? {
            check_pieces(d, &here, &v2, &t2, row, &ix.writers, steps)?;
            proof {
                lemma_part_found(
                    d.den(),
                    q as nat,
                    u as int,
                    MemAssert::Stores { view: v2.den(), target: t2.den() },
                    MemAssert::Stores { view: v.den(), target: t.den() },
                );
            }
            return Ok(());
        }
    }
    check_read(d, q, ix, u, rd, at, steps)
}

// ---------------------------------------------------------------- Every read of a plan, checked
/// Every input port of unit `u` of plan `q` has its source, and none takes zero points.
fn check_unit_reads(d: &DeploymentData, q: usize, ix: &PlanIndex, u: usize, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ix.nodes),
        spans_ok(*d, q as int, ix.spans),
        u < d.plans@[q as int].units@.len(),
        ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r is Ok ==> forall|p2: int|
            0 <= p2 < contract_of(d.den(), q as nat, u as int).inputs.len()
                ==> #[trigger] port_read_ok(d.den(), q as nat, u as int, p2),
{
    let ghost dd = d.den();
    let k = contract_at(d, q, u);
    let b = &d.plans[q].units[u].binding;
    proof {
        lemma_unit_den(*d, q as nat, u as int);
        reveal(ContractData::den);
        assert(contract_of(dd, q as nat, u as int).inputs.len() == k.inputs@.len());
    }
    if b.inputs.len() < k.inputs.len() {
        return Err(refuse(q, (Some(u), b.inputs.len()), CAUSE_VALUE_SHORT_INPUTS, vec![]));
    }
    let mut i: usize = 0;
    while i < k.inputs.len()
        invariant
            links_ready(*d, *ix.nodes),
            spans_ok(*d, q as int, ix.spans),
            dd == d.den(),
            i <= k.inputs@.len(),
            k.inputs@.len() <= b.inputs@.len(),
            u < d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *k == unit_contract(*d, q as int, u as int),
            *b == d.plans@[q as int].units@[u as int].binding,
            contract_of(dd, q as nat, u as int).inputs.len() == k.inputs@.len(),
            ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
            forall|p2: int| 0 <= p2 < i ==> #[trigger] port_read_ok(dd, q as nat, u as int, p2),
        decreases k.inputs@.len() - i,
    {
        if check_port_box_empty(d, q, &k.inputs[i].view) {
            // A port with no point at any argument needs no source.
            proof {
                lemma_port_box_empty(*d, q as nat, u as int, i as int);
                reveal(port_read_ok);
            }
        } else {
            if k.inputs[i].zero.len() != 0 {
                return Err(Refusal::Unsupported(UNSUPPORTED_ZERO_POINTS));
            }
            check_port_read(d, q, ix, u, (&k.inputs[i].view, &b.inputs[i]), i, steps)?;
            proof {
                lemma_port_ok(*d, q as nat, u as int, i as int);
                reveal(port_read_ok);
            }
        }
        i += 1;
    }
    Ok(())
}

/// Every `Stores` exit fact of plan `q` has its source.
fn check_exit_reads(d: &DeploymentData, q: usize, ix: &PlanIndex, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ix.nodes),
        spans_ok(*d, q as int, ix.spans),
        ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
    ensures
        r is Ok ==> forall|x: int|
            0 <= x < d.plans@[q as int].exit@.len() ==> #[trigger] exit_ok(d.den(), q as nat, x),
{
    let p = &d.plans[q];
    let n = p.units.len();
    count(steps, p.exit.len() as u64);
    let mut x: usize = 0;
    while x < p.exit.len()
        invariant
            links_ready(*d, *ix.nodes),
            spans_ok(*d, q as int, ix.spans),
            x <= p.exit@.len(),
            *p == d.plans@[q as int],
            n == p.units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            ix.writers matches Some(x3) ==> index_ok(*d, q as int, x3),
            forall|x2: int| 0 <= x2 < x ==> #[trigger] exit_ok(d.den(), q as nat, x2),
        decreases p.exit@.len() - x,
    {
        if let AssertData::Stores { view, target } = &p.exit[x] {
            check_read(d, q, ix, n, (view, target), (None, x), steps)?;
        }
        proof {
            reveal(AssertData::den);
            lemma_exit_ok(*d, q as nat, x as int);
        }
        x += 1;
    }
    Ok(())
}

/// **Every read of plan `q` has its source**, and no port takes zero points.
fn check_plan_reads(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    answers: &Arc<SharedAnswers>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        links_ready(*d, *ns),
    ensures
        r is Ok ==> plan_reads_found(d.den(), q as nat),
{
    let ghost dd = d.den();
    let p = &d.plans[q];
    check_hints_order(&p.hints, q, steps)?;
    count(steps, p.units.len() as u64);
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            u <= p.units@.len(),
            *p == d.plans@[q as int],
            forall|u2: int|
                0 <= u2 < u ==> (#[trigger] p.units@[u2]).contract.0 < d.contracts@.len(),
        decreases p.units@.len() - u,
    {
        if p.units[u].contract.0 >= d.contracts.len() as u64 {
            return Err(
                refuse(
                    q,
                    (Some(u), 0),
                    CAUSE_VALUE_NO_CONTRACT,
                    vec![p.units[u].contract.0 as i64],
                ),
            );
        }
        u += 1;
    }
    proof {
        reveal(contracts_named);
        assert(contracts_named(*d, q as int));
        lemma_plan_den(*d, q as nat);
    }
    let ix = build_plan_index(d, ns, q, answers, steps);
    let n = p.units.len();
    let mut u: usize = 0;
    while u < n
        invariant
            links_ready(*d, *ix.nodes),
            spans_ok(*d, q as int, ix.spans),
            dd == d.den(),
            ix.writers matches Some(x) ==> index_ok(*d, q as int, x),
            u <= n,
            n == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            dd.plans.len() == d.plans@.len(),
            dd.plans[q as int].units.len() == n,
            forall|u2: int, p2: int|
                0 <= u2 < u && 0 <= p2 < contract_of(dd, q as nat, u2).inputs.len()
                    ==> #[trigger] port_read_ok(dd, q as nat, u2, p2),
        decreases n - u,
    {
        check_unit_reads(d, q, &ix, u, steps)?;
        u += 1;
    }
    check_exit_reads(d, q, &ix, steps)?;
    proof {
        reveal(plan_reads_found);
    }
    Ok(())
}

/// `check_plan_reads`, asked of each plan. It shares the graph's rows with the check that asks.
struct PlanReads<'a> {
    d: &'a DeploymentData,
    ns: Arc<NodesData>,
    /// What the overlap rule has answered so far, for all plans.
    answers: Arc<SharedAnswers>,
}

impl PerPartCheck for PlanReads<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        links_ready(*self.d, *self.ns)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_reads_found(self.d.den(), p as nat)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_plan_reads(self.d, &self.ns, p, &self.answers, steps)
    }
}

/// Every plan's yes is `plan_reads_found` of every plan.
proof fn lemma_all_reads(q: PlanReads<'_>, yeses: Seq<()>)
    requires
        all_answered(q, yeses),
    ensures
        forall|p: nat| p < q.d.plans@.len() ==> #[trigger] plan_reads_found(q.d.den(), p),
{
    reveal(all_answered);
    assert forall|p: nat| p < q.d.plans@.len() implies #[trigger] plan_reads_found(
        q.d.den(),
        p,
    ) by {
        assert(q.answered(p as int, yeses[p as int]));
    }
}

/// **Every read of every plan has its source, or has no point** (`values_src_but` with the ports
/// that have no point, which `ports_direct` proves by hand): the value half's source form, checked.
/// `hands` ask it of the plans.
pub fn check_value_sources<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    ns: &Arc<NodesData>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        links_ready(*d, **ns),
    ensures
        r is Ok ==> values_src_but(d.den(), empty_ports(d.den())) && ports_direct(
            d.den(),
            empty_ports(d.den()),
        ),
{
    let question = PlanReads { d, ns: Arc::clone(ns), answers: Arc::new(SharedAnswers::new()) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_all_reads(asked, _yeses@);
        assert(d.den().plans.len() == d.plans@.len());
        lemma_values_src(d.den());
    }
    Ok(())
}

} // verus!
