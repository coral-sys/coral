//! **A decision that several devices make is compared** (`plan_compared`).
//!
//! A unit may compute one deciding node on several devices, and each device keeps its own copy of
//! what it took. Two choices that differ may both be acceptable, so that each device's choice is
//! right does not say that they are one, and then the devices add parts of two answers. No contract
//! can say that they are one: an event states a fact of its own launch's devices alone. So the plan
//! compares them, and this is the check that it does. For each such decision a later unit
//!
//! - copies EACH device's own stored copy, as the deciding unit left it: an output of the later
//!   unit whose source is an input port that reads that very copy, with no write in between. A
//!   copied output has its input's bytes also in a record whose result is wrong (core's
//!   `copies_exact`), so whose copy it is can be read off the plan. A gather that brings the first
//!   device's list in every place gives outputs that all copy one port;
//! - ends with one event whose integer facts say: where the count's word is 0, the copies hold the
//!   same numbers at every place (`zero_means_same`).
//!
//! A decision with one right answer that each device makes from exact copies needs no comparison
//! (`one_answer`).
//!
//! All copies of a decision have the same places, so none is a row short; and a unit that decides
//! on several devices stores its decision on every device where it runs, for a decision that is
//! stored nowhere is compared nowhere.
//!
//! What `check_plan_compared` gives is where the counts stand (`ListCount`). That each of them
//! reaches the host is asked by `count_reaches_host`.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#[cfg(verus_keep_ghost)]
use crate::values_disjoint::event_misses;
use crate::values_disjoint::check_event_misses;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::read_places::name_fits;
use crate::one_answer::{check_answer_is_one, check_by_params, makes_decisions};
use crate::reindex_words_x::copy_word;
#[cfg(verus_keep_ghost)]
use crate::one_answer::{answer_is_one, by_params};
use crate::values_disjoint::name_fits_x;
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{build_index, check_units_disjoint, WriterIndex};
use crate::values_src::contract_at;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, unit_contract, units_disjoint};
#[cfg(verus_keep_ghost)]
use crate::zero_means_same::{
    four_times, lemma_same_by_first, lemma_zero_means_same, zero_linear, one_word, same_places,
    same_read, says_at_least, zero_means_same,
};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::buffer_wf;
use coral_plan_ir::place::buffer_ok;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::view_fits;
use coral_plan_analysis::inside::check_view_fits;
use coral_plan_analysis::ranges::Ivl;
use coral_plan_analysis::shared_answers::SharedAnswers;
use std::sync::Arc;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::span::within;
use coral_plan_analysis::span::check_cell_within_span;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

mod working_devices;
use working_devices::{devices_of, find_working_devices};

verus! {

/// No later unit copies every device's stored copy of a decision.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOWHERE: &'static str = "a decision made on several devices is compared nowhere";

/// A later unit has a copy for each device, and one device's own is not among what they copy.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ANOTHERS: &'static str = "the copy compared for a device is another device's";

/// A unit writes a device's copy between the decision and the comparison.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const WRITTEN_AGAIN: &'static str =
    "a device's copy of a decision is written again before it is compared";

/// Two devices' copies have not the same places.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const PLACES: &'static str =
    "a device's copy of a decision has other places than another's, or another format";

/// A device's copy is no plain list (`plain_list`): its numbers lie elsewhere than where the device
/// writes, in several cells or in a lane other than 0, or a guard leaves places out.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NOT_PLAIN: &'static str =
    "a device's copy of a decision is not one plain list where the device writes it";

/// The comparing unit takes a device's copy without asking that every number of it is there: a list
/// that was written in part is copied in part, and the count says nothing of the rest.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const MAY_LACK: &'static str =
    "a comparison does not ask that every number of a device's copy is there";

/// The decision is stored in a format in which some bytes are no number: of such a number no copy
/// is promised.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_NUMBER: &'static str =
    "a decision made on several devices is stored in a format that has more than numbers";

/// No event of the comparing unit says that a count of 0 makes the copies the same.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SAYS_NOTHING: &'static str = "a count of 0 does not say that two copies are the same";

/// A unit that decides on several devices leaves the decision unstored on one of them.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HIDDEN: &'static str = "a device takes part in a decision and does not store it";

/// The data names a buffer, an operator or a node that is not listed, or a copy leaves its buffers.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNLISTED: &'static str = "a decision names what is not listed, or leaves its buffers";

// ---------------------------------------------------------------- What a plan has to have
/// What the libraries say and a plan does not: of each format whether all its bytes are numbers
/// (`whole`), of each operator whether it leaves one answer (`sure`). **Who asks the check has to
/// prove both**: a list that says yes to every format, or to a router, makes every plan right.
pub struct LibrarySaid {
    /// By a format's place in the plan's tables.
    pub whole: Vec<bool>,
    /// By an operator's place there.
    pub sure: Vec<bool>,
}

/// Where one comparison's count stands: its unit, its event there, and its word.
#[derive(Clone)]
pub struct ListCount {
    /// The comparing unit.
    pub unit: u64,
    /// The event that counts.
    pub event: u64,
    /// The count.
    pub word: WordData,
}

/// Output `o` of the contract stores body value `b`.
// verus-lint: allow(no-new-open-spec): an index and a source, compared
pub open spec fn stores_body(k: ContractData, o: int, b: int) -> bool {
    0 <= o < k.outputs@.len() && (k.outputs@[o].source matches OperandData::Body(x) && x == b)
}

/// The device of the cell's buffer.
// verus-lint: allow(no-new-open-spec): an index into the frame
pub open spec fn cell_device(f: FrameData, c: CellData) -> u64 {
    f.allocs@[f.buffers@[c.buffer.0 as int].alloc as int].device
}

/// The cells by which the view says where it lies: those that its writer owns, and behind them
/// those that a reader reads.
// verus-lint: allow(no-new-open-spec): one list behind another
pub open spec fn place_of(v: ViewData, i: int) -> CellData {
    if i < v.write_units@.len() {
        v.write_units@[i]
    } else {
        v.cells@[i - v.write_units@.len()]
    }
}

/// How many `place_of` has.
// verus-lint: allow(no-new-open-spec): a sum of two lengths
pub open spec fn places_in(v: ViewData) -> int {
    (v.write_units@.len() + v.cells@.len()) as int
}

/// Every place of every output lies in a buffer that the frame lists, in an allocation that it
/// lists: so each has a device, and two devices are two.
#[verifier::opaque]
pub open spec fn outputs_listed(f: FrameData, k: ContractData) -> bool {
    forall|o: int, i: int|
        #![trigger place_of(k.outputs@[o].view, i)]
        0 <= o < k.outputs@.len() && 0 <= i < places_in(k.outputs@[o].view) ==> buffer_wf(
            f,
            place_of(k.outputs@[o].view, i).buffer.0 as int,
        )
}

/// The view's box and its lane are numbers that the plan's parameters give, so how many items and
/// members it has is known before any memory is read.
#[verifier::opaque]
pub open spec fn plain_box(f: FrameData, v: ViewData) -> bool {
    by_params(f, v.lane) && forall|i: int|
        0 <= i < v.bounds@.len() ==> by_params(f, #[trigger] v.bounds@[i])
}

/// Body value `b` of the contract is a decision.
// verus-lint: allow(no-new-open-spec): two indices and a kind
pub open spec fn is_decision(d: DeploymentData, k: ContractData, b: int) -> bool {
    0 <= b < k.body@.len() && k.body@[b].op < d.reference_graph.kinds@.len()
        && d.reference_graph.kinds@[k.body@[b].op as int] is Discrete
}

/// One of the outputs `os` of the contract lies in part on device `on`.
spec fn lies_on(f: FrameData, k: ContractData, os: Seq<usize>, on: u64) -> bool {
    exists|x: int, i: int|
        #![trigger place_of(k.outputs@[os[x] as int].view, i)]
        0 <= x < os.len() && 0 <= i < places_in(k.outputs@[os[x] as int].view) && cell_device(
            f,
            place_of(k.outputs@[os[x] as int].view, i),
        ) == on
}

/// The contract has a launch on device `on`.
#[verifier::opaque]
pub open spec fn launches_on_device(k: ContractData, on: u64) -> bool {
    exists|j: int, l: int|
        0 <= j < k.events@.len() && 0 <= l < k.events@[j].launches@.len() && (
        #[trigger] k.events@[j].launches@[l]).device == on
}

/// The unit works on device `on`: it runs a launch there, or stores there a value that it computed.
#[verifier::opaque]
pub open spec fn works_on(f: FrameData, k: ContractData, on: u64) -> bool {
    ||| launches_on_device(k, on)
    ||| exists|o: int, i: int|
        #![trigger place_of(k.outputs@[o].view, i)]
        0 <= o < k.outputs@.len() && k.outputs@[o].source is Body && 0 <= i < places_in(
            k.outputs@[o].view,
        ) && cell_device(f, place_of(k.outputs@[o].view, i)) == on
}

/// The contract stores body value `b` on device `on`.
#[verifier::opaque]
pub open spec fn stored_on(f: FrameData, k: ContractData, b: int, on: u64) -> bool {
    exists|o: int, i: int|
        #![trigger place_of(k.outputs@[o].view, i)]
        stores_body(k, o, b) && 0 <= i < places_in(k.outputs@[o].view) && cell_device(
            f,
            place_of(k.outputs@[o].view, i),
        ) == on
}

/// **Decision `b` is of a unit that works on two devices.** Whether the one computes with what the
/// other decided is not asked: a unit that decides and works on several devices stores the decision
/// on each.
#[verifier::opaque]
pub open spec fn decided_among(d: DeploymentData, f: FrameData, k: ContractData, b: int) -> bool {
    is_decision(d, k, b) && exists|x: u64, y: u64|
        x != y && #[trigger] works_on(f, k, x) && #[trigger] works_on(f, k, y)
}

/// Every device on which the unit works stores body value `b`.
#[verifier::opaque]
pub open spec fn stored_where_it_works(f: FrameData, k: ContractData, b: int) -> bool {
    forall|on: u64| #[trigger] works_on(f, k, on) ==> stored_on(f, k, b, on)
}

/// Each number of view `v` is one cell, which lies in the buffer that its device writes, and no
/// guard leaves a place out. So the device that is found by who writes is the device whose numbers
/// are read. (That no word of memory moves a place is asked by `copy_of`, whose fact reads each
/// number at a place without words.) `whole` says of each format whether all its bytes are numbers,
/// as those of an integer format are: a copy is promised for numbers alone. Such a format says what
/// a cell means in lane 0 and in no other, so the list has to lie in lane 0.
// verus-lint: allow(no-new-open-spec): six field tests of one view
pub open spec fn plain_list(v: ViewData, whole: Seq<bool>) -> bool {
    &&& v.codec < whole.len() && whole[v.codec as int]
    &&& v.guards@.len() == 0 && v.cells@.len() == 1 && v.write_units@.len() == 1
        && v.cells@[0].buffer == v.write_units@[0].buffer && v.lane.den() == zero_linear()
}

/// At coordinate `x`, `w` is signed 32-bit word `first + x` of its buffer: what a fact over a flat
/// run reads.
// verus-lint: allow(no-new-open-spec): one form of a word
pub open spec fn consecutive_word(w: WordData, first: int) -> bool {
    w.kind is I32 && w.index.den() == Linear {
        constant: first,
        terms: seq![(1int, Var::Dim(DimId(0)))],
        stride_terms: seq![],
    }
}

/// Fact `a` reads each number of view `v`, whose word is `x`, for every argument in the parameters'
/// ranges `ps`: it is over a flat run of words of `v`'s buffer, in which those of `v` lie. So where
/// it holds, each of them is there.
#[verifier::opaque]
pub open spec fn reads_each(ps: Seq<Ivl>, a: AssertData, v: ViewData, x: WordData) -> bool {
    one_word(v.den(), x.den()) && (a matches AssertData::AllHold {
        rank,
        bounds,
        guards,
        conclusion,
    } && {
        &&& rank == 1 && bounds@.len() == 1 && bounds@[0].terms@.len() == 0
            && bounds@[0].stride_terms@.len() == 0 && guards@.len() == 0
        &&& exists|i: int|
            0 <= i < conclusion.words@.len() && (#[trigger] conclusion.words@[i]).1.buffer.0
                == x.buffer.0 && consecutive_word(
                conclusion.words@[i].1,
                conclusion.words@[i].1.index.constant as int,
            ) && within(
                ps,
                Linear {
                    constant: conclusion.words@[i].1.index.constant as int,
                    terms: seq![],
                    stride_terms: seq![],
                },
                bounds@[0].den(),
                1,
                x.index.den(),
                linears_den(v.bounds@),
                1,
            )
    })
}

/// Some event of contract `k` asks before it runs that every number of input `p` is there.
#[verifier::opaque]
pub open spec fn asked_whole(ps: Seq<Ivl>, k: ContractData, p: int) -> bool {
    exists|j: int, i: int, x: WordData|
        0 <= j < k.events@.len() && 0 <= i < k.events@[j].int_pre@.len() && #[trigger] reads_each(
            ps,
            #[trigger] k.events@[j].int_pre@[i],
            k.inputs@[p].view,
            x,
        )
}

/// Every place of view `v` is of an item and a member that the contract counts: its items are the
/// view's first bound and port `p` has as many members as its second. A copy is exact for those
/// alone.
// verus-lint: allow(no-new-open-spec): two bounds against two counts
pub open spec fn all_counted(k: ContractData, p: int, v: ViewData) -> bool {
    &&& v.bounds@.len() == 3 && k.items.words@.len() == 0 && k.items.linear.den()
        == v.bounds@[0].den()
    &&& k.inputs@[p].members.words@.len() == 0 && k.inputs@[p].members.linear.den()
        == v.bounds@[1].den()
}

/// Output `g` of unit `c` is the copy of output `o` of unit `u`, whole and as `u` left it. Unit `c`
/// does not write the list either: what it asks of the list in the middle of its events was so when
/// it began, and a copy is of what was there then.
#[verifier::opaque]
pub open spec fn copy_of(d: DeploymentData, q: int, u: int, o: int, c: int, g: int) -> bool {
    let (from, to, us) = (unit_contract(d, q, u), unit_contract(d, q, c), d.plans@[q].units@);
    &&& u < c && 0 <= g < to.outputs@.len() && o < us[u].binding.outputs@.len()
    &&& to.outputs@[g].source matches OperandData::Input(p) && p < to.inputs@.len() && p
        < us[c].binding.inputs@.len() && {
        &&& same_read(to.inputs@[p as int].view.den(), from.outputs@[o].view.den())
            && us[c].binding.inputs@[p as int].den() == us[u].binding.outputs@[o].den()
        &&& same_places(from.outputs@[o].view.den(), to.outputs@[g].view.den())
            && to.outputs@[g].live@.len() == 0
        &&& all_counted(to, p as int, to.outputs@[g].view) && asked_whole(
            d.plans@[q].frame.params@,
            to,
            p as int,
        )
        // The port is the list itself: with a guard of its own it would be read as 0 where that
        // does not hold, and with a pin its members would be counted elsewhere.
        &&& to.inputs@[p as int].zero@.len() == 0 && to.inputs@[p as int].pin is None && plain_box(
            d.plans@[q].frame,
            to.outputs@[g].view,
        )
        &&& units_disjoint(
            d,
            q,
            u + 1,
            c + 1,
            to.inputs@[p as int].view,
            us[c].binding.inputs@[p as int],
        )
    }
}

/// No event of the contract behind event `j` writes a number of its output `g`: what a count says
/// of the copies still stands when the unit ends.
#[verifier::opaque]
pub open spec fn stays_behind(
    f: FrameData,
    k: ContractData,
    j: int,
    g: int,
    t: TargetData,
) -> bool {
    forall|i: int|
        j < i < k.events@.len() ==> #[trigger] event_misses(f, k.events@[i], k.outputs@[g].view, t)
}

/// Comparison `x` compares outputs `o` and `o2` of unit `u`: it has a copy of each, its count of 0
/// makes the two the same, and nothing behind the count writes them.
#[verifier::opaque]
pub open spec fn compares(
    d: DeploymentData,
    q: int,
    u: int,
    o: int,
    o2: int,
    x: ListCount,
) -> bool {
    let (k, f, ts) = (
        unit_contract(d, q, x.unit as int),
        d.plans@[q].frame,
        d.plans@[q].units@[x.unit as int].binding.outputs@,
    );
    &&& x.unit < d.plans@[q].units@.len() && x.event < k.events@.len()
    &&& exists|g: int, g2: int| #[trigger]
        copy_of(d, q, u, o, x.unit as int, g) && #[trigger] copy_of(d, q, u, o2, x.unit as int, g2)
            && g < ts.len() && g2 < ts.len() && k.outputs@[g].view.cells@.len() == 1
            && k.outputs@[g2].view.cells@.len() == 1 && stays_behind(f, k, x.event as int, g, ts[g])
            && stays_behind(f, k, x.event as int, g2, ts[g2]) && forall|args: Args| #[trigger]
            zero_means_same(
                args,
                asserts_den(k.events@[x.event as int].int_post@),
                x.word.den(),
                k.outputs@[g].view.den(),
                k.outputs@[g2].view.den(),
            )
}

/// **Every decision that a plan makes on several devices has one right answer (`answer_is_one`) or
/// is compared**, by one of `cs`: each two stored copies of it have the same places, are copied
/// whole and as they were left by one later unit, and are the same where that unit's count is 0.
/// And no device takes part in such a decision without storing it.
#[verifier::opaque]
pub open spec fn plan_compared(
    d: DeploymentData,
    q: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
) -> bool {
    &&& forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> outputs_listed(
            d.plans@[q].frame,
            #[trigger] unit_contract(d, q, u),
        )
    &&& forall|u: int, b: int|
        0 <= u < d.plans@[q].units@.len() && #[trigger] decided_among(
            d,
            d.plans@[q].frame,
            unit_contract(d, q, u),
            b,
        ) ==> decision_done(d, q, u, b, said, cs)
}

/// Comparison `x` compares each two stored copies of decision `b` of unit `u`.
#[verifier::opaque]
pub open spec fn decision_compared(
    d: DeploymentData,
    q: int,
    u: int,
    b: int,
    whole: Seq<bool>,
    x: ListCount,
) -> bool {
    let k = unit_contract(d, q, u);
    forall|o: int, o2: int|
        #![trigger stores_body(k, o, b), stores_body(k, o2, b)]
        stores_body(k, o, b) && stores_body(k, o2, b) ==> plain_list(k.outputs@[o].view, whole)
            && same_places(k.outputs@[o].view.den(), k.outputs@[o2].view.den()) && compares(
            d,
            q,
            u,
            o,
            o2,
            x,
        )
}

// ---------------------------------------------------------------- The check
pub(crate) fn refuse(q: usize, u: usize, b: usize, cause: &'static str, values: Vec<i64>) -> (r:
    Refusal) {
    let mut all = vec![b as i64];
    let mut values = values;
    all.append(&mut values);
    Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site: Site {
            plan: Some(q as u64),
            unit: Some(UnitIx(u as u64)),
            contract: None,
            buffer: None,
            port: None,
            node: None,
        },
        values: all,
    }
}

/// `same_read`, computed.
fn check_same_read(v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        r ==> same_read(v.den(), w.den()),
{
    proof {
        reveal(ViewData::den);
    }
    check_same_places(v, w) && cells_eq(&v.cells, &w.cells)
}

/// `same_places`, computed.
pub(crate) fn check_same_places(v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        r ==> same_places(v.den(), w.den()),
{
    proof {
        reveal(ViewData::den);
    }
    v.rank == w.rank && linears_eq(&v.bounds, &w.bounds) && affines_eq(&v.guards, &w.guards)
        && v.codec == w.codec && linear_eq(&v.lane, &w.lane)
}

/// `all_counted`, computed.
pub(crate) fn check_all_counted(k: &ContractData, p: usize, v: &ViewData) -> (r: bool)
    requires
        p < k.inputs@.len(),
    ensures
        r ==> all_counted(*k, p as int, *v),
{
    let m = &k.inputs[p].members;
    v.bounds.len() == 3 && k.items.words.len() == 0 && linear_eq(&k.items.linear, &v.bounds[0])
        && m.words.len() == 0 && linear_eq(&m.linear, &v.bounds[1])
}

/// Number `x` is one of `r`.
spec fn listed(r: Seq<usize>, x: int) -> bool {
    exists|i: int| 0 <= i < r.len() && #[trigger] r[i] == x
}

/// One number more takes none away.
proof fn lemma_listed_stays(was: Seq<usize>, y: usize)
    ensures
        listed(was.push(y), y as int),
        forall|x: int| #[trigger] listed(was, x) ==> listed(was.push(y), x),
{
    assert(was.push(y)[was.len() as int] == y);
    assert forall|x: int| #[trigger] listed(was, x) implies listed(was.push(y), x) by {
        let i = choose|i: int| 0 <= i < was.len() && #[trigger] was[i] == x;
        assert(was.push(y)[i] == x);
    }
}

/// The outputs of the contract that store body value `b`, in order.
fn outputs_of(k: &ContractData, b: usize, steps: &mut u64) -> (r: Vec<usize>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> stores_body(*k, #[trigger] r@[i] as int, b as int),
        forall|o: int| #[trigger] stores_body(*k, o, b as int) ==> listed(r@, o),
{
    let mut r: Vec<usize> = vec![];
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|i: int| 0 <= i < r@.len() ==> stores_body(*k, #[trigger] r@[i] as int, b as int),
            forall|x: int| x < o && #[trigger] stores_body(*k, x, b as int) ==> listed(r@, x),
        decreases k.outputs@.len() - o,
    {
        count(steps, 1);
        if let OperandData::Body(x) = &k.outputs[o].source {
            if *x == b as u64 {
                let ghost was = r@;
                r.push(o);
                proof {
                    lemma_listed_stays(was, o);
                }
            }
        }
        o += 1;
    }
    r
}

/// The device of a listed buffer.
fn find_cell_device(f: &FrameData, c: &CellData) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> buffer_wf(*f, c.buffer.0 as int) && x == cell_device(*f, *c),
{
    if c.buffer.0 >= f.buffers.len() as u64 || !buffer_ok(f, c.buffer.0 as usize) {
        return None;
    }
    let a = f.buffers[c.buffer.0 as usize].alloc;
    if a >= f.allocs.len() as u64 {
        return None;
    }
    Some(f.allocs[a as usize].device)
}

/// Whether two of the numbers differ; if none do, all are the first.
fn several(ds: &Vec<u64>) -> (r: bool)
    ensures
        r ==> exists|i: int, j: int|
            0 <= i < ds@.len() && 0 <= j < ds@.len() && #[trigger] ds@[i] != #[trigger] ds@[j],
        !r ==> forall|i: int, j: int|
            0 <= i < ds@.len() && 0 <= j < ds@.len() ==> #[trigger] ds@[i] == #[trigger] ds@[j],
{
    let mut i: usize = 0;
    while i < ds.len()
        invariant
            i <= ds@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] ds@[j] == ds@[0],
        decreases ds@.len() - i,
    {
        if ds[i] != ds[0] {
            return true;
        }
        i += 1;
    }
    false
}

/// A fourth of `x`, or nothing of a number below 0: no list starts there. (Verus has no division of
/// signed numbers.)
fn fourth(x: i64) -> (r: Option<i64>) {
    if x < 0 {
        return None;
    }
    Some((x as u64 / 4) as i64)
}

/// The word that each number of the view is, if it is one.
pub(crate) fn word_of_view(v: &ViewData) -> (r: Option<WordData>)
    ensures
        r matches Some(x) ==> one_word(v.den(), x.den()),
{
    if v.cells.len() != 1 {
        return None;
    }
    let c = &v.cells[0];
    let l = &c.offset.linear;
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        let by = match fourth(l.terms[i].0) {
            Some(by) => by,
            None => return None,
        };
        terms.push((by, l.terms[i].1.clone()));
        i += 1;
    }
    let constant = match fourth(l.constant) {
        Some(at) => at,
        None => return None,
    };
    let x = WordData {
        buffer: c.buffer,
        index: LinearData { constant, terms, stride_terms: Vec::new() },
        kind: WordKindData::I32,
    };
    if check_same_one_word(v, &x) {
        Some(x)
    } else {
        None
    }
}

/// `reads_each`, computed.
pub(crate) fn check_reads_each(
    ps: &Vec<Ivl>,
    a: &AssertData,
    v: &ViewData,
    x: &WordData,
    steps: &mut u64,
) -> (r: bool)
    requires
        one_word(v.den(), x.den()),
    ensures
        r ==> reads_each(ps@, *a, *v, *x),
{
    let (rank, bounds, guards, end) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return false,
    };
    if *rank != 1 || bounds.len() != 1 || bounds[0].terms.len() != 0 || bounds[0].stride_terms.len()
        != 0 || guards.len() != 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < end.words.len()
        invariant
            one_word(v.den(), x.den()),
            *a == (AssertData::AllHold {
                rank: *rank,
                bounds: *bounds,
                guards: *guards,
                conclusion: *end,
            }),
            *rank == 1,
            bounds@.len() == 1,
            bounds@[0].terms@.len() == 0,
            bounds@[0].stride_terms@.len() == 0,
            guards@.len() == 0,
        decreases end.words@.len() - i,
    {
        count(steps, 1);
        let w = &end.words[i].1;
        let l = &w.index;
        let flat = matches!(w.kind, WordKindData::I32) && w.buffer.0 == x.buffer.0
            && l.stride_terms.len() == 0 && l.terms.len() == 1 && l.terms[0].0 == 1
            && matches!(l.terms[0].1, VarData::Dim(0));
        let first = LinearData {
            constant: l.constant,
            terms: Vec::new(),
            stride_terms: Vec::new(),
        };
        if flat && check_cell_within_span(ps, &first, &bounds[0], 1, &x.index, &v.bounds, 1) {
            proof {
                reveal(reads_each);
                assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
                assert(l.den().stride_terms =~= seq![]);
                assert(first.den().terms =~= seq![] && first.den().stride_terms =~= seq![]);
                assert(consecutive_word(
                    end.words@[i as int].1,
                    end.words@[i as int].1.index.constant as int,
                ));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `asked_whole`, computed.
fn check_asked_whole(ps: &Vec<Ivl>, k: &ContractData, p: usize, steps: &mut u64) -> (r: bool)
    requires
        p < k.inputs@.len(),
    ensures
        r ==> asked_whole(ps@, *k, p as int),
{
    let v = &k.inputs[p].view;
    let x = match word_of_view(v) {
        Some(x) => x,
        None => return false,
    };
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            p < k.inputs@.len(),
            *v == k.inputs@[p as int].view,
            one_word(v.den(), x.den()),
        decreases k.events@.len() - j,
    {
        let fs = &k.events[j].int_pre;
        let mut i: usize = 0;
        while i < fs.len()
            invariant
                j < k.events@.len(),
                *fs == k.events@[j as int].int_pre,
                p < k.inputs@.len(),
                *v == k.inputs@[p as int].view,
                one_word(v.den(), x.den()),
            decreases fs@.len() - i,
        {
            if check_reads_each(ps, &fs[i], v, &x, steps) {
                proof {
                    reveal(asked_whole);
                    assert(reads_each(
                        ps@,
                        k.events@[j as int].int_pre@[i as int],
                        k.inputs@[p as int].view,
                        x,
                    ));
                }
                return true;
            }
            i += 1;
        }
        j += 1;
    }
    false
}

/// `plain_box`, computed.
pub(crate) fn check_plain_box(f: &FrameData, v: &ViewData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> plain_box(*f, *v),
{
    let mut i: usize = 0;
    while i < v.bounds.len()
        invariant
            i <= v.bounds@.len(),
            forall|n: int| 0 <= n < i ==> by_params(*f, #[trigger] v.bounds@[n]),
        decreases v.bounds@.len() - i,
    {
        count(steps, 1);
        if !check_by_params(f, &v.bounds[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(plain_box);
    }
    check_by_params(f, &v.lane)
}

/// `outputs_listed`, computed.
fn check_outputs_listed(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> outputs_listed(*f, *k),
{
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|n: int, i: int|
                #![trigger place_of(k.outputs@[n].view, i)]
                0 <= n < o && 0 <= i < places_in(k.outputs@[n].view) ==> buffer_wf(
                    *f,
                    place_of(k.outputs@[n].view, i).buffer.0 as int,
                ),
        decreases k.outputs@.len() - o,
    {
        count(steps, 1);
        if !cells_listed(f, &k.outputs[o].view.write_units) || !cells_listed(
            f,
            &k.outputs[o].view.cells,
        ) {
            return false;
        }
        o += 1;
    }
    proof {
        reveal(outputs_listed);
    }
    true
}

/// Every cell lies in a listed buffer.
fn cells_listed(f: &FrameData, cs: &Vec<CellData>) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < cs@.len() ==> buffer_wf(*f, (#[trigger] cs@[i]).buffer.0 as int),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|n: int| 0 <= n < i ==> buffer_wf(*f, (#[trigger] cs@[n]).buffer.0 as int),
        decreases cs@.len() - i,
    {
        if find_cell_device(f, &cs[i]).is_none() {
            return false;
        }
        i += 1;
    }
    true
}

/// What the callers of `copy_of` read of it.
proof fn lemma_copy_of(d: DeploymentData, q: int, u: int, o: int, c: int, g: int)
    requires
        copy_of(d, q, u, o, c, g),
    ensures
        0 <= g < unit_contract(d, q, c).outputs@.len(),
        same_places(
            unit_contract(d, q, u).outputs@[o].view.den(),
            unit_contract(d, q, c).outputs@[g].view.den(),
        ),
{
    reveal(copy_of);
}

/// The output of unit `c` that copies output `o` of unit `u`, whole and as `u` left it. `Err`: such
/// a copy is there, and a unit between writes where it was read, or the read leaves its buffers.
fn find_copy(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    c: usize,
    ix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<Option<usize>, &'static str>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        at.0 < c < d.plans@[q as int].units@.len(),
        at.1 < unit_contract(*d, q as int, at.0 as int).outputs@.len(),
    ensures
        r matches Ok(Some(g)) ==> copy_of(
            *d,
            q as int,
            at.0 as int,
            at.1 as int,
            c as int,
            g as int,
        ),
{
    let (u, o) = at;
    let us = &d.plans[q].units;
    let (from, to) = (contract_at(d, q, u), contract_at(d, q, c));
    if o >= us[u].binding.outputs.len() {
        return Err(UNLISTED);
    }
    let units = us.len();
    let mut g: usize = 0;
    while g < to.outputs.len()
        invariant
            at == (u, o),
            units == us@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            *us == d.plans@[q as int].units,
            u < c < us@.len(),
            *from == unit_contract(*d, q as int, u as int),
            *to == unit_contract(*d, q as int, c as int),
            o < from.outputs@.len(),
            o < us@[u as int].binding.outputs@.len(),
        decreases to.outputs@.len() - g,
    {
        count(steps, 1);
        if let OperandData::Input(p) = &to.outputs[g].source {
            let p = *p;
            if p < to.inputs.len() as u64 && p < us[c].binding.inputs.len() as u64 {
                let p = p as usize;
                let (v, t) = (&to.inputs[p].view, &us[c].binding.inputs[p]);
                if check_same_read(v, &from.outputs[o].view) && target_eq(
                    t,
                    &us[u].binding.outputs[o],
                ) && check_same_places(&from.outputs[o].view, &to.outputs[g].view)
                    && to.outputs[g].live.len() == 0 && to.inputs[p].zero.len() == 0
                    && to.inputs[p].pin.is_none() && check_plain_box(
                    &d.plans[q].frame,
                    &to.outputs[g].view,
                    steps,
                ) && check_all_counted(to, p, &to.outputs[g].view) {
                    if !check_asked_whole(&d.plans[q].frame.params, to, p, steps) {
                        return Err(MAY_LACK);
                    }
                    if !check_view_fits(&d.plans[q].frame, v, steps) || !name_fits_x(
                        &d.plans[q].frame,
                        v,
                        t,
                        steps,
                    ) {
                        return Err(UNLISTED);
                    }
                    proof {
                        reveal(copy_of);
                    }
                    return match check_units_disjoint(
                        d,
                        q,
                        ix,
                        (u + 1, c + 1),
                        (v, t),
                        (Some(c), p),
                        steps,
                    ) {
                        Ok(()) => Ok(Some(g)),
                        Err(_) => Err(WRITTEN_AGAIN),
                    };
                }
            }
        }
        g += 1;
    }
    Ok(None)
}

/// `y` is four times `x`.
fn four_of(x: i64, y: i64) -> (r: bool)
    ensures
        r ==> y == 4 * x,
{
    match x.checked_mul(4) {
        Some(z) => z == y,
        None => false,
    }
}

/// `four_times` of `w` is `c`, computed.
fn check_four_times(w: &LinearData, c: &LinearData) -> (r: bool)
    ensures
        r ==> c.den() == four_times(w.den()) && w.den().stride_terms.len() == 0,
{
    if w.stride_terms.len() != 0 || c.stride_terms.len() != 0 || w.terms.len() != c.terms.len()
        || !four_of(w.constant, c.constant) {
        return false;
    }
    let mut i: usize = 0;
    while i < w.terms.len()
        invariant
            i <= w.terms@.len() == c.terms@.len(),
            forall|j: int|
                #![trigger c.terms@[j]]
                0 <= j < i ==> c.terms@[j].0 == 4 * w.terms@[j].0 && c.terms@[j].1.den()
                    == w.terms@[j].1.den(),
        decreases w.terms@.len() - i,
    {
        let (one, four) = (&w.terms[i], &c.terms[i]);
        if !four_of(one.0, four.0) || !var_eq(&one.1, &four.1) {
            return false;
        }
        assert(c.terms@[i as int].0 == 4 * w.terms@[i as int].0 && c.terms@[i as int].1.den()
            == w.terms@[i as int].1.den());
        i += 1;
    }
    proof {
        assert(c.den().terms =~= four_times(w.den()).terms);
        assert(c.den().stride_terms =~= seq![]);
        assert(w.den().stride_terms =~= seq![]);
    }
    true
}

/// `one_word`, computed.
fn check_same_one_word(v: &ViewData, x: &WordData) -> (r: bool)
    ensures
        r ==> one_word(v.den(), x.den()),
{
    proof {
        reveal(ViewData::den);
    }
    if v.cells.len() != 1 {
        return false;
    }
    let c = &v.cells[0];
    matches!(x.kind, WordKindData::I32) && x.buffer.0 == c.buffer.0 && c.width == 4
        && c.offset.words.len() == 0 && check_four_times(&x.index, &c.offset.linear)
}

/// The linear term that is 0, computed.
pub(crate) fn check_zero_term(l: &LinearData) -> (r: bool)
    ensures
        r ==> l.den() == zero_linear(),
{
    let r = l.constant == 0 && l.terms.len() == 0 && l.stride_terms.len() == 0;
    proof {
        if r {
            assert(l.den().terms =~= seq![]);
            assert(l.den().stride_terms =~= seq![]);
        }
    }
    r
}

/// Fact `a` as `says_at_least` has it, over the places of `v`: the two words, the greater one
/// first, and the count's.
fn read_fact<'a>(a: &'a AssertData, v: &ViewData) -> (r: Option<
    (&'a WordData, &'a WordData, &'a WordData),
>)
    ensures
        r matches Some((x, y, z)) ==> says_at_least(a.den(), v.den(), x.den(), y.den(), z.den()),
{
    proof {
        reveal(ViewData::den);
        reveal(AssertData::den);
    }
    let (rank, bounds, guards, end) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    let n = v.guards.len();
    if *rank != v.rank || !linears_eq(bounds, &v.bounds) || guards.len() == 0 || guards.len() - 1
        != n || !check_zero_term(&end.linear) || end.words.len() != 2 {
        return None;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == v.guards@.len(),
            guards@.len() == n + 1,
            forall|j: int| 0 <= j < i ==> #[trigger] guards@[j].den() == v.guards@[j].den(),
        decreases n - i,
    {
        if !affine_eq(&guards[i], &v.guards[i]) {
            return None;
        }
        i += 1;
    }
    let g = &guards[n];
    if !check_zero_term(&g.linear) || g.words.len() != 1 || g.words[0].0 != -1 {
        return None;
    }
    let (first, second) = (&end.words[0], &end.words[1]);
    let (x, y) = if first.0 == 1 && second.0 == -1 {
        (&first.1, &second.1)
    } else if first.0 == -1 && second.0 == 1 {
        (&second.1, &first.1)
    } else {
        return None;
    };
    let z = &g.words[0].1;
    proof {
        let gz = Affine { linear: zero_linear(), words: seq![(-1int, z.den())] };
        assert(g.den().words =~= gz.words);
        assert(affines_den(guards@) =~= affines_den(v.guards@).push(gz));
        assert(end.den().words =~= seq![
            (first.0 as int, first.1.den()),
            (second.0 as int, second.1.den()),
        ]);
    }
    Some((x, y, z))
}

/// The two words are one.
pub(crate) fn word_eq(a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.buffer.0 == b.buffer.0 && linear_eq(&a.index, &b.index) && kind_eq(&a.kind, &b.kind)
}

/// Whether some fact of `fs` says at each place of `v` that the number of `x` is at least that of
/// `y` where `z` is not above 0; `z` is found where it is not given.
fn find_fact<'a>(
    fs: &'a Vec<AssertData>,
    v: &ViewData,
    x: &ViewData,
    y: &ViewData,
    z: Option<&'a WordData>,
    steps: &mut u64,
) -> (r: Option<(usize, &'a WordData, &'a WordData, &'a WordData)>)
    ensures
        r matches Some((i, a, b, c)) ==> {
            &&& i < fs@.len() && says_at_least(
                fs@[i as int].den(),
                v.den(),
                a.den(),
                b.den(),
                c.den(),
            )
            &&& one_word(x.den(), a.den()) && one_word(y.den(), b.den())
                && c.den().index.terms.len() == 0 && c.den().index.stride_terms.len() == 0
            &&& z matches Some(w) ==> w.den() == c.den()
        },
{
    let mut i: usize = 0;
    while i < fs.len()
        decreases fs@.len() - i,
    {
        count(steps, 1);
        if let Some((a, b, c)) = read_fact(&fs[i], v) {
            let given = match z {
                Some(w) => word_eq(w, c),
                None => c.index.terms.len() == 0 && c.index.stride_terms.len() == 0,
            };
            if given && c.index.terms.len() == 0 && c.index.stride_terms.len() == 0
                && check_same_one_word(x, a) && check_same_one_word(y, b) {
                return Some((i, a, b, c));
            }
        }
        i += 1;
    }
    None
}

/// What a comparison has to give for the copies `gs` of one decision: at event `j` of contract `k`,
/// a count whose 0 makes each of them the first.
spec fn all_as_first(k: ContractData, gs: Seq<usize>, j: int, z: Word) -> bool {
    &&& 0 <= j < k.events@.len()
    &&& forall|i: int, args: Args|
        0 <= i < gs.len() ==> #[trigger] zero_means_same(
            args,
            asserts_den(k.events@[j].int_post@),
            z,
            k.outputs@[gs[0] as int].view.den(),
            k.outputs@[#[trigger] gs[i] as int].view.den(),
        )
}

/// The word of a count at event `j` whose 0 makes each of the copies `gs` the first, if the event
/// states one.
fn count_at(k: &ContractData, gs: &Vec<usize>, j: usize, steps: &mut u64) -> (r: Option<WordData>)
    requires
        j < k.events@.len(),
        gs@.len() > 1,
        forall|i: int| 0 <= i < gs@.len() ==> #[trigger] gs@[i] < k.outputs@.len(),
        forall|i: int|
            0 <= i < gs@.len() ==> same_places(
                k.outputs@[gs@[0] as int].view.den(),
                k.outputs@[#[trigger] gs@[i] as int].view.den(),
            ),
    ensures
        r matches Some(z) ==> all_as_first(*k, gs@, j as int, z.den()),
{
    let fs = &k.events[j].int_post;
    let first = &k.outputs[gs[0]].view;
    let ghost facts = asserts_den(fs@);
    let mut z: Option<&WordData> = None;
    // The first copy is the first copy: said by the two facts of any other one, so it is taken
    // last.
    let mut i: usize = 1;
    while i < gs.len()
        invariant
            1 <= i <= gs@.len(),
            gs@.len() > 1,
            j < k.events@.len(),
            *fs == k.events@[j as int].int_post,
            facts == asserts_den(fs@),
            *first == k.outputs@[gs@[0] as int].view,
            forall|n: int| 0 <= n < gs@.len() ==> #[trigger] gs@[n] < k.outputs@.len(),
            forall|n: int|
                0 <= n < gs@.len() ==> same_places(
                    first.den(),
                    k.outputs@[#[trigger] gs@[n] as int].view.den(),
                ),
            i > 1 ==> z is Some,
            z matches Some(w) ==> forall|n: int, args: Args|
                1 <= n < i ==> #[trigger] zero_means_same(
                    args,
                    facts,
                    w.den(),
                    first.den(),
                    k.outputs@[#[trigger] gs@[n] as int].view.den(),
                ),
        decreases gs@.len() - i,
    {
        let other = &k.outputs[gs[i]].view;
        let (a, x, y, c) = match find_fact(fs, first, first, other, z, steps) {
            Some(f) => f,
            None => return None,
        };
        let (b, y2, x2, _) = match find_fact(fs, first, other, first, Some(c), steps) {
            Some(f) => f,
            None => return None,
        };
        if !word_eq(x, x2) || !word_eq(y, y2) {
            return None;
        }
        proof {
            assert(facts[a as int] == fs@[a as int].den() && facts[b as int]
                == fs@[b as int].den());
            assert forall|args: Args| #[trigger]
                zero_means_same(args, facts, c.den(), first.den(), other.den()) by {
                lemma_zero_means_same(
                    args,
                    facts,
                    (a as int, b as int),
                    c.den(),
                    first.den(),
                    other.den(),
                    (x.den(), y.den()),
                );
            }
        }
        z = Some(c);
        i += 1;
    }
    let z = match z {
        Some(w) => w,
        None => return None,
    };
    proof {
        let w = z.den();
        assert forall|n: int, args: Args| 0 <= n < gs@.len() implies #[trigger] zero_means_same(
            args,
            facts,
            w,
            first.den(),
            k.outputs@[#[trigger] gs@[n] as int].view.den(),
        ) by {
            if n == 0 {
                assert(zero_means_same(
                    args,
                    facts,
                    w,
                    first.den(),
                    k.outputs@[gs@[1] as int].view.den(),
                ));
                lemma_first_is_itself(
                    args,
                    facts,
                    w,
                    first.den(),
                    k.outputs@[gs@[1] as int].view.den(),
                );
            }
        }
    }
    Some(copy_word(z))
}

/// What makes another view the first makes the first itself.
proof fn lemma_first_is_itself(args: Args, fs: Seq<MemAssert>, z: Word, first: View, v: View)
    requires
        same_places(first, v),
        zero_means_same(args, fs, z, first, v),
    ensures
        zero_means_same(args, fs, z, first, first),
{
    reveal(zero_means_same);
    assert forall|m: Mem, p: Point|
        #![trigger point_ok(m, args, first, p), point_ok(m, args, first, p)]
        ints_hold(fs, m, args) && word_value(m, args, seq![], z) == Some(0int) && point_ok(
            m,
            args,
            first,
            p,
        ) implies cell_value(m, args, p, first.cells[0]) is Some by {
        assert(point_ok(m, args, v, p));
    }
}

/// How far the units behind a decision come towards comparing it, for the refusal: the cause that
/// says most.
fn nearer(was: (u8, &'static str), now: (u8, &'static str)) -> (r: (u8, &'static str)) {
    if now.0 > was.0 {
        now
    } else {
        was
    }
}

/// Whether two outputs copy what one of the outputs `gs` copies: the same port, or two ports that
/// read the same place. For the words of a refusal alone.
fn copied_twice(k: &ContractData, gs: &Vec<usize>, steps: &mut u64) -> (r: bool) {
    let mut a: usize = 0;
    while a < gs.len()
        decreases gs@.len() - a,
    {
        let g = gs[a];
        let mut i: usize = 0;
        while i < k.outputs.len()
            decreases k.outputs@.len() - i,
        {
            count(steps, 1);
            if i != g && g < k.outputs.len() {
                if let (OperandData::Input(p), OperandData::Input(x)) = (
                    &k.outputs[g].source,
                    &k.outputs[i].source,
                ) {
                    if *p == *x || *p < k.inputs.len() as u64 && *x < k.inputs.len() as u64
                        && check_same_read(
                        &k.inputs[*p as usize].view,
                        &k.inputs[*x as usize].view,
                    ) {
                        return true;
                    }
                }
            }
            i += 1;
        }
        a += 1;
    }
    false
}

/// `stays_behind` of each of the outputs `gs` of unit `c`, computed. A copy that a later event may
/// write is said to be written again.
fn all_stay(
    d: &DeploymentData,
    q: usize,
    c: usize,
    gs: &Vec<usize>,
    j: usize,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c < d.plans@[q as int].units@.len(),
        forall|n: int|
            0 <= n < gs@.len() ==> #[trigger] gs@[n] < unit_contract(
                *d,
                q as int,
                c as int,
            ).outputs@.len(),
    ensures
        r is Ok ==> forall|n: int|
            0 <= n < gs@.len() ==> (#[trigger] gs@[n])
                < d.plans@[q as int].units@[c as int].binding.outputs@.len() && unit_contract(
                *d,
                q as int,
                c as int,
            ).outputs@[gs@[n] as int].view.cells@.len() == 1 && stays_behind(
                d.plans@[q as int].frame,
                unit_contract(*d, q as int, c as int),
                j as int,
                gs@[n] as int,
                d.plans@[q as int].units@[c as int].binding.outputs@[gs@[n] as int],
            ),
{
    let f = &d.plans[q].frame;
    let k = contract_at(d, q, c);
    let ts = &d.plans[q].units[c].binding.outputs;
    let mut n: usize = 0;
    while n < gs.len()
        invariant
            n <= gs@.len(),
            *k == unit_contract(*d, q as int, c as int),
            *f == d.plans@[q as int].frame,
            *ts == d.plans@[q as int].units@[c as int].binding.outputs,
            forall|i: int| 0 <= i < gs@.len() ==> #[trigger] gs@[i] < k.outputs@.len(),
            forall|i: int|
                0 <= i < n ==> (#[trigger] gs@[i]) < ts@.len()
                    && k.outputs@[gs@[i] as int].view.cells@.len() == 1 && stays_behind(
                    *f,
                    *k,
                    j as int,
                    gs@[i] as int,
                    ts@[gs@[i] as int],
                ),
        decreases gs@.len() - n,
    {
        let g = gs[n];
        if g >= ts.len() {
            return Err(UNLISTED);
        }
        let (v, t) = (&k.outputs[g].view, &ts[g]);
        if !check_view_fits(f, v, steps) || !name_fits_x(f, v, t, steps) {
            return Err(UNLISTED);
        }
        if v.cells.len() != 1 {
            return Err(NOT_PLAIN);
        }
        if !missed_behind(f, k, j, v, t, steps) {
            return Err(WRITTEN_AGAIN);
        }
        proof {
            reveal(stays_behind);
        }
        n += 1;
    }
    Ok(())
}

/// The comparison by unit `c` of the outputs `os` of unit `u`, which store one decision, or how
/// near the unit comes to one.
fn compared_by(
    d: &DeploymentData,
    q: usize,
    u: usize,
    os: &Vec<usize>,
    c: usize,
    ix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<ListCount, (u8, &'static str)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        u < c < d.plans@[q as int].units@.len(),
        os@.len() > 1,
        forall|i: int|
            0 <= i < os@.len() ==> #[trigger] os@[i] < unit_contract(
                *d,
                q as int,
                u as int,
            ).outputs@.len(),
        forall|i: int|
            0 <= i < os@.len() ==> same_places(
                unit_contract(*d, q as int, u as int).outputs@[os@[0] as int].view.den(),
                unit_contract(*d, q as int, u as int).outputs@[#[trigger] os@[i] as int].view.den(),
            ),
    ensures
        r matches Ok(x) ==> x.unit == c && forall|i: int, i2: int|
            0 <= i < os@.len() && 0 <= i2 < os@.len() ==> compares(
                *d,
                q as int,
                u as int,
                #[trigger] os@[i] as int,
                #[trigger] os@[i2] as int,
                x,
            ),
{
    let to = contract_at(d, q, c);
    let from = contract_at(d, q, u);
    let mut gs: Vec<usize> = vec![];
    let mut missing = false;
    let mut i: usize = 0;
    while i < os.len()
        invariant
            i <= os@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            u < c < d.plans@[q as int].units@.len(),
            *to == unit_contract(*d, q as int, c as int),
            *from == unit_contract(*d, q as int, u as int),
            forall|n: int| 0 <= n < os@.len() ==> #[trigger] os@[n] < from.outputs@.len(),
            !missing ==> gs@.len() == i && forall|n: int|
                0 <= n < i ==> copy_of(
                    *d,
                    q as int,
                    u as int,
                    #[trigger] os@[n] as int,
                    c as int,
                    gs@[n] as int,
                ),
        decreases os@.len() - i,
    {
        match find_copy(d, q, (u, os[i]), c, ix, steps) {
            Ok(Some(g)) => gs.push(g),
            Ok(None) => missing = true,
            Err(cause) => return Err((3, cause)),
        }
        i += 1;
    }
    if missing {
        return Err(
            if copied_twice(to, &gs, steps) {
                (1, ANOTHERS)
            } else {
                (0, NOWHERE)
            },
        );
    }
    find_count(d, q, (u, c), os, &gs, steps)
}

/// The event of unit `at.1` whose count of 0 makes its copies `gs` of the outputs `os` of unit
/// `at.0` the same.
fn find_count(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    os: &Vec<usize>,
    gs: &Vec<usize>,
    steps: &mut u64,
) -> (r: Result<ListCount, (u8, &'static str)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        at.0 < at.1 < d.plans@[q as int].units@.len(),
        gs@.len() == os@.len() > 1,
        forall|n: int|
            0 <= n < os@.len() ==> copy_of(
                *d,
                q as int,
                at.0 as int,
                #[trigger] os@[n] as int,
                at.1 as int,
                gs@[n] as int,
            ),
        forall|i: int|
            0 <= i < os@.len() ==> same_places(
                unit_contract(*d, q as int, at.0 as int).outputs@[os@[0] as int].view.den(),
                unit_contract(
                    *d,
                    q as int,
                    at.0 as int,
                ).outputs@[#[trigger] os@[i] as int].view.den(),
            ),
    ensures
        r matches Ok(x) ==> x.unit == at.1 && forall|i: int, i2: int|
            0 <= i < os@.len() && 0 <= i2 < os@.len() ==> compares(
                *d,
                q as int,
                at.0 as int,
                #[trigger] os@[i] as int,
                #[trigger] os@[i2] as int,
                x,
            ),
{
    let (u, c) = at;
    let to = contract_at(d, q, c);
    assert forall|n: int| 0 <= n < gs@.len() implies #[trigger] gs@[n] < to.outputs@.len() by {
        lemma_copy_of(*d, q as int, u as int, os@[n] as int, c as int, gs@[n] as int);
    }
    assert forall|n: int| 0 <= n < gs@.len() implies same_places(
        to.outputs@[gs@[0] as int].view.den(),
        to.outputs@[#[trigger] gs@[n] as int].view.den(),
    ) by {
        lemma_copy_of(*d, q as int, u as int, os@[0] as int, c as int, gs@[0] as int);
        lemma_copy_of(*d, q as int, u as int, os@[n] as int, c as int, gs@[n] as int);
    }
    let mut j: usize = 0;
    while j < to.events.len()
        invariant
            at == (u, c),
            j <= to.events@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            u < c,
            gs@.len() == os@.len() > 1,
            *to == unit_contract(*d, q as int, c as int),
            c < d.plans@[q as int].units@.len(),
            forall|n: int|
                0 <= n < gs@.len() ==> copy_of(
                    *d,
                    q as int,
                    u as int,
                    #[trigger] os@[n] as int,
                    c as int,
                    gs@[n] as int,
                ),
            forall|n: int| 0 <= n < gs@.len() ==> #[trigger] gs@[n] < to.outputs@.len(),
            forall|n: int|
                0 <= n < gs@.len() ==> same_places(
                    to.outputs@[gs@[0] as int].view.den(),
                    to.outputs@[#[trigger] gs@[n] as int].view.den(),
                ),
        decreases to.events@.len() - j,
    {
        if let Some(z) = count_at(to, gs, j, steps) {
            if let Err(cause) = all_stay(d, q, c, gs, j, steps) {
                return Err((3, cause));
            }
            let x = ListCount { unit: c as u64, event: j as u64, word: z };
            proof {
                assert forall|n: int, n2: int|
                    0 <= n < os@.len() && 0 <= n2 < os@.len() implies compares(
                    *d,
                    q as int,
                    u as int,
                    #[trigger] os@[n] as int,
                    #[trigger] os@[n2] as int,
                    x,
                ) by {
                    reveal(compares);
                    let facts = asserts_den(to.events@[j as int].int_post@);
                    let first = to.outputs@[gs@[0] as int].view.den();
                    let (v, w) = (
                        to.outputs@[gs@[n] as int].view.den(),
                        to.outputs@[gs@[n2] as int].view.den(),
                    );
                    assert(gs@[n] < to.outputs@.len() && gs@[n2] < to.outputs@.len());
                    assert(copy_of(*d, q as int, u as int, os@[n] as int, c as int, gs@[n] as int));
                    assert(copy_of(
                        *d,
                        q as int,
                        u as int,
                        os@[n2] as int,
                        c as int,
                        gs@[n2] as int,
                    ));
                    assert forall|args: Args| #[trigger]
                        zero_means_same(args, facts, x.word.den(), v, w) by {
                        assert(zero_means_same(args, facts, x.word.den(), first, v));
                        assert(zero_means_same(args, facts, x.word.den(), first, w));
                        lemma_same_by_first(args, facts, x.word.den(), first, v, w);
                    }
                }
            }
            return Ok(x);
        }
        j += 1;
    }
    Err((2, SAYS_NOTHING))
}

/// Every number of `these` is one of `those`.
fn all_in(these: &Vec<u64>, those: &Vec<u64>, steps: &mut u64) -> (r: bool)
    ensures
        r ==> forall|x: u64| these@.contains(x) ==> #[trigger] those@.contains(x),
{
    let mut i: usize = 0;
    while i < these.len()
        invariant
            i <= these@.len(),
            forall|n: int| 0 <= n < i ==> those@.contains(#[trigger] these@[n]),
        decreases these@.len() - i,
    {
        let mut n: usize = 0;
        while n < those.len() && those[n] != these[i]
            invariant
                n <= those@.len(),
                i < these@.len(),
            decreases those@.len() - n,
        {
            n += 1;
        }
        count(steps, n as u64);
        if n == those.len() {
            return false;
        }
        assert(those@[n as int] == these@[i as int]);
        i += 1;
    }
    true
}

/// **Each decision that plan `q` makes on several devices has one right answer or is compared**
/// (`plan_compared`): where the count of each comparison stands, or the first decision that is
/// refused and why. `values` of a refusal: the body node, and behind it, for a copy with other
/// places, the output that has them.
pub fn check_plan_compared(d: &DeploymentData, q: usize, said: &LibrarySaid, steps: &mut u64) -> (r:
    Result<Vec<ListCount>, Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        r matches Ok(cs) ==> plan_compared(*d, q as int, *said, cs@),
{
    let units = d.plans[q].units.len();
    // Between a decision and its comparison most units of the plan run: only those that write where
    // the lists lie are asked.
    let writers = if makes_decisions(d, q, steps) {
        build_index(d, q, &Arc::new(SharedAnswers::new()), steps)
    } else {
        None
    };
    let ix = &writers;
    let mut cs: Vec<ListCount> = vec![];
    let mut u: usize = 0;
    while u < units
        invariant
            u <= units == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            forall|x: int|
                0 <= x < u ==> outputs_listed(
                    d.plans@[q as int].frame,
                    #[trigger] unit_contract(*d, q as int, x),
                ),
            forall|x: int, b: int|
                0 <= x < u && #[trigger] decided_among(
                    *d,
                    d.plans@[q as int].frame,
                    unit_contract(*d, q as int, x),
                    b,
                ) ==> decision_done(*d, q as int, x, b, *said, cs@),
        decreases units - u,
    {
        let ghost was = cs@;
        check_unit(d, q, u, said, ix, &mut cs, steps)?;
        proof {
            assert forall|x: int, b: int|
                0 <= x < u + 1 && #[trigger] decided_among(
                    *d,
                    d.plans@[q as int].frame,
                    unit_contract(*d, q as int, x),
                    b,
                ) implies decision_done(*d, q as int, x, b, *said, cs@) by {
                if x < u {
                    lemma_done_stays(*d, q as int, (x, b), *said, was, cs@);
                }
            }
        }
        u += 1;
    }
    proof {
        reveal(plan_compared);
    }
    Ok(cs)
}

/// More comparisons take none away.
proof fn lemma_done_stays(
    d: DeploymentData,
    q: int,
    at: (int, int),
    said: LibrarySaid,
    was: Seq<ListCount>,
    now: Seq<ListCount>,
)
    requires
        was.is_prefix_of(now),
        decision_done(d, q, at.0, at.1, said, was),
    ensures
        decision_done(d, q, at.0, at.1, said, now),
{
    reveal(decision_done);
    if !answer_is_one(d.plans@[q].frame, unit_contract(d, q, at.0), at.1, said.sure@) {
        let i = choose|i: int|
            0 <= i < was.len() && #[trigger] decision_compared(
                d,
                q,
                at.0,
                at.1,
                said.whole@,
                was[i],
            );
        assert(was[i] == now.subrange(0, was.len() as int)[i]);
        assert(now[i] == was[i]);
    }
}

/// A prefix of a prefix is a prefix.
proof fn lemma_starts(a: Seq<ListCount>, b: Seq<ListCount>, c: Seq<ListCount>)
    requires
        a.is_prefix_of(b),
        b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert forall|i: int| 0 <= i < a.len() implies a[i] == #[trigger] c[i] by {
        assert(a[i] == b.subrange(0, a.len() as int)[i]);
        assert(b[i] == c.subrange(0, b.len() as int)[i]);
    }
    assert(a =~= c.subrange(0, a.len() as int));
}

/// The unit works on one device, so none of its decisions is among several.
proof fn lemma_on_one(d: DeploymentData, f: FrameData, k: ContractData, on: Seq<u64>)
    requires
        forall|x: u64| #[trigger] works_on(f, k, x) ==> on.contains(x),
        forall|i: int, j: int|
            0 <= i < on.len() && 0 <= j < on.len() ==> #[trigger] on[i] == #[trigger] on[j],
    ensures
        forall|b: int| !#[trigger] decided_among(d, f, k, b),
{
    reveal(decided_among);
    assert forall|x: u64, y: u64| #[trigger]
        works_on(f, k, x) && #[trigger] works_on(f, k, y) implies x == y by {
        let i = choose|i: int| 0 <= i < on.len() && on[i] == x;
        let j = choose|j: int| 0 <= j < on.len() && on[j] == y;
        assert(on[i] == on[j]);
    }
}

/// Each decision that unit `u` makes on several devices is compared, or has one answer: the
/// comparisons are put behind those of `cs`. `ix`: who writes each part of the plan's memory.
fn check_unit(
    d: &DeploymentData,
    q: usize,
    u: usize,
    said: &LibrarySaid,
    ix: &Option<WriterIndex>,
    cs: &mut Vec<ListCount>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> outputs_listed(d.plans@[q as int].frame, unit_contract(*d, q as int, u as int)),
        r is Ok ==> old(cs)@.is_prefix_of(final(cs)@),
        r is Ok ==> forall|b: int| #[trigger]
            decided_among(*d, d.plans@[q as int].frame, unit_contract(*d, q as int, u as int), b)
                ==> decision_done(*d, q as int, u as int, b, *said, final(cs)@),
{
    let f = &d.plans[q].frame;
    let k = contract_at(d, q, u);
    if !check_outputs_listed(f, k, steps) {
        return Err(refuse(q, u, 0, UNLISTED, vec![]));
    }
    let on = match find_working_devices(f, k, steps) {
        Some(on) => on,
        None => return Err(refuse(q, u, 0, UNLISTED, vec![])),
    };
    if !several(&on) {
        proof {
            lemma_on_one(*d, *f, *k, on@);
        }
        return Ok(());
    }
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len(),
            forall|x: u64| #[trigger] works_on(*f, *k, x) <==> on@.contains(x),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            u < d.plans@[q as int].units@.len(),
            *f == d.plans@[q as int].frame,
            *k == unit_contract(*d, q as int, u as int),
            old(cs)@.is_prefix_of(cs@),
            forall|y: int|
                0 <= y < b && #[trigger] decided_among(*d, *f, *k, y) ==> decision_done(
                    *d,
                    q as int,
                    u as int,
                    y,
                    *said,
                    cs@,
                ),
        decreases k.body@.len() - b,
    {
        count(steps, 1);
        let op = k.body[b].op;
        if op >= d.reference_graph.kinds.len() as u64 {
            return Err(refuse(q, u, b, UNLISTED, vec![]));
        }
        let ghost was = cs@;
        if let OpKindData::Discrete = &d.reference_graph.kinds[op as usize] {
            check_one(d, q, (u, b), &on, (said, ix), cs, steps)?;
        }
        proof {
            assert forall|y: int|
                0 <= y < b + 1 && #[trigger] decided_among(*d, *f, *k, y) implies decision_done(
                *d,
                q as int,
                u as int,
                y,
                *said,
                cs@,
            ) by {
                lemma_decides(*d, *f, *k, y);
                if y < b {
                    assert(was.is_prefix_of(cs@)) by {
                        assert(was =~= cs@.subrange(0, was.len() as int));
                    }
                    lemma_done_stays(*d, q as int, (u as int, y), *said, was, cs@);
                }
            }
            assert(was =~= cs@.subrange(0, was.len() as int));
            lemma_starts(old(cs)@, was, cs@);
        }
        b += 1;
    }
    proof {
        assert forall|y: int| #[trigger] decided_among(*d, *f, *k, y) implies decision_done(
            *d,
            q as int,
            u as int,
            y,
            *said,
            cs@,
        ) by {
            lemma_decides(*d, *f, *k, y);
        }
    }
    Ok(())
}

/// What is decided among several devices is a decision.
proof fn lemma_decides(d: DeploymentData, f: FrameData, k: ContractData, b: int)
    requires
        decided_among(d, f, k, b),
    ensures
        is_decision(d, k, b),
{
    reveal(decided_among);
}

/// Decision `at.1` of unit `at.0`, which works on the devices `on`: each of them stores it, and it
/// has one answer or a comparison, which is put behind those of `cs`.
fn check_one(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    on: &Vec<u64>,
    (said, ix): (&LibrarySaid, &Option<WriterIndex>),
    cs: &mut Vec<ListCount>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        at.0 < d.plans@[q as int].units@.len(),
        forall|x: u64| #[trigger]
            works_on(d.plans@[q as int].frame, unit_contract(*d, q as int, at.0 as int), x)
                <==> on@.contains(x),
    ensures
        r is Ok ==> old(cs)@.is_prefix_of(final(cs)@) && decision_done(
            *d,
            q as int,
            at.0 as int,
            at.1 as int,
            *said,
            final(cs)@,
        ),
{
    let (u, b) = at;
    check_stored(d, q, at, on, steps)?;
    proof {
        reveal(decision_done);
    }
    if check_answer_is_one(&d.plans[q].frame, contract_at(d, q, u), b, &said.sure, steps) {
        assert(old(cs)@ =~= cs@.subrange(0, old(cs)@.len() as int));
        return Ok(());
    }
    let x = check_decision(d, q, at, &said.whole, ix, steps)?;
    cs.push(x);
    assert(old(cs)@ =~= cs@.subrange(0, old(cs)@.len() as int));
    assert(cs@[old(cs)@.len() as int] == x);
    Ok(())
}

/// What `plan_compared` asks of one decision.
#[verifier::opaque]
pub open spec fn decision_done(
    d: DeploymentData,
    q: int,
    u: int,
    b: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
) -> bool {
    &&& stored_where_it_works(d.plans@[q].frame, unit_contract(d, q, u), b)
    &&& answer_is_one(d.plans@[q].frame, unit_contract(d, q, u), b, said.sure@) || exists|i: int|
        0 <= i < cs.len() && #[trigger] decision_compared(d, q, u, b, said.whole@, cs[i])
}

/// Where the unit works on the devices `on` alone and each of them is one on which an output of
/// decision `b` lies, each stores it.
proof fn lemma_stored(
    f: FrameData,
    k: ContractData,
    b: int,
    os: Seq<usize>,
    ds: Seq<u64>,
    on: Seq<u64>,
)
    requires
        forall|x: u64| #[trigger] works_on(f, k, x) ==> on.contains(x),
        forall|x: u64| on.contains(x) ==> #[trigger] ds.contains(x),
        forall|n: int| 0 <= n < ds.len() ==> lies_on(f, k, os, #[trigger] ds[n]),
        forall|i: int| 0 <= i < os.len() ==> stores_body(k, #[trigger] os[i] as int, b),
    ensures
        stored_where_it_works(f, k, b),
{
    reveal(stored_where_it_works);
    reveal(stored_on);
    assert forall|x: u64| #[trigger] works_on(f, k, x) implies stored_on(f, k, b, x) by {
        assert(ds.contains(x));
        let n = choose|n: int| 0 <= n < ds.len() && ds[n] == x;
        assert(ds[n] == x && lies_on(f, k, os, ds[n]));
        let (y, i) = choose|y: int, i: int|
            #![trigger place_of(k.outputs@[os[y] as int].view, i)]
            0 <= y < os.len() && 0 <= i < places_in(k.outputs@[os[y] as int].view) && cell_device(
                f,
                place_of(k.outputs@[os[y] as int].view, i),
            ) == x;
        let o = os[y] as int;
        assert(stores_body(k, o, b) && cell_device(f, place_of(k.outputs@[o].view, i)) == x);
    }
}

/// Each of the devices `on`, on which unit `u` works, stores decision `b`.
fn check_stored(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    on: &Vec<u64>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        at.0 < d.plans@[q as int].units@.len(),
        forall|x: u64| #[trigger]
            works_on(d.plans@[q as int].frame, unit_contract(*d, q as int, at.0 as int), x)
                <==> on@.contains(x),
    ensures
        r is Ok ==> stored_where_it_works(
            d.plans@[q as int].frame,
            unit_contract(*d, q as int, at.0 as int),
            at.1 as int,
        ),
{
    let (u, b) = at;
    let k = contract_at(d, q, u);
    let f = &d.plans[q].frame;
    let os = outputs_of(k, b, steps);
    let ds = match devices_of(f, k, &os, steps) {
        Some(ds) => ds,
        None => return Err(refuse(q, u, b, UNLISTED, vec![])),
    };
    if !all_in(on, &ds, steps) {
        return Err(refuse(q, u, b, HIDDEN, vec![]));
    }
    proof {
        lemma_stored(*f, *k, b as int, os@, ds@, on@);
    }
    Ok(())
}

/// Where each two of the outputs `os`, which are all that store the decision, are compared, the
/// decision is.
proof fn lemma_decision_compared(
    d: DeploymentData,
    q: int,
    at: (int, int),
    whole: Seq<bool>,
    os: Seq<usize>,
    x: ListCount,
)
    requires
        ({
            let k = unit_contract(d, q, at.0);
            &&& forall|o: int| #[trigger] stores_body(k, o, at.1) ==> listed(os, o)
            &&& forall|n: int|
                0 <= n < os.len() ==> plain_list(k.outputs@[#[trigger] os[n] as int].view, whole)
            &&& forall|n: int|
                0 <= n < os.len() ==> same_places(
                    k.outputs@[os[0] as int].view.den(),
                    k.outputs@[#[trigger] os[n] as int].view.den(),
                )
        }),
        forall|i: int, i2: int|
            0 <= i < os.len() && 0 <= i2 < os.len() ==> compares(
                d,
                q,
                at.0,
                #[trigger] os[i] as int,
                #[trigger] os[i2] as int,
                x,
            ),
    ensures
        decision_compared(d, q, at.0, at.1, whole, x),
{
    reveal(decision_compared);
    let k = unit_contract(d, q, at.0);
    assert forall|o: int, o2: int|
        #![trigger stores_body(k, o, at.1), stores_body(k, o2, at.1)]
        stores_body(k, o, at.1) && stores_body(k, o2, at.1) implies plain_list(
        k.outputs@[o].view,
        whole,
    ) && same_places(k.outputs@[o].view.den(), k.outputs@[o2].view.den()) && compares(
        d,
        q,
        at.0,
        o,
        o2,
        x,
    ) by {
        let n = choose|n: int| 0 <= n < os.len() && #[trigger] os[n] == o;
        let n2 = choose|n2: int| 0 <= n2 < os.len() && #[trigger] os[n2] == o2;
        assert(compares(d, q, at.0, os[n] as int, os[n2] as int, x));
    }
}

/// The comparison of decision `b` of unit `u`, which works on several devices.
fn check_decision(
    d: &DeploymentData,
    q: usize,
    at: (usize, usize),
    whole: &Vec<bool>,
    ix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: Result<ListCount, Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        at.0 < d.plans@[q as int].units@.len(),
    ensures
        r matches Ok(x) ==> decision_compared(*d, q as int, at.0 as int, at.1 as int, whole@, x),
{
    let (u, b) = at;
    let k = contract_at(d, q, u);
    let osv = outputs_of(k, b, steps);
    let os = &osv;
    if os.len() < 2 {
        // One output that lies on two devices is no copy of its own for each.
        return Err(refuse(q, u, b, NOWHERE, vec![]));
    }
    let mut i: usize = 0;
    while i < os.len()
        invariant
            i <= os@.len(),
            os@.len() >= 2,
            *k == unit_contract(*d, q as int, u as int),
            forall|n: int|
                0 <= n < os@.len() ==> stores_body(*k, #[trigger] os@[n] as int, b as int),
            forall|n: int|
                0 <= n < i ==> plain_list(k.outputs@[#[trigger] os@[n] as int].view, whole@),
            forall|n: int|
                0 <= n < i ==> same_places(
                    k.outputs@[os@[0] as int].view.den(),
                    k.outputs@[#[trigger] os@[n] as int].view.den(),
                ),
        decreases os@.len() - i,
    {
        let v = &k.outputs[os[i]].view;
        if v.codec >= whole.len() as u64 || !whole[v.codec as usize] {
            return Err(refuse(q, u, b, NO_NUMBER, vec![os[i] as i64]));
        }
        if v.guards.len() != 0 || v.cells.len() != 1 || v.write_units.len() != 1
            || v.cells[0].buffer.0 != v.write_units[0].buffer.0 || !check_zero_term(&v.lane) {
            return Err(refuse(q, u, b, NOT_PLAIN, vec![os[i] as i64]));
        }
        if !check_same_places(&k.outputs[os[0]].view, &k.outputs[os[i]].view) {
            return Err(refuse(q, u, b, PLACES, vec![os[i] as i64]));
        }
        i += 1;
    }
    let mut near: (u8, &'static str) = (0, NOWHERE);
    let units = d.plans[q].units.len();
    let mut c = u + 1;
    while c < units
        invariant
            at == (u, b),
            u < c <= units == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            forall|o: int| #[trigger] stores_body(*k, o, b as int) ==> listed(os@, o),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            *k == unit_contract(*d, q as int, u as int),
            os@.len() >= 2,
            forall|n: int|
                0 <= n < os@.len() ==> stores_body(*k, #[trigger] os@[n] as int, b as int),
            forall|n: int|
                0 <= n < os@.len() ==> plain_list(
                    k.outputs@[#[trigger] os@[n] as int].view,
                    whole@,
                ),
            forall|n: int|
                0 <= n < os@.len() ==> same_places(
                    k.outputs@[os@[0] as int].view.den(),
                    k.outputs@[#[trigger] os@[n] as int].view.den(),
                ),
        decreases units - c,
    {
        match compared_by(d, q, u, os, c, ix, steps) {
            Ok(x) => {
                proof {
                    lemma_decision_compared(*d, q as int, (u as int, b as int), whole@, os@, x);
                }
                return Ok(x);
            },
            Err(cause) => near = nearer(near, cause),
        }
        c += 1;
    }
    Err(refuse(q, u, b, near.1, vec![]))
}

/// Every event of the contract behind event `j` writes nothing that the read `(v, t)` reads.
pub(crate) fn missed_behind(
    f: &FrameData,
    k: &ContractData,
    j: usize,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: bool)
    requires
        view_fits(*f, *v),
        name_fits(*f, *v, *t),
    ensures
        r ==> forall|i: int|
            j < i < k.events@.len() ==> #[trigger] event_misses(*f, k.events@[i], *v, *t),
{
    let mut i: usize = 0;
    while i < k.events.len()
        invariant
            i <= k.events@.len(),
            view_fits(*f, *v),
            name_fits(*f, *v, *t),
            forall|n: int| j < n < i ==> #[trigger] event_misses(*f, k.events@[n], *v, *t),
        decreases k.events@.len() - i,
    {
        if i > j && !check_event_misses(f, &k.events[i], v, t, steps) {
            return false;
        }
        i += 1;
    }
    true
}

} // verus!
