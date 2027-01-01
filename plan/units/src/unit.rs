//! The static check of one unit: its kernel contract and binding fit the optimized graph and the
//! plan's frame. It reads the plan data only, so what it shows holds at any memory and at every
//! argument the frame admits (`unit_sound::lemma_unit_sound` turns it into the core's `binding_ok`
//! and `words_stable`).
//!
//! A port passes in one form, whatever its view is (`port_points`): each element that the graph
//! asks for is read at one point, and no other point exists. An output passes in one form, whatever
//! its view is (`one_output`): each element that the graph asks for is stored once, and no two
//! share a byte. `unit_pairs::pair_fits` says when two outputs may share a buffer, such as column
//! ranges of the same rows. A unit may run several batch tokens of each request in a layer that
//! keeps a state: an operand may read what the token before computed (`carry_forms`). One whose
//! layers attend to the batch's own tokens may read what the request had before, and then what its
//! tokens up to this one computed.
//!
//! What the check has no rule for is refused by name (`Refusal::Unsupported`): a port with
//! zero-filled points, an index word in the item count or in the length of a body value, and an
//! output that copies a port with a pin.
//!
//! A unit may span devices: a joint event launches once on each (`events_ok`), and a port may
//! mirror an earlier one, another device's copy of the same value (`mirror`).
//!
//! A refusal names the port where there is one. The values of a refused pair of outputs are the two
//! outputs.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use crate::before_record::{find_step_past_window, STEP_PAST_WINDOW};
use crate::own_terms::*;
use crate::bind_graph::*;
use crate::bindings::*;
use crate::carry_forms::*;
use crate::counts::*;
use coral_plan_analysis::coverage::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::defined::*;
use coral_graph_rewrites::derived::*;
use coral_plan_analysis::inside::*;
use crate::mirror::check_mirrors;
use crate::kept_points::PointsKept;
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::linear_below;
use crate::one_output::check_out_exact;
use crate::unit_out::*;
use crate::unit_pairs::*;
use crate::unit_pick::*;
use crate::port_points::*;
use crate::unit_port::*;
use crate::words::WritesSeen;
#[cfg(verus_keep_ghost)]
use crate::words::view_kept;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Why a unit is refused: each a fixed phrase, asserted by its negative control.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SHAPE: &'static str =
    "the binding's lists, names or views do not have the contract's form, or a port feeds nothing";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const EVENTS: &'static str =
    "the contract has no event, or an event with two launches on one rank or device";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const GRAPH: &'static str =
    "a body node is not a computed node of the derived graph with the contract's op and inputs";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const HIDDEN_CHOICE: &'static str =
    "a body node makes a choice that no output of the contract stores, or not for every item that reads it";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_LENGTH: &'static str = "a bound node is not in the derived graph's length table";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const EMPTY_PORT: &'static str = "a port reads a value with no elements";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const LENGTHS: &'static str =
    "a count is not defined, or a length is not the derived graph's, at some argument the frame admits";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OUTPUTS_TOUCH: &'static str =
    "two outputs share a tile and are neither column ranges of the same rows, nor one behind the other, nor the states after two tokens of a piece";

/// See `SHAPE`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const KEY: &'static str =
    "the items' key loads an index word that the unit may write or that lies outside its table, or reads more than the item";

/// What the check has no rule for, and so refuses by name.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FEATURE_WORDS: &'static str =
    "a view, count or name that loads an index word (paged key/value memory, token tables)";

/// See `FEATURE_WORDS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FEATURE_PIN: &'static str = "a pinned coordinate";

/// See `FEATURE_WORDS`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FEATURE_ZERO: &'static str = "a port that takes zeros without a read";

/// The operand's term is not `carry_forms::goes_on` of its port's pin.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CARRY: &'static str =
    "an operand reads the item before it by another term than that the item is not the first token of its request's piece, by the pin of the port it starts from";

/// The operand's port is not `before_record::before_record_port`, or the port's count or the
/// operand's terms are not those that `own_terms::own_terms_ok` asks for.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const EXTENDED: &'static str =
    "an operand reads a port and then what the launch computed for its own items, and how many members the port or the operand has, or which items it takes, is not by the port's own tables as the first event states them";

// ---------------------------------------------------------------- Statements
/// `ls` lists the lengths of the nodes `ns`.
#[verifier::opaque]
pub open spec fn lens_of(t: LensData, ns: Seq<GraphNodeId>, ls: Seq<u64>) -> bool {
    ls.len() == ns.len() && forall|i: int|
        0 <= i < ns.len() ==> t.listed(#[trigger] ns[i]) && ls[i] == t.at(ns[i])
}

/// The nodes the targets name.
// verus-lint: allow(no-new-open-spec): one map over the targets
pub open spec fn target_nodes(ts: Seq<TargetName>) -> Seq<GraphNodeId> {
    ts.map_values(|t: TargetName| t.node)
}

/// The constant 1: a body output has one member an item.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn one() -> Affine {
    Affine {
        linear: Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// Output `o`'s members: one an item for a body value, the copied port's for a copy.
// verus-lint: allow(no-new-open-spec): one match, which every output lemma reads
pub open spec fn out_members(k: KernelContract, o: int) -> Affine {
    match k.outputs[o].source {
        Operand::Body(_) | Operand::Carry { .. } | Operand::Extended { .. } => one(),
        Operand::Input(p) => k.inputs[p as int].members,
    }
}

/// Output `o` is a leaf with no write unit of its own, as a copy's are: the contract has no body,
/// the output's source is a port, and its view names no write unit. The core's `view_injective` and
/// `views_separate` quantify over write units, so they hold of it at once; the copy's one write
/// carries the write units (`copy::copy_form`), and that each leaf lies inside it is
/// `copy::ports_inside`. A contract with a body gives every output a write unit, so its outputs
/// cannot claim bytes another output writes. That a contract without one is a copy, and no kernel,
/// is not asked here: it hangs on the devices (`is_copy`, `coral-plan-devices`).
// verus-lint: allow(no-new-open-spec): three field tests, read by the storage lemmas
pub open spec fn copy_leaf(k: KernelContract, o: int) -> bool {
    k.body.len() == 0 && k.outputs[o].source is Input && k.outputs[o].view.write_units.len() == 0
}

/// The unit's lengths: items number within `n`; body values, ports and outputs have the lengths the
/// graph gives them.
pub struct UnitLens {
    /// The item count's range.
    pub n: Ivl,
    /// The body values' lengths.
    pub body: Seq<u64>,
    /// The ports' value lengths.
    pub ports: Seq<u64>,
    /// The outputs' value lengths.
    pub outs: Seq<u64>,
}

/// `l` is right for the unit at every argument in the frame, no port reads an empty value, and
/// every port and output passes.
#[verifier::opaque]
pub open spec fn lens_static(
    t: LensData,
    f: FrameData,
    k: ContractData,
    b: BindingData,
    l: UnitLens,
) -> bool {
    let (kd, bd) = (k.den(), b.den());
    &&& lens_of(t, bd.body_nodes, l.body) && lens_of(t, target_nodes(bd.inputs), l.ports)
        && lens_of(t, target_nodes(bd.outputs), l.outs)
    &&& items_always(kd, f.params@, l.n)
    &&& forall|bi: int|
        0 <= bi < k.body@.len() ==> body_always(kd, f.params@, l.n, bi, #[trigger] l.body[bi])
    &&& forall|p: int|
        0 <= p < k.inputs@.len() ==> #[trigger] l.ports[p] >= 1 && port_shown(
            f,
            k,
            b,
            p,
            l.ports[p],
        )
    &&& forall|o: int| 0 <= o < k.outputs@.len() ==> out_fits(f, k, b, o, #[trigger] l.outs[o])
}

/// The item count and the body lengths load no word, and the unit never writes a word that its
/// items' key loads.
#[verifier::opaque]
pub open spec fn counts_kept(f: FrameData, k: ContractData, b: BindingData) -> bool {
    &&& k.items.words@.len() == 0 && linear_dims_below(k.items.den().linear, 0)
    &&& key_kept(f, k.events@, k.items.den().linear, b)
    &&& forall|bi: int| 0 <= bi < k.body@.len() ==> (#[trigger] k.body@[bi]).len.words@.len() == 0
}

/// **The check of one unit** (module doc). `ns` and `kinds` are the optimized graph's, `t` its
/// value lengths, `f` the plan's frame.
#[verifier::opaque]
pub open spec fn unit_static_ok(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    t: LensData,
    f: FrameData,
    k: ContractData,
    b: BindingData,
) -> bool {
    let (kd, bd) = (k.den(), b.den());
    &&& shape_ok(kd, bd) && events_ok(kd)
    &&& graph_ok(ns, kinds, kd, bd) && choices_shown(kinds, kd)
    &&& mirrors_ok(ns, kinds, kd, bd)
    &&& counts_kept(f, k, b) && own_terms_ok(f, k)
    &&& exists|l: UnitLens| #[trigger] lens_static(t, f, k, b, l)
    &&& outs_apart(f, k)
}

// ---------------------------------------------------------------- Executable
/// What a unit is checked against: the optimized graph's nodes, op kinds and value lengths, and the
/// plan's frame.
#[derive(Clone, Copy)]
pub struct UnitTables<'a> {
    /// The optimized graph's nodes.
    pub nodes: &'a NodesData,
    /// The optimized graph's op kinds.
    pub kinds: &'a Vec<OpKindData>,
    /// The optimized graph's value lengths.
    pub lens: &'a LensData,
    /// The plan's frame.
    pub frame: &'a FrameData,
}

/// The unit is refused for `cause`, at `port` if it has one.
pub(crate) fn refuse(
    cause: &'static str,
    at: Site,
    port: Option<u64>,
    values: Vec<i64>,
) -> Refusal {
    let site = Site {
        plan: at.plan,
        unit: at.unit,
        contract: at.contract,
        buffer: at.buffer,
        port,
        node: at.node,
    };
    Refusal::Failed { rule: Rule::Bindings, cause, site, values }
}

/// The length of node `n`'s values, if the table has it.
fn len_at(t: &LensData, n: &NodeIdData) -> (r: Option<u64>)
    ensures
        r matches Some(l) ==> t.listed(n.den()) && l == t.at(n.den()),
{
    if n.base.0 >= t.expansion_lens.len() as u64 {
        return None;
    }
    let l = t.expansion_lens[n.base.0 as usize].subs.get(n.sub)?;
    Some(*l)
}

#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn body_lens(t: &LensData, ns: &Vec<NodeIdData>, steps: &mut u64) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(ls) ==> lens_of(*t, ns@.map_values(|n: NodeIdData| n.den()), ls@),
{
    proof {
        reveal(lens_of);
    }
    let ghost d = ns@.map_values(|n: NodeIdData| n.den());
    let mut ls: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < ns.len()
        invariant
            i <= ns@.len(),
            d == ns@.map_values(|n: NodeIdData| n.den()),
            ls@.len() == i,
            forall|x: int| 0 <= x < i ==> t.listed(#[trigger] d[x]) && ls@[x] == t.at(d[x]),
        decreases ns@.len() - i,
    {
        proof {
            reveal(lens_of);
        }
        *steps = steps.saturating_add(1);
        assert(d[i as int] == ns@[i as int].den());
        ls.push(len_at(t, &ns[i])?);
        i += 1;
    }
    Some(ls)
}

#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn target_lens(t: &LensData, ts: &Vec<TargetData>, steps: &mut u64) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(ls) ==> lens_of(
            *t,
            target_nodes(ts@.map_values(|x: TargetData| x.den())),
            ls@,
        ),
{
    proof {
        reveal(lens_of);
    }
    let ghost d = target_nodes(ts@.map_values(|x: TargetData| x.den()));
    let mut ls: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            d == target_nodes(ts@.map_values(|x: TargetData| x.den())),
            ls@.len() == i,
            forall|x: int| 0 <= x < i ==> t.listed(#[trigger] d[x]) && ls@[x] == t.at(d[x]),
        decreases ts@.len() - i,
    {
        proof {
            reveal(lens_of);
        }
        *steps = steps.saturating_add(1);
        assert(d[i as int] == ts@[i as int].node.den());
        ls.push(len_at(t, &ts[i].node)?);
        i += 1;
    }
    Some(ls)
}

fn build_one() -> (r: AffineData)
    ensures
        r.den() == one(),
{
    let r = AffineData {
        linear: LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        assert(r.den().linear.terms =~= Seq::empty());
        assert(r.den().linear.stride_terms =~= Seq::empty());
        assert(r.den().words =~= Seq::empty());
    }
    r
}

/// Why one part of a unit is refused, before its site is known.
enum Refused {
    /// The part breaks the rule.
    Cause(&'static str),
    /// The part uses a form that the check has no rule for.
    Feature(&'static str),
}

impl Refused {
    fn at(self, at: Site, port: Option<u64>, values: Vec<i64>) -> Refusal {
        match self {
            Refused::Cause(c) => refuse(c, at, port, values),
            Refused::Feature(f) => Refusal::Unsupported(f),
        }
    }
}

/// Every port reads a value with elements and passes. `of`: the ports' lengths, and the unit's
/// place; `kept` what was asked of points before.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_ports(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    u: &mut UnitAsked<'_>,
    kept: &mut PointsKept,
    of: (&Vec<u64>, Site),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        b.inputs@.len() == k.inputs@.len() && of.0@.len() == k.inputs@.len(),
        k.events@.len() > 0,
        old(kept).knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(kept).knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> forall|p: int|
            0 <= p < k.inputs@.len() ==> #[trigger] of.0@[p] >= 1 && port_shown(
                *f,
                *k,
                *b,
                p,
                of.0@[p],
            ),
{
    let (l, at) = of;
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            kept.knows(u.h) && u.of(*f, *k),
            p <= k.inputs@.len(),
            b.inputs@.len() == k.inputs@.len() && l@.len() == k.inputs@.len(),
            k.events@.len() > 0,
            forall|x: int| 0 <= x < p ==> #[trigger] l@[x] >= 1 && port_shown(*f, *k, *b, x, l@[x]),
        decreases k.inputs@.len() - p,
    {
        *steps = steps.saturating_add(1);
        if l[p] < 1 {
            return Err(refuse(EMPTY_PORT, at, Some(p as u64), Vec::new()));
        }
        if !k.inputs[p].zero.is_empty() {
            return Err(Refusal::Unsupported(FEATURE_ZERO));
        }
        if let Err(cause) = check_port(f, k, b, (p, l[p]), u, kept, steps) {
            return Err(refuse(cause, at, Some(p as u64), Vec::new()));
        }
        p += 1;
    }
    Ok(())
}

/// `counts_kept`, or why not.
fn check_counts_kept(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    at: Site,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        old(seen).right(*f, k.events@),
    ensures
        final(seen).right(*f, k.events@),
        r is Ok ==> counts_kept(*f, *k, *b),
{
    if !k.items.words.is_empty() || !linear_below(&k.items.linear, 0) {
        return Err(Refusal::Unsupported(FEATURE_WORDS));
    }
    if !check_key_kept(f, &k.events, &k.items.linear, b, seen, steps) {
        return Err(refuse(KEY, at, None, Vec::new()));
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len() && seen.right(*f, k.events@),
            forall|x: int| 0 <= x < bi ==> (#[trigger] k.body@[x]).len.words@.len() == 0,
        decreases k.body@.len() - bi,
    {
        *steps = steps.saturating_add(1);
        if !k.body[bi].len.words.is_empty() {
            return Err(Refusal::Unsupported(FEATURE_WORDS));
        }
        bi += 1;
    }
    proof {
        reveal(counts_kept);
    }
    Ok(())
}

/// `source_free` at output `o`.
fn check_source_free(k: &ContractData, o: usize) -> (ok: bool)
    requires
        o < k.outputs@.len(),
    ensures
        ok ==> source_free(k.den(), o as int),
{
    proof {
        reveal(ContractData::den);
        lemma_no_pin();
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    }
    match &k.outputs[o].source {
        OperandData::Body(_) => true,
        OperandData::Input(p) => {
            if *p >= k.inputs.len() as u64 {
                return false;
            }
            assert(k.den().inputs[*p as int] == k.inputs@[*p as int].den());
            k.inputs[*p as usize].pin.is_none()
        },
        OperandData::Carry { .. } | OperandData::Extended { .. } => false,
    }
}

/// `out_fits` at output `out.0`, whose values have `out.1` elements, with the members that the
/// output's source gives, or why not.
fn check_output(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    out: (usize, u64),
    u: &mut UnitAsked<'_>,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<(), Refused>)
    requires
        out.0 < k.outputs@.len() && out.0 < b.outputs@.len() && k.events@.len() > 0,
        old(asked).points.knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(asked).points.knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> out_fits(*f, *k, *b, out.0 as int, out.1),
{
    let (o, len) = out;
    if !check_source_free(k, o) {
        return Err(Refused::Feature(FEATURE_PIN));
    }
    proof {
        reveal(ContractData::den);
        assert(k.den().outputs[o as int] == k.outputs@[o as int].den());
    }
    let passes = match &k.outputs[o].source {
        OperandData::Body(_) => check_out_exact(f, k, b, (o, &build_one(), len), u, asked, steps),
        OperandData::Input(p) => {
            if *p >= k.inputs.len() as u64 {
                return Err(Refused::Cause(SHAPE));
            }
            assert(k.den().inputs[*p as int] == k.inputs@[*p as int].den());
            check_out_exact(f, k, b, (o, &k.inputs[*p as usize].members, len), u, asked, steps)
        },
        OperandData::Carry { .. } | OperandData::Extended { .. } => return Err(
            Refused::Cause(SHAPE),
        ),
    };
    match passes {
        Ok(()) => Ok(()),
        Err(cause) => Err(Refused::Cause(cause)),
    }
}

/// Every output passes. `of`: the outputs' lengths, and the unit's place; `asked` what the units
/// before it asked.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_outs(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    of: (&Vec<u64>, Site),
    u: &mut UnitAsked<'_>,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        b.outputs@.len() == k.outputs@.len() && of.0@.len() == k.outputs@.len() && k.events@.len()
            > 0,
        old(asked).points.knows(old(u).h) && old(u).of(*f, *k),
    ensures
        final(asked).points.knows(final(u).h) && final(u).of(*f, *k),
        r is Ok ==> forall|o: int|
            0 <= o < k.outputs@.len() ==> out_fits(*f, *k, *b, o, #[trigger] of.0@[o]),
{
    let (l, at) = of;
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            asked.points.knows(u.h) && u.of(*f, *k),
            o <= k.outputs@.len(),
            b.outputs@.len() == k.outputs@.len() && l@.len() == k.outputs@.len() && k.events@.len()
                > 0,
            forall|x: int| 0 <= x < o ==> out_fits(*f, *k, *b, x, #[trigger] l@[x]),
        decreases k.outputs@.len() - o,
    {
        *steps = steps.saturating_add(1);
        if let Err(e) = check_output(f, k, b, (o, l[o]), u, asked, steps) {
            return Err(e.at(at, None, vec![o as i64]));
        }
        o += 1;
    }
    Ok(())
}

/// The clauses of `lens_static`, from what each helper of `check_lens` says of the raw lists.
proof fn lemma_lens_static(t: LensData, f: FrameData, k: ContractData, b: BindingData, l: UnitLens)
    requires
        lens_of(t, b.body_nodes@.map_values(|n: NodeIdData| n.den()), l.body),
        lens_of(t, target_nodes(b.inputs@.map_values(|x: TargetData| x.den())), l.ports),
        lens_of(t, target_nodes(b.outputs@.map_values(|x: TargetData| x.den())), l.outs),
        items_always(k.den(), f.params@, l.n),
        forall|bi: int|
            0 <= bi < k.body@.len() ==> body_always(
                k.den(),
                f.params@,
                l.n,
                bi,
                #[trigger] l.body[bi],
            ),
        forall|p: int|
            0 <= p < k.inputs@.len() ==> #[trigger] l.ports[p] >= 1 && port_shown(
                f,
                k,
                b,
                p,
                l.ports[p],
            ),
        forall|o: int| 0 <= o < k.outputs@.len() ==> out_fits(f, k, b, o, #[trigger] l.outs[o]),
    ensures
        lens_static(t, f, k, b, l),
{
    reveal(lens_static);
    assert(b.den().body_nodes =~= b.body_nodes@.map_values(|n: NodeIdData| n.den()));
    assert(b.den().inputs =~= b.inputs@.map_values(|x: TargetData| x.den()));
    assert(b.den().outputs =~= b.outputs@.map_values(|x: TargetData| x.den()));
}

/// The unit's lengths against the graph's, its ports and its outputs. `writes`: what was found of
/// its writes.
fn check_lens(
    t: &UnitTables,
    k: &ContractData,
    b: &BindingData,
    asked: &mut StartAnswers,
    writes: WritesSeen,
    at: Site,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        writes.right(*t.frame, k.events@) && carries_ok(k.den()),
        b.body_nodes@.len() == k.body@.len(),
        b.inputs@.len() == k.inputs@.len(),
        b.outputs@.len() == k.outputs@.len(),
        k.events@.len() > 0,
    ensures
        r is Ok ==> own_terms_ok(*t.frame, *k) && exists|l: UnitLens| #[trigger]
            lens_static(*t.lens, *t.frame, *k, *b, l),
{
    let (bl, pl, ol) = match (
        body_lens(t.lens, &b.body_nodes, steps),
        target_lens(t.lens, &b.inputs, steps),
        target_lens(t.lens, &b.outputs, steps),
    ) {
        (Some(x), Some(y), Some(z)) => (x, y, z),
        _ => return Err(refuse(NO_LENGTH, at, None, Vec::new())),
    };
    assert(bl@.len() == k.body@.len() && pl@.len() == k.inputs@.len() && ol@.len()
        == k.outputs@.len()) by {
        reveal(lens_of);
    }
    let n = match find_item_count_range(k, &bl, &t.frame.params, steps) {
        Some(n) => n,
        None => return Err(refuse(LENGTHS, at, None, Vec::new())),
    };
    if let Some(p) = find_step_past_window(k, n.1, steps) {
        return Err(refuse(STEP_PAST_WINDOW, at, Some(p as u64), vec![n.1]));
    }
    let mut writes = writes;
    if !check_own_terms(t.frame, k, &mut writes, steps) {
        return Err(refuse(EXTENDED, at, None, Vec::new()));
    }
    // The ports and the outputs of a unit are asked under the same ranges and facts.

    let h = asked.points.given(&t.frame.params, &k.events[0].int_pre);
    let mut u = UnitAsked { h, writes };
    check_ports(t.frame, k, b, &mut u, &mut asked.points, (&pl, at), steps)?;
    check_outs(t.frame, k, b, (&ol, at), &mut u, asked, steps)?;
    let ghost l = UnitLens { n, body: bl@, ports: pl@, outs: ol@ };
    assert forall|p: int| 0 <= p < k.inputs@.len() implies #[trigger] l.ports[p] >= 1 && port_shown(
        *t.frame,
        *k,
        *b,
        p,
        l.ports[p],
    ) by {
        assert(l.ports[p] == pl@[p]);
    }
    proof {
        lemma_lens_static(*t.lens, *t.frame, *k, *b, l);
    }
    assert(lens_static(*t.lens, *t.frame, *k, *b, l));
    Ok(())
}

/// What the units of a start asked, for all its plans: of the overlap rule, and of points. Most
/// questions come again for each layer and each plan.
pub struct StartAnswers {
    /// Whether two places share a byte.
    pub apart: Answers,
    /// Whether the points of a view are those that are asked for.
    pub points: PointsKept,
    /// The kinds of units that were taken by further facts, which are asked with these first. Only
    /// a hint: no proof reads it.
    pub more_first: Vec<UnitKind>,
}

/// How many of its parts a unit has.
#[derive(Clone, Copy)]
pub struct UnitKind {
    /// The ports that it reads by.
    pub inputs: usize,
    /// What it stores.
    pub outputs: usize,
    /// The values that it computes.
    pub body: usize,
    /// Its launches, by the event.
    pub events: usize,
}

impl StartAnswers {
    /// Nothing yet.
    #[allow(clippy::new_without_default, reason = "a start makes one, by name")]
    pub fn new() -> (r: StartAnswers) {
        StartAnswers { apart: Answers::new(), points: PointsKept::new(), more_first: Vec::new() }
    }
}

/// **The check of one unit, run**, sound. `at` is the unit's place in the plan data, and `asked`
/// what the units before it asked. Linear in the unit's ports, body nodes and outputs, but for
/// pairs of outputs and of body nodes of the one kernel.
pub fn check_unit(
    t: &UnitTables,
    k: &ContractData,
    b: &BindingData,
    at: Site,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> unit_static_ok(t.nodes.den(), kinds_den(t.kinds@), *t.lens, *t.frame, *k, *b),
{
    if let Some((bi, a)) = find_carry_unfit(k, steps) {
        let cause = if matches!(k.body[bi].args[a], OperandData::Extended { .. }) {
            EXTENDED
        } else {
            CARRY
        };
        return Err(refuse(cause, at, None, Vec::new()));
    }
    if !check_binding_shape(k, b, steps) {
        return Err(refuse(SHAPE, at, None, Vec::new()));
    }
    proof {
        lemma_shape_ok(k.den(), b.den());
        reveal(ContractData::den);
        assert(b.den().body_nodes.len() == b.body_nodes@.len() && k.den().body.len()
            == k.body@.len());
        assert(b.den().inputs.len() == b.inputs@.len() && k.den().inputs.len() == k.inputs@.len());
        assert(b.den().outputs.len() == b.outputs@.len() && k.den().outputs.len()
            == k.outputs@.len());
    }
    if !check_event_shapes(k, steps) {
        return Err(refuse(EVENTS, at, None, Vec::new()));
    }
    assert(k.events@.len() > 0) by {
        reveal(events_ok);
        reveal(ContractData::den);
    }
    if !check_graph_binding(t.nodes, t.kinds, k, b, steps) {
        return Err(refuse(GRAPH, at, None, Vec::new()));
    }
    if !check_choices_shown(t.kinds, k, steps) {
        return Err(refuse(HIDDEN_CHOICE, at, None, Vec::new()));
    }
    check_mirrors(t.nodes, t.kinds, k, b, at, steps)?;
    let mut writes = WritesSeen::new();
    check_counts_kept(t.frame, k, b, at, &mut writes, steps)?;
    assert(carries_ok(k.den())) by {
        reveal(shape_ok);
    }
    check_lens(t, k, b, asked, writes, at, steps)?;
    check_outputs_apart(t.frame, k, at, &mut asked.apart, steps)?;
    proof {
        reveal(unit_static_ok);
        reveal(outs_apart);
    }
    Ok(())
}

} // verus!
