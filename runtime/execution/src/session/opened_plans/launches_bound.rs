//! **Finds the plugin that writes a plan's own tables, and checks the plan's units with it, once
//! when the session opens** ([`writer_of`]). Some kernels want to be told in a form of their own
//! where the batched requests leave their states, and a plugin writes such tables
//! ([`TableWriter`]). The engine gives the plugin the plan's numbers. It then asks the plugin about
//! each unit that stores an intermediate state or has a launch named by a hint, whether that unit
//! is bound (`TableWriter::binds`): to the step's tables, and to the pool of its own layer.
//!
//! The layer's own pool is the buffer into which the unit stores its states by its contract
//! (`own_pool`). The plan's check has tied that buffer to the layer. Two layers of one store name
//! their units by the same numbers. So if a launch were given the other layer's pool, no table and
//! no fact would show it, and only this check refuses it.
//!
//! **The contracts decide which units are asked about, whatever the hints say**: each unit one of
//! whose outputs may be placed by a word of the engine's table of units for intermediate states. A
//! hint only names arguments. A unit without a needed hint is refused here, and so is a build that
//! is named twice. Whether two names may stand for one argument is for the plugin to decide. What a
//! plugin says of the arguments is its own statement (`TableWriter::binds`). Without it the engine
//! knows that no launch has another layer's pool, which the plan's own check requires, and that a
//! pointer into the unit's own pool points to its first byte; and by the plugin's laws it knows the
//! contract's facts about the plugin's tables.
//!
//! No step repeats any of these checks.
use coral_collections::same::same;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_params::ParamNames;
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUpload, BlockUploads};
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::kept_block::writer::{OwnTablesWriter, PluginTableWriter};
use coral_runtime_table_checks::staged_facts::unit_rows::own_tables;
use coral_runtime_table_checks::staged_facts::written::plan_laws::{
    read_plan_asks, IntermediateStateAsk,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    kept_block::writer::WriterClaims, unit_rows::are_own_tables, written::own_laws::laws_promised,
};
use coral_plan_ir::data::{
    kind_width, ArgData, ContractData, DeploymentData, EventData, LaunchData, LinearData, UnitData,
    VarData, WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::table_writer::{
    ChosenPlan, CopiedPart, KernelHint, NamedArguments, TableWriter,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::WriterBatchCounts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::array::array_as_slice;
use vstd::prelude::*;

verus! {

/// Why a plan does not get the writer that it needs: the unit, if one unit is at fault, and the
/// reason in words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WriterRefused {
    /// The plan's unit.
    pub unit: Option<usize>,
    /// What does not fit.
    pub why: &'static str,
}

/// A refusal of the plan as a whole.
fn of_plan(why: &'static str) -> (r: WriterRefused) {
    WriterRefused { unit: None, why }
}

// ---------------------------------------------------------------- Which units are asked
/// A hint names the code object of launch `l`.
#[verifier::opaque]
pub open spec fn named<S>(l: LaunchData, hints: Seq<KernelHint<S>>) -> bool {
    exists|h: int| 0 <= h < hints.len() && (#[trigger] hints[h]).digest@ == l.digest@
}

/// `named`, decided.
fn is_named<S>(l: &LaunchData, hints: &[KernelHint<S>]) -> (r: bool)
    ensures
        r == named(*l, hints@),
{
    let mut h: usize = 0;
    while h < hints.len()
        invariant
            h <= hints@.len() && forall|x: int|
                0 <= x < h ==> (#[trigger] hints@[x]).digest@ != l.digest@,
        decreases hints@.len() - h,
    {
        if same(array_as_slice(&hints[h].digest), l.digest.as_slice()) {
            proof {
                reveal(named);
                assert(hints@[h as int].digest@ == l.digest@);
            }
            return true;
        }
        h += 1;
    }
    proof {
        reveal(named);
    }
    false
}

/// A hint names a launch of event `e`.
#[verifier::opaque]
pub open spec fn event_named<S>(e: EventData, hints: Seq<KernelHint<S>>) -> bool {
    exists|i: int| 0 <= i < e.launches@.len() && named(#[trigger] e.launches@[i], hints)
}

/// `event_named`, decided.
fn is_event_named<S>(e: &EventData, hints: &[KernelHint<S>]) -> (r: bool)
    ensures
        r == event_named(*e, hints@),
{
    let mut i: usize = 0;
    while i < e.launches.len()
        invariant
            i <= e.launches@.len() && forall|x: int|
                0 <= x < i ==> !named(#[trigger] e.launches@[x], hints@),
        decreases e.launches@.len() - i,
    {
        if is_named(&e.launches[i], hints) {
            proof {
                reveal(event_named);
                assert(named(e.launches@[i as int], hints@));
            }
            return true;
        }
        i += 1;
    }
    proof {
        reveal(event_named);
    }
    false
}

/// A hint names a launch of one of the events.
#[verifier::opaque]
pub open spec fn events_named<S>(es: Seq<EventData>, hints: Seq<KernelHint<S>>) -> bool {
    exists|e: int| 0 <= e < es.len() && event_named(#[trigger] es[e], hints)
}

/// `events_named`, decided.
fn is_unit_named<S>(es: &[EventData], hints: &[KernelHint<S>]) -> (r: bool)
    ensures
        r == events_named(es@, hints@),
{
    let mut e: usize = 0;
    while e < es.len()
        invariant
            e <= es@.len() && forall|x: int| 0 <= x < e ==> !event_named(#[trigger] es@[x], hints@),
        decreases es@.len() - e,
    {
        if is_event_named(&es[e], hints) {
            proof {
                reveal(events_named);
                assert(event_named(es@[e as int], hints@));
            }
            return true;
        }
        e += 1;
    }
    proof {
        reveal(events_named);
    }
    false
}

// ---------------------------------------------------------------- The pool of a unit's own states
/// Cell `x.1` of output `x.0` is a value that the unit stores where a word of a table says, so it
/// is a state in a unit of a store.
// verus-lint: allow(no-new-open-spec): the term that `own_pool` is matched on
pub open spec fn state_cell(k: ContractData, x: (int, int)) -> bool {
    0 <= x.0 < k.outputs@.len() && 0 <= x.1 < k.outputs@[x.0].view.cells@.len()
        && k.outputs@[x.0].view.cells@[x.1].offset.words@.len() > 0
}

/// **By its contract, the unit stores a state, and all its states go into buffer `b`.**
#[verifier::opaque]
pub open spec fn own_pool(k: ContractData, b: BufferIx) -> bool {
    (exists|x: (int, int)| #[trigger] state_cell(k, x)) && forall|x: (int, int)| #[trigger]
        state_cell(k, x) ==> k.outputs@[x.0].view.cells@[x.1].buffer == b
}

/// Finds the buffer of `own_pool`. `None`: the unit stores no such value, or stores into two
/// buffers.
fn pool_of(k: &ContractData) -> (r: Option<BufferIx>)
    ensures
        r matches Some(b) ==> own_pool(*k, b),
{
    let mut pool: Option<BufferIx> = None;
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            pool is Some ==> exists|x: (int, int)| #[trigger] state_cell(*k, x),
            forall|x: (int, int)| #[trigger]
                state_cell(*k, x) && x.0 < o ==> pool == Some(
                    k.outputs@[x.0].view.cells@[x.1].buffer,
                ),
        decreases k.outputs@.len() - o,
    {
        let cells = &k.outputs[o].view.cells;
        let mut c: usize = 0;
        while c < cells.len()
            invariant
                o < k.outputs@.len() && *cells == k.outputs@[o as int].view.cells && c
                    <= cells@.len(),
                pool is Some ==> exists|x: (int, int)| #[trigger] state_cell(*k, x),
                forall|x: (int, int)| #[trigger]
                    state_cell(*k, x) && (x.0 < o || x.0 == o && x.1 < c) ==> pool == Some(
                        k.outputs@[x.0].view.cells@[x.1].buffer,
                    ),
            decreases cells@.len() - c,
        {
            if !cells[c].offset.words.is_empty() {
                let b = cells[c].buffer;
                if let Some(a) = pool {
                    if a.0 != b.0 {
                        return None;
                    }
                }
                assert(state_cell(*k, (o as int, c as int)));
                pool = Some(b);
            }
            c += 1;
        }
        o += 1;
    }
    proof {
        reveal(own_pool);
    }
    pool
}

// ---------------------------------------------------------------- Which units leave a state in the
// middle, by their contracts
/// Word `x.2` of cell `x.1` of output `x.0` may be in the engine's table of units for intermediate
/// states, as the upload leaves it. So the unit may store such a state.
// verus-lint: allow(no-new-open-spec): the term that `keeps_states` is matched on
pub open spec fn kept_word(k: ContractData, p: ChosenPlan<'_>, x: (int, int, int)) -> bool {
    &&& 0 <= x.0 < k.outputs@.len() && 0 <= x.1 < k.outputs@[x.0].view.cells@.len() && 0 <= x.2
        < k.outputs@[x.0].view.cells@[x.1].offset.words@.len()
    &&& in_kept(k.outputs@[x.0].view.cells@[x.1].offset.words@[x.2].1, p)
}

/// The term never lowers the index: it is a coordinate, which is at least 0, with a factor of at
/// least 0.
// verus-lint: allow(no-new-open-spec): the term that `leads_back` is matched on
pub open spec fn leads_on(t: (i64, VarData)) -> bool {
    t.0 >= 0 && t.1 is Dim
}

/// The index may be below its constant: through a term that may lower it, such as a parameter,
/// which may be negative.
#[verifier::opaque]
pub open spec fn leads_back(l: LinearData) -> bool {
    l.stride_terms@.len() > 0 || exists|i: int|
        0 <= i < l.terms@.len() && !#[trigger] leads_on(l.terms@[i])
}

/// One of the words that `w` ranges over may be in that table: the first one is, or the first one
/// is before the table and `w` has further words, or `w` may go below its constant. How far `w`
/// ranges is not computed.
// verus-lint: allow(no-new-open-spec): comparisons of one word's place
pub open spec fn in_kept(w: WordData, p: ChosenPlan<'_>) -> bool {
    let first = p.copy.start + w.index.constant * word_width(w.kind.den());
    w.buffer == p.copy.dev && (leads_back(w.index) || first < p.own.last.0 && (p.own.kept.0 <= first
        || w.index.terms@.len() > 0))
}

/// **The unit whose contract is `k` may store intermediate states**, by its contract alone, without
/// a hint.
#[verifier::opaque]
pub open spec fn keeps_states(k: ContractData, p: ChosenPlan<'_>) -> bool {
    exists|x: (int, int, int)| #[trigger] kept_word(k, p, x)
}

/// `leads_back`, decided.
fn is_back(l: &LinearData) -> (r: bool)
    ensures
        r == leads_back(*l),
{
    proof {
        reveal(leads_back);
    }
    if !l.stride_terms.is_empty() {
        return true;
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && forall|x: int| 0 <= x < i ==> #[trigger] leads_on(l.terms@[x]),
        decreases l.terms@.len() - i,
    {
        let (k, v) = &l.terms[i];
        if *k < 0 || !matches!(v, VarData::Dim(_)) {
            proof {
                reveal(leads_back);
                assert(!leads_on(l.terms@[i as int]));
            }
            return true;
        }
        assert(leads_on(l.terms@[i as int]));
        i += 1;
    }
    false
}

/// `in_kept`, decided.
fn is_in_kept(w: &WordData, p: &ChosenPlan<'_>) -> (r: bool)
    ensures
        r == in_kept(*w, *p),
{
    if w.buffer.0 != p.copy.dev.0 {
        return false;
    }
    let (c, width) = (w.index.constant as i128, kind_width(&w.kind) as i128);
    proof {
        lemma_mul_inequality(c as int, i64::MAX as int, width as int);
        lemma_mul_inequality(i64::MIN as int, c as int, width as int);
    }
    let first = p.copy.start as i128 + c * width;
    is_back(&w.index) || first < p.own.last.0 as i128 && (p.own.kept.0 as i128 <= first
        || !w.index.terms.is_empty())
}

/// Whether the unit may store intermediate states. `false`: it stores none.
fn is_keeping(k: &ContractData, p: &ChosenPlan<'_>) -> (r: bool)
    ensures
        !r ==> !keeps_states(*k, *p),
{
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && forall|x: (int, int, int)| #[trigger]
                kept_word(*k, *p, x) ==> x.0 >= o,
        decreases k.outputs@.len() - o,
    {
        let cells = &k.outputs[o].view.cells;
        let mut c: usize = 0;
        while c < cells.len()
            invariant
                o < k.outputs@.len() && *cells == k.outputs@[o as int].view.cells && c
                    <= cells@.len(),
                forall|x: (int, int, int)| #[trigger]
                    kept_word(*k, *p, x) ==> x.0 > o || x.0 == o && x.1 >= c,
            decreases cells@.len() - c,
        {
            let words = &cells[c].offset.words;
            let mut w: usize = 0;
            while w < words.len()
                invariant
                    o < k.outputs@.len() && *cells == k.outputs@[o as int].view.cells && c
                        < cells@.len() && *words == cells@[c as int].offset.words && w
                        <= words@.len(),
                    forall|x: (int, int, int)| #[trigger]
                        kept_word(*k, *p, x) ==> x.0 > o || x.0 == o && (x.1 > c || x.1 == c && x.2
                            >= w),
                decreases words@.len() - w,
            {
                if is_in_kept(&words[w].1, p) {
                    return true;
                }
                w += 1;
            }
            c += 1;
        }
        o += 1;
    }
    proof {
        reveal(keeps_states);
    }
    false
}

// ---------------------------------------------------------------- The unit's own pool among its
// arguments
/// If argument `x.2` of launch `x.1` of event `x.0` points into buffer `b`, it points to its first
/// byte.
// verus-lint: allow(no-new-open-spec): the term that `pool_from_start` is matched on
pub open spec fn starts_pool(es: Seq<EventData>, b: BufferIx, x: (int, int, int)) -> bool {
    0 <= x.0 < es.len() && 0 <= x.1 < es[x.0].launches@.len() && 0 <= x.2
        < es[x.0].launches@[x.1].args@.len() ==> match es[x.0].launches@[x.1].args@[x.2] {
        ArgData::Ptr { buffer, offset } => buffer == b ==> offset.words@.len() == 0
            && offset.linear.terms@.len() == 0 && offset.linear.stride_terms@.len() == 0
            && offset.linear.constant == 0,
        _ => true,
    }
}

/// **Every pointer into the unit's own pool points to its first byte**, whichever arguments a hint
/// names. The plan's own check already ensures that no launch has a pointer into another layer's
/// pool: a launch's event states what it does with each buffer that it is given
/// (`event_launches_ok`), and this unit's events state nothing about that one.
#[verifier::opaque]
pub open spec fn pool_from_start(es: Seq<EventData>, b: BufferIx) -> bool {
    forall|x: (int, int, int)| #[trigger] starts_pool(es, b, x)
}

/// `pool_from_start`, decided.
fn is_from_start(es: &[EventData], b: BufferIx) -> (r: bool)
    ensures
        r ==> pool_from_start(es@, b),
{
    let mut e: usize = 0;
    while e < es.len()
        invariant
            e <= es@.len() && forall|x: (int, int, int)|
                x.0 < e ==> #[trigger] starts_pool(es@, b, x),
        decreases es@.len() - e,
    {
        let ls = &es[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < es@.len() && *ls == es@[e as int].launches && l <= ls@.len(),
                forall|x: (int, int, int)|
                    x.0 < e || x.0 == e && x.1 < l ==> #[trigger] starts_pool(es@, b, x),
            decreases ls@.len() - l,
        {
            let args = &ls[l].args;
            let mut a: usize = 0;
            while a < args.len()
                invariant
                    e < es@.len() && *ls == es@[e as int].launches && l < ls@.len() && *args
                        == ls@[l as int].args && a <= args@.len(),
                    forall|x: (int, int, int)|
                        x.0 < e || x.0 == e && (x.1 < l || x.1 == l && x.2 < a)
                            ==> #[trigger] starts_pool(es@, b, x),
                decreases args@.len() - a,
            {
                if let ArgData::Ptr { buffer, offset } = &args[a] {
                    if buffer.0 == b.0 && !(offset.words.is_empty()
                        && offset.linear.terms.is_empty() && offset.linear.stride_terms.is_empty()
                        && offset.linear.constant == 0) {
                        return false;
                    }
                }
                a += 1;
            }
            l += 1;
        }
        e += 1;
    }
    proof {
        reveal(pool_from_start);
    }
    true
}

// ---------------------------------------------------------------- All units of a plan
/// The unit whose contract is `k` stores its states into its own layer's pool, where the step's
/// batched requests leave them.
#[verifier::opaque]
pub open spec fn unit_held<W: TableWriter>(
    w: W,
    p: ChosenPlan<'_>,
    k: ContractData,
    hints: Seq<KernelHint<W::Slots>>,
) -> bool {
    exists|b: BufferIx| #[trigger]
        own_pool(k, b) && w.binds(p, k.events@, hints, b) && pool_from_start(k.events@, b)
}

/// Unit `u` has a contract, and if the unit may store an intermediate state by that contract, or a
/// hint names one of its launches, `unit_held` holds for it.
// verus-lint: allow(no-new-open-spec): the term that `units_held` is matched on
pub open spec fn unit_ok<W: TableWriter>(
    w: W,
    p: ChosenPlan<'_>,
    d: DeploymentData,
    u: UnitData,
    hints: Seq<KernelHint<W::Slots>>,
) -> bool {
    &&& u.contract.0 < d.contracts@.len()
    &&& events_named(d.contracts@[u.contract.0 as int].events@, hints) || keeps_states(
        d.contracts@[u.contract.0 as int],
        p,
    ) ==> unit_held(w, p, d.contracts@[u.contract.0 as int], hints)
}

/// **Each unit of plan `q` that may store an intermediate state is checked**, and so is each with a
/// launch that a hint names. So a missing hint leaves no unit unchecked.
#[verifier::opaque]
pub open spec fn units_held<W: TableWriter>(
    w: W,
    p: ChosenPlan<'_>,
    d: DeploymentData,
    q: int,
    hints: Seq<KernelHint<W::Slots>>,
) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> unit_ok(
            w,
            p,
            d,
            #[trigger] d.plans@[q].units@[u],
            hints,
        )
}

/// Checks one unit.
fn ask_unit<W: TableWriter>(
    w: &W,
    p: &ChosenPlan<'_>,
    d: &DeploymentData,
    u: &UnitData,
    hints: &[KernelHint<W::Slots>],
) -> (r: Result<(), &'static str>)
    requires
        w.of(*p),
    ensures
        r is Ok ==> unit_ok(*w, *p, *d, *u, hints@),
{
    if u.contract.0 >= d.contracts.len() as u64 {
        return Err("a unit has no contract");
    }
    let k = &d.contracts[u.contract.0 as usize];
    if is_unit_named(k.events.as_slice(), hints) || is_keeping(k, p) {
        let Some(b) = pool_of(k) else {
            return Err(
                "the contract of a kernel that keeps a state in the middle of a row does not name one buffer for its states",
            );
        };
        w.is_bound(p, k.events.as_slice(), hints, b)?;
        if !is_from_start(k.events.as_slice(), b) {
            return Err("a launch is given a pointer into the middle of its layer's states");
        }
        proof {
            reveal(unit_held);
        }
    }
    Ok(())
}

/// **Finds the writer of plan `q`**, for the numbers `p`, and checks each of the plan's units with
/// it. The plan's batched requests leave intermediate states, so without a writer the plan is
/// refused: its units would run unchecked.
fn find_writer<W: TableWriter>(
    d: &DeploymentData,
    q: usize,
    p: &ChosenPlan<'_>,
    hints: &[KernelHint<W::Slots>],
) -> (r: Result<W, WriterRefused>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(w) ==> w.of(*p) && units_held(w, *p, *d, q as int, hints@),
{
    let w = match W::find(p, hints) {
        Ok(Some(w)) => w,
        Ok(None) => return Err(
            of_plan(
                "the rows of a plan leave states on the way, and none of its launches is of a kernel whose tables a plugin of the library writes",
            ),
        ),
        Err(why) => return Err(of_plan(why)),
    };
    let units = d.plans[q].units.as_slice();
    let mut u: usize = 0;
    while u < units.len()
        invariant
            u <= units@.len() && units@ == d.plans@[q as int].units@ && w.of(*p),
            forall|x: int| 0 <= x < u ==> unit_ok(w, *p, *d, #[trigger] units@[x], hints@),
        decreases units@.len() - u,
    {
        if let Err(why) = ask_unit(&w, p, d, &units[u], hints) {
            return Err(WriterRefused { unit: Some(u), why });
        }
        u += 1;
    }
    proof {
        reveal(units_held);
    }
    Ok(w)
}

// ---------------------------------------------------------------- What the plugin is handed
/// Whether a hint names this digest.
fn is_known<S>(hints: &[KernelHint<S>], digest: &[u8; 32]) -> (r: bool) {
    let mut h: usize = 0;
    while h < hints.len()
        decreases hints@.len() - h,
    {
        if same(array_as_slice(&hints[h].digest), array_as_slice(digest)) {
            return true;
        }
        h += 1;
    }
    false
}

/// The hints with the argument positions in the plugin's form. Refused: a kernel whose argument
/// names no plugin knows, since its launches would run unchecked; and a build that is named twice,
/// since only one of the two hints would be used.
pub fn hints_of<W: TableWriter>(all: &[NamedArguments]) -> (r: Result<
    Vec<KernelHint<W::Slots>>,
    WriterRefused,
>) {
    let mut hints: Vec<KernelHint<W::Slots>> = Vec::with_capacity(all.len());
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        let Some(slots) = W::slots(all[i].places) else {
            return Err(
                of_plan(
                    "the build names the arguments of a kernel, and no writer of the library knows it by these names",
                ),
            );
        };
        if is_known(hints.as_slice(), &all[i].digest) {
            return Err(of_plan("the arguments of one build are named twice"));
        }
        hints.push(KernelHint { digest: all[i].digest, slots });
        i += 1;
    }
    Ok(hints)
}

/// The events of plan `q` with launches, in the order of its units.
pub(super) fn events_with_launches(d: &DeploymentData, q: usize) -> (r: Vec<&EventData>)
    requires
        q < d.plans@.len(),
{
    let units = d.plans[q].units.as_slice();
    let mut es: Vec<&EventData> = Vec::new();
    let mut u: usize = 0;
    while u < units.len()
        decreases units@.len() - u,
    {
        let c = units[u].contract.0;
        if c < d.contracts.len() as u64 {
            let of = d.contracts[c as usize].events.as_slice();
            let mut e: usize = 0;
            while e < of.len()
                decreases of@.len() - e,
            {
                if !of[e].launches.is_empty() {
                    es.push(&of[e]);
                }
                e += 1;
            }
        }
        u += 1;
    }
    es
}

/// The first upload whose part of the block contains byte `at`.
fn upload_with(list: &[BlockUpload], at: usize) -> (r: Option<CopiedPart>) {
    let mut i: usize = 0;
    while i < list.len()
        decreases list@.len() - i,
    {
        let u = &list[i];
        if u.part.start <= at && at < u.part.end {
            return Some(CopiedPart { dev: u.dev, start: u.part.start, end: u.part.end });
        }
        i += 1;
    }
    None
}

/// **The numbers, for the plugin, of a plan whose batched requests leave an intermediate state**:
/// the engine's own tables of that store, the page size, the most steps that a record runs, the
/// store's last unit, and where the upload puts the block. `Ok(None)`: no store of the plan has
/// intermediate states. `ways`: the stores that have them.
fn numbers_of<'a>(
    w: &PlanBlockWriter,
    ways: &[IntermediateStateAsk],
    uploads: &[BlockUpload],
    events: &'a [&'a EventData],
) -> (r: Result<Option<ChosenPlan<'a>>, WriterRefused>)
    ensures
        r matches Ok(Some(p)) ==> ways@.len() == 1 && p.len == w.block_len && are_own_tables(
            ways@[0].of,
            p.own,
        ),
        r matches Ok(None) ==> ways@.len() == 0,
{
    if ways.is_empty() {
        return Ok(None);
    }
    if ways.len() != 1 {
        return Err(
            of_plan("two stores of a plan leave states on the way, and a writer is told of one"),
        );
    }
    if w.cells_plans.is_empty() {
        return Err(
            of_plan(
                "a plan leaves states on the way at the ends of pages, and has no store of pages",
            ),
        );
    }
    let k = &ways[0].of;
    let pages = &w.cells_plans[0];
    let Some(own) = own_tables(k) else {
        return Err(of_plan("the table of units lies behind the end of what can be counted"));
    };
    let Some(copy) = upload_with(uploads, k.starts.at) else {
        return Err(of_plan("the table of where the rows start goes to no GPU"));
    };
    Ok(
        Some(
            ChosenPlan {
                own,
                page: pages.cells,
                most: pages.tokens,
                units: k.of.most,
                len: w.block_len,
                events,
                copy,
            },
        ),
    )
}

// ---------------------------------------------------------------- The writer goes to the plan's
// block
/// No store of the plan has intermediate states: the engine has no table that would say where to
/// cut.
#[verifier::opaque]
pub open spec fn no_mid_prompt_state(w: PlanBlockWriter) -> bool {
    forall|i: int| 0 <= i < w.states_plan@.len() ==> (#[trigger] w.states_plan@[i]).cut_at is None
}

/// Whether a store of the plan has intermediate states.
fn writes_mid_prompt_state(w: &PlanBlockWriter) -> (r: bool)
    ensures
        !r ==> no_mid_prompt_state(*w),
{
    let mut i: usize = 0;
    while i < w.states_plan.len()
        invariant
            i <= w.states_plan@.len() && forall|x: int|
                0 <= x < i ==> (#[trigger] w.states_plan@[x]).cut_at is None,
        decreases w.states_plan@.len() - i,
    {
        if w.states_plan[i].cut_at.is_some() {
            return true;
        }
        i += 1;
    }
    proof {
        reveal(no_mid_prompt_state);
    }
    false
}

/// **What plan `q` says about its block by a plugin's writer** (`x`, `None` for a plan without one)
/// comes from a writer that satisfies `units_held` for the plan.
#[verifier::opaque]
pub open spec fn writer_held<W: TableWriter>(
    d: DeploymentData,
    q: int,
    hints: Seq<KernelHint<W::Slots>>,
    x: Option<WriterClaims>,
) -> bool {
    x matches Some(x) ==> exists|w: W|
        said_of(w, x) && #[trigger] units_held(w, x.plan, d, q, hints)
}

/// `x` is what the writer `w` says about its plan's block: its columns, and what its words are.
#[verifier::opaque]
pub open spec fn said_of<W: TableWriter>(w: W, x: WriterClaims) -> bool {
    w.of(x.plan) && w.columns() == x.columns && forall|b: Seq<u8>, v: WriterBatchCounts| #[trigger]
        (x.written)(b, v) == w.written(b, v)
}

/// If `x` is what `w` says and `w` satisfies `units_held`, then `writer_held` holds for `x`.
proof fn lemma_held_by<W: TableWriter>(
    w: W,
    x: WriterClaims,
    d: DeploymentData,
    q: int,
    hints: Seq<KernelHint<W::Slots>>,
)
    requires
        said_of(w, x) && units_held(w, x.plan, d, q, hints),
    ensures
        writer_held::<W>(d, q, hints, Some(x)),
{
    reveal(writer_held);
    // The solver needs the hint that the option contains `x`.
    let y = Some(x);
    assert(y->0 == x);
    assert(said_of(w, y->0) && units_held(w, (y->0).plan, d, q, hints));
}

/// What the writer `x` of a plan says, if it has one.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn said_by<W: TableWriter>(x: Option<OwnTablesWriter<W>>) -> Option<WriterClaims> {
    match x {
        Some(x) => Some(x.writer.says()),
        None => None,
    }
}

/// **Finds the writer of the tables that plan `q` needs besides the engine's, and checks each unit
/// with it**, once, by the engine's own tables `w`. This comes before the check that each byte that
/// the plan reads is written (`with_reads`), and before the plan's block is made with the writer
/// (`BlockBuilder::open`). `Ok(None)` is returned only if the plan's batched requests leave no
/// intermediate state.
pub fn writer_of<W: TableWriter>(
    d: &DeploymentData,
    q: usize,
    w: &PlanBlockWriter,
    t: &InvocationPlaces,
    names: (&ParamNames, usize),
    u: &BlockUploads<'_>,
    hints: &[KernelHint<W::Slots>],
) -> (r: Result<Option<OwnTablesWriter<W>>, WriterRefused>)
    requires
        q < d.plans@.len() && u.wf(),
    ensures
        r matches Ok(x) ==> writer_held::<W>(*d, q as int, hints@, said_by(x)),
        r matches Ok(None) ==> no_mid_prompt_state(*w),
        r matches Ok(Some(x)) ==> x.writer.right() && laws_promised(x.writer.says(), x.laws@)
            && x.writer.says().plan.len == w.block_len,
{
    if !writes_mid_prompt_state(w) {
        proof {
            reveal(writer_held);
        }
        return Ok(None);
    }
    // The rule's statement about positions is for the plan's side (`BlockBuilder::open`): a writer
    // reads only the stores of states.

    let asks = read_plan_asks(w, t, names.0, names.1, u, &[]);
    let events = events_with_launches(d, q);
    let Some(p) = numbers_of(w, asks.ways.as_slice(), u.list, events.as_slice())? else {
        return Err(
            of_plan(
                "the rows of a plan leave states on the way, and the numbers of that store are too large, or it has no table of where the rows start",
            ),
        );
    };
    let found = find_writer::<W>(d, q, &p, hints)?;
    let ghost own = found;
    let Some(x) = PluginTableWriter::of(found, &asks.ways[0].of, &p) else {
        return Err(of_plan("a plan that keeps states at the ends of pages has pages of no step"));
    };
    proof {
        let s = x.writer.says();
        reveal(said_of);
        lemma_held_by(own, s, *d, q as int, hints@);
    }
    Ok(Some(x))
}

} // verus!
