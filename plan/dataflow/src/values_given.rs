//! Rule::ReachingDefs, value half: the units between a read's source and its reader store nothing
//! that the read takes (`units_spare`), where each event's own start facts and the facts that the
//! reader carries hold.
//!
//! A carried fact counts at a unit once its source has run (`live`): a later one says nothing of
//! the memory in which an earlier event starts. A source whose cells load a word (the paged pool's
//! entry fact) needs such facts twice: to stay in its buffers, and to keep its pages apart from the
//! rows that this step writes. A source that loads none needs none, and its list of facts is empty.
//! What the check gives is the core's `vals_quiet_given`, or `units_disjoint`.
#![allow(
    clippy::match_like_matches_macro,
    reason = "the explicit match is what the proof reads"
)]
use crate::reach_values::*;
use crate::values_disjoint::*;
use coral_plan_analysis::copies::{copy_affine, copy_affines, copy_linears};
use crate::values_src::*;
use coral_graph_ir::steps::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::overlap::listed;
use coral_plan_analysis::overlap::refs_of;
use coral_plan_analysis::read_places::*;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_analysis::write_spares::*;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The condition
/// Each of `xs` is one of the carried facts `fs`, and its source ran before unit `u`.
#[verifier::opaque]
pub open spec fn live(xs: Seq<AssertData>, fs: Seq<(MemAssert, IntFactSource)>, u: int) -> bool {
    forall|i: int|
        0 <= i < xs.len() ==> !((#[trigger] xs[i]).den() is Stores) && exists|k: int|
            0 <= k < fs.len() && (#[trigger] fs[k]).0 == xs[i].den() && fact_live_at(fs[k].1, u)
}

/// Event `e` of unit `u` writes no byte of the places `rs`, where its own start facts and some of
/// the carried facts live there hold.
#[verifier::opaque]
pub open spec fn event_spares_given(
    f: FrameData,
    e: EventData,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
    u: int,
) -> bool {
    exists|more: Seq<AssertData>| #[trigger]
        live(more, fs, u) && event_spares_places(f, e, e.int_pre@ + more, rs)
}

/// So does every event of unit `u` of plan `q`.
#[verifier::opaque]
pub open spec fn unit_spares(
    d: DeploymentData,
    q: int,
    u: int,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    forall|j: int|
        0 <= j < unit_contract(d, q, u).events@.len() ==> event_spares_given(
            d.plans@[q].frame,
            #[trigger] unit_contract(d, q, u).events@[j],
            rs,
            fs,
            u,
        )
}

/// So does every unit of `span`.
#[verifier::opaque]
pub open spec fn units_spare(
    d: DeploymentData,
    q: int,
    span: (int, int),
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
) -> bool {
    forall|u: int| span.0 <= u < span.1 ==> #[trigger] unit_spares(d, q, u, rs, fs)
}

/// An event on other tiles needs no carried fact.
pub proof fn lemma_other_tiles_given(
    f: FrameData,
    e: EventData,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
    u: int,
)
    requires
        event_on_other_tiles(f, e, rs),
    ensures
        event_spares_given(f, e, rs, fs, u),
{
    let more = Seq::<AssertData>::empty();
    lemma_on_other_tiles(f, e, e.int_pre@ + more, rs);
    assert(live(more, fs, u)) by {
        reveal(live);
    }
    reveal(event_spares_given);
}

// ---------------------------------------------------------------- What it gives
/// Live facts hold in a memory where the carried facts live at the unit do.
proof fn lemma_live_hold(
    xs: Seq<AssertData>,
    fs: Seq<(MemAssert, IntFactSource)>,
    u: int,
    m: Mem,
    args: Args,
)
    requires
        live(xs, fs, u),
        facts_live(fs, u, m, args),
    ensures
        ints_hold(asserts_den(xs), m, args),
{
    reveal(live);
    reveal(facts_live);
    assert forall|i: int| 0 <= i < asserts_den(xs).len() implies !(asserts_den(xs)[i] is Stores)
        && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] asserts_den(xs)[i],
        IMap::empty(),
    ) by {
        assert(asserts_den(xs)[i] == xs[i].den());
        let k = choose|k: int|
            0 <= k < fs.len() && (#[trigger] fs[k]).0 == xs[i].den() && fact_live_at(fs[k].1, u);
        assert(int_fact_holds(m, args, fs[k].0));
    }
}

/// A fact that is live at one unit is live at every later one.
proof fn lemma_live_later(xs: Seq<AssertData>, fs: Seq<(MemAssert, IntFactSource)>, lo: int, u: int)
    requires
        live(xs, fs, lo),
        lo <= u,
    ensures
        live(xs, fs, u),
{
    reveal(live);
    reveal(fact_live_at);
    assert forall|i: int| 0 <= i < xs.len() implies !((#[trigger] xs[i]).den() is Stores) && exists|
        k: int,
    |
        0 <= k < fs.len() && (#[trigger] fs[k]).0 == xs[i].den() && fact_live_at(fs[k].1, u) by {
        let k = choose|k: int|
            0 <= k < fs.len() && (#[trigger] fs[k]).0 == xs[i].den() && fact_live_at(fs[k].1, lo);
        assert(fact_live_at(fs[k].1, u));
    }
}

/// An event that spares the places writes nothing of the assertion that is read there, where its
/// start facts and the live carried facts hold: the core's `writes_miss_live`.
proof fn lemma_event_spares_given(
    at: (Deployment, nat, Args, FrameData),
    e: EventData,
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
    u: int,
    af: (MemAssert, Seq<AssertData>),
)
    requires
        args_ok(at.0, at.1, at.2) && at.0.plans[at.1 as int].frame == at.3.den(),
        event_spares_given(at.3, e, rs, fs, u),
        reads_all(at.3, rs, af.0, af.1),
        live(af.1, fs, u),
    ensures
        writes_miss_live(e.den(), at.2, af.0, fs, u),
{
    reveal(event_spares_given);
    reveal(writes_miss_live);
    let own = e.int_pre@;
    let more = choose|more: Seq<AssertData>| #[trigger]
        live(more, fs, u) && event_spares_places(at.3, e, own + more, rs);
    assert(e.den().int_pre == asserts_den(own)) by {
        reveal(EventData::den);
    }
    assert forall|m: Mem| #[trigger]
        ints_hold(e.den().int_pre, m, at.2) && facts_live(fs, u, m, at.2) implies views_write_bytes(
        m,
        at.2,
        e.den().writes,
    ).disjoint(footprint(m, at.2, af.0)) by {
        lemma_live_hold(more, fs, u, m, at.2);
        lemma_live_hold(af.1, fs, u, m, at.2);
        assert(asserts_den(own + more) =~= asserts_den(own) + asserts_den(more));
        assert(ints_hold(asserts_den(own + more), m, at.2));
        lemma_event_spares_places(at, (m, m), e, (own + more, af.1), rs, af.0);
    }
}

/// **Units that spare the places of a read leave it alone where the carried facts hold**
/// (`vals_quiet_given`); the facts `af.1` keep it in its buffers.
pub proof fn lemma_units_spare_given(
    d: DeploymentData,
    q: nat,
    span: (int, int),
    rs: Seq<ReadPlace>,
    fs: Seq<(MemAssert, IntFactSource)>,
    af: (MemAssert, Seq<AssertData>),
)
    requires
        q < d.plans@.len() && contracts_named(d, q as int),
        0 <= span.0 && span.1 <= d.plans@[q as int].units@.len(),
        units_spare(d, q as int, span, rs, fs),
        reads_all(d.plans@[q as int].frame, rs, af.0, af.1),
        live(af.1, fs, span.0),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> vals_quiet_given(
                d.den(),
                q,
                args,
                span.0,
                span.1,
                af.0,
                fs,
            ),
{
    reveal(vals_quiet_given);
    let dd = d.den();
    let f = d.plans@[q as int].frame;
    lemma_plan_den(d, q);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies vals_quiet_given(
        dd,
        q,
        args,
        span.0,
        span.1,
        af.0,
        fs,
    ) by {
        assert forall|u: int, j: int|
            span.0 <= u < span.1 && 0 <= j < contract_of(
                dd,
                q,
                u,
            ).events.len() implies #[trigger] writes_miss_live(
            contract_of(dd, q, u).events[j],
            args,
            af.0,
            fs,
            u,
        ) by {
            lemma_unit_den(d, q, u);
            reveal(ContractData::den);
            let e = unit_contract(d, q as int, u).events@[j];
            assert(contract_of(dd, q, u).events[j] == e.den());
            assert(event_spares_given(f, e, rs, fs, u)) by {
                reveal(units_spare);
                assert(unit_spares(d, q as int, u, rs, fs));
                reveal(unit_spares);
            }
            lemma_live_later(af.1, fs, span.0, u);
            lemma_event_spares_given((dd, q, args, f), e, rs, fs, u, af);
        }
    }
}

/// **Units that spare the fixed places of an assertion without any carried fact spare it at every
/// time.**
pub proof fn lemma_units_spare_always(
    d: DeploymentData,
    q: int,
    span: (int, int),
    rs: Seq<ReadPlace>,
    a: MemAssert,
)
    requires
        units_spare(d, q, span, rs, Seq::empty()),
        fixed(rs) && reads_all(d.plans@[q].frame, rs, a, Seq::empty()),
    ensures
        forall|u: int, j: int|
            span.0 <= u < span.1 && 0 <= j < unit_contract(d, q, u).events@.len()
                ==> event_spares_always(
                d.plans@[q].frame,
                #[trigger] unit_contract(d, q, u).events@[j],
                a,
            ),
{
    let f = d.plans@[q].frame;
    let none = Seq::<(MemAssert, IntFactSource)>::empty();
    assert forall|u: int, j: int|
        span.0 <= u < span.1 && 0 <= j < unit_contract(
            d,
            q,
            u,
        ).events@.len() implies event_spares_always(
        f,
        #[trigger] unit_contract(d, q, u).events@[j],
        a,
    ) by {
        let e = unit_contract(d, q, u).events@[j];
        assert(event_spares_given(f, e, rs, none, u)) by {
            reveal(units_spare);
            assert(unit_spares(d, q, u, rs, none));
            reveal(unit_spares);
        }
        reveal(event_spares_given);
        let more = choose|more: Seq<AssertData>| #[trigger]
            live(more, none, u) && event_spares_places(f, e, e.int_pre@ + more, rs);
        assert(more.len() == 0) by {
            reveal(live);
            if more.len() > 0 {
                assert(!(more[0].den() is Stores));
            }
        }
        assert(e.int_pre@ + more =~= e.int_pre@);
        reveal(event_spares_always);
    }
}

// ---------------------------------------------------------------- The check
/// The carried facts as plan data, with the unit after which each holds.
pub struct CarriedFactsData<'a> {
    /// Each fact, as plan data.
    pub facts: &'a Vec<AssertData>,
    /// Fact `k` is live at every unit after unit `live_from[k]` (its source unit; -1 for an entry
    /// fact).
    pub live_from: &'a Vec<i64>,
}

/// The carried facts `fs` (ghost) are `cf`, and fact `k` is live at every unit after
/// `cf.live_from[k]`.
#[verifier::opaque]
pub open spec fn carried_ok(cf: CarriedFactsData, fs: Seq<(MemAssert, IntFactSource)>) -> bool {
    &&& cf.facts@.len() == fs.len() && cf.live_from@.len() == fs.len()
    &&& forall|k: int| 0 <= k < fs.len() ==> (#[trigger] cf.facts@[k]).den() == fs[k].0
    &&& forall|k: int, u: int|
        0 <= k < fs.len() && cf.live_from@[k] < u ==> #[trigger] fact_live_at(fs[k].1, u)
}

/// What is read, and the facts that the reader carries.
pub struct ReadGiven<'a> {
    /// The places.
    pub places: &'a Vec<ReadRef<'a>>,
    /// The facts.
    pub facts: &'a CarriedFactsData<'a>,
    /// The overlap rule's answers so far.
    pub answers: &'a SharedAnswers,
    /// The facts with their sources, as the core has them.
    pub sources: Ghost<Seq<(MemAssert, IntFactSource)>>,
}

impl ReadGiven<'_> {
    /// The facts are the core's.
    // verus-lint: allow(no-new-open-spec): one call
    pub open spec fn ok(self) -> bool {
        carried_ok(*self.facts, self.sources@)
    }

    /// The places.
    // verus-lint: allow(no-new-open-spec): one call
    pub open spec fn rs(self) -> Seq<ReadPlace> {
        places_den(self.places@)
    }
}

/// A copy of an `AllHold` fact; none of another.
pub fn copy_all_hold(x: &AssertData) -> (r: Option<AssertData>)
    ensures
        r matches Some(y) ==> y.den() == x.den() && y.den() is AllHold,
        x.den() is AllHold ==> r is Some,
{
    proof {
        reveal(AssertData::den);
    }
    match x {
        AssertData::AllHold { rank, bounds, guards, conclusion } => Some(
            AssertData::AllHold {
                rank: *rank,
                bounds: copy_linears(bounds),
                guards: copy_affines(guards),
                conclusion: copy_affine(conclusion),
            },
        ),
        _ => None,
    }
}

/// Copies of the carried `AllHold` facts that are live at unit `lo`: what a check that a view stays
/// in its buffers takes.
pub fn facts_from(
    cf: &CarriedFactsData,
    fs: Ghost<Seq<(MemAssert, IntFactSource)>>,
    lo: usize,
) -> (r: Vec<AssertData>)
    requires
        carried_ok(*cf, fs@),
    ensures
        live(r@, fs@, lo as int),
{
    proof {
        reveal(live);
        reveal(carried_ok);
    }
    let mut r: Vec<AssertData> = Vec::new();
    let mut k: usize = 0;
    while k < cf.facts.len()
        invariant
            carried_ok(*cf, fs@),
            cf.live_from@.len() == cf.facts@.len() && cf.facts@.len() == fs@.len(),
            live(r@, fs@, lo as int),
        decreases cf.facts@.len() - k,
    {
        if (cf.live_from[k] as i128) < (lo as i128) {
            if let Some(x) = copy_all_hold(&cf.facts[k]) {
                proof {
                    lemma_live_push(*cf, fs@, lo as int, k as int, r@, x);
                }
                r.push(x);
            }
        }
        k += 1;
    }
    r
}

/// One more live fact.
proof fn lemma_live_push(
    cf: CarriedFactsData,
    fs: Seq<(MemAssert, IntFactSource)>,
    u: int,
    k: int,
    xs: Seq<AssertData>,
    x: AssertData,
)
    requires
        carried_ok(cf, fs),
        0 <= k < fs.len(),
        cf.live_from@[k] < u,
        live(xs, fs, u),
        x.den() == cf.facts@[k].den() && !(x.den() is Stores),
    ensures
        live(xs.push(x), fs, u),
{
    reveal(live);
    reveal(carried_ok);
    assert(fs[k].0 == x.den() && fact_live_at(fs[k].1, u));
    let ys = xs.push(x);
    assert forall|i: int| 0 <= i < ys.len() implies !((#[trigger] ys[i]).den() is Stores) && exists|
        k: int,
    |
        0 <= k < fs.len() && (#[trigger] fs[k]).0 == ys[i].den() && fact_live_at(fs[k].1, u) by {
        if i < xs.len() {
            assert(ys[i] == xs[i]);
        }
    }
}

/// The facts that hold when event `e` of unit `u` starts: its own, and the carried ones that are
/// live there.
fn facts_at_start<'a>(
    e: &'a EventData,
    cf: &CarriedFactsData<'a>,
    fs: Ghost<Seq<(MemAssert, IntFactSource)>>,
    u: usize,
) -> (r: (Vec<&'a AssertData>, Ghost<Seq<AssertData>>))
    requires
        carried_ok(*cf, fs@),
    ensures
        listed(r.0@) == e.int_pre@ + r.1@,
        live(r.1@, fs@, u as int),
{
    let mut r = refs_of(&e.int_pre);
    let ghost mut more: Seq<AssertData> = seq![];
    let facts = cf.facts;
    proof {
        reveal(live);
        reveal(carried_ok);
        assert(e.int_pre@ + more =~= e.int_pre@);
    }
    let mut k: usize = 0;
    while k < facts.len()
        invariant
            carried_ok(*cf, fs@),
            facts == cf.facts,
            cf.live_from@.len() == cf.facts@.len() && cf.facts@.len() == fs@.len(),
            listed(r@) == e.int_pre@ + more,
            live(more, fs@, u as int),
        decreases facts@.len() - k,
    {
        let x = &facts[k];
        let is_int = match x {
            AssertData::Stores { .. } => false,
            _ => true,
        };
        if is_int && (cf.live_from[k] as i128) < (u as i128) {
            proof {
                assert(!(x.den() is Stores)) by {
                    reveal(AssertData::den);
                }
                lemma_live_push(*cf, fs@, u as int, k as int, more, *x);
                assert(listed(r@.push(x)) =~= listed(r@).push(*x));
                assert((e.int_pre@ + more).push(*x) =~= e.int_pre@ + more.push(*x));
                more = more.push(*x);
            }
            r.push(x);
        }
        k += 1;
    }
    (r, Ghost(more))
}

/// Each write of every event of contract `k` stays in its buffers where the event's start facts
/// hold.
#[verifier::opaque]
pub open spec fn unit_stays(f: FrameData, k: ContractData) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> writes_stay(f, #[trigger] k.events@[j])
}

/// **`event_spares_given`, soundly**, of event `e` of unit `u`. `stay` says that `writes_stay` is
/// shown already.
pub fn check_event_spares_given(
    f: &FrameData,
    e: &EventData,
    stay: bool,
    rd: &ReadGiven<'_>,
    u: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.ok(),
        stay ==> writes_stay(*f, *e),
    ensures
        r ==> event_spares_given(*f, *e, rd.rs(), rd.sources@, u as int),
{
    if check_event_on_other_tiles(f, e, stay, rd.places, steps) {
        proof {
            lemma_other_tiles_given(*f, *e, rd.rs(), rd.sources@, u as int);
        }
        return true;
    }
    let (pre, more) = facts_at_start(e, rd.facts, Ghost(rd.sources@), u);
    let ok = check_event_spares_places(f, e, stay, &pre, rd.places, rd.answers, steps);
    proof {
        reveal(event_spares_given);
        assert(ok ==> live(more@, rd.sources@, u as int) && event_spares_places(
            *f,
            *e,
            e.int_pre@ + more@,
            rd.rs(),
        ));
    }
    ok
}

/// **`unit_spares`, soundly**, or the refusal that names the writer. `stay` says that `unit_stays`
/// is shown already.
pub fn check_unit_spares_read(
    d: &DeploymentData,
    q: usize,
    u: usize,
    stay: bool,
    rd: &ReadGiven<'_>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        u < d.plans@[q as int].units@.len(),
        rd.ok(),
        stay ==> unit_stays(d.plans@[q as int].frame, unit_contract(*d, q as int, u as int)),
    ensures
        r is Ok ==> unit_spares(*d, q as int, u as int, rd.rs(), rd.sources@),
{
    let f = &d.plans[q].frame;
    let k = contract_at(d, q, u);
    count(steps, add_steps(k.events.len() as u64, 1));
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            *k == unit_contract(*d, q as int, u as int),
            *f == d.plans@[q as int].frame,
            rd.ok(),
            stay ==> unit_stays(*f, *k),
            forall|i: int|
                0 <= i < j ==> event_spares_given(
                    *f,
                    #[trigger] k.events@[i],
                    rd.rs(),
                    rd.sources@,
                    u as int,
                ),
        decreases k.events@.len() - j,
    {
        proof {
            reveal(unit_stays);
        }
        if !check_event_spares_given(f, &k.events[j], stay, rd, u, steps) {
            return Err(
                if rd.answers.given_up() {
                    refuse_between_given_up(q, at, u, j)
                } else {
                    refuse_between(q, at, u, j)
                },
            );
        }
        j += 1;
    }
    proof {
        reveal(unit_spares);
    }
    Ok(())
}

/// **`units_spare`, soundly, by asking every unit of the span.**
pub fn check_every_unit(
    d: &DeploymentData,
    q: usize,
    span: (usize, usize),
    rd: &ReadGiven<'_>,
    at: (Option<usize>, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
        span.1 <= d.plans@[q as int].units@.len(),
        rd.ok(),
    ensures
        r is Ok ==> units_spare(*d, q as int, (span.0 as int, span.1 as int), rd.rs(), rd.sources@),
{
    let mut u = span.0;
    while u < span.1
        invariant
            span.0 <= u,
            q < d.plans@.len() && contracts_named(*d, q as int),
            span.1 <= d.plans@[q as int].units@.len(),
            rd.ok(),
            forall|w: int|
                span.0 <= w < u ==> #[trigger] unit_spares(*d, q as int, w, rd.rs(), rd.sources@),
        decreases span.1 - u,
    {
        check_unit_spares_read(d, q, u, false, rd, at, steps)?;
        u += 1;
    }
    proof {
        reveal(units_spare);
    }
    Ok(())
}

} // verus!
