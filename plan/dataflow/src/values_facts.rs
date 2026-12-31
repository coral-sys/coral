//! Rule::ReachingDefs, value half: the integer facts a piece carries (`reach_values::facts_quiet`).
//!
//! A piece may carry integer facts from where they hold to its reader (for example the upload's
//! facts about the row counts a paged window reads). Each names its source: an entry fact of the
//! plan, or a fact the last event of an earlier unit leaves behind (`int_quiet_from`). No event
//! between the source and the reader may write a word the fact reads, at any time
//! (`write_spares::event_spares_always`, the core's `writes_disjoint_from_fact`); so the fact holds
//! at the reader wherever it held at its source.
//!
//! Only `AllHold` facts are carried; any other kind is refused by name.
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
    reason = "Verus has no specification for Option::map with a closure"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use crate::fact_spans::*;
use crate::reach_values::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use crate::values_given::copy_all_hold;
use coral_plan_analysis::read_places::*;
use coral_plan_analysis::shared_answers::SharedAnswers;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::{assert_fits, guards_fit};
use coral_plan_analysis::write_spares::*;
#[cfg(verus_keep_ghost)]
use crate::words_live::{all_live, facts_of, lemma_all_live_push};
use crate::values_src::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- Causes
/// A carried fact names an entry past the plan's, a unit at or after the reader, an event that is
/// not the unit's last, or a fact past its event's list (values: the piece, the fact).
pub const CAUSE_FACT_NO_SOURCE: &'static str =
    "a carried fact names no entry fact or earlier unit's last-event fact";

/// A carried fact's source unit is past the bound this check counts to, 2^30 (values: the piece,
/// the fact).
pub const CAUSE_FACT_FAR_SOURCE: &'static str = "a carried fact's source unit is past 2^30";

/// A carried fact is not an `AllHold` (values: the piece, the fact).
pub const UNSUPPORTED_FACT_KIND: &'static str = "a carried fact that is not an AllHold";

/// A carried fact's words leave their buffers (values: the piece, the fact).
pub const CAUSE_FACT_OUTSIDE: &'static str = "a carried fact reads words outside their buffers";

/// A unit between a carried fact's source and the reader may write a word the fact reads (values:
/// the piece, the fact, the unit, its event).
pub const CAUSE_FACT_WRITER: &'static str =
    "a unit between a carried fact's source and the reader writes a word the fact reads";

// ---------------------------------------------------------------- Statements
/// No write view of event `e` writes a word that integer fact `x` reads.
// verus-lint: allow(no-new-open-spec): the one question, of a fact
pub open spec fn event_fact_disjoint(f: FrameData, e: EventData, x: AssertData) -> bool {
    event_spares_always(f, e, x.den())
}

/// The integer fact `g` that a piece of plan `q` may carry whose first unit after its source is
/// `r`: an entry fact at 0, else one that the last event of unit `r - 1` leaves behind.
pub closed spec fn fact_at(d: DeploymentData, q: int, r: int, g: int) -> Option<AssertData> {
    let facts = if r == 0 {
        d.plans@[q].entry@
    } else if 0 < r <= d.plans@[q].units@.len() && unit_contract(d, q, r - 1).events@.len() > 0 {
        unit_contract(d, q, r - 1).events@.last().int_post@
    } else {
        Seq::empty()
    };
    if 0 <= g < facts.len() {
        Some(facts[g])
    } else {
        None
    }
}

/// The number of the fact that a source names, in its row of `fact_at`.
pub closed spec fn index_of(src: SrcData) -> u64 {
    match src {
        SrcData::Entry(x) => x,
        SrcData::Post { index, .. } => index,
        SrcData::Args => 0,
    }
}

/// `index_of`.
pub fn fact_index(src: &SrcData) -> (g: u64)
    ensures
        g == index_of(*src),
{
    match src {
        SrcData::Entry(x) => *x,
        SrcData::Post { index, .. } => *index,
        SrcData::Args => 0,
    }
}

/// No event of units `lo..c` of plan `q` writes a word integer fact `x` reads.
#[verifier::opaque]
pub open spec fn units_fact_disjoint(
    d: DeploymentData,
    q: int,
    lo: int,
    c: int,
    x: AssertData,
) -> bool {
    forall|u3: int, j3: int|
        lo <= u3 < c && 0 <= j3 < unit_contract(d, q, u3).events@.len()
            ==> #[trigger] event_fact_disjoint(
            d.plans@[q].frame,
            unit_contract(d, q, u3).events@[j3],
            x,
        )
}

/// Where all units of a span are disjoint from the fact, its first ones are.
pub proof fn lemma_fact_disjoint_part(
    d: DeploymentData,
    q: int,
    lo: int,
    c: int,
    hi: int,
    x: AssertData,
)
    requires
        units_fact_disjoint(d, q, lo, hi, x),
        c <= hi,
    ensures
        units_fact_disjoint(d, q, lo, c, x),
{
    reveal(units_fact_disjoint);
}

/// Two such spans, one behind the other, are one.
pub proof fn lemma_fact_disjoint_join(
    d: DeploymentData,
    q: int,
    lo: int,
    mid: int,
    hi: int,
    x: AssertData,
)
    requires
        units_fact_disjoint(d, q, lo, mid, x),
        units_fact_disjoint(d, q, mid, hi, x),
    ensures
        units_fact_disjoint(d, q, lo, hi, x),
{
    reveal(units_fact_disjoint);
}

/// A span of no unit is one.
pub proof fn lemma_no_units_disjoint(d: DeploymentData, q: int, lo: int, x: AssertData)
    ensures
        units_fact_disjoint(d, q, lo, lo, x),
{
    reveal(units_fact_disjoint);
}

// ---------------------------------------------------------------- From the condition to
// writes_miss
/// Units disjoint from the fact give `int_quiet` at every argument the frame admits.
pub proof fn lemma_units_fact_disjoint(d: DeploymentData, q: nat, lo: int, c: int, x: AssertData)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= lo,
        c <= d.plans@[q as int].units@.len(),
        units_fact_disjoint(d, q as int, lo, c, x),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> int_quiet(d.den(), q, args, lo, c, x.den()),
{
    reveal(units_fact_disjoint);
    reveal(int_quiet);
    reveal(ContractData::den);
    let dd = d.den();
    lemma_plan_den(d, q);
    assert forall|args: Args| #[trigger] args_ok(dd, q, args) implies int_quiet(
        dd,
        q,
        args,
        lo,
        c,
        x.den(),
    ) by {
        assert forall|u3: int, j3: int|
            lo <= u3 < c && 0 <= j3 < contract_of(
                dd,
                q,
                u3,
            ).events.len() implies #[trigger] writes_disjoint_from_fact(
            contract_of(dd, q, u3).events[j3],
            args,
            x.den(),
        ) by {
            lemma_unit_den(d, q, u3);
            let k = unit_contract(d, q as int, u3);
            assert(contract_of(dd, q, u3).events[j3] == k.events@[j3].den());
            assert(event_fact_disjoint(d.plans@[q as int].frame, k.events@[j3], x));
            lemma_event_spares_always(
                (dd, q, args, d.plans@[q as int].frame),
                k.events@[j3],
                x.den(),
            );
        }
    }
}

// ---------------------------------------------------------------- The check
/// The words of every guard stay in their buffers over the box, computed.
fn check_guards_fit(
    f: &FrameData,
    guards: &Vec<AffineData>,
    bounds: &Vec<LinearData>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> forall|g: int|
            0 <= g < guards@.len() ==> words_fit(*f, #[trigger] guards@[g], linears_den(bounds@)),
{
    let mut g: usize = 0;
    while g < guards.len()
        invariant
            g <= guards@.len(),
            forall|g2: int|
                0 <= g2 < g ==> words_fit(*f, #[trigger] guards@[g2], linears_den(bounds@)),
        decreases guards@.len() - g,
    {
        if !check_words_fit(f, &guards[g], bounds, steps) {
            return false;
        }
        g += 1;
    }
    true
}

/// `assert_fits`, computed; refuses any fact that is not an `AllHold`.
pub fn fact_fits_x(f: &FrameData, x: &AssertData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> assert_fits(*f, *x),
{
    proof {
        reveal(assert_fits);
        reveal(guards_fit);
    }
    match x {
        AssertData::AllHold { rank, bounds, guards, conclusion } => *rank == bounds.len() as u64
            && check_guards_fit(f, guards, bounds, steps) && check_words_fit(
            f,
            conclusion,
            bounds,
            steps,
        ),
        _ => false,
    }
}

// ---------------------------------------------------------------- The facts of one piece
/// Fact `f` is what carried-fact source `s` names, for a read before unit `c`, and `lo` is the
/// first unit after the source (the core's `int_quiet_from` without its quiet half).
#[verifier::opaque]
pub open spec fn fact_src_at(
    dd: Deployment,
    q: nat,
    c: int,
    f: MemAssert,
    s: IntFactSource,
    lo: int,
) -> bool {
    &&& !(f is Stores)
    &&& match s {
        IntFactSource::Entry(x) => x < dd.plans[q as int].entry.len()
            && dd.plans[q as int].entry[x as int] == f && lo == 0,
        IntFactSource::Post(u2, j2, g) => (u2 as int) < c && (j2 as int) + 1 == contract_of(
            dd,
            q,
            u2 as int,
        ).events.len() && g < contract_of(dd, q, u2 as int).events[j2 as int].int_post.len()
            && contract_of(dd, q, u2 as int).events[j2 as int].int_post[g as int] == f && lo
            == u2 as int + 1,
        IntFactSource::Args => false,
    }
}

/// One carried fact, checked: its source and quiet span give `int_quiet_from` at every argument,
/// and it is live at `c`.
proof fn lemma_fact_step(
    d: DeploymentData,
    q: nat,
    c: int,
    x: AssertData,
    s: IntFactSource,
    lo: int,
)
    requires
        q < d.plans@.len(),
        contracts_named(d, q as int),
        0 <= lo,
        c <= d.plans@[q as int].units@.len(),
        fact_src_at(d.den(), q, c, x.den(), s, lo),
        units_fact_disjoint(d, q as int, lo, c, x),
    ensures
        forall|args: Args| #[trigger]
            args_ok(d.den(), q, args) ==> int_quiet_from(d.den(), q, args, s, c, x.den()),
        fact_live_at(s, c),
{
    reveal(fact_src_at);
    reveal(fact_live_at);
    lemma_units_fact_disjoint(d, q, lo, c, x);
    assert forall|args: Args| #[trigger] args_ok(d.den(), q, args) implies int_quiet_from(
        d.den(),
        q,
        args,
        s,
        c,
        x.den(),
    ) by {
        lemma_quiet_from(d.den(), q, args, c, x.den(), s, lo);
    }
}

/// The source and a quiet span give the core's `int_quiet_from`.
proof fn lemma_quiet_from(
    dd: Deployment,
    q: nat,
    args: Args,
    c: int,
    f: MemAssert,
    s: IntFactSource,
    lo: int,
)
    requires
        fact_src_at(dd, q, c, f, s, lo),
        int_quiet(dd, q, args, lo, c, f),
    ensures
        int_quiet_from(dd, q, args, s, c, f),
{
    reveal(fact_src_at);
    reveal(int_quiet_from);
}

/// The fact a carried-fact source names, the first unit after it, and (ghost) the core's source.
pub fn fact_source<'a>(d: &'a DeploymentData, q: usize, c: usize, src: &SrcData) -> (r: Option<
    (&'a AssertData, usize, Ghost<IntFactSource>),
>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((x, lo, s)) ==> lo <= c && fact_src_at(
            d.den(),
            q as nat,
            c as int,
            x.den(),
            s@,
            lo as int,
        ) && fact_at(*d, q as int, lo as int, index_of(*src) as int) == Some(*x),
{
    proof {
        lemma_plan_den(*d, q as nat);
        reveal(fact_src_at);
        reveal(AssertData::den);
    }
    match src {
        SrcData::Entry(x) => {
            let p = &d.plans[q];
            if *x >= p.entry.len() as u64 {
                return None;
            }
            let a = &p.entry[*x as usize];
            if let AssertData::Stores { .. } = a {
                return None;
            }
            proof {
                assert(d.den().plans[q as int].entry[*x as int] == a.den());
            }
            Some((a, 0, Ghost(IntFactSource::Entry(*x as nat))))
        },
        SrcData::Post { unit, event, index } => {
            if *unit >= c as u64 {
                return None;
            }
            let u2 = *unit as usize;
            let k = contract_at(d, q, u2);
            let ne = k.events.len();
            if ne == 0 || *event != (ne - 1) as u64 {
                return None;
            }
            let e = &k.events[ne - 1];
            if *index >= e.int_post.len() as u64 {
                return None;
            }
            let a = &e.int_post[*index as usize];
            if let AssertData::Stores { .. } = a {
                return None;
            }
            proof {
                lemma_unit_den(*d, q as nat, u2 as int);
                reveal(ContractData::den);
                reveal(EventData::den);
                assert(contract_of(d.den(), q as nat, u2 as int).events[(ne - 1) as int]
                    == e.den());
                assert(e.den().int_post[*index as int] == a.den());
            }
            Some((a, u2 + 1, Ghost(IntFactSource::Post(u2 as nat, (ne - 1) as nat, *index as nat))))
        },
        // A fact of the frame's parameter ranges is not a carried fact (`fact_live_at` is false for
        // it).
        SrcData::Args => None,
    }
}

/// Every event of units `span.0..span.1` of plan `q` misses integer fact `x`; else the first unit
/// and event that may write a word it reads.
pub fn check_fact_between(
    d: &DeploymentData,
    q: usize,
    span: (usize, usize),
    x: &AssertData,
    steps: &mut u64,
) -> (r: Result<(), (usize, usize)>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        span.1 <= d.plans@[q as int].units@.len(),
        assert_fits(d.plans@[q as int].frame, *x),
    ensures
        r is Ok ==> units_fact_disjoint(*d, q as int, span.0 as int, span.1 as int, *x),
        r matches Err((u, _)) ==> units_fact_disjoint(*d, q as int, span.0 as int, u as int, *x),
{
    let (lo, c) = span;
    let f = &d.plans[q].frame;
    let places = reads_of_fact(Ghost(*f), x, true);
    let answers = SharedAnswers::new();
    let mut u3 = lo;
    while u3 < c
        invariant
            (lo, c) == span,
            lo <= u3,
            c <= d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *f == d.plans@[q as int].frame,
            fixed(places_den(places@)) && reads_all(*f, places_den(places@), x.den(), Seq::empty()),
            forall|u4: int, j4: int|
                lo <= u4 < u3 && 0 <= j4 < unit_contract(*d, q as int, u4).events@.len()
                    ==> #[trigger] event_fact_disjoint(
                    d.plans@[q as int].frame,
                    unit_contract(*d, q as int, u4).events@[j4],
                    *x,
                ),
        decreases c - u3,
    {
        let k = contract_at(d, q, u3);
        proof {
            reveal(units_fact_disjoint);
            assert(units_fact_disjoint(*d, q as int, lo as int, u3 as int, *x));
        }
        count(steps, k.events.len() as u64);
        let mut j: usize = 0;
        while j < k.events.len()
            invariant
                lo == span.0,
                units_fact_disjoint(*d, q as int, lo as int, u3 as int, *x),
                j <= k.events@.len(),
                *k == unit_contract(*d, q as int, u3 as int),
                *f == d.plans@[q as int].frame,
                fixed(places_den(places@)) && reads_all(
                    *f,
                    places_den(places@),
                    x.den(),
                    Seq::empty(),
                ),
                forall|j4: int|
                    0 <= j4 < j ==> #[trigger] event_fact_disjoint(*f, k.events@[j4], *x),
            decreases k.events@.len() - j,
        {
            if !check_event_spares_always(
                f,
                &k.events[j],
                Ghost(x.den()),
                &places,
                &answers,
                steps,
            ) {
                return Err((u3, j));
            }
            j += 1;
        }
        u3 += 1;
    }
    proof {
        reveal(units_fact_disjoint);
    }
    Ok(())
}

/// The refusal of a carried fact (values: the piece, the fact, then any more).
fn refuse_fact(q: usize, at: (Option<usize>, usize), cause: &'static str, values: Vec<i64>) -> (r:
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

/// The carried facts, checked: the core's facts with their sources (ghost), the plan data of each,
/// and each fact's source unit (-1 for an entry fact; the fact is live at every later unit).
pub type CarriedFacts = (Ghost<Seq<(MemAssert, IntFactSource)>>, Vec<AssertData>, Vec<i64>);

/// The unit before `lo`, the first unit a fact is live at: -1 for an entry fact. A plan has no 2^30
/// units; the bound keeps the number an exact `i64`. `at` is the plan and the read, `f` the piece
/// and the fact, for the refusal.
pub fn source_before(at: (usize, (Option<usize>, usize)), f: (usize, usize), lo: usize) -> (r:
    Result<i64, Refusal>)
    ensures
        r matches Ok(u) ==> u == lo - 1,
{
    if lo > 0x4000_0000 {
        return Err(refuse_fact(at.0, at.1, CAUSE_FACT_FAR_SOURCE, vec![f.0 as i64, f.1 as i64]));
    }
    Ok(lo as i64 - 1)
}

/// **The facts piece `ix` carries** to a read before unit `c` of plan `q`: each names its source,
/// fits its buffers, and no unit between writes a word it reads (by the plan's `spans`, else unit
/// by unit). Gives the core's `facts_quiet` at every argument the frame admits.
pub fn check_facts(
    d: &DeploymentData,
    q: usize,
    c: usize,
    facts: &Vec<SrcData>,
    spans: &FactSpans,
    at: (Option<usize>, usize, usize),
    steps: &mut u64,
) -> (r: Result<CarriedFacts, Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        spans_ok(*d, q as int, *spans),
        c <= d.plans@[q as int].units@.len(),
    ensures
        r matches Ok((fs, xs, lf)) ==> {
            &&& forall|args: Args| #[trigger]
                args_ok(d.den(), q as nat, args) ==> facts_quiet(
                    d.den(),
                    q as nat,
                    args,
                    c as int,
                    fs@,
                )
            &&& asserts_den(xs@) == facts_of(fs@)
            &&& all_live(fs@, c as int)
            &&& lf@.len() == fs@.len()
            &&& forall|k: int, u: int|
                0 <= k < fs@.len() && lf@[k] < u ==> #[trigger] fact_live_at(fs@[k].1, u)
        },
{
    let ghost dd = d.den();
    let ghost mut fs: Seq<(MemAssert, IntFactSource)> = Seq::empty();
    let mut xs: Vec<AssertData> = Vec::new();
    proof {
        reveal(all_live);
    }
    let mut lf: Vec<i64> = Vec::new();
    let (read, ix) = ((at.0, at.1), at.2);
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts@.len(),
            dd == d.den(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            spans_ok(*d, q as int, *spans),
            c <= d.plans@[q as int].units@.len(),
            fs.len() == i,
            xs@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] xs@[k]).den() == fs[k].0,
            all_live(fs, c as int),
            lf@.len() == i,
            forall|k: int, u: int| 0 <= k < i && lf@[k] < u ==> #[trigger] fact_live_at(fs[k].1, u),
            forall|args: Args, k: int|
                #![trigger args_ok(dd, q as nat, args), fs[k]]
                args_ok(dd, q as nat, args) && 0 <= k < i ==> int_quiet_from(
                    dd,
                    q as nat,
                    args,
                    fs[k].1,
                    c as int,
                    fs[k].0,
                ),
        decreases facts@.len() - i,
    {
        let (x, lo, s) = match fact_source(d, q, c, &facts[i]) {
            Some(t) => t,
            None => return Err(
                refuse_fact(q, read, CAUSE_FACT_NO_SOURCE, vec![ix as i64, i as i64]),
            ),
        };
        let copied = match copy_all_hold(x) {
            Some(y) => y,
            None => return Err(Refusal::Unsupported(UNSUPPORTED_FACT_KIND)),
        };
        if !fact_fits_x(&d.plans[q].frame, x, steps) {
            return Err(refuse_fact(q, read, CAUSE_FACT_OUTSIDE, vec![ix as i64, i as i64]));
        }
        if !shown(d, q, spans, (lo, c), fact_index(&facts[i]), x, steps) {
            match check_fact_between(d, q, (lo, c), x, steps) {
                Ok(()) => {},
                Err((u3, j3)) => return Err(
                    refuse_fact(
                        q,
                        read,
                        CAUSE_FACT_WRITER,
                        vec![ix as i64, i as i64, u3 as i64, j3 as i64],
                    ),
                ),
            }
        }
        let from = source_before((q, read), (ix, i), lo)?;
        xs.push(copied);
        proof {
            reveal(fact_src_at);
            reveal(fact_live_at);
        }
        let ghost (fs0, lf0) = (fs, lf@);
        lf.push(from);
        proof {
            lemma_fact_step(*d, q as nat, c as int, *x, s@, lo as int);
            lemma_all_live_push(fs, (x.den(), s@), c as int);
            fs = fs.push((x.den(), s@));
            assert forall|k: int, u: int|
                0 <= k < fs.len() && lf@[k] < u implies #[trigger] fact_live_at(fs[k].1, u) by {
                if k == fs.len() - 1 {
                    reveal(fact_src_at);
                    reveal(fact_live_at);
                } else {
                    assert(fs[k] == fs0[k] && lf@[k] == lf0[k]);
                    assert(fact_live_at(fs0[k].1, u));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(facts_quiet);
        assert(asserts_den(xs@) =~= facts_of(fs));
    }
    Ok((Ghost(fs), xs, lf))
}

/// The source, its carried facts and a quiet span give the core's `src_carry` with those facts.
pub proof fn lemma_carry_facts(
    dd: Deployment,
    q: nat,
    args: Args,
    c: int,
    b: MemAssert,
    s: ValSrc,
    F: Seq<(MemAssert, IntFactSource)>,
)
    requires
        val_src_ok(dd, q, c, b, s),
        facts_quiet(dd, q, args, c, F),
        vals_quiet(dd, q, args, src_lo(s), c, b),
    ensures
        src_carry(dd, q, args, c, b, s, F),
{
    reveal(src_carry);
    reveal(vals_quiet);
    reveal(vals_quiet_given);
    assert forall|u3: int, j3: int|
        src_lo(s) <= u3 < c && 0 <= j3 < contract_of(
            dd,
            q,
            u3,
        ).events.len() implies #[trigger] writes_miss_live(
        contract_of(dd, q, u3).events[j3],
        args,
        b,
        F,
        u3,
    ) by {
        reveal(writes_miss_live);
        reveal(writes_miss_at);
        assert(writes_miss_at(contract_of(dd, q, u3).events[j3], args, b));
    }
}

} // verus!
