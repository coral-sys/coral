//! **Each count reaches the host** (`count_reaches_host`). A copy behind the comparing unit brings
//! a block with the count's word to the host, and states that this one word arrives, as it may
//! where a fact before it says that the word is there (`coral_plan_devices::copy::arrives`).
//! Nothing writes the count's word after the event that counts, up to and with that copy. Two
//! things are not asked here: that the same copy brings the step's words, and that no word goes out
//! before its counts are seen to be 0, which is the session's to prove.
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
use crate::lists_compared::{missed_behind, check_zero_term, refuse, word_eq, ListCount, UNLISTED};
use crate::values_disjoint::name_fits_x;
use crate::values_src::{check_between, contract_at};
#[cfg(verus_keep_ghost)]
use crate::{
    values_disjoint::event_misses,
    values_src::{contracts_named, unit_contract, units_disjoint},
    zero_means_same::{
        four_times, int_holds, lemma_difference, lemma_fact_at, lemma_int_holds, zero_linear,
        word_is_cell,
    },
};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{inside::view_fits, read_places::name_fits};
use coral_plan_analysis::inside::check_view_fits;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The counts come home
/// Refused: no copy behind the comparing unit says that the count's word arrives at the host, or
/// the count is no signed 32-bit word at a fixed place.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const STAYS: &'static str =
    "the count of a comparison does not come home with the step's words";

/// Refused: a write may meet the count's word after its event, up to and with the copy.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const COUNT_WRITTEN_AGAIN: &'static str =
    "the count of a comparison is written again before it is copied";

/// `a` says: word `x`, at a fixed place, is at least word `y`.
// verus-lint: allow(no-new-open-spec): the one form of the fact, compared field by field
pub open spec fn pair_at_least(a: MemAssert, x: Word, y: Word) -> bool {
    a == MemAssert::AllHold {
        rank: 0,
        bounds: seq![],
        guards: seq![],
        conclusion: Affine { linear: zero_linear(), words: seq![(1int, x), (-1int, y)] },
    }
}

/// Signed 32-bit word `at` of buffer `b`.
// verus-lint: allow(no-new-open-spec): a constant, named
pub open spec fn word_on(b: BufferId, at: int) -> Word {
    Word {
        buffer: b,
        index: Linear { constant: at, terms: seq![], stride_terms: seq![] },
        kind: WordKind::I32,
    }
}

/// Where the facts `fs` hold, word `x` is there and is word `y`.
#[verifier::opaque]
pub open spec fn word_arrives(args: Args, fs: Seq<MemAssert>, x: Word, y: Word) -> bool {
    forall|m: Mem| #[trigger]
        ints_hold(fs, m, args) ==> word_value(m, args, seq![], x) is Some && word_value(
            m,
            args,
            seq![],
            x,
        ) == word_value(m, args, seq![], y)
}

/// One of the two facts: both words are there, and the first is at least the second.
proof fn lemma_one_way(m: Mem, args: Args, a: MemAssert, x: Word, y: Word)
    requires
        pair_at_least(a, x, y),
        int_holds(m, args, a),
    ensures
        word_value(m, args, seq![], x) matches Some(there) && word_value(
            m,
            args,
            seq![],
            y,
        ) matches Some(here) && there >= here,
{
    let p = Seq::<int>::empty();
    assert(in_box(args, p, 0, a->AllHold_bounds));
    assert(guards_hold(m, args, p, a->AllHold_guards));
    lemma_fact_at(m, args, a, p);
    lemma_difference(m, args, p, a->AllHold_conclusion, x, y);
}

/// Two facts, one each way, say that a word arrives.
pub proof fn lemma_word_arrives(args: Args, fs: Seq<MemAssert>, at: (int, int), x: Word, y: Word)
    requires
        0 <= at.0 < fs.len(),
        0 <= at.1 < fs.len(),
        pair_at_least(fs[at.0], x, y),
        pair_at_least(fs[at.1], y, x),
    ensures
        word_arrives(args, fs, x, y),
{
    reveal(word_arrives);
    assert forall|m: Mem| #[trigger] ints_hold(fs, m, args) implies word_value(
        m,
        args,
        seq![],
        x,
    ) is Some && word_value(m, args, seq![], x) == word_value(m, args, seq![], y) by {
        lemma_int_holds(m, args, fs, at.0);
        lemma_int_holds(m, args, fs, at.1);
        lemma_one_way(m, args, fs[at.0], x, y);
        lemma_one_way(m, args, fs[at.1], y, x);
    }
}

/// Where a count is seen: unit `copy` brings it to the host's buffer `host`, as word `at` there,
/// which it is in its own buffer too.
#[derive(Clone)]
pub struct SeenAt {
    /// The unit that copies.
    pub copy: u64,
    /// The host's buffer.
    pub host: u64,
    /// The count's place, in both.
    pub at: u64,
}

/// The one number of a count as a view, and a name that reads nothing: what `check_between` asks
/// of.
// verus-lint: allow(no-new-open-spec): field tests of a view and a name
pub open spec fn count_view(z: WordData, v: ViewData, t: TargetData) -> bool {
    &&& v.rank == 0 && v.bounds@.len() == 0 && v.guards@.len() == 0 && v.cells@.len() == 1
        && word_is_cell(z.den(), v.cells@[0].den())
    &&& t.group.words@.len() == 0 && t.index.words@.len() == 0 && t.element.words@.len() == 0
}

/// **Count `x` reaches the host as `s` says**: behind the comparing unit a copy says that the
/// count's word arrives at the host, at its own place, and nothing writes the count's word behind
/// its event up to and with that copy: what the copy says is of the memory that it leaves.
#[verifier::opaque]
pub open spec fn count_reaches_host(d: DeploymentData, q: int, x: ListCount, s: SeenAt) -> bool {
    let (k, c) = (unit_contract(d, q, x.unit as int), unit_contract(d, q, s.copy as int));
    &&& x.unit < s.copy < d.plans@[q].units@.len() && x.event < k.events@.len()
        && x.word.kind is I32 && x.word.index.den() == Linear {
        constant: s.at as int,
        terms: seq![],
        stride_terms: seq![],
    }
    &&& c.events@.len() == 1 && forall|args: Args| #[trigger]
        word_arrives(
            args,
            asserts_den(c.events@[0].int_post@),
            word_on(BufferId(s.host as nat), s.at as int),
            x.word.den(),
        )
    &&& exists|v: ViewData, t: TargetData| #[trigger]
        count_view(x.word, v, t) && units_disjoint(d, q, x.unit + 1, s.copy + 1, v, t) && forall|
            j: int,
        |
            x.event < j < k.events@.len() ==> #[trigger] event_misses(
                d.plans@[q].frame,
                k.events@[j],
                v,
                t,
            )
}

/// The words that fact `a` compares, if it is a `pair_at_least`.
fn find_compared_words(a: &AssertData) -> (r: Option<(&WordData, &WordData)>)
    ensures
        r matches Some((x, y)) ==> pair_at_least(a.den(), x.den(), y.den()),
{
    proof {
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
    if *rank != 0 || bounds.len() != 0 || guards.len() != 0 || !check_zero_term(&end.linear)
        || end.words.len() != 2 || end.words[0].0 != 1 || end.words[1].0 != -1 {
        return None;
    }
    proof {
        assert(linears_den(bounds@) =~= seq![]);
        assert(affines_den(guards@) =~= seq![]);
        assert(end.den().words =~= seq![
            (1int, end.words@[0].1.den()),
            (-1int, end.words@[1].1.den()),
        ]);
    }
    Some((&end.words[0].1, &end.words[1].1))
}

/// The affine term that is the number `c`.
fn still(c: i64) -> (l: AffineData)
    ensures
        l.words@.len() == 0 && l.linear.constant == c && l.linear.terms@.len() == 0
            && l.linear.stride_terms@.len() == 0,
{
    AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    }
}

/// The number at constant place `at` of buffer `b`, as a view, and a name without words.
pub fn build_count_view(z: &WordData, at: i64) -> (r: Option<(ViewData, TargetData)>)
    requires
        z.kind is I32,
        z.index.constant == at,
        z.index.terms@.len() == 0,
        z.index.stride_terms@.len() == 0,
    ensures
        r matches Some((v, t)) ==> count_view(*z, v, t),
{
    let byte = match at.checked_mul(4) {
        Some(b) => b,
        None => return None,
    };
    let cells: Vec<CellData> = vec![CellData { buffer: z.buffer, offset: still(byte), width: 4 }];
    let v = ViewData {
        rank: 0,
        bounds: Vec::new(),
        guards: Vec::new(),
        cells,
        write_units: Vec::new(),
        codec: 0,
        lane: still(0).linear,
    };
    let t = TargetData {
        node: NodeIdData { base: NodeIx(0), sub: 0 },
        group: still(0),
        index: still(0),
        element: still(0),
        pin: None,
    };
    proof {
        assert(v.cells@[0].offset.linear.den() == four_times(z.index.den())) by {
            assert(v.cells@[0].offset.linear.den().terms =~= seq![]);
            assert(v.cells@[0].offset.linear.den().stride_terms =~= seq![]);
            assert(four_times(z.index.den()).terms =~= seq![]);
        }
        assert(v.cells@[0].offset.den().words =~= seq![]);
        assert(z.index.den().stride_terms =~= seq![]);
    }
    Some((v, t))
}

/// **Where count `x` of plan `q` is seen**, or why it is not. `values` of a refusal: the event that
/// counts.
pub fn check_count_reaches_host(d: &DeploymentData, q: usize, x: &ListCount, steps: &mut u64) -> (r:
    Result<SeenAt, Refusal>)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        x.unit < d.plans@[q as int].units@.len(),
    ensures
        r matches Ok(s) ==> count_reaches_host(*d, q as int, *x, s),
{
    let u = x.unit as usize;
    if x.event >= contract_at(d, q, u).events.len() as u64 {
        return Err(refuse(q, u, 0, UNLISTED, vec![]));
    }
    let j = x.event as usize;
    let z = &x.word;
    let at = z.index.constant;
    if !matches!(z.kind, WordKindData::I32) || at < 0 || z.index.terms.len() != 0
        || z.index.stride_terms.len() != 0 {
        return Err(refuse(q, u, j, STAYS, vec![]));
    }
    let (v, t) = match build_count_view(z, at) {
        Some(vt) => vt,
        None => return Err(refuse(q, u, j, STAYS, vec![])),
    };
    let f = &d.plans[q].frame;
    if !check_view_fits(f, &v, steps) || !name_fits_x(f, &v, &t, steps) {
        return Err(refuse(q, u, j, UNLISTED, vec![]));
    }
    let units = d.plans[q].units.len();
    let mut c = u + 1;
    while c < units
        invariant
            u < c <= units == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            u == x.unit,
            j == x.event,
            j < unit_contract(*d, q as int, u as int).events@.len(),
            *z == x.word,
            z.kind is I32,
            at == z.index.constant >= 0,
            z.index.terms@.len() == 0,
            z.index.stride_terms@.len() == 0,
            *f == d.plans@[q as int].frame,
            count_view(*z, v, t),
            view_fits(*f, v),
            name_fits(*f, v, t),
        decreases units - c,
    {
        let k = contract_at(d, q, c);
        count(steps, 1);
        if k.events.len() == 1 && k.events[0].launches.len() == 1
            && k.events[0].launches[0].peer.is_some() {
            if let Some(host) = brings(&k.events[0].int_post, z, steps) {
                if check_between(d, q, (u + 1, c + 1), &v, &t, (Some(c), 0), steps).is_err()
                    || !missed_behind(f, contract_at(d, q, u), j, &v, &t, steps) {
                    return Err(refuse(q, u, j, COUNT_WRITTEN_AGAIN, vec![]));
                }
                proof {
                    reveal(count_reaches_host);
                    assert(z.index.den().terms =~= seq![] && z.index.den().stride_terms =~= seq![]);
                }
                return Ok(SeenAt { copy: c as u64, host, at: at as u64 });
            }
        }
        c += 1;
    }
    Err(refuse(q, u, j, STAYS, vec![]))
}

/// The host's buffer at which the facts say that word `z` arrives.
fn brings(fs: &Vec<AssertData>, z: &WordData, steps: &mut u64) -> (r: Option<u64>)
    requires
        z.kind is I32,
        z.index.terms@.len() == 0,
        z.index.stride_terms@.len() == 0,
    ensures
        r matches Some(to) ==> forall|args: Args| #[trigger]
            word_arrives(
                args,
                asserts_den(fs@),
                word_on(BufferId(to as nat), z.index.constant as int),
                z.den(),
            ),
{
    let ghost facts = asserts_den(fs@);
    let mut i: usize = 0;
    while i < fs.len()
        invariant
            facts == asserts_den(fs@),
            z.kind is I32,
            z.index.terms@.len() == 0,
            z.index.stride_terms@.len() == 0,
        decreases fs@.len() - i,
    {
        count(steps, 1);
        if let Some((x, y)) = find_compared_words(&fs[i]) {
            if word_eq(y, z) && matches!(x.kind, WordKindData::I32) && linear_eq(
                &x.index,
                &z.index,
            ) {
                if let Some(o) = turned(fs, x, z, steps) {
                    proof {
                        assert(z.index.den().terms =~= seq![] && z.index.den().stride_terms
                            =~= seq![]);
                        assert(x.den() == word_on(
                            BufferId(x.buffer.0 as nat),
                            z.index.constant as int,
                        ));
                        assert(facts[i as int] == fs@[i as int].den() && facts[o as int]
                            == fs@[o as int].den());
                        assert forall|args: Args| #[trigger]
                            word_arrives(args, facts, x.den(), z.den()) by {
                            lemma_word_arrives(args, facts, (i as int, o as int), x.den(), z.den());
                        }
                    }
                    return Some(x.buffer.0);
                }
            }
        }
        i += 1;
    }
    None
}

/// The fact that says the other way round: `z` is at least `x`.
fn turned(fs: &Vec<AssertData>, x: &WordData, z: &WordData, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(o) ==> o < fs@.len() && pair_at_least(fs@[o as int].den(), z.den(), x.den()),
{
    let mut o: usize = 0;
    while o < fs.len()
        decreases fs@.len() - o,
    {
        count(steps, 1);
        if let Some((a, b)) = find_compared_words(&fs[o]) {
            if word_eq(a, z) && word_eq(b, x) {
                return Some(o);
            }
        }
        o += 1;
    }
    None
}

} // verus!
