//! **One table of the step on several GPUs.** A unit that runs on four GPUs reads each GPU's own
//! copy of a table, and names its values by one GPU's words. [`check_same_words`] shows that the
//! copies are one table: where the unit starts, word `i` of the one buffer is word `i` of the other
//! (`lemma_same_words`), for words of 32 bits.
//!
//! **What it rests on.** An upload leaves that the GPU's buffer has the words of the slot it
//! copied, and the host's fill that the slot has those of the step's block
//! (`copy::host::words_equal`: two facts, one each way). From a buffer the check goes to the one it
//! was copied from, link by link, and two buffers are the same where both reach one block.
//!
//! - Every such fact is **carried** to the unit (`carried_to`): an earlier unit of the step left
//!   it, or it stands at the plan's entry, and nobody wrote a word of either buffer since. The
//!   check looks at units alone ([`find_copied_blocks`]), so a slot that still holds the step
//!   before is no link.
//! - A block is one buffer, so a table that was filled from another block reaches another one.
//! - The words are those below `words`, the length that each link covers. A word past it is not
//!   known to be the same.
//! - A plan without such links has no same tables: nothing found is a no.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::needless_range_loop,
    reason = "Verus specifies the index and its range, and an invariant speaks of it"
)]
#[cfg(verus_keep_ghost)]
use super::unit::carried_to;
use super::unit::find_carried;
use crate::fact_spans::FactSpans;
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::reindex_alias_x::find_equal_words_form;
#[cfg(verus_keep_ghost)]
use crate::reach_values::{
    fact_live_at, facts_live, facts_quiet, int_quiet_from, lemma_int_mem_at, mem_at,
};
#[cfg(verus_keep_ghost)]
use crate::words_live::all_live;
#[cfg(verus_keep_ghost)]
use crate::reindex_words::{
    block_word, chain_ok, eq_form, facts_all, first_coordinate, lemma_chain, lemma_eq_half,
    lemma_first_coordinate_at, lemma_word_at, step_ok, EqStep,
};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::linear_eq;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use crate::values_src::contracts_named;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// Where unit `u` starts, buffer `a` has the words of `block` below `words`: links of equal words
/// lead from the one to the other, each by two facts that are carried to the unit.
#[verifier::opaque]
pub closed spec fn words_come_from(
    dd: Deployment,
    q: nat,
    u: int,
    a: BufferId,
    block: BufferId,
    words: int,
) -> bool {
    exists|fs: Seq<MemAssert>, links: Seq<EqStep>| #[trigger]
        chain_ok(fs, links, a, block, WordKind::I32, words) && all_carried(dd, q, u, fs)
}

/// Each fact of `fs` is carried to unit `u`.
#[verifier::opaque]
spec fn all_carried(dd: Deployment, q: nat, u: int, fs: Seq<MemAssert>) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> carried_to(dd, q, u, #[trigger] fs[k])
}

/// **Where unit `u` starts, buffers `a` and `b` have the same 32-bit words below `words`**: both
/// have those of one block.
#[verifier::opaque]
pub closed spec fn same_words(
    dd: Deployment,
    q: nat,
    u: int,
    a: BufferId,
    b: BufferId,
    words: int,
) -> bool {
    exists|block: BufferId| #[trigger]
        words_come_from(dd, q, u, a, block, words) && words_come_from(dd, q, u, b, block, words)
}

// ---------------------------------------------------------------- What it says of a run
/// **Word `i` of the one table is word `i` of the other, where the unit starts**, in every
/// invocation of a run: `l`, at `pt`, is the place of the word. Behind the last unit (`u` is their
/// number) that is the plan's end (`mem_at`).
pub proof fn lemma_same_words(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    ab: (BufferId, BufferId),
    words: int,
    at: (Point, Linear, int),
)
    requires
        invocation_shape_ok(d, st) && invocation_args_ok(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st) && int_entry_holds(d, st),
        0 <= u <= st.units.len(),
        same_words(d, st.plan, u, ab.0, ab.1, words),
        eval_linear(st.args, at.0, at.1) == Some(at.2),
        0 <= at.2 < words,
    ensures
        ({
            let word = |b: BufferId| Word { buffer: b, index: at.1, kind: WordKind::I32 };
            word_value(mem_at(st, u), st.args, at.0, word(ab.0)) == word_value(
                mem_at(st, u),
                st.args,
                at.0,
                word(ab.1),
            )
        }),
{
    let (m, args) = (mem_at(st, u), st.args);
    let (pt, l, i) = at;
    reveal(same_words);
    let block = choose|block: BufferId| #[trigger]
        words_come_from(d, st.plan, u, ab.0, block, words) && words_come_from(
            d,
            st.plan,
            u,
            ab.1,
            block,
            words,
        );
    lemma_word_of_block(d, st, u, (ab.0, block), words, i);
    lemma_word_of_block(d, st, u, (ab.1, block), words, i);
    lemma_first_coordinate_at(args, i);
    let word = |b: BufferId| Word { buffer: b, index: l, kind: WordKind::I32 };
    lemma_word_at(m, args, pt, seq![i], word(ab.0), block_word(ab.0, WordKind::I32));
    lemma_word_at(m, args, pt, seq![i], word(ab.1), block_word(ab.1, WordKind::I32));
}

/// A fact that is carried to a unit holds where the unit starts, in every invocation whose events
/// kept their contracts from an entry where the plan's facts held. Nothing is asked of the plan's
/// exit (`lemma_carried_holds` asks it too), so this serves where the bindings of a unit are shown
/// (`bindings_static_ok`).
pub proof fn lemma_carried_there(d: Deployment, st: PlanInvocation, u: int, f: MemAssert)
    requires
        invocation_shape_ok(d, st) && invocation_args_ok(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st) && int_entry_holds(d, st),
        0 <= u <= st.units.len(),
        carried_to(d, st.plan, u, f),
    ensures
        int_fact_holds(mem_at(st, u), st.args, f),
{
    reveal(carried_to);
    let s = choose|s: IntFactSource| #[trigger]
        fact_live_at(s, u) && forall|args: Args| #[trigger]
            args_ok(d, st.plan, args) ==> int_quiet_from(d, st.plan, args, s, u, f);
    assert(args_ok(d, st.plan, st.args));
    lemma_int_mem_at(d, st, s, u, f);
}

/// Word `i` of a buffer is that of the block it comes from. It has a value where the buffer is
/// another one than the block: a copy wrote it.
proof fn lemma_word_of_block(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    ab: (BufferId, BufferId),
    words: int,
    i: int,
)
    requires
        invocation_shape_ok(d, st) && invocation_args_ok(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st) && int_entry_holds(d, st),
        0 <= u <= st.units.len(),
        words_come_from(d, st.plan, u, ab.0, ab.1, words),
        0 <= i < words,
    ensures
        word_value(mem_at(st, u), st.args, seq![i], block_word(ab.0, WordKind::I32)) == word_value(
            mem_at(st, u),
            st.args,
            seq![i],
            block_word(ab.1, WordKind::I32),
        ),
        ab.0 != ab.1 ==> word_value(
            mem_at(st, u),
            st.args,
            seq![i],
            block_word(ab.0, WordKind::I32),
        ) is Some,
{
    reveal(words_come_from);
    let (m, args) = (mem_at(st, u), st.args);
    let (fs, links) = choose|fs: Seq<MemAssert>, links: Seq<EqStep>| #[trigger]
        chain_ok(fs, links, ab.0, ab.1, WordKind::I32, words) && all_carried(d, st.plan, u, fs);
    assert(facts_all(m, args, fs)) by {
        reveal(facts_all);
        reveal(all_carried);
        assert forall|k: int| 0 <= k < fs.len() implies #[trigger] int_fact_holds(
            m,
            args,
            fs[k],
        ) by {
            lemma_carried_there(d, st, u, fs[k]);
        }
    }
    lemma_word_by_links(m, args, (fs, links), ab, words, i);
}

/// Along links whose facts hold at `m`, word `i` of the first buffer is that of the last. It has a
/// value where the two are not one buffer.
proof fn lemma_word_by_links(
    m: Mem,
    args: Args,
    by: (Seq<MemAssert>, Seq<EqStep>),
    ab: (BufferId, BufferId),
    words: int,
    i: int,
)
    requires
        facts_all(m, args, by.0),
        chain_ok(by.0, by.1, ab.0, ab.1, WordKind::I32, words),
        0 <= i < words,
    ensures
        word_value(m, args, seq![i], block_word(ab.0, WordKind::I32)) == word_value(
            m,
            args,
            seq![i],
            block_word(ab.1, WordKind::I32),
        ),
        ab.0 != ab.1 ==> word_value(m, args, seq![i], block_word(ab.0, WordKind::I32)) is Some,
{
    let (fs, links) = by;
    lemma_chain(m, args, fs, links, ab, WordKind::I32, (words, i));
    if ab.0 != ab.1 {
        let link = links[0];
        assert(step_ok(fs, link, ab.0, WordKind::I32, words));
        assert(int_fact_holds(m, args, fs[link.forward_fact as int])) by {
            reveal(facts_all);
        }
        lemma_eq_half(m, args, (ab.0, link.reached_buffer), WordKind::I32, link.word_count, i);
    }
}

// ---------------------------------------------------------------- The same with its sources
/// At `m` each of the first `words` words of the one buffer has a value, and it is that of the
/// other.
#[verifier::opaque]
pub open spec fn one_table(m: Mem, args: Args, ab: (BufferId, BufferId), words: int) -> bool {
    forall|i: int|
        0 <= i < words ==> {
            let one = #[trigger] word_value(m, args, seq![i], block_word(ab.0, WordKind::I32));
            one is Some && one == word_value(m, args, seq![i], block_word(ab.1, WordKind::I32))
        }
}

/// Fact `f` comes from `s`, and nobody writes a word of it between there and unit `u`: what
/// `carried_to` says that there is.
spec fn is_source(d: Deployment, q: nat, u: int, f: MemAssert, s: IntFactSource) -> bool {
    fact_live_at(s, u) && forall|args: Args| #[trigger]
        args_ok(d, q, args) ==> int_quiet_from(d, q, args, s, u, f)
}

/// Facts that are carried to a unit, each with a source that nobody writes behind.
proof fn lemma_sources(d: Deployment, q: nat, u: int, fs: Seq<MemAssert>) -> (more: Seq<
    (MemAssert, IntFactSource),
>)
    requires
        all_carried(d, q, u, fs),
    ensures
        more.len() == fs.len(),
        forall|k: int| 0 <= k < fs.len() ==> (#[trigger] more[k]).0 == fs[k],
        all_live(more, u),
        forall|args: Args| #[trigger] args_ok(d, q, args) ==> facts_quiet(d, q, args, u, more),
{
    let more = Seq::new(
        fs.len(),
        |k: int| (fs[k], choose|s: IntFactSource| #[trigger] is_source(d, q, u, fs[k], s)),
    );
    assert forall|k: int| 0 <= k < fs.len() implies is_source(
        d,
        q,
        u,
        fs[k],
        (#[trigger] more[k]).1,
    ) by {
        reveal(all_carried);
        reveal(carried_to);
        assert(carried_to(d, q, u, fs[k]));
        let s = choose|s: IntFactSource| #[trigger]
            fact_live_at(s, u) && forall|args: Args| #[trigger]
                args_ok(d, q, args) ==> int_quiet_from(d, q, args, s, u, fs[k]);
        assert(is_source(d, q, u, fs[k], s));
    }
    assert(all_live(more, u)) by {
        reveal(all_live);
    }
    assert forall|args: Args| #[trigger] args_ok(d, q, args) implies facts_quiet(
        d,
        q,
        args,
        u,
        more,
    ) by {
        reveal(facts_quiet);
    }
    more
}

/// **What makes two tables one, as a list of facts with their sources**: carried facts that nobody
/// writes between, and wherever those hold the two are one table (`one_table`). For a check of
/// values, which carries its facts to the read that it judges and speaks of no run.
pub proof fn lemma_same_words_carried(
    d: Deployment,
    q: nat,
    u: int,
    ab: (BufferId, BufferId),
    words: int,
) -> (more: Seq<(MemAssert, IntFactSource)>)
    requires
        same_words(d, q, u, ab.0, ab.1, words),
        ab.0 != ab.1,
    ensures
        all_live(more, u),
        forall|args: Args| #[trigger] args_ok(d, q, args) ==> facts_quiet(d, q, args, u, more),
        forall|m: Mem, args: Args| #[trigger]
            facts_live(more, u, m, args) ==> one_table(m, args, ab, words),
{
    reveal(same_words);
    reveal(words_come_from);
    let (a, b) = ab;
    let block = choose|block: BufferId| #[trigger]
        words_come_from(d, q, u, a, block, words) && words_come_from(d, q, u, b, block, words);
    let (fa, la) = choose|fs: Seq<MemAssert>, links: Seq<EqStep>| #[trigger]
        chain_ok(fs, links, a, block, WordKind::I32, words) && all_carried(d, q, u, fs);
    let (fb, lb) = choose|fs: Seq<MemAssert>, links: Seq<EqStep>| #[trigger]
        chain_ok(fs, links, b, block, WordKind::I32, words) && all_carried(d, q, u, fs);
    let (ma, mb) = (lemma_sources(d, q, u, fa), lemma_sources(d, q, u, fb));
    let more = ma + mb;
    assert(all_live(more, u)) by {
        reveal(all_live);
    }
    assert forall|args: Args| #[trigger] args_ok(d, q, args) implies facts_quiet(
        d,
        q,
        args,
        u,
        more,
    ) by {
        assert(facts_quiet(d, q, args, u, ma) && facts_quiet(d, q, args, u, mb));
        reveal(facts_quiet);
    }
    assert forall|m: Mem, args: Args| #[trigger] facts_live(more, u, m, args) implies one_table(
        m,
        args,
        ab,
        words,
    ) by {
        reveal(all_live);
        reveal(facts_live);
        reveal(one_table);
        assert(facts_all(m, args, fa)) by {
            reveal(facts_all);
            assert forall|k: int| 0 <= k < fa.len() implies #[trigger] int_fact_holds(
                m,
                args,
                fa[k],
            ) by {
                assert(more[k] == ma[k]);
                assert(fact_live_at(more[k].1, u));
                assert(int_fact_holds(m, args, more[k].0));
            }
        }
        assert(facts_all(m, args, fb)) by {
            reveal(facts_all);
            assert forall|k: int| 0 <= k < fb.len() implies #[trigger] int_fact_holds(
                m,
                args,
                fb[k],
            ) by {
                let n = ma.len() + k;
                assert(more[n] == mb[k]);
                assert(fact_live_at(more[n].1, u));
                assert(int_fact_holds(m, args, more[n].0));
            }
        }
        assert forall|i: int| 0 <= i < words implies {
            let one = #[trigger] word_value(m, args, seq![i], block_word(a, WordKind::I32));
            one is Some && one == word_value(m, args, seq![i], block_word(b, WordKind::I32))
        } by {
            lemma_word_by_links(m, args, (fa, la), (a, block), words, i);
            lemma_word_by_links(m, args, (fb, lb), (b, block), words, i);
        }
    }
    more
}

// ---------------------------------------------------------------- The same as facts
/// The place `c + d`, for the coordinate `d` of a fact of one coordinate.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn place_from(c: int) -> Linear {
    Linear { constant: c, terms: first_coordinate().terms, stride_terms: Seq::empty() }
}

/// `x[c + d] - y[c + d] >= 0` for `d` below `n`: `eq_form` for the words from `c` on.
// verus-lint: allow(no-new-open-spec): the fact's form; the check compares it whole
pub open spec fn at_least_from(x: BufferId, y: BufferId, c: int, n: int) -> MemAssert {
    let word = |b: BufferId| Word { buffer: b, index: place_from(c), kind: WordKind::I32 };
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }],
        guards: Seq::empty(),
        conclusion: Affine {
            linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
            words: seq![(1int, word(x)), (-1int, word(y))],
        },
    }
}

/// `f` says of two buffers with the same words that each word of the one, from a place on, is at
/// least that of the other.
#[verifier::opaque]
pub closed spec fn is_same_fact(dd: Deployment, q: nat, u: int, f: MemAssert) -> bool {
    exists|a: BufferId, b: BufferId, words: int, c: int|
        a != b && #[trigger] same_words(dd, q, u, a, b, words) && 0 <= c < words && f
            == #[trigger] at_least_from(a, b, c, words - c)
}

/// The place at the point `[v]` is `c + v`.
proof fn lemma_place_from_at(args: Args, c: int, v: int)
    ensures
        eval_linear(args, seq![v], place_from(c)) == Some(c + v),
{
    let (l, p) = (place_from(c), seq![v]);
    assert(var_val(args, p, Var::Dim(DimId(0))) == Some(v));
    assert(sum_terms(args, p, l.terms, 0) == Some(0int));
    assert(sum_terms(args, p, l.terms, 1) == Some(0 + 1 * v));
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
}

/// Word `c + i` of the one table, read by the place `c + d` at `d = i`, has a value, and it is the
/// other's.
proof fn lemma_word_from(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    ab: (BufferId, BufferId),
    words: int,
    at: (int, int),
)
    requires
        invocation_shape_ok(d, st) && invocation_args_ok(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st) && int_entry_holds(d, st),
        0 <= u <= st.units.len(),
        same_words(d, st.plan, u, ab.0, ab.1, words) && ab.0 != ab.1,
        0 <= at.0 + at.1 < words,
    ensures
        ({
            let word = |b: BufferId|
                Word { buffer: b, index: place_from(at.0), kind: WordKind::I32 };
            let one = word_value(mem_at(st, u), st.args, seq![at.1], word(ab.0));
            one is Some && one == word_value(mem_at(st, u), st.args, seq![at.1], word(ab.1))
        }),
{
    let (m, args) = (mem_at(st, u), st.args);
    let ((a, b), (c, i)) = (ab, at);
    reveal(same_words);
    let block = choose|block: BufferId| #[trigger]
        words_come_from(d, st.plan, u, a, block, words) && words_come_from(
            d,
            st.plan,
            u,
            b,
            block,
            words,
        );
    lemma_word_of_block(d, st, u, (a, block), words, c + i);
    lemma_word_of_block(d, st, u, (b, block), words, c + i);
    lemma_place_from_at(args, c, i);
    lemma_first_coordinate_at(args, c + i);
    let word = |b: BufferId| Word { buffer: b, index: place_from(c), kind: WordKind::I32 };
    lemma_word_at(m, args, seq![i], seq![c + i], word(a), block_word(a, WordKind::I32));
    lemma_word_at(m, args, seq![i], seq![c + i], word(b), block_word(b, WordKind::I32));
}

/// **Such a fact holds where the unit starts.** So the judge of a unit's ports may take it beside
/// what the unit's own events ask.
pub proof fn lemma_same_fact_holds(d: Deployment, st: PlanInvocation, u: int, f: MemAssert)
    requires
        invocation_shape_ok(d, st) && invocation_args_ok(d, st),
        events_physical_ok(d, st) && events_int_pre(d, st) && int_entry_holds(d, st),
        0 <= u <= st.units.len(),
        is_same_fact(d, st.plan, u, f),
    ensures
        int_fact_holds(mem_at(st, u), st.args, f) && !(f is Stores),
{
    let (m, args) = (mem_at(st, u), st.args);
    reveal(is_same_fact);
    let (a, b, words, c) = choose|a: BufferId, b: BufferId, words: int, c: int|
        a != b && #[trigger] same_words(d, st.plan, u, a, b, words) && 0 <= c < words && f
            == #[trigger] at_least_from(a, b, c, words - c);
    let zero = Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() };
    let most = Linear { constant: words - c, terms: Seq::empty(), stride_terms: Seq::empty() };
    let word = |b: BufferId| Word { buffer: b, index: place_from(c), kind: WordKind::I32 };
    let ws = seq![(1int, word(a)), (-1int, word(b))];
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, seq![most]) implies eval_affine(
        m,
        args,
        pt,
        Affine { linear: zero, words: ws },
    ) == Some(0int) by {
        assert(eval_linear(args, pt, most) == Some(words - c)) by {
            assert(sum_terms(args, pt, most.terms, 0) == Some(0int));
            assert(sum_strides(args, pt, most.stride_terms, 0) == Some(0int));
        }
        assert(seq![most][0] == most);
        let i = pt[0];
        assert(pt =~= seq![i]);
        lemma_word_from(d, st, u, (a, b), words, (c, i));
        assert(eval_linear(args, pt, zero) == Some(0int)) by {
            assert(sum_terms(args, pt, zero.terms, 0) == Some(0int));
            assert(sum_strides(args, pt, zero.stride_terms, 0) == Some(0int));
        }
        assert(sum_words(m, args, pt, ws, 2) == Some(0int)) by {
            assert(sum_words(m, args, pt, ws, 0) == Some(0int));
            assert(sum_words(m, args, pt, ws, 1) is Some);
        }
    }
}

// ---------------------------------------------------------------- The check
/// A copy that a unit of the plan leaves: buffer `to` has the words of `from` below `words`. A
/// hint: [`check_same_words`] looks at both facts itself.
pub struct CopiedBlock {
    /// The buffer that was written.
    pub to: u64,
    /// The one that it was copied from.
    pub from: u64,
    /// The unit whose last event leaves the two facts.
    pub unit: u64,
    /// That event.
    pub event: u64,
    /// The place of the first fact; the other stands behind it.
    pub index: u64,
    /// How many words the two facts speak of.
    pub words: u64,
}

/// The copies that the units of plan `q` before unit `u` leave, by the form of their facts.
pub fn find_copied_blocks(d: &DeploymentData, q: usize, u: usize) -> (r: Vec<CopiedBlock>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
{
    let mut all: Vec<CopiedBlock> = Vec::new();
    for v in 0..u
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && u
                <= d.plans@[q as int].units@.len(),
    {
        let c = d.plans[q].units[v].contract.0;
        // The length, a machine word, bounds a contract's number, so the cast keeps it.
        let n = d.contracts.len();
        assert(c < n) by {
            reveal(contracts_named);
        }
        let events = &d.contracts[c as usize].events;
        if events.len() == 0 {
            continue;
        }
        let event = events.len() - 1;
        let post = &events[event].int_post;
        let mut i: usize = 1;
        while i < post.len()
            invariant
                1 <= i,
            decreases post@.len() - i,
        {
            if let (Some(a), Some(b)) = (
                find_equal_words_form(&post[i - 1]),
                find_equal_words_form(&post[i]),
            ) {
                if a.0 == b.1 && a.1 == b.0 && a.0 != a.1 && a.3 >= 0 {
                    all.push(
                        CopiedBlock {
                            to: a.0,
                            from: a.1,
                            unit: v as u64,
                            event: event as u64,
                            index: (i - 1) as u64,
                            words: a.3 as u64,
                        },
                    );
                }
            }
            i += 1;
        }
    }
    all
}

/// The most links that are followed from a buffer: GPU, slot and block are two.
const MOST_LINKS: usize = 4;

/// One link: buffer `asked.0` has the words of the buffer that `c` says it was copied from,
/// `asked.1` of them at least, where unit `u` starts.
fn check_link(
    d: &DeploymentData,
    q: usize,
    u: usize,
    asked: (u64, u64),
    c: &CopiedBlock,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Option<(AssertData, AssertData, i64)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r matches Some((f, g, n)) ==> {
            &&& carried_to(d.den(), q as nat, u as int, f.den()) && carried_to(
                d.den(),
                q as nat,
                u as int,
                g.den(),
            )
            &&& f.den() == eq_form(
                BufferId(asked.0 as nat),
                BufferId(c.from as nat),
                WordKind::I32,
                n as int,
            ) && g.den() == eq_form(
                BufferId(c.from as nat),
                BufferId(asked.0 as nat),
                WordKind::I32,
                n as int,
            )
            &&& asked.1 <= n
        },
{
    let (a, words) = asked;
    let back = c.index.checked_add(1)?;
    let f = find_carried(
        d,
        q,
        u,
        SrcData::Post { unit: c.unit, event: c.event, index: c.index },
        spans,
        steps,
    )?;
    let g = find_carried(
        d,
        q,
        u,
        SrcData::Post { unit: c.unit, event: c.event, index: back },
        spans,
        steps,
    )?;
    let (x, y) = (find_equal_words_form(&f)?, find_equal_words_form(&g)?);
    if x.0 != a || x.1 != c.from || y.0 != c.from || y.1 != a || x.3 != y.3 || x.3 < 0 || (
    x.3 as u64) < words {
        return None;
    }
    Some((f, g, x.3))
}

/// The block that buffer `a` comes from: the last one that links reach.
fn find_block(
    d: &DeploymentData,
    q: usize,
    u: usize,
    a: u64,
    words: u64,
    spans: &FactSpans,
    steps: &mut u64,
) -> (block: u64)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
        0 < words,
    ensures
        words_come_from(
            d.den(),
            q as nat,
            u as int,
            BufferId(a as nat),
            BufferId(block as nat),
            words as int,
        ),
{
    let ghost dd = d.den();
    let ghost mut fs: Seq<MemAssert> = Seq::empty();
    let ghost mut links: Seq<EqStep> = Seq::empty();
    let copied = spans.copied();
    let mut at = a;
    proof {
        reveal(all_carried);
    }
    let mut round: usize = 0;
    while round < MOST_LINKS
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && u
                <= d.plans@[q as int].units@.len(),
            spans_ok(*d, q as int, *spans) && 0 < words && dd == d.den(),
            chain_ok(
                fs,
                links,
                BufferId(a as nat),
                BufferId(at as nat),
                WordKind::I32,
                words as int,
            ),
            all_carried(dd, q as nat, u as int, fs),
        decreases MOST_LINKS - round,
    {
        let mut next: Option<usize> = None;
        let mut i: usize = 0;
        while i < copied.len()
            invariant
                next matches Some(x) ==> x < copied@.len(),
            decreases copied@.len() - i,
        {
            if copied[i].to == at && copied[i].unit < u as u64 {
                next = Some(i);
            }
            i += 1;
        }
        let Some(x) = next else {
            break;
        };
        let Some((f, g, n)) = check_link(d, q, u, (at, words), &copied[x], spans, steps) else {
            break;
        };
        proof {
            let to = BufferId(copied@[x as int].from as nat);
            let more = fs.push(f.den()).push(g.den());
            let link = EqStep {
                forward_fact: fs.len(),
                back: fs.len() + 1,
                reached_buffer: to,
                word_count: n as int,
            };
            assert(step_ok(more, link, BufferId(at as nat), WordKind::I32, words as int));
            lemma_one_link_more(
                (fs, more),
                links,
                link,
                (BufferId(a as nat), BufferId(at as nat)),
                words as int,
            );
            reveal(all_carried);
            fs = more;
            links = links.push(link);
        }
        at = copied[x].from;
        round += 1;
    }
    proof {
        reveal(words_come_from);
    }
    at
}

/// A chain of links goes one further.
proof fn lemma_one_link_more(
    fs: (Seq<MemAssert>, Seq<MemAssert>),
    links: Seq<EqStep>,
    link: EqStep,
    ab: (BufferId, BufferId),
    words: int,
)
    requires
        chain_ok(fs.0, links, ab.0, ab.1, WordKind::I32, words),
        fs.0.len() <= fs.1.len(),
        forall|k: int| 0 <= k < fs.0.len() ==> fs.1[k] == #[trigger] fs.0[k],
        step_ok(fs.1, link, ab.1, WordKind::I32, words),
    ensures
        chain_ok(fs.1, links.push(link), ab.0, link.reached_buffer, WordKind::I32, words),
    decreases links.len(),
{
    let all = links.push(link);
    if links.len() == 0 {
        assert(all.drop_first() =~= Seq::<EqStep>::empty());
        assert(chain_ok(
            fs.1,
            all.drop_first(),
            link.reached_buffer,
            link.reached_buffer,
            WordKind::I32,
            words,
        ));
    } else {
        assert(all.drop_first() =~= links.drop_first().push(link));
        assert(all[0] == links[0]);
        assert(step_ok(fs.1, links[0], ab.0, WordKind::I32, words));
        lemma_one_link_more(fs, links.drop_first(), link, (links[0].reached_buffer, ab.1), words);
    }
}

/// **Whether buffers `a` and `b` have the same words below `words` where unit `u` starts**
/// (`same_words`). The plan's copies stand in `spans`, found once.
pub fn check_same_words(
    d: &DeploymentData,
    q: usize,
    u: usize,
    ab: (u64, u64),
    words: u64,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r ==> same_words(
            d.den(),
            q as nat,
            u as int,
            BufferId(ab.0 as nat),
            BufferId(ab.1 as nat),
            words as int,
        ),
{
    if words == 0 {
        return false;
    }
    let one = find_block(d, q, u, ab.0, words, spans, steps);
    let other = find_block(d, q, u, ab.1, words, spans, steps);
    proof {
        reveal(same_words);
    }
    one == other
}

// ---------------------------------------------------------------- The tables that a unit's ports
// compare
/// The two tables that a guard of a port compares, place by place: its two words have one index,
/// the one is taken from the other, and each is of a table of its own. The words may stand in
/// either order.
fn compared_by(g: &AffineData) -> (r: Option<(u64, u64, i64)>) {
    if g.words.len() != 2 || !(g.words[0].0 == 1 && g.words[1].0 == -1 || g.words[0].0 == -1
        && g.words[1].0 == 1) {
        return None;
    }
    let (x, y) = (&g.words[0].1, &g.words[1].1);
    if !matches!(x.kind, WordKindData::I32) || !matches!(y.kind, WordKindData::I32) || !linear_eq(
        &x.index,
        &y.index,
    ) || x.buffer.0 == y.buffer.0 {
        return None;
    }
    Some((x.buffer.0, y.buffer.0, x.index.constant))
}

/// Two tables that a copied port compares, and the places from which it reads them: the constants
/// of its words' indices, each once.
struct ComparedTables {
    /// The buffers.
    tables: (u64, u64),
    /// The places.
    from: Vec<i64>,
}

/// The pairs of tables that the copied ports of contract `k` compare, each once: they are read off
/// the ports' own guards.
fn compared_tables(k: &ContractData) -> (r: Vec<ComparedTables>) {
    let mut all: Vec<ComparedTables> = Vec::new();
    for p in 0..k.inputs.len() {
        if k.inputs[p].mirror.is_none() {
            continue;
        }
        let guards = &k.inputs[p].view.guards;
        for g in 0..guards.len()
            invariant
                guards@ == k.inputs@[p as int].view.guards@,
        {
            if let Some((a, b, c)) = compared_by(&guards[g]) {
                add_compared(&mut all, (a, b), c);
            }
        }
    }
    all
}

/// Adds the place `c` to those of the pair, in whichever order the pair is known.
fn add_compared(all: &mut Vec<ComparedTables>, tables: (u64, u64), c: i64) {
    let (a, b) = tables;
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        let (x, y) = all[i].tables;
        if (x == a && y == b) || (x == b && y == a) {
            let mut from: Vec<i64> = Vec::new();
            let mut seen = false;
            let mut n: usize = 0;
            while n < all[i].from.len()
                invariant
                    i < all@.len(),
                decreases all@[i as int].from@.len() - n,
            {
                if all[i].from[n] == c {
                    seen = true;
                }
                from.push(all[i].from[n]);
                n += 1;
            }
            if !seen {
                from.push(c);
                all.set(i, ComparedTables { tables: (x, y), from });
            }
            return;
        }
        i += 1;
    }
    all.push(ComparedTables { tables, from: vec![c] });
}

/// `at_least_from`, as data.
fn at_least_as(x: u64, y: u64, c: i64, words: i64) -> (r: AssertData)
    ensures
        r.den() == at_least_from(BufferId(x as nat), BufferId(y as nat), c as int, words as int),
{
    let index = || -> (l: LinearData)
        ensures
            l.den() == place_from(c as int),
        {
            let l = LinearData {
                constant: c,
                terms: vec![(1i64, VarData::Dim(0))],
                stride_terms: Vec::new(),
            };
            proof {
                assert(l.den().terms =~= place_from(c as int).terms);
                assert(l.den().stride_terms =~= place_from(c as int).stride_terms);
            }
            l
        };
    let number = |n: i64| -> (l: LinearData)
        ensures
            l.den() == (Linear {
                constant: n as int,
                terms: Seq::empty(),
                stride_terms: Seq::empty(),
            }),
        {
            let l = LinearData { constant: n, terms: Vec::new(), stride_terms: Vec::new() };
            proof {
                assert(l.den().terms =~= Seq::<(int, Var)>::empty());
                assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
            }
            l
        };
    let conclusion = AffineData {
        linear: number(0),
        words:
            vec![
            (1i64, WordData { buffer: BufferIx(x), index: index(), kind: WordKindData::I32 }),
            (-1i64, WordData { buffer: BufferIx(y), index: index(), kind: WordKindData::I32 }),
        ],
    };
    let r = AssertData::AllHold {
        rank: 1,
        bounds: vec![number(words)],
        guards: Vec::new(),
        conclusion,
    };
    proof {
        reveal(AssertData::den);
        let want = at_least_from(BufferId(x as nat), BufferId(y as nat), c as int, words as int);
        assert(conclusion.den().words =~= want->AllHold_conclusion.words);
        assert(linears_den(r->AllHold_bounds@) =~= want->AllHold_bounds);
        assert(affines_den(r->AllHold_guards@) =~= Seq::<Affine>::empty());
    }
    r
}

/// How many words the last copy to buffer `to` before unit `u` moved, the one that `find_block`
/// follows. None: 0.
pub(crate) fn words_copied(copied: &[CopiedBlock], u: usize, to: u64) -> (words: u64) {
    let mut words: u64 = 0;
    for i in 0..copied.len() {
        if copied[i].to == to && copied[i].unit < u as u64 {
            words = copied[i].words;
        }
    }
    words
}

/// **What unit `u` may start with beside its own facts: that the tables which its copied ports
/// compare are the same**, two facts for each pair and each place from which a port reads its
/// tables, over all words of the block from there on: the check of the points takes a fact where a
/// word's index is the fact's own, constant and all (`fact_places`). The pairs and the places are
/// read off the ports, so no list of tables is named elsewhere. `Err`: a pair that is not shown to
/// be the same, and the plan is refused.
pub fn find_same_facts(
    d: &DeploymentData,
    q: usize,
    u: usize,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Result<Vec<AssertData>, (u64, u64)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *spans),
    ensures
        r matches Ok(fs) ==> forall|i: int|
            0 <= i < fs@.len() ==> is_same_fact(
                d.den(),
                q as nat,
                u as int,
                (#[trigger] fs@[i]).den(),
            ),
{
    let c = d.plans[q].units[u].contract.0;
    // The length, a machine word, bounds a contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(c < n) by {
        reveal(contracts_named);
    }
    let pairs = compared_tables(&d.contracts[c as usize]);
    let mut all: Vec<AssertData> = Vec::new();
    for p in 0..pairs.len()
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && u
                < d.plans@[q as int].units@.len(),
            spans_ok(*d, q as int, *spans),
            forall|i: int|
                0 <= i < all@.len() ==> is_same_fact(
                    d.den(),
                    q as nat,
                    u as int,
                    (#[trigger] all@[i]).den(),
                ),
    {
        let (a, b) = pairs[p].tables;
        // The shorter of the two copies: the facts say nothing of a word behind it, and a port that
        // reads one is refused for that.
        let (one, other) = (words_copied(spans.copied(), u, a), words_copied(spans.copied(), u, b));
        let words = if one < other {
            one
        } else {
            other
        };
        if a == b || words > i64::MAX as u64 || !check_same_words(
            d,
            q,
            u,
            (a, b),
            words,
            spans,
            steps,
        ) {
            return Err((a, b));
        }
        let ghost (x, y) = (BufferId(a as nat), BufferId(b as nat));
        proof {
            assert(same_words(d.den(), q as nat, u as int, y, x, words as int)) by {
                reveal(same_words);
            }
        }
        let mut n: usize = 0;
        while n < pairs[p].from.len()
            invariant
                p < pairs@.len() && words <= i64::MAX as u64 && x != y,
                x == BufferId(a as nat) && y == BufferId(b as nat),
                same_words(d.den(), q as nat, u as int, x, y, words as int),
                same_words(d.den(), q as nat, u as int, y, x, words as int),
                forall|i: int|
                    0 <= i < all@.len() ==> is_same_fact(
                        d.den(),
                        q as nat,
                        u as int,
                        (#[trigger] all@[i]).den(),
                    ),
            decreases pairs@[p as int].from@.len() - n,
        {
            let c = pairs[p].from[n];
            // A port that compares a word behind the shorter copy compares one that nothing says is
            // the same.
            if c >= words as i64 {
                return Err((a, b));
            }
            if c >= 0 {
                let left = words as i64 - c;
                let (f, g) = (at_least_as(a, b, c, left), at_least_as(b, a, c, left));
                proof {
                    reveal(is_same_fact);
                    assert(f.den() == at_least_from(x, y, c as int, words as int - c as int));
                    assert(g.den() == at_least_from(y, x, c as int, words as int - c as int));
                }
                all.push(f);
                all.push(g);
            }
            n += 1;
        }
    }
    Ok(all)
}

} // verus!
