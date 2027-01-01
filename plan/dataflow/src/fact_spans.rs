//! Rule::ReachingDefs, value half: how long each integer fact that a plan's reads carry stays as it
//! was.
//!
//! Many reads carry the same few facts (what an upload says of its row counts), each to its own
//! reader: a piece names the facts it carries, and a read through a window takes its unit's own
//! start facts (`values_in_window`, `values_of_group`). A fact is walked once: from its source to
//! its last reader, or to the first unit that may write a word it reads. A read before that unit
//! needs no walk of its own ([`shown`]); any other is walked by `values_facts::check_facts`, which
//! names the writer.
//!
//! A unit that has the tokens of one GPU asks more facts than its reads carry: a read of it may
//! rest on any that the launches leave from which it takes its own (`values_in_window`). They are
//! walked here too, once a plan. A check that asks such units and carries no facts itself builds
//! the same spans by [`build_card_spans`], which is empty for a plan without such a unit.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::needless_range_loop,
    reason = "the invariant speaks of the index"
)]
use crate::card_rows::found::{find_card_tokens, find_rows_left, RowsLeft};
use crate::card_rows::same_tables::{find_copied_blocks, CopiedBlock};
use crate::card_rows::unit::{events_named, facts_left};
use coral_collections::nested_lists::NestedLists;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::data::*;
use coral_graph_ir::steps::*;
use crate::values_facts::*;
#[cfg(verus_keep_ghost)]
use crate::values_index::index_ok;
use crate::values_index::{build_index, find_fact_end, WriterIndex};
use crate::values_src::*;
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// How far each fact of one plan was walked: by the first unit after its source and its number
/// there (`values_facts::fact_at`), the unit up to which no unit writes a word it reads. A fact
/// that was not walked, or that its first unit writes, has that first unit. With them stand the
/// facts that say which tokens of the step a GPU has, and what the units copy from one buffer to
/// another.
pub struct FactSpans {
    rows: NestedLists<usize>,
    left: Vec<RowsLeft>,
    copied: Vec<CopiedBlock>,
}

impl FactSpans {
    /// The copies that the plan's units leave, in their order. A hint: who follows one asks its two
    /// facts.
    pub fn copied(&self) -> &[CopiedBlock] {
        self.copied.as_slice()
    }
}

/// Units `r..hi` leave fact `g` of row `r` alone, if there is one.
spec fn span_ok(d: DeploymentData, q: int, r: int, g: int, hi: int) -> bool {
    fact_at(d, q, r, g) matches Some(x) ==> units_fact_disjoint(d, q, r, hi, x)
}

/// Every span of `s` holds in plan `q`.
pub closed spec fn spans_ok(d: DeploymentData, q: int, s: FactSpans) -> bool {
    forall|r: int, g: int|
        0 <= r < s.rows@.len() && 0 <= g < s.rows@[r].len() ==> span_ok(
            d,
            q,
            r,
            g,
            #[trigger] s.rows@[r][g] as int,
        )
}

/// The first fact before unit `u` that says of a GPU with `own` tokens from token `c` on that they
/// are tokens of the step.
pub(crate) fn first_rows_left<'a>(
    s: &'a FactSpans,
    u: usize,
    c: i64,
    own: ParamIx,
    steps: &mut u64,
) -> (r: Option<&'a RowsLeft>) {
    for i in 0..s.left.len() {
        count(steps, 1);
        let x = &s.left[i];
        if x.after <= u && x.tokens.c == c && x.tokens.own.0 == own.0 {
            return Some(x);
        }
    }
    None
}

/// Fact `g` as a place in a row, when it fits one.
fn place_of(g: u64) -> (i: Option<usize>)
    ensures
        i matches Some(i) ==> i == g,
{
    if g <= usize::MAX as u64 {
        Some(g as usize)
    } else {
        None
    }
}

/// Whether a span shows that units `at.0..at.1` leave fact `g` of row `at.0` alone: that fact is
/// `x`.
pub fn shown(
    d: &DeploymentData,
    q: usize,
    s: &FactSpans,
    at: (usize, usize),
    g: u64,
    x: &AssertData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        spans_ok(*d, q as int, *s),
        fact_at(*d, q as int, at.0 as int, g as int) == Some(*x),
    ensures
        ok ==> units_fact_disjoint(*d, q as int, at.0 as int, at.1 as int, *x),
{
    count(steps, 1);
    let i = match place_of(g) {
        Some(i) => i,
        None => {
            return false;
        },
    };
    match s.rows.get(at.0, i) {
        Some(hi) => {
            if at.1 <= *hi {
                proof {
                    assert(span_ok(
                        *d,
                        q as int,
                        at.0 as int,
                        g as int,
                        s.rows@[at.0 as int][i as int] as int,
                    ));
                    lemma_fact_disjoint_part(
                        *d,
                        q as int,
                        at.0 as int,
                        at.1 as int,
                        *hi as int,
                        *x,
                    );
                }
                return true;
            }
            false
        },
        None => false,
    }
}

/// Walks the fact that `src` names up to its reader `c`, from where it was walked to. A source that
/// `check_facts` refuses gets no span.
fn add_span(
    d: &DeploymentData,
    q: usize,
    c: usize,
    ix: &Option<WriterIndex>,
    src: &SrcData,
    s: &mut FactSpans,
    steps: &mut u64,
)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        c <= d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *old(s)),
    ensures
        spans_ok(*d, q as int, *final(s)),
        final(s).copied == old(s).copied,
{
    count(steps, 1);
    let (x, lo) = match fact_source(d, q, c, src) {
        Some((x, lo, _)) => (x, lo),
        None => {
            return;
        },
    };
    let g = match place_of(fact_index(src)) {
        Some(g) => g,
        None => {
            return;
        },
    };
    if lo >= s.rows.lists() {
        return;
    }
    proof {
        lemma_no_units_disjoint(*d, q as int, lo as int, *x);
    }
    let mut from = lo;
    match s.rows.get(lo, g) {
        Some(hi) => {
            if *hi >= c {
                return;
            }
            if *hi > lo {
                proof {
                    assert(span_ok(
                        *d,
                        q as int,
                        lo as int,
                        g as int,
                        s.rows@[lo as int][g as int] as int,
                    ));
                }
                from = *hi;
            }
        },
        None => {
            fill(d, q, lo, g, s, steps);
        },
    }
    if !fact_fits_x(&d.plans[q].frame, x, steps) {
        return;
    }
    let hi = find_fact_end(d, q, ix, (from, c), x, steps);
    proof {
        lemma_fact_disjoint_join(*d, q as int, lo as int, from as int, hi as int, *x);
    }
    let ghost s0 = *s;
    let put = s.rows.replace(lo, g, hi);
    proof {
        assert(span_ok(*d, q as int, lo as int, g as int, hi as int));
        assert forall|r: int, i: int|
            0 <= r < s.rows@.len() && 0 <= i < s.rows@[r].len() implies span_ok(
            *d,
            q as int,
            r,
            i,
            #[trigger] s.rows@[r][i] as int,
        ) by {
            if !(put is Ok && r == lo && i == g) {
                assert(s.rows@[r][i] == s0.rows@[r][i]);
            }
        }
    }
}

/// Row `lo` made long enough to hold fact `g`: the new facts are not walked.
fn fill(d: &DeploymentData, q: usize, lo: usize, g: usize, s: &mut FactSpans, steps: &mut u64)
    requires
        lo < old(s).rows@.len(),
        spans_ok(*d, q as int, *old(s)),
    ensures
        final(s).rows@.len() == old(s).rows@.len() && final(s).copied == old(s).copied,
        spans_ok(*d, q as int, *final(s)),
{
    let mut n = match s.rows.list_len(lo) {
        Some(n) => n,
        None => {
            return;
        },
    };
    while n <= g
        invariant
            lo < s.rows@.len(),
            s.rows@.len() == old(s).rows@.len() && s.copied == old(s).copied,
            spans_ok(*d, q as int, *s),
        decreases g + 1 - n,
    {
        count(steps, 1);
        let ghost s0 = *s;
        let pushed = s.rows.push(lo, lo);
        proof {
            assert forall|r: int, i: int|
                0 <= r < s.rows@.len() && 0 <= i < s.rows@[r].len() implies span_ok(
                *d,
                q as int,
                r,
                i,
                #[trigger] s.rows@[r][i] as int,
            ) by {
                if r == lo && i == s0.rows@[r].len() {
                    if let Some(x) = fact_at(*d, q as int, r, i) {
                        lemma_no_units_disjoint(*d, q as int, r, x);
                    }
                } else {
                    assert(s.rows@[r][i] == s0.rows@[r][i]);
                }
            }
        }
        if n == g {
            return;
        }
        n += 1;
    }
}

/// Whether the row can be a read through a window: cut in two, the second piece without a
/// certificate (`values_pieces::check_pieces`).
fn by_window(guards: &[AffineData], pieces: &[PieceData]) -> (r: bool) {
    guards.len() == 1 && pieces.len() == 2 && pieces[1].reindex.sig.len() == 0
}

/// The port names its members from a word: a read through a window that ends before the step has
/// one piece, and takes its unit's own start facts too (`values_in_window::old_rows`).
fn names_by_word(u: &UnitData, port: u64) -> (r: bool) {
    let all = &u.binding.inputs;
    port < all.len() as u64 && all[port as usize].index.words.len() != 0
}

/// Walks the start facts of unit `u`, those that each of its events asks: a read through a window
/// takes its own from there, and a unit on several GPUs has an event for each.
fn add_start_facts(
    d: &DeploymentData,
    q: usize,
    u: usize,
    ix: &Option<WriterIndex>,
    s: &mut FactSpans,
    steps: &mut u64,
)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *old(s)),
    ensures
        spans_ok(*d, q as int, *final(s)),
{
    let un = &d.plans[q].units[u];
    for e in 0..un.int_srcs.len()
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            spans_ok(*d, q as int, *s),
            u <= d.plans@[q as int].units@.len(),
    {
        let srcs = &un.int_srcs[e].srcs;
        for i in 0..srcs.len()
            invariant
                q < d.plans@.len(),
                contracts_named(*d, q as int),
                *ix matches Some(x) ==> index_ok(*d, q as int, x),
                spans_ok(*d, q as int, *s),
                u <= d.plans@[q as int].units@.len(),
        {
            add_span(d, q, u, ix, &srcs[i], s, steps);
        }
    }
}

/// Walks all facts that the launches leave from which unit `u` takes what its first event asks.
fn add_left_facts(
    d: &DeploymentData,
    q: usize,
    u: usize,
    ix: &Option<WriterIndex>,
    s: &mut FactSpans,
    steps: &mut u64,
)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        u < d.plans@[q as int].units@.len(),
        spans_ok(*d, q as int, *old(s)),
    ensures
        spans_ok(*d, q as int, *final(s)),
{
    let un = &d.plans[q].units[u];
    if un.int_srcs.len() == 0 {
        return;
    }
    let from = events_named(&un.int_srcs[0].srcs);
    for k in 0..from.len()
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            spans_ok(*d, q as int, *s),
            u < d.plans@[q as int].units@.len(),
    {
        let (unit, event) = from[k];
        for index in 0..facts_left(d, q, u, unit, event)
            invariant
                q < d.plans@.len(),
                contracts_named(*d, q as int),
                *ix matches Some(x) ==> index_ok(*d, q as int, x),
                spans_ok(*d, q as int, *s),
                u < d.plans@[q as int].units@.len(),
        {
            add_span(d, q, u, ix, &SrcData::Post { unit, event, index: index as u64 }, s, steps);
        }
    }
}

/// Walks what each unit with the tokens of one GPU asks, the last unit first: so a fact is walked
/// once, to its last reader.
fn add_card_facts(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    s: &mut FactSpans,
    steps: &mut u64,
)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        spans_ok(*d, q as int, *old(s)),
    ensures
        spans_ok(*d, q as int, *final(s)),
{
    if s.left.len() == 0 {
        return;
    }
    let mut u = d.plans[q].units.len();
    while u > 0
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            spans_ok(*d, q as int, *s),
            u <= d.plans@[q as int].units@.len(),
        decreases u,
    {
        u -= 1;
        if let Some((_, _, src)) = find_card_tokens(d, q, u, s, steps) {
            add_span(d, q, u, ix, &src, s, steps);
            add_start_facts(d, q, u, ix, s, steps);
            add_left_facts(d, q, u, ix, s, steps);
        }
    }
}

/// Whether some copied port of the plan finds its members in tables: such a port compares the
/// tables of two GPUs, and the plan's copies say whether they are one.
fn compares_tables(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
{
    // The length, a machine word, bounds a contract's number, so the cast keeps it.
    let n = d.contracts.len();
    for u in 0..d.plans[q].units.len()
        invariant
            q < d.plans@.len() && n == d.contracts@.len(),
            contracts_named(*d, q as int),
    {
        let c = d.plans[q].units[u].contract.0;
        assert(c < n) by {
            reveal(contracts_named);
        }
        let k = &d.contracts[c as usize];
        for p in 0..k.inputs.len() {
            if k.inputs[p].mirror.is_some() && k.inputs[p].pin.is_some() {
                return true;
            }
        }
    }
    false
}

/// Walks the two facts of each copy, up to the plan's end or their first writer.
fn add_copied_facts(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    s: &mut FactSpans,
    steps: &mut u64,
)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
        spans_ok(*d, q as int, *old(s)),
    ensures
        spans_ok(*d, q as int, *final(s)),
{
    let end = d.plans[q].units.len();
    let mut i: usize = 0;
    while i < s.copied.len()
        invariant
            q < d.plans@.len(),
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            spans_ok(*d, q as int, *s),
            end == d.plans@[q as int].units@.len(),
            s.copied@.len() == old(s).copied@.len(),
        decreases old(s).copied@.len() - i,
    {
        let (unit, event, index) = (s.copied[i].unit, s.copied[i].event, s.copied[i].index);
        add_span(d, q, end, ix, &SrcData::Post { unit, event, index }, s, steps);
        if let Some(back) = index.checked_add(1) {
            add_span(d, q, end, ix, &SrcData::Post { unit, event, index: back }, s, steps);
        }
        i += 1;
    }
}

/// **The spans of what the units with one GPU's tokens ask, and of what says that two GPUs' tables
/// are one**, for a check that carries no facts itself. A plan that asks neither has none.
pub fn build_card_spans(d: &DeploymentData, q: usize, steps: &mut u64) -> (s: FactSpans)
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        spans_ok(*d, q as int, s),
{
    if find_rows_left(d, q, steps).len() == 0 && !compares_tables(d, q) {
        return FactSpans {
            rows: NestedLists::with_lists(0),
            left: Vec::new(),
            copied: find_copied_blocks(d, q, d.plans[q].units.len()),
        };
    }
    let ix = build_index(d, q, &Arc::new(SharedAnswers::new()), steps);
    build_fact_spans(d, q, &ix, steps)
}

/// **The spans of every fact that a read of plan `q` carries**, by its piece or by its unit's
/// start, and of those that a unit with one GPU's tokens asks. A fact is walked from its source on,
/// each unit once, up to the first that may write a word it reads.
pub fn build_fact_spans(
    d: &DeploymentData,
    q: usize,
    ix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (s: FactSpans)
    requires
        *ix matches Some(x) ==> index_ok(*d, q as int, x),
        q < d.plans@.len(),
        contracts_named(*d, q as int),
    ensures
        spans_ok(*d, q as int, s),
{
    let p = &d.plans[q];
    // Row 0 is the entry facts', row `u + 1` unit `u`'s. A plan of `usize::MAX` units would leave
    // its last unit without one.
    let n = p.units.len();
    let mut s = FactSpans {
        rows: NestedLists::with_lists(
            if n < usize::MAX {
                n + 1
            } else {
                n
            },
        ),
        left: find_rows_left(d, q, steps),
        copied: find_copied_blocks(d, q, n),
    };
    let mut h = p.hints.len();
    while h > 0
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int],
            contracts_named(*d, q as int),
            *ix matches Some(x) ==> index_ok(*d, q as int, x),
            spans_ok(*d, q as int, s),
            n == d.plans@[q as int].units@.len(),
            h <= p.hints@.len(),
        decreases h,
    {
        h -= 1;
        let (unit, port, guards, pieces) = match &p.hints[h] {
            ProofHint::Pieces { unit, port, guards, pieces } => (unit, port, guards, pieces),
        };
        let c = match unit {
            Some(u) => if u.0 < n as u64 {
                u.0 as usize
            } else {
                n
            },
            None => n,
        };
        if c < n && (by_window(guards.as_slice(), pieces.as_slice()) || pieces.len() == 1
            && names_by_word(&p.units[c], *port)) {
            add_start_facts(d, q, c, ix, &mut s, steps);
        }
        let mut k: usize = 0;
        while k < pieces.len()
            invariant
                q < d.plans@.len(),
                contracts_named(*d, q as int),
                *ix matches Some(x) ==> index_ok(*d, q as int, x),
                spans_ok(*d, q as int, s),
                c <= d.plans@[q as int].units@.len(),
                k <= pieces@.len(),
            decreases pieces@.len() - k,
        {
            let facts = &pieces[k].facts;
            let mut i: usize = 0;
            while i < facts.len()
                invariant
                    q < d.plans@.len(),
                    contracts_named(*d, q as int),
                    *ix matches Some(x) ==> index_ok(*d, q as int, x),
                    spans_ok(*d, q as int, s),
                    c <= d.plans@[q as int].units@.len(),
                    i <= facts@.len(),
                decreases facts@.len() - i,
            {
                add_span(d, q, c, ix, &facts[i], &mut s, steps);
                i += 1;
            }
            k += 1;
        }
    }
    add_card_facts(d, q, ix, &mut s, steps);
    if compares_tables(d, q) {
        add_copied_facts(d, q, ix, &mut s, steps);
    }
    s
}

} // verus!
