//! **The two names of a token, shown in one GPU's tables and read in another's.** Where each GPU
//! works on its own tokens of the step, it reads a copy of the step's tables of its own, and names
//! what it reads by them. The link between `(-2, t)` and position `j` of request `s` speaks of such
//! a table (`starts[s]`, `starts[s + 1]`, `lens[s]`), and one unit whose items are all tokens of
//! the step shows it, in the tables that this unit reads (`own_name`). The copies are one table
//! (`card_rows::same_tables`), so the link holds in each GPU's.
//!
//! **The link is always the whole one.** One GPU's own tokens are not enough for its reads: a read
//! of token `t` meets the rows that this step wrote for the tokens before `t` of the same request,
//! the link is asked at the token that wrote the row, and a request that lies over two GPUs has
//! such a token on the GPU before. So a plan without a unit that names every token of the step is
//! refused.
//!
//! - Each table word of the link is asked, over the whole box of the link (`word_there`): a word
//!   past the length that was copied, or of a buffer that is none of the two, is not taken for the
//!   same.
//! - They are the same **where the link is asked**, a unit's start or the plan's end, and not where
//!   the unit that shows it stands: a table that was written again in between is refused.
//! - The link in the other tables is asked in full, by the rules that there are without this one
//!   (`own_name_end::check_link_known`).
use crate::card_rows::same_tables::{check_same_words, words_copied};
#[cfg(verus_keep_ghost)]
use crate::card_rows::same_tables::{lemma_same_words, same_words};
use crate::kept_links::LinkAsked;
use crate::own_name_end::{check_link_before, check_link_known};
#[cfg(verus_keep_ghost)]
use crate::own_name::links_ready;
use crate::reach_values::*;
use crate::values_index::WriterIndex;
use crate::values_pieces::{copy_affine, copy_linears, ReadAt};
#[cfg(verus_keep_ghost)]
use crate::{
    fact_spans::spans_ok,
    values_index::{index_ok, lemma_index_links},
    values_src::contracts_named,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{lemma_const_at, params_in, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_analysis::word_range::check_index_below;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::word_range::index_below;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::{Env, EvaluationContext};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The link in the other tables
/// The word, in buffer `b2` where it was in `b`.
// verus-lint: allow(no-new-open-spec): one field changed
pub open spec fn word_in(w: Word, b: BufferId, b2: BufferId) -> Word {
    if w.buffer == b {
        Word { buffer: b2, ..w }
    } else {
        w
    }
}

/// The term with each word of buffer `b` in `b2`.
// verus-lint: allow(no-new-open-spec): `word_in` of each word
pub open spec fn term_in(a: Affine, b: BufferId, b2: BufferId) -> Affine {
    Affine {
        linear: a.linear,
        words: Seq::new(a.words.len(), |k: int| (a.words[k].0, word_in(a.words[k].1, b, b2))),
    }
}

/// **The link in other tables**: each word of buffer `b` in `b2`.
// verus-lint: allow(no-new-open-spec): `term_in` of each term
pub open spec fn link_in(l: NameLink, b: BufferId, b2: BufferId) -> NameLink {
    NameLink {
        bounds: l.bounds,
        guards: Seq::new(l.guards.len(), |k: int| term_in(l.guards[k], b, b2)),
        from: (term_in(l.from.0, b, b2), term_in(l.from.1, b, b2)),
        to: (term_in(l.to.0, b, b2), term_in(l.to.1, b, b2)),
    }
}

/// The word is one of the first `words` 32-bit words of its buffer at every point of the box `bs`,
/// if its buffer is `b`.
// verus-lint: allow(no-new-open-spec): a kind and a range
pub open spec fn word_there(
    ps: Seq<Ivl>,
    w: Word,
    b: BufferId,
    words: int,
    bs: Seq<Linear>,
) -> bool {
    w.buffer == b ==> w.kind == WordKind::I32 && index_below(ps, w.index, lin_c(words), bs)
}

/// So is each word of the term.
#[verifier::opaque]
pub open spec fn term_there(
    ps: Seq<Ivl>,
    a: Affine,
    b: BufferId,
    words: int,
    bs: Seq<Linear>,
) -> bool {
    forall|k: int|
        0 <= k < a.words.len() ==> word_there(ps, (#[trigger] a.words[k]).1, b, words, bs)
}

/// And each word of the link's terms.
#[verifier::opaque]
pub open spec fn link_there(ps: Seq<Ivl>, l: NameLink, b: BufferId, words: int) -> bool {
    let bs = l.bounds;
    &&& forall|k: int|
        0 <= k < l.guards.len() ==> term_there(ps, #[trigger] l.guards[k], b, words, bs)
    &&& term_there(ps, l.from.0, b, words, bs) && term_there(ps, l.from.1, b, words, bs)
    &&& term_there(ps, l.to.0, b, words, bs) && term_there(ps, l.to.1, b, words, bs)
}

// ---------------------------------------------------------------- It is the same link
/// One invocation, and where its link is asked: `mem_at(st, c)`.
ghost struct Asked {
    d: Deployment,
    w: EvaluationContext,
    st: PlanInvocation,
    env: Env,
    c: int,
}

impl Asked {
    spec fn premises(self) -> bool {
        &&& reaching_defs_int_ok(self.d) && reach_premises(self.d, self.w, self.st, self.env)
        &&& 0 <= self.c <= self.st.units.len()
    }

    spec fn m(self) -> Mem {
        mem_at(self.st, self.c)
    }
}

/// A word of the box has one value in both buffers.
proof fn lemma_word_in(
    h: Asked,
    ps: Seq<Ivl>,
    w: Word,
    bb: (BufferId, BufferId),
    words: int,
    bs: Seq<Linear>,
    pt: Point,
)
    requires
        h.premises() && params_in(h.st.args, ps) && at_box(h.st.args, pt, bs),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        word_there(ps, w, bb.0, words, bs),
    ensures
        word_value(h.m(), h.st.args, pt, word_in(w, bb.0, bb.1)) == word_value(
            h.m(),
            h.st.args,
            pt,
            w,
        ),
{
    if w.buffer == bb.0 {
        let args = h.st.args;
        lemma_const_at(args, pt, words);
        let i = eval_linear(args, pt, w.index)->Some_0;
        assert(eval_linear(args, pt, w.index) == Some(i) && 0 <= i < words) by {
            reveal(index_below);
            assert(eval_linear(args, pt, lin_c(words)) == Some(words));
        }
        lemma_events_ran(h.w, h.d, h.st, h.env);
        lemma_same_words(h.d, h.st, h.c, bb, words, (pt, w.index, i));
        assert(w == Word { buffer: bb.0, index: w.index, kind: WordKind::I32 });
    }
}

/// So have the first `n` words of a term together.
proof fn lemma_words_in(
    h: Asked,
    ps: Seq<Ivl>,
    a: Affine,
    bb: (BufferId, BufferId),
    words: int,
    bs: Seq<Linear>,
    (pt, n): (Point, nat),
)
    requires
        h.premises() && params_in(h.st.args, ps) && at_box(h.st.args, pt, bs),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        term_there(ps, a, bb.0, words, bs) && n <= a.words.len(),
    ensures
        sum_words(h.m(), h.st.args, pt, term_in(a, bb.0, bb.1).words, n) == sum_words(
            h.m(),
            h.st.args,
            pt,
            a.words,
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_words_in(h, ps, a, bb, words, bs, (pt, (n - 1) as nat));
        assert(word_there(ps, a.words[n - 1].1, bb.0, words, bs)) by {
            reveal(term_there);
        }
        lemma_word_in(h, ps, a.words[n - 1].1, bb, words, bs, pt);
    }
}

/// And so has the term.
proof fn lemma_term_in(
    h: Asked,
    ps: Seq<Ivl>,
    a: Affine,
    bb: (BufferId, BufferId),
    words: int,
    bs: Seq<Linear>,
    pt: Point,
)
    requires
        h.premises() && params_in(h.st.args, ps) && at_box(h.st.args, pt, bs),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        term_there(ps, a, bb.0, words, bs),
    ensures
        eval_affine(h.m(), h.st.args, pt, term_in(a, bb.0, bb.1)) == eval_affine(
            h.m(),
            h.st.args,
            pt,
            a,
        ),
{
    lemma_words_in(h, ps, a, bb, words, bs, (pt, a.words.len()));
}

/// Guards that hold in the one buffer hold in the other.
proof fn lemma_guards_in(
    h: Asked,
    ps: Seq<Ivl>,
    l: NameLink,
    bb: (BufferId, BufferId),
    words: int,
    pt: Point,
)
    requires
        h.premises() && params_in(h.st.args, ps) && at_box(h.st.args, pt, l.bounds),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        link_there(ps, l, bb.0, words),
        guards_hold(h.m(), h.st.args, pt, l.guards),
    ensures
        guards_hold(h.m(), h.st.args, pt, link_in(l, bb.0, bb.1).guards),
{
    hide(eval_affine);
    hide(reach_premises);
    let (m, args, gs) = (h.m(), h.st.args, link_in(l, bb.0, bb.1).guards);
    assert forall|k: int|
        #![trigger eval_affine(m, args, pt, gs[k])]
        0 <= k < gs.len() implies match eval_affine(m, args, pt, gs[k]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(term_there(ps, l.guards[k], bb.0, words, l.bounds)) by {
            reveal(link_there);
        }
        lemma_term_in(h, ps, l.guards[k], bb, words, l.bounds, pt);
        assert(gs[k] == term_in(l.guards[k], bb.0, bb.1));
        assert(eval_affine(m, args, pt, l.guards[k]) is Some);
    }
}

/// Each of the four key terms has one value in both buffers.
proof fn lemma_keys_in(
    h: Asked,
    ps: Seq<Ivl>,
    l: NameLink,
    bb: (BufferId, BufferId),
    words: int,
    pt: Point,
)
    requires
        h.premises() && params_in(h.st.args, ps) && at_box(h.st.args, pt, l.bounds),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        link_there(ps, l, bb.0, words),
    ensures
        ({
            let (m, args, l2) = (h.m(), h.st.args, link_in(l, bb.0, bb.1));
            &&& eval_affine(m, args, pt, l2.from.0) == eval_affine(m, args, pt, l.from.0)
            &&& eval_affine(m, args, pt, l2.from.1) == eval_affine(m, args, pt, l.from.1)
            &&& eval_affine(m, args, pt, l2.to.0) == eval_affine(m, args, pt, l.to.0)
            &&& eval_affine(m, args, pt, l2.to.1) == eval_affine(m, args, pt, l.to.1)
        }),
{
    let bs = l.bounds;
    assert(term_there(ps, l.from.0, bb.0, words, bs) && term_there(ps, l.from.1, bb.0, words, bs)
        && term_there(ps, l.to.0, bb.0, words, bs) && term_there(ps, l.to.1, bb.0, words, bs)) by {
        reveal(link_there);
    }
    lemma_term_in(h, ps, l.from.0, bb, words, bs, pt);
    lemma_term_in(h, ps, l.from.1, bb, words, bs, pt);
    lemma_term_in(h, ps, l.to.0, bb, words, bs, pt);
    lemma_term_in(h, ps, l.to.1, bb, words, bs, pt);
}

/// The link at one point: what it says in the one buffer it says in the other.
proof fn lemma_link_in_at(
    h: Asked,
    ps: Seq<Ivl>,
    l: NameLink,
    bb: (BufferId, BufferId),
    words: int,
    pt: Point,
)
    requires
        h.premises() && params_in(h.st.args, ps),
        same_words(h.d, h.st.plan, h.c, bb.0, bb.1, words),
        link_there(ps, l, bb.0, words),
        link_holds(link_in(l, bb.0, bb.1), h.m(), h.st.args, h.st.names),
        in_box(h.st.args, pt, l.bounds.len(), l.bounds),
        guards_hold(h.m(), h.st.args, pt, l.guards),
    ensures
        link_at(l, h.m(), h.st.args, h.st.names, pt),
{
    hide(eval_affine);
    hide(guards_hold);
    hide(reach_premises);
    let (m, args, l2) = (h.m(), h.st.args, link_in(l, bb.0, bb.1));
    assert(at_box(args, pt, l.bounds));
    lemma_guards_in(h, ps, l, bb, words, pt);
    lemma_keys_in(h, ps, l, bb, words, pt);
    assert(in_box(args, pt, l2.bounds.len(), l2.bounds));
    assert(link_at(l2, m, args, h.st.names, pt)) by {
        reveal(link_holds);
    }
    reveal(link_at);
}

/// **A link that holds in the one buffer holds in the other**, before unit `c` or at the plan's
/// end: the buffers have the same words there, and the link reads none behind them.
pub proof fn lemma_links_in(
    d: Deployment,
    q: nat,
    c: int,
    f: FrameData,
    l: NameLink,
    bb: (BufferId, BufferId),
    words: int,
)
    requires
        reaching_defs_int_ok(d) && q < d.plans.len() && d.plans[q as int].frame == f.den(),
        0 <= c <= d.plans[q as int].units.len(),
        same_words(d, q, c, bb.0, bb.1, words),
        link_there(f.params@, l, bb.0, words),
        links_ok(d, q, c, link_in(l, bb.0, bb.1)),
    ensures
        links_ok(d, q, c, l),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies link_holds(
        l,
        mem_at(st, c),
        st.args,
        st.names,
    ) by {
        let h = Asked { d, w, st, env, c };
        lemma_events_ran(w, d, st, env);
        lemma_frame_params(d, q, st.args, f);
        assert(link_holds(link_in(l, bb.0, bb.1), h.m(), st.args, st.names)) by {
            reveal(links_ok);
        }
        assert forall|pt: Point| #[trigger]
            in_box(st.args, pt, l.bounds.len(), l.bounds) && guards_hold(
                h.m(),
                st.args,
                pt,
                l.guards,
            ) implies link_at(l, h.m(), st.args, st.names, pt) by {
            lemma_link_in_at(h, f.params@, l, bb, words, pt);
        }
        reveal(link_holds);
    }
    reveal(links_ok);
}

/// The same of the plan's data.
proof fn lemma_shown_in(
    dx: DeploymentData,
    at: (int, int),
    l: NameLink,
    bb: (BufferId, BufferId),
    words: int,
)
    requires
        reaching_defs_int_ok(dx.den()) && 0 <= at.0 < dx.plans@.len(),
        0 <= at.1 <= dx.plans@[at.0].units@.len(),
        same_words(dx.den(), at.0 as nat, at.1, bb.0, bb.1, words),
        link_there(dx.plans@[at.0].frame.params@, l, bb.0, words),
        links_ok(dx.den(), at.0 as nat, at.1, link_in(l, bb.0, bb.1)),
    ensures
        links_ok(dx.den(), at.0 as nat, at.1, l),
{
    let (d, p) = (dx.den(), dx.plans@[at.0]);
    assert(d.plans.len() == dx.plans@.len() && d.plans[at.0].units.len() == p.units@.len()
        && d.plans[at.0].frame == p.frame.den()) by {
        reveal(PlanData::den);
    }
    lemma_links_in(d, at.0 as nat, at.1, p.frame, l, bb, words);
}

// ---------------------------------------------------------------- The check
/// The buffer, as the core names it.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn buffer_id(b: BufferIx) -> BufferId {
    BufferId(b.0 as nat)
}

/// `lin_c`, as plan data.
fn const_linear(c: i64) -> (r: LinearData)
    ensures
        r.den() == lin_c(c as int),
{
    let r = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(r.den().terms =~= lin_c(c as int).terms);
        assert(r.den().stride_terms =~= lin_c(c as int).stride_terms);
    }
    r
}

/// `term_in`, as plan data.
fn write_term_in(a: &AffineData, b: BufferIx, b2: BufferIx) -> (r: AffineData)
    ensures
        r.den() == term_in(a.den(), buffer_id(b), buffer_id(b2)),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len() && words@.len() == k,
            forall|i: int|
                0 <= i < k ==> ((#[trigger] words@[i]).0 as int, words@[i].1.den()) == term_in(
                    a.den(),
                    buffer_id(b),
                    buffer_id(b2),
                ).words[i],
        decreases a.words@.len() - k,
    {
        let w = &a.words[k].1;
        let buffer = if w.buffer.0 == b.0 {
            b2
        } else {
            w.buffer
        };
        words.push((a.words[k].0, WordData { buffer, index: copy_linear(&w.index), kind: w.kind }));
        proof {
            assert(a.den().words[k as int] == (
                a.words@[k as int].0 as int,
                a.words@[k as int].1.den(),
            ));
        }
        k += 1;
    }
    let r = AffineData { linear: copy_linear(&a.linear), words };
    proof {
        assert(r.den().words =~= term_in(a.den(), buffer_id(b), buffer_id(b2)).words);
    }
    r
}

/// `link_in`, as plan data.
fn write_link_in(l: &NameLinkData, b: BufferIx, b2: BufferIx) -> (r: NameLinkData)
    ensures
        r.den() == link_in(l.den(), buffer_id(b), buffer_id(b2)),
{
    let mut guards: Vec<AffineData> = Vec::new();
    let mut k: usize = 0;
    while k < l.guards.len()
        invariant
            k <= l.guards@.len() && guards@.len() == k,
            forall|i: int|
                0 <= i < k ==> (#[trigger] guards@[i]).den() == term_in(
                    l.guards@[i].den(),
                    buffer_id(b),
                    buffer_id(b2),
                ),
        decreases l.guards@.len() - k,
    {
        guards.push(write_term_in(&l.guards[k], b, b2));
        k += 1;
    }
    let r = NameLinkData {
        bounds: copy_linears(&l.bounds),
        guards,
        from: (write_term_in(&l.from.0, b, b2), write_term_in(&l.from.1, b, b2)),
        to: (write_term_in(&l.to.0, b, b2), write_term_in(&l.to.1, b, b2)),
    };
    proof {
        assert(r.den().bounds =~= l.den().bounds);
        assert(r.den().guards =~= link_in(l.den(), buffer_id(b), buffer_id(b2)).guards);
    }
    r
}

/// `term_there`, soundly.
fn check_term_there(
    ps: &Vec<(i64, i64)>,
    a: &AffineData,
    b: BufferIx,
    words: i64,
    bs: &Vec<LinearData>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> term_there(ps@, a.den(), buffer_id(b), words as int, linears_den(bs@)),
{
    let end = const_linear(words);
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len() && end.den() == lin_c(words as int),
            forall|i: int|
                0 <= i < k ==> word_there(
                    ps@,
                    (#[trigger] a.words@[i]).1.den(),
                    buffer_id(b),
                    words as int,
                    linears_den(bs@),
                ),
        decreases a.words@.len() - k,
    {
        *steps = steps.saturating_add(1);
        let w = &a.words[k].1;
        if w.buffer.0 == b.0 && (!matches!(w.kind, WordKindData::I32) || !check_index_below(
            ps,
            &w.index,
            &end,
            bs,
        )) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(term_there);
        assert forall|i: int| 0 <= i < a.den().words.len() implies word_there(
            ps@,
            (#[trigger] a.den().words[i]).1,
            buffer_id(b),
            words as int,
            linears_den(bs@),
        ) by {
            assert(a.den().words[i].1 == a.words@[i].1.den());
        }
    }
    true
}

/// `link_there`, soundly.
fn check_link_there(
    ps: &Vec<(i64, i64)>,
    l: &NameLinkData,
    b: BufferIx,
    words: i64,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> link_there(ps@, l.den(), buffer_id(b), words as int),
{
    let bs = &l.bounds;
    let mut k: usize = 0;
    while k < l.guards.len()
        invariant
            k <= l.guards@.len() && bs == &l.bounds,
            forall|i: int|
                0 <= i < k ==> term_there(
                    ps@,
                    (#[trigger] l.guards@[i]).den(),
                    buffer_id(b),
                    words as int,
                    linears_den(bs@),
                ),
        decreases l.guards@.len() - k,
    {
        if !check_term_there(ps, &l.guards[k], b, words, bs, steps) {
            return false;
        }
        k += 1;
    }
    let r = check_term_there(ps, &l.from.0, b, words, bs, steps) && check_term_there(
        ps,
        &l.from.1,
        b,
        words,
        bs,
        steps,
    ) && check_term_there(ps, &l.to.0, b, words, bs, steps) && check_term_there(
        ps,
        &l.to.1,
        b,
        words,
        bs,
        steps,
    );
    proof {
        reveal(link_there);
        assert forall|i: int| 0 <= i < l.den().guards.len() implies term_there(
            ps@,
            #[trigger] l.den().guards[i],
            buffer_id(b),
            words as int,
            l.den().bounds,
        ) by {
            assert(l.den().guards[i] == l.guards@[i].den());
        }
    }
    r
}

/// The buffer of the link's tables: that of the first word that it reads.
fn table_of(l: &NameLinkData) -> (r: Option<BufferIx>) {
    if l.guards.is_empty() || l.guards[0].words.is_empty() {
        return None;
    }
    Some(l.guards[0].words[0].1.buffer)
}

/// `check_link_in_tables`, asked of the units and of the copies that the plan has made where the
/// read stands: it is dear.
pub(crate) fn find_link_in_tables(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    let (q, c) = (rd.q, rd.c);
    let Some(b) = table_of(l) else {
        return false;
    };
    let copied = rd.spans.copied();
    let own = words_copied(copied, c, b.0);
    if own == 0 {
        return false;
    }
    let mut i: usize = 0;
    // No invariant beside the arguments': each yes proves its facts from the buffer it stands at.
    // The copies stand in the units' order, so those before the reader come first.
    while i < copied.len() && copied[i].unit < c as u64
        invariant
            q == rd.q && c == rd.c && q < d.plans@.len(),
            contracts_named(*d, q as int),
            links_ready(*d, *rd.ns),
            c <= d.plans@[q as int].units@.len(),
            spans_ok(*d, q as int, *rd.spans),
            *wix matches Some(x) ==> index_ok(*d, q as int, x),
        decreases copied@.len() - i,
    {
        *steps = steps.saturating_add(1);
        // The words that both copies have.
        let (b2, words) = (
            copied[i].to,
            if copied[i].words < own {
                copied[i].words
            } else {
                own
            },
        );
        i += 1;
        if b2 == b.0 || words > i64::MAX as u64 || !check_same_words(
            d,
            q,
            c,
            (b.0, b2),
            words,
            rd.spans,
            steps,
        ) || !check_link_there(&d.plans[q].frame.params, l, b, words as i64, steps) {
            continue;
        }
        let l2 = write_link_in(l, b, BufferIx(b2));
        if check_link_known(d, rd, &l2, wix, steps) {
            proof {
                if reaching_defs_int_ok(d.den()) {
                    lemma_shown_in(
                        *d,
                        (q as int, c as int),
                        l.den(),
                        (buffer_id(b), buffer_id(BufferIx(b2))),
                        words as int,
                    );
                }
            }
            return true;
        }
    }
    false
}

/// The same at the plan's end, each link once a plan: a plan reads a few links in every layer.
fn link_in_tables_at_end(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(
            d.den(),
            rd.q as nat,
            d.plans@[rd.q as int].units@.len() as int,
            l.den(),
        ),
{
    let q = rd.q;
    let end = ReadAt { q, c: d.plans[q].units.len(), at: (None, 0), ns: rd.ns, spans: rd.spans };
    let Some(ix) = wix else {
        return find_link_in_tables(d, &end, l, wix, steps);
    };
    proof {
        lemma_index_links(*d, q as int, *ix);
    }
    if let Some(told) = ix.links.told(LinkAsked::InOthers, Ghost(*d), Ghost(q as int), l, steps) {
        return told;
    }
    let r = find_link_in_tables(d, &end, l, wix, steps);
    ix.links.keep(LinkAsked::InOthers, Ghost(*d), Ghost(q as int), l, r);
    r
}

/// **The check of a name link in another GPU's tables**, sound (`links_ok`): a buffer that the plan
/// filled has the same words as the link's, and in that buffer a unit of the plan shows it. It is
/// asked at the plan's end, once a plan, and carried from there to the read. Where a later unit
/// writes the tables again that says no, and [`find_link_in_tables`] is asked at the read itself.
pub(crate) fn check_link_in_tables(
    d: &DeploymentData,
    rd: &ReadAt,
    l: &NameLinkData,
    wix: &Option<WriterIndex>,
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        links_ready(*d, *rd.ns),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
        *wix matches Some(x) ==> index_ok(*d, rd.q as int, x),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), rd.q as nat, rd.c as int, l.den()),
{
    let at_end = link_in_tables_at_end(d, rd, l, wix, steps);
    if rd.c >= d.plans[rd.q].units.len() {
        return at_end;
    }
    at_end && check_link_before(d, rd.ns, rd.q, wix, rd.c, l, steps)
}

} // verus!
