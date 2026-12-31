//! **Where a record's pick table lies, from the plan's exit facts, found once for each plan at
//! open** (`open_picks`). An exit fact that hands batch tokens to the host names output `pt[0]` by
//! its token index. If every token gives an output, that index is `pt[0]` itself. If only some do,
//! it is the pick table's word at entry `pt[0]`, read in the first rank's inbox. So the plan's own
//! exit facts say where the pick table is, and the table is written there for the batch
//! (`picks_match`). With both, the exit fact's index names the token of the `i`-th output at output
//! `i`.
//!
//! **An output is an exit fact of the batch tokens whose place no word names** (`placed_plain`). If
//! a word of the record names the place, the fact states what a kind of state leaves there, such as
//! a layer's state after the last step of a batched request. It names every batched request and not
//! the picks, so nothing is asked of its index here. Verified startup asks that exactly one kind of
//! the library leaves it (coral-runtime-execution, `opened_plans::left`). So a kind has no way to
//! take an output out of this check.
use super::record_picks::PicksAt;
use super::rows_param::param_of;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData, ViewData};
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::{asserts_den, PlanData},
    coral_plan_ir::facts::lin_c,
    coral_plan_verifier::output_fact::names_batch_token,
    super::rows_param::param_term,
    super::page_words::{lemma_buffer_word, table_word},
    coral_plan_ir::ids::BufferIx,
    coral_spec::execution::memory::{
        eval_affine, eval_linear, sum_strides, sum_terms, sum_words, var_val, Affine, Args,
        BufferId, DimId, Linear, Mem, MemAssert, Var, Word,
    },
    coral_spec::execution::plan_verifier::Deployment,
};

verus! {

/// `c + 1 * dim(0)`.
// verus-lint: allow(no-new-open-spec): a term the index forms are built of, compared whole
pub open spec fn dim0_plus_c(c: int) -> Linear {
    Linear { constant: c, terms: seq![(1int, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The token index of output `pt[0]`: the word of pick table `t` at entry `pt[0]`, with coefficient
/// 1 and nothing added.
// verus-lint: allow(no-new-open-spec): the one index form a picked exit fact has, compared whole
pub open spec fn picked_index(t: PicksAt) -> Affine {
    let w = Word {
        buffer: BufferId(t.at.buf as nat),
        index: dim0_plus_c(t.at.at as int),
        kind: t.kind.den(),
    };
    Affine { linear: lin_c(0), words: seq![(1int, w)] }
}

/// `c + item` at item `i`.
proof fn lemma_item_linear(args: Args, i: int, c: int)
    ensures
        eval_linear(args, seq![i], dim0_plus_c(c)) == Some(c + i),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let (ts, pt) = (seq![(1int, Var::Dim(DimId(0)))], seq![i]);
    assert(ts[0] == (1int, Var::Dim(DimId(0))) && pt.len() == 1 && pt[0] == i);
    assert(var_val(args, pt, ts[0].1) == Some(i));
    assert(1 * i == i);
}

/// The term `picked_index(t)` at item `i` is the table's entry `i`.
pub proof fn lemma_picked_word(m: Mem, args: Args, t: PicksAt, i: int)
    ensures
        eval_affine(m, args, seq![i], picked_index(t)) == table_word(m, args, t.at, t.kind, i),
{
    reveal_with_fuel(sum_words, 2);
    let a = picked_index(t);
    let l = dim0_plus_c(t.at.at as int);
    lemma_item_linear(args, i, t.at.at as int);
    lemma_buffer_word(m, args, seq![i], l, BufferIx(t.at.buf), t.kind, t.at.at + i);
    assert(eval_linear(args, seq![i], a.linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    assert(a.words.len() == 1 && a.words[0].0 == 1);
}

/// The token index of output `pt[0]` where there is no pick table: `pt[0]` itself, with no word.
// verus-lint: allow(no-new-open-spec): the one index form an exit fact without a pick table has, compared whole
pub open spec fn output_index() -> Affine {
    Affine { linear: dim0_plus_c(0), words: Seq::empty() }
}

/// The index that an exit fact of the batch tokens has, with pick table `picks` or without one.
// verus-lint: allow(no-new-open-spec): one case split over the two forms
pub open spec fn index_for(picks: Option<PicksAt>) -> Affine {
    match picks {
        Some(t) => picked_index(t),
        None => output_index(),
    }
}

/// No word says where the values lie that the fact states.
#[verifier::opaque]
pub open spec fn placed_plain(v: coral_spec::execution::memory::View) -> bool {
    forall|c: int| 0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).offset.words.len() == 0
}

/// Whether `placed_plain` holds.
pub fn check_placed_plain(v: &ViewData) -> (r: bool)
    ensures
        r == placed_plain(v.den()),
{
    let cs = &v.cells;
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            *cs == v.cells,
            c <= cs@.len(),
            forall|i: int| 0 <= i < c ==> (#[trigger] cs@[i]).offset.words@.len() == 0,
        decreases cs@.len() - c,
    {
        if !cs[c].offset.words.is_empty() {
            proof {
                reveal(ViewData::den);
                reveal(placed_plain);
                assert(v.den().cells[c as int].offset.words.len()
                    == cs@[c as int].offset.words@.len());
            }
            return false;
        }
        c += 1;
    }
    proof {
        reveal(ViewData::den);
        reveal(placed_plain);
        assert forall|i: int| 0 <= i < v.den().cells.len() implies (
        #[trigger] v.den().cells[i]).offset.words.len() == 0 by {
            assert(v.den().cells[i].offset.words.len() == cs@[i].offset.words@.len());
        }
    }
    true
}

/// Exit fact `a` has the index that `picks` gives, if its group is the batch tokens'
/// (`batch_token_group`) and no word names its place (`placed_plain`), whatever its element and pin
/// are. Without a pick table `every_step` is also set, so the record check asks that every step of
/// every batched request gives an output.
// verus-lint: allow(no-new-open-spec): one case split, unfolded by the index lemma's user
pub open spec fn exit_picked(a: MemAssert, picks: Option<PicksAt>, every_step: bool) -> bool {
    match a {
        MemAssert::Stores { view, target } => batch_token_group(target.group) && placed_plain(view)
            ==> target.index == index_for(picks) && (picks is None ==> every_step),
        _ => true,
    }
}

/// **Every exit fact of plan `q` whose group is the batch tokens', at a place that no word names,
/// takes its token index as `picks` says**: from the pick table's word at entry `pt[0]`, or, with
/// no pick table, as `pt[0]` itself, and then `every_step` is set. These are more facts than
/// `output_fact` finds: an output that the plan keeps on the GPU is one of them.
#[verifier::opaque]
pub open spec fn exits_picked(
    d: Deployment,
    q: int,
    picks: Option<PicksAt>,
    every_step: bool,
) -> bool {
    forall|x: int|
        0 <= x < d.plans[q].exit.len() ==> #[trigger] exit_picked(
            d.plans[q].exit[x],
            picks,
            every_step,
        )
}

/// The target's group is that of the batch tokens (-2). This is the part of `names_batch_token`
/// that decides which facts the index check is about.
// verus-lint: allow(no-new-open-spec): one field compared whole
pub open spec fn batch_token_group(g: Affine) -> bool {
    g == (Affine { linear: lin_c(-2), words: Seq::empty() })
}

/// Exit fact `a` has the index that `found` gives, if its group is the batch tokens' and no word
/// names its place. If nothing was found, there is no such fact.
// verus-lint: allow(no-new-open-spec): one case split, the open loop's invariant
pub open spec fn exit_seen(a: MemAssert, found: Option<Option<PicksAt>>) -> bool {
    match a {
        MemAssert::Stores { view, target } => batch_token_group(target.group) && placed_plain(view)
            ==> (found matches Some(p) && target.index == index_for(p)),
        _ => true,
    }
}

/// Whether `g` is the group of the batch tokens (`batch_token_group`).
pub fn batch_token_group_x(g: &AffineData) -> (r: bool)
    ensures
        r == batch_token_group(g.den()),
{
    let ghost d = g.den();
    assert(d.words.len() == g.words@.len() && d.linear.terms.len() == g.linear.terms@.len()
        && d.linear.stride_terms.len() == g.linear.stride_terms@.len());
    if g.words.is_empty() && g.linear.constant == -2 && g.linear.terms.is_empty()
        && g.linear.stride_terms.is_empty() {
        assert(d.words =~= Seq::empty() && d.linear.terms =~= Seq::empty() && d.linear.stride_terms
            =~= Seq::empty());
        true
    } else {
        false
    }
}

/// `l` is `1 * dim(0)` plus a constant, which it returns.
pub(super) fn dim0_plus(l: &LinearData) -> (r: Option<i64>)
    ensures
        r matches Some(c) ==> l.den() == dim0_plus_c(c as int),
{
    if l.terms.len() != 1 || !l.stride_terms.is_empty() || l.terms[0].0 != 1 {
        return None;
    }
    let d0 = match l.terms[0].1 {
        VarData::Dim(x) => x == 0,
        _ => false,
    };
    if !d0 {
        return None;
    }
    proof {
        assert(l.den().terms[0] == (1int, Var::Dim(DimId(0))));
        assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
        assert(l.den().stride_terms =~= Seq::empty());
    }
    Some(l.constant)
}

/// How many entries the pick table has: the upper end of parameter `p`, if bound 0 of the exit
/// fact's view is `1 * param(p)`.
fn most_entries(d: &DeploymentData, q: usize, v: &ViewData) -> (r: Option<u32>)
    requires
        q < d.plans@.len(),
{
    if v.bounds.is_empty() {
        return None;
    }
    let b = &v.bounds[0];
    if b.constant != 0 || b.terms.len() != 1 || !b.stride_terms.is_empty() || b.terms[0].0 != 1 {
        return None;
    }
    let p = match b.terms[0].1 {
        VarData::Param(p) => p.0,
        _ => return None,
    };
    let ps = &d.plans[q].frame.params;
    if p >= ps.len() as u64 {
        return None;
    }
    let hi = ps[p as usize].1;
    if hi < 0 || hi > u32::MAX as i64 {
        return None;
    }
    Some(hi as u32)
}

/// The form of index `ix`: `Some(Some(t))` when it is the word of a pick table `t` at entry
/// `pt[0]`, `Some(None)` when it is `pt[0]` itself, `None` when it is neither.
pub(super) fn index_form(ix: &AffineData, entries: Option<u32>) -> (r: Option<Option<PicksAt>>)
    ensures
        r matches Some(p) ==> ix.den() == index_for(p),
{
    let ghost d = ix.den();
    assert(d.words.len() == ix.words@.len());
    if ix.words.is_empty() {
        let c = dim0_plus(&ix.linear)?;
        if c != 0 {
            return None;
        }
        proof {
            assert(d.words =~= Seq::empty());
        }
        return Some(None);
    }
    if ix.words.len() != 1 || ix.words[0].0 != 1 || ix.linear.constant != 0
        || !ix.linear.terms.is_empty() || !ix.linear.stride_terms.is_empty() {
        return None;
    }
    let w = &ix.words[0].1;
    let at = dim0_plus(&w.index)?;
    let n = entries?;
    let t = PicksAt { at: TableAt { buf: w.buffer.0, at }, kind: w.kind, entries: n };
    proof {
        assert(d.linear.terms =~= Seq::empty() && d.linear.stride_terms =~= Seq::empty());
        assert(d.words[0] == (1int, w.den()));
        assert(d.words =~= picked_index(t).words);
    }
    Some(Some(t))
}

/// Whether `a` and `b` are the same pick table, or both none. The number of entries is not
/// compared.
fn same_picks(a: &Option<PicksAt>, b: &Option<PicksAt>) -> (r: bool)
    ensures
        r ==> index_for(*a) == index_for(*b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.at.buf == y.at.buf && x.at.at == y.at.at && same_kind(
            x.kind,
            y.kind,
        ),
        _ => false,
    }
}

/// Whether two kinds of words are the same.
fn same_kind(a: WordKindData, b: WordKindData) -> (r: bool)
    ensures
        r ==> a == b,
{
    matches!(
        (a, b),
        (WordKindData::U8, WordKindData::U8) | (WordKindData::U32, WordKindData::U32) | (WordKindData::I32, WordKindData::I32) | (
            WordKindData::U64,
            WordKindData::U64,
        ) | (WordKindData::I64, WordKindData::I64)
    )
}

/// If nothing was found so far, no exit fact was about the batch tokens. That stays true whatever
/// is found later.
proof fn lemma_seen_none(a: MemAssert, p: Option<PicksAt>)
    requires
        exit_seen(a, None),
    ensures
        exit_seen(a, Some(p)),
{
}

/// What `exit_seen` says with `found`, `exit_picked` says too, with `every_step` set when the one
/// form found is the token index itself.
proof fn lemma_seen_picked(a: MemAssert, found: Option<Option<PicksAt>>)
    requires
        exit_seen(a, found),
    ensures
        exit_picked(
            a,
            match found {
                Some(p) => p,
                None => None,
            },
            found == Some(None::<PicksAt>),
        ),
{
}

/// **The pick table of plan `q`, from its exit facts.** Every exit fact whose group is the batch
/// tokens', at a place that no word names, must take its token index as `pt[0]`, or as the word of
/// one pick table at entry `pt[0]`, the same table for all. The view's parameter for its first
/// bound gives the table's number of entries. Otherwise the answer is `None`, which the caller
/// refuses by name. The second part of the answer says whether every batch token is handed to the
/// host: there is such an exit fact and no pick table. A plan without such an exit fact hands none
/// and is not refused.
pub fn open_picks(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<
    (Option<PicksAt>, bool),
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Some((p, e)) ==> exits_picked(d.den(), q as int, p, e),
{
    let es = &d.plans[q].exit;
    let mut found: Option<Option<PicksAt>> = None;
    let mut x: usize = 0;
    proof {
        reveal(PlanData::den);
        assert(d.den().plans[q as int] == d.plans@[q as int].den());
        assert(d.den().plans[q as int].exit == asserts_den(es@));
    }
    while x < es.len()
        invariant
            q < d.plans@.len(),
            *es == d.plans@[q as int].exit,
            x <= es@.len(),
            d.den().plans[q as int].exit == asserts_den(es@),
            forall|y: int| 0 <= y < x ==> #[trigger] exit_seen(es@[y].den(), found),
        decreases es@.len() - x,
    {
        *steps = steps.saturating_add(1);
        if let AssertData::Stores { view, target } = &es[x] {
            if batch_token_group_x(&target.group) && check_placed_plain(view) {
                let p = index_form(&target.index, most_entries(d, q, view))?;
                match &found {
                    Some(f) => {
                        if !same_picks(f, &p) {
                            return None;
                        }
                    },
                    None => {
                        let ghost before = found;
                        found = Some(p);
                        proof {
                            assert forall|y: int| 0 <= y < x implies #[trigger] exit_seen(
                                es@[y].den(),
                                found,
                            ) by {
                                assert(exit_seen(es@[y].den(), before));
                                lemma_seen_none(es@[y].den(), p);
                            }
                        }
                    },
                }
                proof {
                    reveal(AssertData::den);
                    assert(exit_seen(es@[x as int].den(), found));
                }
            } else {
                proof {
                    reveal(AssertData::den);
                    assert(exit_seen(es@[x as int].den(), found));
                }
            }
        } else {
            proof {
                reveal(AssertData::den);
                assert(exit_seen(es@[x as int].den(), found));
            }
        }
        x += 1;
    }
    let (picks, every_step) = match found {
        Some(p) => (p, p.is_none()),
        None => (None, false),
    };
    proof {
        reveal(exits_picked);
        assert(every_step == (found == Some(None::<PicksAt>)));
        assert forall|y: int|
            0 <= y < d.den().plans[q as int].exit.len() implies #[trigger] exit_picked(
            d.den().plans[q as int].exit[y],
            picks,
            every_step,
        ) by {
            assert(exit_seen(es@[y].den(), found));
            lemma_seen_picked(es@[y].den(), found);
        }
    }
    Some((picks, every_step))
}

/// Exit fact `a`, if it names batch tokens at a place that no word names and there is a pick table,
/// bounds its outputs by the picks parameter `pp`: its coordinate `pt[0]` runs below `1 *
/// param(pp)`, the count of the table's entries in use.
#[verifier::opaque]
pub open spec fn exit_counted(a: MemAssert, picks: Option<PicksAt>, pp: Option<u64>) -> bool {
    match a {
        MemAssert::Stores { view, target } => names_batch_token(target) && placed_plain(view)
            && picks is Some ==> (pp matches Some(p) && view.bounds.len() > 0 && view.bounds[0]
            == param_term(p as nat)),
        _ => true,
    }
}

/// **Every exit fact of plan `q` that names batch tokens, at a place that no word names, counts its
/// outputs by the picks parameter `pp`** when there is a pick table. The record check asks that the
/// record's argument for it is the number of outputs that the batch gives.
#[verifier::opaque]
pub open spec fn exits_counted(
    d: Deployment,
    q: int,
    picks: Option<PicksAt>,
    pp: Option<u64>,
) -> bool {
    forall|x: int|
        0 <= x < d.plans[q].exit.len() ==> #[trigger] exit_counted(d.plans[q].exit[x], picks, pp)
}

/// The parameter that counts an exit fact's outputs: `p`, if bound 0 of its view is `1 * param(p)`.
fn count_param(v: &ViewData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> v.den().bounds.len() > 0 && v.den().bounds[0] == param_term(p as nat),
{
    if v.bounds.is_empty() {
        return None;
    }
    let p = param_of(&v.bounds[0])?;
    proof {
        reveal(ViewData::den);
        assert(v.den().bounds[0] == v.bounds@[0].den());
    }
    Some(p)
}

/// **The picks parameter of plan `q`.** With a pick table, every exit fact whose group is the batch
/// tokens', at a place that no word names, counts its outputs by one parameter; otherwise the
/// answer is `None`, which the caller refuses by name. Without a pick table there is no such
/// parameter.
pub fn open_count(d: &DeploymentData, q: usize, picks: &Option<PicksAt>) -> (r: Option<Option<u64>>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Some(pp) ==> exits_counted(d.den(), q as int, *picks, pp) && (pp is Some
            ==> picks is Some),
{
    let es = &d.plans[q].exit;
    proof {
        reveal(PlanData::den);
        assert(d.den().plans[q as int] == d.plans@[q as int].den());
        assert(d.den().plans[q as int].exit == asserts_den(es@));
    }
    if picks.is_none() {
        proof {
            reveal(exits_counted);
            reveal(exit_counted);
        }
        return Some(None);
    }
    let mut found: Option<u64> = None;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            q < d.plans@.len(),
            *es == d.plans@[q as int].exit,
            picks is Some,
            x <= es@.len(),
            d.den().plans[q as int].exit == asserts_den(es@),
            found is None ==> forall|y: int| 0 <= y < x ==> #[trigger] exit_unkeyed(es@[y].den()),
            found is Some ==> forall|y: int|
                0 <= y < x ==> #[trigger] exit_counted(es@[y].den(), *picks, found),
        decreases es@.len() - x,
    {
        if let AssertData::Stores { view, target } = &es[x] {
            if batch_token_group_x(&target.group) && check_placed_plain(view) {
                let p = count_param(view)?;
                if let Some(p0) = found {
                    if p0 != p {
                        return None;
                    }
                } else {
                    found = Some(p);
                    proof {
                        assert forall|y: int| 0 <= y < x implies #[trigger] exit_counted(
                            es@[y].den(),
                            *picks,
                            found,
                        ) by {
                            lemma_unkeyed_counted(es@[y].den(), *picks, found);
                        }
                    }
                }
                proof {
                    reveal(AssertData::den);
                    reveal(exit_counted);
                    assert(exit_counted(es@[x as int].den(), *picks, found));
                }
            } else {
                proof {
                    reveal(AssertData::den);
                    reveal(exit_unkeyed);
                    assert(exit_unkeyed(es@[x as int].den()));
                    lemma_unkeyed_counted(es@[x as int].den(), *picks, found);
                }
            }
        } else {
            proof {
                reveal(AssertData::den);
                reveal(exit_unkeyed);
                assert(exit_unkeyed(es@[x as int].den()));
                lemma_unkeyed_counted(es@[x as int].den(), *picks, found);
            }
        }
        x += 1;
    }
    proof {
        reveal(exits_counted);
        assert forall|y: int|
            0 <= y < d.den().plans[q as int].exit.len() implies #[trigger] exit_counted(
            d.den().plans[q as int].exit[y],
            *picks,
            found,
        ) by {
            if found is None {
                lemma_unkeyed_counted(es@[y].den(), *picks, found);
            }
        }
    }
    Some(found)
}

/// Exit fact `a` states no output: it does not name batch tokens, or a word names its place.
#[verifier::opaque]
pub open spec fn exit_unkeyed(a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => !(names_batch_token(target) && placed_plain(view)),
        _ => true,
    }
}

/// An exit fact that states no output is counted by any parameter.
proof fn lemma_unkeyed_counted(a: MemAssert, picks: Option<PicksAt>, pp: Option<u64>)
    requires
        exit_unkeyed(a),
    ensures
        exit_counted(a, picks, pp),
{
    reveal(exit_unkeyed);
    reveal(exit_counted);
}

} // verus!
