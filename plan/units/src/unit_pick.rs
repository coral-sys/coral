//! Terms of an item: the unit's own key and the names of its values, such as those of a gather,
//! which load the pick table's word `W[p]`. Each reads the item alone (`item_term`), and no event
//! of the unit writes a word that it loads (`key_kept`).
//!
//! Which value a name stands for is the run's to say, not this check's.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_analysis::coverage::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::evaluates::*;
use coral_plan_ir::facts::*;
use coral_plan_analysis::room::*;
use coral_plan_analysis::table_words::copy_terms;
use coral_plan_ir::terms::*;
use crate::words::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Term `a` reads the item alone, and no event of `es` writes a word it loads for an item below
/// `items`.
#[verifier::opaque]
pub open spec fn item_term(f: FrameData, es: Seq<EventData>, items: Linear, a: AffineData) -> bool {
    affine_dims_below(a.den(), 1) && offset_kept(f, es, a, seq![items])
}

/// **The unit's own key** `(group, index)` is made of such terms: `(-2, W[p])`.
// verus-lint: allow(no-new-open-spec): the conjunction of two opaque rules
pub open spec fn key_kept(f: FrameData, es: Seq<EventData>, items: Linear, b: BindingData) -> bool {
    item_term(f, es, items, b.item_group) && item_term(f, es, items, b.item_index)
}

// ---------------------------------------------------------------- A term that reads the item alone
proof fn lemma_words_prefix(m: Mem, args: Args, p: Point, q: Point, a: Affine, r: nat, n: nat)
    requires
        affine_dims_below(a, r),
        r <= p.len() && r <= q.len(),
        forall|d: int| 0 <= d < r ==> p[d] == #[trigger] q[d],
        n <= a.words.len(),
    ensures
        sum_words(m, args, p, a.words, n) == sum_words(m, args, q, a.words, n),
    decreases n,
{
    reveal_with_fuel(sum_words, 2);
    reveal(affine_dims_below);
    if n > 0 {
        lemma_words_prefix(m, args, p, q, a, r, (n - 1) as nat);
        let w = a.words[n - 1].1;
        lemma_linear_prefix(args, p, q, w.index, r);
        assert(word_value(m, args, p, w) == word_value(m, args, q, w)) by {
            reveal(word_value);
            reveal(word_addr);
        }
    }
}

/// Points that agree on the dimensions a term with index words reads give it one value.
pub proof fn lemma_affine_prefix(m: Mem, args: Args, p: Point, q: Point, a: Affine, r: nat)
    requires
        affine_dims_below(a, r),
        r <= p.len() && r <= q.len(),
        forall|d: int| 0 <= d < r ==> p[d] == #[trigger] q[d],
    ensures
        eval_affine(m, args, p, a) == eval_affine(m, args, q, a),
{
    assert(linear_dims_below(a.linear, r)) by {
        reveal(affine_dims_below);
    }
    lemma_linear_prefix(args, p, q, a.linear, r);
    lemma_words_prefix(m, args, p, q, a, r, a.words.len());
}

/// Item `i` is in the box of the items.
proof fn lemma_item_box(args: Args, items: Linear, i: int)
    requires
        linear_dims_below(items, 0),
        eval_linear(args, Seq::empty(), items) matches Some(n) && 0 <= i < n,
    ensures
        in_box(args, seq![i], 1, seq![items]),
        at_box(args, seq![i], seq![items]),
{
    lemma_linear_prefix(args, seq![i], Seq::empty(), items, 0);
    reveal(in_box);
    assert(seq![items][0] == items);
}

// ---------------------------------------------------------------- The guards hold
// ---------------------------------------------------------------- No event writes a word the port
// or a name loads
/// **No event of the unit writes a word that an item term loads**, for any item.
pub proof fn lemma_item_term_quiet(
    a: FrameArgs,
    mj: Mem,
    es: Seq<EventData>,
    j: int,
    items: Linear,
    t: AffineData,
    i: int,
)
    requires
        a.ok(),
        item_term(a.f, es, items, t),
        linear_dims_below(items, 0),
        eval_linear(a.args, Seq::empty(), items) matches Some(n) && 0 <= i < n,
        0 <= j < es.len(),
        ints_hold(es[j].den().int_pre, mj, a.args),
    ensures
        affine_reads(a.args, seq![i], t.den()).disjoint(
            views_write_bytes(mj, a.args, es[j].den().writes),
        ),
{
    reveal(item_term);
    let ws = views_write_bytes(mj, a.args, es[j].den().writes);
    lemma_item_box(a.args, items, i);
    assert forall|x: Addr| #[trigger]
        affine_reads(a.args, seq![i], t.den()).contains(x) implies !ws.contains(x) by {
        lemma_offset_words(a, es, t, seq![items], seq![i], x);
        let b = choose|b: u64| #[trigger] unwritten(a.f, es, b) && a.bytes(b).contains(x);
        lemma_unwritten_missed(a, mj, es, j, b, x);
    }
}

/// The box of the items, one coordinate. A bound with runtime strides is no item count here.
fn item_box(items: &LinearData) -> (r: Option<Vec<LinearData>>)
    ensures
        r matches Some(bs) ==> linears_den(bs@) == seq![items.den()],
{
    if !items.stride_terms.is_empty() {
        return None;
    }
    let l = LinearData {
        constant: items.constant,
        terms: copy_terms(&items.terms),
        stride_terms: Vec::new(),
    };
    let bs: Vec<LinearData> = vec![l];
    proof {
        assert(l.den().terms =~= items.den().terms) by {
            assert forall|x: int| 0 <= x < l.den().terms.len() implies l.den().terms[x]
                == items.den().terms[x] by {
                assert(l.den().terms[x] == (l.terms@[x].0 as int, l.terms@[x].1.den()));
                assert(items.den().terms[x] == (items.terms@[x].0 as int, items.terms@[x].1.den()));
            }
        }
        assert(l.den().stride_terms =~= items.den().stride_terms);
        assert(linears_den(bs@) =~= seq![items.den()]);
    }
    Some(bs)
}

/// `item_term`, soundly.
fn check_item_term(
    f: &FrameData,
    es: &Vec<EventData>,
    items: &LinearData,
    a: &AffineData,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> item_term(*f, es@, items.den(), *a),
{
    let bs = match item_box(items) {
        Some(bs) => bs,
        None => return false,
    };
    if !affine_below(a, 1) || !check_offset_kept(f, es, a, &bs, seen, steps) {
        return false;
    }
    proof {
        reveal(item_term);
    }
    true
}

/// `key_kept`, soundly. `seen`: what was found of the unit's writes.
pub fn check_key_kept(
    f: &FrameData,
    es: &Vec<EventData>,
    items: &LinearData,
    b: &BindingData,
    seen: &mut WritesSeen,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(seen).right(*f, es@),
    ensures
        final(seen).right(*f, es@),
        ok ==> key_kept(*f, es@, items.den(), *b),
{
    check_item_term(f, es, items, &b.item_group, seen, steps) && check_item_term(
        f,
        es,
        items,
        &b.item_index,
        seen,
        steps,
    )
}

} // verus!
