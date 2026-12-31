//! Counts and lengths of a unit, at every argument in the plan's frame: the item count, each port's
//! member count and each element bound are defined and not negative
//! (`execution::kernel_contract::counts_defined`), and every body value and every port member has
//! exactly the length the graph gives its node. The lengths come as one number per body node (`bl`)
//! and per port (`pl`).
//!
//! Counts read from memory (an accept count, a dispatch count) are refused here: their bounds need
//! the integer facts that reach the unit, which the forward pass supplies.
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A term with no memory words is its linear part.
proof fn lemma_no_words(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == eval_linear(args, pt, a.linear),
{
    reveal(sum_words);
}

// ---------------------------------------------------------------- Statements
/// The item count lies in `n`, and is not negative.
// verus-lint: allow(no-new-open-spec): one line about the item count, which every length lemma reads
pub open spec fn items_in(k: KernelContract, args: Args, m: Mem, n: Ivl) -> bool {
    n.0 >= 0 && val_in(eval_affine(m, args, Seq::empty(), k.items), n)
}

/// A port (or an output seen as one): every item's member count is defined and not negative, and
/// every member's element bound is `len`.
#[verifier::opaque]
pub open spec fn port_lens_ok(k: KernelContract, args: Args, m: Mem, p: Port, len: u64) -> bool {
    &&& forall|i: int| 0 <= i < item_count(m, args, k) ==> #[trigger] members_defined(m, args, p, i)
    &&& forall|i: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= j < member_count(m, args, p, i)
            ==> #[trigger] member_len_defined(args, p.view, i, j) && member_len(args, p.view, i, j)
            == len
}

/// The same, of one member.
pub proof fn lemma_len_of_member(
    k: KernelContract,
    args: Args,
    m: Mem,
    p: Port,
    len: u64,
    i: int,
    j: int,
)
    requires
        port_lens_ok(k, args, m, p, len),
        0 <= i < item_count(m, args, k) && 0 <= j < member_count(m, args, p, i),
    ensures
        member_len_defined(args, p.view, i, j) && member_len(args, p.view, i, j) == len,
{
    reveal(port_lens_ok);
}

/// Body node `bi`'s declared length is `len` for every item.
#[verifier::opaque]
pub open spec fn body_lens_ok(k: KernelContract, args: Args, m: Mem, bi: int, len: u64) -> bool {
    forall|i: int|
        0 <= i < item_count(m, args, k) ==> #[trigger] body_len(m, args, k, i, bi) == Some(
            len as int,
        )
}

proof fn lemma_item_point(args: Args, ps: Seq<Ivl>, n: Ivl, ds: Seq<Ivl>, i: int)
    requires
        params_in(args, ps),
        ds.len() == 1,
        ds[0].0 == 0,
        ds[0].1 == n.1 - 1,
        0 <= i < n.1,
    ensures
        in_ranges(args, seq![i], ps, ds),
{
    reveal(in_ranges);
    let pt = seq![i];
    assert(pt.len() == 1);
    assert(pt[0] == i);
    assert forall|d: int| 0 <= d < ds.len() implies within(#[trigger] pt[d], ds[d]) by {
        assert(d == 0);
    }
}

proof fn lemma_member_point(args: Args, ps: Seq<Ivl>, ds: Seq<Ivl>, i: int, j: int)
    requires
        params_in(args, ps),
        ds.len() == 2,
        within(i, ds[0]),
        within(j, ds[1]),
    ensures
        in_ranges(args, seq![i, j], ps, ds),
{
    reveal(in_ranges);
    let pt = seq![i, j];
    assert(pt.len() == 2 && pt[0] == i && pt[1] == j);
    assert forall|d: int| 0 <= d < ds.len() implies within(#[trigger] pt[d], ds[d]) by {
        assert(d == 0 || d == 1);
    }
}

// ---------------------------------------------------------------- At every argument in the frame
/// `body_lens_ok` at every memory and every argument in range.
#[verifier::opaque]
pub open spec fn body_always(k: KernelContract, ps: Seq<Ivl>, n: Ivl, bi: int, len: u64) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        params_in(args, ps) && #[trigger] items_in(k, args, m, n) ==> body_lens_ok(
            k,
            args,
            m,
            bi,
            len,
        )
}

/// The item count lies in `n` at every memory and every argument in range.
#[verifier::opaque]
pub open spec fn items_always(k: KernelContract, ps: Seq<Ivl>, n: Ivl) -> bool {
    forall|m: Mem, args: Args| #[trigger] params_in(args, ps) ==> #[trigger] items_in(k, args, m, n)
}

/// `a` lies in `r` at every memory, argument and point in range.
#[verifier::opaque]
pub open spec fn affine_in(a: Affine, ps: Seq<Ivl>, ds: Seq<Ivl>, r: Ivl) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, ps, ds) ==> val_in(#[trigger] eval_affine(m, args, pt, a), r)
}

proof fn lemma_body_always(k: KernelContract, ps: Seq<Ivl>, n: Ivl, ds: Seq<Ivl>, bi: int, len: u64)
    requires
        ds.len() == 1 && ds[0].0 == 0 && ds[0].1 == n.1 - 1,
        len <= i64::MAX,
        affine_in(k.body[bi].len, ps, ds, (len as i64, len as i64)),
    ensures
        body_always(k, ps, n, bi, len),
{
    reveal(body_lens_ok);
    reveal(params_in);
    reveal(body_always);
    reveal(affine_in);
    assert forall|m: Mem, args: Args| #[trigger]
        params_in(args, ps) && #[trigger] items_in(k, args, m, n) implies body_lens_ok(
        k,
        args,
        m,
        bi,
        len,
    ) by {
        assert forall|i: int| 0 <= i < item_count(m, args, k) implies #[trigger] body_len(
            m,
            args,
            k,
            i,
            bi,
        ) == Some(len as int) by {
            lemma_item_point(args, ps, n, ds, i);
            assert(val_in(eval_affine(m, args, seq![i], k.body[bi].len), (len as i64, len as i64)));
        }
    }
}

proof fn lemma_items_always(k: KernelContract, ps: Seq<Ivl>, n: Ivl)
    requires
        n.0 >= 0,
        affine_in(k.items, ps, Seq::empty(), n),
    ensures
        items_always(k, ps, n),
{
    reveal(items_always);
    reveal(affine_in);
    assert forall|m: Mem, args: Args| #[trigger] params_in(args, ps) implies #[trigger] items_in(
        k,
        args,
        m,
        n,
    ) by {
        assert(in_ranges(args, Seq::<int>::empty(), ps, Seq::empty())) by {
            reveal(in_ranges);
        }
    }
}

// ---------------------------------------------------------------- Executable
/// A range of a term that reads no memory.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn affine_range(a: &AffineData, ps: &Vec<Ivl>, ds: &Vec<Ivl>) -> (r: Option<Ivl>)
    ensures
        r matches Some(s) ==> affine_in(a.den(), ps@, ds@, s),
{
    if !a.words.is_empty() {
        return None;
    }
    let r = linear_range(&a.linear, ps, ds);
    proof {
        reveal(affine_in);
        assert(a.den().words.len() == a.words@.len());
        if let Some(s) = r {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                in_ranges(args, pt, ps@, ds@) implies val_in(
                #[trigger] eval_affine(m, args, pt, a.den()),
                s,
            ) by {
                lemma_no_words(m, args, pt, a.den());
            }
        }
    }
    r
}

/// Body node `bi`'s length, for an item count in `n`.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
fn check_body_lens(k: &ContractData, bi: usize, len: u64, ps: &Vec<Ivl>, n: Ivl) -> (r: bool)
    requires
        bi < k.body@.len(),
        0 < n.1,
    ensures
        r ==> body_always(k.den(), ps@, n, bi as int, len),
{
    proof {
        reveal(ContractData::den);
    }
    let di: Vec<Ivl> = vec![(0, n.1 - 1)];
    let c = match affine_range(&k.body[bi].len, ps, &di) {
        Some(c) => c,
        None => return false,
    };
    if c.0 < 0 || c.0 as u64 != len || c.1 != c.0 {
        return false;
    }
    proof {
        assert(k.den().body[bi as int] == k.body@[bi as int].den());
        lemma_body_always(k.den(), ps@, n, di@, bi as int, len);
    }
    true
}

/// Every body value of the unit has the length in `bl` at every argument in the frame, for an item
/// count in the range it gives back. A unit that never has an item is refused, unless it has no
/// port, output or body: it then moves an engine's own table, names no value of the graph and has
/// no length to check.
#[allow(clippy::ptr_arg, reason = "the plan data holds Vecs, and their views are what the statements read")]
pub fn find_item_count_range(k: &ContractData, bl: &Vec<u64>, ps: &Vec<Ivl>, steps: &mut u64) -> (r:
    Option<Ivl>)
    requires
        bl@.len() == k.body@.len(),
    ensures
        r matches Some(n) ==> (k.body@.len() + k.inputs@.len() + k.outputs@.len() > 0 ==> 0 < n.1)
            && items_always(k.den(), ps@, n) && forall|bi: int|
            0 <= bi < k.body@.len() ==> body_always(k.den(), ps@, n, bi, #[trigger] bl@[bi]),
{
    let none: Vec<Ivl> = Vec::new();
    let n = affine_range(&k.items, ps, &none)?;
    let bare = k.body.is_empty() && k.inputs.is_empty() && k.outputs.is_empty();
    if n.0 < 0 || (n.1 <= 0 && !bare) {
        return None;
    }
    let mut bi: usize = 0;
    while bi < k.body.len()
        invariant
            bi <= k.body@.len(),
            bl@.len() == k.body@.len(),
            k.body@.len() > 0 ==> 0 < n.1,
            forall|x: int| 0 <= x < bi ==> body_always(k.den(), ps@, n, x, #[trigger] bl@[x]),
        decreases k.body@.len() - bi,
    {
        *steps = steps.saturating_add(1);
        if !check_body_lens(k, bi, bl[bi], ps, n) {
            return None;
        }
        bi += 1;
    }
    proof {
        assert(k.den().items == k.items.den()) by {
            reveal(ContractData::den);
        }
        assert(none@ =~= Seq::<Ivl>::empty());
        lemma_items_always(k.den(), ps@, n);
    }
    Some(n)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
        AffineData {
            linear: lin(constant, terms),
            words: vec![],
        }
    }

    /// Tokens counted by parameter 0; one port, and a body value of 4 elements a token.
    fn contract() -> ContractData {
        let tokens = || vec![(1, VarData::Param(ParamIx(0)))];
        let view = ViewData {
            rank: 3,
            bounds: vec![lin(0, tokens()), lin(1, vec![]), lin(8, vec![])],
            guards: vec![],
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        };
        ContractData {
            events: vec![],
            items: aff(0, tokens()),
            inputs: vec![PortData {
                view,
                members: aff(1, vec![]),
                zero: vec![],
                mirror: None,
                pin: None,
            }],
            body: vec![BodyNodeData {
                op: 0,
                args: vec![],
                len: aff(4, vec![]),
            }],
            outputs: vec![],
        }
    }

    /// The item count's range when the body value has this length.
    fn items(body: u64, tokens: Ivl) -> Option<Ivl> {
        find_item_count_range(&contract(), &vec![body], &vec![tokens], &mut 0)
    }

    #[test]
    fn the_graphs_lengths_pass_with_the_item_counts_range() {
        assert_eq!(items(4, (0, 12)), Some((0, 12)));
        assert_eq!(items(4, (1, 12)), Some((1, 12)));
    }

    #[test]
    fn another_length_and_a_count_without_an_item_are_refused() {
        assert_eq!(items(5, (1, 12)), None);
        // Never an item, and a negative count.
        assert_eq!(items(4, (0, 0)), None);
        assert_eq!(items(4, (-1, 12)), None);
    }
}
