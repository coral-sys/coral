//! `coral/feed-word`: the token that a row takes in, the host's or the last step's pick, which has
//! not left the chips.
//!
//! **The picks lie on the first chip alone.** The others have an array of the same size in their
//! place, whose numbers mean nothing. So the text makes the token on every chip and then gives the
//! first chip's to all, and what it makes is on no other chip the operator of what that chip has.
//! It is the operator of what the FIRST chip has, on every chip: the operands are said by
//! `of_first_chip`, and `lowers` is as it is for every operator.
//!
//! **What keeps the number of a pick inside the picks** is the port's own view. A gather takes a
//! number outside to the nearest pick, and nothing in the text stops it. The view has a condition
//! that the number is not negative and one that it is below as many picks as the array has. An item
//! that reads a pick by another number has no point in the view and so no input, and of an item
//! without its inputs a contract promises nothing (`stands_fed`, `lemma_fed_reads`). A row that
//! takes the host's token has no such condition: its number may be any. That the array has as many
//! picks as the view's condition says is asked by name (`holds_all_picks`, `WordLimit`). The
//! contract's own limit is tighter: the number is below the picks that the last step left
//! (`src < prev`). That one is the contract's, and nothing here shows it or needs it.
//!
//! The same view says that an item's word is 0 or 1: with 2 it would have a second pick, which the
//! view has not, and with a negative one no number of picks.
#[cfg(verus_keep_ghost)]
use crate::builder::part_of;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Fold, Number, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*,
    means,
    num::*,
    ops::*,
    unit::{launch_of, launched, placed},
    RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::{has_row_of, on_every_chip},
    array_places::*,
    compose::*,
    indices::lemma_two,
    lookup::tells_inside,
    module::input,
    ports::*,
    rows::*,
    stored::{is_argument, lemma_argument_at, lemma_argument_there},
    words::*,
};
use crate::proofs::picked::PickedRun;
#[cfg(verus_keep_ghost)]
use crate::proofs::picked::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::lemma_whole,
    feed_token::{feed_word_exact, legal_or_zero, legal_word, FeedToken},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_basics, lemma_div_by_self};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the first chip has
/// **The integers that the first of `chips` chips has, on every chip.** Nothing is known of a
/// float, of an integer that its type does not have, or in a run on another number of chips.
#[verifier::opaque]
pub open spec fn of_first_chip(chips: int, m: HloMeaning) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: m(w).ty,
            at: |c: int, i: HloIndex|
                match (m(w).at)(0, i) {
                    HloNum::Int(n) => if w.chips == chips {
                        whole(m(w).ty.element, n)
                    } else {
                        HloNum::Unknown
                    },
                    _ => HloNum::Unknown,
                },
        }
}

/// **`y` is on each of `chips` chips the integers that the first has in `x`**, wherever these are
/// known.
#[verifier::opaque]
pub open spec fn given_to_all(y: HloMeaning, x: HloMeaning, chips: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (y(w).at)(c, i)]
        w.chips == chips && 0 <= c < chips ==> ((of_first_chip(chips, x)(w).at)(
            c,
            i,
        ) matches HloNum::Int(n) ==> (y(w).at)(c, i) == HloNum::Int(n))
}

// ---------------------------------------------------------------- The operands
/// The members of the second operand: the pick, one integer, for an item whose word is not 0, and
/// none for one whose word is 0. An item whose word is not known has one that is not known.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn fed_members(has: HloMeaning, picks: HloMeaning) -> ListMeaning {
    |w: RunStart, c: int, i: int|
        match index_at(has(w), c, i) {
            HloNum::Int(n) => if n == 0 {
                Seq::empty()
            } else {
                seq![TensorNumbers { numbers: seq![cell(picks(w), c, i, 0)] }]
            },
            _ => seq![TensorNumbers { numbers: seq![HloNum::Unknown] }],
        }
}

/// The values that a fed token is made of.
pub ghost struct FedValues {
    /// The host's token, a row of one i32 for each item.
    pub leaf: HloMeaning,
    /// The pick that each item's number names, a row of one i64.
    pub picks: HloMeaning,
    /// Each item's word: 0 where it takes the host's token.
    pub has: HloMeaning,
}

/// **The operands of the operator, as the first of `chips` chips has them.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn feed_operands(chips: int, v: FedValues) -> Seq<OperandMeaning> {
    seq![
        OperandMeaning::Rows(of_first_chip(chips, v.leaf)),
        OperandMeaning::List(
            Element::I64,
            fed_members(of_first_chip(chips, v.has), of_first_chip(chips, v.picks)),
        ),
    ]
}

// ---------------------------------------------------------------- The first chip's, given to all
/// A sum of the first chip's integer and of zeros is that integer.
proof fn lemma_first_alone(e: Element, g: spec_fn(int) -> HloNum, n: int, k: int)
    requires
        k >= 1,
        whole(e, n) == HloNum::Int(n),
        g(0) == HloNum::Int(n),
        forall|p: int| 0 < p < k ==> #[trigger] g(p) == HloNum::Int(0),
    ensures
        folded(Fold::Add, e, g, k) == HloNum::Int(n),
    decreases k,
{
    if k > 1 {
        lemma_first_alone(e, g, n, k - 1);
        reveal(two);
        reveal(two_integers);
        assert(g(k - 1) == HloNum::Int(0));
    }
}

/// The value that the calls of `ModuleBuilder::given_by_the_first_chip` sum up: `x` on the first
/// chip, zeros on the others.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the builder's proof names
pub(crate) open spec fn only_of_the_first(x: HloMeaning, to: Ty, own: HloMeaning) -> HloMeaning {
    let numbers = Ty { element: Element::I32, shape: to.shape };
    let first = means::compare(
        Order::Eq,
        means::broadcast(Seq::empty(), own, numbers),
        means::constant(Number::Int(0), numbers),
        Ty { element: Element::Bool, shape: to.shape },
    );
    means::select(first, x, means::constant(Number::Int(0), to), to)
}

/// What one chip gives to the sum.
pub(crate) proof fn lemma_only_of_the_first(x: HloMeaning, to: Ty, w: RunStart, c: int, i: HloIndex)
    requires
        !float_format(to.element) && 0 <= c <= i32::MAX,
    ensures
        (only_of_the_first(x, to, part_of(1))(w).at)(c, i) == if c == 0 {
            (x(w).at)(0, i)
        } else {
            HloNum::Int(0)
        },
{
    reveal(select);
    reveal(number);
    reveal(converted);
    reveal(compared);
    reveal(two);
    reveal(two_integers);
    lemma_div_basics(c);
    assert(vstd::math::abs(c) == c && vstd::math::abs(1) == 1);
    assert(towards_zero(c, 1) == c);
}

/// **The sum over the chips gives the first one's integers to all.**
pub(crate) proof fn lemma_given_to_all(x: HloMeaning, to: Ty, chips: int)
    requires
        1 < chips <= i32::MAX,
        typed_as(x, to) && !float_format(to.element),
    ensures
        given_to_all(means::all_reduce(chips, only_of_the_first(x, to, part_of(1)), to), x, chips),
{
    reveal(of_first_chip);
    let given = only_of_the_first(x, to, part_of(1));
    let y = means::all_reduce(chips, given, to);
    reveal(given_to_all);
    assert forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (y(w).at)(c, i)]
        w.chips == chips && 0 <= c < chips && (of_first_chip(chips, x)(w).at)(c, i) is Int implies (
    y(w).at)(c, i) == (of_first_chip(chips, x)(w).at)(c, i) by {
        assert(x(w).ty == to) by {
            reveal(typed_as);
        }
        let n = (x(w).at)(0, i)->Int_0;
        assert(whole(to.element, n) == HloNum::Int(n));
        let g = |p: int| (given(w).at)(holder(w.chips as int, chips, c, p), i);
        lemma_div_by_self(chips);
        assert forall|p: int| 0 <= p < chips implies #[trigger] g(p) == if p == 0 {
            HloNum::Int(n)
        } else {
            HloNum::Int(0)
        } by {
            assert(holder(w.chips as int, chips, c, p) == p) by {
                assert(p * 1 == p && c % 1 == 0);
            }
            lemma_only_of_the_first(x, to, w, p, i);
        }
        assert(g(0) == HloNum::Int(n));
        lemma_first_alone(to.element, g, n, chips);
        reveal(all_reduce);
    }
}

/// On one chip the value is its own.
pub(crate) proof fn lemma_one_chip_has_its_own(x: HloMeaning)
    ensures
        given_to_all(x, x, 1),
{
    reveal(given_to_all);
    reveal(of_first_chip);
}

// ---------------------------------------------------------------- One chip's token
/// The number that item `i` takes in on chip `c`, whether or not it is a token.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn taken_in(v: FedValues, w: RunStart, c: int, i: int) -> HloNum {
    match index_at((v.has)(w), c, i) {
        HloNum::Int(n) => if n == 0 {
            cell((v.leaf)(w), c, i, 0)
        } else {
            cell((v.picks)(w), c, i, 0)
        },
        _ => HloNum::Unknown,
    }
}

/// The token of a vocabulary of `vocab` that a number is taken for: 0 for every number that is
/// none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn token_or_zero(vocab: int, n: int) -> int {
    if 0 <= n < vocab {
        n
    } else {
        0
    }
}

/// **Each chip's `made` has for each of `rows` items the token that the item takes in there.**
#[verifier::opaque]
pub open spec fn takes_tokens(made: HloMeaning, v: FedValues, vocab: int, rows: int) -> bool {
    forall|w: RunStart, c: int, i: int|
        #![trigger cell(made(w), c, i, 0)]
        0 <= i < rows ==> (taken_in(v, w, c, i) matches HloNum::Int(n) ==> whole(Element::I64, n)
            == HloNum::Int(n) ==> cell(made(w), c, i, 0) == HloNum::Int(token_or_zero(vocab, n)))
}

/// The value of the calls of `feed_word`, from the condition on, with `inside` for the check that
/// the number is a token.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the emitter's proof names
pub(crate) open spec fn chosen(v: FedValues, one_each: Seq<u64>) -> HloMeaning {
    let (narrow, wide) = (
        Ty { element: Element::I32, shape: one_each },
        Ty { element: Element::I64, shape: one_each },
    );
    let by_chip = means::compare(
        Order::Ne,
        means::reshape(v.has, narrow),
        means::constant(Number::Int(0), narrow),
        Ty { element: Element::Bool, shape: one_each },
    );
    means::select(by_chip, v.picks, means::convert(v.leaf, wide), wide)
}

/// The token of it, and 0 for what is none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which the emitter's proof names
pub(crate) open spec fn as_token(
    x: HloMeaning,
    inside: HloMeaning,
    one_each: Seq<u64>,
) -> HloMeaning {
    let (narrow, wide) = (
        Ty { element: Element::I32, shape: one_each },
        Ty { element: Element::I64, shape: one_each },
    );
    means::convert(means::select(inside, x, means::constant(Number::Int(0), wide), wide), narrow)
}

/// The index of an item in a list of one number an item.
proof fn lemma_one_each(rows: u64, i: int)
    requires
        0 <= i < rows,
    ensures
        unflat(seq![rows], flat(seq![rows, 1u64], seq![i, 0])) == seq![i],
{
    lemma_two(rows, 1, i, 0);
    reveal_with_fuel(unflat, 2);
    assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(i as nat, rows as nat);
    assert(unflat(seq![rows], i) =~= seq![i]);
}

/// **What the calls make of one chip's numbers is the token that each item takes in.**
pub(crate) proof fn lemma_takes_tokens(v: FedValues, inside: HloMeaning, vocab: u64, rows: u64)
    requires
        1 <= vocab <= i32::MAX,
        typed_as(v.has, Ty { element: Element::I32, shape: seq![rows] }),
        tells_inside(inside, chosen(v, seq![rows, 1]), vocab as int),
    ensures
        takes_tokens(
            as_token(chosen(v, seq![rows, 1]), inside, seq![rows, 1]),
            v,
            vocab as int,
            rows as int,
        ),
{
    let one_each = seq![rows, 1u64];
    let x = chosen(v, one_each);
    let made = as_token(x, inside, one_each);
    reveal(takes_tokens);
    assert forall|w: RunStart, c: int, i: int|
        #![trigger cell(made(w), c, i, 0)]
        0 <= i < rows && taken_in(v, w, c, i) is Int && whole(
            Element::I64,
            taken_in(v, w, c, i)->Int_0,
        ) is Int implies cell(made(w), c, i, 0) == HloNum::Int(
        token_or_zero(vocab as int, taken_in(v, w, c, i)->Int_0),
    ) by {
        let n = taken_in(v, w, c, i)->Int_0;
        assert((v.has)(w).ty.shape == seq![rows]) by {
            reveal(typed_as);
        }
        lemma_one_each(rows, i);
        reveal(select);
        reveal(number);
        reveal(converted);
        reveal(compared);
        assert((x(w).at)(c, seq![i, 0]) == HloNum::Int(n));
        assert((inside(w).at)(c, seq![i, 0]) == truth(0 <= n < vocab)) by {
            reveal(tells_inside);
        }
    }
}

// ---------------------------------------------------------------- The operator's value
/// A whole number made legal.
proof fn lemma_made_legal(vocab: nat, n: int)
    requires
        vocab >= 1,
    ensures
        legal_or_zero(vocab, seq![n as real]) == seq![token_or_zero(vocab as int, n) as real],
{
    let (x, t) = (n as real, seq![n as real]);
    lemma_whole(x, n);
    assert(t.len() == 1 && t[0] == x);
    assert(legal_word(vocab, t) == (0 <= n < vocab));
}

/// The operator's value of whole numbers.
pub(crate) proof fn lemma_feed_exact(vocab: nat, leaf: int, pick: Option<int>)
    requires
        vocab >= 1,
    ensures
        ({
            let ins = seq![
                seq![seq![leaf as real]],
                match pick {
                    Some(n) => seq![seq![n as real]],
                    None => Seq::empty(),
                },
            ];
            let n = match pick {
                Some(n) => n,
                None => leaf,
            };
            feed_word_exact(seq![vocab], ins) == Some(seq![token_or_zero(vocab as int, n) as real])
        }),
{
    let first = seq![seq![leaf as real]];
    match pick {
        Some(n) => {
            let ins = seq![first, seq![seq![n as real]]];
            assert(ins.len() == 2 && ins[0] == first && ins[1] == seq![seq![n as real]]);
            lemma_made_legal(vocab, n);
            assert(seq![vocab][0] == vocab);
        },
        None => {
            let ins = seq![first, Seq::<Tensor>::empty()];
            assert(ins.len() == 2 && ins[0] == first && ins[1].len() == 0);
            lemma_made_legal(vocab, leaf);
            assert(seq![vocab][0] == vocab);
        },
    }
}

/// The operands of an item that has all of them known, as whole numbers.
pub(crate) proof fn lemma_feed_operands(
    chips: int,
    v: FedValues,
    w: RunStart,
    c: int,
    i: int,
    rows: u64,
)
    requires
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        all_known(feed_operands(chips, v), w, c, i),
    ensures
        w.chips == chips,
        cell((v.leaf)(w), 0, i, 0) is Int,
        taken_in(v, w, 0, i) is Int,
        whole(Element::I64, taken_in(v, w, 0, i)->Int_0) == taken_in(v, w, 0, i),
        ({
            let n = taken_in(v, w, 0, i)->Int_0;
            let leaf = cell((v.leaf)(w), 0, i, 0)->Int_0;
            let fed = index_at((v.has)(w), 0, i) != HloNum::Int(0);
            &&& !fed ==> n == leaf
            &&& tensors_of(feed_operands(chips, v), w, c, i) == seq![
                seq![seq![leaf as real]],
                if fed {
                    seq![seq![n as real]]
                } else {
                    Seq::empty()
                },
            ]
        }),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let xs = feed_operands(chips, v);
    let (leaf, has, picks) = (
        of_first_chip(chips, v.leaf),
        of_first_chip(chips, v.has),
        of_first_chip(chips, v.picks),
    );
    let l = fed_members(has, picks)(w, c, i);
    assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some) by {
        reveal(all_known);
    }
    reveal(tensor_of);
    reveal(is_row);
    reveal(row_of);
    reveal(typed_as);
    assert(is_known(Element::I32, cell(leaf(w), c, i, 0)));
    let n0 = cell((v.leaf)(w), 0, i, 0)->Int_0;
    assert(row_of(leaf(w), c, i) =~= seq![n0 as real]);
    reveal(is_list);
    reveal(list_of);
    if index_at(has(w), c, i) is Int {
        if index_at((v.has)(w), 0, i) == HloNum::Int(0) {
            assert(l =~= Seq::empty());
            assert(list_of(l) =~= Seq::empty());
        } else {
            assert(is_known(Element::I64, l[0].get(0)));
            let n = cell((v.picks)(w), 0, i, 0)->Int_0;
            assert(l[0].numbers =~= seq![HloNum::Int(n)]);
            assert(list_of(l)[0] =~= seq![n as real]);
            assert(list_of(l) =~= seq![seq![n as real]]);
        }
    } else {
        assert(is_known(Element::I64, l[0].get(0)));
    }
    assert(tensors_of(xs, w, c, i) =~= seq![seq![seq![n0 as real]], list_of(l)]);
}

/// **The first chip's token, given to all, is `coral/feed-word` of what the first chip has**, on
/// every chip.
pub(crate) proof fn lemma_feed_token(
    words: Seq<nat>,
    v: FedValues,
    made: HloMeaning,
    out: HloMeaning,
    chips: int,
    vocab: u64,
    rows: u64,
)
    requires
        words == seq![vocab as nat] && 1 <= vocab <= i32::MAX,
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        typed_as(made, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(out, Ty { element: Element::I32, shape: seq![rows, 1] }),
        takes_tokens(made, v, vocab as int, rows as int),
        given_to_all(out, made, chips),
    ensures
        lowers::<FeedToken>(words, rows as int, feed_operands(chips, v), out),
{
    reveal(of_first_chip);
    let xs = feed_operands(chips, v);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<FeedToken>(
        words,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        if all_known(xs, w, c, i) {
            lemma_feed_operands(chips, v, w, c, i, rows);
            let n = taken_in(v, w, 0, i)->Int_0;
            let k = token_or_zero(vocab as int, n);
            let fed = index_at((v.has)(w), 0, i) != HloNum::Int(0);
            lemma_feed_exact(
                vocab as nat,
                cell((v.leaf)(w), 0, i, 0)->Int_0,
                if fed {
                    Some(n)
                } else {
                    None
                },
            );
            assert(out(w).ty == made(w).ty && made(w).ty == (Ty {
                element: Element::I32,
                shape: seq![rows, 1],
            })) by {
                reveal(typed_as);
            }
            assert(cell(made(w), 0, i, 0) == HloNum::Int(k)) by {
                reveal(takes_tokens);
            }
            assert(cell(of_first_chip(chips, made)(w), c, i, 0) == HloNum::Int(k));
            assert(cell(out(w), c, i, 0) == HloNum::Int(k)) by {
                reveal(given_to_all);
            }
            reveal(is_row);
            reveal(row_of);
            assert(row_of(out(w), c, i) =~= seq![k as real]);
        }
    }
}

/// Two rows with the same elements are one row.
proof fn lemma_same_row(x: HloValue, y: HloValue, c: (int, int), i: int)
    requires
        x.ty == y.ty,
        forall|e: int|
            #![trigger cell(x, c.0, i, e)]
            #![trigger cell(y, c.1, i, e)]
            0 <= e < x.ty.shape[1] ==> cell(x, c.0, i, e) == cell(y, c.1, i, e),
    ensures
        is_row(x, c.0, i) == is_row(y, c.1, i),
        row_of(x, c.0, i) == row_of(y, c.1, i),
{
    reveal(is_row);
    reveal(row_of);
    assert(row_of(x, c.0, i) =~= row_of(y, c.1, i));
}

/// **Where the first chips have the same for an item, the operands are the same on every chip**, in
/// one run or in two.
proof fn lemma_same_operands(
    chips: int,
    v: FedValues,
    w: (RunStart, RunStart),
    c: (int, int),
    i: int,
)
    requires
        w.0.chips == w.1.chips,
        (v.leaf)(w.0).ty == (v.leaf)(w.1).ty,
        (v.has)(w.0).ty == (v.has)(w.1).ty,
        (v.picks)(w.0).ty == (v.picks)(w.1).ty,
        forall|e: int|
            0 <= e < (v.leaf)(w.0).ty.shape[1] ==> #[trigger] cell((v.leaf)(w.0), 0, i, e) == cell(
                (v.leaf)(w.1),
                0,
                i,
                e,
            ),
        index_at((v.has)(w.0), 0, i) == index_at((v.has)(w.1), 0, i),
        cell((v.picks)(w.0), 0, i, 0) == cell((v.picks)(w.1), 0, i, 0),
    ensures
        all_known(feed_operands(chips, v), w.0, c.0, i) ==> all_known(
            feed_operands(chips, v),
            w.1,
            c.1,
            i,
        ),
        tensors_of(feed_operands(chips, v), w.0, c.0, i) == tensors_of(
            feed_operands(chips, v),
            w.1,
            c.1,
            i,
        ),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let xs = feed_operands(chips, v);
    let (leaf, has, picks) = (
        of_first_chip(chips, v.leaf),
        of_first_chip(chips, v.has),
        of_first_chip(chips, v.picks),
    );
    let (x, y) = (leaf(w.0), leaf(w.1));
    assert forall|e: int|
        #![trigger cell(x, c.0, i, e)]
        #![trigger cell(y, c.1, i, e)]
        0 <= e < x.ty.shape[1] implies cell(x, c.0, i, e) == cell(y, c.1, i, e) by {
        assert(cell((v.leaf)(w.0), 0, i, e) == cell((v.leaf)(w.1), 0, i, e));
    }
    lemma_same_row(x, y, c, i);
    assert(tensors_at(xs[0], w.0, c.0, i) == tensors_at(xs[0], w.1, c.1, i)) by {
        reveal(tensor_of);
    }
    assert(index_at(has(w.0), c.0, i) == index_at(has(w.1), c.1, i));
    assert(cell(picks(w.0), c.0, i, 0) == cell(picks(w.1), c.1, i, 0));
    let list = fed_members(has, picks);
    assert(list(w.0, c.0, i) == list(w.1, c.1, i));
    assert(tensors_at(xs[1], w.0, c.0, i) == tensors_at(xs[1], w.1, c.1, i));
    assert(tensors_of(xs, w.0, c.0, i) =~= tensors_of(xs, w.1, c.1, i));
    if all_known(xs, w.0, c.0, i) {
        reveal(all_known);
        assert forall|a: int| 0 <= a < xs.len() implies #[trigger] tensors_at(
            xs[a],
            w.1,
            c.1,
            i,
        ) is Some by {
            assert(tensors_at(xs[a], w.0, c.0, i) is Some);
            assert(a == 0 || a == 1);
        }
    }
}

/// Two runs whose first chips take in the same for item `i`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn same_on_the_first(v: FedValues, w: (RunStart, RunStart), i: int) -> bool {
    &&& cell((v.leaf)(w.0), 0, i, 0) == cell((v.leaf)(w.1), 0, i, 0)
    &&& index_at((v.has)(w.0), 0, i) == index_at((v.has)(w.1), 0, i)
    &&& cell((v.picks)(w.0), 0, i, 0) == cell((v.picks)(w.1), 0, i, 0)
}

/// **What lies on the other chips in the place of the picks changes no token**: two runs whose
/// first chips take in the same give each chip the same token, whatever the other chips have in
/// either run, also where it is not known. It says this of the token alone, and nothing of what a
/// step leaves in those arrays.
pub proof fn lemma_other_chips_change_nothing(
    words: Seq<nat>,
    (rows, chips): (u64, int),
    v: FedValues,
    out: HloMeaning,
    w: (RunStart, RunStart),
    c: (int, int),
    i: int,
)
    requires
        lowers::<FeedToken>(words, rows as int, feed_operands(chips, v), out),
        typed_as(v.leaf, Ty { element: Element::I32, shape: seq![rows, 1] }),
        typed_as(v.picks, Ty { element: Element::I64, shape: seq![rows, 1] }),
        typed_as(v.has, Ty { element: Element::I32, shape: seq![rows] }),
        w.0.exact && w.1.exact && w.0.chips == chips && w.1.chips == chips,
        0 <= c.0 < chips && 0 <= c.1 < chips && 0 <= i < rows,
        same_on_the_first(v, w, i),
        all_known(feed_operands(chips, v), w.0, c.0, i),
    ensures
        is_row(out(w.0), c.0, i) && is_row(out(w.1), c.1, i),
        row_of(out(w.0), c.0, i) == row_of(out(w.1), c.1, i),
{
    let xs = feed_operands(chips, v);
    let (a, b) = w;
    assert((v.leaf)(a).ty == (v.leaf)(b).ty && (v.has)(a).ty == (v.has)(b).ty && (v.picks)(a).ty
        == (v.picks)(b).ty && (v.leaf)(a).ty.shape[1] == 1) by {
        reveal(typed_as);
    }
    lemma_same_operands(chips, v, w, c, i);
    lemma_fed_defined(chips, v, words, a, c.0, i);
    assert(lowers_at::<FeedToken>(words, xs, out, a, c.0, i) && lowers_at::<FeedToken>(
        words,
        xs,
        out,
        b,
        c.1,
        i,
    )) by {
        reveal(lowers);
    }
    reveal(lowers_at);
}

// ---------------------------------------------------------------- A token of the vocabulary
/// **Every chip's `out` is a token of a vocabulary of `vocab`**, for each of `rows` items whose
/// number on the first chip is an integer that an i64 has. It is said of every run, also in the
/// reading that says nothing of floats, where `lowers` says nothing: a contract promises of the
/// bytes that a token is one of the vocabulary. All of these numbers are integers from memory.
#[verifier::opaque]
pub open spec fn in_vocabulary(
    out: HloMeaning,
    v: FedValues,
    chips: int,
    vocab: int,
    rows: int,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        #![trigger cell(out(w), c, i, 0)]
        w.chips == chips && 0 <= c < chips && 0 <= i < rows ==> (taken_in(
            v,
            w,
            0,
            i,
        ) matches HloNum::Int(n) ==> whole(Element::I64, n) == HloNum::Int(n) ==> (cell(
            out(w),
            c,
            i,
            0,
        ) matches HloNum::Int(k) && 0 <= k < vocab))
}

/// The first chip's token given to all is one.
pub(crate) proof fn lemma_in_vocabulary(
    v: FedValues,
    made: HloMeaning,
    out: HloMeaning,
    chips: int,
    vocab: u64,
    rows: u64,
)
    requires
        1 <= vocab <= i32::MAX,
        typed_as(made, Ty { element: Element::I32, shape: seq![rows, 1] }),
        takes_tokens(made, v, vocab as int, rows as int),
        given_to_all(out, made, chips),
    ensures
        in_vocabulary(out, v, chips, vocab as int, rows as int),
{
    reveal(of_first_chip);
    reveal(in_vocabulary);
    assert forall|w: RunStart, c: int, i: int|
        #![trigger cell(out(w), c, i, 0)]
        w.chips == chips && 0 <= c < chips && 0 <= i < rows && taken_in(v, w, 0, i) is Int && whole(
            Element::I64,
            taken_in(v, w, 0, i)->Int_0,
        ) is Int implies (cell(out(w), c, i, 0) matches HloNum::Int(k) && 0 <= k < vocab) by {
        let k = token_or_zero(vocab as int, taken_in(v, w, 0, i)->Int_0);
        assert(cell(made(w), 0, i, 0) == HloNum::Int(k)) by {
            reveal(takes_tokens);
        }
        assert(made(w).ty.element == Element::I32) by {
            reveal(typed_as);
        }
        assert(cell(of_first_chip(chips, made)(w), c, i, 0) == HloNum::Int(k));
        assert(cell(out(w), c, i, 0) == HloNum::Int(k)) by {
            reveal(given_to_all);
        }
    }
}

// ---------------------------------------------------------------- The port over the picks
/// The two words of an item that takes a pick.
pub ghost struct FedRun {
    /// The pick that its number names.
    pub pick: PickedRun,
    /// Where its word stands that says whether it takes one: the table, the kind and the column of
    /// it. The array of this one is not read.
    pub has: PickedRun,
}

/// The port as one that every item reads.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn read_by_all(p: Port) -> Port {
    let one = Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() };
    Port { members: Affine { linear: one, words: Seq::empty() }, ..p }
}

/// **Port `p` reads the pick that an item's number names, for the items whose word is 1.** Where
/// the view has a point, its conditions keep the number below the sum `below` (`stands_picked`).
/// The view has one member an item at most, so there is no second pick.
#[verifier::opaque]
pub open spec fn stands_fed(p: Port, rd: ByteReading, at: FedRun, below: Linear) -> bool {
    &&& stands_picked(read_by_all(p), rd, at.pick, below)
    &&& forall|args: Args, pt: Point|
        pt.len() == 3 ==> (#[trigger] eval_linear(args, pt, p.view.bounds[1])) == Some(1int)
    &&& forall|m: Mem, args: Args, i: int|
        args.base.contains_key(at.has.table.buffer) ==> #[trigger] member_count(m, args, p, i)
            == match word_of(at.has, m, args, i) {
            Some(n) => n,
            None => 0,
        }
}

/// An element of the port is that of the port which every item reads.
proof fn lemma_same_member(rd: ByteReading, m: Mem, args: Args, p: Port, i: int, j: int)
    ensures
        member_tensor(rd.codecs, m, args, read_by_all(p), i, j) == member_tensor(
            rd.codecs,
            m,
            args,
            p,
            i,
            j,
        ),
{
    let (cx, q) = (rd.codecs, read_by_all(p));
    let n = member_len(args, p.view, i, j);
    assert forall|e: int| #[trigger]
        elem_at(cx, m, args, q, i, j, e) == elem_at(cx, m, args, p, i, j, e) by {}
    let (a, b) = (member_tensor(cx, m, args, q, i, j), member_tensor(cx, m, args, p, i, j));
    if a is Some {
        assert forall|e: int| 0 <= e < n implies (#[trigger] elem_at(
            cx,
            m,
            args,
            p,
            i,
            j,
            e,
        )) matches Some(Scalar::Finite(_)) by {
            assert(elem_at(cx, m, args, q, i, j, e) is Some);
        }
        assert(a->0 =~= b->0);
    }
    if b is Some {
        assert forall|e: int| 0 <= e < n implies (#[trigger] elem_at(
            cx,
            m,
            args,
            q,
            i,
            j,
            e,
        )) matches Some(Scalar::Finite(_)) by {
            assert(elem_at(cx, m, args, p, i, j, e) is Some);
        }
        assert(a->0 =~= b->0);
    }
}

/// The view has no second member.
proof fn lemma_no_second(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: FedRun,
    below: Linear,
    i: int,
)
    requires
        stands_fed(p, rd, at, below),
        at.pick.count > 0,
    ensures
        member_tensor(rd.codecs, m, args, p, i, 1) is None,
{
    let v = p.view;
    let (head, pt) = (seq![i, 1int], seq![i, 1int, 0int]);
    assert(v.rank == 3 && v.bounds.len() == 3 && eval_linear(args, head, v.bounds[2]) == Some(
        at.pick.count as int,
    ) && eval_linear(args, pt, v.bounds[1]) == Some(1int)) by {
        reveal(stands_fed);
        reveal(stands_picked);
        assert(head.len() == 2 && pt.len() == 3);
    }
    assert(member_len(args, v, i, 1) == at.pick.count);
    assert(!point_ok(m, args, v, pt)) by {
        assert(pt[1] == 1);
    }
    assert(elem_point(m, args, v, i, 1, 0) is None) by {
        reveal(elem_point);
        reveal_with_fuel(first_point, 1);
    }
    if member_tensor(rd.codecs, m, args, p, i, 1) is Some {
        assert(elem_at(rd.codecs, m, args, p, i, 1, 0) matches Some(Scalar::Finite(_)));
    }
}

/// A port with one member an item has that member's tensor and no other.
proof fn lemma_sole_member(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int, one: Tensor)
    requires
        member_count(m, args, p, i) == 1,
        member_tensor(cx, m, args, p, i, 0) == Some(one),
    ensures
        port_tensors(cx, m, args, p, i) == Some(seq![one]),
{
    assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(
        cx,
        m,
        args,
        p,
        i,
        j,
    )) is Some by {
        assert(j == 0);
    }
    assert(port_tensors(cx, m, args, p, i)->0 =~= seq![one]);
}

/// A port with one member an item has what the port that every item reads has.
proof fn lemma_one_member(rd: ByteReading, m: Mem, args: Args, p: Port, i: int)
    requires
        member_count(m, args, p, i) == 1 && member_count(m, args, read_by_all(p), i) == 1,
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        port_tensors(rd.codecs, m, args, read_by_all(p), i) == port_tensors(
            rd.codecs,
            m,
            args,
            p,
            i,
        ),
{
    let (cx, q) = (rd.codecs, read_by_all(p));
    assert(member_tensor(cx, m, args, p, i, 0) is Some);
    let one = member_tensor(cx, m, args, p, i, 0)->0;
    lemma_same_member(rd, m, args, p, i, 0);
    lemma_sole_member(cx, m, args, p, i, one);
    lemma_sole_member(cx, m, args, q, i, one);
}

/// **What the contract has of the port, for an item that has its inputs**: no tensor where the
/// item's word is 0; else the word is 1, the item's number names a pick of the array, and the one
/// tensor is that pick.
pub proof fn lemma_fed_reads(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: FedRun,
    limit: WordLimit,
    i: int,
)
    requires
        stands_fed(p, rd, at, limit.below) && limit.fits(args),
        at.pick.count > 0,
        args.base.contains_key(at.pick.array.buffer) && args.base.contains_key(at.has.table.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
        word_of(at.has, m, args, i) is Some,
    ensures
        word_of(at.has, m, args, i) == Some(0int) || word_of(at.has, m, args, i) == Some(1int),
        word_of(at.has, m, args, i) == Some(0int) ==> port_tensors(rd.codecs, m, args, p, i)
            == Some(Seq::<Tensor>::empty()),
        word_of(at.has, m, args, i) == Some(1int) ==> (word_of(at.pick, m, args, i) matches Some(n)
            && 0 <= n < limit.entries && run_known(rd, run_at(at.pick, n), m, args, i)
            && port_tensors(rd.codecs, m, args, p, i) == Some(
            seq![run_of(rd, run_at(at.pick, n), m, args, i)],
        )),
{
    let cx = rd.codecs;
    let n = member_count(m, args, p, i);
    assert(Some(n) == word_of(at.has, m, args, i) && stands_picked(
        read_by_all(p),
        rd,
        at.pick,
        limit.below,
    )) by {
        reveal(stands_fed);
    }
    if n >= 2 {
        assert(member_tensor(cx, m, args, p, i, 1) is Some);
        lemma_no_second(rd, m, args, p, at, limit.below, i);
    }
    if n == 0 {
        assert(port_tensors(cx, m, args, p, i)->0 =~= Seq::<Tensor>::empty());
    }
    if n == 1 {
        let q = read_by_all(p);
        assert(member_count(m, args, q, i) == 1) by {
            reveal(stands_picked);
        }
        lemma_one_member(rd, m, args, p, i);
        lemma_picked_reads(rd, m, args, q, at.pick, limit, i);
    }
}

// ---------------------------------------------------------------- The unit
/// Bytes as a number are none below 0.
proof fn lemma_not_negative(bytes: Seq<u8>)
    ensures
        little_endian(bytes) >= 0,
    decreases bytes.len(),
{
    if bytes.len() > 0 {
        lemma_not_negative(bytes.drop_first());
    }
}

/// An integer that came from memory is one of its type.
pub(crate) proof fn lemma_of_its_type(u: Lowered, a: ArrayIn, r: ProgramLaunch, n: int)
    requires
        !float_format(a.element) && !(a.element is Bool),
    ensures
        number_in(a, u, r, n) matches HloNum::Int(k) ==> whole(a.element, k) == HloNum::Int(k),
{
    if let Some(b) = element_bytes(r.m0, a.begins(r.args), a.element, n) {
        lemma_not_negative(b);
    }
}

/// **Each element of an argument of integers is one of its type**, in every run that happened: an
/// argument has a value at each of its bytes. `x`: which of the program's arguments it is, and
/// which input of the text on chip `c`.
pub(crate) proof fn lemma_argument_is_integer(
    u: Lowered,
    r: ProgramLaunch,
    x: (int, int),
    (ty, c): (Ty, int),
    i: HloIndex,
)
    requires
        u.happened(r) && is_argument(u.p, x, ty, c),
        word_in(ty.element) is Some && inside(ty.shape, i),
    ensures
        (input(x.1, ty)(u.start(r)).at)(c, i) matches HloNum::Int(k) && whole(ty.element, k)
            == HloNum::Int(k),
{
    let (l, e, n) = (launch_of(u.k), ty.element, flat(ty.shape, i));
    assert(launched(u.p, u.k, r.args, r.m0) && taken_at(u.p, l, r.args, r.m0, x.0) is Some) by {
        reveal(Lowered::happened);
        reveal(placed);
        reveal(is_argument);
    }
    assert(u.p.takes[x.0].array.ty == ty && 0 <= x.0 < u.p.takes.len()) by {
        reveal(is_argument);
    }
    lemma_place_of(ty.shape, i);
    lemma_argument_at(u.p, u.rd, u.k, (r.args, r.m0, true, r.own), x, (ty, c), i);
    lemma_argument_there(u.p, u.k, r.args, r.m0, x.0, n);
    let bytes = element_bytes(r.m0, taken_at(u.p, l, r.args, r.m0, x.0)->0, e, n)->0;
    lemma_word_is_element(u.rd, e, word_in(e)->0, bytes);
    lemma_not_negative(bytes);
}

/// **Rows of integers from memory are on every chip what the first chip has of them**, for one
/// item: the host's token.
pub(crate) proof fn lemma_first_chips_row(
    u: Lowered,
    x: HloMeaning,
    n: PlacedNumbers,
    it: LaunchItem,
    c: int,
)
    requires
        u.happened(it.r) && 0 <= it.i < n.shape[0],
        numbers_of(x, u, n.array, 0, n.shape, n.place) && n.shape.len() == 2,
        !float_format(n.array.element) && !(n.array.element is Bool),
        is_row(x(u.start(it.r)), 0, it.i),
    ensures
        tensors_at(OperandMeaning::Rows(of_first_chip(u.p.chips as int, x)), u.start(it.r), c, it.i)
            == Some(seq![row_of(x(u.start(it.r)), 0, it.i)]),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let (r, i, chips) = (it.r, it.i, u.p.chips as int);
    let (y, w) = (of_first_chip(chips, x), u.start(r));
    assert(w.chips == chips) by {
        reveal(world);
    }
    assert(x(w).ty == (Ty { element: n.array.element, shape: n.shape })) by {
        reveal(numbers_of);
    }
    assert forall|e: int|
        #![trigger cell(y(w), c, i, e)]
        #![trigger cell(x(w), 0, i, e)]
        0 <= e < n.shape[1] implies cell(y(w), c, i, e) == cell(x(w), 0, i, e) by {
        assert(is_known(n.array.element, cell(x(w), 0, i, e))) by {
            reveal(is_row);
        }
        assert(inside(n.shape, seq![i, e])) by {
            reveal(inside);
        }
        assert(cell(x(w), 0, i, e) == number_in(n.array, u, r, (n.place)(seq![i, e]))) by {
            reveal(numbers_of);
        }
        lemma_of_its_type(u, n.array, r, (n.place)(seq![i, e]));
    }
    lemma_same_row(y(w), x(w), (c, 0), i);
    reveal(tensor_of);
}

/// The first chip's value has each item's word (`lemma_words_taken`).
#[verifier::opaque]
pub open spec fn shows_words(u: Lowered, at: PickedRun, x: HloMeaning) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger]
        u.item(r, i) && u.happened(r) ==> x(u.start(r)).ty.element == Element::I32 && (word_of(
            at,
            r.m0,
            r.args,
            i,
        ) matches Some(n) && index_at(x(u.start(r)), 0, i) == HloNum::Int(n) && whole(
            Element::I32,
            n,
        ) == HloNum::Int(n))
}

/// **Value `all` is the whole array of picks as the first chip has it, and there are `entries` of
/// them**: as many as the view's condition on the number says (`stands_fed`). With fewer a number
/// inside the condition would take the last pick. A contract does not say how long an array is; the
/// plan's data of its arrays does, and the check of a unit compares the two.
// verus-lint: allow(no-new-open-spec): a condition by name, which the check of a unit has to show
pub open spec fn holds_all_picks(
    u: Lowered,
    array: ArrayIn,
    all: HloMeaning,
    entries: u64,
) -> bool {
    numbers_of(all, u, array, 0, seq![entries, 1], |i: HloIndex| i[0] + i[1])
}

/// **The picks that the numbers name**, taken out of the whole array, are what the port's proof
/// asks of the program (`shows_picked`).
pub proof fn lemma_picks_shown(
    u: Lowered,
    at: PickedRun,
    entries: u64,
    all: HloMeaning,
    numbers: HloMeaning,
    rows: u64,
)
    requires
        holds_all_picks(u, at.array, all, entries),
        at.array.element == Element::I64 && at.first == 0 && at.width == 1 && at.count == 1,
        shows_words(u, at, numbers),
        forall|r: ProgramLaunch, i: int| #[trigger]
            u.item(r, i) && u.happened(r) ==> numbers(u.start(r)).ty.shape == seq![rows],
    ensures
        shows_picked(
            u,
            at,
            entries as int,
            means::take_rows(all, numbers, Ty { element: Element::I64, shape: seq![rows, 1] }),
            0,
        ),
{
    let to = Ty { element: Element::I64, shape: seq![rows, 1] };
    let x = means::take_rows(all, numbers, to);
    let place = |i: HloIndex| i[0] + i[1];
    let n = PlacedNumbers { array: at.array, chip: 0, shape: seq![entries, 1], place };
    reveal(shows_picked);
    assert forall|r: ProgramLaunch, i: int| #[trigger] u.item(r, i) && u.happened(r) implies x(
        u.start(r),
    ).ty.element == at.array.element && x(u.start(r)).ty.shape.len() == 2 && x(
        u.start(r),
    ).ty.shape[1] == at.count && (word_of(at, r.m0, r.args, i) matches Some(k) ==> 0 <= k < entries
        ==> forall|e: int|
        0 <= e < at.count ==> #[trigger] cell(x(u.start(r)), 0, i, e) == number_in(
            at.array,
            u,
            r,
            number_at(run_at(at, k), i, e),
        )) by {
        assert(word_of(at, r.m0, r.args, i) matches Some(k) && index_at(numbers(u.start(r)), 0, i)
            == HloNum::Int(k)) by {
            reveal(shows_words);
        }
        let k = word_of(at, r.m0, r.args, i)->0;
        if 0 <= k < entries {
            lemma_picked_row(u, at, all, numbers, n, r, ItemElement { i, e: 0 });
            assert(x(u.start(r)) == take_rows(
                u.start(r),
                all(u.start(r)),
                numbers(u.start(r)),
                to,
            ));
            assert(k * at.width == k) by {
                vstd::arithmetic::mul::lemma_mul_is_commutative(k, 1);
            }
            assert(place(seq![k, 0]) == number_at(run_at(at, k), i, 0));
        }
    }
}

/// Port `p` is over the picks, and in each launch its conditions keep the number inside the array.
#[verifier::opaque]
pub open spec fn port_feeds(u: Lowered, p: int, at: FedRun, limit: WordLimit) -> bool {
    &&& 0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs
    &&& at.pick.count == 1 && at.pick.array.element == Element::I64 && has_numbers(
        u.rd,
        Element::I64,
    )
    &&& stands_fed(u.k.inputs[p], u.rd, at, limit.below)
    &&& forall|r: ProgramLaunch, i: int| #[trigger]
        u.item(r, i) && u.happened(r) ==> r.args.base.contains_key(at.pick.array.buffer)
            && r.args.base.contains_key(at.has.table.buffer) && limit.fits(r.args)
}

/// The pick that an item's number names is an integer of its type, and the contract's tensor.
proof fn lemma_pick_read(
    u: Lowered,
    at: PickedRun,
    entries: int,
    picks: HloMeaning,
    it: LaunchItem,
) -> (n: int)
    requires
        at.count == 1 && at.array.element == Element::I64 && has_numbers(u.rd, Element::I64),
        shows_picked(u, at, entries, picks, 0),
        u.happened(it.r) && u.item(it.r, it.i),
        word_of(at, it.r.m0, it.r.args, it.i) matches Some(k) && 0 <= k < entries && run_known(
            u.rd,
            run_at(at, k),
            it.r.m0,
            it.r.args,
            it.i,
        ),
    ensures
        picks(u.start(it.r)).ty.element == Element::I64,
        cell(picks(u.start(it.r)), 0, it.i, 0) == HloNum::Int(n),
        whole(Element::I64, n) == HloNum::Int(n),
        run_of(u.rd, run_at(at, word_of(at, it.r.m0, it.r.args, it.i)->0), it.r.m0, it.r.args, it.i)
            == seq![n as real],
{
    let (r, i) = (it.r, it.i);
    let x = cell(picks(u.start(r)), 0, i, 0);
    let run = run_at(at, word_of(at, r.m0, r.args, i)->0);
    let place = number_at(run, i, 0);
    let bytes = bytes_in(run, r.m0, r.args, i, 0);
    assert(picks(u.start(r)).ty.element == Element::I64 && x == number_in(at.array, u, r, place))
        by {
        reveal(shows_picked);
    }
    assert(bytes is Some && float_of(u.rd, Element::I64, bytes->0) is Real) by {
        reveal(run_known);
    }
    lemma_known_number(u.rd, Element::I64, bytes->0);
    lemma_of_its_type(u, at.array, r, place);
    let n = x->Int_0;
    assert(run_of(u.rd, run, r.m0, r.args, i) =~= seq![n as real]) by {
        reveal(run_of);
    }
    n
}

/// The members of an item as tensors: none where its word is 0, else the pick.
proof fn lemma_members_are(
    chips: int,
    has: HloMeaning,
    picks: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
    of: (int, int),
)
    requires
        w.chips == chips && has(w).ty.element == Element::I32,
        index_at(has(w), 0, i) == HloNum::Int(of.0),
        whole(Element::I32, of.0) == HloNum::Int(of.0),
        of.0 != 0 ==> picks(w).ty.element == Element::I64 && cell(picks(w), 0, i, 0) == HloNum::Int(
            of.1,
        ) && whole(Element::I64, of.1) == HloNum::Int(of.1),
    ensures
        tensors_at(
            OperandMeaning::List(
                Element::I64,
                fed_members(of_first_chip(chips, has), of_first_chip(chips, picks)),
            ),
            w,
            c,
            i,
        ) == Some(
            if of.0 == 0 {
                Seq::<Tensor>::empty()
            } else {
                seq![seq![of.1 as real]]
            },
        ),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let l = fed_members(of_first_chip(chips, has), of_first_chip(chips, picks))(w, c, i);
    reveal(is_list);
    reveal(list_of);
    if of.0 == 0 {
        assert(l == Seq::<TensorNumbers>::empty());
        assert(list_of(l) =~= Seq::<Tensor>::empty());
    } else {
        assert(l == seq![TensorNumbers { numbers: seq![HloNum::Int(of.1)] }]);
        assert(list_of(l)[0] =~= seq![of.1 as real]);
        assert(list_of(l) =~= seq![seq![of.1 as real]]);
    }
}

/// **The port over the picks is on every chip what the first chip has**, for one item.
pub(crate) proof fn lemma_item_fed(
    u: Lowered,
    p: int,
    at: FedRun,
    limit: WordLimit,
    v: (HloMeaning, HloMeaning),
    it: LaunchItem,
    c: int,
)
    requires
        port_feeds(u, p, at, limit),
        shows_words(u, at.has, v.0),
        shows_picked(u, at.pick, limit.entries, v.1, 0),
        u.happened(it.r) && u.item(it.r, it.i),
    ensures
        ({
            let chips = u.p.chips as int;
            let list = fed_members(of_first_chip(chips, v.0), of_first_chip(chips, v.1));
            let ts = tensors_at(OperandMeaning::List(Element::I64, list), u.start(it.r), c, it.i);
            ts is Some && port_tensors(u.sem.codecs, it.r.m0, it.r.args, u.k.inputs[p], it.i) == ts
        }),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let (r, i, chips) = (it.r, it.i, u.p.chips as int);
    let (has, picks) = v;
    let w = u.start(r);
    let port = u.k.inputs[p];
    let word = word_of(at.has, r.m0, r.args, i);
    assert(w.chips == chips) by {
        reveal(world);
    }
    assert(0 <= p < u.k.inputs.len() && stands_fed(port, u.rd, at, limit.below) && at.pick.count
        == 1 && at.pick.array.element == Element::I64 && has_numbers(u.rd, Element::I64)
        && u.rd.codecs == u.sem.codecs && r.args.base.contains_key(at.pick.array.buffer)
        && r.args.base.contains_key(at.has.table.buffer) && limit.fits(r.args)) by {
        reveal(port_feeds);
    }
    assert(port_tensors(u.rd.codecs, r.m0, r.args, port, i) is Some);
    assert(has(w).ty.element == Element::I32 && word is Some && index_at(has(w), 0, i)
        == HloNum::Int(word->0) && whole(Element::I32, word->0) == HloNum::Int(word->0)) by {
        reveal(shows_words);
    }
    lemma_fed_reads(u.rd, r.m0, r.args, port, at, limit, i);
    if word == Some(0int) {
        lemma_members_are(chips, has, picks, w, c, i, (0, 0));
    } else {
        let n = lemma_pick_read(u, at.pick, limit.entries, picks, it);
        lemma_members_are(chips, has, picks, w, c, i, (1, n));
    }
}

/// Node `b` of the unit is a fed token of the values `v`.
#[verifier::opaque]
pub open spec fn is_fed_node(u: Lowered, b: int, words: Seq<nat>, rows: int, v: FedValues) -> bool {
    let xs = feed_operands(u.p.chips as int, v);
    &&& 0 <= b < u.k.body.len() && u.k.body[b].args.len() == 2
    &&& is_operator::<FeedToken>(u.sem, u.k.body[b].op, words) && u.node_shaped(b, rows)
    &&& lowers::<FeedToken>(words, rows, xs, u.nodes[b].m)
    &&& u.operand_is(b, 0, xs[0]) && u.operand_is(b, 1, xs[1])
}

/// **The node of a fed token owes nothing more.**
pub proof fn lemma_fed_node(u: Lowered, b: int, words: Seq<nat>, rows: int, v: FedValues)
    requires
        is_fed_node(u, b, words, rows, v),
    ensures
        u.node_owed(b),
{
    reveal(is_fed_node);
    lemma_node::<FeedToken>(u, b, words, rows, feed_operands(u.p.chips as int, v));
}

/// An item is one of the node's rows, and the node is on a chip of the run.
proof fn lemma_node_has_place(
    u: Lowered,
    d: int,
    words: Seq<nat>,
    rows: int,
    v: FedValues,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_fed_node(u, d, words, rows, v),
        u.happened(r) && u.item(r, i),
    ensures
        i < rows && 0 <= u.nodes[d].chip < u.p.chips,
{
    assert(0 <= d && u.node_shaped(d, rows)) by {
        reveal(is_fed_node);
    }
    reveal(Lowered::node_shaped);
    assert(body_len(r.m0, r.args, u.k, i, d) == Some(
        (u.nodes[d].m)(u.start(r)).ty.shape[1] as int,
    ));
}

/// Where the node's row is known, so are its operands, on the chip that the node is said to be on.
proof fn lemma_node_has_operands(
    u: Lowered,
    d: int,
    words: Seq<nat>,
    rows: int,
    v: FedValues,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_fed_node(u, d, words, rows, v),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, d + 1),
    ensures
        all_known(feed_operands(u.p.chips as int, v), u.start(r), u.nodes[d].chip, i),
{
    reveal(tensors_at);
    let xs = feed_operands(u.p.chips as int, v);
    let there = u.nodes[d].chip;
    assert(0 <= d && u.operand_is(d, 0, xs[0]) && u.operand_is(d, 1, xs[1])) by {
        reveal(is_fed_node);
    }
    lemma_known_with(u, r, i, d);
    assert(u.operand_there((r, i), (d, 0), xs[0], there) && u.operand_there(
        (r, i),
        (d, 1),
        xs[1],
        there,
    )) by {
        reveal(Lowered::operand_is);
    }
    reveal(all_known);
}

/// The fed token of an item is on chip `c` what it is on chip `there`, which has its operands.
proof fn lemma_same_token(
    v: FedValues,
    (words, rows): (Seq<nat>, int),
    m: HloMeaning,
    w: RunStart,
    (there, c): (int, int),
    i: int,
)
    requires
        lowers::<FeedToken>(words, rows, feed_operands(w.chips as int, v), m) && w.exact,
        0 <= there < w.chips && 0 <= c < w.chips && 0 <= i < rows,
        all_known(feed_operands(w.chips as int, v), w, there, i),
    ensures
        is_row(m(w), c, i) && row_of(m(w), c, i) == row_of(m(w), there, i),
{
    let xs = feed_operands(w.chips as int, v);
    lemma_same_operands(w.chips as int, v, (w, w), (there, c), i);
    assert(lowers_at::<FeedToken>(words, xs, m, w, c, i) && lowers_at::<FeedToken>(
        words,
        xs,
        m,
        w,
        there,
        i,
    )) by {
        reveal(lowers);
    }
    lemma_fed_defined(w.chips as int, v, words, w, there, i);
    reveal(lowers_at);
}

/// **A fed token is on every chip**, whichever its node is said to be on: every chip has the first
/// one's. What another node takes from it, it takes on its own chip (`lemma_everywhere_operand`).
pub proof fn lemma_fed_everywhere(u: Lowered, d: int, words: Seq<nat>, rows: int, v: FedValues)
    requires
        is_fed_node(u, d, words, rows, v),
    ensures
        on_every_chip(u, d),
{
    let (m, there) = (u.nodes[d].m, u.nodes[d].chip);
    reveal(on_every_chip);
    assert(lowers::<FeedToken>(words, rows, feed_operands(u.p.chips as int, v), m)) by {
        reveal(is_fed_node);
    }
    assert forall|r: ProgramLaunch, i: int, c: int|
        u.happened(r) && u.item(r, i) && u.request_known(r, i, d + 1) && 0 <= c
            < u.p.chips implies #[trigger] has_row_of(u, r, i, d, c) by {
        let w = u.start(r);
        assert(w.exact && w.chips == u.p.chips) by {
            reveal(world);
        }
        lemma_node_has_place(u, d, words, rows, v, (r, i));
        lemma_node_has_operands(u, d, words, rows, v, (r, i));
        lemma_same_token(v, (words, rows), m, w, (there, c), i);
        reveal(has_row_of);
    }
}

/// The operator has a value wherever its operands are known.
proof fn lemma_fed_defined(chips: int, v: FedValues, words: Seq<nat>, w: RunStart, c: int, i: int)
    requires
        all_known(feed_operands(chips, v), w, c, i),
    ensures
        feed_word_exact(words, tensors_of(feed_operands(chips, v), w, c, i)) is Some,
{
    reveal(tensors_at);
    let xs = feed_operands(chips, v);
    reveal(tensor_of);
    reveal(list_of);
    assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some) by {
        reveal(all_known);
    }
    let ins = tensors_of(xs, w, c, i);
    assert(ins[0].len() == 1);
    assert(ins[1].len() <= 1);
}

} // verus!
