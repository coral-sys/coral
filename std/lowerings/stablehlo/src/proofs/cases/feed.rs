//! **The statement of a fed token is about the served port, and refuses wrong programs**
//! ([`crate::proofs::feed`]).
//!
//! The port is that of every merged step: an item has one member where its word is 1, and reads the
//! pick that its number names, with four conditions: the word is at least 1, the number is not
//! negative, below the last step's live picks, and below as many as the array has. The third is not
//! needed.
//!
//! The programs are for two rows on two chips. Row 0 takes the host's token 5, row 1 the first
//! chip's pick 7; the second chip has other numbers in the picks' place.
#[cfg(verus_keep_ghost)]
use super::{picked::*, *};
#[cfg(verus_keep_ghost)]
use crate::proofs::{feed::*, picked::*, rows::*, words::word_in};
#[cfg(verus_keep_ghost)]
use coral_op_dense::feed_token::FeedToken;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The served port
/// The view over the picks: `live` is a term, how many picks the last step left, less one.
spec fn fed_view(at: FedRun, rd: ByteReading, items: int, live: Linear, entries: int) -> View {
    let own = picked_view(at.pick, rd, items, entries);
    View {
        guards: seq![
            with_word(just(-1), 1, at.has),
            with_word(just(0), 1, at.pick),
            with_word(live, -1, at.pick),
            with_word(just(entries - 1), -1, at.pick),
        ],
        ..own
    }
}

/// The port: as many members as the item's word says.
spec fn fed_port(at: FedRun, rd: ByteReading, items: int, live: Linear, entries: int) -> Port {
    port(fed_view(at, rd, items, live, entries), with_word(just(0), 1, at.has))
}

/// An item's word, read where the count of its members is.
proof fn lemma_count_word(m: Mem, args: Args, at: PickedRun, i: int)
    requires
        word_in(at.table.element) == Some(at.kind) && begins_at_a_word(at),
        args.base.contains_key(at.table.buffer),
    ensures
        word_value(m, args, seq![i], item_word(at)) == word_of(at, m, args, i),
{
    let (pt, w) = (seq![i], item_word(at));
    reveal(word_of);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let (b, skip) = (word_width(at.kind) as int, at.table.start / word_width(at.kind) as int);
    assert(eval_linear(args, pt, w.index) == Some(skip + at.column + at.words * i));
    lemma_mul_is_commutative(at.words, i);
    lemma_fundamental_div_mod(at.table.start, b);
    let own = i * at.words + at.column;
    lemma_mul_is_distributive_add(b, skip, own);
    lemma_mul_is_commutative(b, own);
    assert(b * (skip + own) == at.table.start + own * b);
    assert(addr_plus(args.base[at.table.buffer], b * (skip + own)) == addr_plus(
        at.table.begins(args),
        own * b,
    ));
}

/// **The served port over the picks is one that `stands_fed` speaks of**, for any number of items
/// and any number of live picks.
proof fn the_served_port_feeds(at: FedRun, rd: ByteReading, items: int, live: Linear, entries: int)
    requires
        word_in(at.pick.table.element) == Some(at.pick.kind) && begins_at_a_word(at.pick),
        word_in(at.has.table.element) == Some(at.has.kind) && begins_at_a_word(at.has),
    ensures
        stands_fed(fed_port(at, rd, items, live, entries), rd, at, just(entries)),
{
    let p = fed_port(at, rd, items, live, entries);
    let q = read_by_all(p);
    let v = p.view;
    let nothing = Mem { bytes: IMap::empty() };
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, q, i) == 1 by {
        lemma_no_pin();
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
    }
    assert forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(at.pick.count as int) by {
        lemma_just(nothing, args, pt, at.pick.count as int);
    }
    assert forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[1]) == Some(1int) by {
        lemma_just(nothing, args, pt, 1);
    }
    assert forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.lane) == Some(0int) by {
        lemma_just(nothing, args, pt, 0);
    }
    assert forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.pick.count && in_items(v, args, point_of(i, e)) && #[trigger] guards_hold(
            m,
            args,
            point_of(i, e),
            v.guards,
        ) implies (word_of(at.pick, m, args, i) matches Some(n) && 0 <= n && (eval_linear(
        args,
        point_of(i, e),
        just(entries),
    ) matches Some(b) && n < b) && eval_affine(m, args, point_of(i, e), v.cells[0].offset) == Some(
        at.pick.array.start + number_at(run_at(at.pick, n), i, e) * width(at.pick.array.element),
    )) by {
        let pt = point_of(i, e);
        assert(v.guards[1] == with_word(just(0), 1, at.pick) && v.guards[3] == with_word(
            just(entries - 1),
            -1,
            at.pick,
        ));
        assert(eval_affine(m, args, pt, v.guards[1]) is Some && eval_affine(
            m,
            args,
            pt,
            v.guards[3],
        ) is Some);
        lemma_word_inside(m, args, at.pick, entries, i, e);
        lemma_just(m, args, pt, entries);
        let n = word_of(at.pick, m, args, i)->0;
        lemma_picked_offset(m, args, at.pick, width(at.pick.array.element) as int, n, i, e);
    }
    assert(stands_picked(q, rd, at.pick, just(entries))) by {
        reveal(stands_picked);
    }
    assert forall|m: Mem, args: Args, i: int|
        args.base.contains_key(at.has.table.buffer) implies #[trigger] member_count(m, args, p, i)
        == match word_of(at.has, m, args, i) {
        Some(n) => n,
        None => 0,
    } by {
        lemma_no_pin();
        lemma_just(m, args, seq![i], 0);
        lemma_with_word(m, args, seq![i], just(0), 1, at.has);
        lemma_count_word(m, args, at.has, i);
    }
    reveal(stands_fed);
}

// ---------------------------------------------------------------- Right and wrong programs
/// One integer for each of two rows, by chip and row.
spec fn table(e: Element, shape: Seq<u64>, of: spec_fn(int, int) -> int) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: Ty { element: e, shape },
            at: |c: int, i: HloIndex| HloNum::Int(of(c, i[0])),
        }
}

/// The host's words: a token, and the filler that it puts where the chips have the token.
spec fn host(i: int) -> int {
    if i == 0 {
        5
    } else {
        0x7fff_ffff
    }
}

/// What each row takes in: the host's token, and the pick 7 of the first chip.
spec fn given() -> FedValues {
    FedValues {
        leaf: table(Element::I32, seq![2, 1], |c: int, i: int| host(i)),
        picks: table(
            Element::I64,
            seq![2, 1],
            |c: int, i: int|
                if i == 0 {
                    3 + c
                } else {
                    7 + 2 * c
                },
        ),
        has: table(Element::I32, seq![2], |c: int, i: int| i),
    }
}

/// The token that a row has to take in, on both chips.
spec fn right(i: int) -> int {
    if i == 0 {
        5
    } else {
        7
    }
}

/// A run on two chips.
spec fn on_two() -> RunStart {
    RunStart {
        chips: 2,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: arbitrary(),
    }
}

/// The two rows' one i32.
spec fn tokens() -> Ty {
    Ty { element: Element::I32, shape: seq![2, 1] }
}

/// **A program that gives a row another token than its own is refused**, on whichever chip.
proof fn another_token_is_refused(out: HloMeaning, c: int, i: int)
    requires
        0 <= c < 2 && 0 <= i < 2,
        typed_as(out, tokens()),
        cell(out(on_two()), c, i, 0) != HloNum::Int(right(i)),
    ensures
        !lowers::<FeedToken>(seq![10], 2, feed_operands(2, given()), out),
{
    reveal(tensors_at);
    reveal(of_first_chip);
    let (v, w) = (given(), on_two());
    let xs = feed_operands(2, v);
    assert(typed_as(v.leaf, tokens()) && typed_as(
        v.picks,
        Ty { element: Element::I64, shape: seq![2, 1] },
    )) by {
        reveal(typed_as);
    }
    let leaf = of_first_chip(2, v.leaf);
    let l = fed_members(of_first_chip(2, v.has), of_first_chip(2, v.picks))(w, c, i);
    assert(cell(leaf(w), c, i, 0) == HloNum::Int(host(i)));
    assert(is_row(leaf(w), c, i)) by {
        reveal(is_row);
    }
    assert(index_at(of_first_chip(2, v.has)(w), c, i) == HloNum::Int(i));
    assert(is_list(Element::I64, l)) by {
        reveal(is_list);
    }
    assert(all_known(xs, w, c, i)) by {
        reveal(all_known);
        reveal(tensor_of);
        assert forall|a: int| 0 <= a < xs.len() implies tensors_at(xs[a], w, c, i) is Some by {
            assert(a == 0 || a == 1);
        }
    }
    lemma_feed_operands(2, v, w, c, i, 2);
    lemma_feed_exact(
        10,
        host(i),
        if i == 0 {
            None
        } else {
            Some(7)
        },
    );
    if lowers::<FeedToken>(seq![10], 2, xs, out) {
        assert(lowers_at::<FeedToken>(seq![10], xs, out, w, c, i)) by {
            reveal(lowers);
        }
        reveal(lowers_at);
        assert(out(w).ty == tokens()) by {
            reveal(typed_as);
        }
        assert(is_row(out(w), c, i) && row_of(out(w), c, i) == seq![right(i) as real]);
        reveal(is_row);
        reveal(row_of);
        let x = cell(out(w), c, i, 0);
        assert(row_of(out(w), c, i)[0] == real_of(x));
        assert(x is Int);
        assert(x->Int_0 as real == right(i) as real);
    }
}

/// The first chip's `n` is what every chip has.
proof fn lemma_given(made: HloMeaning, out: HloMeaning, c: int, i: int, n: int)
    requires
        0 <= c < 2 && 0 <= n < 10,
        typed_as(made, tokens()) && given_to_all(out, made, 2),
        cell(made(on_two()), 0, i, 0) == HloNum::Int(n),
    ensures
        cell(out(on_two()), c, i, 0) == HloNum::Int(n),
{
    reveal(of_first_chip);
    reveal(given_to_all);
    reveal(typed_as);
    assert(made(on_two()).ty == tokens());
    assert((of_first_chip(2, made)(on_two()).at)(c, seq![i, 0]) == HloNum::Int(n));
}

/// **The picks where the host's token is due, and the other way about**: a program that asks the
/// opposite of the word, which is also one with its two tokens exchanged.
proof fn the_wrong_side_is_refused(made: HloMeaning, out: HloMeaning)
    requires
        typed_as(out, tokens()) && typed_as(made, tokens()),
        takes_tokens(
            made,
            FedValues { has: table(Element::I32, seq![2], |c: int, i: int| 1 - i), ..given() },
            10,
            2,
        ),
        given_to_all(out, made, 2),
    ensures
        !lowers::<FeedToken>(seq![10], 2, feed_operands(2, given()), out),
{
    assert(cell(made(on_two()), 0, 0, 0) == HloNum::Int(3)) by {
        reveal(takes_tokens);
    }
    lemma_given(made, out, 0, 0, 3);
    another_token_is_refused(out, 0, 0);
}

/// **The neighbour's pick.**
proof fn the_neighbours_pick_is_refused(made: HloMeaning, out: HloMeaning)
    requires
        typed_as(out, tokens()) && typed_as(made, tokens()),
        takes_tokens(
            made,
            FedValues {
                picks: table(
                    Element::I64,
                    seq![2, 1],
                    |c: int, i: int|
                        if i == 0 {
                            7
                        } else {
                            3
                        },
                ),
                ..given()
            },
            10,
            2,
        ),
        given_to_all(out, made, 2),
    ensures
        !lowers::<FeedToken>(seq![10], 2, feed_operands(2, given()), out),
{
    assert(cell(made(on_two()), 0, 1, 0) == HloNum::Int(3)) by {
        reveal(takes_tokens);
    }
    lemma_given(made, out, 0, 1, 3);
    another_token_is_refused(out, 0, 1);
}

/// **Each chip its own picks**: the right calls, and the first chip's token not given to all. The
/// second chip takes 9.
proof fn a_chips_own_pick_is_refused(made: HloMeaning)
    requires
        typed_as(made, tokens()),
        takes_tokens(made, given(), 10, 2),
    ensures
        !lowers::<FeedToken>(seq![10], 2, feed_operands(2, given()), made),
{
    assert(cell(made(on_two()), 1, 1, 0) == HloNum::Int(9)) by {
        reveal(takes_tokens);
    }
    another_token_is_refused(made, 1, 1);
}

} // verus!
