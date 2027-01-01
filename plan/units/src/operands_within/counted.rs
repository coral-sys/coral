//! **An operand that goes on from a port that the host counts by a word names items of its call**,
//! by the facts that say what the word is (`counted_rows`).
//!
//! With `cut` the sum that ends the port, `len[r] - T[r + 1] + T[r]` and behind a window less
//! `low[t]`, and `K` the positions of a member, one fact is enough for the first item:
//! `cut <= K * had + K - 1`, no member is left out. The operand's first member that the port has
//! not is then of item `T[r] - cut + K * had + K - 1`, which is `T[r]` or behind it. The last
//! member's item is the reader, or for blocks the one that ends the last block that is closed at
//! the reader (`ClosedRows::whole`).
#[cfg(verus_keep_ghost)]
use crate::before_record::*;
#[cfg(verus_keep_ghost)]
use crate::counted_rows::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
#[cfg(verus_keep_ghost)]
use crate::paged_read::*;
#[cfg(verus_keep_ghost)]
use crate::request_tokens::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_one_apart, lemma_up_to_reader};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_sub;
use vstd::prelude::*;

verus! {

/// Port `p` is counted by the host's word, by the tokens of `f`, and an operand with the terms
/// `count` and `own` goes on from it in one of the two ways.
#[verifier::opaque]
pub(super) open spec fn counted(
    k: KernelContract,
    f: TokenOwners,
    p: int,
    count: Affine,
    own: OwnItems,
) -> bool {
    let port = k.inputs[p];
    &&& port.pin.get() == Some(f.pin()) && before_record_port(port)
    &&& k.items.linear == scaled_param(1, f.token_count_param)
    &&& goes_on_from(k, p, count, own)
    &&& exists|c: HostCount| #[trigger] c.of(port.view, port.members) && c.said(k, f.pin())
}

/// The value of entry `x` of a table, where it has one.
spec fn at(m: Mem, args: Args, b: TableAt, x: int) -> int {
    entry(m, args, b, x)->Some_0
}

/// `len[s] - T[s + 1] + T[s]`, and behind a window less `low[i]`.
spec fn cut_at(m: Mem, args: Args, c: HostCount, i: int, s: int) -> int {
    at(m, args, c.lens, s) - at(m, args, c.starts, s + 1) + at(m, args, c.starts, s) - (
    if c.low is Some {
        at(m, args, c.low->Some_0, i)
    } else {
        0
    })
}

/// The place of the host's word: the token's, or the request's.
spec fn place(c: HostCount, i: int, s: int) -> int {
    if c.low is Some {
        i
    } else {
        s
    }
}

/// The entries that the terms of token `i` of request `s` load have values.
spec fn all_there(m: Mem, args: Args, c: HostCount, i: int, s: int) -> bool {
    &&& entry(m, args, c.lens, s) is Some && entry(m, args, c.starts, s + 1) is Some
    &&& entry(m, args, c.starts, s) is Some && entry(m, args, c.had, place(c, i, s)) is Some
    &&& c.low is Some ==> entry(m, args, c.low->Some_0, i) is Some
}

// ---------------------------------------------------------------- Sums
/// A sum of three words.
pub(super) proof fn lemma_sum_three(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    w0: (int, Word),
    w1: (int, Word),
    w2: (int, Word),
)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![w0, w1, w2] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w0.1),
            word_value(m, args, pt, w1.1),
            word_value(m, args, pt, w2.1),
        ) {
            (Some(b), Some(x0), Some(x1), Some(x2)) => Some(b + w0.0 * x0 + w1.0 * x1 + w2.0 * x2),
            _ => None::<int>,
        },
{
    hide(word_value);
    reveal_with_fuel(sum_words, 4);
    let ws = seq![w0, w1, w2];
    assert(ws[0] == w0 && ws[1] == w1 && ws[2] == w2);
}

/// A sum of four words.
pub(super) proof fn lemma_sum_four(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    (w0, w1): ((int, Word), (int, Word)),
    (w2, w3): ((int, Word), (int, Word)),
)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![w0, w1, w2, w3] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w0.1),
            word_value(m, args, pt, w1.1),
            word_value(m, args, pt, w2.1),
            word_value(m, args, pt, w3.1),
        ) {
            (Some(b), Some(x0), Some(x1), Some(x2), Some(x3)) => Some(
                b + w0.0 * x0 + w1.0 * x1 + w2.0 * x2 + w3.0 * x3,
            ),
            _ => None::<int>,
        },
{
    hide(word_value);
    reveal_with_fuel(sum_words, 5);
    let ws = seq![w0, w1, w2, w3];
    assert(ws[0] == w0 && ws[1] == w1 && ws[2] == w2 && ws[3] == w3);
}

/// The facts of the contract's first launch hold in every memory of a call.
proof fn lemma_facts_hold(k: KernelContract, m: Mem, args: Args)
    requires
        k.events.len() > 0 && entry_int_pre_holds(k, args, m),
    ensures
        ints_hold(k.events[0].int_pre, m, args),
{
    let pre = k.events[0].int_pre;
    assert forall|x: int| 0 <= x < pre.len() implies !(pre[x] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] pre[x],
        IMap::empty(),
    ) by {
        assert(entry_fact(k, args, 0, pre[x])) by {
            reveal(entry_fact);
        }
        reveal(entry_int_pre_holds);
        assert(k.events[0].int_pre[x] == pre[x]);
    }
}

// ---------------------------------------------------------------- What the facts give
/// A pin with the guards of two tables has one table.
proof fn lemma_same_starts(a: TableAt, b: TableAt)
    requires
        own_row_of(a, 3) == own_row_of(b, 3),
    ensures
        a == b,
{
    let (x, y) = (own_row_of(a, 3)[0].words[0].1, own_row_of(b, 3)[0].words[0].1);
    assert(x == table(a, 0, 3) && y == table(b, 0, 3));
    assert(x.index.constant == a.at && y.index.constant == b.at);
}

/// The token and its request, as the facts of the contract need them.
spec fn token_there(k: KernelContract, f: TokenOwners, m: Mem, args: Args, i: int, s: int) -> bool {
    &&& k.items.linear == scaled_param(1, f.token_count_param) && entry_int_pre_holds(k, args, m)
    &&& f.held(m, args) && 0 <= i < f.live(args) && f.request_of(m, args, i, s)
}

/// What the bounds on the host's words ask of a token and its request (`lemma_word_bounds`).
proof fn lemma_token_in_pin(k: KernelContract, f: TokenOwners, m: Mem, args: Args, i: int, s: int)
    requires
        token_there(k, f, m, args, i, s),
    ensures
        pin_hit(m, args, f.pin(), i, s) && 0 <= s < pin_count(args, f.pin()),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(f.pin().count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) == Some(f.live(args)),
{
    assert(args.ints.contains_key(ParamId(f.r.s as nat)) && args.ints.contains_key(
        ParamId(f.token_count_param as nat),
    )) by {
        reveal(TokenOwners::held);
    }
    lemma_param_at(args, Seq::empty(), 1, f.r.s as nat);
    lemma_param_at(args, Seq::empty(), 1, f.token_count_param as nat);
    lemma_token_tie(m, args, f, pin_point(i, 0, s));
}

/// **Every word of the sum has a value, and no member of the port is left out.**
proof fn lemma_none_left_out(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    c: HostCount,
    i: int,
    s: int,
)
    requires
        token_there(k, f, m, args, i, s) && c.said(k, f.pin()),
    ensures
        c.starts == f.r.b && all_there(m, args, c, i, s),
        cut_at(m, args, c, i, s) <= c.block * at(m, args, c.had, place(c, i, s)) + c.block - 1,
{
    assert(f.pin().guards =~= own_row_of(f.r.b, 3));
    lemma_same_starts(c.starts, f.r.b);
    lemma_facts_hold(k, m, args);
    lemma_token_in_pin(k, f, m, args, i, s);
    lemma_word_bounds(k, m, args, f.pin(), c, (i, s));
    reveal(entries_known);
}

/// What the port counts at the token.
proof fn lemma_port_count(m: Mem, args: Args, port: Port, c: HostCount, i: int, s: int)
    requires
        c.of(port.view, port.members) && before_record_port(port) && all_there(m, args, c, i, s),
    ensures
        affine_pinned(port.members, 1),
        eval_affine(m, args, pin_point(i, 0, s), port.members) == Some(
            at(m, args, c.had, place(c, i, s)),
        ),
{
    let (pt, w) = (pin_point(i, 0, s), table(c.had, 0, c.by()));
    assert(port.members == (Affine { linear: lin_c(0), words: seq![(1int, w)] })) by {
        reveal(HostCount::of);
    }
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, c.had, 0, c.by());
    lemma_one_word_at(m, args, pt, lin_c(0), 1, w);
    reveal(affine_pinned);
    reveal(linear_pinned);
}

/// And what its sum is there.
proof fn lemma_port_cut(m: Mem, args: Args, port: Port, c: HostCount, i: int, s: int)
    requires
        c.of(port.view, port.members) && all_there(m, args, c, i, s),
    ensures
        affine_pinned(port_cut(port.view), 1) && port_cut(port.view).words.len() >= 3,
        eval_affine(m, args, pin_point(i, 0, s), port_cut(port.view)) == Some(
            cut_at(m, args, c, i, s),
        ),
{
    hide(word_value);
    let (pt, l) = (pin_point(i, 0, s), lin_c(0));
    let cut = port_cut(port.view);
    assert(cut == (Affine { linear: l, words: c.cut_words(3) })) by {
        reveal(HostCount::of);
    }
    let (x, y1, y0) = (
        (1int, table(c.lens, 0, 3)),
        (-1int, table(c.starts, 1, 3)),
        (1int, table(c.starts, 0, 3)),
    );
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, c.lens, 0, 3);
    lemma_table_at(m, args, pt, c.starts, 1, 3);
    lemma_table_at(m, args, pt, c.starts, 0, 3);
    match c.low {
        None => {
            assert(cut.words =~= seq![x, y1, y0]);
            lemma_sum_three(m, args, pt, l, x, y1, y0);
        },
        Some(low) => {
            let w = (-1int, table(low, 0, 0));
            lemma_table_at(m, args, pt, low, 0, 0);
            assert(cut.words =~= seq![x, y1, y0, w]);
            lemma_sum_four(m, args, pt, l, (x, y1), (y0, w));
        },
    }
    reveal(affine_pinned);
    reveal(linear_pinned);
}

/// The word of the closed blocks has a value, and they end at the token or before it.
proof fn lemma_closed_by(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    c: HostCount,
    x: ClosedRows,
    (i, s): (int, int),
)
    requires
        token_there(k, f, m, args, i, s) && c.starts == f.r.b,
        x.said(k, c, f.pin().count) && all_there(m, args, c, i, s),
    ensures
        entry(m, args, x.closed, i) is Some,
        c.block * at(m, args, x.closed, i) <= i + 1 + at(m, args, c.lens, s) - at(
            m,
            args,
            c.starts,
            s + 1,
        ),
{
    assert(f.pin().guards =~= own_row_of(c.starts, 3));
    lemma_facts_hold(k, m, args);
    lemma_token_in_pin(k, f, m, args, i, s);
    lemma_closed_bounds(k, m, args, f.pin(), (c, x), (i, s));
}

/// The two terms of an operand over blocks, in numbers.
proof fn lemma_closed_terms(m: Mem, args: Args, c: HostCount, x: ClosedRows, i: int, s: int)
    requires
        all_there(m, args, c, i, s) && entry(m, args, x.closed, i) is Some,
    ensures
        eval_affine(m, args, pin_point(i, 0, s), x.count()) == Some(at(m, args, x.closed, i)),
        eval_affine(m, args, pin_point(i, 0, s), x.last(c)) == Some(
            at(m, args, c.starts, s + 1) - at(m, args, c.lens, s) + c.block * at(
                m,
                args,
                x.closed,
                i,
            ) - 1,
        ),
        affine_pinned(x.count(), 1) && affine_pinned(x.last(c), 1),
{
    hide(word_value);
    let q = pin_point(i, 0, s);
    lemma_const_at(args, q, 0);
    lemma_const_at(args, q, -1);
    lemma_table_at(m, args, q, x.closed, 0, 0);
    lemma_table_at(m, args, q, c.lens, 0, 3);
    lemma_table_at(m, args, q, c.starts, 1, 3);
    lemma_one_word_at(m, args, q, lin_c(0), 1, table(x.closed, 0, 0));
    lemma_sum_three(
        m,
        args,
        q,
        lin_c(-1),
        (1int, table(c.starts, 1, 3)),
        (-1int, table(c.lens, 0, 3)),
        (c.block as int, table(x.closed, 0, 0)),
    );
    reveal(affine_pinned);
    reveal(linear_pinned);
}

// ---------------------------------------------------------------- The operand
/// The terms of an operand in numbers, where the port's pin finds the token's request.
proof fn lemma_terms_at(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    init: nat,
    a: Affine,
    (i, s): (int, int),
)
    requires
        k.inputs[init as int].pin.get() == Some(f.pin()) && affine_pinned(a, 1),
        pinned_at(m, args, f.pin(), i) == Some(s),
    ensures
        carry_eval(m, args, k, init, a, i) == eval_affine(m, args, pin_point(i, 0, s), a),
{
    reveal(carry_eval);
    reveal(pin_eval);
}

/// How many members an operand has that goes on from its port up to its reader: the port's sum and
/// the items from the request's first to this one.
proof fn lemma_text_count(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    (init, count): (nat, Affine),
    c: HostCount,
    (i, s): (int, int),
)
    requires
        ({
            let port = k.inputs[init as int];
            &&& port.pin.get() == Some(f.pin()) && before_record_port(port)
            &&& c.of(port.view, port.members) && count == up_to_token(port_cut(port.view))
        }),
        pinned_at(m, args, f.pin(), i) == Some(s),
        c.starts == f.r.b && all_there(m, args, c, i, s),
    ensures
        carry_eval(m, args, k, init, count, i) == Some(
            cut_at(m, args, c, i, s) + i - at(m, args, c.starts, s) + 1,
        ),
{
    hide(word_value);
    let (port, pt) = (k.inputs[init as int], pin_point(i, 0, s));
    lemma_port_cut(m, args, port, c, i, s);
    lemma_up_to_token_value(m, args, port, i, s);
    lemma_up_to_token_pinned(port_cut(port.view));
    lemma_table_at(m, args, pt, f.r.b, 0, 3);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(f.r.b, 0, 3));
    lemma_terms_at(k, f, m, args, init, count, (i, s));
}

/// Up to the reader: the first own item is `T[r] - cut + had`.
proof fn lemma_text_counted_within(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    o: Operand,
    c: HostCount,
    (i, s): (int, int),
)
    requires
        token_there(k, f, m, args, i, s) && pinned_at(m, args, f.pin(), i) == Some(s),
        at(m, args, f.r.b, s) >= 0,
        o matches Operand::Extended { init, count, own, .. } && counted(
            k,
            f,
            init as int,
            count,
            own,
        ) && c.of(k.inputs[init as int].view, k.inputs[init as int].members) && member_block(
            k.inputs[init as int].view,
        ) == 1,
        c.said(k, f.pin()),
    ensures
        operand_within(k, args, m, o, i),
{
    reveal(goes_on_from);
    reveal(counted);
    let (init, count, own) = (o->Extended_init, o->Extended_count, o->Extended_own);
    let port = k.inputs[init as int];
    assert(c.block == 1) by {
        reveal(HostCount::of);
    }
    lemma_none_left_out(k, f, m, args, c, i, s);
    lemma_port_count(m, args, port, c, i, s);
    lemma_text_count(k, f, m, args, (init, count), c, (i, s));
    lemma_up_to_reader(k, args, m, init, i);
    let had = member_count(m, args, port, i);
    assert(had == at(m, args, c.had, place(c, i, s))) by {
        reveal(pin_eval);
    }
    let n = carry_eval(m, args, k, init, count, i)->Some_0;
    lemma_one_apart(i, own.every, n, had);
    reveal(operand_within);
}

/// Over blocks: the first own item ends the first block that the port has not.
proof fn lemma_blocks_counted_within(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    o: Operand,
    (c, x): (HostCount, ClosedRows),
    (i, s): (int, int),
)
    requires
        token_there(k, f, m, args, i, s) && pinned_at(m, args, f.pin(), i) == Some(s),
        at(m, args, f.r.b, s) >= 0,
        o matches Operand::Extended { init, count, own, .. } && k.inputs[init as int].pin.get()
            == Some(f.pin()) && before_record_port(k.inputs[init as int]) && goes_on_by_blocks(
            k,
            init as int,
            count,
            own,
            c,
            x,
        ),
    ensures
        operand_within(k, args, m, o, i),
{
    reveal(goes_on_by_blocks);
    let (init, count, own) = (o->Extended_init, o->Extended_count, o->Extended_own);
    let port = k.inputs[init as int];
    assert(c.low is None) by {
        reveal(HostCount::of);
    }
    lemma_none_left_out(k, f, m, args, c, i, s);
    lemma_port_count(m, args, port, c, i, s);
    lemma_port_cut(m, args, port, c, i, s);
    lemma_closed_by(k, f, m, args, c, x, (i, s));
    lemma_closed_terms(m, args, c, x, i, s);
    lemma_terms_at(k, f, m, args, init, count, (i, s));
    lemma_terms_at(k, f, m, args, init, own.last, (i, s));
    let had = member_count(m, args, port, i);
    assert(had == at(m, args, c.had, s)) by {
        reveal(pin_eval);
    }
    let (b, n) = (c.block as int, at(m, args, x.closed, i));
    let last = carry_eval(m, args, k, init, own.last, i)->Some_0;
    assert(own.every as int == b);
    assert(extended_item(last, own.every, n, had) == last - b * n + b + b * had) by {
        lemma_mul_is_distributive_sub(b, n - 1, had);
        lemma_mul_is_distributive_sub(b, n, 1);
    }
    reveal(operand_within);
}

/// **An operand that goes on from a port with the host's word names items of its call.**
pub(super) proof fn lemma_counted_within(
    k: KernelContract,
    f: TokenOwners,
    m: Mem,
    args: Args,
    o: Operand,
    i: int,
    s: int,
)
    requires
        entry_int_pre_holds(k, args, m) && f.held(m, args) && 0 <= i < f.live(args),
        f.request_of(m, args, i, s) && entry(m, args, f.r.b, s)->Some_0 >= 0,
        o matches Operand::Extended { init, count, own, .. } && counted(
            k,
            f,
            init as int,
            count,
            own,
        ),
    ensures
        operand_within(k, args, m, o, i),
{
    let (init, count, own) = (o->Extended_init, o->Extended_count, o->Extended_own);
    let port = k.inputs[init as int];
    lemma_pin_request(m, args, f, i, s);
    assert(token_there(k, f, m, args, i, s)) by {
        reveal(counted);
    }
    reveal(goes_on_from);
    if member_block(port.view) == 1 {
        let c = choose|c: HostCount| #[trigger] c.of(port.view, port.members) && c.said(k, f.pin());
        assert(c.of(port.view, port.members) && c.said(k, f.pin())) by {
            reveal(counted);
        }
        lemma_text_counted_within(k, f, m, args, o, c, (i, s));
    } else {
        let (c, x) = choose|c: HostCount, x: ClosedRows| #[trigger]
            goes_on_by_blocks(k, init as int, count, own, c, x);
        assert(goes_on_by_blocks(k, init as int, count, own, c, x)) by {
            reveal(counted);
        }
        assert(port.pin.get() == Some(f.pin()) && before_record_port(port)) by {
            reveal(counted);
        }
        lemma_blocks_counted_within(k, f, m, args, o, (c, x), (i, s));
    }
}

} // verus!
