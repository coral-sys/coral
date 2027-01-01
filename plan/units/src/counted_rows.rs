//! **The host's word for how many rows of its request a port has from before the step, and which
//! rows of the step an operand goes on with.**
//!
//! The sum that ends such a port is `len[r] - T[r + 1] + T[r]`, and behind a window less `low[t]`,
//! the first position that row `t` reads (`before_record::port_cut`). Two ports cannot count by it:
//! behind a window it is below 0 for a row far into a long step, and where a member stands for a
//! block of `K` positions the count is the sum divided by `K`, rounded down. There the host lays a
//! word in the count's place, `had[t]` for a row or `before[r]` for a request.
//!
//! **What the word is, the contract's first launch says itself,** by two facts that hold it from
//! both sides (`HostCount::said`): no member is behind the sum, and none is left out. They are
//! compared whole, words, factors and order, with the port's own tables. So a plan cannot take the
//! word of another window, of another row or of another length of block. That the word is never
//! below 0, which is the third fact of the text, is asked by the rule of points: of a count that
//! can be, it takes no port.
//!
//! **An operand goes on from such a port in one of two ways** (`goes_on_from`): with every row up
//! to the reader, or, over blocks, with the rows that each end one, up to the last block that is
//! closed at the reader (`ClosedRows`).
#![allow(
    clippy::manual_map,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::before_record::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::paged_read::*;
use crate::point_terms::{copy_linear_term, number};
use crate::read_check::{fact_in, one_dim, one_word_data, table_data};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
#[cfg(verus_keep_ghost)]
use crate::read_points::{lemma_next_word, lemma_three_words};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_factor_one;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_up_to_reader;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
#[cfg(verus_keep_ghost)]
use crate::request_tokens::{lemma_fact_one, lemma_one_word_at};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The tables by which the host says how many rows a port has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostCount {
    /// The length of each request after the step.
    pub lens: TableAt,
    /// The first row of each request in the step, and behind the last one the number of rows.
    pub starts: TableAt,
    /// The first position that each row reads, behind a window.
    pub low: Option<TableAt>,
    /// The count: of each row behind a window, else of each request.
    pub had: TableAt,
    /// How many positions a member stands for.
    pub block: i64,
}

impl HostCount {
    /// `len[r] - T[r + 1] + T[r]`, and `- low[t]` behind a window, for the row at coordinate 0 and
    /// the request at coordinate `r`.
    // verus-lint: allow(no-new-open-spec): the words of one sum, compared whole
    pub open spec fn cut_words(self, r: nat) -> Seq<(int, Word)> {
        let all = seq![
            (1int, table(self.lens, 0, r)),
            (-1int, table(self.starts, 1, r)),
            (1int, table(self.starts, 0, r)),
        ];
        match self.low {
            None => all,
            Some(low) => all.push((-1int, table(low, 0, 0))),
        }
    }

    /// The words of `cut_words` with the other sign.
    // verus-lint: allow(no-new-open-spec): the words of one sum, compared whole
    pub open spec fn less_cut_words(self, r: nat) -> Seq<(int, Word)> {
        let all = seq![
            (-1int, table(self.lens, 0, r)),
            (1int, table(self.starts, 1, r)),
            (-1int, table(self.starts, 0, r)),
        ];
        match self.low {
            None => all,
            Some(low) => all.push((1int, table(low, 0, 0))),
        }
    }

    /// The coordinate of a port that the word goes by: the row, or the pinned one, the request.
    // verus-lint: allow(no-new-open-spec): one of two coordinates
    pub open spec fn by(self) -> nat {
        if self.low is Some {
            0
        } else {
            3
        }
    }

    /// The port with view `v` and count `members` has these tables. A block of more than one
    /// position has no window here.
    #[verifier::opaque]
    pub open spec fn of(self, v: View, members: Affine) -> bool {
        &&& v.guards.len() >= 3 && v.guards[2].words == self.cut_words(3)
        &&& self.block >= 1 && self.block == member_block(v)
        &&& self.low is Some ==> self.block == 1
        &&& members.words == seq![(1int, table(self.had, 0, self.by()))]
    }

    /// `c >= 0` for each request, or behind a window for each row and its request, and there only
    /// where `more` holds too. `rows` and `reqs` are how many there are.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn for_each(
        self,
        rows: Linear,
        reqs: Linear,
        more: Seq<Affine>,
        c: Affine,
    ) -> MemAssert {
        if self.low is Some {
            MemAssert::AllHold {
                rank: 2,
                bounds: seq![rows, reqs],
                guards: own_row_of(self.starts, 1) + more,
                conclusion: c,
            }
        } else {
            MemAssert::AllHold { rank: 1, bounds: seq![reqs], guards: Seq::empty(), conclusion: c }
        }
    }

    /// The request's coordinate in a fact.
    // verus-lint: allow(no-new-open-spec): one of two coordinates
    pub open spec fn in_fact(self) -> nat {
        if self.low is Some {
            1
        } else {
            0
        }
    }

    /// `sum < block * had + block`: no row that the port could show is left out.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn none_left_out(self, rows: Linear, reqs: Linear) -> MemAssert {
        let words = seq![(self.block as int, table(self.had, 0, 0))] + self.less_cut_words(
            self.in_fact(),
        );
        self.for_each(rows, reqs, Seq::empty(), Affine { linear: lin_c(self.block - 1), words })
    }

    /// `block * had <= sum`, behind a window where `had` is 1 or more: no member of the port is
    /// behind the sum.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn none_too_many(self, rows: Linear, reqs: Linear) -> MemAssert {
        let words = self.cut_words(self.in_fact()).push(
            (-(self.block as int), table(self.had, 0, 0)),
        );
        let some = Affine { linear: lin_c(-1), words: seq![(1int, table(self.had, 0, 0))] };
        self.for_each(rows, reqs, seq![some], Affine { linear: lin_c(0), words })
    }

    /// **The first launch of `k` says of the word what it is,** at a port whose pin `pin` finds the
    /// row's request by the same table of starts.
    // verus-lint: allow(no-new-open-spec): the names proof reads both facts from it
    pub open spec fn said(self, k: KernelContract, pin: Pin) -> bool {
        &&& pin.guards == own_row_of(self.starts, 3)
        &&& said_first(k, self.none_left_out(k.items.linear, pin.count))
        &&& said_first(k, self.none_too_many(k.items.linear, pin.count))
    }
}

/// `T[r] <= t` and `t < T[r + 1]`, for the row `t` at coordinate 0, the request at coordinate `r`
/// and the table `T`: 1 in a fact, 3 at a port.
// verus-lint: allow(no-new-open-spec): two guards, named
pub open spec fn own_row_of(starts: TableAt, r: nat) -> Seq<Affine> {
    seq![
        Affine { linear: dims_lin(0, seq![(1, 0)]), words: seq![(-1int, table(starts, 0, r))] },
        Affine { linear: dims_lin(-1, seq![(-1, 0)]), words: seq![(1int, table(starts, 1, r))] },
    ]
}

/// `of` is not below 0 at each row of the step, coordinate 0, and the request that has the row,
/// coordinate 1, by the table `starts`.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn at_own_rows(starts: TableAt, rows: Linear, reqs: Linear, of: Affine) -> MemAssert {
    MemAssert::AllHold {
        rank: 2,
        bounds: seq![rows, reqs],
        guards: own_row_of(starts, 1),
        conclusion: of,
    }
}

/// The first launch of `k` has the integer fact `a`.
// verus-lint: allow(no-new-open-spec): the names proof reads facts by it
pub open spec fn said_first(k: KernelContract, a: MemAssert) -> bool {
    k.events.len() > 0 && k.events[0].int_pre.contains(a)
}

/// **Port `p`, which has positions from before the step, counts them rightly:** by the sum that
/// ends it, or by a word of the host that the first launch says to be the number of members under
/// that sum.
#[verifier::opaque]
pub open spec fn word_said(k: KernelContract, p: int) -> bool {
    let port = k.inputs[p];
    port.members == port_cut(port.view) || (port.pin.get() matches Some(pin) && exists|c: HostCount|
     #[trigger]
        c.of(port.view, port.members) && c.said(k, pin))
}

/// The rows of the step that each end a block, up to the last one that is closed at the reader:
/// `closed[t]` blocks of its request are closed at row `t`.
pub struct ClosedRows {
    /// The word of each row.
    pub closed: TableAt,
}

impl ClosedRows {
    /// The operand has a member for each closed block.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn count(self) -> Affine {
        Affine { linear: lin_c(0), words: seq![(1int, table(self.closed, 0, 0))] }
    }

    /// The last of them is the row that ends the last closed block, `T[r + 1] - len[r] +
    /// block * closed[t] - 1`. Where none is closed in the step it is a row of no request, or of
    /// another one, and no member is taken there.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn last(self, c: HostCount) -> Affine {
        let words = seq![
            (1int, table(c.starts, 1, 3)),
            (-1int, table(c.lens, 0, 3)),
            (c.block as int, table(self.closed, 0, 0)),
        ];
        Affine { linear: lin_c(-1), words }
    }

    /// `block * closed[t]` is no more than the row's own position plus one: no open block counts.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn whole(self, c: HostCount, rows: Linear, reqs: Linear) -> MemAssert {
        let words = seq![
            (1int, table(c.lens, 0, 1)),
            (-1int, table(c.starts, 1, 1)),
            (-(c.block as int), table(self.closed, 0, 0)),
        ];
        at_own_rows(c.starts, rows, reqs, Affine { linear: dims_lin(1, seq![(1, 0)]), words })
    }

    /// And one block more would be more than that: no closed one is left out.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn all(self, c: HostCount, rows: Linear, reqs: Linear) -> MemAssert {
        let words = seq![
            (-1int, table(c.lens, 0, 1)),
            (1int, table(c.starts, 1, 1)),
            (c.block as int, table(self.closed, 0, 0)),
        ];
        let of = Affine { linear: dims_lin(c.block - 2, seq![(-1, 0)]), words };
        at_own_rows(c.starts, rows, reqs, of)
    }

    /// The first launch of `k` says of the word what it is.
    // verus-lint: allow(no-new-open-spec): the names proof reads both facts from it
    pub open spec fn said(self, k: KernelContract, c: HostCount, reqs: Linear) -> bool {
        &&& said_first(k, self.whole(c, k.items.linear, reqs))
        &&& said_first(k, self.all(c, k.items.linear, reqs))
    }
}

/// An operand goes on from port `p` with the rows of the step that each end a block, by the port's
/// own tables.
#[verifier::opaque]
pub open spec fn goes_on_by_blocks(
    k: KernelContract,
    p: int,
    count: Affine,
    own: OwnItems,
    c: HostCount,
    x: ClosedRows,
) -> bool {
    let port = k.inputs[p];
    &&& c.block >= 2 && c.of(port.view, port.members)
    &&& port.pin.get() matches Some(pin) && c.said(k, pin) && x.said(k, c, pin.count)
    &&& count == x.count()
    &&& own.every == c.block && own.last == x.last(c)
}

/// **How an operand goes on from port `p`, which has the positions from before the step** (`count`
/// and `own`, its terms): with every row up to the reader, where a member is a position; or with
/// the rows that each end a block.
#[verifier::opaque]
pub open spec fn goes_on_from(k: KernelContract, p: int, count: Affine, own: OwnItems) -> bool {
    let v = k.inputs[p].view;
    if member_block(v) == 1 {
        count == up_to_token(port_cut(v)) && own == up_to_reader()
    } else {
        exists|c: HostCount, x: ClosedRows| #[trigger] goes_on_by_blocks(k, p, count, own, c, x)
    }
}

// ---------------------------------------------------------------- What the facts give
/// What the first launch says holds where its facts do.
proof fn lemma_said_first(k: KernelContract, m: Mem, args: Args, a: MemAssert)
    requires
        said_first(k, a) && a is AllHold && ints_hold(k.events[0].int_pre, m, args),
    ensures
        fact_holds(m, args, a),
{
    let pre = k.events[0].int_pre;
    let i = choose|i: int| 0 <= i < pre.len() && pre[i] == a;
    assert(pre[i] == a);
}

/// One guard over row `i` and entry `q + more` of a table is worth the same in a fact over both as
/// at a port's pin.
proof fn lemma_own_guard_moved(
    m: Mem,
    args: Args,
    b: TableAt,
    (more, c, k, w): (int, int, int, int),
    (i, q): (int, int),
)
    ensures
        eval_affine(
            m,
            args,
            seq![i, q],
            Affine { linear: dims_lin(c, seq![(k, 0)]), words: seq![(w, table(b, more, 1))] },
        ) == eval_affine(
            m,
            args,
            pin_point(i, 0, q),
            Affine { linear: dims_lin(c, seq![(k, 0)]), words: seq![(w, table(b, more, 3))] },
        ),
{
    let (pt, at) = (seq![i, q], pin_point(i, 0, q));
    lemma_table_at(m, args, pt, b, more, 1);
    lemma_table_at(m, args, at, b, more, 3);
    lemma_token_guard(m, args, pt, c, k, w, table(b, more, 1));
    lemma_token_guard(m, args, at, c, k, w, table(b, more, 3));
}

/// The guards by which a pin finds the request `q` of row `i` hold in a fact over both.
proof fn lemma_own_row_moved(m: Mem, args: Args, starts: TableAt, i: int, q: int)
    requires
        guards_hold(m, args, pin_point(i, 0, q), own_row_of(starts, 3)),
    ensures
        guards_hold(m, args, seq![i, q], own_row_of(starts, 1)),
{
    hide(eval_affine);
    let at = pin_point(i, 0, q);
    let here = own_row_of(starts, 3);
    lemma_guard_at(m, args, at, here, 0);
    lemma_guard_at(m, args, at, here, 1);
    lemma_own_guard_moved(m, args, starts, (0, 0, 1, -1), (i, q));
    lemma_own_guard_moved(m, args, starts, (1, -1, -1, 1), (i, q));
    reveal(guards_hold);
}

/// Two lists of guards that hold hold together.
proof fn lemma_guards_both(m: Mem, args: Args, pt: Point, a: Seq<Affine>, b: Seq<Affine>)
    requires
        guards_hold(m, args, pt, a) && guards_hold(m, args, pt, b),
    ensures
        guards_hold(m, args, pt, a + b),
{
    hide(eval_affine);
    reveal(guards_hold);
    assert forall|g: int| 0 <= g < (a + b).len() implies match eval_affine(
        m,
        args,
        pt,
        #[trigger] (a + b)[g],
    ) {
        Some(x) => x >= 0,
        None => false,
    } by {
        if g < a.len() {
            assert((a + b)[g] == a[g]);
        } else {
            assert((a + b)[g] == b[g - a.len()]);
        }
    }
}

/// No guard holds always.
proof fn lemma_no_guards(m: Mem, args: Args, pt: Point)
    ensures
        guards_hold(m, args, pt, Seq::empty()),
{
    reveal(guards_hold);
}

/// Where a list of words has a sum, each has a value.
proof fn lemma_each_word_known(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len() && sum_words(m, args, pt, ws, n) is Some,
    ensures
        forall|x: int| 0 <= x < n ==> word_value(m, args, pt, (#[trigger] ws[x]).1) is Some,
    decreases n,
{
    hide(word_value);
    if n > 0 {
        lemma_each_word_known(m, args, pt, ws, (n - 1) as nat);
    }
}

/// Row `i` and its request `q`, which the pin finds, are a point of a fact over rows and requests.
proof fn lemma_row_fact(
    m: Mem,
    args: Args,
    starts: TableAt,
    pin: Pin,
    rows: Linear,
    (more, c): (Seq<Affine>, Affine),
    (i, q): (int, int),
)
    requires
        pin.guards == own_row_of(starts, 3) && pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(
            args,
            pin,
        ),
        linear_dims_below(rows, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), rows) matches Some(n) && 0 <= i < n,
        guards_hold(m, args, seq![i, q], more),
        fact_holds(
            m,
            args,
            MemAssert::AllHold {
                rank: 2,
                bounds: seq![rows, pin.count],
                guards: own_row_of(starts, 1) + more,
                conclusion: c,
            },
        ),
    ensures
        eval_affine(m, args, seq![i, q], c) matches Some(y) && y >= 0,
{
    hide(eval_affine);
    let pt = seq![i, q];
    let bs = seq![rows, pin.count];
    lemma_linear_prefix(args, pt, Seq::empty(), rows, 0);
    lemma_linear_prefix(args, pt, Seq::empty(), pin.count, 0);
    assert(in_box(args, pt, 2, bs)) by {
        assert(bs[0] == rows && bs[1] == pin.count);
        assert(pt[0] == i && pt[1] == q);
        reveal(in_box);
    }
    lemma_own_row_moved(m, args, starts, i, q);
    lemma_guards_both(m, args, pt, own_row_of(starts, 1), more);
    lemma_all_hold(
        m,
        args,
        MemAssert::AllHold {
            rank: 2,
            bounds: bs,
            guards: own_row_of(starts, 1) + more,
            conclusion: c,
        },
        pt,
    );
}

/// The port's tables have an entry for row `i` and its request `q`.
#[verifier::opaque]
pub open spec fn entries_known(m: Mem, args: Args, c: HostCount, i: int, q: int) -> bool {
    &&& entry(m, args, c.lens, q) is Some
    &&& entry(m, args, c.starts, q + 1) is Some && entry(m, args, c.starts, q) is Some
    &&& c.low matches Some(low) ==> entry(m, args, low, i) is Some
}

/// The words of the port's sum with the other sign, behind the host's word, give a value to each
/// table of the port.
proof fn lemma_entries_of_words(
    m: Mem,
    args: Args,
    c: HostCount,
    pt: Point,
    r: nat,
    (i, q): (int, int),
    had: (int, Word),
)
    requires
        r < pt.len() && pt[r as int] == q && (c.low is Some ==> pt[0] == i),
        sum_words(
            m,
            args,
            pt,
            seq![had] + c.less_cut_words(r),
            (seq![had] + c.less_cut_words(r)).len(),
        ) is Some,
    ensures
        entries_known(m, args, c, i, q),
{
    hide(word_value);
    hide(entry);
    reveal(entries_known);
    let ws = seq![had] + c.less_cut_words(r);
    lemma_each_word_known(m, args, pt, ws, ws.len());
    lemma_table_at(m, args, pt, c.lens, 0, r);
    lemma_table_at(m, args, pt, c.starts, 1, r);
    lemma_table_at(m, args, pt, c.starts, 0, r);
    assert(ws[1].1 == table(c.lens, 0, r) && ws[2].1 == table(c.starts, 1, r) && ws[3].1 == table(
        c.starts,
        0,
        r,
    ));
    if let Some(low) = c.low {
        lemma_table_at(m, args, pt, low, 0, 0);
        assert(ws.len() == 5 && ws[4].1 == table(low, 0, 0));
    }
}

/// A term of an item is worth at the pin's value what it is worth to an operand.
proof fn lemma_carry_at(k: KernelContract, p: int, m: Mem, args: Args, a: Affine, i: int, q: int)
    requires
        0 <= p < k.inputs.len() && affine_pinned(a, 1),
        k.inputs[p].pin.get() matches Some(pin) && pinned_at(m, args, pin, i) == Some(q),
    ensures
        carry_eval(m, args, k, p as nat, a, i) == eval_affine(m, args, pin_point(i, 0, q), a),
{
    assert(seq![i].len() == 1 && seq![i][0] == i);
    reveal(carry_eval);
    reveal(pin_eval);
}

/// What the first launch says of the word gives a value to each table of the port.
pub(crate) proof fn lemma_entries_known(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entries_known(m, args, c, i, q),
{
    hide(word_value);
    let rows = k.items.linear;
    lemma_said_first(k, m, args, c.none_left_out(rows, pin.count));
    let had = (c.block as int, table(c.had, 0, 0));
    let words = seq![had] + c.less_cut_words(c.in_fact());
    let sum = Affine { linear: lin_c(c.block - 1), words };
    if c.low is Some {
        let pt = seq![i, q];
        lemma_no_guards(m, args, pt);
        assert(own_row_of(c.starts, 1) + Seq::empty() =~= own_row_of(c.starts, 1));
        lemma_row_fact(m, args, c.starts, pin, rows, (Seq::empty(), sum), (i, q));
        lemma_entries_of_words(m, args, c, pt, 1, (i, q), had);
    } else {
        let pt = seq![q];
        lemma_linear_prefix(args, pt, Seq::empty(), pin.count, 0);
        lemma_fact_one(m, args, pin.count, sum, q);
        lemma_entries_of_words(m, args, c, pt, 0, (i, q), had);
    }
}

/// The port's sum for row `i` of request `q`, by the entries of its tables.
// verus-lint: allow(no-new-open-spec): one sum over table entries
pub open spec fn old_rows_of(m: Mem, args: Args, c: HostCount, i: int, q: int) -> int {
    entry(m, args, c.lens, q)->Some_0 - entry(m, args, c.starts, q + 1)->Some_0 + entry(
        m,
        args,
        c.starts,
        q,
    )->Some_0 - (match c.low {
        Some(low) => entry(m, args, low, i)->Some_0,
        None => 0,
    })
}

/// Behind `n` words that are worth `had`, a word with the value `x`.
proof fn lemma_add_word(
    (m, args, pt): (Mem, Args, Point),
    ws: Seq<(int, Word)>,
    n: nat,
    k: int,
    w: Word,
    had: int,
    x: int,
)
    requires
        n < ws.len() && ws[n as int] == (k, w) && word_value(m, args, pt, w) == Some(x),
        n == 0 && had == 0 || sum_words(m, args, pt, ws, n) == Some(had),
    ensures
        sum_words(m, args, pt, ws, n + 1) == Some(had + k * x),
{
    hide(word_value);
    lemma_next_word(m, args, pt, ws, n, k, w);
}

/// Behind a word without a value no sum has one.
proof fn lemma_no_sum(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        1 <= n && ws.len() > 0 && word_value(m, args, pt, ws[0].1) is None,
    ensures
        sum_words(m, args, pt, ws, n) is None,
    decreases n,
{
    hide(word_value);
    if n > 1 {
        lemma_no_sum(m, args, pt, ws, (n - 1) as nat);
    }
}

/// `cut_words` at a point whose coordinate `r` is the request.
proof fn lemma_cut_value(m: Mem, args: Args, c: HostCount, pt: Point, r: nat, (i, q): (int, int))
    requires
        r < pt.len() && pt[r as int] == q && (c.low is Some ==> pt[0] == i),
        entries_known(m, args, c, i, q),
    ensures
        sum_words(m, args, pt, c.cut_words(r), c.cut_words(r).len()) == Some(
            old_rows_of(m, args, c, i, q),
        ),
{
    hide(word_value);
    hide(entry);
    reveal(entries_known);
    let ws = c.cut_words(r);
    assert(ws.len() == if c.low is Some {
        4int
    } else {
        3
    });
    lemma_table_at(m, args, pt, c.lens, 0, r);
    lemma_table_at(m, args, pt, c.starts, 1, r);
    lemma_table_at(m, args, pt, c.starts, 0, r);
    let (len, next, first) = (
        entry(m, args, c.lens, q)->Some_0,
        entry(m, args, c.starts, q + 1)->Some_0,
        entry(m, args, c.starts, q)->Some_0,
    );
    lemma_add_word((m, args, pt), ws, 0, 1, table(c.lens, 0, r), 0, len);
    lemma_add_word((m, args, pt), ws, 1, -1, table(c.starts, 1, r), len, next);
    lemma_add_word((m, args, pt), ws, 2, 1, table(c.starts, 0, r), len - next, first);
    if let Some(low) = c.low {
        lemma_table_at(m, args, pt, low, 0, 0);
        let old = len - next + first;
        lemma_add_word(
            (m, args, pt),
            ws,
            3,
            -1,
            table(low, 0, 0),
            old,
            entry(m, args, low, i)->Some_0,
        );
        assert(ws.len() == 4);
    } else {
        assert(ws.len() == 3);
    }
}

/// A word behind the others adds what it is worth.
proof fn lemma_one_more_word(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, w: (int, Word))
    ensures
        sum_words(m, args, pt, ws.push(w), (ws.len() + 1) as nat) == match (
            sum_words(m, args, pt, ws, ws.len()),
            word_value(m, args, pt, w.1),
        ) {
            (Some(a), Some(x)) => Some(a + w.0 * x),
            _ => None::<int>,
        },
{
    hide(word_value);
    hide(entry);
    let all = ws.push(w);
    lemma_same_words(m, args, pt, all, ws, ws.len());
    assert(all[ws.len() as int] == w);
}

/// The first `n` words of two lists are worth the same if they are the same.
proof fn lemma_same_words(
    m: Mem,
    args: Args,
    pt: Point,
    a: Seq<(int, Word)>,
    b: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= a.len() && n <= b.len() && forall|x: int| 0 <= x < n ==> a[x] == b[x],
    ensures
        sum_words(m, args, pt, a, n) == sum_words(m, args, pt, b, n),
    decreases n,
{
    hide(word_value);
    hide(entry);
    if n > 0 {
        lemma_same_words(m, args, pt, a, b, (n - 1) as nat);
    }
}

/// `block` times the word in front of `less_cut_words`.
proof fn lemma_less_cut_value(
    m: Mem,
    args: Args,
    c: HostCount,
    (pt, r): (Point, nat),
    (i, q): (int, int),
    block: int,
    w: Word,
)
    requires
        r < pt.len() && pt[r as int] == q && (c.low is Some ==> pt[0] == i),
        entries_known(m, args, c, i, q),
    ensures
        ({
            let ws = seq![(block, w)] + c.less_cut_words(r);
            sum_words(m, args, pt, ws, ws.len()) == match word_value(m, args, pt, w) {
                Some(x) => Some(block * x - old_rows_of(m, args, c, i, q)),
                None => None::<int>,
            }
        }),
{
    hide(word_value);
    hide(entry);
    reveal(entries_known);
    let ws = seq![(block, w)] + c.less_cut_words(r);
    assert(ws.len() == if c.low is Some {
        5int
    } else {
        4
    });
    lemma_table_at(m, args, pt, c.lens, 0, r);
    lemma_table_at(m, args, pt, c.starts, 1, r);
    lemma_table_at(m, args, pt, c.starts, 0, r);
    let (len, next, first) = (
        entry(m, args, c.lens, q)->Some_0,
        entry(m, args, c.starts, q + 1)->Some_0,
        entry(m, args, c.starts, q)->Some_0,
    );
    if let Some(x) = word_value(m, args, pt, w) {
        let had = block * x;
        lemma_add_word((m, args, pt), ws, 0, block, w, 0, x);
        lemma_add_word((m, args, pt), ws, 1, -1, table(c.lens, 0, r), had, len);
        lemma_add_word((m, args, pt), ws, 2, 1, table(c.starts, 1, r), had - len, next);
        lemma_add_word((m, args, pt), ws, 3, -1, table(c.starts, 0, r), had - len + next, first);
        if let Some(low) = c.low {
            lemma_table_at(m, args, pt, low, 0, 0);
            let all = had - len + next - first;
            lemma_add_word(
                (m, args, pt),
                ws,
                4,
                1,
                table(low, 0, 0),
                all,
                entry(m, args, low, i)->Some_0,
            );
        }
    } else {
        assert(ws[0] == (block, w));
        lemma_no_sum(m, args, pt, ws, ws.len());
    }
}

impl HostCount {
    /// Row `i` or its request `q`, whichever the word goes by.
    spec fn place(self, i: int, q: int) -> int {
        if self.low is Some {
            i
        } else {
            q
        }
    }
}

/// `lemma_word_at_least`, where the host's word is a row's.
proof fn lemma_at_least_by_row(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.low is Some,
        entries_known(m, args, c, i, q),
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && old_rows_of(m, args, c, i, q)
            < c.block * had + c.block,
{
    hide(word_value);
    let (rows, block, had) = (k.items.linear, c.block as int, table(c.had, 0, 0));
    let below = Affine {
        linear: lin_c(block - 1),
        words: seq![(block, had)] + c.less_cut_words(c.in_fact()),
    };
    lemma_said_first(k, m, args, c.none_left_out(rows, pin.count));
    let pt = seq![i, q];
    lemma_no_guards(m, args, pt);
    assert(own_row_of(c.starts, 1) + Seq::empty() =~= own_row_of(c.starts, 1));
    lemma_row_fact(m, args, c.starts, pin, rows, (Seq::empty(), below), (i, q));
    lemma_table_at(m, args, pt, c.had, 0, 0);
    lemma_const_at(args, pt, block - 1);
    lemma_less_cut_value(m, args, c, (pt, 1), (i, q), block, had);
}

/// `lemma_word_at_least`, where the host's word is a request's.
proof fn lemma_at_least_by_request(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.low is None,
        entries_known(m, args, c, i, q),
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && old_rows_of(m, args, c, i, q)
            < c.block * had + c.block,
{
    hide(word_value);
    let (rows, block, had) = (k.items.linear, c.block as int, table(c.had, 0, 0));
    let below = Affine {
        linear: lin_c(block - 1),
        words: seq![(block, had)] + c.less_cut_words(c.in_fact()),
    };
    lemma_said_first(k, m, args, c.none_left_out(rows, pin.count));
    let pt = seq![q];
    lemma_linear_prefix(args, pt, Seq::empty(), pin.count, 0);
    lemma_fact_one(m, args, pin.count, below, q);
    lemma_table_at(m, args, pt, c.had, 0, 0);
    lemma_const_at(args, pt, block - 1);
    lemma_less_cut_value(m, args, c, (pt, 0), (i, q), block, had);
}

/// The half of what the first launch says that leaves no row out, in numbers.
proof fn lemma_word_at_least(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entries_known(m, args, c, i, q),
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && old_rows_of(m, args, c, i, q)
            < c.block * had + c.block,
{
    lemma_entries_known(k, m, args, pin, c, (i, q));
    if c.low is Some {
        lemma_at_least_by_row(k, m, args, pin, c, (i, q));
    } else {
        lemma_at_least_by_request(k, m, args, pin, c, (i, q));
    }
}

/// `lemma_word_at_most`, where the host's word is a row's.
proof fn lemma_at_most_by_row(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.low is Some,
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
        entries_known(m, args, c, i, q),
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && (c.low is None || had >= 1),
    ensures
        c.block * entry(m, args, c.had, c.place(i, q))->Some_0 <= old_rows_of(m, args, c, i, q),
{
    hide(word_value);
    let (rows, block, had) = (
        k.items.linear,
        c.block as int,
        (-c.block as int, table(c.had, 0, 0)),
    );
    let cut = c.cut_words(c.in_fact());
    let above = Affine { linear: lin_c(0), words: cut.push(had) };
    lemma_said_first(k, m, args, c.none_too_many(rows, pin.count));
    lemma_mul_unary_negation(block, entry(m, args, c.had, c.place(i, q))->Some_0);
    let pt = seq![i, q];
    let some = Affine { linear: lin_c(-1), words: seq![(1int, table(c.had, 0, 0))] };
    lemma_table_at(m, args, pt, c.had, 0, 0);
    lemma_const_at(args, pt, -1);
    lemma_one_word_at(m, args, pt, lin_c(-1), 1, table(c.had, 0, 0));
    assert(guards_hold(m, args, pt, seq![some])) by {
        reveal(guards_hold);
    }
    lemma_row_fact(m, args, c.starts, pin, rows, (seq![some], above), (i, q));
    lemma_const_at(args, pt, 0);
    lemma_cut_value(m, args, c, pt, 1, (i, q));
    lemma_one_more_word(m, args, pt, cut, had);
}

/// `lemma_word_at_most`, where the host's word is a request's.
proof fn lemma_at_most_by_request(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.low is None,
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
        entries_known(m, args, c, i, q),
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && (c.low is None || had >= 1),
    ensures
        c.block * entry(m, args, c.had, c.place(i, q))->Some_0 <= old_rows_of(m, args, c, i, q),
{
    hide(word_value);
    let (rows, block, had) = (
        k.items.linear,
        c.block as int,
        (-c.block as int, table(c.had, 0, 0)),
    );
    let cut = c.cut_words(c.in_fact());
    let above = Affine { linear: lin_c(0), words: cut.push(had) };
    lemma_said_first(k, m, args, c.none_too_many(rows, pin.count));
    lemma_mul_unary_negation(block, entry(m, args, c.had, c.place(i, q))->Some_0);
    let pt = seq![q];
    lemma_linear_prefix(args, pt, Seq::empty(), pin.count, 0);
    lemma_fact_one(m, args, pin.count, above, q);
    lemma_table_at(m, args, pt, c.had, 0, 0);
    lemma_const_at(args, pt, 0);
    lemma_cut_value(m, args, c, pt, 0, (i, q));
    lemma_one_more_word(m, args, pt, cut, had);
}

/// The other half, by which no member is behind the port's sum.
proof fn lemma_word_at_most(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
        entries_known(m, args, c, i, q),
        entry(m, args, c.had, c.place(i, q)) matches Some(had) && (c.low is None || had >= 1),
    ensures
        c.block * entry(m, args, c.had, c.place(i, q))->Some_0 <= old_rows_of(m, args, c, i, q),
{
    if c.low is Some {
        lemma_at_most_by_row(k, m, args, pin, c, (i, q));
    } else {
        lemma_at_most_by_request(k, m, args, pin, c, (i, q));
    }
}

/// What the first launch says of the word, in numbers: `had` is the word's value.
pub(crate) proof fn lemma_word_bounds(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    c: HostCount,
    (i, q): (int, int),
)
    requires
        c.said(k, pin) && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entries_known(m, args, c, i, q),
        entry(
            m,
            args,
            c.had,
            if c.low is Some {
                i
            } else {
                q
            },
        ) matches Some(had) && {
            &&& old_rows_of(m, args, c, i, q) < c.block * had + c.block
            &&& c.low is None || had >= 1 ==> c.block * had <= old_rows_of(m, args, c, i, q)
        },
{
    lemma_word_at_least(k, m, args, pin, c, (i, q));
    let had = entry(m, args, c.had, c.place(i, q))->Some_0;
    if c.low is None || had >= 1 {
        lemma_word_at_most(k, m, args, pin, c, (i, q));
    }
}

/// **The port has as many members as its sum has whole blocks.** With `s` the value of the port's
/// sum (`port_cut`) for item `i`, whose pin is `q`, `h` the members and `k` the positions of a
/// member: `s < k * h + k`, and `k * h <= s` where there is a member. So `h` is `s / k`, rounded
/// down, or 0 where the sum is below 0: that `h` is not below 0 is what `members_defined` says.
pub proof fn lemma_word_is_the_count(k: KernelContract, p: int, m: Mem, args: Args, i: int, q: int)
    requires
        0 <= p < k.inputs.len() && before_record_port(k.inputs[p]) && word_said(k, p),
        affine_pinned(k.inputs[p].members, 1),
        members_defined(m, args, k.inputs[p], i),
        k.events.len() > 0 && ints_hold(k.events[0].int_pre, m, args),
        linear_dims_below(k.items.linear, 0),
        k.inputs[p].pin.get() matches Some(pin) && linear_dims_below(pin.count, 0) && pinned_at(
            m,
            args,
            pin,
            i,
        ) == Some(q),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        ({
            let port = k.inputs[p];
            let (h, block) = (member_count(m, args, port, i), member_block(port.view));
            eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view)) matches Some(s) && {
                &&& s < block * h + block
                &&& h >= 1 ==> block * h <= s
            }
        }),
{
    hide(word_value);
    reveal(word_said);
    let port = k.inputs[p];
    let pin = port.pin.get()->Some_0;
    let (pt, cut) = (pin_point(i, 0, q), port_cut(port.view));
    lemma_pinned_at(m, args, pin, i, q);
    assert(seq![i].len() == 1 && seq![i][0] == i);
    assert(eval_affine(m, args, pt, port.members) matches Some(h) && h >= 0 && member_count(
        m,
        args,
        port,
        i,
    ) == h) by {
        reveal(pin_eval);
    }
    if port.members == cut {
        lemma_factor_one(member_block(port.view), member_count(m, args, port, i));
    } else {
        let c = choose|c: HostCount| #[trigger] c.of(port.view, port.members) && c.said(k, pin);
        lemma_word_bounds(k, m, args, pin, c, (i, q));
        reveal(HostCount::of);
        assert(cut.words == c.cut_words(3));
        lemma_cut_known(m, args, port, c, i, q);
        lemma_const_at(args, pt, 0);
        lemma_table_at(m, args, pt, c.had, 0, c.by());
        lemma_one_word_at(m, args, pt, lin_c(0), 1, table(c.had, 0, c.by()));
        assert(port.members == (Affine {
            linear: lin_c(0),
            words: seq![(1int, table(c.had, 0, c.by()))],
        }));
    }
}

/// What the first launch says of the closed blocks, in numbers: `n` is the word's value for row
/// `i`, whose request is `q`.
pub(crate) proof fn lemma_closed_bounds(
    k: KernelContract,
    m: Mem,
    args: Args,
    pin: Pin,
    (c, x): (HostCount, ClosedRows),
    (i, q): (int, int),
)
    requires
        pin.guards == own_row_of(c.starts, 3) && x.said(k, c, pin.count),
        k.events.len() > 0 && ints_hold(k.events[0].int_pre, m, args),
        pin_hit(m, args, pin, i, q) && 0 <= q < pin_count(args, pin),
        linear_dims_below(k.items.linear, 0) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        entry(m, args, x.closed, i) matches Some(n) && entry(m, args, c.lens, q) matches Some(len)
            && entry(m, args, c.starts, q + 1) matches Some(end) && c.block * n <= len - end + i + 1
            < c.block * n + c.block,
{
    hide(word_value);
    hide(entry);
    let (at, rows, block) = (seq![i, q], k.items.linear, c.block as int);
    let (whole, all) = (x.whole(c, rows, pin.count), x.all(c, rows, pin.count));
    lemma_said_first(k, m, args, whole);
    lemma_said_first(k, m, args, all);
    lemma_no_guards(m, args, at);
    assert(own_row_of(c.starts, 1) + Seq::empty() =~= own_row_of(c.starts, 1));
    let (a, b) = (whole->AllHold_conclusion, all->AllHold_conclusion);
    lemma_row_fact(m, args, c.starts, pin, rows, (Seq::empty(), a), (i, q));
    lemma_row_fact(m, args, c.starts, pin, rows, (Seq::empty(), b), (i, q));
    let (len, end, closed) = (table(c.lens, 0, 1), table(c.starts, 1, 1), table(x.closed, 0, 0));
    lemma_table_at(m, args, at, c.lens, 0, 1);
    lemma_table_at(m, args, at, c.starts, 1, 1);
    lemma_table_at(m, args, at, x.closed, 0, 0);
    lemma_dims_one(args, at, 1, 1, 0);
    lemma_dims_one(args, at, block - 2, -1, 0);
    lemma_three_words(m, args, at, a.linear, (1, -1, -block), (len, end, closed));
    lemma_three_words(m, args, at, b.linear, (-1, 1, block), (len, end, closed));
    if let Some(n) = word_value(m, args, at, closed) {
        lemma_mul_unary_negation(block, n);
    }
}

/// `last` at the pin's value, by the entries of its tables.
proof fn lemma_last_value(m: Mem, args: Args, c: HostCount, x: ClosedRows, i: int, q: int)
    requires
        entry(m, args, x.closed, i) is Some && entry(m, args, c.lens, q) is Some,
        entry(m, args, c.starts, q + 1) is Some,
    ensures
        ({
            let (n, len) = (entry(m, args, x.closed, i)->Some_0, entry(m, args, c.lens, q)->Some_0);
            let (end, pt) = (entry(m, args, c.starts, q + 1)->Some_0, pin_point(i, 0, q));
            &&& eval_affine(m, args, pt, x.last(c)) == Some(end - len + c.block * n - 1)
            &&& eval_affine(m, args, pt, x.count()) == Some(n)
        }),
{
    hide(word_value);
    hide(entry);
    let (pt, block) = (pin_point(i, 0, q), c.block as int);
    let (len, end, closed) = (table(c.lens, 0, 3), table(c.starts, 1, 3), table(x.closed, 0, 0));
    lemma_table_at(m, args, pt, c.lens, 0, 3);
    lemma_table_at(m, args, pt, c.starts, 1, 3);
    lemma_table_at(m, args, pt, x.closed, 0, 0);
    lemma_const_at(args, pt, 0);
    lemma_const_at(args, pt, -1);
    lemma_three_words(m, args, pt, lin_c(-1), (1, -1, block), (end, len, closed));
    lemma_one_word_at(m, args, pt, lin_c(0), 1, closed);
}

/// What `goes_on_by_blocks` says, part by part.
proof fn lemma_by_blocks_parts(
    k: KernelContract,
    p: int,
    (count, own): (Affine, OwnItems),
    c: HostCount,
    x: ClosedRows,
)
    requires
        goes_on_by_blocks(k, p, count, own, c, x),
    ensures
        k.inputs[p].pin.get() matches Some(pin) && pin.guards == own_row_of(c.starts, 3) && x.said(
            k,
            c,
            pin.count,
        ),
        c.block == member_block(k.inputs[p].view) && own.every == c.block,
        count == x.count() && own.last == x.last(c),
        port_cut(k.inputs[p].view).words[0].1 == table(c.lens, 0, 3),
        port_cut(k.inputs[p].view).words[1].1 == table(c.starts, 1, 3),
{
    reveal(goes_on_by_blocks);
    reveal(HostCount::of);
}

/// **An operand that goes on by blocks has a member for each block that is closed at the item, and
/// its last one is the row that ends the last of them.** With `n` the value of `count` for item
/// `i`, whose pin is `q`, `k` the positions of a block, `len` and `end` the values of the first two
/// words of the port's sum, the request's length after the step and the end of its rows in it:
/// `len - end + i + 1` is the item's own position, counted from 1.
pub proof fn lemma_closed_is_the_count(
    k: KernelContract,
    p: int,
    m: Mem,
    args: Args,
    (count, own): (Affine, OwnItems),
    i: int,
    q: int,
)
    requires
        0 <= p < k.inputs.len() && before_record_port(k.inputs[p]) && goes_on_from(
            k,
            p,
            count,
            own,
        ),
        member_block(k.inputs[p].view) >= 2,
        affine_pinned(count, 1) && affine_pinned(own.last, 1),
        k.events.len() > 0 && ints_hold(k.events[0].int_pre, m, args),
        linear_dims_below(k.items.linear, 0),
        k.inputs[p].pin.get() matches Some(pin) && linear_dims_below(pin.count, 0) && pinned_at(
            m,
            args,
            pin,
            i,
        ) == Some(q),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        ({
            let v = k.inputs[p].view;
            let (block, ws, pt) = (member_block(v), port_cut(v).words, pin_point(i, 0, q));
            &&& own.every == block
            &&& carry_eval(m, args, k, p as nat, count, i) matches Some(n) && word_value(
                m,
                args,
                pt,
                ws[0].1,
            ) matches Some(len) && word_value(m, args, pt, ws[1].1) matches Some(end) && {
                &&& block * n <= len - end + i + 1 < block * n + block
                &&& carry_eval(m, args, k, p as nat, own.last, i) == Some(end - len + block * n - 1)
            }
        }),
{
    hide(word_value);
    reveal(goes_on_from);
    let port = k.inputs[p];
    let pin = port.pin.get()->Some_0;
    let pt = pin_point(i, 0, q);
    lemma_pinned_at(m, args, pin, i, q);
    let (c, x) = choose|c: HostCount, x: ClosedRows| #[trigger]
        goes_on_by_blocks(k, p, count, own, c, x);
    lemma_by_blocks_parts(k, p, (count, own), c, x);
    lemma_closed_bounds(k, m, args, pin, (c, x), (i, q));
    lemma_last_value(m, args, c, x, i, q);
    lemma_carry_at(k, p, m, args, count, i, q);
    lemma_carry_at(k, p, m, args, own.last, i, q);
    lemma_table_at(m, args, pt, c.lens, 0, 3);
    lemma_table_at(m, args, pt, c.starts, 1, 3);
}

/// So the port's sum has a value there.
proof fn lemma_cut_known(m: Mem, args: Args, port: Port, c: HostCount, i: int, q: int)
    requires
        c.of(port.view, port.members) && entries_known(m, args, c, i, q),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), port_cut(port.view)) == Some(
            old_rows_of(m, args, c, i, q),
        ),
        affine_pinned(port_cut(port.view), 1),
{
    hide(word_value);
    hide(entry);
    reveal(HostCount::of);
    let pt = pin_point(i, 0, q);
    lemma_const_at(args, pt, 0);
    lemma_cut_value(m, args, c, pt, 3, (i, q));
    assert(port_cut(port.view).words == c.cut_words(3));
    reveal(affine_pinned);
    reveal(linear_pinned);
}

/// **Both terms of an operand that goes on from port `p` have a value at item `i`,** wherever the
/// port's count has one and the first launch's facts hold.
pub(crate) proof fn lemma_goes_on_known(
    k: KernelContract,
    p: int,
    m: Mem,
    args: Args,
    (count, own): (Affine, OwnItems),
    i: int,
)
    requires
        0 <= p < k.inputs.len() && before_record_port(k.inputs[p]) && word_said(k, p)
            && goes_on_from(k, p, count, own),
        affine_pinned(count, 1) && affine_pinned(own.last, 1) && affine_pinned(
            k.inputs[p].members,
            1,
        ),
        members_defined(m, args, k.inputs[p], i),
        k.events.len() > 0 && ints_hold(k.events[0].int_pre, m, args),
        linear_dims_below(k.items.linear, 0),
        k.inputs[p].pin.get() matches Some(pin) && linear_dims_below(pin.count, 0),
        eval_linear(args, Seq::empty(), k.items.linear) matches Some(n) && 0 <= i < n,
    ensures
        carry_eval(m, args, k, p as nat, count, i) is Some,
        carry_eval(m, args, k, p as nat, own.last, i) is Some,
{
    reveal(word_said);
    reveal(goes_on_from);
    let port = k.inputs[p];
    let pin = port.pin.get()->Some_0;
    assert(seq![i].len() == 1 && seq![i][0] == i);
    assert(pinned_at(m, args, pin, i) is Some && (port.members == port_cut(port.view)
        ==> eval_affine(
        m,
        args,
        pin_point(i, 0, pinned_at(m, args, pin, i)->Some_0),
        port.members,
    ) is Some)) by {
        reveal(pin_eval);
    }
    let q = pinned_at(m, args, pin, i)->Some_0;
    lemma_pinned_at(m, args, pin, i, q);
    if member_block(port.view) == 1 {
        if port.members != port_cut(port.view) {
            let c = choose|c: HostCount| #[trigger] c.of(port.view, port.members) && c.said(k, pin);
            lemma_entries_known(k, m, args, pin, c, (i, q));
            lemma_cut_known(m, args, port, c, i, q);
        }
        lemma_up_to_token(m, args, port, i, q);
        lemma_up_to_reader(k, args, m, p as nat, i);
        reveal(carry_eval);
    } else {
        lemma_closed_is_the_count(k, p, m, args, (count, own), i, q);
    }
}

// ---------------------------------------------------------------- The check
/// The table whose entry `coordinate + more` the word is, if its place fits.
fn table_of(w: &WordData, more: i64) -> (r: Option<TableAt>)
    ensures
        r matches Some(b) ==> b.at + more == w.index.constant && b.buf == w.buffer.0,
{
    match w.index.constant.checked_sub(more) {
        Some(at) => Some(TableAt { buf: w.buffer.0, at }),
        None => None,
    }
}

/// `w` with its factor is `k` times entry `coordinate d + more` of `b`.
fn word_at(w: &(i64, WordData), k: i64, b: TableAt, more: i64, d: u64) -> (ok: bool)
    ensures
        ok ==> w.0 == k && w.1.den() == table(b, more as int, d as nat),
{
    w.0 == k && table_is(&w.1, b, more, d)
}

/// The tables of the host's word at a port that counts by one, if it has the form.
pub fn find_host_count(v: &ViewData, members: &AffineData) -> (r: Option<HostCount>)
    ensures
        r matches Some(c) ==> c.of(v.den(), members.den()) && c.starts.at < i64::MAX,
{
    let block = find_member_block(v, members)?;
    if members.words.len() != 1 || block > i64::MAX as u64 {
        return None;
    }
    proof {
        reveal(ViewData::den);
        reveal(HostCount::of);
    }
    let end = &v.guards[2];
    let ws = &end.words;
    assert(ws@.len() == end.den().words.len());
    let lens = table_of(&ws[0].1, 0)?;
    let starts = table_of(&ws[2].1, 0)?;
    if starts.at == i64::MAX || !word_at(&ws[0], 1, lens, 0, 3) || !word_at(
        &ws[1],
        -1,
        starts,
        1,
        3,
    ) || !word_at(&ws[2], 1, starts, 0, 3) {
        return None;
    }
    let low = if ws.len() == 4 {
        let low = table_of(&ws[3].1, 0)?;
        if !word_at(&ws[3], -1, low, 0, 0) || block != 1 {
            return None;
        }
        Some(low)
    } else {
        None
    };
    let had = table_of(&members.words[0].1, 0)?;
    if !word_at(
        &members.words[0],
        1,
        had,
        0,
        if low.is_some() {
            0
        } else {
            3
        },
    ) {
        return None;
    }
    let c = HostCount { lens, starts, low, had, block: block as i64 };
    proof {
        assert(end.den().words =~= c.cut_words(3));
        assert(members.den().words =~= seq![(1int, table(c.had, 0, c.by()))]);
    }
    Some(c)
}

/// The words of `cut_words` or, with `less`, of `less_cut_words`, behind those of `front`.
fn push_cut(c: &HostCount, less: bool, r: u64, front: Vec<(i64, WordData)>) -> (ws: Vec<
    (i64, WordData),
>)
    requires
        c.starts.at < i64::MAX,
    ensures
        ws@.len() == front@.len() + (if c.low is Some {
            4int
        } else {
            3
        }),
        forall|x: int| 0 <= x < front@.len() ==> ws@[x] == front@[x],
        forall|x: int|
            front@.len() <= x < ws@.len() ==> ((#[trigger] ws@[x]).0 as int, ws@[x].1.den()) == (
            if less {
                c.less_cut_words(r as nat)
            } else {
                c.cut_words(r as nat)
            })[x - front@.len()],
{
    let k: i64 = if less {
        -1
    } else {
        1
    };
    let mut ws = front;
    ws.push((k, table_data(c.lens, 0, r)));
    ws.push((-k, table_data(c.starts, 1, r)));
    ws.push((k, table_data(c.starts, 0, r)));
    if let Some(low) = c.low {
        ws.push((-k, table_data(low, 0, 0)));
    }
    ws
}

/// The data of `own_row_of`.
fn own_row_data(starts: TableAt, d: u64) -> (r: Vec<AffineData>)
    requires
        starts.at < i64::MAX,
    ensures
        affines_den(r@) == own_row_of(starts, d as nat),
{
    let r =
        vec![
        one_word_data(one_dim(0, 1, 0), -1, table_data(starts, 0, d)),
        one_word_data(one_dim(-1, -1, 0), 1, table_data(starts, 1, d)),
    ];
    assert(affines_den(r@) =~= own_row_of(starts, d as nat));
    r
}

/// A fact that stands in the data of the first launch stands in the launch.
proof fn lemma_found_first(k: ContractData, want: MemAssert)
    requires
        k.events@.len() > 0 && has_fact(k.events@[0].int_pre@, want),
    ensures
        said_first(k.den(), want),
{
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(has_fact);
    let pre = k.events@[0].int_pre@;
    let i = choose|i: int| 0 <= i < pre.len() && #[trigger] pre[i].den() == want;
    assert(k.den().events[0] == k.events@[0].den());
    assert(k.den().events[0].int_pre[i] == want);
}

/// `fact_in`, of the first launch of a contract.
fn check_said_first(
    k: &ContractData,
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    c: AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> said_first(
            k.den(),
            MemAssert::AllHold {
                rank: bounds@.len(),
                bounds: linears_den(bounds@),
                guards: affines_den(guards@),
                conclusion: c.den(),
            },
        ),
{
    if k.events.is_empty() {
        return false;
    }
    let ghost want = MemAssert::AllHold {
        rank: bounds@.len(),
        bounds: linears_den(bounds@),
        guards: affines_den(guards@),
        conclusion: c.den(),
    };
    let ok = fact_in(&k.events[0].int_pre, bounds, guards, c, steps);
    proof {
        if ok {
            lemma_found_first(*k, want);
        }
    }
    ok
}

/// `HostCount::said`, soundly.
fn check_said(k: &ContractData, c: &HostCount, pin: &PinData, steps: &mut u64) -> (ok: bool)
    requires
        c.starts.at < i64::MAX && c.block >= 1,
    ensures
        ok ==> c.said(k.den(), pin.den()),
{
    if !affines_eq(&pin.guards, &own_row_data(c.starts, 3)) {
        return false;
    }
    let reqs = &pin.count;
    assert(k.den().items == k.items.den()) by {
        reveal(ContractData::den);
    }
    assert(pin.den().guards =~= affines_den(pin.guards@) && pin.den().count == reqs.den());
    let (rows, slid) = (&k.items.linear, c.low.is_some());
    let r: u64 = if slid {
        1
    } else {
        0
    };
    let bounds = || -> (b: Vec<LinearData>)
        ensures
            b@.len() == (if slid {
                2int
            } else {
                1
            }),
            linears_den(b@) == (if slid {
                seq![rows.den(), reqs.den()]
            } else {
                seq![reqs.den()]
            }),
        {
            let b = if slid {
                vec![copy_linear_term(rows), copy_linear_term(reqs)]
            } else {
                vec![copy_linear_term(reqs)]
            };
            assert(linears_den(b@) =~= (if slid {
                seq![rows.den(), reqs.den()]
            } else {
                seq![reqs.den()]
            }));
            b
        };
    let had = || -> (w: WordData)
        ensures
            w.den() == table(c.had, 0, 0),
        { table_data(c.had, 0, 0) };
    let own = if slid {
        own_row_data(c.starts, 1)
    } else {
        Vec::new()
    };
    let below = AffineData {
        linear: number(c.block - 1),
        words: push_cut(c, true, r, vec![(c.block, had())]),
    };
    let ghost want = c.none_left_out(rows.den(), reqs.den());
    proof {
        let words = seq![(c.block as int, table(c.had, 0, 0))] + c.less_cut_words(c.in_fact());
        assert(below.den().words =~= words);
        assert(affines_den(own@) =~= (if slid {
            own_row_of(c.starts, 1) + Seq::empty()
        } else {
            Seq::empty()
        }));
    }
    if !check_said_first(k, bounds(), own, below, steps) {
        return false;
    }
    assert(said_first(k.den(), want));
    let mut guards = if slid {
        own_row_data(c.starts, 1)
    } else {
        Vec::new()
    };
    if slid {
        guards.push(one_word_data(number(-1), 1, had()));
    }
    let mut words = push_cut(c, false, r, Vec::new());
    words.push((-c.block, had()));
    let above = AffineData { linear: number(0), words };
    let ghost want = c.none_too_many(rows.den(), reqs.den());
    proof {
        let some = Affine { linear: lin_c(-1), words: seq![(1int, table(c.had, 0, 0))] };
        assert(above.den().words =~= c.cut_words(c.in_fact()).push(
            (-(c.block as int), table(c.had, 0, 0)),
        ));
        assert(affines_den(guards@) =~= (if slid {
            own_row_of(c.starts, 1) + seq![some]
        } else {
            Seq::empty()
        }));
    }
    let ok = check_said_first(k, bounds(), guards, above, steps);
    assert(ok ==> said_first(k.den(), want));
    ok
}

/// `word_said`, soundly, at a port that has the positions from before the record.
pub fn check_word_said(k: &ContractData, p: usize, steps: &mut u64) -> (ok: bool)
    requires
        p < k.inputs@.len() && before_record_port(k.den().inputs[p as int]),
    ensures
        ok ==> word_said(k.den(), p as int),
{
    let port = &k.inputs[p];
    proof {
        reveal(word_said);
        reveal(ContractData::den);
        assert(k.den().inputs[p as int] == port.den());
        assert(port.members.den().words.len() == port.members.words@.len());
    }
    if port.members.words.len() != 1 {
        return true;
    }
    let Some(pin) = &port.pin else { return false };
    let Some(c) = find_host_count(&port.view, &port.members) else { return false };
    proof {
        reveal(HostCount::of);
        lemma_pinned(pin.den());
    }
    check_said(k, &c, pin, steps)
}

/// `goes_on_by_blocks`, soundly, for the tables `c` of the port.
fn check_by_blocks_own(
    k: &ContractData,
    p: usize,
    count: &AffineData,
    own: &OwnItemsData,
    c: &HostCount,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < k.inputs@.len() && c.block >= 2 && c.starts.at < i64::MAX,
        c.of(k.den().inputs[p as int].view, k.den().inputs[p as int].members),
    ensures
        ok ==> exists|c: HostCount, x: ClosedRows| #[trigger]
            goes_on_by_blocks(k.den(), p as int, count.den(), own.den(), c, x),
{
    let port = &k.inputs[p];
    proof {
        reveal(ContractData::den);
        assert(k.den().inputs[p as int] == port.den());
    }
    let Some(pin) = &port.pin else { return false };
    if own.every != c.block as u64 || count.words.len() != 1 {
        return false;
    }
    let Some(closed) = table_of(&count.words[0].1, 0) else { return false };
    let one = one_word_data(number(0), 1, table_data(closed, 0, 0));
    let last = AffineData {
        linear: number(-1),
        words:
            vec![
            (1, table_data(c.starts, 1, 3)),
            (-1, table_data(c.lens, 0, 3)),
            (c.block, table_data(closed, 0, 0)),
        ],
    };
    if !affine_eq(count, &one) || !affine_eq(&own.last, &last) || !check_said(k, c, pin, steps) {
        return false;
    }
    let both = |rows: &LinearData, reqs: &LinearData| -> (b: Vec<LinearData>)
        ensures
            b@.len() == 2 && linears_den(b@) == seq![rows.den(), reqs.den()],
        {
            let b = vec![copy_linear_term(rows), copy_linear_term(reqs)];
            assert(linears_den(b@) =~= seq![rows.den(), reqs.den()]);
            b
        };
    let whole = AffineData {
        linear: one_dim(1, 1, 0),
        words:
            vec![
            (1, table_data(c.lens, 0, 1)),
            (-1, table_data(c.starts, 1, 1)),
            (-c.block, table_data(closed, 0, 0)),
        ],
    };
    let all = AffineData {
        linear: one_dim(c.block - 2, -1, 0),
        words:
            vec![
            (-1, table_data(c.lens, 0, 1)),
            (1, table_data(c.starts, 1, 1)),
            (c.block, table_data(closed, 0, 0)),
        ],
    };
    let x = ClosedRows { closed };
    let rows = &k.items.linear;
    proof {
        assert(last.den().words =~= x.last(*c).words);
        assert(whole.den().words =~= x.whole(
            *c,
            rows.den(),
            pin.count.den(),
        )->AllHold_conclusion.words);
        assert(all.den().words =~= x.all(
            *c,
            rows.den(),
            pin.count.den(),
        )->AllHold_conclusion.words);
    }
    let ok = check_said_first(k, both(rows, &pin.count), own_row_data(c.starts, 1), whole, steps)
        && check_said_first(k, both(rows, &pin.count), own_row_data(c.starts, 1), all, steps);
    proof {
        if ok {
            lemma_pinned(pin.den());
            reveal(goes_on_by_blocks);
            assert(k.den().items == k.items.den());
            assert(count.den() == x.count());
            assert(own.last.den() == x.last(*c));
            assert(x.said(k.den(), *c, pin.count.den()));
            assert(goes_on_by_blocks(k.den(), p as int, count.den(), own.den(), *c, x));
        }
    }
    ok
}

/// `goes_on_from`, soundly, for the terms of an operand that starts from port `p`.
pub fn check_goes_on_from(
    k: &ContractData,
    p: usize,
    count: &AffineData,
    own: &OwnItemsData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        p < k.inputs@.len(),
    ensures
        ok ==> goes_on_from(k.den(), p as int, count.den(), own.den()),
{
    let port = &k.inputs[p];
    proof {
        reveal(goes_on_from);
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().inputs[p as int] == port.den());
    }
    match find_member_block(&port.view, &port.members) {
        None => false,
        // The count up to the reader is read off the guard: its words are those of the sum.
        Some(1) => {
            let end = &port.view.guards[2];
            let ok = check_up_to_token(count, end) && own.check_up_to_reader();
            assert(up_to_token(end.den()) == up_to_token(port_cut(port.den().view)));
            ok
        },
        Some(_) => match find_host_count(&port.view, &port.members) {
            Some(c) => {
                proof {
                    reveal(HostCount::of);
                }
                c.block >= 2 && check_by_blocks_own(k, p, count, own, &c, steps)
            },
            None => false,
        },
    }
}

} // verus!
