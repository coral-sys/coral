//! The served attention read covers every position it promises: each live token has one request,
//! its member count is its own position plus one, and every position up to its own has a point.
//! `paged_read` shows that a point is the only one of its token, position and element; this module
//! shows that it is there.
//!
//! The view is `paged_read`'s (token `t`, position `j`, element, request `s`, page, cached position
//! in the page). Beside the guards that tie request, page and cached position, guard 2 stops at the
//! token's own position: `len[s] - T[s+1] + t - j >= 0`, for the lengths `len`. The member count is
//! `len[s] - T[s+1] + t + 1`, read at the token's request (the port's pin).
//!
//! Facts, at the memory the unit starts from (`ReadForm::facts`): the query starts `T` begin at 0,
//! never decrease, and reach the token count at the live request count; no length passes the
//! longest one; and a request's length is at least its tokens of this step. The first three give
//! every token its request, and the last a count of at least 1.
//!
//! Where a page keeps one cached position for a block of `k` positions (`ClosedAt`), member `j` is
//! the cached position of block `j`, and it stands for the position that ends it, `k * j + k - 1`.
//! A token reads the blocks closed up to its own position. How many those are is a word a token,
//! `closed[t]`: it is the count, and guard 2 is `closed[t] - 1 - j >= 0`. Three facts more fix it
//! for a token whose own position plus one is `own`: `closed[t] >= 0`; `own - k * closed[t] >= 0`,
//! no block that is open; and `k * closed[t] + k - 1 - own >= 0`, none that is closed is left out.
//! So `closed[t] = own / k` (`lemma_closed`).
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::request_tokens::*;
use crate::paged_read::*;
#[cfg(verus_keep_ghost)]
use crate::read_at_token::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `len[s] - T[s+1]`, as words, for the lengths `lens` and the query starts `b`.
// verus-lint: allow(no-new-open-spec): a constant list of two words, compared whole
pub open spec fn length_less_token_end(lens: TableAt, b: TableAt) -> Seq<(int, Word)> {
    seq![(1int, table(lens, 0, 3)), (-1int, table(b, 1, 3))]
}

/// `len[s] - T[s+1] + t - j`.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn room_to_own_position(lens: TableAt, b: TableAt) -> Affine {
    Affine { linear: dims_lin(0, seq![(1, 0), (-1, 1)]), words: length_less_token_end(lens, b) }
}

/// `len[s] - T[s+1] + t + 1`.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn count_of(lens: TableAt, b: TableAt) -> Affine {
    Affine { linear: dims_lin(1, seq![(1, 0)]), words: length_less_token_end(lens, b) }
}

/// Where a cached position of a page is kept once for a block of positions: how long a block is,
/// and the word a batch token that says how many are closed up to its own position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ClosedAt {
    /// Positions a block.
    pub block: i64,
    /// How many blocks are closed: entry `t` for batch token `t`.
    /// An earlier unit may have written it. That the read stays with its own request then rests on
    /// that unit's integer facts (`device_safe`): a count that is too large reaches old entries of
    /// the request's row of the page table, which may name another request's pages.
    pub closed: TableAt,
}

/// The guard on the member: `room_to_own_position`, or `closed[t] - 1 - j` where a member is a
/// block.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn member_guard(lens: TableAt, b: TableAt, ends: Option<ClosedAt>) -> Affine {
    match ends {
        None => room_to_own_position(lens, b),
        Some(w) => Affine {
            linear: dims_lin(-1, seq![(-1, 1)]),
            words: seq![(1int, table(w.closed, 0, 0))],
        },
    }
}

/// The member count: `count_of`, or `closed[t]` where a member is a block.
// verus-lint: allow(no-new-open-spec): a constant term, compared whole
pub open spec fn count_term(lens: TableAt, b: TableAt, ends: Option<ClosedAt>) -> Affine {
    match ends {
        None => count_of(lens, b),
        Some(w) => Affine { linear: lin_c(0), words: seq![(1int, table(w.closed, 0, 0))] },
    }
}

/// What the check reads off a paged read, besides the query starts.
pub ghost struct ReadForm {
    /// The query starts, the parameter of the live request count, positions a page and the requests
    /// the facts cover.
    pub r: TokenStarts,
    /// The table of the lengths.
    pub lens: TableAt,
    /// The parameter of the live token count.
    pub token_count_param: u64,
    /// The most members of a token: the longest length, or how many blocks it has.
    pub l: int,
    /// Elements a cached position.
    pub e: int,
    /// Block-table entries a request.
    pub c: int,
    /// `None`: every position has a cached one of its own.
    pub ends: Option<ClosedAt>,
}

impl ReadForm {
    /// Which request each token is of.
    // verus-lint: allow(no-new-open-spec): two fields, named
    pub open spec fn whose(self) -> TokenOwners {
        TokenOwners { r: self.r, token_count_param: self.token_count_param }
    }

    /// The longest length, in positions.
    // verus-lint: allow(no-new-open-spec): one product
    pub open spec fn places(self) -> int {
        match self.ends {
            None => self.l,
            Some(w) => w.block * self.l,
        }
    }

    /// The position is at most the token's own, or the block is closed.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn upto(self) -> Affine {
        member_guard(self.lens, self.r.b, self.ends)
    }

    /// The token's own position plus one, or how many blocks are closed up to it.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn count(self) -> Affine {
        count_term(self.lens, self.r.b, self.ends)
    }

    /// `t - T[s]` and `T[s+1] - 1 - t`, for a fact over (token `t`, request `s`).
    // verus-lint: allow(no-new-open-spec): two guards, named
    pub open spec fn own_token(self) -> Seq<Affine> {
        seq![
            Affine {
                linear: dims_lin(0, seq![(1, 0)]),
                words: seq![(-1int, table(self.r.b, 0, 1))],
            },
            Affine {
                linear: dims_lin(-1, seq![(-1, 0)]),
                words: seq![(1int, table(self.r.b, 1, 1))],
            },
        ]
    }

    /// `c >= 0` for every live token and its request where `more` holds too.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn for_tokens(self, more: Seq<Affine>, c: Affine) -> MemAssert {
        let bounds = seq![scaled_param(1, self.token_count_param), scaled_param(1, self.r.s)];
        MemAssert::AllHold { rank: 2, bounds, guards: self.own_token() + more, conclusion: c }
    }

    /// `closed[t] >= 0` for every live token.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn closed_low(self, w: ClosedAt) -> MemAssert {
        let conclusion = one_word(0, 1, table(w.closed, 0, 0));
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.token_count_param)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// The token's own position plus one, less the positions of its closed blocks: no block that it
    /// reads is open.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn whole_blocks(self, w: ClosedAt) -> Affine {
        let words = seq![
            (1int, table(self.lens, 0, 1)),
            (-1int, table(self.r.b, 1, 1)),
            (-(w.block as int), table(w.closed, 0, 0)),
        ];
        Affine { linear: dims_lin(1, seq![(1, 0)]), words }
    }

    /// One block more than the token's closed ones, less one position, less its own position plus
    /// one: no block that is closed is left out.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn no_block_more(self, w: ClosedAt) -> Affine {
        let words = seq![
            (-1int, table(self.lens, 0, 1)),
            (1int, table(self.r.b, 1, 1)),
            (w.block as int, table(w.closed, 0, 0)),
        ];
        Affine { linear: dims_lin(w.block - 2, seq![(-1, 0)]), words }
    }

    /// The three facts on the word of the closed blocks are among `pre`.
    #[verifier::opaque]
    pub open spec fn ends_facts(self, pre: Seq<AssertData>) -> bool {
        self.ends matches Some(w) ==> {
            &&& w.block >= 2 && has_fact(pre, self.closed_low(w))
            &&& has_fact(pre, self.for_tokens(Seq::empty(), self.whole_blocks(w))) && has_fact(
                pre,
                self.for_tokens(Seq::empty(), self.no_block_more(w)),
            )
        }
    }

    /// They hold at `m`.
    #[verifier::opaque]
    pub open spec fn ends_held(self, m: Mem, args: Args) -> bool {
        self.ends matches Some(w) ==> {
            &&& w.block >= 2 && fact_holds(m, args, self.closed_low(w))
            &&& fact_holds(m, args, self.for_tokens(Seq::empty(), self.whole_blocks(w)))
                && fact_holds(m, args, self.for_tokens(Seq::empty(), self.no_block_more(w)))
        }
    }

    /// The token's request: the one whose query starts hold it.
    // verus-lint: allow(no-new-open-spec): names one pin, compared whole
    pub open spec fn pin(self) -> Pin {
        self.whose().pin()
    }

    /// `p` is the paged read of the live tokens `items`.
    #[verifier::opaque]
    pub open spec fn port(self, p: Port, items: Affine) -> bool {
        let v = p.view;
        &&& self.r.shape(v)
        &&& items == (Affine {
            linear: scaled_param(1, self.token_count_param),
            words: Seq::empty(),
        })
        &&& v.bounds[0] == items.linear && v.bounds[1] == lin_c(self.l) && v.bounds[2] == lin_c(
            self.e,
        ) && v.bounds[4] == lin_c(self.c)
        &&& self.c * self.r.pp == self.l && self.r.pp > 0
        &&& v.guards[2] == self.upto()
        &&& p.members == self.count()
        &&& p.pin == pinned(self.pin())
    }

    /// `-T[0] >= 0`.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn starts_low(self) -> MemAssert {
        self.whose().starts_low()
    }

    /// `T[S] - N >= 0`, for the live requests `S` and tokens `N`.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn starts_end(self) -> MemAssert {
        self.whose().starts_end()
    }

    /// `l - len[x] >= 0` for every request the facts cover, `l` in positions.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn len_high(self) -> MemAssert {
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![lin_c(self.r.n)],
            guards: Seq::empty(),
            conclusion: Affine {
                linear: lin_c(self.places()),
                words: seq![(-1int, table(self.lens, 0, 0))],
            },
        }
    }

    /// `len[x] - T[x+1] + T[x] >= 0` for every live request.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn len_low(self) -> MemAssert {
        let words = seq![
            (1int, table(self.lens, 0, 0)),
            (-1int, table(self.r.b, 1, 0)),
            (1int, table(self.r.b, 0, 0)),
        ];
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.r.s)],
            guards: Seq::empty(),
            conclusion: Affine { linear: lin_c(0), words },
        }
    }

    /// The facts are among `pre`, and cover every request the launch may have.
    #[verifier::opaque]
    pub open spec fn facts(self, pre: Seq<AssertData>, ps: Seq<Ivl>) -> bool {
        &&& has_fact(pre, self.r.grows()) && has_fact(pre, self.starts_low()) && has_fact(
            pre,
            self.starts_end(),
        )
        &&& has_fact(pre, self.len_high()) && has_fact(pre, self.len_low()) && self.ends_facts(pre)
        &&& self.r.s < ps.len() && self.token_count_param < ps.len() && 0 <= ps[self.r.s as int].0
            && ps[self.r.s as int].1 <= self.r.n
    }

    /// The facts hold at `m`, for arguments in the frame.
    #[verifier::opaque]
    pub open spec fn held(self, m: Mem, args: Args) -> bool {
        &&& fact_holds(m, args, self.r.grows()) && fact_holds(m, args, self.starts_low())
            && fact_holds(m, args, self.starts_end())
        &&& fact_holds(m, args, self.len_high()) && fact_holds(m, args, self.len_low())
            && self.ends_held(m, args)
        &&& args.ints.contains_key(ParamId(self.r.s as nat)) && args.ints.contains_key(
            ParamId(self.token_count_param as nat),
        )
        &&& 0 <= self.requests(args) <= self.r.n
    }

    /// The live requests.
    // verus-lint: allow(no-new-open-spec): one argument
    pub open spec fn requests(self, args: Args) -> int {
        self.whose().requests(args)
    }

    /// The live tokens.
    // verus-lint: allow(no-new-open-spec): one argument
    pub open spec fn live(self, args: Args) -> int {
        self.whose().live(args)
    }

    /// Request `s` holds token `t`.
    // verus-lint: allow(no-new-open-spec): three comparisons of table entries
    pub open spec fn request_of(self, m: Mem, args: Args, t: int, s: int) -> bool {
        self.whose().request_of(m, args, t, s)
    }

    /// The own position, plus one, of token `t` of request `s`.
    // verus-lint: allow(no-new-open-spec): a sum of two table entries
    pub open spec fn own(self, m: Mem, args: Args, t: int, s: int) -> int {
        entry(m, args, self.lens, s)->Some_0 - entry(m, args, self.r.b, s + 1)->Some_0 + t + 1
    }

    /// How many members token `t` of request `s` has: one a position up to its own, or one a closed
    /// block.
    // verus-lint: allow(no-new-open-spec): one of two sums
    pub open spec fn members(self, m: Mem, args: Args, t: int, s: int) -> int {
        match self.ends {
            None => self.own(m, args, t, s),
            Some(w) => entry(m, args, w.closed, t)->Some_0,
        }
    }

    /// The words of the count of token `t` of request `s` have values.
    // verus-lint: allow(no-new-open-spec): three table entries
    pub open spec fn counted(self, m: Mem, args: Args, t: int, s: int) -> bool {
        &&& entry(m, args, self.lens, s) is Some && entry(m, args, self.r.b, s + 1) is Some
        &&& self.ends matches Some(w) ==> entry(m, args, w.closed, t) is Some
    }
}

// ---------------------------------------------------------------- The facts, entry by entry
/// `len[s] <= l`, in positions.
proof fn lemma_len_high(m: Mem, args: Args, f: ReadForm, s: int)
    requires
        f.held(m, args),
        0 <= s < f.requests(args),
    ensures
        entry(m, args, f.lens, s) matches Some(x) && x <= f.places(),
{
    reveal(ReadForm::held);
    let pt = seq![s];
    let len = table(f.lens, 0, 0);
    lemma_const_at(args, pt, f.r.n);
    lemma_const_at(args, pt, f.places());
    lemma_table_at(m, args, pt, f.lens, 0, 0);
    lemma_fact_one(
        m,
        args,
        lin_c(f.r.n),
        Affine { linear: lin_c(f.places()), words: seq![(-1int, len)] },
        s,
    );
    lemma_one_word_at(m, args, pt, lin_c(f.places()), -1, len);
}

/// `T[s+1] - T[s] <= len[s] <= l` for a live request.
pub proof fn lemma_length(m: Mem, args: Args, f: ReadForm, s: int)
    requires
        f.held(m, args),
        0 <= s < f.requests(args),
    ensures
        entry(m, args, f.lens, s) matches Some(x) && x <= f.places(),
        entry(m, args, f.r.b, s) is Some && entry(m, args, f.r.b, s + 1) is Some,
        entry(m, args, f.r.b, s + 1)->Some_0 - entry(m, args, f.r.b, s)->Some_0 <= entry(
            m,
            args,
            f.lens,
            s,
        )->Some_0,
{
    reveal(ReadForm::held);
    lemma_len_high(m, args, f, s);
    let pt = seq![s];
    lemma_const_at(args, pt, 0);
    lemma_param_at(args, pt, 1, f.r.s as nat);
    let (len, next, this) = (table(f.lens, 0, 0), table(f.r.b, 1, 0), table(f.r.b, 0, 0));
    lemma_table_at(m, args, pt, f.lens, 0, 0);
    lemma_table_at(m, args, pt, f.r.b, 1, 0);
    lemma_table_at(m, args, pt, f.r.b, 0, 0);
    let ws = seq![(1int, len), (-1int, next), (1int, this)];
    lemma_fact_one(m, args, scaled_param(1, f.r.s), Affine { linear: lin_c(0), words: ws }, s);
    lemma_three_words(m, args, pt, lin_c(0), (1, -1, 1), (len, next, this));
}

/// A fact over one coordinate, a parameter's value long, at `i`.
pub(crate) proof fn lemma_each_fact(m: Mem, args: Args, s: u64, c: Affine, i: int)
    requires
        fact_holds(
            m,
            args,
            MemAssert::AllHold {
                rank: 1,
                bounds: seq![scaled_param(1, s)],
                guards: Seq::empty(),
                conclusion: c,
            },
        ),
        args.ints.contains_key(ParamId(s as nat)) && 0 <= i < args.ints[ParamId(s as nat)],
    ensures
        eval_affine(m, args, seq![i], c) matches Some(y) && y >= 0,
{
    let pt = seq![i];
    lemma_param_at(args, pt, 1, s as nat);
    assert(in_box(args, pt, 1, seq![scaled_param(1, s)])) by {
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(
        m,
        args,
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, s)],
            guards: Seq::empty(),
            conclusion: c,
        },
        pt,
    );
}

/// The guards of a fact over the tokens and their requests hold at a token and its request.
pub(crate) proof fn lemma_own_token(m: Mem, args: Args, x: ReadForm, t: int, s: int)
    requires
        x.request_of(m, args, t, s),
    ensures
        guards_hold(m, args, seq![t, s], x.own_token()),
{
    hide(eval_affine);
    let (pt, b) = (seq![t, s], x.r.b);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(b, 0, 1));
    lemma_token_guard(m, args, pt, -1, -1, 1, table(b, 1, 1));
    lemma_table_at(m, args, pt, b, 0, 1);
    lemma_table_at(m, args, pt, b, 1, 1);
    reveal(guards_hold);
}

/// A fact over the tokens and their requests, at a token and its request where its further guards
/// hold.
pub(crate) proof fn lemma_tokens_at(
    m: Mem,
    args: Args,
    x: ReadForm,
    more: Seq<Affine>,
    c: Affine,
    at: (int, int),
)
    requires
        x.held(m, args),
        fact_holds(m, args, x.for_tokens(more, c)),
        0 <= at.0 < x.live(args),
        x.request_of(m, args, at.0, at.1),
        guards_hold(m, args, seq![at.0, at.1], more),
    ensures
        eval_affine(m, args, seq![at.0, at.1], c) matches Some(y) && y >= 0,
{
    let pt = seq![at.0, at.1];
    let f = x;
    lemma_held_params(m, args, f);
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_param_at(args, pt, 1, f.r.s as nat);
    let bounds = seq![scaled_param(1, f.token_count_param), scaled_param(1, f.r.s)];
    assert(in_box(args, pt, 2, bounds)) by {
        reveal(in_box);
    }
    lemma_own_token(m, args, x, at.0, at.1);
    assert(guards_hold(m, args, pt, x.own_token() + more)) by {
        reveal(guards_hold);
    }
    lemma_all_hold(m, args, x.for_tokens(more, c), pt);
}

/// A table whose every entry below a parameter's value is 0 or more has such a value at entry `i`.
pub(crate) proof fn lemma_entry_low(m: Mem, args: Args, s: u64, b: TableAt, i: int)
    requires
        fact_holds(
            m,
            args,
            MemAssert::AllHold {
                rank: 1,
                bounds: seq![scaled_param(1, s)],
                guards: Seq::empty(),
                conclusion: one_word(0, 1, table(b, 0, 0)),
            },
        ),
        args.ints.contains_key(ParamId(s as nat)) && 0 <= i < args.ints[ParamId(s as nat)],
    ensures
        entry(m, args, b, i) matches Some(y) && y >= 0,
{
    let (pt, w) = (seq![i], table(b, 0, 0));
    lemma_each_fact(m, args, s, one_word(0, 1, w), i);
    lemma_one_word_at(m, args, pt, lin_c(0), 1, w);
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, b, 0, 0);
}

/// The first `n + 1` words from the first `n`; there is no sum where one word has no value.
pub(crate) proof fn lemma_next_word(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    n: nat,
    k: int,
    w: Word,
)
    requires
        n < ws.len() && ws[n as int] == (k, w),
    ensures
        n == 0 ==> sum_words(m, args, pt, ws, n) == Some(0int),
        sum_words(m, args, pt, ws, n + 1) == match (
            sum_words(m, args, pt, ws, n),
            word_value(m, args, pt, w),
        ) {
            (Some(r), Some(x)) => Some(r + k * x),
            _ => None::<int>,
        },
{
}

/// `l + a * u + b * v`, for two words that have values.
pub proof fn lemma_two_words(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    k: (int, int),
    w: (Word, Word),
)
    requires
        eval_linear(args, pt, l) is Some,
        word_value(m, args, pt, w.0) is Some && word_value(m, args, pt, w.1) is Some,
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(k.0, w.0), (k.1, w.1)] }) == Some(
            eval_linear(args, pt, l)->Some_0 + k.0 * word_value(m, args, pt, w.0)->Some_0 + k.1
                * word_value(m, args, pt, w.1)->Some_0,
        ),
{
    hide(word_value);
    let ws = seq![(k.0, w.0), (k.1, w.1)];
    lemma_next_word(m, args, pt, ws, 0, k.0, w.0);
    lemma_next_word(m, args, pt, ws, 1, k.1, w.1);
}

/// `l + a * u + b * v + c * w`: it has a value only where each word has one.
pub proof fn lemma_three_words(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    k: (int, int, int),
    w: (Word, Word, Word),
)
    requires
        eval_linear(args, pt, l) is Some,
    ensures
        eval_affine(
            m,
            args,
            pt,
            Affine { linear: l, words: seq![(k.0, w.0), (k.1, w.1), (k.2, w.2)] },
        ) == match (
            word_value(m, args, pt, w.0),
            word_value(m, args, pt, w.1),
            word_value(m, args, pt, w.2),
        ) {
            (Some(a), Some(b), Some(c)) => Some(
                eval_linear(args, pt, l)->Some_0 + k.0 * a + k.1 * b + k.2 * c,
            ),
            _ => None::<int>,
        },
{
    hide(word_value);
    let ws = seq![(k.0, w.0), (k.1, w.1), (k.2, w.2)];
    lemma_next_word(m, args, pt, ws, 0, k.0, w.0);
    lemma_next_word(m, args, pt, ws, 1, k.1, w.1);
    lemma_next_word(m, args, pt, ws, 2, k.2, w.2);
}

// ---------------------------------------------------------------- One request a token
/// The facts give each live token its request.
pub(crate) proof fn lemma_whose_held(m: Mem, args: Args, f: ReadForm)
    requires
        f.held(m, args),
    ensures
        f.whose().held(m, args),
{
    reveal(ReadForm::held);
    reveal(TokenOwners::held);
}

/// The two guards that tie request `pt[3]` to token `pt[0]` hold exactly when it holds the token.
pub(crate) proof fn lemma_read_guards_tie_token(m: Mem, args: Args, f: ReadForm, pt: Point)
    requires
        pt.len() >= 4,
    ensures
        guards_hold(m, args, pt, f.r.request_holds_token()) <==> {
            &&& entry(m, args, f.r.b, pt[3]) matches Some(a) && a <= pt[0]
            &&& entry(m, args, f.r.b, pt[3] + 1) matches Some(z) && pt[0] < z
        },
{
    lemma_token_tie(m, args, f.whose(), pt);
}

/// **A token is of one request.**
pub proof fn lemma_one_request(m: Mem, args: Args, f: ReadForm, t: int, x: int, y: int)
    requires
        f.held(m, args),
        f.request_of(m, args, t, x),
        f.request_of(m, args, t, y),
    ensures
        x == y,
{
    lemma_whose_held(m, args, f);
    lemma_one_owner(m, args, f.whose(), t, x, y);
}

// ---------------------------------------------------------------- The count and the points
/// A fact over the tokens and their requests alone, at a token and its request.
pub(crate) proof fn lemma_plain_tokens_at(
    m: Mem,
    args: Args,
    f: ReadForm,
    c: Affine,
    t: int,
    s: int,
)
    requires
        f.held(m, args),
        fact_holds(m, args, f.for_tokens(Seq::empty(), c)),
        0 <= t < f.live(args),
        f.request_of(m, args, t, s),
    ensures
        eval_affine(m, args, seq![t, s], c) matches Some(y) && y >= 0,
{
    assert(guards_hold(m, args, seq![t, s], Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_tokens_at(m, args, f, Seq::empty(), c, (t, s));
}

/// `c + k0 * t + k1 * j`.
pub(crate) proof fn lemma_dims_two(args: Args, pt: Point, c: int, k0: int, k1: int)
    requires
        pt.len() >= 2,
    ensures
        eval_linear(args, pt, dims_lin(c, seq![(k0, 0), (k1, 1)])) == Some(
            c + k0 * pt[0] + k1 * pt[1],
        ),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    let ts = dims_lin(c, seq![(k0, 0nat), (k1, 1nat)]).terms;
    assert(ts[0] == (k0, Var::Dim(DimId(0))) && ts[1] == (k1, Var::Dim(DimId(1))));
}

/// `l + len[s] - T[s+1]` at a point of request `pt[3]`.
pub(crate) proof fn lemma_after_step(m: Mem, args: Args, f: ReadForm, pt: Point, l: Linear)
    requires
        pt.len() >= 4,
        eval_linear(args, pt, l) is Some,
        entry(m, args, f.lens, pt[3]) is Some,
        entry(m, args, f.r.b, pt[3] + 1) is Some,
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: length_less_token_end(f.lens, f.r.b) })
            == Some(
            eval_linear(args, pt, l)->Some_0 + entry(m, args, f.lens, pt[3])->Some_0 - entry(
                m,
                args,
                f.r.b,
                pt[3] + 1,
            )->Some_0,
        ),
{
    lemma_table_at(m, args, pt, f.lens, 0, 3);
    lemma_table_at(m, args, pt, f.r.b, 1, 3);
    lemma_two_words(m, args, pt, l, (1, -1), (table(f.lens, 0, 3), table(f.r.b, 1, 3)));
}

/// The page of a position is one of its request's entries.
pub(crate) proof fn lemma_page_of(f: ReadForm, j: int)
    requires
        f.c * f.r.pp == f.l,
        f.r.pp > 0,
        0 <= j < f.l,
    ensures
        0 <= j / f.r.pp < f.c,
        0 <= j % f.r.pp < f.r.pp,
        j == f.r.pp * (j / f.r.pp) + j % f.r.pp,
{
    let (pp, q) = (f.r.pp, j / f.r.pp);
    lemma_fundamental_div_mod(j, pp);
    lemma_mod_bound(j, pp);
    lemma_mul_is_commutative(pp, q);
    if q < 0 {
        lemma_mul_inequality(q, -1, pp);
    }
    if q >= f.c {
        lemma_mul_inequality(f.c, q, pp);
    }
}

/// The parts of `ReadForm::port` the guards and the count use.
pub proof fn lemma_port_parts(f: ReadForm, p: Port, items: Affine)
    requires
        f.port(p, items),
    ensures
        f.r.shape(p.view) && p.view.guards[2] == f.upto() && p.members == f.count() && p.pin
            == pinned(f.pin()),
        f.c * f.r.pp == f.l && f.r.pp > 0,
{
    reveal(ReadForm::port);
}

/// The live counts are parameters of the launch.
pub proof fn lemma_held_params(m: Mem, args: Args, f: ReadForm)
    requires
        f.held(m, args),
    ensures
        args.ints.contains_key(ParamId(f.r.s as nat)) && args.ints.contains_key(
            ParamId(f.token_count_param as nat),
        ),
        0 <= f.requests(args) <= f.r.n,
{
    reveal(ReadForm::held);
}

/// A point of the box where the guards hold is a point of its token, position and element.
pub(crate) proof fn lemma_point_here(m: Mem, args: Args, v: View, pt: Point)
    requires
        in_box(args, pt, v.rank, v.bounds),
        guards_hold(m, args, pt, v.guards),
        pt.len() >= 3,
    ensures
        has_point(m, args, v, pt[0], pt[1], pt[2]),
{
    reveal(point_ok);
    reveal(has_point);
    assert(at_ije(m, args, v, pt[0], pt[1], pt[2], pt));
}

/// A point below the six bounds is in the box.
pub(crate) proof fn lemma_read_box(args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        args.ints.contains_key(ParamId(f.r.s as nat)),
        args.ints.contains_key(ParamId(f.token_count_param as nat)),
        pt.len() == 6,
        0 <= pt[0] < f.live(args) && 0 <= pt[1] < f.l && 0 <= pt[2] < f.e,
        0 <= pt[3] < f.requests(args) && 0 <= pt[4] < f.c && 0 <= pt[5] < f.r.pp,
    ensures
        in_box(args, pt, p.view.rank, p.view.bounds),
{
    hide(eval_linear);
    reveal(TokenStarts::shape);
    reveal(ReadForm::port);
    let v = p.view;
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_param_at(args, pt, 1, f.r.s as nat);
    lemma_const_at(args, pt, f.l);
    lemma_const_at(args, pt, f.e);
    lemma_const_at(args, pt, f.c);
    lemma_const_at(args, pt, f.r.pp);
    reveal(in_box);
    assert forall|k: int|
        #![trigger eval_linear(args, pt, v.bounds[k])]
        0 <= k < v.rank implies match eval_linear(args, pt, v.bounds[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// Guard 2 at a point of request `pt[3]`: how far the member is below the token's count.
pub(crate) proof fn lemma_upto_at(m: Mem, args: Args, f: ReadForm, pt: Point)
    requires
        pt.len() >= 4,
        f.counted(m, args, pt[0], pt[3]),
    ensures
        eval_affine(m, args, pt, f.upto()) == Some(f.members(m, args, pt[0], pt[3]) - 1 - pt[1]),
{
    match f.ends {
        None => {
            lemma_dims_two(args, pt, 0, 1, -1);
            lemma_after_step(m, args, f, pt, dims_lin(0, seq![(1, 0), (-1, 1)]));
        },
        Some(w) => {
            lemma_dims_one(args, pt, -1, -1, 1);
            lemma_table_at(m, args, pt, w.closed, 0, 0);
            lemma_one_word_at(m, args, pt, dims_lin(-1, seq![(-1, 1)]), 1, table(w.closed, 0, 0));
        },
    }
}

/// Where the guards hold, the member is one of the token's count.
pub(crate) proof fn lemma_position_below(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        f.r.shape(v),
        v.guards[2] == f.upto(),
        guards_hold(m, args, pt, v.guards),
        pt.len() >= 4,
        f.counted(m, args, pt[0], pt[3]),
    ensures
        pt[1] < f.members(m, args, pt[0], pt[3]),
{
    reveal(TokenStarts::shape);
    lemma_guard_at(m, args, pt, v.guards, 2);
    lemma_upto_at(m, args, f, pt);
}

/// The guards hold at a token's request, a position up to its own, and that position's page and
/// cached position.
pub(crate) proof fn lemma_read_guards(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        f.r.shape(v),
        v.guards[2] == f.upto(),
        pt.len() == 6,
        f.counted(m, args, pt[0], pt[3]),
        f.request_of(m, args, pt[0], pt[3]),
        pt[1] < f.members(m, args, pt[0], pt[3]),
        pt[1] == f.r.pp * pt[4] + pt[5],
    ensures
        guards_hold(m, args, pt, v.guards),
{
    hide(eval_affine);
    reveal(TokenStarts::shape);
    lemma_read_guards_tie_token(m, args, f, pt);
    lemma_guard_at(m, args, pt, f.r.request_holds_token(), 0);
    lemma_guard_at(m, args, pt, f.r.request_holds_token(), 1);
    lemma_upto_at(m, args, f, pt);
    lemma_dims_split(args, pt, 1, -f.r.pp, -1);
    lemma_dims_split(args, pt, -1, f.r.pp, 1);
    lemma_no_words(m, args, pt, f.r.splits()[0].linear);
    lemma_no_words(m, args, pt, f.r.splits()[1].linear);
    lemma_mul_unary_negation(f.r.pp, pt[4]);
    reveal(guards_hold);
    assert forall|k: int| 0 <= k < v.guards.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt,
        v.guards[k],
    ) {
        Some(x) => x >= 0,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4);
    }
}

/// A point in the box lies below the bounds.
pub(crate) proof fn lemma_read_in_box(args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        args.ints.contains_key(ParamId(f.r.s as nat)),
        args.ints.contains_key(ParamId(f.token_count_param as nat)),
        in_box(args, pt, p.view.rank, p.view.bounds),
    ensures
        pt.len() == 6,
        0 <= pt[0] < f.live(args) && 0 <= pt[1] < f.l && 0 <= pt[3] < f.requests(args),
{
    reveal(TokenStarts::shape);
    reveal(ReadForm::port);
    let v = p.view;
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_param_at(args, pt, 1, f.r.s as nat);
    lemma_const_at(args, pt, f.l);
    reveal(in_box);
    assert(eval_linear(args, pt, v.bounds[0]) is Some && eval_linear(args, pt, v.bounds[1]) is Some
        && eval_linear(args, pt, v.bounds[3]) is Some);
}

/// **The word of a token counts the blocks that are closed up to its own position**: no more, and
/// no fewer.
pub proof fn lemma_closed(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held(m, args),
        f.ends == Some(w),
        0 <= t < f.live(args) && 0 <= s < f.requests(args),
        f.request_of(m, args, t, s),
    ensures
        w.block >= 1 && f.counted(m, args, t, s),
        f.members(m, args, t, s) == f.own(m, args, t, s) / (w.block as int),
        0 <= f.members(m, args, t, s) <= f.l && 1 <= f.l,
        1 <= f.own(m, args, t, s) <= f.places(),
{
    lemma_held_here(m, args, f, t);
    lemma_closed_here(m, args, f, w, t, s);
}

/// **A token's member count is its own position plus one**, at least 1 and at most the longest
/// length; or the number of blocks closed up to it, and that may be none.
pub proof fn lemma_read_count(m: Mem, args: Args, f: ReadForm, t: int) -> (s: int)
    requires
        f.held(m, args),
        0 <= t < f.live(args),
    ensures
        f.request_of(m, args, t, s),
        pinned_at(m, args, f.pin(), t) == Some(s),
        pin_eval(m, args, pinned(f.pin()), seq![t], f.count()) == Some(f.members(m, args, t, s)),
        0 <= s < f.requests(args) && f.counted(m, args, t, s),
        1 <= f.own(m, args, t, s) <= f.places(),
        0 <= f.members(m, args, t, s) <= f.l && 1 <= f.l,
        f.ends matches Some(w) ==> w.block >= 1 && f.members(m, args, t, s) == f.own(m, args, t, s)
            / (w.block as int),
{
    lemma_held_here(m, args, f, t);
    lemma_count_here(m, args, f, t)
}

/// **Every position up to the token's own has a point**, or every closed block, for every element.
pub proof fn lemma_read_has_point(
    m: Mem,
    args: Args,
    f: ReadForm,
    p: Port,
    items: Affine,
    at: (int, int, int),
)
    requires
        f.port(p, items),
        f.held(m, args),
        0 <= at.0 < f.live(args),
        pin_eval(m, args, p.pin, seq![at.0], p.members) matches Some(n) && 0 <= at.1 < n,
        0 <= at.2 < f.e,
    ensures
        has_point(m, args, p.view, at.0, at.1, at.2),
{
    lemma_held_here(m, args, f, at.0);
    lemma_has_point_here(m, args, f, p, items, at);
}

/// **Every point is a live token's**, at a position its count covers.
pub proof fn lemma_read_points(m: Mem, args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        f.held(m, args),
        point_ok(m, args, p.view, pt),
    ensures
        pt.len() == 6,
        0 <= pt[0] < f.live(args),
        pin_eval(m, args, p.pin, seq![pt[0]], p.members) matches Some(n) && 0 <= pt[1] < n,
{
    lemma_port_parts(f, p, items);
    lemma_held_params(m, args, f);
    assert(in_box(args, pt, p.view.rank, p.view.bounds)) by {
        reveal(point_ok);
    }
    lemma_read_in_box(args, f, p, items, pt);
    lemma_held_here(m, args, f, pt[0]);
    lemma_point_token(m, args, f, p, items, pt);
}

/// The facts hold wherever the unit's entry facts do.
pub proof fn lemma_read_held(m: Mem, args: Args, f: ReadForm, pre: Seq<AssertData>, ps: Seq<Ivl>)
    requires
        f.facts(pre, ps),
        params_in(args, ps),
        ints_hold(asserts_den(pre), m, args),
    ensures
        f.held(m, args),
{  /* reveals */
    reveal(params_in);
    reveal(ReadForm::held);
    reveal(ReadForm::facts);
    reveal(ReadForm::ends_facts);
    reveal(ReadForm::ends_held);
    lemma_listed_fact(m, args, pre, f.r.grows());
    lemma_listed_fact(m, args, pre, f.starts_low());
    lemma_listed_fact(m, args, pre, f.starts_end());
    lemma_listed_fact(m, args, pre, f.len_high());
    lemma_listed_fact(m, args, pre, f.len_low());
    if let Some(w) = f.ends {
        lemma_listed_fact(m, args, pre, f.closed_low(w));
        lemma_listed_fact(m, args, pre, f.for_tokens(Seq::empty(), f.whole_blocks(w)));
        lemma_listed_fact(m, args, pre, f.for_tokens(Seq::empty(), f.no_block_more(w)));
    }
    assert(within(args.ints[ParamId(f.r.s as nat)], ps[f.r.s as int]));
    assert(within(args.ints[ParamId(f.token_count_param as nat)], ps[f.token_count_param as int]));
}

} // verus!
