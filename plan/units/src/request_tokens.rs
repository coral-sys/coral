//! Which request each batch token of a step is of. The tokens of request `s` stand side by side,
//! from entry `s` of a table `T` up to entry `s + 1`: `T[s] <= t < T[s + 1]`. A view over the
//! tokens takes the request as a coordinate that these two guards fix (`TokenOwners::pin`).
//!
//! Facts, at the memory the unit starts from (`TokenOwners::facts`): `T` begins at 0, never
//! decreases, and reaches the token count at the live request count. So each live token has one
//! request (`lemma_token_request`, `lemma_one_owner`), and the pin finds it (`lemma_pin_request`).
//!
//! The paged reads (`read_points`, `window_read`) rest on it.
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::paged_read::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The table of the first tokens, the live counts, and the requests its facts cover.
pub ghost struct TokenOwners {
    /// The table, the parameter of the live request count, and the requests the facts cover. The
    /// positions a page are not read.
    pub r: TokenStarts,
    /// The parameter of the live token count.
    pub token_count_param: u64,
}

impl TokenOwners {
    /// The token's request: the one whose starts hold it.
    // verus-lint: allow(no-new-open-spec): names one pin, compared whole
    pub open spec fn pin(self) -> Pin {
        Pin { guards: self.r.request_holds_token(), count: scaled_param(1, self.r.s) }
    }

    /// `-T[0] >= 0`.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn starts_low(self) -> MemAssert {
        let first = head_of(self.r.b);
        MemAssert::AllHold {
            rank: 0,
            bounds: Seq::empty(),
            guards: Seq::empty(),
            conclusion: Affine { linear: lin_c(0), words: seq![(-1int, first)] },
        }
    }

    /// `T[S] - N >= 0`, for the live requests `S` and tokens `N`.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn starts_end(self) -> MemAssert {
        let end = end_of(self.r.b, self.r.s);
        MemAssert::AllHold {
            rank: 0,
            bounds: Seq::empty(),
            guards: Seq::empty(),
            conclusion: Affine {
                linear: scaled_param(-1, self.token_count_param),
                words: seq![(1int, end)],
            },
        }
    }

    /// The three facts are among `pre`, and cover every request the launch may have.
    #[verifier::opaque]
    pub open spec fn facts(self, pre: Seq<AssertData>, ps: Seq<Ivl>) -> bool {
        &&& has_fact(pre, self.r.grows()) && has_fact(pre, self.starts_low()) && has_fact(
            pre,
            self.starts_end(),
        )
        &&& self.r.s < ps.len() && self.token_count_param < ps.len() && 0 <= ps[self.r.s as int].0
            && ps[self.r.s as int].1 <= self.r.n
    }

    /// The three facts hold at `m`, for arguments in the frame.
    #[verifier::opaque]
    pub open spec fn held(self, m: Mem, args: Args) -> bool {
        &&& fact_holds(m, args, self.r.grows()) && fact_holds(m, args, self.starts_low())
            && fact_holds(m, args, self.starts_end())
        &&& args.ints.contains_key(ParamId(self.r.s as nat)) && args.ints.contains_key(
            ParamId(self.token_count_param as nat),
        )
        &&& 0 <= self.requests(args) <= self.r.n
    }

    /// The live requests.
    // verus-lint: allow(no-new-open-spec): one argument
    pub open spec fn requests(self, args: Args) -> int {
        args.ints[ParamId(self.r.s as nat)]
    }

    /// The live tokens.
    // verus-lint: allow(no-new-open-spec): one argument
    pub open spec fn live(self, args: Args) -> int {
        args.ints[ParamId(self.token_count_param as nat)]
    }

    /// Request `s` holds token `t`.
    // verus-lint: allow(no-new-open-spec): three comparisons of table entries
    pub open spec fn request_of(self, m: Mem, args: Args, t: int, s: int) -> bool {
        &&& 0 <= s < self.requests(args)
        &&& entry(m, args, self.r.b, s) matches Some(a) && a <= t
        &&& entry(m, args, self.r.b, s + 1) matches Some(z) && t < z
    }
}

// ---------------------------------------------------------------- Proofs
/// A fact over one coordinate, at `x`.
pub(crate) proof fn lemma_fact_one(m: Mem, args: Args, bound: Linear, c: Affine, x: int)
    requires
        fact_holds(
            m,
            args,
            MemAssert::AllHold {
                rank: 1,
                bounds: seq![bound],
                guards: Seq::empty(),
                conclusion: c,
            },
        ),
        eval_linear(args, seq![x], bound) matches Some(n) && 0 <= x < n,
    ensures
        eval_affine(m, args, seq![x], c) matches Some(y) && y >= 0,
{
    let pt = seq![x];
    assert(in_box(args, pt, 1, seq![bound])) by {
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(
        m,
        args,
        MemAssert::AllHold { rank: 1, bounds: seq![bound], guards: Seq::empty(), conclusion: c },
        pt,
    );
}

/// A fact without coordinates.
proof fn lemma_fact_none(m: Mem, args: Args, c: Affine)
    requires
        fact_holds(
            m,
            args,
            MemAssert::AllHold {
                rank: 0,
                bounds: Seq::empty(),
                guards: Seq::empty(),
                conclusion: c,
            },
        ),
    ensures
        eval_affine(m, args, Seq::empty(), c) matches Some(y) && y >= 0,
{
    let pt = Seq::<int>::empty();
    assert(in_box(args, pt, 0, Seq::empty())) by {
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(
        m,
        args,
        MemAssert::AllHold { rank: 0, bounds: Seq::empty(), guards: Seq::empty(), conclusion: c },
        pt,
    );
}

/// One word times `k`, plus a linear part.
pub(crate) proof fn lemma_one_word_at(m: Mem, args: Args, pt: Point, l: Linear, k: int, w: Word)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(k, w)] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w),
        ) {
            (Some(a), Some(x)) => Some(a + k * x),
            _ => None::<int>,
        },
{
    reveal_with_fuel(sum_words, 2);
    assert(seq![(k, w)][0] == (k, w));
}

/// `c` plus a parameter's value.
pub(crate) proof fn lemma_param_from(args: Args, pt: Point, c: int, p: u64)
    requires
        args.ints.contains_key(ParamId(p as nat)),
    ensures
        eval_linear(args, pt, param_from(c, p)) == Some(c + args.ints[ParamId(p as nat)]),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(param_from(c, p).terms[0] == (1int, Var::Param(ParamId(p as nat))));
}

/// `T[0] <= 0` and `N <= T[S]`.
pub(crate) proof fn lemma_ends(m: Mem, args: Args, f: TokenOwners)
    requires
        f.held(m, args),
    ensures
        entry(m, args, f.r.b, 0) matches Some(a) && a <= 0,
        entry(m, args, f.r.b, f.requests(args)) matches Some(z) && f.live(args) <= z,
{
    reveal(entry);
    reveal(TokenOwners::held);
    let pt = Seq::<int>::empty();
    let first = head_of(f.r.b);
    lemma_fact_none(m, args, Affine { linear: lin_c(0), words: seq![(-1int, first)] });
    lemma_one_word_at(m, args, pt, lin_c(0), -1, first);
    lemma_const_at(args, pt, 0);
    let end = end_of(f.r.b, f.r.s);
    lemma_fact_none(
        m,
        args,
        Affine { linear: scaled_param(-1, f.token_count_param), words: seq![(1int, end)] },
    );
    lemma_one_word_at(m, args, pt, scaled_param(-1, f.token_count_param), 1, end);
    lemma_param_at(args, pt, -1, f.token_count_param as nat);
    lemma_param_from(args, pt, f.r.b.at as int, f.r.s);
    lemma_const_at(args, pt, f.r.b.at + f.requests(args));
    lemma_const_at(args, pt, f.r.b.at + 0);
}

/// Some request below `k` holds token `t`, when `T[k]` is past it.
proof fn lemma_find_request(m: Mem, args: Args, r: TokenStarts, t: int, k: int) -> (s: int)
    requires
        fact_holds(m, args, r.grows()),
        0 < k <= r.n,
        entry(m, args, r.b, 0) matches Some(a) && a <= t,
        entry(m, args, r.b, k) matches Some(z) && t < z,
    ensures
        0 <= s < k,
        entry(m, args, r.b, s) matches Some(a) && a <= t,
        entry(m, args, r.b, s + 1) matches Some(z) && t < z,
    decreases k,
{
    lemma_next_start(m, args, r, k - 1);
    if entry(m, args, r.b, k - 1)->Some_0 <= t {
        k - 1
    } else {
        lemma_find_request(m, args, r, t, k - 1)
    }
}

/// **Every live token has a request.**
pub(crate) proof fn lemma_token_request(m: Mem, args: Args, f: TokenOwners, t: int) -> (s: int)
    requires
        f.held(m, args),
        0 <= t < f.live(args),
    ensures
        f.request_of(m, args, t, s),
{
    reveal(TokenOwners::held);
    lemma_ends(m, args, f);
    lemma_find_request(m, args, f.r, t, f.requests(args))
}

/// ... and only one.
pub(crate) proof fn lemma_one_owner(m: Mem, args: Args, f: TokenOwners, t: int, x: int, y: int)
    requires
        f.held(m, args),
        f.request_of(m, args, t, x),
        f.request_of(m, args, t, y),
    ensures
        x == y,
{
    reveal(TokenOwners::held);
    if x < y {
        if x + 1 < y {
            lemma_later_start(m, args, f.r, x + 1, y);
        }
    } else if y < x {
        if y + 1 < x {
            lemma_later_start(m, args, f.r, y + 1, x);
        }
    }
}

/// The two guards that tie request `pt[3]` to token `pt[0]` hold exactly when it holds the token.
pub(crate) proof fn lemma_token_tie(m: Mem, args: Args, f: TokenOwners, pt: Point)
    requires
        pt.len() >= 4,
    ensures
        guards_hold(m, args, pt, f.r.request_holds_token()) <==> {
            &&& entry(m, args, f.r.b, pt[3]) matches Some(a) && a <= pt[0]
            &&& entry(m, args, f.r.b, pt[3] + 1) matches Some(z) && pt[0] < z
        },
{
    hide(word_value);
    let gs = f.r.request_holds_token();
    reveal(guards_hold);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(f.r.b, 0, 3));
    lemma_token_guard(m, args, pt, -1, -1, 1, table(f.r.b, 1, 3));
    lemma_table_at(m, args, pt, f.r.b, 0, 3);
    lemma_table_at(m, args, pt, f.r.b, 1, 3);
    let (a, z) = (eval_affine(m, args, pt, gs[0]), eval_affine(m, args, pt, gs[1]));
    assert(guards_hold(m, args, pt, gs) <==> (a matches Some(x) && x >= 0) && (z matches Some(x)
        && x >= 0));
}

/// **The pin's value at a token is the token's request.**
pub(crate) proof fn lemma_pin_request(m: Mem, args: Args, f: TokenOwners, t: int, s: int)
    requires
        f.held(m, args),
        f.request_of(m, args, t, s),
    ensures
        pinned_at(m, args, f.pin(), t) == Some(s),
{
    hide(fact_holds);
    hide(eval_affine);
    hide(word_value);
    hide(eval_linear);
    hide(guards_hold);
    reveal(TokenOwners::held);
    let p = f.pin();
    lemma_param_at(args, Seq::empty(), 1, f.r.s as nat);
    assert(pin_count(args, p) == f.requests(args));
    lemma_token_tie(m, args, f, pin_point(t, 0, s));
    assert forall|x: int|
        0 <= x < pin_count(args, p) && #[trigger] pin_hit(m, args, p, t, x) implies x == s by {
        lemma_token_tie(m, args, f, pin_point(t, 0, x));
        lemma_one_owner(m, args, f, t, x, s);
    }
    lemma_pinned_at(m, args, p, t, s);
}

} // verus!
