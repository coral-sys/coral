//! The attention read through a window, for a request whose old pages have left its table row.
//!
//! The view's coordinates are those of `paged_read`: (token `t`, member `j`, element, request `s`,
//! table entry `p`, cached position in the page `r`). Two tables of words say what a token reads.
//! `low[t]` is the first position that batch token `t` reads, so member `j` is position
//! `low[t] + j`. `first[s]` is the first page that request `s` still lists, so entry `p` of its
//! table row holds page `p + first[s]`. The split guards say
//! `low[t] + j - pp * first[s] = pp * p + r`, for `pp` positions a page. The member count is the
//! token's own position plus one, less `low[t]`.
//!
//! Facts, at the memory the unit starts from, beside those of `ReadForm` on the query starts and
//! the lengths, for every token `t` of a live request `s` whose own position plus one is `own`:
//!
//! 1. `first[s] >= 0` and `low[t] >= 0`;
//! 2. `low[t] >= pp * first[s]`: no token reads a page that has left;
//! 3. `own - low[t] <= window`, and `own - low[t] >= window` where `low[t] >= 1`;
//! 4. `len[s] - pp * first[s] <= pp * c`: the pages that the request still lists fit its `c` table
//!    entries;
//! 5. `listed[s] >= len[s] - pp * first[s]`: the kernel is told of every position on them.
//!
//! The last guard says that a member's place is one of the `listed[s]` positions the kernel counts:
//! `pp * p + r < listed[s]`. It leaves no member out (`lemma_on_list`). With it the port reads
//! every word of the request that a launch does, so a kernel's test can ask for each at its
//! largest.
//!
//! So `low[t]` is `max(0, own - window)` and the count is `min(own, window)`: the last `window`
//! positions up to the token's own (`lemma_window_read_count`). That the graph reads so many steps
//! is not said here: the key rule compares the two (`key_forms::check_window_key`). One word a
//! request cannot say the count. In one step the count of a request's tokens can rise and then
//! stay.
//!
//! The kernel does not take `low`, and it need not take the lengths: what it does not take is in
//! the step's tables for this statement alone. A kernel that counts from the first page it is given
//! has a fact of its own that ties its lengths to these.
#[cfg(verus_keep_ghost)]
use crate::before_record::members_to_own;
use crate::counts::*;
#[cfg(verus_keep_ghost)]
use crate::key_forms::from_token_word;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::request_tokens::*;
use crate::paged_read::*;
use crate::read_points::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use crate::words::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
    lemma_mul_unary_negation,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// What the check reads off a read through a window.
pub ghost struct WindowReadForm {
    /// The query starts, the lengths of the requests, their longest, the live counts, elements a
    /// cached position, and table entries a request.
    pub f: ReadForm,
    /// The first page that a request still lists, a word a request.
    pub first: TableAt,
    /// The first position that a batch token reads, a word a token.
    pub low: TableAt,
    /// How many positions the kernel counts on the pages that a request still lists, a word a
    /// request.
    pub listed: TableAt,
    /// The most members a token has.
    pub window: int,
}

impl WindowReadForm {
    /// `len[s] - T[s+1] - low[t]`, as words: request `s` is coordinate `d`.
    // verus-lint: allow(no-new-open-spec): a constant list of three words, compared whole
    pub open spec fn kept_words(self, d: nat) -> Seq<(int, Word)> {
        seq![
            (1int, table(self.f.lens, 0, d)),
            (-1int, table(self.f.r.b, 1, d)),
            (-1int, table(self.low, 0, 0)),
        ]
    }

    /// `len[s] - T[s+1] + t + 1 - low[t]`: the token's own position plus one, less the first one it
    /// reads.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn count(self) -> Affine {
        Affine { linear: dims_lin(1, seq![(1, 0)]), words: self.kept_words(3) }
    }

    /// `len[s] - T[s+1] + t - low[t] - j`: member `j` is at most the token's own position.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn upto(self) -> Affine {
        Affine { linear: dims_lin(0, seq![(1, 0), (-1, 1)]), words: self.kept_words(3) }
    }

    /// `low[t] + j - pp * (p + first[s]) - r`, and its negation.
    // verus-lint: allow(no-new-open-spec): two guards, named
    pub open spec fn splits(self) -> Seq<Affine> {
        let (pp, low, first) = (self.f.r.pp, table(self.low, 0, 0), table(self.first, 0, 3));
        seq![
            Affine {
                linear: dims_lin(0, seq![(1, 1), (-pp, 4), (-1, 5)]),
                words: seq![(1int, low), (-pp, first)],
            },
            Affine {
                linear: dims_lin(0, seq![(-1, 1), (pp, 4), (1, 5)]),
                words: seq![(-1int, low), (pp, first)],
            },
        ]
    }

    /// `listed[s] - pp * p - r - 1`: the member's place is one that the request lists.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn on_list(self) -> Affine {
        Affine {
            linear: dims_lin(-1, seq![(-self.f.r.pp, 4), (-1, 5)]),
            words: seq![(1int, table(self.listed, 0, 3))],
        }
    }

    /// The position of member `j` of token `t`, as its name says it: `low[t] + j`.
    // verus-lint: allow(no-new-open-spec): names one term
    pub open spec fn position(self) -> Affine {
        Affine { linear: dims_lin(0, seq![(1, 1)]), words: seq![(1int, table(self.low, 0, 0))] }
    }

    /// The box and the guards.
    #[verifier::opaque]
    pub open spec fn shape(self, v: View, items: Affine) -> bool {
        let f = self.f;
        &&& f.ends is None && items == (Affine {
            linear: scaled_param(1, f.token_count_param),
            words: Seq::empty(),
        })
        &&& v.rank == 6
        &&& v.bounds == seq![
            items.linear,
            lin_c(self.window),
            lin_c(f.e),
            scaled_param(1, f.r.s),
            lin_c(f.c),
            lin_c(f.r.pp),
        ]
        &&& v.guards == seq![
            f.r.request_holds_token()[0],
            f.r.request_holds_token()[1],
            self.upto(),
            self.splits()[0],
            self.splits()[1],
            self.on_list(),
        ]
    }

    /// `p` is the read through a window of the live tokens `items`, and `t` names its members by
    /// request and position.
    #[verifier::opaque]
    pub open spec fn port(self, p: Port, t: TargetName, items: Affine) -> bool {
        &&& self.shape(p.view, items) && self.window >= 1 && self.f.r.pp >= 1
        &&& p.members == self.count() && p.pin == pinned(self.f.pin())
        &&& t.pin == p.pin && t.index == self.position() && t.group.words.len() == 0
            && t.element.words.len() == 0
    }

    /// `first[s] >= 0` for every live request.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn first_low(self) -> MemAssert {
        let conclusion = one_word(0, 1, table(self.first, 0, 0));
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.f.r.s)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// `low[t] >= 0` for every live token.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn low_low(self) -> MemAssert {
        let conclusion = one_word(0, 1, table(self.low, 0, 0));
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.f.token_count_param)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// `low[t] - pp * first[s]`.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn past_first(self) -> Affine {
        Affine {
            linear: lin_c(0),
            words: seq![(1int, table(self.low, 0, 0)), (-self.f.r.pp, table(self.first, 0, 1))],
        }
    }

    /// `window` less the token's count.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn at_most(self) -> Affine {
        let words = seq![
            (-1int, table(self.f.lens, 0, 1)),
            (1int, table(self.f.r.b, 1, 1)),
            (1int, table(self.low, 0, 0)),
        ];
        Affine { linear: dims_lin(self.window - 1, seq![(-1, 0)]), words }
    }

    /// The token's count less `window`.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn at_least(self) -> Affine {
        Affine { linear: dims_lin(1 - self.window, seq![(1, 0)]), words: self.kept_words(1) }
    }

    /// `low[t] - 1`.
    // verus-lint: allow(no-new-open-spec): a constant term, compared whole
    pub open spec fn moved(self) -> Affine {
        one_word(-1, 1, table(self.low, 0, 0))
    }

    /// `pp * c - len[s] + pp * first[s] >= 0` for every live request.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn fits(self) -> MemAssert {
        let words = seq![(-1int, table(self.f.lens, 0, 0)), (self.f.r.pp, table(self.first, 0, 0))];
        let conclusion = Affine { linear: lin_c(self.f.c * self.f.r.pp), words };
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.f.r.s)],
            guards: Seq::empty(),
            conclusion,
        }
    }

    /// `listed[s] - len[s] + pp * first[s] >= 0` for every live request.
    // verus-lint: allow(no-new-open-spec): a constant fact, compared whole
    pub open spec fn lists_all(self) -> MemAssert {
        let words = seq![
            (1int, table(self.listed, 0, 0)),
            (-1int, table(self.f.lens, 0, 0)),
            (self.f.r.pp, table(self.first, 0, 0)),
        ];
        MemAssert::AllHold {
            rank: 1,
            bounds: seq![scaled_param(1, self.f.r.s)],
            guards: Seq::empty(),
            conclusion: Affine { linear: lin_c(0), words },
        }
    }

    /// The facts on the query starts and the lengths, and the seven on the three words, are among
    /// `pre`.
    #[verifier::opaque]
    pub open spec fn facts(self, pre: Seq<AssertData>, ps: Seq<Ivl>) -> bool {
        &&& self.f.facts(pre, ps)
        &&& has_fact(pre, self.first_low()) && has_fact(pre, self.low_low()) && has_fact(
            pre,
            self.fits(),
        ) && has_fact(pre, self.lists_all())
        &&& has_fact(pre, self.f.for_tokens(Seq::empty(), self.past_first())) && has_fact(
            pre,
            self.f.for_tokens(Seq::empty(), self.at_most()),
        )
        &&& has_fact(pre, self.f.for_tokens(seq![self.moved()], self.at_least()))
    }

    /// They hold at `m`, for arguments in the frame.
    #[verifier::opaque]
    pub open spec fn held(self, m: Mem, args: Args) -> bool {
        &&& self.f.held(m, args)
        &&& fact_holds(m, args, self.first_low()) && fact_holds(m, args, self.low_low())
            && fact_holds(m, args, self.fits())
        &&& fact_holds(m, args, self.lists_all())
        &&& fact_holds(m, args, self.f.for_tokens(Seq::empty(), self.past_first()))
        &&& fact_holds(m, args, self.f.for_tokens(Seq::empty(), self.at_most()))
        &&& fact_holds(m, args, self.f.for_tokens(seq![self.moved()], self.at_least()))
    }

    /// Those of them that say nothing of where a token's members end: the read of a group has them
    /// too (`group_read`).
    #[verifier::opaque]
    pub open spec fn placed(self, m: Mem, args: Args) -> bool {
        &&& self.f.held(m, args)
        &&& fact_holds(m, args, self.first_low()) && fact_holds(m, args, self.low_low())
            && fact_holds(m, args, self.fits())
        &&& fact_holds(m, args, self.lists_all())
        &&& fact_holds(m, args, self.f.for_tokens(Seq::empty(), self.past_first()))
    }

    /// The six bounds of the view.
    // verus-lint: allow(no-new-open-spec): a constant list, compared whole
    pub open spec fn box_bounds(self) -> Seq<Linear> {
        let f = self.f;
        seq![
            scaled_param(1, f.token_count_param),
            lin_c(self.window),
            lin_c(f.e),
            scaled_param(1, f.r.s),
            lin_c(f.c),
            lin_c(f.r.pp),
        ]
    }

    /// The first position that token `t` reads.
    // verus-lint: allow(no-new-open-spec): one table entry
    pub open spec fn low_of(self, m: Mem, args: Args, t: int) -> int {
        entry(m, args, self.low, t)->Some_0
    }

    /// How many positions request `s` lists.
    // verus-lint: allow(no-new-open-spec): one table entry
    pub open spec fn listed_of(self, m: Mem, args: Args, s: int) -> int {
        entry(m, args, self.listed, s)->Some_0
    }

    /// The first page that request `s` still lists.
    // verus-lint: allow(no-new-open-spec): one table entry
    pub open spec fn first_of(self, m: Mem, args: Args, s: int) -> int {
        entry(m, args, self.first, s)->Some_0
    }
}

/// The word of item `i`'s token in the name's index.
// verus-lint: allow(no-new-open-spec): one word, which the names proof reads too
pub open spec fn token_first(m: Mem, args: Args, t: TargetName, i: int) -> Option<int> {
    word_value(m, args, seq![i], t.index.words[0].1)
}

/// How many members the read of port `p` has at item `i` up to the token's own position: the
/// port's, or where it has those from before the record alone, behind a window, those of the
/// operand that goes on from it (`before_record::members_to_own`). **So it is no count of the port
/// there:** a member number below it may have no point in the port's view, and who asks for the
/// port's own members asks for `member_count`.
// verus-lint: allow(no-new-open-spec): the names proof takes the first position of a windowed read from it
pub open spec fn count_to_own(m: Mem, args: Args, p: Port, i: int) -> int {
    match pin_eval(m, args, p.pin, seq![i], members_to_own(p.view, p.members)) {
        Some(n) => n,
        None => 0,
    }
}

/// **A pinned port that names its members from a word of the token reads the last ones**: at item
/// `i` its read up to the token's own position (`count_to_own`) has as many members as its view's
/// second bound says, and fewer only where the word is position 0. It says nothing of a port with
/// another name, nor of one that counts by two words, the end of the token's group and its first
/// position (`group_read::group_members`): an early place of a group has fewer members, and its
/// first position need not be 0.
// verus-lint: allow(no-new-open-spec): the names proof takes the members of a windowed read from it
#[verifier::opaque]
pub open spec fn last_members(m: Mem, args: Args, p: Port, t: TargetName, i: int) -> bool {
    p.pin.get() is Some && from_token_word(t.index) && p.members.words.len() != 2 ==> (token_first(
        m,
        args,
        t,
        i,
    ) matches Some(y) && y >= 0 && ({
        let n = count_to_own(m, args, p, i);
        &&& n >= 1
        &&& forall|w: int|
            p.view.bounds.len() >= 2 && p.view.bounds[1] == #[trigger] lin_c(w) ==> n <= w && (y
                >= 1 ==> n == w)
    }))
}

// ---------------------------------------------------------------- Terms at a point
// ---------------------------------------------------------------- The facts at a token and its
// request
/// The facts hold those that do not say where a token's members end.
pub proof fn lemma_window_read_placed(m: Mem, args: Args, x: WindowReadForm)
    requires
        x.held(m, args),
    ensures
        x.placed(m, args),
{
    reveal(WindowReadForm::held);
    reveal(WindowReadForm::placed);
}

/// The two words of a token and its request have values, neither below 0.
pub proof fn lemma_first_words(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.placed(m, args),
        0 <= t < x.f.live(args),
        0 <= s < x.f.requests(args),
    ensures
        entry(m, args, x.low, t) is Some && x.low_of(m, args, t) >= 0,
        entry(m, args, x.first, s) is Some && x.first_of(m, args, s) >= 0,
{
    reveal(WindowReadForm::placed);
    lemma_held_params(m, args, x.f);
    lemma_entry_low(m, args, x.f.token_count_param, x.low, t);
    lemma_entry_low(m, args, x.f.r.s, x.first, s);
}

/// The same, from all the facts of the read through a window.
pub proof fn lemma_words_there(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.held(m, args),
        0 <= t < x.f.live(args),
        0 <= s < x.f.requests(args),
    ensures
        entry(m, args, x.low, t) is Some && x.low_of(m, args, t) >= 0,
        entry(m, args, x.first, s) is Some && x.first_of(m, args, s) >= 0,
{
    lemma_window_read_placed(m, args, x);
    lemma_first_words(m, args, x, t, s);
}

/// The pages that a request still lists fit its table entries.
proof fn lemma_fits(m: Mem, args: Args, x: WindowReadForm, s: int)
    requires
        x.placed(m, args),
        0 <= s < x.f.requests(args),
        entry(m, args, x.first, s) is Some,
    ensures
        entry(m, args, x.f.lens, s) matches Some(l) && l - x.f.r.pp * x.first_of(m, args, s)
            <= x.f.c * x.f.r.pp,
{
    reveal(WindowReadForm::placed);
    let (f, pt) = (x.f, seq![s]);
    lemma_held_params(m, args, f);
    lemma_length(m, args, f, s);
    let (len, first) = (table(f.lens, 0, 0), table(x.first, 0, 0));
    lemma_table_at(m, args, pt, f.lens, 0, 0);
    lemma_table_at(m, args, pt, x.first, 0, 0);
    lemma_const_at(args, pt, f.c * f.r.pp);
    lemma_two_words(m, args, pt, lin_c(f.c * f.r.pp), (-1, f.r.pp), (len, first));
    lemma_each_fact(
        m,
        args,
        f.r.s,
        Affine { linear: lin_c(f.c * f.r.pp), words: seq![(-1int, len), (f.r.pp, first)] },
        s,
    );
}

/// A request lists every position from its first page up to its length.
proof fn lemma_lists_all(m: Mem, args: Args, x: WindowReadForm, s: int)
    requires
        x.placed(m, args),
        0 <= s < x.f.requests(args),
        entry(m, args, x.first, s) is Some,
    ensures
        entry(m, args, x.listed, s) is Some,
        entry(m, args, x.f.lens, s) is Some,
        x.listed_of(m, args, s) >= entry(m, args, x.f.lens, s)->Some_0 - x.f.r.pp * x.first_of(
            m,
            args,
            s,
        ),
{
    reveal(WindowReadForm::placed);
    let (f, pt) = (x.f, seq![s]);
    lemma_held_params(m, args, f);
    lemma_length(m, args, f, s);
    let ws = (table(x.listed, 0, 0), table(f.lens, 0, 0), table(x.first, 0, 0));
    lemma_table_at(m, args, pt, x.listed, 0, 0);
    lemma_table_at(m, args, pt, f.lens, 0, 0);
    lemma_table_at(m, args, pt, x.first, 0, 0);
    lemma_const_at(args, pt, 0);
    lemma_three_words(m, args, pt, lin_c(0), (1, -1, f.r.pp), ws);
    lemma_each_fact(
        m,
        args,
        f.r.s,
        Affine { linear: lin_c(0), words: seq![(1int, ws.0), (-1int, ws.1), (f.r.pp, ws.2)] },
        s,
    );
}

/// No token starts on a page that has left.
proof fn lemma_past_first(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.placed(m, args),
        0 <= t < x.f.live(args),
        x.f.request_of(m, args, t, s),
    ensures
        x.low_of(m, args, t) >= x.f.r.pp * x.first_of(m, args, s),
{
    lemma_first_words(m, args, x, t, s);
    let (pt, pp, low, first) = (seq![t, s], x.f.r.pp, table(x.low, 0, 0), table(x.first, 0, 1));
    assert(x.f.held(m, args) && fact_holds(m, args, x.f.for_tokens(Seq::empty(), x.past_first())))
        by {
        reveal(WindowReadForm::placed);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_tokens_at(m, args, x.f, Seq::empty(), x.past_first(), (t, s));
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_table_at(m, args, pt, x.first, 0, 1);
    lemma_const_at(args, pt, 0);
    lemma_two_words(m, args, pt, lin_c(0), (1, -pp), (low, first));
    let (a, q) = (x.low_of(m, args, t), x.first_of(m, args, s));
    assert(x.past_first() == Affine { linear: lin_c(0), words: seq![(1int, low), (-pp, first)] });
    assert(0 + 1 * a + (-pp) * q >= 0);
    lemma_mul_unary_negation(pp, q);
}

/// The words of a token's count have values, at a point of the token and its request.
proof fn lemma_kept_there(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.held(m, args),
        0 <= t < x.f.live(args),
        x.f.request_of(m, args, t, s),
    ensures
        ({
            let pt = seq![t, s];
            &&& word_value(m, args, pt, table(x.f.lens, 0, 1)) == entry(m, args, x.f.lens, s)
                && entry(m, args, x.f.lens, s) is Some
            &&& word_value(m, args, pt, table(x.f.r.b, 1, 1)) == entry(m, args, x.f.r.b, s + 1)
                && entry(m, args, x.f.r.b, s + 1) is Some
            &&& word_value(m, args, pt, table(x.low, 0, 0)) == entry(m, args, x.low, t) && entry(
                m,
                args,
                x.low,
                t,
            ) is Some
        }),
{
    lemma_window_read_placed(m, args, x);
    lemma_first_words(m, args, x, t, s);
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    lemma_length(m, args, x.f, s);
    let pt = seq![t, s];
    lemma_table_at(m, args, pt, x.f.lens, 0, 1);
    lemma_table_at(m, args, pt, x.f.r.b, 1, 1);
    lemma_table_at(m, args, pt, x.low, 0, 0);
}

/// No token reads more positions than the window.
proof fn lemma_at_most(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.held(m, args),
        0 <= t < x.f.live(args),
        x.f.request_of(m, args, t, s),
    ensures
        x.f.own(m, args, t, s) - x.low_of(m, args, t) <= x.window,
{
    hide(eval_affine);
    lemma_kept_there(m, args, x, t, s);
    let (pt, l) = (seq![t, s], dims_lin(x.window - 1, seq![(-1, 0)]));
    assert(x.f.held(m, args) && fact_holds(m, args, x.f.for_tokens(Seq::empty(), x.at_most()))) by {
        reveal(WindowReadForm::held);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_tokens_at(m, args, x.f, Seq::empty(), x.at_most(), (t, s));
    lemma_dims_one(args, pt, x.window - 1, -1, 0);
    lemma_three_words(
        m,
        args,
        pt,
        l,
        (-1, 1, 1),
        (table(x.f.lens, 0, 1), table(x.f.r.b, 1, 1), table(x.low, 0, 0)),
    );
}

/// A token that does not start at 0 reads a whole window.
proof fn lemma_at_least(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        x.held(m, args),
        0 <= t < x.f.live(args),
        x.f.request_of(m, args, t, s),
        x.low_of(m, args, t) >= 1,
    ensures
        x.f.own(m, args, t, s) - x.low_of(m, args, t) >= x.window,
{
    hide(eval_affine);
    lemma_kept_there(m, args, x, t, s);
    let (pt, l) = (seq![t, s], dims_lin(1 - x.window, seq![(1, 0)]));
    assert(x.f.held(m, args) && fact_holds(m, args, x.f.for_tokens(seq![x.moved()], x.at_least())))
        by {
        reveal(WindowReadForm::held);
    }
    lemma_moved(m, args, x, t, s);
    lemma_tokens_at(m, args, x.f, seq![x.moved()], x.at_least(), (t, s));
    lemma_dims_one(args, pt, 1 - x.window, 1, 0);
    lemma_three_words(
        m,
        args,
        pt,
        l,
        (1, -1, -1),
        (table(x.f.lens, 0, 1), table(x.f.r.b, 1, 1), table(x.low, 0, 0)),
    );
}

/// The further guard of the last fact holds at a token that does not start at 0.
proof fn lemma_moved(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        entry(m, args, x.low, t) matches Some(a) && a >= 1,
    ensures
        guards_hold(m, args, seq![t, s], seq![x.moved()]),
{
    let (pt, w) = (seq![t, s], table(x.low, 0, 0));
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_const_at(args, pt, -1);
    lemma_one_word_at(m, args, pt, lin_c(-1), 1, w);
    assert(eval_affine(m, args, pt, x.moved()) matches Some(y) && y >= 0);
    assert(seq![x.moved()][0] == x.moved());
    reveal(guards_hold);
}

// ---------------------------------------------------------------- The count
/// **A token's member count is the lesser of the window and the token's own position plus one, and
/// its members end at its own position.** `s` is the token's request, which the pin finds.
pub proof fn lemma_window_read_count(m: Mem, args: Args, x: WindowReadForm, t: int) -> (s: int)
    requires
        x.held(m, args),
        x.window >= 1,
        0 <= t < x.f.live(args),
    ensures
        x.f.request_of(m, args, t, s),
        pinned_at(m, args, x.f.pin(), t) == Some(s),
        entry(m, args, x.f.lens, s) matches Some(l) && x.f.own(m, args, t, s) <= l,
        ({
            let (own, low) = (x.f.own(m, args, t, s), x.low_of(m, args, t));
            &&& pin_eval(m, args, pinned(x.f.pin()), seq![t], x.count()) == Some(own - low)
            &&& own - low == if own <= x.window {
                own
            } else {
                x.window
            }
            &&& 1 <= own && 0 <= low < own
        }),
{
    hide(eval_affine);
    lemma_window_read_placed(m, args, x);
    lemma_pinned(x.f.pin());
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    let s = lemma_read_count(m, args, x.f, t);
    lemma_first_words(m, args, x, t, s);
    lemma_at_most(m, args, x, t, s);
    if x.low_of(m, args, t) >= 1 {
        lemma_at_least(m, args, x, t, s);
    }
    lemma_dims_one(args, pin_point(t, 0, s), 1, 1, 0);
    lemma_count_term(m, args, x, pin_point(t, 0, s), dims_lin(1, seq![(1, 0)]));
    lemma_count_pinned(m, args, x, t, s);
    s
}

/// The pinned count of token `t` is the count at the token's request.
proof fn lemma_count_pinned(m: Mem, args: Args, x: WindowReadForm, t: int, s: int)
    requires
        pinned_at(m, args, x.f.pin(), t) == Some(s),
    ensures
        pin_eval(m, args, pinned(x.f.pin()), seq![t], x.count()) == eval_affine(
            m,
            args,
            pin_point(t, 0, s),
            x.count(),
        ),
{
    hide(eval_affine);
    lemma_pinned(x.f.pin());
    assert(affine_pinned(x.count(), 1)) by {
        reveal(affine_pinned);
        reveal(linear_pinned);
    }
    reveal(pin_eval);
}

/// The three words of a token's count, at a point of the token `pt[0]` and its request `pt[3]`, are
/// table entries that have values.
proof fn lemma_count_entries(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.held(m, args),
        pt.len() >= 4,
        0 <= pt[0] < x.f.live(args),
        0 <= pt[3] < x.f.requests(args),
    ensures
        word_value(m, args, pt, table(x.f.lens, 0, 3)) == entry(m, args, x.f.lens, pt[3]) && entry(
            m,
            args,
            x.f.lens,
            pt[3],
        ) is Some,
        word_value(m, args, pt, table(x.f.r.b, 1, 3)) == entry(m, args, x.f.r.b, pt[3] + 1)
            && entry(m, args, x.f.r.b, pt[3] + 1) is Some,
        word_value(m, args, pt, table(x.low, 0, 0)) == entry(m, args, x.low, pt[0]) && entry(
            m,
            args,
            x.low,
            pt[0],
        ) is Some,
{
    lemma_window_read_placed(m, args, x);
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    lemma_first_words(m, args, x, pt[0], pt[3]);
    lemma_length(m, args, x.f, pt[3]);
    lemma_table_at(m, args, pt, x.f.lens, 0, 3);
    lemma_table_at(m, args, pt, x.f.r.b, 1, 3);
    lemma_table_at(m, args, pt, x.low, 0, 0);
}

/// `l` plus the words of a token's count, at a point of the token `pt[0]` and its request `pt[3]`.
proof fn lemma_count_term(m: Mem, args: Args, x: WindowReadForm, pt: Point, l: Linear)
    requires
        x.held(m, args),
        pt.len() >= 4,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
        eval_linear(args, pt, l) is Some,
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: x.kept_words(3) }) == Some(
            eval_linear(args, pt, l)->Some_0 + x.f.own(m, args, pt[0], pt[3]) - 1 - pt[0]
                - x.low_of(m, args, pt[0]),
        ),
{
    lemma_count_entries(m, args, x, pt);
    lemma_three_words(
        m,
        args,
        pt,
        l,
        (1, -1, -1),
        (table(x.f.lens, 0, 3), table(x.f.r.b, 1, 3), table(x.low, 0, 0)),
    );
}

// ---------------------------------------------------------------- The points
/// The table entry and the cached position in the page of member `j`, whose position is one that
/// the request has.
pub(crate) proof fn lemma_place(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    t: int,
    s: int,
    j: int,
) -> (at: (int, int))
    requires
        x.placed(m, args),
        x.f.r.pp >= 1,
        0 <= t < x.f.live(args),
        x.f.request_of(m, args, t, s),
        0 <= j && x.low_of(m, args, t) + j < entry(m, args, x.f.lens, s)->Some_0,
    ensures
        0 <= at.0 < x.f.c && 0 <= at.1 < x.f.r.pp,
        x.low_of(m, args, t) + j - x.f.r.pp * x.first_of(m, args, s) == x.f.r.pp * at.0 + at.1,
{
    let f = x.f;
    lemma_first_words(m, args, x, t, s);
    lemma_past_first(m, args, x, t, s);
    lemma_fits(m, args, x, s);
    assert(f.held(m, args)) by {
        reveal(WindowReadForm::placed);
    }
    lemma_length(m, args, f, s);
    let n = x.low_of(m, args, t) + j - f.r.pp * x.first_of(m, args, s);
    lemma_page_of(ReadForm { l: f.c * f.r.pp, ..f }, n);
    (n / f.r.pp, n % f.r.pp)
}

/// The term has a value at the point, 0 or more.
// verus-lint: allow(no-new-open-spec): the points of a group's read are proved with it
#[verifier::opaque]
pub(crate) open spec fn holds_at(m: Mem, args: Args, pt: Point, a: Affine) -> bool {
    eval_affine(m, args, pt, a) matches Some(y) && y >= 0
}

/// How far a member lies past its table entry and cached position in the page: 0 where the split
/// holds.
// verus-lint: allow(no-new-open-spec): one sum, named for the two lemmas that compare it with 0
pub open spec fn position_split_difference(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    pt: Point,
) -> int {
    x.low_of(m, args, pt[0]) + pt[1] - x.f.r.pp * x.first_of(m, args, pt[3]) - x.f.r.pp * pt[4]
        - pt[5]
}

/// The first half of the split at a point of token `pt[0]` and its request `pt[3]`: how far the
/// member lies past its entry and cached position.
proof fn lemma_split_up(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.placed(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
    ensures
        eval_affine(m, args, pt, x.splits()[0]) == Some(position_split_difference(m, args, x, pt)),
{
    hide(word_value);
    let (pp, low, first) = (x.f.r.pp, table(x.low, 0, 0), table(x.first, 0, 3));
    lemma_first_words(m, args, x, pt[0], pt[3]);
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_table_at(m, args, pt, x.first, 0, 3);
    let l = dims_lin(0, seq![(1, 1), (-pp, 4), (-1, 5)]);
    lemma_dims_split(args, pt, 1, -pp, -1);
    lemma_two_words(m, args, pt, l, (1, -pp), (low, first));
    assert(x.splits()[0] == Affine { linear: l, words: seq![(1int, low), (-pp, first)] });
    lemma_mul_unary_negation(pp, pt[4]);
    lemma_mul_unary_negation(pp, x.first_of(m, args, pt[3]));
    assert(eval_linear(args, pt, l) == Some(pt[1] - pp * pt[4] - pt[5]));
    let (u, v) = (word_value(m, args, pt, low)->Some_0, word_value(m, args, pt, first)->Some_0);
    assert(u == x.low_of(m, args, pt[0]) && v == x.first_of(m, args, pt[3]));
    assert((-pp) * v == -(pp * v)) by {
        lemma_mul_unary_negation(pp, v);
    }
    assert(1 * u == u) by {
        lemma_mul_basics(u);
    }
    assert(1 * u + (-pp) * v == u - pp * v);
}

/// The second half: how far it lies before them.
proof fn lemma_split_down(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.placed(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
    ensures
        eval_affine(m, args, pt, x.splits()[1]) == Some(-position_split_difference(m, args, x, pt)),
{
    hide(word_value);
    let (pp, low, first) = (x.f.r.pp, table(x.low, 0, 0), table(x.first, 0, 3));
    lemma_first_words(m, args, x, pt[0], pt[3]);
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_table_at(m, args, pt, x.first, 0, 3);
    let l = dims_lin(0, seq![(-1, 1), (pp, 4), (1, 5)]);
    lemma_dims_split(args, pt, -1, pp, 1);
    lemma_two_words(m, args, pt, l, (-1, pp), (low, first));
    assert(x.splits()[1] == Affine { linear: l, words: seq![(-1int, low), (pp, first)] });
    lemma_mul_unary_negation(pp, pt[4]);
    lemma_mul_unary_negation(pp, x.first_of(m, args, pt[3]));
}

/// The two halves of the split hold, at a point of token `pt[0]` and its request `pt[3]`, exactly
/// where the member lies at its entry and cached position.
pub(crate) proof fn lemma_splits_at(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.placed(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
    ensures
        holds_at(m, args, pt, x.splits()[0]) && holds_at(m, args, pt, x.splits()[1])
            <==> position_split_difference(m, args, x, pt) == 0,
{
    lemma_split_up(m, args, x, pt);
    lemma_split_down(m, args, x, pt);
    reveal(holds_at);
}

/// `c + a * pt[4] + b * pt[5]`.
proof fn lemma_dims_place(args: Args, pt: Point, c: int, a: int, b: int)
    requires
        pt.len() == 6,
    ensures
        eval_linear(args, pt, dims_lin(c, seq![(a, 4), (b, 5)])) == Some(c + a * pt[4] + b * pt[5]),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    let ts = dims_lin(c, seq![(a, 4nat), (b, 5nat)]).terms;
    assert(ts[0] == (a, Var::Dim(DimId(4))) && ts[1] == (b, Var::Dim(DimId(5))));
}

/// The last guard, at a point of request `pt[3]`.
proof fn lemma_on_list_term(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        pt.len() == 6,
        entry(m, args, x.listed, pt[3]) is Some,
    ensures
        holds_at(m, args, pt, x.on_list()) <==> x.f.r.pp * pt[4] + pt[5] < x.listed_of(
            m,
            args,
            pt[3],
        ),
{
    let l = dims_lin(-1, seq![(-x.f.r.pp, 4), (-1, 5)]);
    lemma_dims_place(args, pt, -1, -x.f.r.pp, -1);
    lemma_table_at(m, args, pt, x.listed, 0, 3);
    lemma_one_word_at(m, args, pt, l, 1, table(x.listed, 0, 3));
    lemma_mul_unary_negation(x.f.r.pp, pt[4]);
    reveal(holds_at);
}

/// **The last guard leaves no member out**: a place that holds a member of the token is one that
/// the token's request lists.
pub(crate) proof fn lemma_on_list(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.placed(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
        x.low_of(m, args, pt[0]) + pt[1] < entry(m, args, x.f.lens, pt[3])->Some_0,
        position_split_difference(m, args, x, pt) == 0,
    ensures
        holds_at(m, args, pt, x.on_list()),
{
    lemma_first_words(m, args, x, pt[0], pt[3]);
    lemma_lists_all(m, args, x, pt[3]);
    lemma_on_list_term(m, args, x, pt);
}

/// Guard 2 at a point of token `pt[0]` and its request `pt[3]`.
proof fn lemma_upto_term(m: Mem, args: Args, x: WindowReadForm, pt: Point)
    requires
        x.held(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
    ensures
        holds_at(m, args, pt, x.upto()) <==> pt[1] < x.f.own(m, args, pt[0], pt[3]) - x.low_of(
            m,
            args,
            pt[0],
        ),
{
    lemma_dims_two(args, pt, 0, 1, -1);
    lemma_count_term(m, args, x, pt, dims_lin(0, seq![(1, 0), (-1, 1)]));
    reveal(holds_at);
}

/// Guards hold exactly when each does.
proof fn lemma_each(m: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    ensures
        guards_hold(m, args, pt, gs) <==> forall|k: int|
            0 <= k < gs.len() ==> holds_at(m, args, pt, #[trigger] gs[k]),
{
    reveal(holds_at);
    reveal(guards_hold);
}

/// Six guards hold exactly when the first two do, as a list, and each of the others.
pub(crate) proof fn lemma_six(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, hs: Seq<Affine>)
    requires
        gs.len() == 6 && hs.len() == 2 && gs[0] == hs[0] && gs[1] == hs[1],
    ensures
        guards_hold(m, args, pt, gs) <==> {
            &&& guards_hold(m, args, pt, hs) && holds_at(m, args, pt, gs[2]) && holds_at(
                m,
                args,
                pt,
                gs[3],
            )
            &&& holds_at(m, args, pt, gs[4]) && holds_at(m, args, pt, gs[5])
        },
{
    hide(guards_hold);
    lemma_each(m, args, pt, gs);
    lemma_each(m, args, pt, hs);
}

/// The guards of a shape, one by one.
pub proof fn lemma_shape_guards(x: WindowReadForm, v: View, items: Affine)
    requires
        x.shape(v, items),
    ensures
        v.rank == 6 && v.bounds == x.box_bounds() && v.bounds.len() == 6 && v.guards.len() == 6,
        x.f.r.request_holds_token().len() == 2 && v.guards[0] == x.f.r.request_holds_token()[0]
            && v.guards[1] == x.f.r.request_holds_token()[1],
        v.guards[2] == x.upto() && v.guards[3] == x.splits()[0] && v.guards[4] == x.splits()[1]
            && v.guards[5] == x.on_list(),
        v.bounds[2] == lin_c(x.f.e) && v.bounds[3] == scaled_param(1, x.f.r.s),
        items == (Affine { linear: scaled_param(1, x.f.token_count_param), words: Seq::empty() }),
{
    reveal(WindowReadForm::shape);
}

/// The six guards at a point of token `pt[0]` and its request `pt[3]`: the last follows from the
/// others.
proof fn lemma_slid_guards(m: Mem, args: Args, x: WindowReadForm, v: View, items: Affine, pt: Point)
    requires
        x.shape(v, items),
        x.held(m, args),
        pt.len() == 6,
        0 <= pt[0] < x.f.live(args),
        x.f.request_of(m, args, pt[0], pt[3]),
    ensures
        guards_hold(m, args, pt, v.guards) <==> pt[1] < x.f.own(m, args, pt[0], pt[3]) - x.low_of(
            m,
            args,
            pt[0],
        ) && position_split_difference(m, args, x, pt) == 0,
{
    lemma_window_read_placed(m, args, x);
    lemma_shape_guards(x, v, items);
    lemma_upto_term(m, args, x, pt);
    lemma_splits_at(m, args, x, pt);
    lemma_read_guards_tie_token(m, args, x.f, pt);
    lemma_six(m, args, pt, v.guards, x.f.r.request_holds_token());
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    lemma_length(m, args, x.f, pt[3]);
    if pt[1] < x.f.own(m, args, pt[0], pt[3]) - x.low_of(m, args, pt[0])
        && position_split_difference(m, args, x, pt) == 0 {
        lemma_on_list(m, args, x, pt);
    }
}

/// The box: a point is in it exactly when each coordinate is below its number.
pub(crate) proof fn lemma_window_read_box(args: Args, x: WindowReadForm, v: View, pt: Point)
    requires
        v.rank == 6 && v.bounds == x.box_bounds(),
        args.ints.contains_key(ParamId(x.f.r.s as nat)) && args.ints.contains_key(
            ParamId(x.f.token_count_param as nat),
        ),
        pt.len() == 6,
    ensures
        in_box(args, pt, v.rank, v.bounds) <==> {
            &&& 0 <= pt[0] < x.f.live(args) && 0 <= pt[1] < x.window && 0 <= pt[2] < x.f.e
            &&& 0 <= pt[3] < x.f.requests(args) && 0 <= pt[4] < x.f.c && 0 <= pt[5] < x.f.r.pp
        },
{
    let f = x.f;
    let bs = v.bounds;
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_param_at(args, pt, 1, f.r.s as nat);
    lemma_const_at(args, pt, x.window);
    lemma_const_at(args, pt, f.e);
    lemma_const_at(args, pt, f.c);
    lemma_const_at(args, pt, f.r.pp);
    reveal(in_box);
    let val = |k: int| eval_linear(args, pt, bs[k]);
    assert(val(0) == Some(f.live(args)) && val(1) == Some(x.window) && val(2) == Some(f.e));
    assert(val(3) == Some(f.requests(args)) && val(4) == Some(f.c) && val(5) == Some(f.r.pp));
    if 0 <= pt[0] < f.live(args) && 0 <= pt[1] < x.window && 0 <= pt[2] < f.e && 0 <= pt[3]
        < f.requests(args) && 0 <= pt[4] < f.c && 0 <= pt[5] < f.r.pp {
        assert forall|k: int|
            #![trigger eval_linear(args, pt, bs[k])]
            0 <= k < v.rank implies match eval_linear(args, pt, bs[k]) {
            Some(b) => 0 <= pt[k] < b,
            None => false,
        } by {
            assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
        }
    }
}

/// The point of a token's member and one element, with the token's request `s`, the entry and the
/// cached position: it lies in the box, and the split holds there.
pub(crate) proof fn lemma_member_point(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    v: View,
    s: int,
    at: (int, int, int),
) -> (pt: Point)
    requires
        x.placed(m, args) && x.f.held(m, args) && x.f.r.pp >= 1,
        v.rank == 6 && v.bounds == x.box_bounds(),
        0 <= at.0 < x.f.live(args) && 0 <= at.1 < x.window && 0 <= at.2 < x.f.e,
        x.f.request_of(m, args, at.0, s),
        x.low_of(m, args, at.0) + at.1 < entry(m, args, x.f.lens, s)->Some_0,
    ensures
        pt.len() == 6 && pt[0] == at.0 && pt[1] == at.1 && pt[2] == at.2 && pt[3] == s,
        in_box(args, pt, v.rank, v.bounds) && position_split_difference(m, args, x, pt) == 0,
{
    let (p, r) = lemma_place(m, args, x, at.0, s, at.1);
    let pt = seq![at.0, at.1, at.2, s, p, r];
    lemma_held_params(m, args, x.f);
    lemma_window_read_box(args, x, v, pt);
    pt
}

/// **Every member of a token has a point**, for every element: its position's page is one that the
/// request still lists.
pub proof fn lemma_window_read_has_point(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    v: View,
    items: Affine,
    at: (int, int, int),
)
    requires
        x.shape(v, items) && x.window >= 1 && x.f.r.pp >= 1,
        x.held(m, args),
        0 <= at.0 < x.f.live(args) && 0 <= at.2 < x.f.e,
        pin_eval(m, args, pinned(x.f.pin()), seq![at.0], x.count()) matches Some(n) && 0 <= at.1
            < n,
    ensures
        has_point(m, args, v, at.0, at.1, at.2),
{
    lemma_window_read_placed(m, args, x);
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    let s = lemma_window_read_count(m, args, x, at.0);
    lemma_shape_guards(x, v, items);
    let pt = lemma_member_point(m, args, x, v, s, at);
    lemma_slid_guards(m, args, x, v, items, pt);
    assert(at_ije(m, args, v, at.0, at.1, at.2, pt));
}

/// The request of a point where the guards hold has the point's token.
proof fn lemma_slid_tied(m: Mem, args: Args, x: WindowReadForm, v: View, items: Affine, pt: Point)
    requires
        x.shape(v, items),
        guards_hold(m, args, pt, v.guards),
        pt.len() == 6 && 0 <= pt[3] < x.f.requests(args),
    ensures
        x.f.request_of(m, args, pt[0], pt[3]),
{
    hide(eval_affine);
    lemma_shape_guards(x, v, items);
    lemma_six(m, args, pt, v.guards, x.f.r.request_holds_token());
    lemma_read_guards_tie_token(m, args, x.f, pt);
}

/// What a point of the view is: a live token's, at its request, and its entry and cached position
/// in the page are those of its position.
pub proof fn lemma_window_read_at(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    v: View,
    items: Affine,
    pt: Point,
)
    requires
        x.shape(v, items),
        x.held(m, args),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 6 && 0 <= pt[0] < x.f.live(args) && 0 <= pt[5] < x.f.r.pp,
        x.f.request_of(m, args, pt[0], pt[3]),
        position_split_difference(m, args, x, pt) == 0,
{
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    lemma_held_params(m, args, x.f);
    lemma_slid_point(m, args, x, v, items, pt);
    lemma_shape_guards(x, v, items);
    lemma_window_read_box(args, x, v, pt);
    lemma_slid_tied(m, args, x, v, items, pt);
    lemma_slid_guards(m, args, x, v, items, pt);
}

/// A point of the view has six coordinates, and lies in the box where the guards hold.
proof fn lemma_slid_point(m: Mem, args: Args, x: WindowReadForm, v: View, items: Affine, pt: Point)
    requires
        x.shape(v, items),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 6 && in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards),
{
    lemma_shape_guards(x, v, items);
    reveal(point_ok);
    reveal(in_box);
}

// ---------------------------------------------------------------- The two facts of a port
/// The facts hold wherever the unit's entry facts do.
pub proof fn lemma_window_read_held(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    pre: Seq<AssertData>,
    ps: Seq<Ivl>,
)
    requires
        x.facts(pre, ps),
        params_in(args, ps),
        ints_hold(asserts_den(pre), m, args),
    ensures
        x.held(m, args),
{
    reveal(WindowReadForm::facts);
    reveal(WindowReadForm::held);
    lemma_read_held(m, args, x.f, pre, ps);
    lemma_listed_fact(m, args, pre, x.first_low());
    lemma_listed_fact(m, args, pre, x.low_low());
    lemma_listed_fact(m, args, pre, x.fits());
    lemma_listed_fact(m, args, pre, x.lists_all());
    lemma_listed_fact(m, args, pre, x.f.for_tokens(Seq::empty(), x.past_first()));
    lemma_listed_fact(m, args, pre, x.f.for_tokens(Seq::empty(), x.at_most()));
    lemma_listed_fact(m, args, pre, x.f.for_tokens(seq![x.moved()], x.at_least()));
}

} // verus!
