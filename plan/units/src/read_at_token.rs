//! What a paged read says of ONE token, from what is known at that token alone.
//!
//! `read_points` counts the members of every live token of the step, from facts over all of them.
//! Where several GPUs share the step's tokens, a GPU knows how many blocks are closed for its own
//! tokens and no others: the count is in a table of its own. What names requests and lengths is the
//! step's, and the same on every GPU. So `ReadForm::held_at` asks the step's facts whole, and the
//! count's three at the one token. It gives the token's member count (`lemma_count_here`), a point
//! for each of its members (`lemma_has_point_here`) and no other point (`lemma_point_token`). Where
//! the facts hold of all tokens they hold at each (`lemma_held_here`).
use crate::paged_read::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::entry; // the core's contract has another one
use crate::read_points::*;
use crate::request_tokens::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::lemma_closed_count;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

impl ReadForm {
    /// The same requests and lengths, with a cached position for every position: what the facts say
    /// that name no count.
    // verus-lint: allow(no-new-open-spec): two fields changed
    pub open spec fn by_positions(self) -> ReadForm {
        ReadForm { l: self.places(), ends: None, ..self }
    }

    /// **The facts, as far as token `t` needs them.**
    #[verifier::opaque]
    pub open spec fn held_at(self, m: Mem, args: Args, t: int) -> bool {
        &&& self.by_positions().held(m, args)
        &&& self.ends matches Some(w) ==> w.block >= 2 && self.closed_at(m, args, w, t)
    }

    /// The word of token `t` is 0 or more, and at its request whole blocks fit and one more does
    /// not.
    #[verifier::opaque]
    pub open spec fn closed_at(self, m: Mem, args: Args, w: ClosedAt, t: int) -> bool {
        &&& entry(m, args, w.closed, t) matches Some(y) && y >= 0
        &&& forall|s: int| #[trigger]
            self.request_of(m, args, t, s) ==> {
                &&& eval_affine(m, args, seq![t, s], self.whole_blocks(w)) matches Some(y) && y >= 0
                &&& eval_affine(m, args, seq![t, s], self.no_block_more(w)) matches Some(y) && y
                    >= 0
            }
    }
}

/// What holds of all live tokens holds at each.
pub proof fn lemma_held_here(m: Mem, args: Args, f: ReadForm, t: int)
    requires
        f.held(m, args),
        0 <= t < f.live(args),
    ensures
        f.held_at(m, args, t),
{
    reveal(ReadForm::held_at);
    assert(f.by_positions().held(m, args) && f.ends_held(m, args)) by {
        reveal(ReadForm::held);
        reveal(ReadForm::ends_held);
    }
    lemma_held_params(m, args, f);
    if let Some(w) = f.ends {
        reveal(ReadForm::ends_held);
        reveal(ReadForm::closed_at);
        lemma_entry_low(m, args, f.token_count_param, w.closed, t);
        assert forall|s: int| #[trigger] f.request_of(m, args, t, s) implies {
            &&& eval_affine(m, args, seq![t, s], f.whole_blocks(w)) matches Some(y) && y >= 0
            &&& eval_affine(m, args, seq![t, s], f.no_block_more(w)) matches Some(y) && y >= 0
        } by {
            lemma_plain_tokens_at(m, args, f, f.whole_blocks(w), t, s);
            lemma_plain_tokens_at(m, args, f, f.no_block_more(w), t, s);
        }
    }
}

/// The live counts are parameters of the launch, and the request holds its tokens, its length at
/// most the longest.
pub(crate) proof fn lemma_known_here(m: Mem, args: Args, f: ReadForm, t: int)
    requires
        f.held_at(m, args, t),
    ensures
        args.ints.contains_key(ParamId(f.r.s as nat)) && args.ints.contains_key(
            ParamId(f.token_count_param as nat),
        ),
        f.by_positions().held(m, args) && f.whose().held(m, args),
{
    reveal(ReadForm::held_at);
    lemma_held_params(m, args, f.by_positions());
    lemma_whose_held(m, args, f.by_positions());
}

/// The three words of the two block facts have values, at a point of the token and its request.
proof fn lemma_block_words(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held_at(m, args, t),
        f.ends == Some(w),
        f.request_of(m, args, t, s),
    ensures
        entry(m, args, w.closed, t) matches Some(y) && y >= 0,
        f.counted(m, args, t, s) && w.block >= 1,
        ({
            let pt = seq![t, s];
            &&& word_value(m, args, pt, table(f.lens, 0, 1)) == entry(m, args, f.lens, s)
                && word_value(m, args, pt, table(f.r.b, 1, 1)) == entry(m, args, f.r.b, s + 1)
            &&& word_value(m, args, pt, table(w.closed, 0, 0)) == entry(m, args, w.closed, t)
        }),
{
    lemma_known_here(m, args, f, t);
    lemma_length(m, args, f.by_positions(), s);
    reveal(ReadForm::held_at);
    reveal(ReadForm::closed_at);
    let pt = seq![t, s];
    lemma_table_at(m, args, pt, f.lens, 0, 1);
    lemma_table_at(m, args, pt, f.r.b, 1, 1);
    lemma_table_at(m, args, pt, w.closed, 0, 0);
}

/// Whole blocks fit in the token's own positions.
proof fn lemma_blocks_low(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held_at(m, args, t),
        f.ends == Some(w),
        f.request_of(m, args, t, s),
    ensures
        w.block * (entry(m, args, w.closed, t)->Some_0) <= f.own(m, args, t, s),
{
    hide(eval_affine);
    lemma_block_words(m, args, f, w, t, s);
    reveal(ReadForm::held_at);
    reveal(ReadForm::closed_at);
    let (pt, k, c) = (seq![t, s], w.block as int, entry(m, args, w.closed, t)->Some_0);
    let (len, next) = (entry(m, args, f.lens, s)->Some_0, entry(m, args, f.r.b, s + 1)->Some_0);
    let ws = (table(f.lens, 0, 1), table(f.r.b, 1, 1), table(w.closed, 0, 0));
    lemma_dims_one(args, pt, 1, 1, 0);
    lemma_three_words(m, args, pt, dims_lin(1, seq![(1, 0)]), (1, -1, -k), ws);
    lemma_mul_unary_negation(k, c);
    assert(eval_affine(m, args, pt, f.whole_blocks(w)) == Some(1 + t + len - next - k * c));
}

/// One block more does not fit in them.
proof fn lemma_blocks_high(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held_at(m, args, t),
        f.ends == Some(w),
        f.request_of(m, args, t, s),
    ensures
        f.own(m, args, t, s) < w.block * (entry(m, args, w.closed, t)->Some_0) + w.block,
{
    hide(eval_affine);
    lemma_block_words(m, args, f, w, t, s);
    reveal(ReadForm::held_at);
    reveal(ReadForm::closed_at);
    let (pt, k, c) = (seq![t, s], w.block as int, entry(m, args, w.closed, t)->Some_0);
    let (len, next) = (entry(m, args, f.lens, s)->Some_0, entry(m, args, f.r.b, s + 1)->Some_0);
    let ws = (table(f.lens, 0, 1), table(f.r.b, 1, 1), table(w.closed, 0, 0));
    lemma_dims_one(args, pt, k - 2, -1, 0);
    lemma_three_words(m, args, pt, dims_lin(k - 2, seq![(-1, 0)]), (-1, 1, k), ws);
    assert(eval_affine(m, args, pt, f.no_block_more(w)) == Some(k - 2 - t - len + next + k * c));
}

/// Whole blocks fit in the token's own positions, and one more does not.
proof fn lemma_blocks_fit(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held_at(m, args, t),
        f.ends == Some(w),
        f.request_of(m, args, t, s),
    ensures
        ({
            let (own, c) = (f.own(m, args, t, s), entry(m, args, w.closed, t)->Some_0);
            w.block * c <= own < w.block * c + w.block
        }),
{
    lemma_blocks_low(m, args, f, w, t, s);
    lemma_blocks_high(m, args, f, w, t, s);
}

/// **The word of a token counts the blocks that are closed up to its own position**: no more, and
/// no fewer.
pub proof fn lemma_closed_here(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        f.held_at(m, args, t),
        f.ends == Some(w),
        f.request_of(m, args, t, s),
    ensures
        w.block >= 1 && f.counted(m, args, t, s),
        f.members(m, args, t, s) == f.own(m, args, t, s) / (w.block as int),
        0 <= f.members(m, args, t, s) <= f.l && 1 <= f.l,
        1 <= f.own(m, args, t, s) <= f.places(),
{
    lemma_block_words(m, args, f, w, t, s);
    lemma_blocks_fit(m, args, f, w, t, s);
    lemma_known_here(m, args, f, t);
    lemma_length(m, args, f.by_positions(), s);
    let (own, k, c) = (f.own(m, args, t, s), w.block as int, f.members(m, args, t, s));
    lemma_closed_count(k, own, c);
    // k * c <= own <= k * l and 1 <= own.
    if f.l < c {
        lemma_mul_strict_inequality(f.l, c, k);
    }
    if f.l < 1 {
        lemma_mul_inequality(f.l, 0, k);
    }
    lemma_mul_is_commutative(k, c);
    lemma_mul_is_commutative(k, f.l);
}

/// **A token's member count is its own position plus one**, at least 1 and at most the longest
/// length; or the number of blocks closed up to it, and that may be none.
pub proof fn lemma_count_here(m: Mem, args: Args, f: ReadForm, t: int) -> (s: int)
    requires
        f.held_at(m, args, t),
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
    hide(word_value);
    lemma_pinned(f.pin());
    lemma_known_here(m, args, f, t);
    let s = lemma_token_request(m, args, f.whose(), t);
    lemma_pin_request(m, args, f.whose(), t, s);
    lemma_length(m, args, f.by_positions(), s);
    let pt = pin_point(t, 0, s);
    match f.ends {
        None => {
            lemma_dims_one(args, pt, 1, 1, 0);
            lemma_after_step(m, args, f, pt, dims_lin(1, seq![(1, 0)]));
        },
        Some(w) => {
            lemma_closed_here(m, args, f, w, t, s);
            lemma_const_at(args, pt, 0);
            lemma_table_at(m, args, pt, w.closed, 0, 0);
            lemma_one_word_at(m, args, pt, lin_c(0), 1, table(w.closed, 0, 0));
        },
    }
    assert(affine_pinned(f.count(), 1)) by {
        reveal(affine_pinned);
        reveal(linear_pinned);
    }
    reveal(pin_eval);
    s
}

/// **Every position up to the token's own has a point**, or every closed block, for every element.
pub proof fn lemma_has_point_here(
    m: Mem,
    args: Args,
    f: ReadForm,
    p: Port,
    items: Affine,
    at: (int, int, int),
)
    requires
        f.port(p, items),
        f.held_at(m, args, at.0),
        0 <= at.0 < f.live(args),
        pin_eval(m, args, p.pin, seq![at.0], p.members) matches Some(n) && 0 <= at.1 < n,
        0 <= at.2 < f.e,
    ensures
        has_point(m, args, p.view, at.0, at.1, at.2),
{
    lemma_pinned(f.pin());
    lemma_port_parts(f, p, items);
    let pt = lemma_read_point(m, args, f, at);
    lemma_point_there(m, args, f, p, items, pt);
}

/// The point of a token's request, a position up to its own and an element is a point of the port.
proof fn lemma_point_there(m: Mem, args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        f.held_at(m, args, pt[0]),
        pt.len() == 6 && 0 <= pt[0] < f.live(args) && 0 <= pt[2] < f.e,
        f.counted(m, args, pt[0], pt[3]),
        f.request_of(m, args, pt[0], pt[3]),
        pt[1] < f.members(m, args, pt[0], pt[3]),
        pt[1] == f.r.pp * pt[4] + pt[5],
        0 <= pt[1] < f.l && 0 <= pt[4] < f.c && 0 <= pt[5] < f.r.pp,
    ensures
        has_point(m, args, p.view, pt[0], pt[1], pt[2]),
{
    lemma_port_parts(f, p, items);
    lemma_known_here(m, args, f, pt[0]);
    lemma_read_box(args, f, p, items, pt);
    lemma_read_guards(m, args, f, p.view, pt);
    lemma_point_here(m, args, p.view, pt);
}

/// The point of a token, a position up to its own and an element: the token's request, and the
/// position's page and cached position.
proof fn lemma_read_point(m: Mem, args: Args, f: ReadForm, at: (int, int, int)) -> (pt: Point)
    requires
        f.held_at(m, args, at.0),
        f.c * f.r.pp == f.l && f.r.pp > 0,
        0 <= at.0 < f.live(args),
        pin_eval(m, args, pinned(f.pin()), seq![at.0], f.count()) matches Some(n) && 0 <= at.1 < n,
    ensures
        pt.len() == 6 && pt[0] == at.0 && pt[1] == at.1 && pt[2] == at.2,
        f.counted(m, args, pt[0], pt[3]),
        f.request_of(m, args, pt[0], pt[3]),
        pt[1] < f.members(m, args, pt[0], pt[3]),
        pt[1] == f.r.pp * pt[4] + pt[5],
        0 <= pt[1] < f.l && 0 <= pt[4] < f.c && 0 <= pt[5] < f.r.pp,
{
    lemma_pinned(f.pin());
    let s = lemma_count_here(m, args, f, at.0);
    lemma_page_of(f, at.1);
    seq![at.0, at.1, at.2, s, at.1 / f.r.pp, at.1 % f.r.pp]
}

/// A token's request is the one its point names.
proof fn lemma_point_request(m: Mem, args: Args, f: ReadForm, v: View, pt: Point)
    requires
        f.r.shape(v),
        f.held_at(m, args, pt[0]),
        point_ok(m, args, v, pt),
        0 <= pt[0] < f.live(args),
        0 <= pt[3] < f.requests(args),
    ensures
        pt.len() == 6,
        pin_eval(m, args, pinned(f.pin()), seq![pt[0]], f.count()) == Some(
            f.members(m, args, pt[0], pt[3]),
        ),
        f.counted(m, args, pt[0], pt[3]),
{
    lemma_pinned(f.pin());
    lemma_holds_token(m, args, f.r, v, pt);
    let s = lemma_count_here(m, args, f, pt[0]);
    lemma_known_here(m, args, f, pt[0]);
    lemma_one_owner(m, args, f.whose(), pt[0], pt[3], s);
}

/// **Every point is a live token's**, at a position its count covers.
pub proof fn lemma_point_token(m: Mem, args: Args, f: ReadForm, p: Port, items: Affine, pt: Point)
    requires
        f.port(p, items),
        f.held_at(m, args, pt[0]),
        point_ok(m, args, p.view, pt),
    ensures
        pt.len() == 6,
        0 <= pt[0] < f.live(args),
        pin_eval(m, args, p.pin, seq![pt[0]], p.members) matches Some(n) && 0 <= pt[1] < n,
{
    lemma_pinned(f.pin());
    let v = p.view;
    lemma_port_parts(f, p, items);
    lemma_known_here(m, args, f, pt[0]);
    assert(in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards)) by {
        reveal(point_ok);
    }
    lemma_read_in_box(args, f, p, items, pt);
    lemma_point_request(m, args, f, v, pt);
    lemma_position_below(m, args, f, v, pt);
}

} // verus!
