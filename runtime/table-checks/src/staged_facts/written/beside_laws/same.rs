//! **What a list says of a request is the word that it repeats** ([`lemma_same`]): at each point of
//! what is said ([`Tells`]) the list's word is that of the step's own table, or the list's next
//! word, or 0. The parent module makes laws of it.
//!
//! Three things are needed: the short requests stand first, so the pieces begin at one place
//! ([`lemma_split`]); the starts never decrease ([`lemma_rise`]); and after the live requests there
//! is none.
#[cfg(verus_keep_ghost)]
use super::{
    list_words_per_request, beside_known, split_word_index, list_fits, on_side, other_spot, own_at,
    own_spot, says, side_of, BesidePlan, Tells,
};
#[cfg(verus_keep_ghost)]
use super::super::{
    beside::{beside_word, beside_written, front, lemma_front, pieces_from, short_request},
    guarded::{flat_value, spot_fits, spot_word, Flat},
    laws::names_param_of,
    list_laws::lemma_starts_word,
    many::{is_short, many_given, many_known, short_first, ManyPlan},
    many_laws::{lemma_many_live, lemma_words_of_request},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
#[cfg(verus_keep_ghost)]
use super::super::super::{
    record_cells::{lemma_next_tokens, lemma_no_more_tokens, tokens_before},
    record_states::SpecUnitWords,
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_after_first, lemma_digits};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{
        lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Numbers
/// The starts never decrease, and none is above the number of all steps.
pub(super) proof fn lemma_rise(batch: Batch, a: int, b: int)
    requires
        0 <= a <= b,
    ensures
        0 <= tokens_before(batch, a) <= tokens_before(batch, b) <= tokens_before(
            batch,
            batch.requests@.len() as int,
        ),
    decreases b,
{
    let n = batch.requests@.len() as int;
    lemma_no_more_tokens(batch, n);
    if b > n {
        lemma_no_more_tokens(batch, b);
        if a > n {
            lemma_no_more_tokens(batch, a);
            lemma_rise(batch, n, n);
        } else {
            lemma_rise(batch, a, n);
        }
    } else if a < b {
        lemma_rise(batch, a, b - 1);
        lemma_next_tokens(batch, b - 1);
        lemma_rise_to(batch, b, n);
    } else {
        if b > 0 {
            lemma_rise(batch, b - 1, b - 1);
            lemma_next_tokens(batch, b - 1);
        }
        lemma_rise_to(batch, b, n);
    }
}

/// No start is above the number of all steps.
proof fn lemma_rise_to(batch: Batch, a: int, n: int)
    requires
        0 <= a <= n && n == batch.requests@.len(),
    ensures
        tokens_before(batch, a) <= tokens_before(batch, n),
    decreases n - a,
{
    if a < n {
        lemma_next_tokens(batch, a);
        lemma_rise_to(batch, a + 1, n);
    }
}

// ---------------------------------------------------------------- Where the pieces begin
/// No short request stands after a piece.
proof fn lemma_no_short_behind(
    k: ManyPlan,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    f: int,
    r: int,
)
    requires
        many_given(k, params, said, batch) && k.pieces,
        0 <= f <= r < batch.requests@.len() && !short_request(said, batch, k.of.w.keeps as int, f),
    ensures
        !short_request(said, batch, k.of.w.keeps as int, r),
    decreases r - f,
{
    if f < r {
        lemma_no_short_behind(k, params, said, batch, f, r - 1);
        reveal(many_given);
        assert(short_first(k, said, batch, r));
        assert(is_short(k, said, batch, r) == short_request(said, batch, k.of.w.keeps as int, r));
        assert(is_short(k, said, batch, r - 1) == short_request(
            said,
            batch,
            k.of.w.keeps as int,
            r - 1,
        ));
    }
}

/// **The steps of a short request end where the pieces begin, or before, and those of a piece start
/// there or later.**
proof fn lemma_split(k: ManyPlan, params: Seq<i64>, said: SpecUnitWords, batch: Batch, r: int)
    requires
        many_given(k, params, said, batch) && k.pieces && 0 <= r < batch.requests@.len(),
    ensures
        ({
            let (keeps, split) = (
                k.of.w.keeps as int,
                pieces_from(said, batch, k.of.w.keeps as int),
            );
            if short_request(said, batch, keeps, r) {
                tokens_before(batch, r + 1) <= split
            } else {
                split <= tokens_before(batch, r)
            }
        }),
        tokens_before(batch, r) <= tokens_before(batch, r + 1),
{
    let keeps = k.of.w.keeps as int;
    let f = front(said, batch, keeps, 0);
    lemma_front(said, batch, keeps, 0);
    lemma_rise(batch, r, r + 1);
    if short_request(said, batch, keeps, r) {
        if f <= r {
            lemma_no_short_behind(k, params, said, batch, f, r);
        }
        lemma_rise(batch, r + 1, f);
    } else {
        lemma_rise(batch, f, r);
    }
}

// ---------------------------------------------------------------- The two words are one
/// The word of the list at a point is the one that `beside_word` defines.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_own_word(
    p: BesidePlan,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    at: Flat,
    q: (int, int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && names_param_of(params, at.by),
        q.2 == flat_value(at, params, q.0, q.1) && 0 <= q.2 < p.t.n,
    ensures
        spot_fits(params, own_spot(p, at), q.0, q.1),
        spot_word(b, params, own_spot(p, at), q.0, q.1) == beside_word(
            p.t.word,
            p.k.of.w.keeps as int,
            said,
            batch,
            q.2,
        ),
{
    reveal(beside_known);
    reveal(beside_written);
    assert(word_of(b, column_at(p.t.at, p.t.kind, p.t.n as int), q.2) == beside_word(
        p.t.word,
        p.t.keeps as int,
        said,
        batch,
        q.2,
    ));
}

/// The value of `index`.
pub(super) proof fn lemma_index_value(
    p: BesidePlan,
    params: Seq<i64>,
    f: (int, int, int, int),
    q: (int, int),
)
    requires
        i64::MIN <= f.0 <= i64::MAX && i64::MIN <= f.1 <= i64::MAX && i64::MIN <= f.2 <= i64::MAX
            && i64::MIN <= f.3 <= i64::MAX,
        p.k.of.live < params.len(),
    ensures
        ({
            let at = split_word_index(p, f.0, f.1, f.2, f.3);
            names_param_of(params, at.by) && flat_value(at, params, q.0, q.1) == f.0 + f.1 * q.0
                + f.2 * q.1 + f.3 * params[p.k.of.live as int]
        }),
{
    lemma_mul_basics(params[p.k.of.live as int] as int);
}

/// What `lemma_same` says at one point.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub(super) open spec fn same_there(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
) -> bool {
    let own = own_spot(p, own_at(p, s));
    &&& spot_fits(params, own, q.0, q.1) && (other_spot(p, s) matches Some(o) ==> spot_fits(
        params,
        o,
        q.0,
        q.1,
    ))
    &&& on_side(p, side_of(p.t.word, s), said, batch, q.0, q.1) ==> spot_word(
        b,
        params,
        own,
        q.0,
        q.1,
    ) == match other_spot(p, s) {
        Some(o) => spot_word(b, params, o, q.0, q.1),
        None => 0,
    }
}

/// `q` is one of the points at which the list says `s`, where `n` requests run.
// verus-lint: allow(no-new-open-spec): two ranges a case
pub(super) open spec fn point_of(p: BesidePlan, s: Tells, n: int, q: (int, int)) -> bool {
    let (requests, keeps, per) = (
        p.k.of.w.requests as int,
        p.k.of.w.keeps as int,
        list_words_per_request(p.t.word, p.k.of.w.keeps as int),
    );
    &&& 0 <= q.0 < match s {
        Tells::Tail => per * requests - per * n,
        Tells::TailLevel => requests - n,
        _ => n,
    }
    &&& 0 <= q.1 < match s {
        Tells::Units => keeps,
        Tells::Step => keeps - 1,
        Tells::Nothing => per,
        _ => 1,
    }
}

/// The units that a short request writes, word by word.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_units(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Units,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (w, keeps, (x, y), n) = (p.k.of.w, p.k.of.w.keeps as int, q, batch.requests@.len() as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    // The word of the table of units that it repeats.
    lemma_words_of_request(p.k, b, params, said, batch, x, y);
    lemma_digits(x as nat, w.requests as nat, (y) as nat, keeps as nat);
    lemma_mul_is_commutative(keeps, x);
    lemma_mul_is_distributive_add_other_way(w.requests as int, keeps, 1);
    lemma_mul_is_commutative(w.requests as int, keeps + 1);
    lemma_mul_is_commutative(w.requests as int, keeps);
    lemma_mul_basics(w.requests as int);
    // The word of the list.
    lemma_digits(x as nat, w.requests as nat, (y) as nat, per as nat);
    lemma_mul_is_commutative(per, x);
    lemma_mul_is_commutative(per, w.requests as int);
    lemma_mul_nonnegative(per, x);
    lemma_fundamental_div_mod_converse(per * x + (y), per, x, y);
    lemma_index_value(p, params, (0, per, 1, 0), q);
    lemma_own_word(
        p,
        b,
        params,
        said,
        batch,
        split_word_index(p, 0, per, 1, 0),
        (x, y, per * x + y),
    );
}

/// The unit that a short request reads, which stands after those that it writes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_old(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Old,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (w, keeps, (x, y), n) = (p.k.of.w, p.k.of.w.keeps as int, q, batch.requests@.len() as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_words_of_request(p.k, b, params, said, batch, x, 0);
    // The word of the list.
    lemma_digits(x as nat, w.requests as nat, (keeps) as nat, per as nat);
    lemma_mul_is_commutative(per, x);
    lemma_mul_is_commutative(per, w.requests as int);
    lemma_mul_nonnegative(per, x);
    lemma_fundamental_div_mod_converse(per * x + (keeps), per, x, keeps);
    lemma_index_value(p, params, (keeps, per, 0, 0), q);
    lemma_own_word(
        p,
        b,
        params,
        said,
        batch,
        split_word_index(p, keeps, per, 0, 0),
        (x, y, per * x + keeps),
    );
    lemma_index_value(p, params, (0, 1, 0, 0), q);
}

/// The unit of a short request's last step, by how many it has.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_step(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Step,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (w, keeps, (x, y), n) = (p.k.of.w, p.k.of.w.keeps as int, q, batch.requests@.len() as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    // The word of the table of units that it repeats.
    lemma_words_of_request(p.k, b, params, said, batch, x, y);
    lemma_digits(x as nat, w.requests as nat, (y) as nat, keeps as nat);
    lemma_mul_is_commutative(keeps, x);
    lemma_mul_is_distributive_add_other_way(w.requests as int, keeps, 1);
    lemma_mul_is_commutative(w.requests as int, keeps + 1);
    lemma_mul_is_commutative(w.requests as int, keeps);
    lemma_mul_basics(w.requests as int);
    // The list has one word a request.
    lemma_index_value(p, params, (0, 1, 0, 0), q);
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (x, y, x));
}

/// The unit in the last place, for a piece or for a short request with a step in each place.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_last(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Last,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (w, keeps, (x, y), n) = (p.k.of.w, p.k.of.w.keeps as int, q, batch.requests@.len() as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    // The word of the table of units that it repeats.
    lemma_words_of_request(p.k, b, params, said, batch, x, keeps - 1);
    lemma_digits(x as nat, w.requests as nat, (keeps - 1) as nat, keeps as nat);
    lemma_mul_is_commutative(keeps, x);
    lemma_mul_is_distributive_add_other_way(w.requests as int, keeps, 1);
    lemma_mul_is_commutative(w.requests as int, keeps + 1);
    lemma_mul_is_commutative(w.requests as int, keeps);
    lemma_mul_basics(w.requests as int);
    // The list has one word a request.
    lemma_index_value(p, params, (0, 1, 0, 0), q);
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (x, y, x));
    lemma_index_value(p, params, (keeps - 1, keeps, 0, 0), q);
}

/// 0, for the requests of the other kernel.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_nothing(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Nothing,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (w, keeps, (x, y), n) = (p.k.of.w, p.k.of.w.keeps as int, q, batch.requests@.len() as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_words_of_request(p.k, b, params, said, batch, x, 0);
    if per > 1 {
        // The word of the list.
        lemma_digits(x as nat, w.requests as nat, (y) as nat, per as nat);
        lemma_mul_is_commutative(per, x);
        lemma_mul_is_commutative(per, w.requests as int);
        lemma_mul_nonnegative(per, x);
        lemma_fundamental_div_mod_converse(per * x + (y), per, x, y);
        lemma_index_value(p, params, (0, per, 1, 0), q);
        lemma_own_word(
            p,
            b,
            params,
            said,
            batch,
            split_word_index(p, 0, per, 1, 0),
            (x, y, per * x + y),
        );
    } else {
        // The list has one word a request.
        lemma_mul_basics(w.requests as int);
        lemma_index_value(p, params, (0, 1, 0, 0), q);
        lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (x, y, x));
    }
}

/// The words of the starts, at a request that runs.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_starts(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Start || s is Level,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let (x, y) = q;
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_words_of_request(p.k, b, params, said, batch, x, 0);
    assert(many_given(p.k, params, said, batch)) by {
        reveal(many_known);
    }
    lemma_split(p.k, params, said, batch, x);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(params[p.k.of.live as int] as int);
    lemma_mul_basics(p.k.of.w.requests as int);
    assert(word_of(b, column_at(p.k.starts.at, p.k.starts.kind, p.k.starts.requests + 1), x)
        == tokens_before(batch, x) && word_of(
        b,
        column_at(p.k.starts.at, p.k.starts.kind, p.k.starts.requests + 1),
        x + 1,
    ) == tokens_before(batch, x + 1)) by {
        reveal(many_known);
        lemma_starts_word(b, p.k.starts, batch);
    }
    lemma_index_value(p, params, (0, 1, 0, 0), q);
    lemma_index_value(p, params, (1, 1, 0, 0), q);
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 0), (x, y, x));
    lemma_own_word(p, b, params, said, batch, split_word_index(p, 1, 1, 0, 0), (x, y, x + 1));
}

/// The words after the requests that run.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_same_behind(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
        s is Tail || s is TailLevel,
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    reveal(same_there);
    let ((x, y), n, keeps) = (q, batch.requests@.len() as int, p.k.of.w.keeps as int);
    let per = list_words_per_request(p.t.word, keeps);
    assert(many_known(p.k, b, params, said, batch)) by {
        reveal(beside_known);
    }
    lemma_many_live(p.k, b, params, said, batch);
    lemma_mul_basics(x);
    lemma_mul_basics(y);
    lemma_mul_basics(n);
    lemma_mul_basics(p.k.of.w.requests as int);
    lemma_mul_nonnegative(per, n);
    lemma_mul_nonnegative(per, p.k.of.w.requests as int);
    if s is Tail {
        lemma_mul_is_commutative(per, n);
        lemma_index_after_first(per * n + x, n as nat, per);
        lemma_index_value(p, params, (0, 1, 0, per), q);
        lemma_own_word(
            p,
            b,
            params,
            said,
            batch,
            split_word_index(p, 0, 1, 0, per),
            (x, y, per * n + x),
        );
    } else {
        lemma_no_more_tokens(batch, n + x);
        lemma_no_more_tokens(batch, n + x + 1);
        lemma_index_value(p, params, (0, 1, 0, 1), q);
        lemma_index_value(p, params, (1, 1, 0, 1), q);
        lemma_own_word(p, b, params, said, batch, split_word_index(p, 0, 1, 0, 1), (x, y, n + x));
        lemma_own_word(
            p,
            b,
            params,
            said,
            batch,
            split_word_index(p, 1, 1, 0, 1),
            (x, y, n + x + 1),
        );
    }
}

/// **The list's word is the one that `s` says**, at each point of `s`, and both words lie in their
/// tables.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_same(
    p: BesidePlan,
    s: Tells,
    b: Seq<u8>,
    params: Seq<i64>,
    said: SpecUnitWords,
    batch: Batch,
    q: (int, int),
)
    requires
        beside_known(p, b, params, said, batch) && list_fits(p) && says(p.t.word, s) && point_of(
            p,
            s,
            batch.requests@.len() as int,
            q,
        ),
    ensures
        same_there(p, s, b, params, said, batch, q),
{
    match s {
        Tells::Tail | Tells::TailLevel => lemma_same_behind(p, s, b, params, said, batch, q),
        Tells::Start(_) | Tells::Level => lemma_same_starts(p, s, b, params, said, batch, q),
        Tells::Units => lemma_same_units(p, s, b, params, said, batch, q),
        Tells::Old => lemma_same_old(p, s, b, params, said, batch, q),
        Tells::Step => lemma_same_step(p, s, b, params, said, batch, q),
        Tells::Last => lemma_same_last(p, s, b, params, said, batch, q),
        Tells::Nothing => lemma_same_nothing(p, s, b, params, said, batch, q),
    }
}

} // verus!
