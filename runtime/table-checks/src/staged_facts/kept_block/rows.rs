//! **What a writer asks of a record's batched requests** ([`BatchSource`]): numbers, by batch
//! index. For the proofs alone, it also names the batch and the pages to which they belong, the
//! same that the block's statement speaks of.
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{tokens_before, BatchPages};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use super::super::record_aux_inputs::TokenAuxiliaryInput;
use super::super::record_feed::TokenFeed;
use super::super::record_open::kind_eq;
use coral_plan_ir::data::kind_width;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use super::super::record_feed::{feeding_step_of, FeedGiven};
use super::super::record_states::RequestStateRead;
#[cfg(verus_keep_ghost)]
use super::super::record_states::SpecUnitWords;
#[cfg(verus_keep_ghost)]
use super::leaf::{first_of, steps_of};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::word::{fits, lemma_number_fits, word_at};
use coral_plan_input_tables::word::number_at;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod leaf_row {
    use coral_spec::model::value::WordKindData;
    use vstd::prelude::*;
    verus! {

/// The values that a batched request gives a client input, one token after the other, for those
/// tokens alone for which the input has a value. Which tokens those are is said by the owner of
/// the batch, who knows the model.
#[derive(Clone, Copy)]
pub enum RequestInputWords<'a> {
    /// One word for each token.
    Words(&'a [u32]),
    /// One 32-bit number of this kind for each token, as the bytes lie in the request's text.
    Text(&'a [u8], WordKindData),
    /// One word for each token, each one more than the one before it. This is the first.
    Rise(u32),
    /// The same words for each token, one for each element: what a request's own leaf holds,
    /// which the emitter keeps from the request's admission.
    Same(&'a [u32]),
    /// The elements of one value of this kind, as the bytes lie in the request. They are the
    /// same for each token; a record with such a value has one.
    Value(&'a [u8], WordKindData),
}

} // verus!
}
pub use leaf_row::RequestInputWords;

verus! {

/// The GPU feeds batch token `t`: the host has only a filler for its input.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn gpu_feeds(f: Option<FeedGiven>, t: int) -> bool {
    f matches Some(x) && feeding_step_of(x.ups, t) is Some
}

impl<'a> RequestInputWords<'a> {
    /// Element `j` for the `i`-th of the tokens.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn at(self, i: int, j: int) -> int {
        match self {
            RequestInputWords::Words(w) => w@[i] as int,
            RequestInputWords::Text(b, k) => word_at(b@, i * 4, k.den()),
            RequestInputWords::Rise(v) => v + i,
            RequestInputWords::Same(w) => w@[j] as int,
            RequestInputWords::Value(b, k) => word_at(b@, j * word_width(k.den()), k.den()),
        }
    }

    /// It has a number for each of `steps` tokens and `elems` elements.
    #[verifier::opaque]
    pub open spec fn covers(self, steps: int, elems: int) -> bool {
        match self {
            RequestInputWords::Words(w) => w@.len() == steps && elems == 1,
            RequestInputWords::Text(b, k) => (k is U32 || k is I32) && b@.len() == steps * 4
                && elems == 1,
            RequestInputWords::Rise(v) => v + steps <= i32::MAX && elems == 1,
            RequestInputWords::Same(w) => steps == 0 || elems == w@.len(),
            RequestInputWords::Value(b, k) => (k is U8 || k is U32 || k is I32) && b@.len() == elems
                * word_width(k.den()),
        }
    }

    /// Each of its numbers fits a word of kind `k`.
    #[verifier::opaque]
    pub open spec fn numbers_fit_kind(self, k: WordKindData, steps: int, elems: int) -> bool {
        forall|i: int, j: int|
            0 <= i < steps && 0 <= j < elems ==> fits(k, #[trigger] self.at(i, j))
    }

    /// **Whether it has a number for each of `n` tokens and `elems` elements, each of which fits a
    /// word of kind `to`.** The maker of a run asks it once.
    pub fn check_covers_and_fits(&self, to: WordKindData, n: usize, elems: usize) -> (r: bool)
        ensures
            r ==> self.covers(n as int, elems as int) && self.numbers_fit_kind(
                to,
                n as int,
                elems as int,
            ),
    {
        if let RequestInputWords::Value(b, k) = self {
            return value_goes_in(b, *k, to, n, elems);
        }
        proof {
            reveal(RequestInputWords::covers);
            reveal(RequestInputWords::numbers_fit_kind);
        }
        let r = match self {
            RequestInputWords::Rise(v) => elems == 1 && *v <= i32::MAX as u32 && n
                <= i32::MAX as usize - *v as usize && check_word_fits(to, *v as i64)
                && check_word_fits(to, *v as i64 + n as i64),
            RequestInputWords::Words(w) => w.len() == n && elems == 1 && self.all_in(to, n, 1),
            RequestInputWords::Text(b, k) => {
                let whole = b.len() / 4 == n && b.len() % 4 == 0
                    && matches!(k, WordKindData::U32 | WordKindData::I32) && elems == 1;
                // A column of the text's own kind holds each of its words, so none is looked at.
                whole && (kind_eq(*k, to) || self.all_in(to, n, 1))
            },
            // The values are the same for each token, so one token is looked at, and none for a
            // column of unsigned words, which can hold each.
            RequestInputWords::Same(w) => n == 0 || elems == w.len() && (
            matches!(to, WordKindData::U32) || self.all_in(to, 1, elems)),
            // Answered above.
            RequestInputWords::Value(_, _) => false,
        };
        proof {
            if r {
                assert forall|i: int, j: int| 0 <= i < n && 0 <= j < elems implies fits(
                    to,
                    #[trigger] self.at(i, j),
                ) by {
                    match self {
                        RequestInputWords::Same(_) => assert(self.at(i, j) == self.at(0, j)),
                        RequestInputWords::Text(b, k) => if *k == to {
                            lemma_number_fits(b@, i * 4, to);
                        },
                        _ => {},
                    }
                }
            }
        }
        r
    }

    /// Each number of the first `n` tokens fits a word of kind `to`.
    fn all_in(&self, to: WordKindData, n: usize, elems: usize) -> (r: bool)
        requires
            self.covers(
                if self is Same {
                    1
                } else {
                    n as int
                },
                elems as int,
            ),
            self is Same ==> n <= 1,
        ensures
            r ==> forall|i: int, j: int|
                0 <= i < n && 0 <= j < elems ==> fits(to, #[trigger] self.at(i, j)),
    {
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n && self.covers(
                    if self is Same {
                        1
                    } else {
                        n as int
                    },
                    elems as int,
                ),
                self is Same ==> n <= 1,
                forall|k: int, j: int|
                    0 <= k < i && 0 <= j < elems ==> fits(to, #[trigger] self.at(k, j)),
            decreases n - i,
        {
            let mut j: usize = 0;
            while j < elems
                invariant
                    i < n && j <= elems && self.covers(
                        if self is Same {
                            1
                        } else {
                            n as int
                        },
                        elems as int,
                    ),
                    self is Same ==> n <= 1,
                    forall|k: int| 0 <= k < j ==> fits(to, #[trigger] self.at(i as int, k)),
                decreases elems - j,
            {
                if !check_word_fits(
                    to,
                    self.number(
                        i,
                        j,
                        Ghost(
                            if self is Same {
                                1
                            } else {
                                n as int
                            },
                        ),
                        Ghost(elems as int),
                    ),
                ) {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        true
    }

    /// **Whether element `j` of all `n` tokens lies in `lo ..= hi`**, where that can be told
    /// without a look at each: the numbers rise by one, or they are the same.
    pub fn within(&self, n: usize, j: usize, lo: i64, hi: i64, Ghost(elems): Ghost<int>) -> (r:
        bool)
        requires
            self.covers(n as int, elems) && j < elems,
        ensures
            r ==> forall|i: int| 0 <= i < n ==> lo <= #[trigger] self.at(i, j as int) <= hi,
    {
        if n == 0 {
            return true;
        }
        proof {
            reveal(RequestInputWords::covers);
        }
        match self {
            RequestInputWords::Rise(v) => lo <= *v as i64 && *v as i64 + (n - 1) as i64 <= hi,
            RequestInputWords::Same(_) | RequestInputWords::Value(_, _) => {
                let v = self.number(0, j, Ghost(n as int), Ghost(elems));
                assert(forall|i: int|
                    0 <= i < n ==> #[trigger] self.at(i, j as int) == self.at(0, j as int));
                lo <= v && v <= hi
            },
            _ => false,
        }
    }

    /// Element `j` for the `i`-th of its `steps` tokens.
    pub fn number(
        &self,
        i: usize,
        j: usize,
        Ghost(steps): Ghost<int>,
        Ghost(elems): Ghost<int>,
    ) -> (v: i64)
        requires
            self.covers(steps, elems) && i < steps && j < elems,
        ensures
            v == self.at(i as int, j as int),
    {
        proof {
            reveal(RequestInputWords::covers);
        }
        match self {
            RequestInputWords::Words(w) => w[i] as i64,
            RequestInputWords::Text(b, k) => {
                assert(b@.len() == vstd::slice::spec_slice_len(*b));
                number_at(b, i * 4, *k)
            },
            RequestInputWords::Rise(v) => *v as i64 + i as i64,
            RequestInputWords::Same(w) => w[j] as i64,
            RequestInputWords::Value(b, k) => {
                proof {
                    lemma_value_there(*k, elems, j as int);
                }
                assert(b@.len() == vstd::slice::spec_slice_len(*b));
                match k {
                    WordKindData::U8 => {
                        assert(b@.subrange(j as int, j + 1)[0] == b@[j as int]);
                        b[j] as i64
                    },
                    _ => number_at(b, j * 4, *k),
                }
            },
        }
    }
}

/// `check_covers_and_fits` of a value. A value of another kind than the column's is refused, so
/// none of its elements, which may be millions, is looked at.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn value_goes_in(b: &[u8], k: WordKindData, to: WordKindData, n: usize, elems: usize) -> (r: bool)
    ensures
        r ==> RequestInputWords::Value(b, k).covers(n as int, elems as int)
            && RequestInputWords::Value(b, k).numbers_fit_kind(to, n as int, elems as int),
{
    let w = kind_width(&k) as usize;
    let r = matches!(k, WordKindData::U8 | WordKindData::U32 | WordKindData::I32) && b.len() / w
        == elems && b.len() % w == 0 && kind_eq(k, to);
    proof {
        if r {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b@.len() as int, w as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(elems as int, w as int);
            reveal(RequestInputWords::covers);
            reveal(RequestInputWords::numbers_fit_kind);
            assert forall|i: int, j: int| 0 <= i < n && 0 <= j < elems implies fits(
                to,
                #[trigger] RequestInputWords::Value(b, k).at(i, j),
            ) by {
                lemma_value_fits(b@, k, elems as int, j);
            }
        }
    }
    r
}

/// Element `j` of `n` lies inside the value's bytes.
proof fn lemma_value_there(k: WordKindData, n: int, j: int)
    requires
        0 <= j < n,
    ensures
        0 <= j * word_width(k.den()) && j * word_width(k.den()) + word_width(k.den()) <= n
            * word_width(k.den()),
{
    let w = word_width(k.den()) as int;
    vstd::arithmetic::mul::lemma_mul_inequality(j + 1, n, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, j, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(j, w);
}

/// Element `j` of a value is a word of the value's own kind.
// verus-lint: allow(bytes): a value's bytes, as the request has them
proof fn lemma_value_fits(b: Seq<u8>, k: WordKindData, n: int, j: int)
    requires
        (k is U8 || k is U32 || k is I32) && b.len() == n * word_width(k.den()) && 0 <= j < n,
    ensures
        fits(k, word_at(b, j * word_width(k.den()), k.den())),
{
    lemma_value_there(k, n, j);
    if !(k is U8) {
        lemma_number_fits(b, j * 4, k);
    }
}

/// Whether `v` fits a word of kind `k`, one of one, four or eight bytes.
pub(super) fn check_word_fits(k: WordKindData, v: i64) -> (r: bool)
    ensures
        r == fits(k, v as int),
{
    match k {
        WordKindData::U8 => 0 <= v && v <= u8::MAX as i64,
        WordKindData::U32 => 0 <= v && v <= u32::MAX as i64,
        WordKindData::I32 => i32::MIN as i64 <= v && v <= i32::MAX as i64,
        WordKindData::U64 => 0 <= v,
        WordKindData::I64 => true,
    }
}

/// The batched requests of one record, as a writer asks for them.
pub trait BatchSource {
    /// The batch that they form.
    spec fn batch(&self) -> Batch;

    /// The pages of its batched requests in store `e`.
    spec fn pages(&self, e: int) -> BatchPages<'_>;

    /// How many stores of pages there are.
    spec fn stores(&self) -> int;

    /// What the owner keeps true of the batch.
    spec fn wf(&self) -> bool;

    /// Element `j` of client input `x` at new token `i` of batched request `s`.
    spec fn leaf_at(&self, x: int, s: int, i: int, j: int) -> int;

    /// How many elements input `x` has for each token.
    spec fn leaf_elems(&self, x: int) -> int;

    /// There is an input `x`, and if `picked` it has values for the outputs alone.
    spec fn has_input(&self, x: int, picked: bool) -> bool;

    /// Every number of input `x` fits a word of kind `k`.
    spec fn leaf_fits(&self, x: int, k: WordKindData) -> bool;

    /// What store of units `g` says of the batched requests.
    spec fn said(&self, g: int) -> SpecUnitWords;

    /// How many stores of units there are.
    spec fn unit_stores(&self) -> int;

    /// Their batch is well formed.
    proof fn lemma_batch_right(&self)
        requires
            self.wf(),
        ensures
            self.batch().wf(),
    ;

    /// How many stores of pages there are.
    fn store_count(&self) -> (n: usize)
        ensures
            n == self.stores(),
    ;

    /// How many lists of pages store `e` has.
    fn lists_of_store(&self, e: usize) -> (n: usize)
        requires
            self.wf() && e < self.stores(),
        ensures
            n == self.pages(e as int).units@.len(),
    ;

    /// How many stores of units there are.
    fn unit_store_count(&self) -> (n: usize)
        ensures
            n == self.unit_stores(),
    ;

    /// Whether input `x` has an element `j`, with values for the outputs alone if `picked`, and all
    /// its numbers fit words of kind `k`.
    fn gives_input(&self, x: usize, picked: bool, j: usize, k: WordKindData) -> (r: bool)
        ensures
            r ==> self.has_input(x as int, picked) && self.leaf_fits(x as int, k) && j
                < self.leaf_elems(x as int),
    ;

    /// Whether element `j` of input `x` lies in `lo ..= hi` at each token for which the input has a
    /// value: at the outputs alone if `picked`. With `but_fed`, a token that the GPU feeds is not
    /// asked, since the host has only a filler for it. `Err`: it does not, with the batched request
    /// where it fails if that is known.
    fn values_between(
        &self,
        x: usize,
        picked: bool,
        j: usize,
        range: (i64, i64),
        but_fed: bool,
    ) -> (r: Result<(), Option<usize>>)
        requires
            self.wf(),
        ensures
            r is Ok ==> forall|s: int, i: int|
                0 <= s < self.batch().requests@.len() && steps_of(self.batch(), picked, s).0 <= i
                    < steps_of(self.batch(), picked, s).0 + steps_of(self.batch(), picked, s).1
                    ==> (but_fed && !picked && gpu_feeds(
                    self.fed(),
                    tokens_before(self.batch(), s) + i,
                )) || range.0 <= #[trigger] self.leaf_at(x as int, s, i, j as int) <= range.1,
    ;

    /// Which of the batch tokens the GPU feeds, on a plan with a feed table.
    spec fn fed(&self) -> Option<FeedGiven>;

    /// `fed`, for running code.
    fn feed(&self) -> (r: Option<TokenFeed<'_>>)
        requires
            self.wf(),
        ensures
            r is Some == self.fed() is Some,
            r matches Some(x) ==> self.fed() == Some(x.given()),
    ;

    /// What is said of each batch token, on a plan whose tokens read values or are computed
    /// together.
    spec fn token_aux_inputs(&self) -> Seq<TokenAuxiliaryInput>;

    /// `token_aux_inputs`, for running code.
    fn token_aux_inputs_exec(&self) -> (r: &[TokenAuxiliaryInput])
        requires
            self.wf(),
        ensures
            r@ == self.token_aux_inputs(),
    ;

    /// How many batched requests there are.
    fn request_count(&self) -> (n: usize)
        requires
            self.wf(),
        ensures
            n == self.batch().requests@.len(),
    ;

    /// How many tokens batched request `s` had before the record, and how many the record runs.
    fn steps(&self, s: usize) -> (r: (usize, usize))
        requires
            self.wf() && s < self.batch().requests@.len(),
        ensures
            r.0 == self.batch().requests@[s as int].old && r.1
                == self.batch().requests@[s as int].count,
    ;

    /// Which of its new tokens give an output: the first one, counted from the first new token, and
    /// how many.
    fn outputs(&self, s: usize) -> (r: (usize, usize))
        requires
            self.wf() && s < self.batch().requests@.len(),
        ensures
            r.0 == self.batch().requests@[s as int].emit_first() && r.1
                == self.batch().requests@[s as int].emit_count(),
    ;

    /// The first page that batched request `s` lists in store `e`.
    fn first_page(&self, e: usize, s: usize) -> (n: u32)
        requires
            self.wf() && e < self.stores() && s < self.batch().requests@.len(),
        ensures
            n == self.pages(e as int).first_of(s as int),
    ;

    /// Where the first new token of batched request `s` lies in store `e`: the page's place in the
    /// request's list, and the cell in that page. It takes no division: the owner moves both as the
    /// request grows.
    fn place(&self, e: usize, s: usize, cells: u32) -> (r: (usize, u32))
        requires
            self.wf() && e < self.stores() && s < self.batch().requests@.len() && cells > 0,
            cells * self.pages(e as int).first_of(s as int) <= self.batch().requests@[s as int].old,
        ensures
            (self.pages(e as int).first_of(s as int) + r.0) * cells + r.1
                == self.batch().requests@[s as int].old && r.1 < cells,
    ;

    /// The pages that batched request `s` lists in store `e`.
    fn units(&self, e: usize, s: usize) -> (u: &[u32])
        requires
            self.wf() && e < self.stores() && s < self.batch().requests@.len(),
        ensures
            s < self.pages(e as int).units@.len() ==> u@ == self.pages(e as int).units@[s as int],
    ;

    /// What each batched request reads in store of units `g`.
    fn reads_of(&self, g: usize) -> (r: &[RequestStateRead])
        requires
            self.wf() && g < self.unit_stores(),
        ensures
            r@ == self.said(g as int).reads,
    ;

    /// The units of store `g` that the batched requests write.
    fn units_written_in(&self, g: usize) -> (u: &[usize])
        requires
            self.wf() && g < self.unit_stores(),
        ensures
            u@ == self.said(g as int).writes,
    ;

    /// How many new tokens of batched request `s` come before the mid-prompt state that it leaves.
    /// `None`: its plan has no such states.
    fn way(&self, s: usize) -> (w: Option<usize>)
        requires
            self.wf() && s < self.batch().requests@.len(),
        ensures
            w == self.batch().requests@[s as int].way,
    ;

    /// The table of cuts of store `g`, which says where the mid-prompt states lie; empty for a
    /// store in which no batched request leaves one.
    fn request_cuts(&self, g: usize) -> (u: &[usize])
        requires
            self.wf() && g < self.unit_stores(),
        ensures
            u@ == self.said(g as int).cuts,
    ;

    /// What batched request `s` gives input `x`, for its new tokens or, if `picked`, for its
    /// outputs. `at`: how many of those the record has before this request.
    fn input_words(&self, x: usize, picked: bool, s: usize, at: usize) -> (r: RequestInputWords<'_>)
        requires
            self.wf() && s < self.batch().requests@.len() && self.has_input(x as int, picked) && at
                == first_of(self.batch(), picked, s as int),
        ensures
            r.covers(steps_of(self.batch(), picked, s as int).1, self.leaf_elems(x as int)),
            forall|i: int, j: int|
                0 <= i < steps_of(self.batch(), picked, s as int).1 && 0 <= j < self.leaf_elems(
                    x as int,
                ) ==> #[trigger] r.at(i, j) == self.leaf_at(
                    x as int,
                    s as int,
                    steps_of(self.batch(), picked, s as int).0 + i,
                    j,
                ),
            forall|k: WordKindData|
                self.leaf_fits(x as int, k) ==> #[trigger] r.numbers_fit_kind(
                    k,
                    steps_of(self.batch(), picked, s as int).1,
                    self.leaf_elems(x as int),
                ),
    ;
}

} // verus!
