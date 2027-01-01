//! **The cache write's two facts about where a batch token is written.** The slot word of batch
//! token `t` is the cache row of its position in its request's pages, with one fact for each
//! direction of the equality. They read the page table, which stays on the GPU, so no word that the
//! record sends decides them. Like the `Apart` fact they are recognized by their form at open
//! ([`slot_fact_matches`]) and proved from the cells that the record was checked with and the words
//! that the table holds.
use super::{
    build_first_page_word, build_linear_constant, build_linear_one_term, build_linear_two_terms,
    KvIds,
};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::int_pass::int_fact_eq;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use {
    super::super::{
        block_table::{page_at, pages_there, pages_in_table_below},
        device_table::buffer_holds_words,
        fact_in,
        page_words::{buffer_word, lemma_buffer_word, table_word},
        record_states::starts_say,
        record_cells::{
            cells_at, cells_say, lens_say, slot_words_say, words_say, lemma_cells_at,
            lemma_next_tokens, lemma_step_slot, request_fits, tokens_before, CellTables,
            BatchPages,
        },
    },
    super::{
        dim, first_page, first_page_words, lemma_linear_one_term, lemma_linear_two_terms,
        lemma_sum_one_word, lemma_sum_three_words, lin, buffer_word_term,
    },
    crate::batch::Batch,
    coral_plan_ir::data::{affines_den, linears_den},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box, sum_strides,
        sum_terms, sum_words, var_val, word_value, Affine, Args, BufferId, DimId, Linear, Mem,
        MemAssert, Names, ParamId, Point, Var, Word,
    },
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse,
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_unary_negation,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;

verus! {

/// `c + param_only_args * x0 + a1 * x1 + a2 * x2`, as plan data.
fn build_linear_three_terms(a: (i64, VarData), b: (i64, VarData), c: (i64, VarData)) -> (l:
    LinearData)
    ensures
        l.den() == lin(
            0,
            seq![(a.0 as int, a.1.den()), (b.0 as int, b.1.den()), (c.0 as int, c.1.den())],
        ),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push(a);
    terms.push(b);
    terms.push(c);
    let l = LinearData { constant: 0, terms, stride_terms: Vec::new() };
    proof {
        assert(l.den().terms =~= seq![
            (a.0 as int, a.1.den()),
            (b.0 as int, b.1.den()),
            (c.0 as int, c.1.den()),
        ]);
        assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    l
}

/// A linear term and one weighted word.
fn build_affine_one_word(linear: LinearData, a: (i64, WordData)) -> (r: AffineData)
    ensures
        r.den() == (Affine { linear: linear.den(), words: seq![(a.0 as int, a.1.den())] }),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    words.push(a);
    let r = AffineData { linear, words };
    proof {
        assert(r.den().words =~= seq![(a.0 as int, a.1.den())]);
    }
    r
}

/// A linear term and two weighted words.
fn build_affine_two_words(linear: LinearData, a: (i64, WordData), b: (i64, WordData)) -> (r:
    AffineData)
    ensures
        r.den() == (Affine {
            linear: linear.den(),
            words: seq![(a.0 as int, a.1.den()), (b.0 as int, b.1.den())],
        }),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    words.push(a);
    words.push(b);
    let r = AffineData { linear, words };
    proof {
        assert(r.den().words =~= seq![(a.0 as int, a.1.den()), (b.0 as int, b.1.den())]);
    }
    r
}

/// Where batched request `d1` starts (`next`: the one after it).
closed spec fn start_word(ids: KvIds, next: bool) -> Word {
    buffer_word_term(
        BufferIx(ids.starts.buf),
        lin(
            if next {
                ids.starts.at + 1
            } else {
                ids.starts.at as int
            },
            seq![(1, dim(1))],
        ),
        ids.kind,
    )
}

/// The length of batched request `d1`.
closed spec fn len_word(ids: KvIds) -> Word {
    buffer_word_term(BufferIx(ids.lens.buf), lin(ids.lens.at as int, seq![(1, dim(1))]), ids.kind)
}

/// The slot of batch token `d0`.
closed spec fn slot_word(ids: KvIds) -> Word {
    buffer_word_term(
        BufferIx(ids.slots.buf),
        lin(ids.slots.at as int, seq![(1, dim(0))]),
        ids.slot_kind,
    )
}

/// The page of entry `step_graph_after` of batched request `d1`.
closed spec fn page_word(ids: KvIds) -> Word {
    buffer_word_term(ids.block, lin(0, seq![(ids.width as int, dim(1)), (1, dim(2))]), ids.kind)
}

/// The box of `slot_fact`: a live batch token, a batched request, an entry of its row of the page
/// table, and a cell of a page.
closed spec fn slot_bounds(ids: KvIds) -> Seq<Linear> {
    seq![
        lin(0, seq![(1, Var::Param(ParamId(ids.token_count_param.0 as nat)))]),
        lin(0, seq![(1, Var::Param(ParamId(ids.reqs.0 as nat)))]),
        lin(ids.width as int, Seq::empty()),
        lin(ids.cells as int, Seq::empty()),
    ]
}

/// The guards of `slot_fact`: `t` is a batch token of `s`, and its position is `C p + r`, or `C *
/// (first[s] + p) + r` where old pages leave the front of the table.
closed spec fn slot_guards(ids: KvIds) -> Seq<Affine> {
    let c = ids.cells as int;
    seq![
        Affine { linear: lin(0, seq![(1, dim(0))]), words: seq![(-1, start_word(ids, false))] },
        Affine { linear: lin(-1, seq![(-1, dim(0))]), words: seq![(1, start_word(ids, true))] },
        Affine {
            linear: lin(0, seq![(c, dim(2)), (1, dim(3)), (-1, dim(0))]),
            words: first_page_words(ids.first, ids.kind, c, 1) + seq![
                (-1, len_word(ids)),
                (1, start_word(ids, true)),
            ],
        },
        Affine {
            linear: lin(0, seq![(1, dim(0)), (-c, dim(2)), (-1, dim(3))]),
            words: seq![(1, len_word(ids)), (-1, start_word(ids, true))] + first_page_words(
                ids.first,
                ids.kind,
                -c,
                1,
            ),
        },
    ]
}

/// The value that `slot_fact` says is at least 0.
closed spec fn slot_last(ids: KvIds, most: bool) -> Affine {
    let c = ids.cells as int;
    if most {
        Affine {
            linear: lin(0, seq![(1, dim(3))]),
            words: seq![(c, page_word(ids)), (-1, slot_word(ids))],
        }
    } else {
        Affine {
            linear: lin(0, seq![(-1, dim(3))]),
            words: seq![(1, slot_word(ids)), (-c, page_word(ids))],
        }
    }
}

/// **The slot of a batch token is the cache row of its position** in its request's pages, over `(t,
/// s, p, r)` in `[N, S, W, C]`. If `t` is a batch token of batched request `s` and its position
/// `len[s] - T[s+1] + t` is `C p + r`, the slot is at least `C * bt[W s + p] + r` (`most`: at
/// most). With `ids.first` the position is `C * (first[s] + p) + r`: entry `p` is the request's
/// page `first[s] + p`.
pub closed spec fn slot_fact(ids: KvIds, most: bool) -> MemAssert {
    MemAssert::AllHold {
        rank: 4,
        bounds: slot_bounds(ids),
        guards: slot_guards(ids),
        conclusion: slot_last(ids, most),
    }
}

/// Where batched request `d1` starts (`next`: the one after it), as plan data.
fn build_start_word(ids: &KvIds, next: bool) -> (w: WordData)
    requires
        ids.starts.at < i64::MAX,
    ensures
        w.den() == start_word(*ids, next),
{
    WordData {
        buffer: BufferIx(ids.starts.buf),
        index: build_linear_one_term(
            if next {
                ids.starts.at + 1
            } else {
                ids.starts.at
            },
            1,
            VarData::Dim(1),
        ),
        kind: ids.kind,
    }
}

/// The length of batched request `d1`, as plan data.
fn build_length_word(ids: &KvIds) -> (w: WordData)
    ensures
        w.den() == len_word(*ids),
{
    WordData {
        buffer: BufferIx(ids.lens.buf),
        index: build_linear_one_term(ids.lens.at, 1, VarData::Dim(1)),
        kind: ids.kind,
    }
}

/// The box of `slot_fact`, as plan data.
fn build_slot_bounds(ids: &KvIds) -> (r: Vec<LinearData>)
    ensures
        linears_den(r@) == slot_bounds(*ids),
{
    let mut r: Vec<LinearData> = Vec::new();
    r.push(build_linear_one_term(0, 1, VarData::Param(ids.token_count_param)));
    r.push(build_linear_one_term(0, 1, VarData::Param(ids.reqs)));
    r.push(build_linear_constant(ids.width));
    r.push(build_linear_constant(ids.cells));
    proof {
        assert(linears_den(r@) =~= slot_bounds(*ids));
    }
    r
}

/// The third guard of `slot_fact`, as plan data.
fn build_least_position_guard(ids: &KvIds) -> (r: AffineData)
    requires
        ids.starts.at < i64::MAX,
    ensures
        r.den() == slot_guards(*ids)[2],
{
    let c = ids.cells;
    let mut words: Vec<(i64, WordData)> = Vec::new();
    if let Some(f) = &ids.first {
        words.push((c, build_first_page_word(f, ids.kind, 1)));
    }
    words.push((-1, build_length_word(ids)));
    words.push((1, build_start_word(ids, true)));
    let r = AffineData {
        linear: build_linear_three_terms(
            (c, VarData::Dim(2)),
            (1, VarData::Dim(3)),
            (-1, VarData::Dim(0)),
        ),
        words,
    };
    proof {
        assert(r.den().words =~= slot_guards(*ids)[2].words);
    }
    r
}

/// The fourth guard of `slot_fact`, as plan data.
fn build_most_position_guard(ids: &KvIds) -> (r: AffineData)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        r.den() == slot_guards(*ids)[3],
{
    let c = ids.cells;
    let mut words: Vec<(i64, WordData)> = Vec::new();
    words.push((1, build_length_word(ids)));
    words.push((-1, build_start_word(ids, true)));
    if let Some(f) = &ids.first {
        words.push((-c, build_first_page_word(f, ids.kind, 1)));
    }
    let r = AffineData {
        linear: build_linear_three_terms(
            (1, VarData::Dim(0)),
            (-c, VarData::Dim(2)),
            (-1, VarData::Dim(3)),
        ),
        words,
    };
    proof {
        assert(r.den().words =~= slot_guards(*ids)[3].words);
    }
    r
}

/// The guards of `slot_fact`, as plan data.
fn guards_of(ids: &KvIds) -> (r: Vec<AffineData>)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        affines_den(r@) == slot_guards(*ids),
{
    let mut r: Vec<AffineData> = Vec::new();
    r.push(
        build_affine_one_word(
            build_linear_one_term(0, 1, VarData::Dim(0)),
            (-1, build_start_word(ids, false)),
        ),
    );
    r.push(
        build_affine_one_word(
            build_linear_one_term(-1, -1, VarData::Dim(0)),
            (1, build_start_word(ids, true)),
        ),
    );
    r.push(build_least_position_guard(ids));
    r.push(build_most_position_guard(ids));
    proof {
        assert(affines_den(r@) =~= slot_guards(*ids));
    }
    r
}

/// The value that `slot_fact` says is at least 0, as plan data.
fn build_slot_conclusion(ids: &KvIds, most: bool) -> (r: AffineData)
    requires
        ids.cells > i64::MIN,
    ensures
        r.den() == slot_last(*ids, most),
{
    let slot = WordData {
        buffer: BufferIx(ids.slots.buf),
        index: build_linear_one_term(ids.slots.at, 1, VarData::Dim(0)),
        kind: ids.slot_kind,
    };
    let page = WordData {
        buffer: ids.block,
        index: build_linear_two_terms(0, ids.width, VarData::Dim(1), 1, VarData::Dim(2)),
        kind: ids.kind,
    };
    if most {
        build_affine_two_words(
            build_linear_one_term(0, 1, VarData::Dim(3)),
            (ids.cells, page),
            (-1, slot),
        )
    } else {
        build_affine_two_words(
            build_linear_one_term(0, -1, VarData::Dim(3)),
            (1, slot),
            (-ids.cells, page),
        )
    }
}

/// `slot_fact`, as plan data.
fn slot_fact_data(ids: &KvIds, most: bool) -> (a: AssertData)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        a.den() == slot_fact(*ids, most),
{
    let a = AssertData::AllHold {
        rank: 4,
        bounds: build_slot_bounds(ids),
        guards: guards_of(ids),
        conclusion: build_slot_conclusion(ids, most),
    };
    proof {
        reveal(AssertData::den);
    }
    a
}

/// **Is `fact` one of the two slot facts of the cache write with these ids?** Compared word for
/// word.
pub fn slot_fact_matches(fact: &AssertData, ids: &KvIds, most: bool) -> (r: bool)
    ensures
        r ==> fact.den() == slot_fact(*ids, most),
{
    if ids.cells == i64::MIN || ids.starts.at == i64::MAX {
        return false;
    }
    int_fact_eq(fact, &slot_fact_data(ids, most))
}

/// A linear term with three terms and no stride terms evaluates to the sum of them.
proof fn lemma_linear_three_terms(args: Args, pt: Point, l: Linear, x0: int, x1: int, x2: int)
    requires
        l.terms.len() == 3,
        l.stride_terms.len() == 0,
        var_val(args, pt, l.terms[0].1) == Some(x0),
        var_val(args, pt, l.terms[1].1) == Some(x1),
        var_val(args, pt, l.terms[2].1) == Some(x2),
    ensures
        eval_linear(args, pt, l) == Some(
            l.constant + l.terms[0].0 * x0 + l.terms[1].0 * x1 + l.terms[2].0 * x2,
        ),
{
    reveal_with_fuel(sum_terms, 4);
    reveal_with_fuel(sum_strides, 1);
}

/// The sum of two loaded words.
proof fn lemma_sum_two_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, x0: int, x1: int)
    requires
        ws.len() == 2,
        word_value(m, args, pt, ws[0].1) == Some(x0),
        word_value(m, args, pt, ws[1].1) == Some(x1),
    ensures
        sum_words(m, args, pt, ws, 2) == Some(ws[0].0 * x0 + ws[1].0 * x1),
{
    reveal_with_fuel(sum_words, 3);
}

/// The word `b[c0 + d]` at a point whose coordinate `d` is `pt[d]`.
proof fn lemma_word_at(
    m: Mem,
    args: Args,
    pt: Point,
    b: BufferIx,
    kind: WordKindData,
    c0: int,
    d: nat,
)
    requires
        d < pt.len(),
    ensures
        word_value(m, args, pt, buffer_word_term(b, lin(c0, seq![(1int, dim(d))]), kind))
            == buffer_word(m, args, b, kind, c0 + pt[d as int]),
{
    let l = lin(c0, seq![(1int, dim(d))]);
    lemma_linear_one_term(args, pt, l, pt[d as int]);
    lemma_buffer_word(m, args, pt, l, b, kind, c0 + pt[d as int]);
}

/// A term from its linear part and its loaded words.
proof fn lemma_affine_sum(m: Mem, args: Args, pt: Point, a: Affine, l: int, w: int)
    requires
        eval_linear(args, pt, a.linear) == Some(l),
        sum_words(m, args, pt, a.words, a.words.len()) == Some(w),
    ensures
        eval_affine(m, args, pt, a) == Some(l + w),
{
}

/// The first two guards at a point: `t - T[s]` and `T[s+1] - 1 - t`.
proof fn lemma_start_guards(m: Mem, args: Args, ids: KvIds, pt: Point, x0: int, x1: int)
    requires
        pt.len() == 4,
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + pt[1]) == Some(x0),
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1 + pt[1]) == Some(
            x1,
        ),
    ensures
        eval_affine(m, args, pt, slot_guards(ids)[0]) == Some(pt[0] - x0),
        eval_affine(m, args, pt, slot_guards(ids)[1]) == Some(x1 - 1 - pt[0]),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(sum_words);
    hide(word_value);
    let (a, b) = (slot_guards(ids)[0], slot_guards(ids)[1]);
    lemma_word_at(m, args, pt, BufferIx(ids.starts.buf), ids.kind, ids.starts.at as int, 1);
    lemma_word_at(m, args, pt, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1, 1);
    lemma_linear_one_term(args, pt, a.linear, pt[0]);
    lemma_sum_one_word(m, args, pt, a.words, x0);
    assert(a.linear.terms[0].0 == 1);
    lemma_mul_basics(pt[0]);
    assert(a.words[0].0 == -1);
    lemma_mul_unary_negation(1, x0);
    lemma_affine_sum(m, args, pt, a, pt[0], -x0);
    lemma_linear_one_term(args, pt, b.linear, pt[0]);
    lemma_sum_one_word(m, args, pt, b.words, x1);
    assert(b.linear.terms[0].0 == -1);
    lemma_mul_unary_negation(1, pt[0]);
    assert(b.words[0].0 == 1);
    lemma_mul_basics(x1);
    lemma_affine_sum(m, args, pt, b, -1 - pt[0], x1);
}

/// The start of the batched request after `pt[1]`, and the length of `pt[1]`, as the guards read
/// them.
proof fn lemma_end_words(m: Mem, args: Args, ids: KvIds, pt: Point)
    requires
        pt.len() == 4,
    ensures
        word_value(m, args, pt, start_word(ids, true)) == buffer_word(
            m,
            args,
            BufferIx(ids.starts.buf),
            ids.kind,
            ids.starts.at + 1 + pt[1],
        ),
        word_value(m, args, pt, len_word(ids)) == buffer_word(
            m,
            args,
            BufferIx(ids.lens.buf),
            ids.kind,
            ids.lens.at + pt[1],
        ),
{
    lemma_word_at(m, args, pt, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1, 1);
    lemma_word_at(m, args, pt, BufferIx(ids.lens.buf), ids.kind, ids.lens.at as int, 1);
}

/// The slot of batch token `pt[0]` and the page of entry `pt[2]` of batched request `pt[1]`, as the
/// last term reads them.
proof fn lemma_cell_words(m: Mem, args: Args, ids: KvIds, pt: Point)
    requires
        pt.len() == 4,
    ensures
        word_value(m, args, pt, slot_word(ids)) == table_word(
            m,
            args,
            ids.slots,
            ids.slot_kind,
            pt[0],
        ),
        word_value(m, args, pt, page_word(ids)) == buffer_word(
            m,
            args,
            ids.block,
            ids.kind,
            ids.width * pt[1] + pt[2],
        ),
{
    lemma_word_at(m, args, pt, BufferIx(ids.slots.buf), ids.slot_kind, ids.slots.at as int, 0);
    let l = lin(0, seq![(ids.width as int, dim(1)), (1, dim(2))]);
    lemma_linear_two_terms(args, pt, l, pt[1], pt[2]);
    assert(l.terms[1].0 == 1);
    lemma_mul_basics(pt[2]);
    lemma_buffer_word(m, args, pt, l, ids.block, ids.kind, ids.width * pt[1] + pt[2]);
}

/// The first page of batched request `pt[1]`, as the third and the fourth guard read it.
proof fn lemma_first_word(m: Mem, args: Args, ids: KvIds, pt: Point, coef: int)
    requires
        pt.len() == 4,
    ensures
        ids.first matches Some(_) ==> first_page_words(ids.first, ids.kind, coef, 1).len() == 1
            && first_page_words(ids.first, ids.kind, coef, 1)[0].0 == coef && word_value(
            m,
            args,
            pt,
            first_page_words(ids.first, ids.kind, coef, 1)[0].1,
        ) == first_page(m, args, ids.first, ids.kind, pt[1]),
{
    hide(word_value);
    if let Some(f) = ids.first {
        lemma_word_at(m, args, pt, BufferIx(f.buf), ids.kind, f.at as int, 1);
    }
}

/// The third guard at a point: `C * first[s] + C p + r - t - len[s] + T[s+1]`.
proof fn lemma_place_least(m: Mem, args: Args, ids: KvIds, pt: Point, x1: int, x2: int, x3: int)
    requires
        pt.len() == 4,
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1 + pt[1]) == Some(
            x1,
        ),
        buffer_word(m, args, BufferIx(ids.lens.buf), ids.kind, ids.lens.at + pt[1]) == Some(x2),
        first_page(m, args, ids.first, ids.kind, pt[1]) == Some(x3),
    ensures
        eval_affine(m, args, pt, slot_guards(ids)[2]) == Some(
            ids.cells * x3 + ids.cells * pt[2] + pt[3] - pt[0] - x2 + x1,
        ),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(sum_words);
    hide(word_value);
    let a = slot_guards(ids)[2];
    let c = ids.cells as int;
    lemma_end_words(m, args, ids, pt);
    lemma_linear_three_terms(args, pt, a.linear, pt[2], pt[3], pt[0]);
    assert(a.linear.terms[1].0 == 1);
    lemma_mul_basics(pt[3]);
    assert(a.linear.terms[2].0 == -1);
    lemma_mul_unary_negation(1, pt[0]);
    lemma_mul_unary_negation(1, x2);
    lemma_mul_basics(x1);
    lemma_mul_basics(c);
    let w = first_page_words(ids.first, ids.kind, c, 1);
    assert(a.words == w + seq![(-1int, len_word(ids)), (1int, start_word(ids, true))]);
    if ids.first is Some {
        lemma_first_word(m, args, ids, pt, c);
        assert(a.words.len() == 3 && a.words[0] == w[0] && a.words[1] == (-1int, len_word(ids))
            && a.words[2] == (1int, start_word(ids, true)));
        lemma_sum_three_words(m, args, pt, a.words, x3, x2, x1);
    } else {
        assert(a.words.len() == 2 && a.words[0] == (-1int, len_word(ids)) && a.words[1] == (
            1int,
            start_word(ids, true),
        ));
        lemma_sum_two_words(m, args, pt, a.words, x2, x1);
    }
    lemma_affine_sum(m, args, pt, a, c * pt[2] + pt[3] - pt[0], c * x3 + x1 - x2);
}

/// The fourth guard at a point, which is the negation of the third.
proof fn lemma_place_most(m: Mem, args: Args, ids: KvIds, pt: Point, x1: int, x2: int, x3: int)
    requires
        pt.len() == 4,
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1 + pt[1]) == Some(
            x1,
        ),
        buffer_word(m, args, BufferIx(ids.lens.buf), ids.kind, ids.lens.at + pt[1]) == Some(x2),
        first_page(m, args, ids.first, ids.kind, pt[1]) == Some(x3),
    ensures
        eval_affine(m, args, pt, slot_guards(ids)[3]) == Some(
            pt[0] - ids.cells * x3 - ids.cells * pt[2] - pt[3] + x2 - x1,
        ),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(sum_words);
    hide(word_value);
    let a = slot_guards(ids)[3];
    let c = ids.cells as int;
    lemma_end_words(m, args, ids, pt);
    lemma_linear_three_terms(args, pt, a.linear, pt[0], pt[2], pt[3]);
    assert(a.linear.terms[0].0 == 1);
    lemma_mul_basics(pt[0]);
    lemma_mul_unary_negation(c, pt[2]);
    assert(a.linear.terms[2].0 == -1);
    lemma_mul_unary_negation(1, pt[3]);
    lemma_mul_basics(x2);
    lemma_mul_unary_negation(1, x1);
    lemma_mul_unary_negation(c, x3);
    lemma_mul_basics(c);
    let w = first_page_words(ids.first, ids.kind, -c, 1);
    assert(a.words == seq![(1int, len_word(ids)), (-1int, start_word(ids, true))] + w);
    if ids.first is Some {
        lemma_first_word(m, args, ids, pt, -c);
        assert(a.words.len() == 3 && a.words[0] == (1int, len_word(ids)) && a.words[1] == (
            -1int,
            start_word(ids, true),
        ) && a.words[2] == w[0]);
        lemma_sum_three_words(m, args, pt, a.words, x2, x1, x3);
    } else {
        assert(a.words.len() == 2 && a.words[0] == (1int, len_word(ids)) && a.words[1] == (
            -1int,
            start_word(ids, true),
        ));
        lemma_sum_two_words(m, args, pt, a.words, x2, x1);
    }
    lemma_affine_sum(m, args, pt, a, pt[0] - c * pt[2] - pt[3], x2 - x1 - c * x3);
}

/// **The guards at a point**, from the words that they read, `x` = (`T[s]`, `T[s+1]`, `len[s]`,
/// `first[s]`). They have values, and if they hold, the point's batch token lies between the two
/// starts and its position is `C * (first[s] + p) + r`.
proof fn lemma_guards(m: Mem, args: Args, ids: KvIds, pt: Point, x: (int, int, int, int))
    requires
        pt.len() == 4,
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + pt[1]) == Some(
            x.0,
        ),
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1 + pt[1]) == Some(
            x.1,
        ),
        buffer_word(m, args, BufferIx(ids.lens.buf), ids.kind, ids.lens.at + pt[1]) == Some(x.2),
        first_page(m, args, ids.first, ids.kind, pt[1]) == Some(x.3),
    ensures
        guards_defined(m, args, pt, slot_guards(ids)),
        guards_hold(m, args, pt, slot_guards(ids)) ==> x.0 <= pt[0] < x.1 && ids.cells * x.3
            + ids.cells * pt[2] + pt[3] == x.2 - x.1 + pt[0],
{
    hide(eval_affine);
    hide(word_value);
    lemma_start_guards(m, args, ids, pt, x.0, x.1);
    lemma_place_least(m, args, ids, pt, x.1, x.2, x.3);
    lemma_place_most(m, args, ids, pt, x.1, x.2, x.3);
    let gs = slot_guards(ids);
    assert(gs.len() == 4);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    )) is Some by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
    if guards_hold(m, args, pt, gs) {
        assert(eval_affine(m, args, pt, gs[0]) is Some && eval_affine(m, args, pt, gs[1]) is Some);
        assert(eval_affine(m, args, pt, gs[2]) is Some && eval_affine(m, args, pt, gs[3]) is Some);
    }
}

/// **What the fact says at a point**, from the slot and the page that it reads: the slot is the
/// page's cell, in either direction.
proof fn lemma_last(m: Mem, args: Args, ids: KvIds, most: bool, pt: Point, slot: int, page: int)
    requires
        pt.len() == 4,
        table_word(m, args, ids.slots, ids.slot_kind, pt[0]) == Some(slot),
        buffer_word(m, args, ids.block, ids.kind, ids.width * pt[1] + pt[2]) == Some(page),
        slot == page * ids.cells + pt[3],
    ensures
        eval_affine(m, args, pt, slot_last(ids, most)) == Some(0int),
{
    hide(eval_linear);
    hide(eval_affine);
    hide(sum_words);
    hide(word_value);
    let a = slot_last(ids, most);
    let c = ids.cells as int;
    lemma_cell_words(m, args, ids, pt);
    lemma_linear_one_term(args, pt, a.linear, pt[3]);
    lemma_mul_basics(pt[3]);
    lemma_mul_unary_negation(1, pt[3]);
    lemma_mul_basics(slot);
    lemma_mul_unary_negation(1, slot);
    lemma_mul_is_commutative(c, page);
    lemma_mul_unary_negation(c, page);
    if most {
        lemma_sum_two_words(m, args, pt, a.words, page, slot);
        assert(a.linear.terms[0].0 == 1 && a.words[1].0 == -1);
        assert(a.words[0].0 == c);
        lemma_affine_sum(m, args, pt, a, pt[3], c * page - slot);
    } else {
        lemma_sum_two_words(m, args, pt, a.words, slot, page);
        assert(a.linear.terms[0].0 == -1 && a.words[0].0 == 1);
        assert(a.words[1].0 == -c);
        lemma_affine_sum(m, args, pt, a, -pt[3], slot - c * page);
    }
}

/// A point of the box: a batched request, an entry of its table row, and a cell of a page.
proof fn lemma_box(args: Args, ids: KvIds, pt: Point)
    requires
        args.ints.contains_key(ParamId(ids.token_count_param.0 as nat)) && args.ints.contains_key(
            ParamId(ids.reqs.0 as nat),
        ),
        in_box(args, pt, 4, slot_bounds(ids)),
    ensures
        pt.len() == 4,
        0 <= pt[1] < args.ints[ParamId(ids.reqs.0 as nat)],
        0 <= pt[2] && 0 <= pt[3] < ids.cells,
{
    let bs = slot_bounds(ids);
    lemma_linear_one_term(args, pt, bs[1], args.ints[ParamId(ids.reqs.0 as nat)]);
    assert(bs[1].terms[0].0 == 1);
    lemma_mul_basics(args.ints[ParamId(ids.reqs.0 as nat)]);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, pt, bs[3]) == Some(ids.cells as int));
    assert(eval_linear(args, pt, bs[2]) == Some(ids.width as int));
    assert(eval_linear(args, pt, bs[1]) is Some);
}

/// **The cell of a batch token**, for `at` = (`s`, `i`, `p`, `r`): step `i` of batched request `s`,
/// at position `C * (first + p) + r`, writes cell `r` of the page that the table has at entry `p`
/// of that request, which is its page `first + p`.
proof fn lemma_cell(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    at: (int, int, int, int),
) -> (page: int)
    requires
        slot_given(m, args, ids, of, words),
        0 <= at.0 < of.1.requests@.len(),
        0 <= at.1 < of.1.requests@[at.0].count,
        0 <= at.2 && 0 <= at.3 < ids.cells,
        ids.cells * of.0.first_of(at.0) + ids.cells * at.2 + at.3 == of.1.requests@[at.0].old
            + at.1,
    ensures
        table_word(m, args, ids.slots, ids.slot_kind, tokens_before(of.1, at.0) + at.1) == Some(
            page * ids.cells + at.3,
        ),
        buffer_word(m, args, ids.block, ids.kind, ids.width * at.0 + at.2) == Some(page),
{
    reveal(slot_given);
    let (u, batch, t) = of;
    let (s, i, p, r) = at;
    let c = ids.cells as int;
    let b = batch.requests@[s];
    let w = ids.width * s + p;
    // The page's number in the request, which also counts the pages that have left.
    let q = u.first_of(s) + p;
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_mul_is_distributive_add(c, u.first_of(s), p);
    lemma_mul_is_commutative(c, q);
    lemma_fundamental_div_mod_converse(b.old + i, c, q, r);
    lemma_step_slot(m, args, u, batch, t, (s, i));
    assert(request_fits(u, s, b, t));
    reveal(request_fits);
    let n = u.units@[s].len() as int;
    assert(p < n) by {
        if n <= p {
            lemma_mul_inequality(u.first_of(s) + n, q, c);
            lemma_mul_is_commutative(c, u.first_of(s) + n);
        }
    }
    reveal(pages_in_table_below);
    assert(page_at(words, ids.width as int, u.units, s, p));
    assert(u.page_at(s, q) == u.units@[s][p]);
    reveal(buffer_holds_words);
    assert(buffer_word(m, args, ids.block, WordKindData::I32, w) == Some(words[w] as int));
    words[w] as int
}

/// The words that the guards read of batched request `s`: the token index of its first batch token,
/// that of the next request, its length after the record, and the first page that it lists.
pub(super) proof fn lemma_request_words(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    s: int,
)
    requires
        slot_given(m, args, ids, of, words),
        0 <= s < of.1.requests@.len(),
    ensures
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + s) == Some(
            tokens_before(of.1, s),
        ),
        buffer_word(m, args, BufferIx(ids.starts.buf), ids.kind, ids.starts.at + 1 + s) == Some(
            tokens_before(of.1, s + 1),
        ),
        buffer_word(m, args, BufferIx(ids.lens.buf), ids.kind, ids.lens.at + s) == Some(
            of.1.requests@[s].old + of.1.requests@[s].count,
        ),
        tokens_before(of.1, s + 1) == tokens_before(of.1, s) + of.1.requests@[s].count,
        first_page(m, args, ids.first, ids.kind, s) == Some(of.0.first_of(s)),
{
    hide(word_value);
    let (u, batch, t) = of;
    reveal(slot_given);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    reveal(starts_say);
    batch.lemma_batch();
    lemma_cells_at(m, args, t);
    lemma_next_tokens(batch, s);
    assert(table_word(m, args, t.starts, t.kind, s) == Some(tokens_before(batch, s)));
    assert(table_word(m, args, t.starts, t.kind, s + 1) == Some(tokens_before(batch, s + 1)));
    assert(table_word(m, args, t.lens, t.kind, s) == Some(
        batch.requests@[s].old + batch.requests@[s].count,
    ));
}

/// The words at one point of the box: the batched request's starts and length, the slot of the
/// batch token, and its page.
proof fn lemma_point(
    m: Mem,
    args: Args,
    at: (KvIds, bool),
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    pt: Point,
)
    requires
        slot_given(m, args, at.0, of, words),
        in_box(args, pt, 4, slot_bounds(at.0)),
    ensures
        guards_defined(m, args, pt, slot_guards(at.0)),
        guards_hold(m, args, pt, slot_guards(at.0)) ==> eval_affine(
            m,
            args,
            pt,
            slot_last(at.0, at.1),
        ) == Some(0int),
{
    // Hidden to keep the proof cheap.
    hide(eval_linear);
    hide(eval_affine);
    hide(sum_words);
    hide(word_value);
    let (ids, most) = at;
    let (u, batch, t) = of;
    let c = ids.cells as int;
    let s = pt[1];
    reveal(slot_given);
    lemma_box(args, ids, pt);
    let r = batch.requests@[s];
    let x = (tokens_before(batch, s), tokens_before(batch, s + 1), r.old + r.count, u.first_of(s));
    lemma_request_words(m, args, ids, of, words, s);
    lemma_guards(m, args, ids, pt, (x.0, x.1, x.2 as int, x.3));
    if guards_hold(m, args, pt, slot_guards(ids)) {
        let page = lemma_cell(m, args, ids, of, words, (s, pt[0] - x.0, pt[2], pt[3]));
        lemma_last(m, args, ids, most, pt, page * c + pt[3], page);
    }
}

/// What the slot facts rest on, in memory `m` under `args`: the tables of the GPU's block are the
/// batch's (`cells_say`), at the places that the fact names; the page table's buffer holds
/// `words`, which have each batched request's pages; and the parameter for the number of batched
/// requests is the batch's.
#[verifier::opaque]
pub open spec fn slot_given(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
) -> bool {
    let (u, batch, t) = of;
    let (live, reqs) = (ParamId(ids.token_count_param.0 as nat), ParamId(ids.reqs.0 as nat));
    &&& cells_say(cells_at(m, args, t), u, batch, t)
    &&& t.starts == ids.starts && t.lens == ids.lens && t.slots == ids.slots
    &&& t.kind == ids.kind && t.slot_kind == ids.slot_kind && t.cells == ids.cells
        && ids.kind is I32
    // The fact counts from the first page that the store's batched requests list, by the store's
    // own table of first pages. A store that keeps all pages has no such table.
    &&& ids.first == match t.window {
        Some(w) => Some(w.first),
        None => None::<TableAt>,
    }
    &&& buffer_holds_words(m, args, ids.block, words) && pages_there(
        words,
        ids.width as int,
        u.units,
    )
    &&& args.ints.contains_key(live) && args.ints.contains_key(reqs) && args.ints[reqs]
        == batch.requests@.len()
}

/// **The two slot facts of the cache write hold if the record's cells were checked and the GPU
/// holds the page table's words.** `slot_given` comes from three places: the record check gives the
/// cells (`block_checked`, read in the GPU's copy by `lemma_cells_copied`) and the counts, the
/// step's own check gives the pages (`table_checked`), and the session gives that the table's words
/// are on the GPU when the upload ends.
pub proof fn lemma_slot_fact_in(
    m: Mem,
    args: Args,
    at: (KvIds, bool),
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    fact: AssertData,
)
    requires
        fact.den() == slot_fact(at.0, at.1),
        slot_given(m, args, at.0, of, words),
    ensures
        fact_in(m, args, fact),
{
    reveal(fact_in);
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, fact.den(), env) by {
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, 4, slot_bounds(at.0)) implies guards_defined(
            m,
            args,
            pt,
            slot_guards(at.0),
        ) && (guards_hold(m, args, pt, slot_guards(at.0)) ==> eval_affine(
            m,
            args,
            pt,
            slot_last(at.0, at.1),
        ) == Some(0int)) by {
            lemma_point(m, args, at, of, words, pt);
        }
    }
}

/// **Each of the cache write's facts loads a word of the page table** that its ids name.
pub proof fn lemma_table_fact_loads(ids: KvIds, f: MemAssert)
    requires
        f == super::kv_fact(ids) || f == slot_fact(ids, false) || f == slot_fact(ids, true),
    ensures
        !(f is Stores) && coral_spec::execution::plan_verifier::fact_loads(
            f,
            BufferId(ids.block.0 as nat),
        ),
{
    let b = BufferId(ids.block.0 as nat);
    if f == super::kv_fact(ids) {
        assert(f->right.value.words[0].1.buffer == b);
    } else {
        let v = slot_last(ids, f == slot_fact(ids, true));
        if f == slot_fact(ids, true) {
            assert(v.words[0].1.buffer == b);
        } else {
            assert(slot_last(ids, false).words[1].1.buffer == b);
        }
    }
}

} // verus!
