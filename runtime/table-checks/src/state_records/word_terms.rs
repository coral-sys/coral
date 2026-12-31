//! **What a guard's or a token's terms read**: the words of a request's tables, as terms of a fact,
//! and that the guards of a step hold by them.
use super::*;

verus! {

// ---------------------------------------------------------------- The tables, read by a fact
/// The word that a fact reads for a batched request is the table's. The words of two neighbours
/// stand `step` words apart.
proof fn lemma_step_word_read(
    m: Mem,
    args: Args,
    t: TableAt,
    kind: WordKindData,
    step: int,
    next: int,
    b: int,
)
    ensures
        word_value(m, args, row_at(b), step_word(t, kind, step, next)) == table_word(
            m,
            args,
            t,
            kind,
            b * step + next,
        ),
{
    let l = step_word(t, kind, step, next).index;
    vstd::arithmetic::mul::lemma_mul_is_commutative(b, step);
    assert(eval_linear(args, row_at(b), l) == Some(t.at + (b * step + next))) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        assert(l.terms.len() == 1 && l.terms[0] == (step, Var::Dim(DimId(0))));
    }
    lemma_buffer_word(m, args, row_at(b), l, BufferIx(t.buf), kind, t.at + (b * step + next));
}

/// The same for a table with one word for each batched request.
proof fn lemma_request_word_read(
    m: Mem,
    args: Args,
    t: TableAt,
    kind: WordKindData,
    next: int,
    b: int,
)
    ensures
        word_value(m, args, row_at(b), row_word(t, kind, next)) == table_word(
            m,
            args,
            t,
            kind,
            b + next,
        ),
{
    vstd::arithmetic::mul::lemma_mul_basics(b);
    lemma_step_word_read(m, args, t, kind, 1, next, b);
}

/// The values of the two terms of a key: a number, and the batched request's own index.
pub(super) proof fn lemma_key_terms(m: Mem, args: Args, b: int, c: int)
    ensures
        eval_affine(m, args, row_at(b), plain(c)) == Some(c),
        eval_affine(m, args, row_at(b), row_term()) == Some(b),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let (pt, l) = (row_at(b), row_term().linear);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
    assert(var_val(args, pt, l.terms[0].1) == Some(b));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(b));
    assert(eval_linear(args, pt, l) == Some(b));
}

/// The value of a term: the batched request's index and a number.
proof fn lemma_place_plus(m: Mem, args: Args, b: int, j: int)
    ensures
        eval_affine(
            m,
            args,
            row_at(b),
            Affine { linear: Linear { constant: j, ..row_term().linear }, words: seq![] },
        ) == Some(b + j),
{
    let l = Linear { constant: j, ..row_term().linear };
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
}

/// The value of a term: a number and the difference of two words.
proof fn lemma_two_words_term(m: Mem, args: Args, b: int, c: int, w: (Word, Word), x: (int, int))
    requires
        word_value(m, args, row_at(b), w.0) == Some(x.0) && word_value(m, args, row_at(b), w.1)
            == Some(x.1),
    ensures
        eval_affine(
            m,
            args,
            row_at(b),
            Affine { linear: number(c), words: seq![(1int, w.0), (-1int, w.1)] },
        ) == Some(c + x.0 - x.1),
{
    let ws = seq![(1int, w.0), (-1int, w.1)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 3);
    assert(ws.len() == 2 && ws[0] == (1int, w.0) && ws[1] == (-1int, w.1));
}

/// The value of a term: a number and three words, each with its factor.
proof fn lemma_three_words_term(
    m: Mem,
    args: Args,
    b: int,
    c: int,
    by: (int, int, int),
    w: (Word, Word, Word),
    x: (int, int, int),
)
    requires
        word_value(m, args, row_at(b), w.0) == Some(x.0) && word_value(m, args, row_at(b), w.1)
            == Some(x.1) && word_value(m, args, row_at(b), w.2) == Some(x.2),
    ensures
        eval_affine(
            m,
            args,
            row_at(b),
            Affine { linear: number(c), words: seq![(by.0, w.0), (by.1, w.1), (by.2, w.2)] },
        ) == Some(c + by.0 * x.0 + by.1 * x.1 + by.2 * x.2),
{
    let ws = seq![(by.0, w.0), (by.1, w.1), (by.2, w.2)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 4);
    assert(ws.len() == 3 && ws[0] == (by.0, w.0) && ws[1] == (by.1, w.1) && ws[2] == (by.2, w.2));
}

/// The value of a term: a number and one word, `by` times.
proof fn lemma_one_word_term(m: Mem, args: Args, b: int, c: int, by: int, w: Word, x: int)
    requires
        word_value(m, args, row_at(b), w) == Some(x),
    ensures
        eval_affine(m, args, row_at(b), Affine { linear: number(c), words: seq![(by, w)] }) == Some(
            c + by * x,
        ),
{
    let ws = seq![(by, w)];
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    assert(ws.len() == 1 && ws[0] == (by, w));
}

/// If each batched request runs one step, the first token index of batched request `b` is `b`.
pub proof fn lemma_single_starts(batch: Seq<BatchedRequest>, b: int)
    requires
        0 <= b <= batch.len(),
        forall|i: int| 0 <= i < batch.len() ==> (#[trigger] batch[i]).count == 1,
    ensures
        first_token_index(batch, b) == b,
    decreases b,
{
    if b > 0 {
        lemma_single_starts(batch, b - 1);
    }
}

/// The two terms have the first and the last token index of the batched request, as the starts in
/// the memory say them.
pub(super) proof fn lemma_token_terms(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        starts_there(m, args, starts, requests, batch),
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), first_token(starts)) == Some(first_token_index(batch, b)),
        eval_affine(m, args, row_at(b), last_token(starts)) == Some(
            first_token_index(batch, b + 1) - 1,
        ),
{
    reveal(starts_there);
    match starts {
        Some(s) => {
            lemma_request_word_read(m, args, s.0, s.1, 0, b);
            lemma_request_word_read(m, args, s.0, s.1, 1, b);
            assert(table_word(m, args, s.0, s.1, b) == Some(first_token_index(batch, b))
                && table_word(m, args, s.0, s.1, b + 1) == Some(first_token_index(batch, b + 1)));
            lemma_one_word_term(
                m,
                args,
                b,
                0,
                1,
                row_word(s.0, s.1, 0),
                first_token_index(batch, b),
            );
            lemma_one_word_term(
                m,
                args,
                b,
                -1,
                1,
                row_word(s.0, s.1, 1),
                first_token_index(batch, b + 1),
            );
        },
        None => {
            lemma_key_terms(m, args, b, 0);
            lemma_single_starts(batch, b);
            lemma_single_starts(batch, b + 1);
        },
    }
}

/// The token index of step `j` of the batched request, and the number that says whether it runs
/// such a step, from the same starts.
proof fn lemma_step_terms(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        starts_there(m, args, starts, requests, batch),
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), step_token(starts, j)) == Some(
            first_token_index(batch, b) + j,
        ),
        eval_affine(m, args, row_at(b), runs_step(starts, j)) matches Some(g) && (g >= 0 <==> j
            < batch[b].count),
{
    if starts is Some {
        lemma_step_by_table(m, args, starts, requests, batch, b, j);
    } else {
        lemma_step_alone(m, args, starts, requests, batch, b, j);
    }
}

/// The words of a table that has the starts: where batched request `b` begins, and where the next
/// one does.
proof fn lemma_start_words(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        starts_there(m, args, starts, requests, batch) && starts is Some,
        0 <= b < batch.len(),
    ensures
        word_value(m, args, row_at(b), row_word((starts->0).0, (starts->0).1, 0)) == Some(
            first_token_index(batch, b),
        ),
        word_value(m, args, row_at(b), row_word((starts->0).0, (starts->0).1, 1)) == Some(
            first_token_index(batch, b + 1),
        ),
{
    let s = starts->0;
    assert(table_word(m, args, s.0, s.1, b) == Some(first_token_index(batch, b)) && table_word(
        m,
        args,
        s.0,
        s.1,
        b + 1,
    ) == Some(first_token_index(batch, b + 1))) by {
        reveal(starts_there);
    }
    lemma_request_word_read(m, args, s.0, s.1, 0, b);
    lemma_request_word_read(m, args, s.0, s.1, 1, b);
}

/// Where a table says the starts: the token index of step `j` of a batched request.
proof fn lemma_token_by_table(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        starts_there(m, args, starts, requests, batch) && starts is Some,
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), step_token(starts, j)) == Some(
            first_token_index(batch, b) + j,
        ),
{
    let s = starts->0;
    let (next, own) = (row_word(s.0, s.1, 1), row_word(s.0, s.1, 0));
    lemma_start_words(m, args, starts, requests, batch, b);
    assert(first_token_index(batch, b + 1) == first_token_index(batch, b) + batch[b].count);
    lemma_one_word_term(m, args, b, j, 1, own, first_token_index(batch, b));
}

/// Where a table says the starts: the number that says whether a batched request has step `j`.
proof fn lemma_guard_by_table(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        starts_there(m, args, starts, requests, batch) && starts is Some,
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), runs_step(starts, j)) matches Some(g) && (g >= 0 <==> j
            < batch[b].count),
{
    let s = starts->0;
    let (next, own) = (row_word(s.0, s.1, 1), row_word(s.0, s.1, 0));
    lemma_start_words(m, args, starts, requests, batch, b);
    assert(first_token_index(batch, b + 1) == first_token_index(batch, b) + batch[b].count);
    lemma_two_words_term(
        m,
        args,
        b,
        -j - 1,
        (next, own),
        (first_token_index(batch, b + 1), first_token_index(batch, b)),
    );
}

/// `lemma_step_terms` for a plan whose table says the starts.
proof fn lemma_step_by_table(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        starts_there(m, args, starts, requests, batch) && starts is Some,
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), step_token(starts, j)) == Some(
            first_token_index(batch, b) + j,
        ),
        eval_affine(m, args, row_at(b), runs_step(starts, j)) matches Some(g) && (g >= 0 <==> j
            < batch[b].count),
{
    lemma_token_by_table(m, args, starts, requests, batch, b, j);
    lemma_guard_by_table(m, args, starts, requests, batch, b, j);
}

/// `lemma_step_terms` for a plan whose batched requests each run one step.
proof fn lemma_step_alone(
    m: Mem,
    args: Args,
    starts: RowStarts,
    requests: u32,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        starts_there(m, args, starts, requests, batch) && starts is None,
        0 <= b < batch.len(),
    ensures
        eval_affine(m, args, row_at(b), step_token(starts, j)) == Some(
            first_token_index(batch, b) + j,
        ),
        eval_affine(m, args, row_at(b), runs_step(starts, j)) matches Some(g) && (g >= 0 <==> j
            < batch[b].count),
{
    assert(batch[b].count == 1) by {
        reveal(starts_there);
    }
    lemma_key_terms(m, args, b, -j);
    lemma_place_plus(m, args, b, j);
    assert(first_token_index(batch, b) == b) by {
        reveal(starts_there);
        lemma_single_starts(batch, b);
    }
}

/// The token index just before the mid-prompt state, and the number that says whether the batched
/// request leaves such a state.
proof fn lemma_cut_terms(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        ends_known(t, m, args, words, batch, b) && t.cut is Some,
    ensures
        eval_affine(m, args, row_at(b), last_token(sent_cut(t))) == Some(
            first_token_index(batch, b) + batch[b].way->0 - 1,
        ),
        eval_affine(
            m,
            args,
            row_at(b),
            mid_prompt_state_guard(sent_cut(t), sent_starts(t)),
        ) matches Some(g) && (g >= 0 <==> 0 < batch[b].way->0),
{
    let (c, s, w) = (sent_cut(t)->0, sent_starts(t)->0, batch[b].way->0);
    let (next, own) = (row_word(c.0, c.1, 1), row_word(s.0, s.1, 0));
    assert(batch.len() <= t.rows && table_word(m, args, s.0, s.1, b) == Some(
        first_token_index(batch, b),
    )) by {
        reveal(starts_there);
    }
    lemma_cut_word(m, args, store_copy(t).at, words, batch, b);
    lemma_request_word_read(m, args, c.0, c.1, 1, b);
    lemma_request_word_read(m, args, s.0, s.1, 0, b);
    lemma_one_word_term(m, args, b, -1, 1, next, first_token_index(batch, b) + w);
    lemma_two_words_term(
        m,
        args,
        b,
        -1,
        (next, own),
        (first_token_index(batch, b) + w, first_token_index(batch, b)),
    );
}

/// The word that names the unit of state `j` of a batched request is the store's word.
pub(super) proof fn lemma_to_word(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    b: int,
    j: int,
)
    requires
        words_there(m, args, store_copy(t).at, words) && 0 <= b < words.reads.len() && 0 <= j
            < t.keeps,
    ensures
        0 <= b * t.keeps + j < words.writes.len(),
        word_value(m, args, row_at(b), state_after_word(t, j)) == Some(
            words.writes[b * t.keeps + j] as int,
        ),
{
    let x = store_copy(t).at;
    lemma_unit_words(m, args, x, words, b, j);
    if t.cut is Some {
        lemma_request_word_read(m, args, x.to, x.kind, j * t.rows, b);
    } else {
        lemma_step_word_read(m, args, x.to, x.kind, t.keeps as int, j, b);
    }
}

/// The words of the GPU's copy that say where batched request `b` and the next one start.
proof fn lemma_ends_there(t: StateWords, m: Mem, args: Args, batch: Seq<BatchedRequest>, b: int)
    requires
        starts_there(m, args, sent_starts(t), t.rows, batch) && 0 <= b < batch.len()
            && t.starts is Some,
    ensures
        ({
            let s = sent_starts(t)->Some_0;
            word_value(m, args, row_at(b), row_word(s.0, s.1, 0)) == Some(
                first_token_index(batch, b),
            ) && word_value(m, args, row_at(b), row_word(s.0, s.1, 1)) == Some(
                first_token_index(batch, b) + batch[b].count,
            )
        }),
{
    let s = sent_starts(t)->Some_0;
    assert(first_token_index(batch, b + 1) == first_token_index(batch, b) + batch[b].count);
    assert(table_word(m, args, s.0, s.1, b) == Some(first_token_index(batch, b)) && table_word(
        m,
        args,
        s.0,
        s.1,
        b + 1,
    ) == Some(first_token_index(batch, b + 1))) by {
        reveal(starts_there);
    }
    lemma_request_word_read(m, args, s.0, s.1, 0, b);
    lemma_request_word_read(m, args, s.0, s.1, 1, b);
}

/// A plan that takes pieces of prompts has a guard that says whether the batched request is a short
/// one.
proof fn lemma_few_say(t: StateWords, m: Mem, args: Args, batch: Seq<BatchedRequest>, b: int)
    requires
        starts_there(m, args, sent_starts(t), t.rows, batch) && has_there(t, m, args, batch, b),
        0 <= b < batch.len() && t.keeps > 1 && t.starts is Some && 0 < batch[b].count
            <= batch[b].chain.len(),
    ensures
        eval_affine(m, args, row_at(b), runs_few(t)) matches Some(g) && (g >= 0 <==> !is_piece(
            batch,
            t.keeps as int,
            b,
        )),
{
    let (n, k, at) = (batch[b].count as int, t.keeps as int, first_token_index(batch, b));
    let has = if batch[b].before() is Some {
        1int
    } else {
        0int
    };
    lemma_ends_there(t, m, args, batch, b);
    let s = sent_starts(t)->Some_0;
    let (next, own) = (row_word(s.0, s.1, 1), row_word(s.0, s.1, 0));
    lemma_three_words_term(
        m,
        args,
        b,
        0,
        (1, k, -1),
        (own, copied_has_word(t), next),
        (at, has, at + n),
    );
    // The terms are exactly the plan's, and so are their numbers.
    assert(runs_few(t) == Affine {
        linear: number(0),
        words: seq![(1int, own), (k, copied_has_word(t)), (-1int, next)],
    });
    vstd::arithmetic::mul::lemma_mul_basics(k);
    assert(k * has == if has == 1 {
        k
    } else {
        0
    });
}

/// A plan that takes pieces of prompts has a guard that says whether the batched request leaves a
/// state in the last place.
proof fn lemma_many_say(t: StateWords, m: Mem, args: Args, batch: Seq<BatchedRequest>, b: int)
    requires
        starts_there(m, args, sent_starts(t), t.rows, batch) && has_there(t, m, args, batch, b),
        0 <= b < batch.len() && t.keeps > 1 && t.starts is Some && 0 < batch[b].count
            <= batch[b].chain.len(),
    ensures
        eval_affine(m, args, row_at(b), runs_many(t)) matches Some(g) && (g >= 0 <==> is_piece(
            batch,
            t.keeps as int,
            b,
        ) || batch[b].count == t.keeps),
{
    let (n, less, at) = (batch[b].count as int, 1 - t.keeps, first_token_index(batch, b));
    let has = if batch[b].before() is Some {
        1int
    } else {
        0int
    };
    lemma_ends_there(t, m, args, batch, b);
    let s = sent_starts(t)->Some_0;
    let (next, own) = (row_word(s.0, s.1, 1), row_word(s.0, s.1, 0));
    lemma_three_words_term(
        m,
        args,
        b,
        -1,
        (1, -1, less),
        (next, own, copied_has_word(t)),
        (at + n, at, has),
    );
    assert(runs_many(t) == Affine {
        linear: number(-1),
        words: seq![(1int, next), (-1int, own), (less, copied_has_word(t))],
    });
    vstd::arithmetic::mul::lemma_mul_basics(less);
    assert(less * has == if has == 1 {
        less
    } else {
        0
    });
}

/// The store's word in the copy says whether a state comes before batched request `b`.
proof fn lemma_has_there(
    x: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        words_there(m, args, store_copy(x).at, words) && 0 <= b < words.reads.len()
            && words.reads[b].has == (batch[b].before() is Some),
    ensures
        has_there(x, m, args, batch, b),
{
    lemma_state_words(m, args, store_copy(x).at, words, b);
    lemma_request_word_read(m, args, x.copy.2, x.has_kind, 0, b);
}

/// `lemma_left_guards` for a plan with a table of cuts, which says where the mid-prompt states
/// stand.
proof fn lemma_left_guards_cut(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        ends_known(t, m, args, words, batch, b) && 0 <= j < t.keeps && t.cut is Some,
    ensures
        guards_defined(m, args, row_at(b), left_guards(t, j)),
        guards_hold(m, args, row_at(b), left_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
        guards_hold(m, args, row_at(b), write_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
{
    hide(eval_affine);
    lemma_step_terms(m, args, sent_starts(t), t.rows, batch, b, j);
    let gs = left_guards(t, j);
    lemma_cut_terms(t, m, args, words, batch, b);
    if j == 0 {
        let (unit, guard_list) = (words.writes[b * t.keeps] as int, write_guards(t, j));
        lemma_to_word(t, m, args, words, b, j);
        lemma_one_word_term(m, args, b, -1, 1, state_after_word(t, 0), unit);
        assert((unit > 0) == leaves_step(batch, t.keeps as int, b, 0)) by {
            assert(word_said(words, batch, t.keeps as int, b, 0));
        }
        assert(gs.len() == 2 && gs[0] == names_unit(t) && gs[1] == mid_prompt_state_guard(
            sent_cut(t),
            sent_starts(t),
        ));
        assert(eval_affine(m, args, row_at(b), gs[0]) == Some(unit - 1) && eval_affine(
            m,
            args,
            row_at(b),
            gs[1],
        ) is Some);
        assert(guard_list.len() == 1 && guard_list[0] == names_unit(t));
    }
}

/// `lemma_left_guards` for a plan that takes pieces of prompts.
proof fn lemma_left_guards_pieces(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        ends_known(t, m, args, words, batch, b) && 0 <= j < t.keeps && t.cut is None && t.pieces,
    ensures
        guards_defined(m, args, row_at(b), left_guards(t, j)),
        guards_hold(m, args, row_at(b), left_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
        guards_hold(m, args, row_at(b), write_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
{
    hide(eval_affine);
    lemma_step_terms(m, args, sent_starts(t), t.rows, batch, b, j);
    let gs = left_guards(t, j);
    lemma_has_there(t, m, args, words, batch, b);
    lemma_few_say(t, m, args, batch, b);
    lemma_many_say(t, m, args, batch, b);
    if j == t.keeps - 1 {
        assert(gs.len() == 1 && gs[0] == runs_many(t));
        assert(eval_affine(m, args, row_at(b), gs[0]) is Some);
    } else {
        assert(gs.len() == 2 && gs[0] == runs_step(sent_starts(t), j) && gs[1] == runs_few(t));
        assert(eval_affine(m, args, row_at(b), gs[0]) is Some && eval_affine(
            m,
            args,
            row_at(b),
            gs[1],
        ) is Some);
    }
}

/// `lemma_left_guards` for a plan with neither mid-prompt states nor pieces of prompts.
proof fn lemma_left_guards_steps(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        ends_known(t, m, args, words, batch, b) && 0 <= j < t.keeps && t.cut is None && !t.pieces,
    ensures
        guards_defined(m, args, row_at(b), left_guards(t, j)),
        guards_hold(m, args, row_at(b), left_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
        guards_hold(m, args, row_at(b), write_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
{
    hide(eval_affine);
    lemma_step_terms(m, args, sent_starts(t), t.rows, batch, b, j);
    let gs = left_guards(t, j);
    if t.keeps != 1 {
        assert(gs.len() == 1 && gs[0] == runs_step(sent_starts(t), j));
        assert(eval_affine(m, args, row_at(b), gs[0]) is Some);
    }
}

/// The guards of exit fact `j` hold exactly for the batched requests that leave a state `j`. So do
/// the guards of the kernels' writes.
pub(super) proof fn lemma_left_guards(
    t: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        ends_known(t, m, args, words, batch, b) && 0 <= j < t.keeps,
    ensures
        guards_defined(m, args, row_at(b), left_guards(t, j)),
        guards_hold(m, args, row_at(b), left_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
        guards_hold(m, args, row_at(b), write_guards(t, j)) == leaves_step(
            batch,
            t.keeps as int,
            b,
            j,
        ),
{
    hide(ends_known);
    hide(left_guards);
    hide(write_guards);
    hide(leaves_step);
    if t.cut is Some {
        lemma_left_guards_cut(t, m, args, words, batch, b, j);
    } else if t.pieces {
        lemma_left_guards_pieces(t, m, args, words, batch, b, j);
    } else {
        lemma_left_guards_steps(t, m, args, words, batch, b, j);
    }
}

/// The guards of an entry fact one by one: `has - 1`, and in some plans also `from` and the
/// distance from it to the last unit.
proof fn lemma_guard_values(
    x: StateWords,
    m: Mem,
    args: Args,
    b: int,
    gs: Seq<Affine>,
    has: int,
    from: int,
)
    requires
        gs == seq![has_guard(x)] || gs == seq![has_guard(x)] + unit_guards(x),
        word_value(m, args, row_at(b), row_word(x.has, x.has_kind, 0)) == Some(has) && word_value(
            m,
            args,
            row_at(b),
            state_before_word(x),
        ) == Some(from),
    ensures
        gs.len() == 1 || gs.len() == 3,
        eval_affine(m, args, row_at(b), gs[0]) == Some(has - 1),
        gs.len() == 3 ==> eval_affine(m, args, row_at(b), gs[1]) == Some(from) && eval_affine(
            m,
            args,
            row_at(b),
            gs[2],
        ) == Some(x.last - from),
{
    hide(eval_affine);
    lemma_one_word_term(m, args, b, -1, 1, row_word(x.has, x.has_kind, 0), has);
    lemma_one_word_term(m, args, b, 0, 1, state_before_word(x), from);
    lemma_one_word_term(m, args, b, x.last as int, -1, state_before_word(x), from);
    assert(gs[0] == has_guard(x));
    assert(gs.len() == 1 || (gs.len() == 3 && gs[1] == unit_guards(x)[0] && gs[2] == unit_guards(
        x,
    )[1]));
}

/// The guards of an entry fact hold exactly if the word `has` of the batched request is 1 or more.
pub(super) proof fn lemma_guards_say(
    x: StateWords,
    m: Mem,
    args: Args,
    b: int,
    gs: Seq<Affine>,
    has: int,
    from: int,
)
    requires
        gs == seq![has_guard(x)] || gs == seq![has_guard(x)] + unit_guards(x),
        word_value(m, args, row_at(b), row_word(x.has, x.has_kind, 0)) == Some(has) && word_value(
            m,
            args,
            row_at(b),
            state_before_word(x),
        ) == Some(from),
        0 <= from <= x.last,
    ensures
        guards_defined(m, args, row_at(b), gs) && guards_hold(m, args, row_at(b), gs) == (has >= 1),
{
    lemma_guard_values(x, m, args, b, gs, has, from);
    let q = row_at(b);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m,
        args,
        q,
        gs[k],
    ) matches Some(g) && (g >= 0 <==> k != 0 || has >= 1)) by {
        assert(k == 0 || k == 1 || k == 2);
    }
    assert(eval_affine(m, args, q, gs[0]) is Some);
}

/// The two words of batched request `b` that an entry fact reads are the store's.
pub(super) proof fn lemma_before_words(
    x: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    b: int,
)
    requires
        words_there(m, args, store_tables(x).inbox, words) && 0 <= b < words.reads.len(),
    ensures
        word_value(m, args, row_at(b), row_word(x.has, x.has_kind, 0)) == Some(
            if words.reads[b].has {
                1int
            } else {
                0int
            },
        ),
        word_value(m, args, row_at(b), state_before_word(x)) == Some(words.reads[b].from as int),
{
    let t = store_tables(x);
    lemma_state_words(m, args, t.inbox, words, b);
    lemma_request_word_read(m, args, x.from, x.kind, 0, b);
    lemma_request_word_read(m, args, x.has, x.has_kind, 0, b);
}

/// The index in the name of state `j` of a batched request is some number. If the batched request
/// leaves such a state, it is the token index of the step before that state.
pub(super) proof fn lemma_left_name(
    x: StateWords,
    m: Mem,
    args: Args,
    words: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
    j: int,
)
    requires
        ends_known(x, m, args, words, batch, b) && 0 <= j < x.keeps,
    ensures
        eval_affine(m, args, row_at(b), left_token(x, j)) is Some,
        leaves_step(batch, x.keeps as int, b, j) ==> eval_affine(
            m,
            args,
            row_at(b),
            left_token(x, j),
        ) == Some(first_token_index(batch, b) + left_nth(batch, x.keeps as int, b, j)),
{
    hide(eval_affine);
    lemma_token_terms(m, args, sent_starts(x), x.rows, batch, b);
    lemma_step_terms(m, args, sent_starts(x), x.rows, batch, b, j);
    assert(first_token_index(batch, b + 1) == first_token_index(batch, b) + batch[b].count);
    if x.cut is Some {
        lemma_cut_terms(x, m, args, words, batch, b);
    }
}

} // verus!
