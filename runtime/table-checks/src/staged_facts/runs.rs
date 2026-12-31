//! **A fact over one run of words, checked a word at a time.** Almost all of an upload's integer
//! facts have rank 1 and at most one guard: for each row `x` below a bound given by the parameters,
//! they speak of a constant plus multiples of `x` and of words at index `base + x` of staged tables
//! (a row count is in range, a slot word is below the page count, a padded row holds -1, slots are
//! distinct). [`check_run_fact`] checks such a fact by finding each word's table once and loading
//! one word for each row, instead of evaluating each index and searching the tables at every row.
//! The check of an upload's facts tries it first. `false` says nothing about the fact: it is then
//! evaluated point by point, and a false fact is refused there, with its point.
use super::eval::{decode_word_bytes, decode_four_bytes, table_of};
use super::{mark, StagedTable};
use coral_plan_analysis::args::mul_add;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::eval::{lemma_linear_ints, lemma_word_value, lemma_words},
    super::{fact_in, params_are, staged_in},
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::{affines_den, linears_den},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        decode_word, Mem, eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box,
        sum_strides, sum_terms, sum_words, var_val, word_value, word_width, Affine, DimId, Linear,
        Names, Point, Var,
    },
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative, lemma_mul_unary_negation,
    },
};
use coral_plan_ir::data::kind_width;

verus! {

/// The most points over which a run is checked. A longer fact is evaluated point by point.
pub const RUN_POINTS: i64 = 0x1000_0000;

/// The largest word index at which a run may start.
const RUN_INDEX: i64 = 0x0100_0000_0000_0000;

/// Linear `l` is `c + a * x` at every point `[x]`.
#[verifier::opaque]
spec fn line(args: Args, l: Linear, c: int, a: int) -> bool {
    forall|x: int| #[trigger] eval_linear(args, seq![x], l) == Some(c + a * x)
}

/// The arguments that the parameters `params` give, with no buffer: `line` and `word_ok` are stated
/// for these. Linear terms read only the parameters, so they have the same values under any
/// arguments with these parameters (`lemma_line_args`).
spec fn canon(params: Seq<i64>) -> Args {
    Args { ints: ints_den(params), base: IMap::empty() }
}

/// If `line` holds under `param_only_args`, it holds under any arguments with the same parameters.
proof fn lemma_line_args(a0: Args, args: Args, l: Linear, c: int, a: int)
    requires
        line(a0, l, c, a),
        args.ints == a0.ints,
    ensures
        line(args, l, c, a),
{
    reveal(line);
    assert forall|x: int| #[trigger] eval_linear(args, seq![x], l) == Some(c + a * x) by {
        lemma_linear_ints(args, a0, seq![x], l);
    }
}

/// What `line` says at one row.
proof fn lemma_line_at(args: Args, l: Linear, c: int, a: int, x: int)
    requires
        line(args, l, c, a),
    ensures
        eval_linear(args, seq![x], l) == Some(c + a * x),
{
    reveal(line);
}

/// One more term of a sum: its weight times its variable's value `y`.
proof fn lemma_term(args: Args, ts: Seq<(int, Var)>, j: nat, c: int, a: int, x: int, y: int)
    requires
        j < ts.len(),
        sum_terms(args, seq![x], ts, j) == Some(c + a * x),
        var_val(args, seq![x], ts[j as int].1) == Some(y),
    ensures
        sum_terms(args, seq![x], ts, j + 1) == Some(c + a * x + ts[j as int].0 * y),
{
}

/// `(c, a)` if linear `l` is `c + a * x` at every point `[x]`. `None` if it reads anything but `d0`
/// and parameters.
fn run_linear(l: &LinearData, params: &[i64]) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some((c, a)) ==> line(canon(params@), l.den(), c as int, a as int),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let ghost args = canon(params@);
    let ghost ts = l.den().terms;
    let mut c: i64 = 0;
    let mut a: i64 = 0;
    let mut j: usize = 0;
    while j < l.terms.len()
        invariant
            j <= l.terms@.len(),
            ts == l.den().terms,
            ts.len() == l.terms@.len(),
            args.ints == ints_den(params@),
            forall|x: int| #[trigger] sum_terms(args, seq![x], ts, j as nat) == Some(c + a * x),
        decreases l.terms.len() - j,
    {
        let k = l.terms[j].0;
        let ghost v = l.terms@[j as int].1;
        let (c1, a1) = match l.terms[j].1 {
            VarData::Dim(0) => (c, a.checked_add(k)?),
            VarData::Param(p) => {
                if p.0 >= params.len() as u64 {
                    return None;
                }
                (mul_add(c, k, params[p.0 as usize])?, a)
            },
            _ => return None,
        };
        proof {
            assert(ts[j as int] == (k as int, v.den()));
            assert forall|x: int| #[trigger]
                sum_terms(args, seq![x], ts, (j + 1) as nat) == Some(c1 + a1 * x) by {
                if let VarData::Param(p) = v {
                    let y = params@[p.0 as int] as int;
                    assert(var_val(args, seq![x], v.den()) == Some(y));
                    lemma_term(args, ts, j as nat, c as int, a as int, x, y);
                } else {
                    assert(var_val(args, seq![x], v.den()) == Some(x));
                    lemma_term(args, ts, j as nat, c as int, a as int, x, x);
                    lemma_mul_is_distributive_add_other_way(x, a as int, k as int);
                }
            }
        }
        c = c1;
        a = a1;
        j += 1;
    }
    let c2 = c.checked_add(l.constant)?;
    proof {
        reveal(line);
        assert forall|x: int| #[trigger]
            eval_linear(args, seq![x], l.den()) == Some(c2 + a * x) by {
            assert(sum_terms(args, seq![x], ts, ts.len()) == Some(c + a * x));
            assert(l.den().stride_terms.len() == 0);
        }
    }
    Some((c2, a))
}

/// One word of a run: its weight, the table that holds all its rows, the byte of row 0 in that
/// table, its kind and width.
pub(super) struct RunWord {
    k: i64,
    t: usize,
    from: usize,
    kind: WordKindData,
    width: usize,
}

/// `w` describes word `buffer_word_term` with weight `k` over rows `0 .. n`: its index at row `x`
/// is `b + x`, and every row lies inside table `w.t`.
#[verifier::opaque]
spec fn word_ok(
    args: Args,
    tables: Seq<StagedTable>,
    wd: WordData,
    k: i64,
    w: RunWord,
    b: int,
    n: int,
) -> bool {
    &&& w.t < tables.len() && tables[w.t as int].buffer == wd.buffer
    &&& w.kind == wd.kind && w.k == k && w.width == word_width(w.kind.den())
    &&& line(args, wd.index.den(), b, 1)
    &&& 0 <= b && tables[w.t as int].offset + w.from == b * w.width
    &&& w.from + n * w.width <= tables[w.t as int].bytes@.len()
}

/// Every word of `c` is described by `ws` over rows `0 .. n`, with indices `bs`.
#[verifier::opaque]
spec fn words_ok(
    args: Args,
    tables: Seq<StagedTable>,
    c: AffineData,
    ws: Seq<RunWord>,
    bs: Seq<int>,
    n: int,
) -> bool {
    &&& ws.len() == c.words@.len() && bs.len() == ws.len()
    &&& forall|j: int|
        0 <= j < ws.len() ==> #[trigger] word_ok(
            args,
            tables,
            c.words@[j].1,
            c.words@[j].0,
            ws[j],
            bs[j],
            n,
        )
}

/// A word whose index is `b + x`, and whose table holds rows `0 .. n` from byte `w.from` on, meets
/// `word_ok`.
proof fn lemma_word_made(
    args: Args,
    tables: Seq<StagedTable>,
    wd: WordData,
    k: i64,
    w: RunWord,
    b: int,
    n: int,
)
    requires
        w.t < tables.len() && tables[w.t as int].buffer == wd.buffer,
        w.kind == wd.kind && w.k == k && w.width == word_width(w.kind.den()),
        line(args, wd.index.den(), b, 1),
        0 <= b && tables[w.t as int].offset + w.from == b * w.width,
        w.from + n * w.width <= tables[w.t as int].bytes@.len(),
    ensures
        word_ok(args, tables, wd, k, w, b, n),
{
    reveal(word_ok);
}

/// Word `buffer_word_term` with weight `k` as a run over rows `0 .. n`, and its index at row 0.
/// `None` if it is not a run.
fn run_word(k: i64, wd: &WordData, n: i64, params: &[i64], tables: &[StagedTable]) -> (r: Option<
    (RunWord, Ghost<int>),
>)
    requires
        0 <= n <= RUN_POINTS,
    ensures
        r matches Some((w, b)) ==> word_ok(canon(params@), tables@, *wd, k, w, b@, n as int),
{
    let ghost args = canon(params@);
    let (b, s) = run_linear(&wd.index, params)?;
    if s != 1 || b < 0 {
        return None;
    }
    if b > RUN_INDEX {
        return None;
    }
    let width = kind_width(&wd.kind);
    let start = (b as u64).checked_mul(width)?;
    let bytes = (n as u64).checked_mul(width)?;
    let t = table_of(tables, wd.buffer, start, bytes)?;
    let len = tables[t].bytes.len();
    let from = (start - tables[t].offset) as usize;
    let rw = RunWord { k, t, from, kind: wd.kind, width: width as usize };
    proof {
        lemma_word_made(args, tables@, *wd, k, rw, b as int, n as int);
    }
    Some((rw, Ghost(b as int)))
}

/// Finds the words of `c`, each once in the tables, over rows `0 .. n`, and puts them in `ws` in
/// place of what it held. `None` if one of them is not such a run.
fn run_words(
    c: &AffineData,
    n: i64,
    params: &[i64],
    tables: &[StagedTable],
    ws: &mut Vec<RunWord>,
) -> (r: Option<Ghost<Seq<int>>>)
    requires
        0 <= n <= RUN_POINTS,
    ensures
        r matches Some(bs) ==> words_ok(canon(params@), tables@, *c, final(ws)@, bs@, n as int),
{
    let ghost args = canon(params@);
    ws.clear();
    let ghost mut bs: Seq<int> = Seq::empty();
    let mut j: usize = 0;
    while j < c.words.len()
        invariant
            j <= c.words@.len(),
            0 <= n <= RUN_POINTS,
            args == canon(params@),
            ws@.len() == j && bs.len() == j,
            forall|i: int|
                0 <= i < j ==> #[trigger] word_ok(
                    args,
                    tables@,
                    c.words@[i].1,
                    c.words@[i].0,
                    ws@[i],
                    bs[i],
                    n as int,
                ),
        decreases c.words.len() - j,
    {
        let (rw, b) = run_word(c.words[j].0, &c.words[j].1, n, params, tables)?;
        let ghost prev = ws@;
        ws.push(rw);
        proof {
            bs = bs.push(b@);
            assert forall|i: int| 0 <= i < j + 1 implies #[trigger] word_ok(
                args,
                tables@,
                c.words@[i].1,
                c.words@[i].0,
                ws@[i],
                bs[i],
                n as int,
            ) by {
                if i < j {
                    assert(ws@[i] == prev[i]);
                }
            }
        }
        j += 1;
    }
    proof {
        reveal(words_ok);
    }
    Some(Ghost(bs))
}

/// Row `x` of `c` has the value `v` in every memory that holds `tables`, under any arguments with
/// `param_only_args`'s parameters.
#[verifier::opaque]
spec fn item_is(a0: Args, tables: Seq<StagedTable>, c: AffineData, x: int, v: int) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        staged_in(m, args, tables) && args.ints == a0.ints ==> eval_affine(
            m,
            args,
            seq![x],
            c.den(),
        ) == Some(v)
}

/// Word `j` of a run is word `j` of the list.
proof fn lemma_run_word_at(
    args: Args,
    tables: Seq<StagedTable>,
    c: AffineData,
    ws: Seq<RunWord>,
    bs: Seq<int>,
    n: int,
    j: int,
)
    requires
        words_ok(args, tables, c, ws, bs, n),
        0 <= j < ws.len(),
    ensures
        word_ok(args, tables, c.words@[j].1, c.words@[j].0, ws[j], bs[j], n),
        ws.len() == c.words@.len(),
{
    reveal(words_ok);
}

/// Row `x` of word `j` lies inside its table. `r` is a run's fixed context: the arguments, the
/// staged tables, the term, its words, their indices at row 0 and the number of rows.
proof fn lemma_item_at(
    r: (Args, Seq<StagedTable<'_>>, AffineData, Seq<RunWord>, Seq<int>, int),
    x: int,
    j: int,
)
    requires
        words_ok(r.0, r.1, r.2, r.3, r.4, r.5),
        0 <= x < r.5,
        0 <= j < r.3.len(),
    ensures
        r.3[j].t < r.1.len(),
        r.3[j].width == word_width(r.3[j].kind.den()),
        r.3[j].width == 1 || r.3[j].width == 4 || r.3[j].width == 8,
        r.3[j].from + r.3[j].width * x + r.3[j].width <= r.1[r.3[j].t as int].bytes@.len(),
{
    let tables = r.1;
    let bs = r.4;
    let n = r.5;
    lemma_run_word_at(r.0, r.1, r.2, r.3, r.4, r.5, j);
    reveal(word_ok);
    let w = r.3[j];
    let tb = tables[w.t as int];
    assert(w.width == 1 || w.width == 4 || w.width == 8);
    assert(tb.offset <= w.width * (bs[j] + x) && w.width * (bs[j] + x) + w.width <= tb.offset
        + tb.bytes@.len() && w.width * (bs[j] + x) - tb.offset == w.from + w.width * x && w.from
        + w.width * x + w.width <= tb.bytes@.len()) by {
        lemma_mul_is_commutative(bs[j], w.width as int);
        lemma_mul_is_distributive_add(w.width as int, bs[j], x);
        lemma_mul_is_distributive_add(w.width as int, x, 1);
        lemma_mul_inequality(x + 1, n, w.width as int);
        lemma_mul_is_commutative(x + 1, w.width as int);
        lemma_mul_is_commutative(n, w.width as int);
        lemma_mul_nonnegative(w.width as int, x);
    }
}

/// The first `j` words of row `x` of `c`, summed.
#[verifier::opaque]
spec fn item_sum(m: Mem, args: Args, c: AffineData, x: int, j: nat) -> Option<int> {
    sum_words(m, args, seq![x], c.den().words, j)
}

/// The sum of no words is 0.
proof fn lemma_empty_sum(m: Mem, args: Args, c: AffineData, x: int)
    ensures
        item_sum(m, args, c, x, 0) == Some(0int),
{
    reveal(item_sum);
    lemma_words(m, args, seq![x], c, 0);
}

/// A run has one entry per word of its term.
proof fn lemma_words_len(
    args: Args,
    tables: Seq<StagedTable>,
    c: AffineData,
    ws: Seq<RunWord>,
    bs: Seq<int>,
    n: int,
)
    requires
        words_ok(args, tables, c, ws, bs, n),
    ensures
        ws.len() == c.words@.len(),
{
    reveal(words_ok);
}

/// One more word of row `x`: its weight times the decoded bytes of its table there.
proof fn lemma_item_step(
    m: Mem,
    args: Args,
    r: (Args, Seq<StagedTable<'_>>, AffineData, Seq<RunWord>, Seq<int>, int),
    x: int,
    j: int,
    s: int,
    y: int,
)
    requires
        staged_in(m, args, r.1),
        args.ints == r.0.ints,
        words_ok(r.0, r.1, r.2, r.3, r.4, r.5),
        0 <= x < r.5,
        0 <= j < r.3.len(),
        item_sum(m, args, r.2, x, j as nat) == Some(s),
        r.3[j].t < r.1.len(),
        r.3[j].from + r.3[j].width * x + r.3[j].width <= r.1[r.3[j].t as int].bytes@.len(),
        y == decode_word(
            r.3[j].kind.den(),
            r.1[r.3[j].t as int].bytes@.subrange(
                r.3[j].from + r.3[j].width * x,
                r.3[j].from + r.3[j].width * x + r.3[j].width,
            ),
        ),
    ensures
        item_sum(m, args, r.2, x, (j + 1) as nat) == Some(s + r.3[j].k * y),
{
    reveal(item_sum);
    let tables = r.1;
    let c = r.2;
    let bs = r.4;
    let n = r.5;
    lemma_run_word_at(r.0, r.1, r.2, r.3, r.4, r.5, j);
    reveal(word_ok);
    let w = r.3[j];
    let wd = c.words@[j].1;
    let tb = tables[w.t as int];
    lemma_line_at(r.0, wd.index.den(), bs[j], 1, x);
    lemma_linear_ints(args, r.0, seq![x], wd.index.den());
    assert(w.width == 1 || w.width == 4 || w.width == 8);
    assert(tb.offset <= w.width * (bs[j] + x) && w.width * (bs[j] + x) + w.width <= tb.offset
        + tb.bytes@.len() && w.width * (bs[j] + x) - tb.offset == w.from + w.width * x && w.from
        + w.width * x + w.width <= tb.bytes@.len()) by {
        lemma_mul_is_commutative(bs[j], w.width as int);
        lemma_mul_is_distributive_add(w.width as int, bs[j], x);
        lemma_mul_is_distributive_add(w.width as int, x, 1);
        lemma_mul_inequality(x + 1, n, w.width as int);
        lemma_mul_is_commutative(x + 1, w.width as int);
        lemma_mul_is_commutative(n, w.width as int);
        lemma_mul_nonnegative(w.width as int, x);
    }
    lemma_word_value(m, args, tables, w.t as int, seq![x], wd, bs[j] + x);
    lemma_words(m, args, seq![x], c, j as nat);
}

/// Row `x` has the value `v` when its linear part is `linear_term` and its words add
/// `v - linear_term`.
proof fn lemma_item_end(m: Mem, args: Args, c: AffineData, x: int, lin: int, v: int)
    requires
        eval_linear(args, seq![x], c.den().linear) == Some(lin),
        item_sum(m, args, c, x, c.words@.len()) == Some(v - lin),
    ensures
        eval_affine(m, args, seq![x], c.den()) == Some(v),
{
    reveal(item_sum);
    assert(c.den().words.len() == c.words@.len());
}

/// Adds word `j` of row `x` to `v`: one load from its table. The words before it sum to
/// `v - linear_term`.
fn add_word(
    c: &AffineData,
    ws: &[RunWord],
    tables: &[StagedTable],
    j: usize,
    x: i64,
    v: i64,
    Ghost(run): Ghost<(Args, Seq<int>, int, int)>,
) -> (r: Option<i64>)
    requires
        words_ok(run.0, tables@, *c, ws@, run.1, run.2),
        0 <= x < run.2 <= RUN_POINTS,
        j < ws@.len(),
    ensures
        r matches Some(v1) ==> forall|m: Mem, args: Args|
            #![trigger staged_in(m, args, tables@)]
            staged_in(m, args, tables@) && args.ints == run.0.ints && item_sum(
                m,
                args,
                *c,
                x as int,
                j as nat,
            ) == Some(v - run.3) ==> item_sum(m, args, *c, x as int, (j + 1) as nat) == Some(
                v1 - run.3,
            ),
{
    let w = &ws[j];
    let ghost r = (run.0, tables@, *c, ws@, run.1, run.2);
    proof {
        lemma_item_at(r, x as int, j as int);
    }
    let len = tables[w.t].bytes.len();
    assert(w.from + w.width * x + w.width <= len);
    let at = w.from + w.width * (x as usize);
    let y = decode_word_bytes(w.kind, tables[w.t].bytes, at)?;
    let v1 = mul_add(v, w.k, y)?;
    proof {
        assert forall|m: Mem, args: Args|
            #![trigger staged_in(m, args, tables@)]
            staged_in(m, args, tables@) && args.ints == run.0.ints && item_sum(
                m,
                args,
                *c,
                x as int,
                j as nat,
            ) == Some(v - run.3) implies item_sum(m, args, *c, x as int, (j + 1) as nat) == Some(
            v1 - run.3,
        ) by {
            lemma_item_step(m, args, r, x as int, j as int, v - run.3, y as int);
        }
    }
    Some(v1)
}

/// **The value of row `x` of a run**: the linear part `c0 + a * x` and each word's one load.
fn item_val(
    c: &AffineData,
    ws: &[RunWord],
    tables: &[StagedTable],
    line_at: (i64, i64),
    x: i64,
    Ghost(run): Ghost<(Args, Seq<int>, int)>,
) -> (r: Option<i64>)
    requires
        words_ok(run.0, tables@, *c, ws@, run.1, run.2),
        line(run.0, c.linear.den(), line_at.0 as int, line_at.1 as int),
        0 <= x < run.2 <= RUN_POINTS,
    ensures
        r matches Some(v) ==> item_is(run.0, tables@, *c, x as int, v as int),
{
    let ghost a0 = run.0;
    let ghost bs = run.1;
    let ghost n = run.2;
    let lin = mul_add(line_at.0, line_at.1, x)?;
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            item_sum(m, args, *c, x as int, 0) == Some(0int) by {
            lemma_empty_sum(m, args, *c, x as int);
        }
    }
    let mut v = lin;
    let mut j: usize = 0;
    while j < ws.len()
        invariant
            j <= ws@.len(),
            words_ok(a0, tables@, *c, ws@, bs, n),
            0 <= x < n <= RUN_POINTS,
            forall|m: Mem, args: Args|
                #![trigger staged_in(m, args, tables@)]
                staged_in(m, args, tables@) && args.ints == a0.ints ==> item_sum(
                    m,
                    args,
                    *c,
                    x as int,
                    j as nat,
                ) == Some(v - lin),
        decreases ws.len() - j,
    {
        v = add_word(c, ws, tables, j, x, v, Ghost((a0, bs, n, lin as int)))?;
        j += 1;
    }
    proof {
        lemma_words_len(a0, tables@, *c, ws@, bs, n);
        reveal(item_is);
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && args.ints == a0.ints implies eval_affine(
            m,
            args,
            seq![x as int],
            c.den(),
        ) == Some(v as int) by {
            lemma_line_args(a0, args, c.linear.den(), line_at.0 as int, line_at.1 as int);
            lemma_line_at(args, c.linear.den(), line_at.0 as int, line_at.1 as int, x as int);
            lemma_item_end(m, args, *c, x as int, lin as int, v as int);
        }
    }
    Some(v)
}

/// The largest constant for which a run's sums need no overflow check.
const SMALL: i64 = 0x1000_0000;

/// The term has one word of four bytes with weight 1 or -1, its linear part changes by at most one
/// from row to row, and its constant is small, so none of its sums overflows an `i64`.
fn is_plain(ws: &[RunWord], line_at: (i64, i64)) -> (yes: bool)
    ensures
        yes == plain(ws@, line_at),
{
    ws.len() == 1 && ws[0].width == 4 && (ws[0].k == 1 || ws[0].k == -1) && (
    -SMALL..=SMALL).contains(&line_at.0) && (-1..=1).contains(&line_at.1)
}

/// What `is_plain` decides.
spec fn plain(ws: Seq<RunWord>, line_at: (i64, i64)) -> bool {
    ws.len() == 1 && ws[0].width == 4 && (ws[0].k == 1 || ws[0].k == -1) && -SMALL <= line_at.0
        <= SMALL && -1 <= line_at.1 <= 1
}

/// **[`item_val`] for a plain term** (`is_plain`), which almost every fact of an upload is: one
/// load, and sums that cannot overflow an `i64`.
#[inline(always)]
fn plain_val(
    c: &AffineData,
    ws: &[RunWord],
    tables: &[StagedTable],
    line_at: (i64, i64),
    x: i64,
    Ghost(run): Ghost<(Args, Seq<int>, int)>,
) -> (v: i64)
    requires
        words_ok(run.0, tables@, *c, ws@, run.1, run.2) && plain(ws@, line_at),
        line(run.0, c.linear.den(), line_at.0 as int, line_at.1 as int),
        0 <= x < run.2 <= RUN_POINTS,
    ensures
        item_is(run.0, tables@, *c, x as int, v as int),
{
    let w = &ws[0];
    let ghost r = (run.0, tables@, *c, ws@, run.1, run.2);
    proof {
        lemma_item_at(r, x as int, 0);
    }
    let bytes = tables[w.t].bytes;
    let len = bytes.len();
    assert(w.from + 4 * x + 4 <= len);
    let y = decode_four_bytes(w.kind, bytes, w.from + 4 * (x as usize));
    proof {
        // 1, 0 or -1 times a number is the number, 0 or its negative.
        lemma_mul_basics(x as int);
        lemma_mul_unary_negation(1, x as int);
        lemma_mul_basics(y as int);
        lemma_mul_unary_negation(1, y as int);
        assert(-RUN_POINTS <= line_at.1 * x <= RUN_POINTS && -0x1_0000_0000 < w.k * y
            < 0x1_0000_0000);
    }
    let lin = line_at.0 + line_at.1 * x;
    let v = lin + w.k * y;
    proof {
        lemma_words_len(run.0, tables@, *c, ws@, run.1, run.2);
        reveal(item_is);
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && args.ints == run.0.ints implies eval_affine(
            m,
            args,
            seq![x as int],
            c.den(),
        ) == Some(v as int) by {
            lemma_empty_sum(m, args, *c, x as int);
            lemma_item_step(m, args, r, x as int, 0, 0, y as int);
            lemma_line_args(run.0, args, c.linear.den(), line_at.0 as int, line_at.1 as int);
            lemma_line_at(args, c.linear.den(), line_at.0 as int, line_at.1 as int, x as int);
            lemma_item_end(m, args, *c, x as int, lin as int, v as int);
        }
    }
    v
}

/// At every row, a term without a word equals its linear part.
proof fn lemma_bare_item(
    a0: Args,
    tables: Seq<StagedTable>,
    c: AffineData,
    run: (Seq<RunWord>, Seq<int>, int),
    at: (int, int),
    x: int,
)
    requires
        words_ok(a0, tables, c, run.0, run.1, run.2),
        run.0.len() == 0,
        line(a0, c.linear.den(), at.0, at.1),
    ensures
        item_is(a0, tables, c, x, at.0 + at.1 * x),
{
    let v = at.0 + at.1 * x;
    lemma_words_len(a0, tables, c, run.0, run.1, run.2);
    reveal(item_is);
    assert forall|m: Mem, args: Args| #[trigger]
        staged_in(m, args, tables) && args.ints == a0.ints implies eval_affine(
        m,
        args,
        seq![x],
        c.den(),
    ) == Some(v) by {
        lemma_empty_sum(m, args, c, x);
        lemma_line_args(a0, args, c.linear.den(), at.0, at.1);
        lemma_line_at(args, c.linear.den(), at.0, at.1, x);
        lemma_item_end(m, args, c, x, v, v);
    }
}

/// The words of a run's guard and of its last term. The memory is reused from one fact to the next.
pub(super) struct RunWords {
    guard: Vec<RunWord>,
    last: Vec<RunWord>,
}

impl RunWords {
    /// No words.
    pub(super) fn new() -> Self {
        RunWords { guard: Vec::new(), last: Vec::new() }
    }
}

/// What is known of row `x` of a fact with at most one guard `gs` and the last term `c`. `None`:
/// its guard is negative. `Some(v)`: no guard is negative, and the last term is `v`.
#[verifier::opaque]
spec fn item_known(
    a0: Args,
    tables: Seq<StagedTable>,
    gs: Seq<AffineData>,
    c: AffineData,
    x: int,
    o: Option<int>,
) -> bool {
    match o {
        None => gs.len() == 1 && exists|g: int|
            g < 0 && #[trigger] item_is(a0, tables, gs[0], x, g),
        Some(v) => item_is(a0, tables, c, x, v) && (gs.len() == 0 || (gs.len() == 1 && exists|
            g: int,
        |
            g >= 0 && #[trigger] item_is(a0, tables, gs[0], x, g))),
    }
}

/// The rows of `vals` are known. If `distinct`, no two values are equal; otherwise no value is
/// negative.
#[verifier::opaque]
spec fn items_known(
    a0: Args,
    tables: Seq<StagedTable>,
    gs: Seq<AffineData>,
    c: AffineData,
    vals: Seq<Option<int>>,
    distinct: bool,
) -> bool {
    &&& forall|x: int| 0 <= x < vals.len() ==> item_known(a0, tables, gs, c, x, #[trigger] vals[x])
    &&& !distinct ==> forall|x: int|
        0 <= x < vals.len() ==> (#[trigger] vals[x] matches Some(v) ==> v >= 0)
    &&& distinct ==> forall|x: int, y: int|
        0 <= x < y < vals.len() && #[trigger] vals[x] is Some && #[trigger] vals[y] is Some
            ==> vals[x] != vals[y]
}

/// Each value so far is marked.
spec fn marked(vals: Seq<Option<int>>, seen: Seq<bool>) -> bool {
    forall|x: int|
        0 <= x < vals.len() ==> (#[trigger] vals[x] matches Some(v) ==> 0 <= v < seen.len()
            && seen[v])
}

/// How many rows a guard `c - x` lets through.
spec fn counted_items(c: i64) -> int {
    if c < 0 {
        0
    } else {
        c + 1
    }
}

/// **Checks fact `f` as a run**: `true` means that it holds. It has to be an `AllHold` or a
/// `Distinct` of rank 1 with at most one guard over rows `0 .. n`, with `n` from parameters only,
/// and each of its words has to be at index `base + x` of one staged table. `false` says nothing
/// about `f`. `set` lists the marks that it sets in `seen`.
pub(super) fn check_run_fact(
    f: &AssertData,
    params: &[i64],
    tables: &[StagedTable],
    words: &mut RunWords,
    seen: &mut Vec<bool>,
    set: &mut Vec<usize>,
) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) ==> fact_in(m, args, *f),
{
    let ghost a0 = canon(params@);
    let (rank, bounds, guards, c, distinct) = match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
            false,
        ),
        AssertData::Distinct { rank, bounds, guards, value } => (rank, bounds, guards, value, true),
        _ => return false,
    };
    if *rank != 1 || bounds.len() != 1 || guards.len() > 1 {
        return false;
    }
    let n = match run_linear(&bounds[0], params) {
        Some((n, 0)) => n,
        _ => return false,
    };
    if !(0..=RUN_POINTS).contains(&n) {
        return false;
    }
    let guarded = guards.len() == 1;
    let mut guard_at: (i64, i64) = (0, 0);
    let ghost mut gs: Seq<int> = Seq::empty();
    if guarded {
        guard_at =
        match run_linear(&guards[0].linear, params) {
            Some(p) => p,
            None => return false,
        };
        match run_words(&guards[0], n, params, tables, &mut words.guard) {
            Some(b) => {
                proof {
                    gs = b@;
                }
            },
            None => return false,
        }
    }
    let line_at = match run_linear(&c.linear, params) {
        Some(p) => p,
        None => return false,
    };
    let bs = match run_words(c, n, params, tables, &mut words.last) {
        Some(p) => p,
        None => return false,
    };
    // The guard "row `x` is live" reads no word and is `c - x`: the live rows are those below `c +
    // 1`, and the unused rows of the class come after them.
    let counted = guarded && words.guard.is_empty() && guard_at.1 == -1;
    let live_of_class: i64 = if !counted || guard_at.0 >= n {
        n
    } else if guard_at.0 < 0 {
        0
    } else {
        guard_at.0 + 1
    };
    let one = is_plain(words.last.as_slice(), line_at);
    let ghost mut vals: Seq<Option<int>> = Seq::empty();
    proof {
        reveal(items_known);
    }
    let mut x: i64 = 0;
    while x < live_of_class
        invariant
            0 <= x <= live_of_class <= n <= RUN_POINTS,
            a0 == canon(params@),
            guards@.len() <= 1 && guarded == (guards@.len() == 1),
            counted ==> guarded && words.guard@.len() == 0 && guard_at.1 == -1 && live_of_class
                <= counted_items(guard_at.0),
            live_of_class < n ==> counted && live_of_class == counted_items(guard_at.0),
            one == plain(words.last@, line_at),
            guarded ==> words_ok(a0, tables@, guards@[0], words.guard@, gs, n as int) && line(
                a0,
                guards@[0].linear.den(),
                guard_at.0 as int,
                guard_at.1 as int,
            ),
            words_ok(a0, tables@, *c, words.last@, bs@, n as int),
            line(a0, c.linear.den(), line_at.0 as int, line_at.1 as int),
            vals.len() == x,
            items_known(a0, tables@, guards@, *c, vals, distinct),
            distinct ==> marked(vals, seen@),
        decreases live_of_class - x,
    {
        let mut live = true;
        let ghost mut g0: int = 0;
        if counted {
            proof {
                g0 = guard_at.0 - x;
                lemma_bare_item(
                    a0,
                    tables@,
                    guards@[0],
                    (words.guard@, gs, n as int),
                    (guard_at.0 as int, -1),
                    x as int,
                );
            }
        } else if guarded {
            match item_val(
                &guards[0],
                words.guard.as_slice(),
                tables,
                guard_at,
                x,
                Ghost((a0, gs, n as int)),
            ) {
                Some(g) => {
                    live = g >= 0;
                    proof {
                        g0 = g as int;
                    }
                },
                None => return false,
            }
        }
        let ghost before = vals;
        let ghost s0 = seen@;
        if live {
            let v = if one {
                plain_val(c, words.last.as_slice(), tables, line_at, x, Ghost((a0, bs@, n as int)))
            } else {
                match item_val(
                    c,
                    words.last.as_slice(),
                    tables,
                    line_at,
                    x,
                    Ghost((a0, bs@, n as int)),
                ) {
                    Some(v) => v,
                    None => return false,
                }
            };
            if distinct {
                if mark(v, seen, set).is_err() {
                    return false;
                }
            } else if v < 0 {
                return false;
            }
            proof {
                vals = vals.push(Some(v as int));
            }
        } else {
            proof {
                vals = vals.push(None);
            }
        }
        proof {
            assert(vals.drop_last() =~= before);
            if distinct {
                assert forall|y: int|
                    0 <= y < before.len() && vals.last() is Some implies #[trigger] before[y]
                    != vals.last() by {
                    if before[y] is Some {
                        assert(s0[before[y]->Some_0]);
                    }
                }
                assert forall|y: int| 0 <= y < vals.len() implies (#[trigger] vals[y] matches Some(
                    v,
                ) ==> 0 <= v < seen@.len() && seen@[v]) by {
                    if y < before.len() {
                        assert(vals[y] == before[y]);
                    }
                }
            }
            lemma_item_added((a0, tables@, guards@, *c), before, vals, distinct, g0);
        }
        x += 1;
    }
    proof {
        if live_of_class < n {
            let before = vals;
            vals =
            Seq::new(
                n as nat,
                |y: int|
                    if y < before.len() {
                        before[y]
                    } else {
                        None
                    },
            );
            lemma_rest_left_out(
                (a0, tables@, guards@, *c),
                (words.guard@, gs, n as int),
                (guard_at.0 as int, -1),
                before,
                vals,
                distinct,
            );
        }
        assert forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) && params_are(params@, args) implies fact_in(
            m,
            args,
            *f,
        ) by {
            reveal(params_are);
            lemma_run_fact(m, args, a0, tables@, *f, vals);
        }
    }
    true
}

/// One more row is known.
proof fn lemma_item_added(
    of: (Args, Seq<StagedTable<'_>>, Seq<AffineData>, AffineData),
    before: Seq<Option<int>>,
    vals: Seq<Option<int>>,
    distinct: bool,
    g: int,
)
    requires
        items_known(of.0, of.1, of.2, of.3, before, distinct),
        vals.len() == before.len() + 1 && vals.drop_last() == before,
        of.2.len() <= 1,
        of.2.len() == 1 ==> item_is(of.0, of.1, of.2[0], before.len() as int, g) && (
        vals.last() is Some <==> g >= 0),
        of.2.len() == 0 ==> vals.last() is Some,
        vals.last() matches Some(v) ==> item_is(of.0, of.1, of.3, before.len() as int, v) && (
        !distinct ==> v >= 0),
        distinct && vals.last() is Some ==> forall|x: int|
            0 <= x < before.len() ==> #[trigger] before[x] != vals.last(),
    ensures
        items_known(of.0, of.1, of.2, of.3, vals, distinct),
{
    reveal(items_known);
    reveal(item_known);
    let n = before.len() as int;
    assert(forall|x: int| 0 <= x < n ==> #[trigger] vals[x] == before[x]);
    assert(item_known(of.0, of.1, of.2, of.3, n, vals[n]));
}

/// **If a guard reads no word, does not grow with the row and leaves out one row, it leaves out
/// every later row.** So all of them are known.
proof fn lemma_rest_left_out(
    of: (Args, Seq<StagedTable<'_>>, Seq<AffineData>, AffineData),
    run: (Seq<RunWord>, Seq<int>, int),
    at: (int, int),
    before: Seq<Option<int>>,
    vals: Seq<Option<int>>,
    distinct: bool,
)
    requires
        items_known(of.0, of.1, of.2, of.3, before, distinct),
        of.2.len() == 1,
        words_ok(of.0, of.1, of.2[0], run.0, run.1, run.2) && run.0.len() == 0,
        line(of.0, of.2[0].linear.den(), at.0, at.1),
        at.1 <= 0 && at.0 + at.1 * before.len() < 0,
        before.len() <= vals.len(),
        forall|x: int|
            0 <= x < vals.len() ==> #[trigger] vals[x] == if x < before.len() {
                before[x]
            } else {
                None
            },
    ensures
        items_known(of.0, of.1, of.2, of.3, vals, distinct),
{
    reveal(items_known);
    reveal(item_known);
    let n = before.len() as int;
    assert forall|x: int| 0 <= x < vals.len() implies item_known(
        of.0,
        of.1,
        of.2,
        of.3,
        x,
        #[trigger] vals[x],
    ) by {
        if x < n {
            assert(vals[x] == before[x]);
        } else {
            lemma_bare_item(of.0, of.1, of.2[0], run, at, x);
            assert(at.1 * x <= at.1 * n) by {
                lemma_mul_inequality(n, x, -at.1);
                lemma_mul_unary_negation(at.1, n);
                lemma_mul_unary_negation(at.1, x);
                lemma_mul_is_commutative(-at.1, n);
                lemma_mul_is_commutative(-at.1, x);
            }
        }
    }
}

/// What a known row says of the core's own terms at its point.
proof fn lemma_known_at(
    m: Mem,
    args: Args,
    of: (Args, Seq<StagedTable<'_>>, Seq<AffineData>, AffineData),
    x: int,
    o: Option<int>,
)
    requires
        staged_in(m, args, of.1),
        args.ints == of.0.ints,
        item_known(of.0, of.1, of.2, of.3, x, o),
    ensures
        guards_defined(m, args, seq![x], affines_den(of.2)),
        guards_hold(m, args, seq![x], affines_den(of.2)) <==> o is Some,
        o is Some ==> eval_affine(m, args, seq![x], of.3.den()) == o,
{
    hide(eval_affine);
    reveal(item_known);
    let (a0, tables, gs, c) = of;
    let d = affines_den(gs);
    assert(d.len() == gs.len());
    if let Some(v) = o {
        lemma_is_at(m, args, a0, tables, c, x, v);
    }
    if gs.len() == 1 {
        assert(d[0] == gs[0].den());
        let g = if o is None {
            choose|g: int| g < 0 && #[trigger] item_is(a0, tables, gs[0], x, g)
        } else {
            choose|g: int| g >= 0 && #[trigger] item_is(a0, tables, gs[0], x, g)
        };
        lemma_is_at(m, args, a0, tables, gs[0], x, g);
        assert(eval_affine(m, args, seq![x], d[0]) == Some(g));
    }
}

/// What `item_is` says in one memory.
proof fn lemma_is_at(
    m: Mem,
    args: Args,
    a0: Args,
    tables: Seq<StagedTable>,
    c: AffineData,
    x: int,
    v: int,
)
    requires
        staged_in(m, args, tables),
        args.ints == a0.ints,
        item_is(a0, tables, c, x, v),
    ensures
        eval_affine(m, args, seq![x], c.den()) == Some(v),
{
    reveal(item_is);
}

/// If every row below the bound is known, the fact holds, since these rows are all its points.
proof fn lemma_run_fact(
    m: Mem,
    args: Args,
    a0: Args,
    tables: Seq<StagedTable>,
    f: AssertData,
    vals: Seq<Option<int>>,
)
    requires
        staged_in(m, args, tables),
        args.ints == a0.ints,
        match f {
            AssertData::AllHold { rank, bounds, guards, conclusion } => rank == 1 && bounds@.len()
                == 1 && line(a0, bounds@[0].den(), vals.len() as int, 0) && items_known(
                a0,
                tables,
                guards@,
                conclusion,
                vals,
                false,
            ),
            AssertData::Distinct { rank, bounds, guards, value } => rank == 1 && bounds@.len() == 1
                && line(a0, bounds@[0].den(), vals.len() as int, 0) && items_known(
                a0,
                tables,
                guards@,
                value,
                vals,
                true,
            ),
            _ => false,
        },
    ensures
        fact_in(m, args, f),
{
    reveal(fact_in);
    reveal(AssertData::den);
    reveal(items_known);
    let (bounds, gs, c) = match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (bounds, guards, conclusion),
        AssertData::Distinct { rank, bounds, guards, value } => (bounds, guards, value),
        _ => arbitrary(),
    };
    let bd = linears_den(bounds@);
    let g = affines_den(gs@);
    lemma_line_args(a0, args, bd[0], vals.len() as int, 0);
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bd) implies {
        &&& pt.len() == 1 && 0 <= pt[0] < vals.len()
        &&& guards_defined(m, args, pt, g)
        &&& guards_hold(m, args, pt, g) <==> vals[pt[0]] is Some
        &&& vals[pt[0]] is Some ==> eval_affine(m, args, pt, c.den()) == vals[pt[0]]
    } by {
        let x = pt[0];
        assert(pt =~= seq![x]);
        lemma_line_at(args, bd[0], vals.len() as int, 0, x);
        assert(eval_linear(args, pt, bd[0]) == Some(vals.len() + 0 * x));
        assert(item_known(a0, tables, gs@, c, x, vals[x]));
        lemma_known_at(m, args, (a0, tables, gs@, c), x, vals[x]);
    }
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, f.den(), env) by {
        if f is Distinct {
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, 1, bd) && #[trigger] in_box(args, p2, 1, bd) && p1 != p2
                    && guards_hold(m, args, p1, g) && guards_hold(
                    m,
                    args,
                    p2,
                    g,
                ) implies eval_affine(m, args, p1, c.den()) != eval_affine(
                m,
                args,
                p2,
                c.den(),
            ) by {
                assert(p1 =~= seq![p1[0]] && p2 =~= seq![p2[0]]);
                assert(vals[p1[0]] is Some && vals[p2[0]] is Some);
                if p1[0] < p2[0] {
                    assert(vals[p1[0]] != vals[p2[0]]);
                } else {
                    assert(vals[p2[0]] != vals[p1[0]]);
                }
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{facts_hold, FactScratch, Upload};
    use super::*;
    use coral_plan_ir::data::{AffineData, VarData, WordData};
    use coral_plan_ir::ids::{BufferIx, ParamIx};

    fn linear_term(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        }
    }

    /// Word `base + d0 (+ p1)` of buffer `b`.
    fn word(b: u64, base: i64, plus_p1: bool, kind: WordKindData) -> WordData {
        let mut terms = vec![(1, VarData::Dim(0))];
        if plus_p1 {
            terms.push((1, VarData::Param(ParamIx(1))));
        }
        WordData {
            buffer: BufferIx(b),
            index: linear_term(base, terms),
            kind,
        }
    }

    /// `c + sum k * word` over `x < bound`.
    fn fact(bound: LinearData, c: LinearData, words: Vec<(i64, WordData)>) -> AssertData {
        AssertData::AllHold {
            rank: 1,
            bounds: vec![bound],
            guards: vec![],
            conclusion: AffineData { linear: c, words },
        }
    }

    fn i64s(xs: &[i64]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn i32s(xs: &[i32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn run(f: &AssertData, params: &[i64], tables: &[StagedTable]) -> bool {
        check_run_fact(
            f,
            params,
            tables,
            &mut RunWords::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        )
    }

    fn check(
        facts: &[AssertData],
        params: &[i64],
        tables: &[StagedTable],
    ) -> Result<(), (usize, Vec<i64>)> {
        let up = Upload {
            params,
            tables,
            before: &[],
            needs_proof: &[],
            start: Ghost::assume_new(),
            end: Ghost::assume_new(),
            args: Ghost::assume_new(),
        };
        facts_hold(facts, &up, &mut FactScratch::new()).map_err(|e| (e.fact, e.point))
    }

    const P1: fn() -> LinearData = || linear_term(0, vec![(1, VarData::Param(ParamIx(1)))]);

    #[test]
    fn the_upload_facts_of_a_padded_class_are_checked_as_runs() {
        // A served plan's shapes at 3 live rows of 8: the slot words of the live rows in 0 ..
        // 131071, the padded rows -1.
        let slots = i64s(&[5, 7, 131071, -1, -1, -1, -1, -1]);
        let tables = [StagedTable {
            buffer: BufferIx(229),
            offset: 0,
            bytes: &slots,
        }];
        let params = [8193, 3, 1, 1];
        let k = WordKindData::I64;
        let facts = vec![
            fact(
                P1(),
                linear_term(0, vec![]),
                vec![(1, word(229, 0, false, k))],
            ),
            fact(
                P1(),
                linear_term(131071, vec![]),
                vec![(-1, word(229, 0, false, k))],
            ),
            // post[8]: A(1; [8 - p1]; -1 - w229[d0 + p1]).
            fact(
                linear_term(8, vec![(-1, VarData::Param(ParamIx(1)))]),
                linear_term(-1, vec![]),
                vec![(-1, word(229, 0, true, k))],
            ),
            // A linear part in d0: x <= slot word x + 5 at every live row.
            fact(
                P1(),
                linear_term(5, vec![(-1, VarData::Dim(0))]),
                vec![(1, word(229, 0, false, k))],
            ),
        ];
        assert!(facts.iter().all(|f| run(f, &params, &tables)));
        assert_eq!(check(&facts, &params, &tables), Ok(()));
        // An i32 table, a word one row on (base 1).
        let words = i32s(&[0, 4, 9, 9]);
        let t32 = [StagedTable {
            buffer: BufferIx(7),
            offset: 64,
            bytes: &words,
        }];
        let ok = fact(
            linear_term(3, vec![]),
            linear_term(0, vec![]),
            vec![
                (1, word(7, 17, false, WordKindData::I32)),
                (-1, word(7, 16, false, WordKindData::I32)),
            ],
        );
        assert!(run(&ok, &params, &t32));
    }

    #[test]
    fn a_false_row_is_refused_by_the_evaluation_at_its_point() {
        let slots = i64s(&[5, 7, 131071, -1, 0, -1, -1, -1]);
        let tables = [StagedTable {
            buffer: BufferIx(229),
            offset: 0,
            bytes: &slots,
        }];
        let params = [8193, 3, 1, 1];
        let padded = fact(
            linear_term(8, vec![(-1, VarData::Param(ParamIx(1)))]),
            linear_term(-1, vec![]),
            vec![(-1, word(229, 0, true, WordKindData::I64))],
        );
        assert!(!run(&padded, &params, &tables));
        // The padded row 4 (point 1 of the fact) holds 0 instead of -1.
        assert_eq!(check(&[padded], &params, &tables), Err((0, vec![1])));
    }

    #[test]
    fn only_runs_are_checked_as_runs() {
        let slots = i64s(&[1, 2, 3, 4]);
        let tables = [StagedTable {
            buffer: BufferIx(229),
            offset: 0,
            bytes: &slots,
        }];
        let params = [8193, 4, 1, 1];
        let k = WordKindData::I64;
        let one = |w: WordData| fact(P1(), linear_term(0, vec![]), vec![(1, w)]);
        assert!(run(&one(word(229, 0, false, k)), &params, &tables));
        // One row past the table.
        assert!(!run(&one(word(229, 1, false, k)), &params, &tables));
        // Another buffer than the table's.
        assert!(!run(&one(word(230, 0, false, k)), &params, &tables));
        // An index that steps by 2 rows.
        let two = WordData {
            buffer: BufferIx(229),
            index: linear_term(0, vec![(2, VarData::Dim(0))]),
            kind: k,
        };
        assert!(!run(&one(two), &params, &tables));
        // Two guards.
        let mut g = one(word(229, 0, false, k));
        if let AssertData::AllHold { guards, .. } = &mut g {
            guards.extend([(); 2].map(|()| AffineData {
                linear: linear_term(0, vec![]),
                words: vec![],
            }));
        }
        assert!(!run(&g, &params, &tables));
        // A bound that reads the coordinate.
        assert!(!run(
            &fact(
                linear_term(0, vec![(1, VarData::Dim(0))]),
                linear_term(0, vec![]),
                vec![]
            ),
            &params,
            &tables
        ));
        // A parameter that is not given.
        let p9 = fact(
            linear_term(0, vec![(1, VarData::Param(ParamIx(9)))]),
            linear_term(0, vec![]),
            vec![],
        );
        assert!(!run(&p9, &params, &tables));
        // Rank 2.
        let r2 = AssertData::AllHold {
            rank: 2,
            bounds: vec![P1(), P1()],
            guards: vec![],
            conclusion: AffineData {
                linear: linear_term(0, vec![]),
                words: vec![],
            },
        };
        assert!(!run(&r2, &params, &tables));
    }

    /// Four rows, two of them live. With the guard "this row is live" nothing is asked of the later
    /// rows, whatever they hold. Controls: a live row that breaks the fact is refused, and with a
    /// guard that leaves out the first two rows, the last two are checked.
    #[test]
    fn idle_rows_are_asked_nothing() {
        let k = WordKindData::I32;
        let of = |guard: LinearData, distinct: bool, words: &[i32]| {
            let (bytes, guards) = (
                i32s(words),
                vec![AffineData {
                    linear: guard,
                    words: vec![],
                }],
            );
            let value = |k0, c| AffineData {
                linear: linear_term(c, vec![]),
                words: vec![(k0, word(7, 0, false, k))],
            };
            let bounds = vec![linear_term(4, vec![])];
            let f = match distinct {
                true => AssertData::Distinct {
                    rank: 1,
                    bounds,
                    guards,
                    value: value(1, 0),
                },
                false => AssertData::AllHold {
                    rank: 1,
                    bounds,
                    guards,
                    conclusion: value(-1, 9),
                },
            };
            run(
                &f,
                &[8193, 2, 1, 1],
                &[StagedTable {
                    buffer: BufferIx(7),
                    offset: 0,
                    bytes: &bytes,
                }],
            )
        };
        let live = || {
            linear_term(
                -1,
                vec![(1, VarData::Param(ParamIx(1))), (-1, VarData::Dim(0))],
            )
        };
        let padded = || {
            linear_term(
                0,
                vec![(-1, VarData::Param(ParamIx(1))), (1, VarData::Dim(0))],
            )
        };
        assert!(of(live(), false, &[3, 9, 10, -7]) && !of(live(), false, &[3, 10, 0, 0]));
        assert!(of(live(), true, &[3, 9, 9, -7]) && !of(live(), true, &[3, 3, 0, 1]));
        assert!(of(padded(), false, &[10, 11, 9, 0]) && !of(padded(), false, &[0, 0, 0, 10]));
        assert!(of(padded(), true, &[5, 5, 9, 0]) && !of(padded(), true, &[0, 1, 5, 5]));
        // No row is live, and every row is.
        assert!(of(
            linear_term(-1, vec![(-1, VarData::Dim(0))]),
            false,
            &[10; 4]
        ));
        assert!(!of(
            linear_term(3, vec![(-1, VarData::Dim(0))]),
            false,
            &[0, 0, 0, 10]
        ));
    }

    /// A word of 32 bits at its limits, a term that changes with the row, a weight too large for
    /// the quick loop, and a guard that lets through more rows than there are. Each true fact is
    /// accepted, and one that is off by one in its last row is not.
    #[test]
    fn the_quick_loop_is_right_at_its_edges() {
        let of = |k: WordKindData,
                  bytes: &[u8],
                  weight: i64,
                  (c, slope): (i64, i64),
                  guard: Option<i64>| {
            let guards = guard.map(|g| AffineData {
                linear: linear_term(g, vec![(-1, VarData::Dim(0))]),
                words: vec![],
            });
            let conclusion = AffineData {
                linear: linear_term(c, vec![(slope, VarData::Dim(0))]),
                words: vec![(weight, word(7, 0, false, k))],
            };
            let f = AssertData::AllHold {
                rank: 1,
                bounds: vec![linear_term(3, vec![])],
                guards: guards.into_iter().collect(),
                conclusion,
            };
            run(
                &f,
                &[8193, 2, 1, 1],
                &[StagedTable {
                    buffer: BufferIx(7),
                    offset: 0,
                    bytes,
                }],
            )
        };
        let high: Vec<u8> = [0u32, 1, u32::MAX]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let (u, i, top) = (WordKindData::U32, WordKindData::I32, i64::from(u32::MAX));
        assert!(of(u, &high, -1, (top, 0), None) && !of(u, &high, -1, (top - 1, 0), None));
        let low = i32s(&[3, 0, i32::MIN]);
        assert!(of(i, &low, 1, (1 << 28, 0), Some(1)) && !of(i, &low, 1, (1 << 28, 0), Some(2)));
        assert!(of(i, &low, 1, (1 << 31, 0), None) && !of(i, &low, 1, ((1 << 31) - 1, 0), None));
        let steps = i32s(&[5, 7, 9]);
        assert!(of(i, &steps, 1, (-5, -2), None) && !of(i, &steps, 1, (-5, -3), None));
        let large = 1i64 << 29;
        assert!(
            of(i, &steps, large, (-5 * large, 0), None)
                && !of(i, &steps, -large, (8 * large, 0), None)
        );
        for past in [2, 3, 1 << 40] {
            assert!(
                of(i, &steps, -1, (9, 0), Some(past)) && !of(i, &steps, -1, (8, 0), Some(past))
            );
        }
    }

    /// Slots of four rows, the last two without a cell. With the guard `slot >= 0`, a live slot is
    /// below the bound, and live slots are distinct. A live row that breaks either fact is refused;
    /// nothing is asked of a row whose guard is negative.
    #[test]
    fn a_guarded_and_a_distinct_fact_are_runs() {
        let k = WordKindData::I64;
        let slot = || AffineData {
            linear: linear_term(0, vec![]),
            words: vec![(1, word(229, 0, false, k))],
        };
        let below = |guards| AssertData::AllHold {
            rank: 1,
            bounds: vec![P1()],
            guards,
            conclusion: AffineData {
                linear: linear_term(9, vec![]),
                words: vec![(-1, word(229, 0, false, k))],
            },
        };
        let distinct = |guards| AssertData::Distinct {
            rank: 1,
            bounds: vec![P1()],
            guards,
            value: slot(),
        };
        let of = |f: &AssertData, slots: &[i64]| {
            let bytes = i64s(slots);
            run(
                f,
                &[8193, 4, 1, 1],
                &[StagedTable {
                    buffer: BufferIx(229),
                    offset: 0,
                    bytes: &bytes,
                }],
            )
        };
        assert!(of(&below(vec![slot()]), &[3, 9, -1, -1]));
        assert!(!of(&below(vec![slot()]), &[3, 10, -1, -1]));
        assert!(of(&distinct(vec![slot()]), &[3, 9, -1, -1]));
        assert!(!of(&distinct(vec![slot()]), &[3, 3, -1, -1]));
        // Without a guard the two rows of -1 are checked too, and a value of a `Distinct` fact must
        // not be negative.
        assert!(!of(&distinct(vec![]), &[3, 9, -1, -1]));
        assert!(of(&distinct(vec![]), &[3, 9, 1, 0]));
    }
}
