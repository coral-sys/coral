//! **Words that are the same in every record** ([`const_laws`]): the writer puts in the numbers
//! that the plan's copies ask for, so the facts about them are laws. A fact asks one word to be at
//! least or at most a number, or asks this of each word of a table with a number for each, such as
//! "word `r` is at most `r`". Such a table is a run of words at equal distances whose numbers also
//! grow by equal steps ([`ConstRun`]).
use super::super::record_writer::ConstWriteSpec;
use super::laws::{IndexedWordSum, IndexedLaw, WordPlace, IndexSum};
use super::word_laws::{least, line_of, most};
#[cfg(verus_keep_ghost)]
use super::{
    laws::{law_holds, line_fits, line_true, place_word, sum_value, words_value},
    word_laws::{lemma_word_law, word_keeps},
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, step_of, word_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative, lemma_mul_unary_negation,
    },
};
use coral_plan_ir::data::kind_width;
use coral_plan_ir::terms::kind_eq;
use vstd::prelude::*;

verus! {

/// Word `c` has its number.
// verus-lint: allow(bytes, no-new-open-spec): the term that `consts_written` is matched on
pub open spec fn const_written(b: Seq<u8>, c: ConstWriteSpec) -> bool {
    word_of(b, column_at(c.at, c.kind, 1), 0) == c.value
}

/// **Every such word of the plan has its number.** The writer gives it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn consts_written(b: Seq<u8>, cs: Seq<ConstWriteSpec>) -> bool {
    forall|i: int| 0 <= i < cs.len() ==> const_written(b, #[trigger] cs[i])
}

/// `l` is true of every block that has the words.
#[verifier::opaque]
pub open spec fn consts_law_of(cs: Seq<ConstWriteSpec>, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>| #[trigger]
        consts_written(b, cs) ==> #[trigger] law_holds(b, params, l)
}

/// The law that word `i` is at least its number (`up`), or at most.
fn const_law(cs: &[ConstWriteSpec], i: usize, up: bool) -> (r: Option<IndexedLaw>)
    requires
        i < cs@.len(),
    ensures
        r matches Some(l) ==> consts_law_of(cs@, l),
{
    let c = cs[i];
    let side = if up {
        least(c.value)?
    } else {
        most(c.value)
    };
    let at = IndexSum { c: 0, d: 0, by: None };
    let p = WordPlace { from: c.at, kind: c.kind, room: 1, at };
    let l = IndexedLaw { count: IndexSum { c: 1, d: 0, by: None }, line: line_of(p, side) };
    proof {
        reveal(consts_law_of);
        assert forall|b: Seq<u8>, params: Seq<i64>| #[trigger]
            consts_written(b, cs@) implies #[trigger] law_holds(b, params, l) by {
            reveal(consts_written);
            assert(const_written(b, cs@[i as int]));
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, side),
                d,
            ) by {
                lemma_mul_basics(d);
            }
            lemma_word_law(b, params, l, (p, side));
        }
    }
    Some(l)
}

// ---------------------------------------------------------------- A table of them
/// Words at equal distances: word `d` of `n` lies `d * step` words after the first, and its number
/// is the first's plus `d * by`.
#[derive(Clone, Copy)]
pub struct ConstRun {
    /// The first word.
    pub first: ConstWriteSpec,
    /// How many.
    pub n: u32,
    /// How many words lie from one to the next.
    pub step: u32,
    /// How much the number grows from one to the next.
    pub by: i64,
}

/// `c` is word `d` of the run.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn run_word(r: ConstRun, c: ConstWriteSpec, d: int) -> bool {
    &&& c.kind == r.first.kind && c.value == r.first.value + r.by * d
    &&& c.at == r.first.at + (r.step * d) * word_width(r.first.kind.den())
}

/// The run's words are `cs[i]` and the ones after it.
#[verifier::opaque]
pub open spec fn run_matches_words(cs: Seq<ConstWriteSpec>, i: int, r: ConstRun) -> bool {
    0 <= i && i + r.n <= cs.len() && forall|d: int|
        0 <= d < r.n ==> run_word(r, #[trigger] cs[i + d], d)
}

/// The longest run from word `i` on, of two words or more.
fn run_from(cs: &[ConstWriteSpec], i: usize) -> (r: Option<ConstRun>)
    requires
        i < cs@.len(),
    ensures
        r matches Some(r) ==> run_matches_words(cs@, i as int, r) && r.n > 0,
{
    if cs.len() - i < 2 {
        return None;
    }
    let (a, z) = (cs[i], cs[i + 1]);
    let width = kind_width(&a.kind) as usize;
    let far = z.at.checked_sub(a.at)?;
    let by = z.value.checked_sub(a.value)?;
    if !kind_eq(&a.kind, &z.kind) || width == 0 || far == 0 || far % width != 0 || far / width
        > u32::MAX as usize {
        return None;
    }
    let step = (far / width) as u32;
    let mut r = ConstRun { first: a, n: 1, step, by };
    let ghost w = word_width(a.kind.den()) as int;
    proof {
        lemma_fundamental_div_mod(far as int, width as int);
        lemma_mul_is_commutative(width as int, step as int);
        lemma_mul_basics(step as int);
        lemma_mul_basics(by as int);
        lemma_mul_basics(w);
        reveal(run_matches_words);
    }
    while (r.n as usize) < cs.len() - i && r.n < u32::MAX
        invariant
            i < cs@.len() && 1 <= r.n <= cs@.len() - i,
            r.first == a && r.step == step && r.by == by && w == word_width(a.kind.den()) && far
                == step * w,
            run_matches_words(cs@, i as int, r),
        decreases cs@.len() - r.n,
    {
        let k = i + r.n as usize;
        let (c, last) = (cs[k], cs[k - 1]);
        if !kind_eq(&c.kind, &a.kind) || c.at < last.at || c.at - last.at != far
            || last.value.checked_add(by) != Some(c.value) {
            break;
        }
        let ghost was = r;
        r.n += 1;
        proof {
            reveal(run_matches_words);
            let d = was.n as int;
            assert(run_word(was, cs@[i + (d - 1)], d - 1));
            lemma_mul_is_distributive_add_other_way(by as int, d - 1, 1);
            lemma_mul_is_distributive_add_other_way(step as int, d - 1, 1);
            lemma_mul_basics(by as int);
            lemma_mul_basics(step as int);
            lemma_mul_is_distributive_add(by as int, d - 1, 1);
            lemma_mul_is_distributive_add(step as int, d - 1, 1);
            lemma_mul_is_distributive_add_other_way(w, step * (d - 1), step as int);
            assert(run_word(r, cs@[i + d], d));
            assert forall|e: int| 0 <= e < r.n implies run_word(r, #[trigger] cs@[i + e], e) by {
                if e < d {
                    assert(run_word(was, cs@[i + e], e));
                }
            }
        }
    }
    if r.n < 2 {
        return None;
    }
    Some(r)
}

/// Word `i` as a table of one row. Nothing in the word says how such a table would go on, so any
/// distance and any growth are right: here both are 1, for facts of the form "word `r` is `r` more
/// than the first".
fn run_of_one(cs: &[ConstWriteSpec], i: usize) -> (r: ConstRun)
    requires
        i < cs@.len(),
    ensures
        run_matches_words(cs@, i as int, r) && r.n == 1,
{
    proof {
        reveal(run_matches_words);
        lemma_mul_basics(word_width(cs@[i as int].kind.den()) as int);
    }
    ConstRun { first: cs[i], n: 1, step: 1, by: 1 }
}

/// Word `d` of a run is the word of the run's table at row `d`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_run_word(b: Seq<u8>, cs: Seq<ConstWriteSpec>, i: int, r: ConstRun, d: int)
    requires
        consts_written(b, cs) && run_matches_words(cs, i, r) && 0 <= d < r.n,
    ensures
        word_of(b, column_at(r.first.at, r.first.kind, (r.n - 1) * r.step + 1), r.step * d)
            == r.first.value + r.by * d,
{
    reveal(consts_written);
    reveal(run_matches_words);
    reveal(word_of);
    reveal(step_of);
    let c = cs[i + d];
    assert(run_word(r, c, d));
    assert(const_written(b, c));
    lemma_mul_basics(word_width(c.kind.den()) as int);
}

/// The law that each word of the run's table is at least its number (`up`), or at most.
fn run_law(cs: &[ConstWriteSpec], i: usize, r: &ConstRun, up: bool) -> (l: Option<IndexedLaw>)
    requires
        run_matches_words(cs@, i as int, *r) && r.n > 0,
    ensures
        l matches Some(l) ==> consts_law_of(cs@, l),
{
    let last = (r.n as u64 - 1).checked_mul(r.step as u64)?;
    if last >= u32::MAX as u64 {
        return None;
    }
    let p = WordPlace {
        from: r.first.at,
        kind: r.first.kind,
        room: last as u32 + 1,
        at: IndexSum { c: 0, d: r.step as i64, by: None },
    };
    let sum = if up {
        IndexSum { c: 0i64.checked_sub(r.first.value)?, d: 0i64.checked_sub(r.by)?, by: None }
    } else {
        IndexSum { c: r.first.value, d: r.by, by: None }
    };
    let line = IndexedWordSum { sum, words: vec![(if up { 1 } else { -1 }, p)] };
    let l = IndexedLaw { count: IndexSum { c: r.n as i64, d: 0, by: None }, line };
    proof {
        reveal(consts_law_of);
        assert forall|b: Seq<u8>, params: Seq<i64>| #[trigger]
            consts_written(b, cs@) implies #[trigger] law_holds(b, params, l) by {
            reveal(law_holds);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] line_true(
                b,
                params,
                l.line,
                d,
            ) by {
                lemma_run_word(b, cs@, i as int, *r, d);
                lemma_number_true(b, params, *r, l.line, (up, d));
            }
        }
    }
    Some(l)
}

/// The run's line is 0 at row `d`, since the word there has its number.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_number_true(
    b: Seq<u8>,
    params: Seq<i64>,
    r: ConstRun,
    l: IndexedWordSum,
    ud: (bool, int),
)
    requires
        0 <= ud.1 < r.n && l.words@.len() == 1 && l.words@[0].0 == (if ud.0 {
            1int
        } else {
            -1int
        }) && l.sum.by is None,
        l.sum.c == (if ud.0 {
            -r.first.value
        } else {
            r.first.value as int
        }) && l.sum.d == (if ud.0 {
            -r.by
        } else {
            r.by as int
        }),
        l.words@[0].1.from == r.first.at && l.words@[0].1.kind == r.first.kind && l.words@[0].1.at
            == (IndexSum { c: 0, d: r.step as i64, by: None }),
        l.words@[0].1.room == (r.n - 1) * r.step + 1,
        word_of(b, column_at(r.first.at, r.first.kind, (r.n - 1) * r.step + 1), r.step * ud.1)
            == r.first.value + r.by * ud.1,
    ensures
        line_true(b, params, l, ud.1),
{
    let (up, d) = ud;
    reveal(line_fits);
    reveal_with_fuel(words_value, 2);
    lemma_mul_inequality(d, r.n - 1, r.step as int);
    lemma_mul_is_commutative(d, r.step as int);
    lemma_mul_nonnegative(r.step as int, d);
    let x = place_word(b, params, l.words@[0].1, d);
    assert(x == r.first.value + r.by * d);
    lemma_mul_basics(x);
    lemma_mul_unary_negation(1, x);
    lemma_mul_unary_negation(r.by as int, d);
}

/// Adds `l` to `ls`, if there is one.
fn push_law(ls: &mut Vec<IndexedLaw>, l: Option<IndexedLaw>, Ghost(cs): Ghost<Seq<ConstWriteSpec>>)
    requires
        l matches Some(l) ==> consts_law_of(cs, l),
        forall|j: int| 0 <= j < old(ls)@.len() ==> consts_law_of(cs, #[trigger] old(ls)@[j]),
    ensures
        forall|j: int| 0 <= j < final(ls)@.len() ==> consts_law_of(cs, #[trigger] final(ls)@[j]),
{
    if let Some(l) = l {
        ls.push(l);
    }
}

/// **The laws of the words from word `i` on**: of the word alone, of a table with only this word,
/// and of the longest table that begins with it. Each comes as "at least" and as "at most".
pub fn const_laws(cs: &[ConstWriteSpec], i: usize) -> (ls: Vec<IndexedLaw>)
    requires
        i < cs@.len(),
    ensures
        forall|j: int| 0 <= j < ls@.len() ==> consts_law_of(cs@, #[trigger] ls@[j]),
{
    let mut ls: Vec<IndexedLaw> = Vec::new();
    push_law(&mut ls, const_law(cs, i, true), Ghost(cs@));
    push_law(&mut ls, const_law(cs, i, false), Ghost(cs@));
    let one = run_of_one(cs, i);
    push_law(&mut ls, run_law(cs, i, &one, true), Ghost(cs@));
    push_law(&mut ls, run_law(cs, i, &one, false), Ghost(cs@));
    if let Some(r) = run_from(cs, i) {
        push_law(&mut ls, run_law(cs, i, &r, true), Ghost(cs@));
        push_law(&mut ls, run_law(cs, i, &r, false), Ghost(cs@));
    }
    ls
}

} // verus!
