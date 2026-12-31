//! A fact that already held before the upload: only the staged words can break it.
//!
//! The block table stays on the device from record to record, and an update writes the words that
//! changed. Its facts bound every entry of the table by constants, so an entry that is not staged
//! keeps its fact, and one evaluation per staged word decides the rest: the cost does not depend on
//! the table's size.
use coral_plan_ir::data::{AffineData, AssertData};
use coral_plan_ir::terms::{affine_eq, linear_eq};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_analysis::args::pt_den,
    super::eval::{lemma_linear_prefix, lemma_read},
    super::page_words::lemma_bytes_kept,
    super::{fact_in, facts_in, params_are, table_range, uploaded},
    coral_plan_ir::data::{affines_den, linears_den, WordData},
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        addr_plus, byte_range, decode_word, eval_affine, eval_linear, guards_hold, holds, in_box,
        read_bytes, sum_words, word_value, word_width, Args, BufferId, Mem, MemAssert, Names,
        Point,
    },
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
        lemma_mul_is_distributive_sub, lemma_mul_strict_inequality_converse,
    },
};
use super::eval::{decode_word_bytes, evaluate_linear};
use coral_plan_analysis::args::mul_add;
use super::{FactCause, StagedTable};
use coral_plan_ir::data::kind_width;

pub mod table_facts;

verus! {

/// Table `t` is a whole number of `w`'s words, in `w`'s buffer.
spec fn words_of(w: WordData, t: StagedTable) -> bool {
    let width = word_width(w.kind.den()) as int;
    &&& t.buffer == w.buffer
    &&& t.offset == width * (t.offset as int / width)
    &&& t.bytes@.len() == width * (t.bytes@.len() as int / width)
}

/// How many words of `width` bytes fit in `len` bytes, if a whole number does.
fn whole(len: u64, width: u64) -> (r: Option<u64>)
    requires
        width == 1 || width == 4 || width == 8,
    ensures
        r matches Some(n) ==> n as int == len as int / width as int && len == width * n,
{
    let n = len / width;
    assert(n * width <= len);
    if n * width == len {
        Some(n)
    } else {
        None
    }
}

/// Staged word `j` of table `t`.
spec fn staged_word(w: WordData, t: StagedTable, j: int) -> int {
    let width = word_width(w.kind.den()) as int;
    decode_word(w.kind.den(), t.bytes@.subrange(width * j, width * j + width))
}

/// `k + c * x >= 0` for the staged words of `t` before `n`.
#[verifier::opaque]
spec fn words_fit(w: WordData, t: StagedTable, k: int, c: int, n: int) -> bool {
    forall|j: int| 0 <= j < n ==> k + c * #[trigger] staged_word(w, t, j) >= 0
}

/// The first `n` tables are words of `w` that fit.
#[verifier::opaque]
spec fn tables_fit(w: WordData, ts: Seq<StagedTable>, k: int, c: int, n: int) -> bool {
    forall|t: int|
        0 <= t < n ==> words_of(w, #[trigger] ts[t]) && words_fit(
            w,
            ts[t],
            k,
            c,
            ts[t].bytes@.len() as int / word_width(w.kind.den()) as int,
        )
}

/// Whether two facts are the same.
fn same_fact(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r ==> a.den() == b.den() && (a matches AssertData::AllHold { guards, .. } && guards@.len()
            == 0),
{
    reveal(AssertData::den);
    let (rank, bounds, guards, conclusion) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return false,
    };
    let (rank2, bounds2, guards2, conclusion2) = match b {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return false,
    };
    if *rank != *rank2 || bounds.len() != bounds2.len() || !guards.is_empty() || !guards2.is_empty()
        || !affine_eq(conclusion, conclusion2) {
        return false;
    }
    let mut i: usize = 0;
    while i < bounds.len()
        invariant
            i <= bounds.len(),
            bounds.len() == bounds2.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] bounds@[j]).den() == bounds2@[j].den(),
        decreases bounds.len() - i,
    {
        if !linear_eq(&bounds[i], &bounds2[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(linears_den(bounds@) =~= linears_den(bounds2@));
        assert(affines_den(guards@) =~= affines_den(guards2@));
    }
    true
}

/// Whether `fact` is one of the facts of the unit's start.
pub(super) fn known_before(fact: &AssertData, pre: &[AssertData]) -> (r: bool)
    ensures
        r ==> (fact matches AssertData::AllHold { guards, .. } && guards@.len() == 0) && exists|
            i: int,
        |
            0 <= i < pre@.len() && (#[trigger] pre@[i]).den() == fact.den(),
{
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre.len(),
        decreases pre.len() - i,
    {
        if same_fact(fact, &pre[i]) {
            return true;
        }
        i += 1;
    }
    false
}

/// The value of a conclusion that reads one word: `k` and its coefficient, when nothing else in it
/// names the point.
fn bound_of(fact: &AssertData, params: &[i64]) -> (r: Option<i64>)
    ensures
        r matches Some(k) ==> {
            &&& fact matches AssertData::AllHold { conclusion, .. } && conclusion.words@.len() == 1
                && forall|args: Args| #[trigger]
                params_are(params@, args) ==> eval_linear(
                    args,
                    pt_den(Seq::empty()),
                    conclusion.linear.den(),
                ) == Some(k as int)
        },
{
    match fact {
        AssertData::AllHold { conclusion, .. } => if conclusion.words.len() == 1 {
            let none: [i64; 0] = [];
            let k = evaluate_linear(&conclusion.linear, params, &none);
            assert(none@ =~= Seq::<i64>::empty());
            k
        } else {
            None
        },
        _ => None,
    }
}

/// Whether the word at byte `at` of table `t` fits.
fn word_fits(term: &AffineData, k: i64, t: &StagedTable, at: usize) -> (r: Result<(), FactCause>)
    requires
        term.words@.len() == 1,
        at + word_width(term.words@[0].1.kind.den()) <= t.bytes@.len(),
    ensures
        r is Ok ==> k + term.words@[0].0 * decode_word(
            term.words@[0].1.kind.den(),
            t.bytes@.subrange(at as int, at + word_width(term.words@[0].1.kind.den())),
        ) >= 0,
{
    let x = match decode_word_bytes(term.words[0].1.kind, t.bytes, at) {
        Some(x) => x,
        None => return Err(FactCause::NoValue),
    };
    match mul_add(k, term.words[0].0, x) {
        Some(v) if v >= 0 => Ok(()),
        Some(_) => Err(FactCause::False),
        None => Err(FactCause::NoValue),
    }
}

/// Leaves the index of word `j` after `first` in `point`.
fn name_word(first: u64, j: usize, point: &mut Vec<i64>) {
    if let Some(at) = first.checked_add(j as u64) {
        if at <= i64::MAX as u64 {
            point.push(at as i64);
        }
    }
}

/// Whether the staged words of one table fit; if not, the index of the first that does not is left
/// in `point`.
fn table_fits(term: &AffineData, k: i64, t: &StagedTable, point: &mut Vec<i64>) -> (r: Result<
    (),
    FactCause,
>)
    requires
        term.words@.len() == 1,
    ensures
        r is Ok ==> words_of(term.words@[0].1, *t) && words_fit(
            term.words@[0].1,
            *t,
            k as int,
            term.words@[0].0 as int,
            t.bytes@.len() as int / word_width(term.words@[0].1.kind.den()) as int,
        ),
{
    let (c, w) = (term.words[0].0, &term.words[0].1);
    let width = kind_width(&w.kind);
    if t.buffer.0 != w.buffer.0 {
        return Err(FactCause::NotProved);
    }
    let len = t.bytes.len();
    let (first, n) = match (whole(t.offset, width), whole(len as u64, width)) {
        (Some(first), Some(n)) => (first, n as usize),
        _ => return Err(FactCause::NoValue),
    };
    let mut j: usize = 0;
    proof {
        reveal(words_fit);
    }
    while j < n
        invariant
            j <= n,
            term.words@.len() == 1,
            c == term.words@[0].0,
            *w == term.words@[0].1,
            len == t.bytes@.len(),
            len == width * n,
            width == word_width(w.kind.den()),
            width == 1 || width == 4 || width == 8,
            words_fit(*w, *t, k as int, c as int, j as int),
        decreases n - j,
    {
        assert(j * width == width * j && width * j + width <= width * n) by {
            lemma_mul_is_commutative(j as int, width as int);
            lemma_mul_is_commutative(j + 1, width as int);
            lemma_mul_is_commutative(n as int, width as int);
            lemma_mul_inequality(j + 1, n as int, width as int);
        }
        if let Err(e) = word_fits(term, k, t, j * width as usize) {
            name_word(first, j, point);
            return Err(e);
        }
        proof {
            reveal(words_fit);
        }
        j += 1;
    }
    Ok(())
}

/// **Fact `fact` is carried by an upload of `tables`**: under all arguments with the parameters
/// `params`, if memory goes from `start` to `end` by staging the tables and nothing else, and the
/// fact holds at `start`, it holds at `end`.
#[verifier::opaque]
pub closed spec fn carries(params: Seq<i64>, tables: Seq<StagedTable>, fact: AssertData) -> bool {
    forall|start: Mem, end: Mem, args: Args|
        #![trigger uploaded(start, end, args, tables), fact_in(start, args, fact)]
        params_are(params, args) && uploaded(start, end, args, tables) && fact_in(start, args, fact)
            ==> fact_in(end, args, fact)
}

/// What `carries` says, for one upload.
pub proof fn lemma_carries(
    params: Seq<i64>,
    tables: Seq<StagedTable>,
    fact: AssertData,
    start: Mem,
    end: Mem,
    args: Args,
)
    requires
        carries(params, tables, fact),
        params_are(params, args),
        uploaded(start, end, args, tables),
        fact_in(start, args, fact),
    ensures
        fact_in(end, args, fact),
{
    reveal(carries);
}

/// **A fact that held before an upload still holds after it**, when every staged word fits it: the
/// fact has no guard, its conclusion reads one word, and each staged word of that word's buffer
/// keeps the conclusion at least 0. `None`: the staged words alone do not decide it.
pub(super) fn carried(
    fact: &AssertData,
    params: &[i64],
    tables: &[StagedTable],
    point: &mut Vec<i64>,
) -> (r: Option<Result<(), FactCause>>)
    ensures
        r is None ==> final(point)@ == old(point)@,
        r matches Some(x) ==> (x is Ok ==> carries(params@, tables@, *fact)),
{
    let k = bound_of(fact, params)?;
    let term = match fact {
        AssertData::AllHold { guards, conclusion, .. } if guards.is_empty() => conclusion,
        _ => return None,
    };
    let mut t: usize = 0;
    proof {
        reveal(tables_fit);
    }
    while t < tables.len()
        invariant
            t <= tables.len(),
            term.words@.len() == 1,
            tables_fit(term.words@[0].1, tables@, k as int, term.words@[0].0 as int, t as int),
        decreases tables.len() - t,
    {
        let r = table_fits(term, k, &tables[t], point);
        if r.is_err() {
            return Some(r);
        }
        proof {
            reveal(tables_fit);
        }
        t += 1;
    }
    proof {
        reveal(carries);
        assert forall|start: Mem, end: Mem, args: Args|
            #![trigger uploaded(start, end, args, tables@), fact_in(start, args, *fact)]
            params_are(params@, args) && uploaded(start, end, args, tables@) && fact_in(
                start,
                args,
                *fact,
            ) implies fact_in(end, args, *fact) by {
            lemma_carried(*fact, (start, end, args, tables@), k as int);
        }
    }
    Some(Ok(()))
}

/// A word that meets staged table `t` is one of its words, and fits.
proof fn lemma_staged_word(
    u: (Mem, Mem, Args, Seq<StagedTable<'_>>),
    w: WordData,
    i: int,
    t: int,
    k: int,
    c: int,
)
    requires
        uploaded(u.0, u.1, u.2, u.3),
        tables_fit(w, u.3, k, c, u.3.len() as int),
        0 <= t < u.3.len(),
        u.3[t].offset < word_width(w.kind.den()) * i + word_width(w.kind.den()),
        word_width(w.kind.den()) * i < u.3[t].offset + u.3[t].bytes@.len(),
    ensures
        ({
            let (width, b) = (word_width(w.kind.den()), BufferId(w.buffer.0 as nat));
            &&& u.2.base.contains_key(b)
            &&& read_bytes(u.1, addr_plus(u.2.base[b], width * i), width) matches Some(bs) && k + c
                * decode_word(w.kind.den(), bs) >= 0
        }),
{
    reveal(uploaded);
    reveal(tables_fit);
    reveal(words_fit);
    let (table, width) = (u.3[t], word_width(w.kind.den()) as int);
    assert(width == 1 || width == 4 || width == 8);
    assert(words_of(w, table));
    let (o, n) = (table.offset as int / width, table.bytes@.len() as int / width);
    lemma_mul_is_distributive_add(width, i, 1);
    lemma_mul_is_distributive_add(width, o, n);
    lemma_mul_is_distributive_sub(width, i, o);
    lemma_mul_is_commutative(width, o);
    lemma_mul_is_commutative(width, i);
    lemma_mul_is_commutative(width, i + 1);
    lemma_mul_is_commutative(width, o + n);
    lemma_mul_strict_inequality_converse(o, i + 1, width);
    lemma_mul_strict_inequality_converse(i, o + n, width);
    lemma_mul_inequality(o, i, width);
    lemma_mul_inequality(i + 1, o + n, width);
    lemma_read(u.1, u.2, u.3, t, width * i, width as nat);
    assert(k + c * staged_word(w, table, i - o) >= 0);
}

/// One word after the upload is a staged one, which fits, or the one that was there.
proof fn lemma_word_after(
    u: (Mem, Mem, Args, Seq<StagedTable<'_>>),
    w: WordData,
    q: Point,
    k: int,
    c: int,
)
    requires
        uploaded(u.0, u.1, u.2, u.3),
        tables_fit(w, u.3, k, c, u.3.len() as int),
        word_value(u.0, u.2, q, w.den()) matches Some(x) && k + c * x >= 0,
    ensures
        word_value(u.1, u.2, q, w.den()) matches Some(x) && k + c * x >= 0,
{
    let ts = u.3;
    let width = word_width(w.kind.den());
    let i = eval_linear(u.2, q, w.index.den())->Some_0;
    let at = width * i;
    if exists|t: int|
        0 <= t < ts.len() && (#[trigger] ts[t]).offset < at + width && at < ts[t].offset
            + ts[t].bytes@.len() {
        let t = choose|t: int|
            0 <= t < ts.len() && (#[trigger] ts[t]).offset < at + width && at < ts[t].offset
                + ts[t].bytes@.len();
        lemma_staged_word(u, w, i, t, k, c);
    } else {
        assert forall|t: int| 0 <= t < ts.len() implies (#[trigger] ts[t]).buffer == w.buffer by {
            reveal(tables_fit);
            assert(words_of(w, ts[t]));
        }
        lemma_kept(u, w, at);
    }
}

/// A word that meets no staged table reads the same after the upload.
proof fn lemma_kept(u: (Mem, Mem, Args, Seq<StagedTable<'_>>), w: WordData, at: int)
    requires
        uploaded(u.0, u.1, u.2, u.3),
        forall|t: int| 0 <= t < u.3.len() ==> (#[trigger] u.3[t]).buffer == w.buffer,
        forall|t: int|
            0 <= t < u.3.len() ==> !((#[trigger] u.3[t]).offset < at + word_width(w.kind.den())
                && at < u.3[t].offset + u.3[t].bytes@.len()),
    ensures
        ({
            let a = addr_plus(u.2.base[BufferId(w.buffer.0 as nat)], at);
            read_bytes(u.1, a, word_width(w.kind.den())) == read_bytes(
                u.0,
                a,
                word_width(w.kind.den()),
            )
        }),
{
    let width = word_width(w.kind.den());
    let a = addr_plus(u.2.base[BufferId(w.buffer.0 as nat)], at);
    assert forall|t: int| 0 <= t < u.3.len() implies table_range(u.2, #[trigger] u.3[t]).disjoint(
        byte_range(a, width),
    ) by {}
    lemma_bytes_kept(u.0, u.1, u.2, u.3, a, width);
}

/// The value of a conclusion with one word.
proof fn lemma_one_word(m: Mem, args: Args, q: Point, term: AffineData, k: int)
    requires
        term.words@.len() == 1,
        eval_linear(args, pt_den(Seq::empty()), term.linear.den()) == Some(k),
    ensures
        eval_affine(m, args, q, term.den()) == match word_value(
            m,
            args,
            q,
            term.words@[0].1.den(),
        ) {
            Some(x) => Some(k + term.words@[0].0 * x),
            None => None,
        },
{
    lemma_linear_prefix(args, pt_den(Seq::empty()), q, term.linear.den());
    assert(term.den().words.len() == 1 && term.den().words[0] == (
        term.words@[0].0 as int,
        term.words@[0].1.den(),
    ));
    reveal_with_fuel(sum_words, 2);
}

/// The conclusion of a fact without guards, at a point of its box.
spec fn holds_at_point(m: Mem, args: Args, fact: AssertData, q: Point) -> bool {
    match fact {
        AssertData::AllHold { conclusion, .. } => eval_affine(
            m,
            args,
            q,
            conclusion.den(),
        ) matches Some(v) && v >= 0,
        _ => false,
    }
}

/// `q` is a point of the fact's box.
spec fn in_fact_box(args: Args, fact: AssertData, q: Point) -> bool {
    match fact {
        AssertData::AllHold { rank, bounds, .. } => in_box(
            args,
            q,
            rank as nat,
            linears_den(bounds@),
        ),
        _ => false,
    }
}

/// What a fact without guards says at one point of its box.
proof fn lemma_conclusion_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    q: Point,
)
    requires
        holds(cx, m, args, names, a, env),
        a matches MemAssert::AllHold { rank, bounds, guards, .. } && guards.len() == 0 && in_box(
            args,
            q,
            rank,
            bounds,
        ),
    ensures
        a matches MemAssert::AllHold { conclusion, .. } && (eval_affine(
            m,
            args,
            q,
            conclusion,
        ) matches Some(v) && v >= 0),
{
    assert(guards_hold(m, args, q, a->AllHold_guards));
}

/// A fact without guards is its conclusion at every point of its box.
proof fn lemma_fact_points(m: Mem, args: Args, fact: AssertData)
    requires
        fact matches AssertData::AllHold { guards, .. } && guards@.len() == 0,
    ensures
        fact_in(m, args, fact) <==> forall|q: Point| #[trigger]
            in_fact_box(args, fact, q) ==> holds_at_point(m, args, fact, q),
{
    reveal(fact_in);
    reveal(AssertData::den);
    let ghost gs = affines_den(fact->AllHold_guards@);
    let (rank, bounds) = (fact->AllHold_rank as nat, linears_den(fact->AllHold_bounds@));
    let conclusion = fact->AllHold_conclusion.den();
    assert(gs.len() == 0);
    assert(fact.den() == MemAssert::AllHold { rank, bounds, guards: gs, conclusion });
    if fact_in(m, args, fact) {
        let (cx, names, env): (CodecEnv, Names, Env) = arbitrary();
        assert(holds(cx, m, args, names, fact.den(), env));
        assert forall|q: Point| #[trigger] in_fact_box(args, fact, q) implies holds_at_point(
            m,
            args,
            fact,
            q,
        ) by {
            lemma_conclusion_at(cx, m, args, names, fact.den(), env, q);
        }
    }
    if forall|q: Point| #[trigger] in_fact_box(args, fact, q) ==> holds_at_point(m, args, fact, q) {
        assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
            holds(cx, m, args, names, fact.den(), env) by {
            assert forall|q: Point| #[trigger]
                in_box(
                    args,
                    q,
                    fact->AllHold_rank as nat,
                    linears_den(fact->AllHold_bounds@),
                ) implies in_fact_box(args, fact, q) by {}
        }
    }
}

/// Every point of the fact's box keeps it.
proof fn lemma_carried(fact: AssertData, u: (Mem, Mem, Args, Seq<StagedTable<'_>>), k: int)
    requires
        uploaded(u.0, u.1, u.2, u.3),
        fact_in(u.0, u.2, fact),
        fact matches AssertData::AllHold { guards, conclusion, .. } && {
            &&& conclusion.words@.len() == 1
            &&& eval_linear(u.2, pt_den(Seq::empty()), conclusion.linear.den()) == Some(k)
            &&& tables_fit(
                conclusion.words@[0].1,
                u.3,
                k,
                conclusion.words@[0].0 as int,
                u.3.len() as int,
            )
            &&& guards@.len() == 0
        },
    ensures
        fact_in(u.1, u.2, fact),
{
    let (m0, m1, args) = (u.0, u.1, u.2);
    lemma_fact_points(m0, args, fact);
    lemma_fact_points(m1, args, fact);
    let term = fact->AllHold_conclusion;
    assert forall|q: Point| #[trigger] in_fact_box(args, fact, q) implies holds_at_point(
        m1,
        args,
        fact,
        q,
    ) by {
        assert(holds_at_point(m0, args, fact, q));
        lemma_carried_point(u, term, q, k);
    }
}

/// The conclusion at one point, after the upload.
proof fn lemma_carried_point(
    u: (Mem, Mem, Args, Seq<StagedTable<'_>>),
    term: AffineData,
    q: Point,
    k: int,
)
    requires
        uploaded(u.0, u.1, u.2, u.3),
        term.words@.len() == 1,
        eval_linear(u.2, pt_den(Seq::empty()), term.linear.den()) == Some(k),
        tables_fit(term.words@[0].1, u.3, k, term.words@[0].0 as int, u.3.len() as int),
        eval_affine(u.0, u.2, q, term.den()) matches Some(v) && v >= 0,
    ensures
        eval_affine(u.1, u.2, q, term.den()) matches Some(v) && v >= 0,
{
    lemma_one_word(u.0, u.2, q, term, k);
    lemma_one_word(u.1, u.2, q, term, k);
    lemma_word_after(u, term.words@[0].1, q, k, term.words@[0].0 as int);
}

} // verus!
