//! A list by which a launch finds its rows of a store, in place of the tables that name them.
//!
//! The launch looks at the list for every request, so its words past the live ones have to be 0
//! too. Either a fact says so of the list itself (`store`), or facts tie each word of a request to
//! a word of the same request in a table, and that table is 0 there.
//!
//! Each word of a live request is a word of the same request in a table too, with or without a
//! condition: `starts[r + 1] <= starts[r] + 9 ==> list[r * 10 + j] == to[r * 9 + j]` (`is_told`). A
//! fact of another form (another order, a shift from request to request, a word of the next
//! request) ties nothing.
use crate::store::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::affines_eq;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Words `at .. at + many` of each request in the list are words `of .. of + many` of the same
/// request in a table. With `wide` a fact says it over `many` in one coordinate more.
#[derive(Clone, Copy)]
pub(crate) struct Tie {
    /// The first word in the list.
    pub at: u64,
    /// The first word in the table.
    pub of: u64,
    /// How many words.
    pub many: u64,
    /// Whether the fact has a coordinate for them.
    pub wide: bool,
}

/// Word `from + k` of request `r`, by the coordinates `r` and, if `wide`, `k`.
spec fn tied_index(each: u64, from: u64, wide: bool) -> Linear {
    if wide {
        sum_of(from as int, seq![(each as int, Var::Dim(DimId(0))), (1int, Var::Dim(DimId(1)))])
    } else {
        sum_of(from as int, seq![(each as int, Var::Dim(DimId(0)))])
    }
}

/// `n` as a bound.
spec fn size(n: u64) -> Linear {
    sum_of(n as int, Seq::empty())
}

/// The word of `t` that a tie names.
spec fn tied_word(t: RowTable, from: u64, wide: bool) -> Word {
    Word {
        buffer: BufferId(t.buffer.0 as nat),
        index: tied_index(t.each, from, wide),
        kind: t.kind.den(),
    }
}

/// The fact that `sign` times (the word of the list less that of the table) is 0 or more, for every
/// request.
spec fn tie_fact(list: RowTable, table: RowTable, t: Tie, sign: int) -> MemAssert {
    MemAssert::AllHold {
        rank: if t.wide {
            2
        } else {
            1
        },
        bounds: if t.wide {
            seq![size(list.most), size(t.many)]
        } else {
            seq![size(list.most)]
        },
        guards: Seq::empty(),
        conclusion: words_alone(
            seq![(sign, tied_word(list, t.at, t.wide)), (-sign, tied_word(table, t.of, t.wide))],
        ),
    }
}

/// The word of `t` at request `r`, `from + k` words in.
proof fn lemma_tied_word(m: Mem, args: Args, t: RowTable, from: u64, wide: bool, r: int, k: int)
    requires
        t.from == 0,
        wide || k == 0,
    ensures
        ({
            let pt: Point = if wide {
                seq![r, k]
            } else {
                seq![r]
            };
            word_value(m, args, pt, tied_word(t, from, wide)) == word_at(
                m,
                args,
                t,
                t.each * r + from + k,
            )
        }),
{
    let x = t.each * r + from + k;
    let request = (t.each as int, Var::Dim(DimId(0)));
    if wide {
        lemma_eval_two(args, seq![r, k], from as int, request, (1int, Var::Dim(DimId(1))));
    } else {
        lemma_eval_one(args, seq![r], from as int, request);
    }
    lemma_first(args, x);
    let pt: Point = if wide {
        seq![r, k]
    } else {
        seq![r]
    };
    assert(eval_linear(args, pt, tied_index(t.each, from, wide)) == Some(x));
}

/// The index of one coordinate at the point `[x]`.
proof fn lemma_first(args: Args, x: int)
    ensures
        eval_linear(args, seq![x], first_dim()) == Some(x),
{
    let at = (1int, Var::Dim(DimId(0)));
    assert(first_dim() == sum_of(0, seq![at]));
    assert(var_val(args, seq![x], at.1) == Some(x));
    lemma_eval_one(args, seq![x], 0, at);
}

/// What such a fact says of word `at.1` of request `at.0`.
proof fn lemma_tie_fact(
    m: Mem,
    args: Args,
    list: RowTable,
    table: RowTable,
    t: Tie,
    sign: int,
    at: (int, int),
)
    requires
        holds(no_codecs(), m, args, IMap::empty(), tie_fact(list, table, t, sign), IMap::empty()),
        list.from == 0,
        table.from == 0,
        0 <= at.0 < list.most,
        0 <= at.1 < t.many,
        t.wide || t.many == 1,
    ensures
        word_at(m, args, list, list.each * at.0 + t.at + at.1) is Some,
        word_at(m, args, table, table.each * at.0 + t.of + at.1) is Some,
        sign * word_at(m, args, list, list.each * at.0 + t.at + at.1)->0 - sign * word_at(
            m,
            args,
            table,
            table.each * at.0 + t.of + at.1,
        )->0 >= 0,
{
    let (r, k) = at;
    let pt: Point = if t.wide {
        seq![r, k]
    } else {
        seq![r]
    };
    let (rank, bounds) = if t.wide {
        (2nat, seq![size(list.most), size(t.many)])
    } else {
        (1nat, seq![size(list.most)])
    };
    lemma_eval_none(args, pt, list.most as int);
    lemma_eval_none(args, pt, t.many as int);
    assert(in_box(args, pt, rank, bounds));
    lemma_tied_word(m, args, list, t.at, t.wide, r, k);
    lemma_tied_word(m, args, table, t.of, t.wide, r, k);
    lemma_eval_words(
        m,
        args,
        pt,
        (sign, tied_word(list, t.at, t.wide)),
        (-sign, tied_word(table, t.of, t.wide)),
    );
    lemma_holds_at(m, args, tie_fact(list, table, t, sign), pt);
    lemma_mul_unary_negation(sign, word_at(m, args, table, table.each * r + t.of + k)->0);
}

/// Word `j` of every request of `list` is tied to a word of the same request in `table`.
spec fn follows(m: Mem, args: Args, list: RowTable, table: RowTable, j: int) -> bool {
    exists|t: Tie| #[trigger] follows_by(m, args, list, table, j, t)
}

/// It is tied to one of `tables`.
spec fn follows_one(m: Mem, args: Args, list: RowTable, tables: Seq<RowTable>, j: int) -> bool {
    exists|i: int| 0 <= i < tables.len() && #[trigger] follows(m, args, list, tables[i], j)
}

/// It is by the two facts of `t`.
spec fn follows_by(m: Mem, args: Args, list: RowTable, table: RowTable, j: int, t: Tie) -> bool {
    &&& holds(no_codecs(), m, args, IMap::empty(), tie_fact(list, table, t, 1), IMap::empty())
    &&& holds(no_codecs(), m, args, IMap::empty(), tie_fact(list, table, t, -1), IMap::empty())
    &&& t.at <= j < t.at + t.many
    &&& t.of + t.many <= table.each
    &&& t.wide || t.many == 1
}

/// Where a tie stands and the table's word is 0, so is that of the list.
proof fn lemma_follows_by(
    m: Mem,
    args: Args,
    list: RowTable,
    table: RowTable,
    t: Tie,
    r: int,
    j: int,
)
    requires
        follows_by(m, args, list, table, j, t),
        list.from == 0,
        table.from == 0,
        0 <= r < list.most,
        word_at(m, args, table, table.each * r + t.of + (j - t.at)) == Some(0int),
    ensures
        word_at(m, args, list, list.each * r + j) == Some(0int),
{
    let k = j - t.at;
    lemma_tie_fact(m, args, list, table, t, 1, (r, k));
    lemma_tie_fact(m, args, list, table, t, -1, (r, k));
    assert(list.each * r + t.at + k == list.each * r + j);
}

/// A word that is tied to a table which is 0 past the live requests is 0 there.
proof fn lemma_follows(m: Mem, args: Args, list: RowTable, table: RowTable, r: int, j: int)
    requires
        follows(m, args, list, table, j),
        zero_past_live(m, args, table),
        list.from == 0,
        table.from == 0,
        table.live == list.live,
        table.most == list.most,
        args.ints.contains_key(ParamId(list.live.0 as nat)),
        0 <= r,
        args.ints[ParamId(list.live.0 as nat)] <= r < list.most,
    ensures
        word_at(m, args, list, list.each * r + j) == Some(0int),
{
    reveal(zero_past_live);
    let live = args.ints[ParamId(list.live.0 as nat)];
    let t = choose|t: Tie| #[trigger] follows_by(m, args, list, table, j, t);
    let k = j - t.at;
    let (each, most) = (table.each as int, table.most as int);
    // Every word of such a request lies past the live ones.
    assert(0 <= each * r && each * live <= each * r && each * r + each <= each * most) by {
        lemma_mul_nonnegative(each, r);
        lemma_mul_inequality(live, r, each);
        lemma_mul_inequality(r + 1, most, each);
        lemma_mul_is_distributive_add_other_way(each, r, 1);
        lemma_mul_is_commutative(each, live);
        lemma_mul_is_commutative(each, r);
        lemma_mul_is_commutative(each, most);
    }
    let y = table.each * r + (t.of + k);
    assert(word_at(m, args, table, y) == Some(0int));
    assert(y == table.each * r + t.of + k);
    lemma_follows_by(m, args, list, table, t, r, j);
}

/// A list of which each word is tied to one of `tables` is 0 past the live requests where these
/// are.
proof fn lemma_zero_list(m: Mem, args: Args, list: RowTable, tables: Seq<RowTable>)
    requires
        list.from == 0,
        forall|i: int|
            0 <= i < tables.len() ==> (#[trigger] tables[i]).live == list.live && tables[i].most
                == list.most && tables[i].from == 0 && zero_past_live(m, args, tables[i]),
        forall|w: int| 0 <= w < list.each ==> #[trigger] follows_one(m, args, list, tables, w),
    ensures
        zero_past_live(m, args, list),
{
    reveal(zero_past_live);
    let live = ParamId(list.live.0 as nat);
    if args.ints.contains_key(live) {
        assert forall|x: int|
            0 <= x && list.each * args.ints[live] <= x < list.each
                * list.most implies #[trigger] word_at(m, args, list, x) == Some(0int) by {
            let each = list.each as int;
            lemma_mul_basics(list.most as int);
            assert(each > 0);
            let (r, w) = (x / each, x % each);
            // A word past the live requests is a word of a request past them.
            assert(x == each * r + w && 0 <= w < each && 0 <= r && args.ints[live] <= r < list.most)
                by {
                lemma_fundamental_div_mod(x, each);
                lemma_mod_bound(x, each);
                lemma_div_pos_is_pos(x, each);
                lemma_multiply_divide_lt(x, each, list.most as int);
                lemma_div_multiples_vanish(args.ints[live], each);
                lemma_div_is_ordered(each * args.ints[live], x, each);
            }
            assert(follows_one(m, args, list, tables, w));
            let i = choose|i: int|
                0 <= i < tables.len() && #[trigger] follows(m, args, list, tables[i], w);
            lemma_follows(m, args, list, tables[i], r, w);
        }
    }
}

/// Whether `f` is [`tie_fact`] of `t` with `sign`, 1 or -1.
fn is_tie_fact(f: &AssertData, list: &RowTable, table: &RowTable, t: Tie, sign: i64) -> (r: bool)
    requires
        sign == 1 || sign == -1,
    ensures
        r ==> f.den() == tie_fact(*list, *table, t, sign as int),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return false;
    };
    if !guards.is_empty() || conclusion.words.len() != 2 {
        return false;
    }
    let (a, b) = (&conclusion.words[0], &conclusion.words[1]);
    let named = a.0 == sign && b.0 == -sign && a.1.buffer.0 == list.buffer.0 && b.1.buffer.0
        == table.buffer.0 && same_kind(&a.1.kind, &list.kind) && same_kind(&b.1.kind, &table.kind)
        && is_linear(&conclusion.linear, 0, &[]);
    let r = named && if t.wide {
        *rank == 2 && bounds.len() == 2 && is_size(&bounds[0], list.most) && is_size(
            &bounds[1],
            t.many,
        )
    } else {
        *rank == 1 && bounds.len() == 1 && is_size(&bounds[0], list.most)
    } && is_tied_index(&a.1.index, list.each, t.at, t.wide) && is_tied_index(
        &b.1.index,
        table.each,
        t.of,
        t.wide,
    );
    proof {
        if r {
            reveal(AssertData::den);
            let want = tie_fact(*list, *table, t, sign as int);
            assert(linears_den(bounds@) =~= want->AllHold_bounds);
            assert(affines_den(guards@) =~= Seq::empty());
            assert(a.1.den() == tied_word(*list, t.at, t.wide));
            assert(b.1.den() == tied_word(*table, t.of, t.wide));
            assert(conclusion.den().words =~= want->AllHold_conclusion.words);
            assert(conclusion.den().linear.terms =~= Seq::empty());
        }
    }
    r
}

/// Whether `l` is `n`.
fn is_size(l: &LinearData, n: u64) -> (r: bool)
    ensures
        r ==> l.den() == size(n),
{
    let r = n <= 0x7fff_ffff_ffff_ffff && is_linear(l, n as i64, &[]);
    proof {
        if r {
            assert(l.den().terms =~= Seq::empty());
        }
    }
    r
}

/// Whether `l` is [`tied_index`].
fn is_tied_index(l: &LinearData, each: u64, from: u64, wide: bool) -> (r: bool)
    ensures
        r ==> l.den() == tied_index(each, from, wide),
{
    if each > 0x7fff_ffff_ffff_ffff || from > 0x7fff_ffff_ffff_ffff {
        return false;
    }
    if wide {
        let at = [(each as i64, VarData::Dim(0)), (1, VarData::Dim(1))];
        proof {
            assert(terms_den(at@) =~= tied_index(each, from, wide).terms);
        }
        is_linear(l, from as i64, &at)
    } else {
        let at = [(each as i64, VarData::Dim(0))];
        proof {
            assert(terms_den(at@) =~= tied_index(each, from, wide).terms);
        }
        is_linear(l, from as i64, &at)
    }
}

/// What the numbers of `f` say if it is a tie: nobody trusts this, [`is_tie_fact`] asks it.
fn guess(f: &AssertData) -> Option<Tie> {
    let AssertData::AllHold { rank, bounds, conclusion, .. } = f else {
        return None;
    };
    if conclusion.words.len() != 2 {
        return None;
    }
    let (at, of) = (conclusion.words[0].1.index.constant, conclusion.words[1].1.index.constant);
    let wide = *rank == 2 && bounds.len() == 2;
    let many = if wide {
        bounds[1].constant
    } else {
        1
    };
    if at < 0 || of < 0 || many < 0 {
        return None;
    }
    Some(Tie { at: at as u64, of: of as u64, many: many as u64, wide })
}

/// Whether the facts `all` tie word `j` of every request of `list` to `table`.
fn says_follows(all: &Vec<AssertData>, list: &RowTable, table: &RowTable, j: u64) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(asserts_den(all@), m, args) ==> follows(m, args, *list, *table, j as int),
{
    for a in 0..all.len() {
        let Some(t) = guess(&all[a]) else {
            continue;
        };
        if t.at > j || j - t.at >= t.many || t.of > table.each || t.many > table.each - t.of
            || !is_tie_fact(&all[a], list, table, t, 1) {
            continue;
        }
        if !t.wide && t.many != 1 {
            continue;
        }
        for b in 0..all.len()
            invariant
                a < all@.len(),
                all@[a as int].den() == tie_fact(*list, *table, t, 1),
                t.at <= j < t.at + t.many,
                t.of + t.many <= table.each,
                t.wide || t.many == 1,
        {
            if is_tie_fact(&all[b], list, table, t, -1) {
                proof {
                    assert forall|m: Mem, args: Args| #[trigger]
                        ints_hold(asserts_den(all@), m, args) implies follows(
                        m,
                        args,
                        *list,
                        *table,
                        j as int,
                    ) by {
                        let of = asserts_den(all@);
                        assert(of[a as int] == tie_fact(*list, *table, t, 1));
                        assert(of[b as int] == tie_fact(*list, *table, t, -1));
                        assert(follows_by(m, args, *list, *table, j as int, t));
                    }
                }
                return true;
            }
        }
    }
    false
}

/// Whether the facts `all` tie every word of `list` to one of `tables`, for the same requests.
pub(crate) fn says_list_follows(
    all: &Vec<AssertData>,
    list: &RowTable,
    tables: &Vec<RowTable>,
) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(asserts_den(all@), m, args) && (forall|i: int|
                0 <= i < tables@.len() ==> zero_past_live(m, args, #[trigger] tables@[i]))
                ==> zero_past_live(m, args, *list),
{
    if list.from != 0 {
        return false;
    }
    for i in 0..tables.len()
        invariant
            forall|k: int|
                0 <= k < i ==> (#[trigger] tables@[k]).live == list.live && tables@[k].most
                    == list.most && tables@[k].from == 0,
    {
        if tables[i].live.0 != list.live.0 || tables[i].most != list.most || tables[i].from != 0 {
            return false;
        }
    }
    let mut told: Vec<usize> = Vec::new();
    let mut j = 0u64;
    while j < list.each
        invariant
            j <= list.each,
            told@.len() == j,
            forall|w: int|
                #![trigger told@[w]]
                0 <= w < j ==> told@[w] < tables@.len() && forall|m: Mem, args: Args| #[trigger]
                    ints_hold(asserts_den(all@), m, args) ==> follows(
                        m,
                        args,
                        *list,
                        tables@[told@[w] as int],
                        w,
                    ),
        decreases list.each - j,
    {
        let mut found = None::<usize>;
        for i in 0..tables.len()
            invariant
                found matches Some(i) ==> i < tables@.len() && forall|m: Mem, args: Args|
                 #[trigger]
                    ints_hold(asserts_den(all@), m, args) ==> follows(
                        m,
                        args,
                        *list,
                        tables@[i as int],
                        j as int,
                    ),
        {
            if found.is_none() && says_follows(all, list, &tables[i], j) {
                found = Some(i);
            }
        }
        let Some(i) = found else {
            return false;
        };
        told.push(i);
        j += 1;
    }
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(asserts_den(all@), m, args) && (forall|i: int|
                0 <= i < tables@.len() ==> zero_past_live(
                    m,
                    args,
                    #[trigger] tables@[i],
                )) implies zero_past_live(m, args, *list) by {
            assert forall|w: int| 0 <= w < list.each implies #[trigger] follows_one(
                m,
                args,
                *list,
                tables@,
                w,
            ) by {
                assert(follows(m, args, *list, tables@[told@[w] as int], w));
            }
            lemma_zero_list(m, args, *list, tables@);
        }
    }
    true
}

/// Of each request, words `at ..` of the list are words `of ..` of the table: `many` of them on a
/// side that has a coordinate for them, and one on the other.
#[derive(Clone, Copy)]
pub(crate) struct WordTie {
    /// The first word in the list.
    pub at: u64,
    /// The first word in the table.
    pub of: u64,
    /// How far the coordinate goes; 1 where neither side has one.
    pub many: u64,
    /// Whether the word of the list moves with it.
    pub list_moves: bool,
    /// Whether that of the table does.
    pub table_moves: bool,
    /// Whether it is said of the live requests alone, or of all that the launch was captured for.
    pub live: bool,
}

/// The words behind the first that a side has, itself with them.
spec fn told_on(moves: bool, many: u64) -> int {
    if moves {
        many as int
    } else {
        1
    }
}

/// How many requests it is said of.
spec fn requests(list: RowTable, live: bool) -> Linear {
    if live {
        sum_of(0, seq![(1int, Var::Param(ParamId(list.live.0 as nat)))])
    } else {
        size(list.most)
    }
}

/// The fact that `sign` times (the word of the list less that of the table) is 0 or more for each
/// such request where `when` holds.
spec fn word_tie(
    list: RowTable,
    table: RowTable,
    t: WordTie,
    when: Seq<Affine>,
    sign: int,
) -> MemAssert {
    let wide = t.list_moves || t.table_moves;
    MemAssert::AllHold {
        rank: if wide {
            2
        } else {
            1
        },
        bounds: if wide {
            seq![requests(list, t.live), size(t.many)]
        } else {
            seq![requests(list, t.live)]
        },
        guards: when,
        conclusion: words_alone(
            seq![
                (sign, tied_word(list, t.at, t.list_moves)),
                (-sign, tied_word(table, t.of, t.table_moves)),
            ],
        ),
    }
}

/// Both words are words of the request: none is one of the next.
spec fn stays(list: RowTable, table: RowTable, t: WordTie) -> bool {
    &&& t.at + told_on(t.list_moves, t.many) <= list.each
    &&& t.of + told_on(t.table_moves, t.many) <= table.each
}

/// The same tie with its sides exchanged: `a <= b` and `b <= a` have their words in two orders.
spec fn turned(t: WordTie) -> WordTie {
    WordTie {
        at: t.of,
        of: t.at,
        many: t.many,
        list_moves: t.table_moves,
        table_moves: t.list_moves,
        live: t.live,
    }
}

/// `f` is that fact, whichever word it names first.
spec fn is_tie(
    f: MemAssert,
    list: RowTable,
    table: RowTable,
    t: WordTie,
    when: Seq<Affine>,
    sign: int,
) -> bool {
    f == word_tie(list, table, t, when, sign) || f == word_tie(table, list, turned(t), when, -sign)
}

/// Two of the facts say that the words are one: neither is less than the other.
spec fn says_tie(
    all: Seq<MemAssert>,
    list: RowTable,
    table: RowTable,
    t: WordTie,
    when: Seq<Affine>,
) -> bool {
    exists|a: int, b: int|
        0 <= a < all.len() && 0 <= b < all.len() && is_tie(
            #[trigger] all[a],
            list,
            table,
            t,
            when,
            1,
        ) && is_tie(#[trigger] all[b], list, table, t, when, -1)
}

/// **The facts `all` say that word `j` of a request in the list is a word of the same request in
/// the table**, where the facts' own condition holds.
pub(crate) closed spec fn is_told(
    all: Seq<MemAssert>,
    list: RowTable,
    table: RowTable,
    j: int,
) -> bool {
    list.from == 0 && table.from == 0 && list.live.0 == table.live.0 && exists|
        t: WordTie,
        when: Seq<Affine>,
    |
        {
            &&& #[trigger] says_tie(all, list, table, t, when)
            &&& stays(list, table, t)
            &&& t.at <= j < t.at + told_on(t.list_moves, t.many)
        }
}

/// Whether `bounds` are those of [`word_tie`].
fn are_requests(bounds: &Vec<LinearData>, list: &RowTable, t: &WordTie) -> (r: bool)
    ensures
        r ==> linears_den(bounds@) == if t.list_moves || t.table_moves {
            seq![requests(*list, t.live), size(t.many)]
        } else {
            seq![requests(*list, t.live)]
        },
{
    let wide = t.list_moves || t.table_moves;
    if bounds.len() != if wide {
        2
    } else {
        1
    } {
        return false;
    }
    let live = [(1i64, VarData::Param(ParamIx(list.live.0)))];
    let over = if t.live {
        is_linear(&bounds[0], 0, &live)
    } else {
        is_size(&bounds[0], list.most)
    };
    let r = over && (!wide || is_size(&bounds[1], t.many));
    proof {
        if r {
            assert(terms_den(live@) =~= requests(*list, true).terms);
            assert(linears_den(bounds@) =~= if wide {
                seq![requests(*list, t.live), size(t.many)]
            } else {
                seq![requests(*list, t.live)]
            });
        }
    }
    r
}

/// Whether `w` is `sign` times the word of `t` that a tie names.
fn is_side(w: &(i64, WordData), sign: i64, t: &RowTable, from: u64, moves: bool) -> (r: bool)
    ensures
        r ==> w.0 == sign && w.1.den() == tied_word(*t, from, moves),
{
    w.0 == sign && w.1.buffer.0 == t.buffer.0 && same_kind(&w.1.kind, &t.kind) && is_tied_index(
        &w.1.index,
        t.each,
        from,
        moves,
    )
}

/// Whether `f` is [`word_tie`] of `t` with `sign`, 1 or -1.
fn is_word_tie(f: &AssertData, list: &RowTable, table: &RowTable, t: &WordTie, sign: i64) -> (r:
    bool)
    requires
        sign == 1 || sign == -1,
    ensures
        r ==> f is AllHold && f.den() == word_tie(
            *list,
            *table,
            *t,
            affines_den(f->AllHold_guards@),
            sign as int,
        ),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return false;
    };
    if *rank != if t.list_moves || t.table_moves {
        2
    } else {
        1
    } || conclusion.words.len() != 2 || !are_requests(bounds, list, t) || !is_linear(
        &conclusion.linear,
        0,
        &[],
    ) {
        return false;
    }
    let r = is_side(&conclusion.words[0], sign, list, t.at, t.list_moves) && is_side(
        &conclusion.words[1],
        -sign,
        table,
        t.of,
        t.table_moves,
    );
    proof {
        if r {
            reveal(AssertData::den);
            let want = word_tie(*list, *table, *t, affines_den(guards@), sign as int);
            assert(conclusion.den().words =~= want->AllHold_conclusion.words);
            assert(conclusion.den().linear.terms =~= Seq::empty());
        }
    }
    r
}

/// Whether one of the coordinates of `l` behind the first moves it by 1.
fn moves(l: &LinearData) -> bool {
    for i in 0..l.terms.len() {
        if l.terms[i].0 == 1 && matches!(l.terms[i].1, VarData::Dim(1)) {
            return true;
        }
    }
    false
}

/// Whether `f` is that fact, whichever word it names first.
fn is_tie_of(f: &AssertData, list: &RowTable, table: &RowTable, t: &WordTie, sign: i64) -> (r: bool)
    requires
        sign == 1 || sign == -1,
    ensures
        r ==> f is AllHold && is_tie(
            f.den(),
            *list,
            *table,
            *t,
            affines_den(f->AllHold_guards@),
            sign as int,
        ),
{
    is_word_tie(f, list, table, t, sign) || is_word_tie(f, table, list, &exchange(t), -sign)
}

/// [`turned`].
fn exchange(t: &WordTie) -> (r: WordTie)
    ensures
        r == turned(*t),
{
    WordTie {
        at: t.of,
        of: t.at,
        many: t.many,
        list_moves: t.table_moves,
        table_moves: t.list_moves,
        live: t.live,
    }
}

/// What the numbers of `f` say if it is such a fact: nobody trusts this, [`is_tie_of`] asks it.
fn guess_tie(f: &AssertData, list: &BufferIx) -> Option<WordTie> {
    let AssertData::AllHold { bounds, conclusion, .. } = f else {
        return None;
    };
    if conclusion.words.len() != 2 || bounds.len() == 0 {
        return None;
    }
    let (first, second) = (&conclusion.words[0].1, &conclusion.words[1].1);
    let many = if bounds.len() == 2 {
        bounds[1].constant
    } else {
        1
    };
    if first.index.constant < 0 || second.index.constant < 0 || many < 0 {
        return None;
    }
    let t = WordTie {
        at: first.index.constant as u64,
        of: second.index.constant as u64,
        many: many as u64,
        list_moves: moves(&first.index),
        table_moves: moves(&second.index),
        live: bounds[0].terms.len() != 0,
    };
    Some(
        if first.buffer.0 == list.0 {
            t
        } else {
            exchange(&t)
        },
    )
}

/// Whether `many` words from `from` on, or one where nothing moves, are words of a request that has
/// `each`.
fn fit(from: u64, each: u64, moves: bool, many: u64) -> (r: bool)
    ensures
        r == (from + told_on(moves, many) <= each),
{
    let n = if moves {
        many
    } else {
        1
    };
    from <= each && n <= each - from
}

/// Whether the facts `all` say that word `j` of a request in `list` is one of the same request in
/// `table`.
pub(crate) fn tells(all: &Vec<AssertData>, list: &RowTable, table: &RowTable, j: u64) -> (r: bool)
    ensures
        r ==> is_told(asserts_den(all@), *list, *table, j as int),
{
    if list.from != 0 || table.from != 0 || list.live.0 != table.live.0 {
        return false;
    }
    for a in 0..all.len()
        invariant
            list.from == 0 && table.from == 0 && list.live.0 == table.live.0,
    {
        let Some(t) = guess_tie(&all[a], &list.buffer) else {
            continue;
        };
        if !fit(t.at, list.each, t.list_moves, t.many) || !fit(
            t.of,
            table.each,
            t.table_moves,
            t.many,
        ) || j < t.at || !fit(
            j - t.at,
            if t.list_moves {
                t.many
            } else {
                1
            },
            false,
            1,
        ) || !is_tie_of(&all[a], list, table, &t, 1) {
            continue;
        }
        let AssertData::AllHold { guards: when, .. } = &all[a] else {
            continue;
        };
        for b in 0..all.len()
            invariant
                a < all@.len(),
                list.from == 0 && table.from == 0 && list.live.0 == table.live.0,
                is_tie(all@[a as int].den(), *list, *table, t, affines_den(when@), 1),
                stays(*list, *table, t),
                t.at <= j < t.at + told_on(t.list_moves, t.many),
        {
            let AssertData::AllHold { guards, .. } = &all[b] else {
                continue;
            };
            if affines_eq(when, guards) && is_tie_of(&all[b], list, table, &t, -1) {
                proof {
                    let (of, w) = (asserts_den(all@), affines_den(when@));
                    assert(is_tie(of[a as int], *list, *table, t, w, 1));
                    assert(is_tie(of[b as int], *list, *table, t, w, -1));
                    assert(says_tie(of, *list, *table, t, w));
                }
                return true;
            }
        }
    }
    false
}

} // verus!
