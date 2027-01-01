//! **That every row's experts are integers** (`knows_ids`, `check_ids`): what the list of V4's
//! tiles needs of them (`crate::proofs::experts::tile_calls`), since it is made over all rows of a
//! step, those too that no item has. The walk's operand says it of a node's rows alone, so it is
//! asked of the module's own notes. Two can have made the numbers:
//! - **a choice of experts** ([`LoweringNote::Experts`]): on every chip and in every row it gives
//!   numbers of experts, whatever it was given;
//! - **the table of names** ([`LoweringNote::LookedUpInWords`]): in every row with a token it gives
//!   the low word of a pair of the table, an integer whatever the table has. Every row has a token
//!   where a node before gives them (`are_tokens`), and the table is an argument of the program.
//!
//! Experts from anywhere else are refused.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::facts::alike::{expert_at, lemma_experts_at};
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::{are_tokens, lemma_unit, HeldAgainst};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::tokens_in_every_row;
use super::unit::SeenAs;
use crate::builder::same_element;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, ops::*, unit::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*,
    experts::int_tables::{fits, past_i32},
    feed::*,
    indices::lemma_two,
    low_words::takes_low_words,
    module::input,
    rows::*,
    stored::is_argument,
};
use vstd::prelude::*;

verus! {

/// **In every run that happened each of `chosen` experts of each of `rows` rows is an integer**, on
/// every chip: of a row that no item has, too.
#[verifier::opaque]
pub(crate) open spec fn knows_ids(u: Lowered, ids: HloMeaning, (rows, chosen): (int, int)) -> bool {
    forall|r: ProgramLaunch, c: int, i: int, j: int|
        #![trigger cell(ids(u.start(r)), c, i, j)]
        u.happened(r) && 0 <= c < u.p.chips && 0 <= i < rows && 0 <= j < chosen ==> {
            let n = cell(ids(u.start(r)), c, i, j);
            n is Int && fits(n->Int_0)
        }
}

/// What the check gives: node `b` may take it for granted.
#[verifier::opaque]
pub(crate) open spec fn ids_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    ids: HloMeaning,
    of: (int, int),
) -> bool {
    forall|u: Lowered| #[trigger] h.given(u, asks, b) ==> knows_ids(u, ids, of)
}

// ---------------------------------------------------------------- A choice of experts
/// A choice's numbers are.
proof fn lemma_of_a_choice(h: HeldAgainst, u: Lowered, n: LoweringNote)
    requires
        h.is_unit(u) && n.holds(h.f.values()) && has_types(h.f.values()) && n is Experts,
        h.f.values().chips == h.f.it().chips,
    ensures
        knows_ids(
            u,
            (h.f.values().m)(n->Experts_value),
            (n->Experts_rows as int, n->Experts_words@[1] as int),
        ),
{
    let (f, v, chosen) = (h.f.values(), n->Experts_value, n->Experts_words@[1]);
    reveal(knows_ids);
    lemma_unit(h, u);
    assert forall|r: ProgramLaunch, c: int, i: int, j: int|
        #![trigger cell((f.m)(v)(u.start(r)), c, i, j)]
        u.happened(r) && 0 <= c < u.p.chips && 0 <= i < n->Experts_rows && 0 <= j < chosen implies {
        let q = cell((f.m)(v)(u.start(r)), c, i, j);
        q is Int && fits(q->Int_0)
    } by {
        let w = u.start(r);
        assert(w.chips == u.p.chips && is_own(w.own)) by {
            reveal(world);
            reveal(Lowered::happened);
        }
        lemma_experts_at(f, n, w, (c, i), (j, j));
        lemma_two(n->Experts_rows, chosen, i, j);
        reveal(LoweringNote::holds);
        assert((f.m)(v)(w).ty == f.ty(v)) by {
            reveal(has_types);
        }
        assert(expert_at(f, n, w, (c, i), j) == cell((f.m)(v)(w), c, i, j));
    }
}

// ---------------------------------------------------------------- The table of names
/// The table lies whole on every chip, as an argument of the program.
#[verifier::opaque]
spec fn is_given_whole(u: Lowered, x: HloMeaning, ty: Ty) -> bool {
    forall|c: int| 0 <= c < u.p.chips ==> #[trigger] is_given_on(u, x, ty, c)
}

/// On this chip it does.
spec fn is_given_on(u: Lowered, x: HloMeaning, ty: Ty, c: int) -> bool {
    exists|t: int, v: int| #[trigger] is_argument(u.p, (t, v), ty, c) && x == input(v, ty)
}

/// The names that such a table has are, where every row has a token.
proof fn lemma_of_the_names(h: HeldAgainst, u: Lowered, (n, j): (LoweringNote, int), vocab: int)
    requires
        h.is_unit(u) && n.holds(h.f.values()) && has_types(h.f.values()) && n is LookedUpInWords,
        n->LookedUpInWords_places == 1 && vocab <= n->LookedUpInWords_entries,
        are_tokens(u, j, vocab) && u.nodes[j].m == (h.f.values().m)(n->LookedUpInWords_numbers),
        h.f.values().ty(n->LookedUpInWords_numbers) == (Ty {
            element: Element::I32,
            shape: seq![n->LookedUpInWords_rows, 1],
        }),
        h.f.values().ty(n->LookedUpInWords_table).element is I32,
        h.f.values().ty(n->LookedUpInWords_table).shape == seq![
            n->LookedUpInWords_entries,
            (2 * n->LookedUpInWords_width) as u64,
        ],
        2 * n->LookedUpInWords_width <= u64::MAX,
        is_given_whole(
            u,
            (h.f.values().m)(n->LookedUpInWords_table),
            h.f.values().ty(n->LookedUpInWords_table),
        ),
    ensures
        knows_ids(
            u,
            (h.f.values().m)(n->LookedUpInWords_value),
            (n->LookedUpInWords_rows as int, n->LookedUpInWords_width as int),
        ),
{
    let f = h.f.values();
    let (rows, width, entries) = (
        n->LookedUpInWords_rows,
        n->LookedUpInWords_width,
        n->LookedUpInWords_entries,
    );
    let (numbers, table, out) = (
        (f.m)(n->LookedUpInWords_numbers),
        (f.m)(n->LookedUpInWords_table),
        (f.m)(n->LookedUpInWords_value),
    );
    let ty = f.ty(n->LookedUpInWords_table);
    reveal(knows_ids);
    lemma_unit(h, u);
    assert(takes_low_words(
        out,
        numbers,
        table,
        crate::proofs::lookup::LookupSizes { rows, places: 1, entries, width },
    ) && f.has(n->LookedUpInWords_numbers)) by {
        reveal(LoweringNote::holds);
    }
    assert(typed_as(numbers, Ty { element: Element::I32, shape: seq![rows, 1] })) by {
        reveal(typed_as);
        reveal(has_types);
    }
    assert(tokens_in_every_row(u, numbers, vocab, rows as int)) by {
        reveal(are_tokens);
    }
    assert forall|r: ProgramLaunch, c: int, i: int, q: int|
        #![trigger cell(out(u.start(r)), c, i, q)]
        u.happened(r) && 0 <= c < u.p.chips && 0 <= i < rows && 0 <= q < width implies {
        let x = cell(out(u.start(r)), c, i, q);
        x is Int && fits(x->Int_0)
    } by {
        let w = u.start(r);
        assert(w.chips == u.p.chips) by {
            reveal(world);
        }
        let k = cell(numbers(w), c, i, 0)->Int_0;
        assert(cell(numbers(w), c, i, 0) is Int && 0 <= k < vocab) by {
            reveal(tokens_in_every_row);
        }
        assert(cell(out(w), c, i, 0 * width + q) == cell(table(w), c, k, 2 * q)) by {
            reveal(takes_low_words);
        }
        assert(is_given_on(u, table, ty, c)) by {
            reveal(is_given_whole);
        }
        let (t, v) = choose|t: int, v: int| #[trigger]
            is_argument(u.p, (t, v), ty, c) && table == input(v, ty);
        assert(inside(ty.shape, seq![k, 2 * q])) by {
            reveal(inside);
        }
        lemma_argument_is_integer(u, r, (t, v), (ty, c), seq![k, 2 * q]);
    }
}

/// **A choice by this note is what the node takes for granted.**
proof fn lemma_choice_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    b: int,
    n: LoweringNote,
    (ids, of): (Val, (u64, u64)),
)
    requires
        n.holds(h.f.values()) && has_types(h.f.values()) && n is Experts,
        h.f.values().chips == h.f.it().chips && n->Experts_value == ids,
        n->Experts_rows == of.0 && n->Experts_words@[1] == of.1,
    ensures
        ids_right(h, asks, b, (h.f.values().m)(ids), (of.0 as int, of.1 as int)),
{
    let m = (h.f.values().m)(ids);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies knows_ids(
        u,
        m,
        (of.0 as int, of.1 as int),
    ) by {
        reveal(HeldAgainst::given);
        lemma_of_a_choice(h, u, n);
    }
    reveal(ids_right);
}

/// **So are the names by this note**, where node `j` before `b` gives the tokens.
proof fn lemma_names_right(
    h: HeldAgainst,
    asks: Seq<PortAsked>,
    (b, j): (int, int),
    n: LoweringNote,
    (ids, of): (Val, (u64, u64)),
    vocab: int,
)
    requires
        n.holds(h.f.values()) && has_types(h.f.values()) && n is LookedUpInWords,
        n->LookedUpInWords_value == ids && n->LookedUpInWords_rows == of.0
            && n->LookedUpInWords_width == of.1,
        n->LookedUpInWords_places == 1 && vocab <= n->LookedUpInWords_entries,
        0 <= j < b <= h.who.nodes@.len() && h.tokens_of(j) == Some(vocab),
        ({
            let at = h.who.nodes@[j].at;
            at.value == n->LookedUpInWords_numbers && at.bits_of is None && at.of is Itself
        }),
        h.f.values().ty(n->LookedUpInWords_numbers) == (Ty {
            element: Element::I32,
            shape: seq![of.0, 1],
        }),
        2 * of.1 <= u64::MAX && h.f.values().ty(n->LookedUpInWords_table) == (Ty {
            element: Element::I32,
            shape: seq![n->LookedUpInWords_entries, (2 * of.1) as u64],
        }),
        forall|u: Lowered| #[trigger]
            h.is_unit(u) ==> is_given_whole(
                u,
                (h.f.values().m)(n->LookedUpInWords_table),
                h.f.values().ty(n->LookedUpInWords_table),
            ),
    ensures
        ids_right(h, asks, b, (h.f.values().m)(ids), (of.0 as int, of.1 as int)),
{
    let m = (h.f.values().m)(ids);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies knows_ids(
        u,
        m,
        (of.0 as int, of.1 as int),
    ) by {
        reveal(HeldAgainst::given);
        lemma_unit(h, u);
        assert(are_tokens(u, j, h.tokens_of(j)->0));
        lemma_of_the_names(h, u, (n, j), vocab);
    }
    reveal(ids_right);
}

// ---------------------------------------------------------------- The check
/// The number of a node before `b` that gives tokens of `vocab`, as value `v`, if there is one.
fn tokens_by(x: NodesAsked<'_>, b: usize, v: Val) -> (r: Option<(usize, u64)>)
    requires
        x.right() && b <= x.who.nodes@.len(),
    ensures
        r matches Some((j, vocab)) ==> {
            let at = x.who.nodes@[j as int].at;
            &&& j < b && x.held().tokens_of(j as int) == Some(vocab as int)
            &&& at.value == v && at.bits_of is None && at.of is Itself
        },
{
    let notes = x.f.notes();
    let mut j: usize = 0;
    while j < b
        invariant
            x.right() && b <= x.who.nodes@.len() && j <= b && notes@ == x.f.noted(),
        decreases b - j,
    {
        let own = &x.who.nodes[j];
        if own.note < notes.len() && own.at.value.0 == v.0 && own.at.bits_of.is_none() {
            if let (SeenAs::Itself, LoweringNote::Fed { words, .. }) = (
                &own.at.of,
                &notes[own.note],
            ) {
                if words.len() == 1 {
                    return Some((j, words[0]));
                }
            }
        }
        j += 1;
    }
    None
}

/// Whether value `v` is an argument of the program that lies whole on every chip.
fn is_whole_everywhere(x: NodesAsked<'_>, v: Val) -> (r: bool)
    requires
        x.right() && x.f.values().has(v),
    ensures
        r ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> is_given_whole(u, (x.f.values().m)(v), x.f.values().ty(v)),
{
    let chips = x.f.module().chips;
    let mut c: u64 = 0;
    while c < chips
        invariant
            x.right() && c <= chips && chips == x.f.it().chips && x.f.values().has(v),
            forall|u: Lowered, k: int|
                x.held().is_unit(u) && 0 <= k < c ==> #[trigger] is_given_on(
                    u,
                    (x.f.values().m)(v),
                    x.f.values().ty(v),
                    k,
                ),
        decreases chips - c,
    {
        let Some(t) = x.steps.argument(v, c) else {
            return false;
        };
        proof {
            let ghost ty = x.steps.it().program().takes[t as int].array.ty;
            assert forall|u: Lowered| x.held().is_unit(u) implies #[trigger] is_given_on(
                u,
                (x.f.values().m)(v),
                x.f.values().ty(v),
                c as int,
            ) by {
                assert(u.p == x.f.it().program()) by {
                    reveal(HeldAgainst::is_unit);
                }
                lemma_has_types(x.steps);
                assert((x.f.values().m)(v) == input(v.0 as int, ty));
                let w = arbitrary::<crate::meaning::RunStart>();
                assert((x.f.values().m)(v)(w).ty == x.f.values().ty(v)) by {
                    reveal(has_types);
                }
                assert(is_argument(u.p, (t as int, v.0 as int), ty, c as int));
            }
        }
        c += 1;
    }
    proof {
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies is_given_whole(
            u,
            (x.f.values().m)(v),
            x.f.values().ty(v),
        ) by {
            lemma_unit(x.held(), u);
            reveal(is_given_whole);
        }
    }
    true
}

/// **Whether every row's experts `ids` are integers**, by the note that made them; `of`: how many
/// rows, and how many experts each has.
///
/// # Errors
/// Numbers that no such note has made, for other sizes, or by a token that no node gives to every
/// row.
pub(crate) fn check_ids(
    x: NodesAsked<'_>,
    b: usize,
    ids: Val,
    of: (u64, u64),
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r is Ok ==> ids_right(
            x.held(),
            asks@,
            b as int,
            (x.f.values().m)(ids),
            (of.0 as int, of.1 as int),
        ),
{
    let (rows, chosen) = of;
    let notes = x.f.notes();
    let mut n: usize = 0;
    while n < notes.len()
        invariant
            x.right() && b < x.who.nodes@.len() && n <= notes@.len() && notes@ == x.f.noted(),
            of == (rows, chosen),
            all_hold(notes@, x.f.values()) && x.f.values().chips == x.f.it().chips,
        decreases notes@.len() - n,
    {
        proof {
            reveal(all_hold);
            assert(notes@[n as int].holds(x.f.values()));
            lemma_has_types(x.steps);
        }
        match &notes[n] {
            LoweringNote::Experts { words, rows: own, value, .. } if value.0 == ids.0 => {
                if *own != rows || words.len() < 2 || words[1] != chosen {
                    return Err("a choice of experts of other sizes");
                }
                proof {
                    let note = notes@[n as int];
                    assert(*value == ids && note->Experts_value == *value);
                    lemma_choice_right(x.held(), asks@, b as int, note, (ids, of));
                }
                return Ok(());
            },
            LoweringNote::LookedUpInWords {
                places,
                entries,
                width,
                rows: own,
                numbers,
                table,
                value,
                ..
            } if value.0 == ids.0 => {
                if *own != rows || *places != 1 || *width != chosen || *width > u64::MAX / 2 {
                    return Err("names of experts of other sizes");
                }
                let Some((j, vocab)) = tokens_by(x, b, *numbers) else {
                    return Err("names of experts by numbers that are no fed tokens");
                };
                proof {
                    reveal(LoweringNote::holds);
                }
                if vocab > *entries || !is_whole_everywhere(x, *table) {
                    return Err("a table of names with too few rows, or that is no argument");
                }
                let (Some(by), Some(names)) = (x.steps.ty(*numbers), x.steps.ty(*table)) else {
                    return Err("names of experts of a value that the module has not");
                };
                if !same_element(by.element, Element::I32) || !same_element(
                    names.element,
                    Element::I32,
                ) || !crate::builder::same_shape(&by.shape, &[rows, 1])
                    || !crate::builder::same_shape(&names.shape, &[*entries, 2 * *width]) {
                    return Err("names of experts in other types");
                }
                proof {
                    let note = notes@[n as int];
                    assert(*value == ids && note->LookedUpInWords_value == *value);
                    assert([rows, 1u64]@ =~= seq![rows, 1]);
                    assert([*entries, (2 * *width) as u64]@ =~= seq![
                        *entries,
                        (2 * *width) as u64,
                    ]);
                    lemma_names_right(
                        x.held(),
                        asks@,
                        (b as int, j as int),
                        note,
                        (ids, of),
                        vocab as int,
                    );
                }
                return Ok(());
            },
            _ => {},
        }
        n += 1;
    }
    Err("experts that no choice and no table of names has made")
}

} // verus!
