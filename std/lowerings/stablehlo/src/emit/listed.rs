//! **The places of the entries that a row takes** ([`listed`]), from the truths that the choice
//! leaves, one word a page ([`super::chosen`]): for a reader that fetches or unpacks those entries
//! alone. It counts twice, over the pages and then inside a page, and needs no sort and nothing of
//! another chip.
//!
//! **It leans on a bound that it does not check: at most `most` bits are set in a row.** The choice
//! takes no more. Were there more, the list would have the first `most` of them, and the others
//! would be read by nobody, without a word. So the promise (`lists_the_taken`) is of rows alone
//! that have no more, and whoever reads the list has to know it of them.
use super::chosen::opened;
#[cfg(verus_keep_ghost)]
use crate::builder::{alike, lengths_left, sliced_from, together};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{fronts::lines::*, places_by_counts::*, places_of_truths::*, truth_words::*};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

#[cfg(test)]
mod tests;

verus! {

/// The entries of a page, a bit of its word each.
const PAGE: u64 = 32;

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "taken-places", why })
}

/// **The places of the true bits of each row of `words`**, `[rows, pages]` in u32, where bit `i` of
/// word `p` is place `32 p + i`: `[rows, most]` in i32, rising, and -1 behind the last.
///
/// Place `j` of the list is on the page behind as many whole pages as have, with those before them,
/// at most `j` set. On the page it is behind as many bits as have too few set in the same way. What
/// the page has is picked by a product, since a fetch of single numbers is dear on a chip: each
/// page that is passed adds what the next one has more, so one comparison picks it. **All of it is
/// exact:** the factors are whole numbers from -32 to 32, which a bf16 has, and the sums stay below
/// 2^20.
///
/// # Errors
/// Words that are no such rows, or more entries than an i32 counts here.
pub fn listed(b: &mut ModuleBuilder, words: Val, most: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let shape = old(b).type_of(words).shape;
            let sizes = (shape[0], shape[1], most);
            old(b).wf() ==> (r matches Ok(v) ==> {
                &&& old(b).has(words) && old(b).type_of(words) == (Ty {
                    element: Element::U32,
                    shape: seq![sizes.0, sizes.1],
                })
                &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                    element: Element::I32,
                    shape: seq![sizes.0, most],
                })
                &&& lists_the_taken((old(b).m(words), final(b).m(v)), sizes)
                &&& counts_are_exact(old(b).m(words), sizes)
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(words) {
        return refuse("a value that the module does not have");
    }
    let shape = slice_to_vec(b.shape(words));
    if shape.len() != 2 || shape[1] < 2 || shape[1] > 0x8000 || most == 0 || most > 0x10_0000 {
        return refuse("no rows of two words or more, or more places than are counted exactly");
    }
    let (rows, pages) = (shape[0], shape[1]);
    let ghost (right, m_words) = (b.wf(), b.m(words));
    let on = opened(b, words)?;
    proof {
        assert([rows, pages, PAGE]@ =~= seq![rows, pages, 32u64]);
        assert(seq![rows, pages, 32u64].len() != seq![rows, (pages * 32) as u64].len());
    }
    let on = b.reshape(on, &[rows, pages, PAGE])?;
    assert(right ==> b.m(on) == pages_by(m_words, (rows, pages)));
    let (upto, per, behind) = counted(b, on, rows, pages, Ghost(m_words))?;
    let passed = passed(b, behind, (rows, pages, most), Ghost(m_words))?;
    let adds = added_by_each(b, (upto, per), (rows, pages), Ghost(m_words))?;
    proof {
        lemma_got_type(rows, most, pages, 34);
        assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize] && [2usize]@ =~= seq![
            2usize,
        ]);
    }
    let got = b.dot(passed, adds, (&[0], &[0]), (&[2], &[1]), Element::F32)?;
    assert(right ==> b.has_as(
        got,
        deep_of(Element::F32, rows, most, 34),
        got_by(m_words, (rows, pages, most)),
    ));
    let first = b.slice(upto, 1, 0, 1)?;
    proof {
        assert(seq![rows, pages, 32u64].update(1, 1u64) =~= seq![rows, 1u64, 32u64]);
        assert([rows, PAGE]@ =~= seq![rows, 32u64]);
        assert(seq![rows, 1u64, 32u64].len() != seq![rows, 32u64].len());
    }
    let first = b.reshape(first, &[rows, PAGE])?;
    assert(right ==> b.has_as(
        first,
        long_of(Element::F32, rows, 32),
        first_by(m_words, (rows, pages)),
    ));
    let list = placed(b, (got, first), (rows, most), pages)?;
    proof {
        if right {
            assert(b.m(list) == listed_by(m_words, (rows, pages, most)));
            lemma_listed(m_words, (rows, pages, most));
        }
    }
    Ok(list)
}

/// Each page that place `j` of the list passes, `[rows, most, pages]`: one that has with all before
/// it at most `j` true.
fn passed(
    b: &mut ModuleBuilder,
    behind: Val,
    (rows, pages, most): (u64, u64, u64),
    words: Ghost<HloMeaning>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(
            behind,
            long_of(Element::F32, rows, pages),
            behind_by(words@, (rows, pages)),
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            deep_of(Element::Bf16, rows, most, pages),
            passed_by(words@, (rows, pages, most)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let every = [rows, most, pages];
    proof {
        assert(every@ =~= seq![rows, most, pages] && [0usize, 2usize]@ =~= seq![0usize, 2usize]);
    }
    let wanted = numbers(b, &every, 1)?;
    let ends = b.broadcast(behind, &every, &[0, 2])?;
    let passed = b.compare(Order::Le, ends, wanted)?;
    b.convert(passed, Element::Bf16)
}

/// What each page adds to a place that passes it, `[rows, pages, 34]`: how much more each count of
/// the next page is than its own, how many it has, and 1.
fn added_by_each(
    b: &mut ModuleBuilder,
    (upto, per): (Val, Val),
    (rows, pages): (u64, u64),
    words: Ghost<HloMeaning>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && 2 <= pages && old(b).has_as(
            upto,
            deep_of(Element::F32, rows, pages, 32),
            upto_by(words@, (rows, pages)),
        ) && old(b).has_as(per, long_of(Element::F32, rows, pages), per_by(words@, (rows, pages)))
            ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            deep_of(Element::Bf16, rows, pages, 34),
            adds_by(words@, (rows, pages)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost right = b.wf() && 2 <= pages && b.has_as(
        upto,
        deep_of(Element::F32, rows, pages, 32),
        upto_by(words@, (rows, pages)),
    ) && b.has_as(per, long_of(Element::F32, rows, pages), per_by(words@, (rows, pages)));
    let none = b.constant(Number::Int(0), Element::F32, &[rows, 1, PAGE])?;
    let later = b.slice(upto, 1, 1, pages)?;
    proof {
        let to = deep_of(Element::F32, rows, pages, 32);
        assert([rows, 1u64, PAGE]@ =~= seq![rows, 1u64, 32u64]);
        if right {
            assert(to.shape.update(1, (pages - 1) as u64) =~= seq![
                rows,
                (pages - 1) as u64,
                32u64,
            ]);
            lemma_joined_type(b.type_of(later), b.type_of(none), 1, to);
            assert([later, none]@.map_values(|p: Val| b.type_of(p)) =~= seq![
                b.type_of(later),
                b.type_of(none),
            ]);
            assert([later, none]@.map_values(|p: Val| b.m(p)) =~= seq![b.m(later), b.m(none)]);
        }
    }
    let next = b.concatenate(&[later, none], 1)?;
    let more = b.binary(BinaryOperation::Subtract, next, upto)?;
    assert(right ==> b.has_as(
        more,
        deep_of(Element::F32, rows, pages, 32),
        more_by(words@, (rows, pages)),
    ));
    let single = [rows, pages, 1];
    proof {
        assert(single@ =~= seq![rows, pages, 1u64]);
        assert(seq![rows, pages].len() != seq![rows, pages, 1u64].len());
    }
    let per = b.reshape(per, &single)?;
    let one = b.constant(Number::Int(1), Element::F32, &single)?;
    proof {
        let to = deep_of(Element::F32, rows, pages, 34);
        if right {
            lemma_three_joined(b.type_of(more), b.type_of(per), b.type_of(one), to);
            assert([more, per, one]@.map_values(|p: Val| b.type_of(p)) =~= seq![
                b.type_of(more),
                b.type_of(per),
                b.type_of(one),
            ]);
            assert([more, per, one]@.map_values(|p: Val| b.m(p)) =~= seq![
                b.m(more),
                b.m(per),
                b.m(one),
            ]);
        }
    }
    let adds = b.concatenate(&[more, per, one], 2)?;
    b.convert(adds, Element::Bf16)
}

/// The type of two parts that lie one behind the other.
proof fn lemma_joined_type(x: Ty, y: Ty, dim: int, to: Ty)
    requires
        x.shape.len() == 3 && 0 <= dim < 3 && to.element == x.element,
        to.shape =~= x.shape.update(dim, to.shape[dim]),
        to.shape[dim] == x.shape[dim] + y.shape[dim],
    ensures
        ({
            let tys = seq![x, y];
            Ty {
                element: tys[0].element,
                shape: tys[0].shape.update(dim, together(tys, dim) as u64),
            } == to
        }),
{
    reveal_with_fuel(together, 3);
    assert(seq![x, y].drop_last() =~= seq![x]);
    assert(seq![x].drop_last() =~= Seq::<Ty>::empty());
}

/// And of three, along the last of three dimensions.
proof fn lemma_three_joined(x: Ty, y: Ty, z: Ty, to: Ty)
    requires
        x.shape.len() == 3 && to.element == x.element,
        to.shape =~= x.shape.update(2, to.shape[2]),
        to.shape[2] == x.shape[2] + y.shape[2] + z.shape[2],
    ensures
        ({
            let tys = seq![x, y, z];
            Ty { element: tys[0].element, shape: tys[0].shape.update(2, together(tys, 2) as u64) }
                == to
        }),
{
    reveal_with_fuel(together, 4);
    assert(seq![x, y, z].drop_last() =~= seq![x, y]);
    assert(seq![x, y].drop_last() =~= seq![x]);
    assert(seq![x].drop_last() =~= Seq::<Ty>::empty());
}

/// The type of the products row by row.
proof fn lemma_got_type(r: u64, m: u64, g: u64, n: u64)
    ensures
        ({
            let (a, b, first) = (seq![r, m, g], seq![r, g, n], seq![0usize]);
            lengths(a, first) + lengths_left(a, first + seq![2usize]) + lengths_left(
                b,
                first + seq![1usize],
            ) == seq![r, m, n]
        }),
{
    let (a, b, first) = (seq![r, m, g], seq![r, g, n], seq![0usize]);
    lemma_lines_of_both(0, 0, 0, 0);
    assert(lengths(a, first) =~= seq![r]);
    assert(lengths_left(a, first + seq![2usize]) =~= seq![m]);
    assert(lengths_left(b, first + seq![1usize]) =~= seq![n]);
    assert(seq![r] + seq![m] + seq![n] =~= seq![r, m, n]);
}

/// The type of the counts inside the pages.
proof fn lemma_inside_type(r: u64, g: u64)
    ensures
        ({
            let (none, first) = (Seq::<usize>::empty(), seq![0usize]);
            let (deep, square) = (seq![r, g, 32u64], seq![32u64, 32u64]);
            lengths(deep, none) + lengths_left(deep, none + seq![2usize]) + lengths_left(
                square,
                none + first,
            ) == seq![r, g, 32u64]
        }),
{
    let none = Seq::<usize>::empty();
    lemma_product_types(r, g, 32);
    lemma_two_left(r, g, 32);
    lemma_two_left(r, g, 256);
    assert(none + seq![2usize] =~= seq![2usize]);
    assert(lengths(seq![r, g, 32u64], none) =~= lengths(seq![r, g, 256u64], none));
}

/// And of those over the pages.
proof fn lemma_over_type(r: u64, g: u64)
    ensures
        ({
            let (none, first) = (Seq::<usize>::empty(), seq![0usize]);
            let (long, square) = (seq![r, g], seq![g, g]);
            lengths(long, none) + lengths_left(long, none + seq![1usize]) + lengths_left(
                square,
                none + first,
            ) == seq![r, g]
        }),
{
    lemma_product_types(r, g, g);
}

/// Of the truths `on`, `[rows, pages, 32]`, in f32: for each bit how many of its page are true up
/// to and with it; how many each page has, `[rows, pages]`; and those with all pages before it.
fn counted(b: &mut ModuleBuilder, on: Val, rows: u64, pages: u64, words: Ghost<HloMeaning>) -> (r:
    Result<(Val, Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(
            on,
            deep_of(Element::Bool, rows, pages, 32),
            pages_by(words@, (rows, pages)),
        ) ==> (r matches Ok((upto, per, behind)) ==> {
            &&& final(b).has_as(
                upto,
                deep_of(Element::F32, rows, pages, 32),
                upto_by(words@, (rows, pages)),
            )
            &&& final(b).has_as(
                per,
                long_of(Element::F32, rows, pages),
                per_by(words@, (rows, pages)),
            )
            &&& final(b).has_as(
                behind,
                long_of(Element::F32, rows, pages),
                behind_by(words@, (rows, pages)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost right = b.wf() && b.has_as(
        on,
        deep_of(Element::Bool, rows, pages, 32),
        pages_by(words@, (rows, pages)),
    );
    proof {
        let none: [usize; 0] = [];
        lemma_inside_type(rows, pages);
        assert(none@ =~= Seq::<usize>::empty());
        assert([0usize]@ =~= seq![0usize] && [2usize]@ =~= seq![2usize]);
        assert(seq![rows, pages, 32u64].update(2, 1u64) =~= seq![rows, pages, 1u64]);
        assert([rows, pages]@ =~= seq![rows, pages]);
        assert(seq![rows, pages, 1u64].len() != seq![rows, pages].len());
    }
    let ones = b.convert(on, Element::Bf16)?;
    let in_page = up_to_each(b, PAGE)?;
    let upto = b.dot(ones, in_page, (&[], &[]), (&[2], &[0]), Element::F32)?;
    assert(right ==> b.has_as(
        upto,
        deep_of(Element::F32, rows, pages, 32),
        upto_by(words@, (rows, pages)),
    ));
    let per = b.slice(upto, 2, PAGE - 1, PAGE)?;
    let per = b.reshape(per, &[rows, pages])?;
    assert(right ==> b.has_as(
        per,
        long_of(Element::F32, rows, pages),
        per_by(words@, (rows, pages)),
    ));
    let behind = over_the_pages(b, per, (rows, pages), words)?;
    Ok((upto, per, behind))
}

/// Of how many each page has, how many it has with all pages before it.
fn over_the_pages(
    b: &mut ModuleBuilder,
    per: Val,
    (rows, pages): (u64, u64),
    words: Ghost<HloMeaning>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(
            per,
            long_of(Element::F32, rows, pages),
            per_by(words@, (rows, pages)),
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::F32, rows, pages),
            behind_by(words@, (rows, pages)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        let none: [usize; 0] = [];
        lemma_over_type(rows, pages);
        assert(none@ =~= Seq::<usize>::empty());
        assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
    }
    let few = b.convert(per, Element::Bf16)?;
    let over = up_to_each(b, pages)?;
    b.dot(few, over, (&[], &[]), (&[1], &[0]), Element::F32)
}

/// `[n, n]` in bf16: 1 where the row's number is at most the column's, else 0.
fn up_to_each(b: &mut ModuleBuilder, n: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::Bf16, n, n),
            square_by(n),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    assert([n, n]@ =~= seq![n, n]);
    let row = b.iota(Element::I32, &[n, n], 0)?;
    let column = b.iota(Element::I32, &[n, n], 1)?;
    let before = b.compare(Order::Le, row, column)?;
    b.convert(before, Element::Bf16)
}

/// The number of each element along dimension `dim`, in f32.
fn numbers(b: &mut ModuleBuilder, shape: &[u64], dim: usize) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let to = Ty { element: Element::F32, shape: shape@ };
            final(b).has_as(v, to, index_by(dim as int, to))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let number = b.iota(Element::I32, shape, dim)?;
    b.convert(number, Element::F32)
}

/// The list, of what each of its places `got` over the pages passed, `[rows, most, 34]`: how much
/// more each of its page's 32 counts is than the `first` page's, how many are true before the page,
/// and the page's number, which is `pages` behind the last place.
fn placed(
    b: &mut ModuleBuilder,
    (got, first): (Val, Val),
    (rows, most): (u64, u64),
    pages: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && pages <= 0x8000 && old(b).has(got) && old(b).type_of(got) == deep_of(
            Element::F32,
            rows,
            most,
            34,
        ) && old(b).has(first) && old(b).type_of(first) == long_of(Element::F32, rows, 32) ==> (
        r matches Ok(v) ==> final(b).has_as(
            v,
            long_of(Element::I32, rows, most),
            placed_by((old(b).m(got), old(b).m(first)), (rows, pages, most)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let list = [rows, most];
    let every = [rows, most, PAGE];
    let ghost right = b.wf() && pages <= 0x8000 && b.has(got) && b.type_of(got) == deep_of(
        Element::F32,
        rows,
        most,
        34,
    ) && b.has(first) && b.type_of(first) == long_of(Element::F32, rows, 32);
    let ghost of = (b.m(got), b.m(first));
    proof {
        let deep = seq![rows, most, 34u64];
        assert(list@ =~= seq![rows, most] && every@ =~= seq![rows, most, 32u64]);
        assert([0usize, 2usize]@ =~= seq![0usize, 2usize] && [0usize, 1usize]@ =~= seq![
            0usize,
            1usize,
        ] && [2usize]@ =~= seq![2usize]);
        assert(deep.update(2, 32u64) =~= seq![rows, most, 32u64]);
        assert(deep.update(2, 1u64) =~= seq![rows, most, 1u64]);
        assert(seq![rows, most, 1u64].len() != seq![rows, most].len());
        lemma_two_left(rows, most, 32);
    }
    let more = b.slice(got, 2, 0, PAGE)?;
    let first = b.broadcast(first, &every, &[0, 2])?;
    let upto = b.binary(BinaryOperation::Add, first, more)?;
    let before = b.slice(got, 2, PAGE, PAGE + 1)?;
    let before = b.reshape(before, &list)?;
    let page = b.slice(got, 2, PAGE + 1, PAGE + 2)?;
    let page = b.reshape(page, &list)?;

    let wanted = numbers(b, &list, 1)?;
    let wanted = b.binary(BinaryOperation::Subtract, wanted, before)?;
    let wanted = b.broadcast(wanted, &every, &[0, 1])?;
    let short = b.compare(Order::Le, upto, wanted)?;
    let short = b.convert(short, Element::I32)?;
    assert(right ==> b.has_as(
        short,
        deep_of(Element::I32, rows, most, 32),
        short_by(of, (rows, most)),
    ));
    let bit = b.reduce(Fold::Add, short, &[2])?;

    let page = b.convert(page, Element::I32)?;
    let all = b.constant(Number::Int(pages as i64), Element::I32, &list)?;
    let entries = b.constant(Number::Int(PAGE as i64), Element::I32, &list)?;
    let begins = b.binary(BinaryOperation::Multiply, page, entries)?;
    let place = b.binary(BinaryOperation::Add, begins, bit)?;
    let there = b.compare(Order::Lt, page, all)?;
    let nobody = b.constant(Number::Int(-1), Element::I32, &list)?;
    b.select(there, place, nobody)
}

} // verus!
