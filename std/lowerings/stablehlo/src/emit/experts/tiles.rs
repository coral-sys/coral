//! The list of tiles that DeepSeek-V4-Flash's pinned experts' kernel walks over: which rows go
//! through which expert, at most so many at a time.
//!
//! **Whole numbers alone.** Out of each row's choice of experts comes an order of the choices in
//! which those of one expert stand together, and for each tile its expert, where its choices begin
//! and how many they are. The kernel looks at no choice, so what is nobody's has to be left out
//! here: a choice of another chip's expert, and one below 0, by which a row takes none.
use crate::builder::{numbers::is, numbers::put, numbers::with, ModuleBuilder};
use crate::emit::dense::from_the_part;
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, RunStart};
use crate::meaning::HloMeaning;
use crate::proofs::experts::tile_calls::{Counted, Laid, Whose};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::{
        int_tables::*,
        tile_calls::*,
        tile_choices::{
            down_by, lemma_lists_the_choices, lemma_puts_by_keys, lists_the_choices, puts_by_keys,
            shares_by,
        },
    },
    fronts::lines::{long_of, short_of},
};
use crate::why::EmitError;
use vstd::prelude::*;

verus! {

/// What the list is made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TileSizes {
    /// Rows of the step.
    pub rows: u64,
    /// Experts that a row names.
    pub chosen: u64,
    /// The first expert of the first chip, by the choice's numbers. One text is for all chips, so
    /// it is each chip's own number that says which are its own: chip `k`'s begin `k * count`
    /// later.
    pub first: u64,
    /// How many experts of a layer this chip has.
    pub count: u64,
    /// How many choices a tile holds.
    pub tile: u64,
    /// Where this layer's experts begin in the kernel's arrays: 0 if they hold one layer's, else
    /// its place among the layers times `count`.
    pub moved: u64,
}

impl TileSizes {
    /// How long the list is: an expert has at most one tile that is not full, and one place more,
    /// since the kernel asks for the block behind its last tile too.
    pub(crate) fn tiles(&self) -> (r: Option<u64>)
        ensures
            r matches Some(n) ==> self.tile > 0 && n == listed(*self),
    {
        if self.tile == 0 {
            return None;
        }
        let choices = self.rows.checked_mul(self.chosen)?;
        (choices / self.tile).checked_add(self.count)?.checked_add(1)
    }

    /// A number over every row's, by which expert and row are one number: the least power of two
    /// that is.
    fn span(&self) -> (r: Option<u64>)
        ensures
            r matches Some(n) ==> 0 < n && self.rows <= n,
    {
        let mut span: u64 = 1;
        while span < self.rows
            invariant
                span > 0,
            decreases u64::MAX - span,
        {
            if span > u64::MAX / 2 {
                return None;
            }
            span += span;
        }
        Some(span)
    }
}

/// The list, in i32 but for the shares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertTiles {
    /// The row of each choice, `[rows x chosen]`, those of one expert behind one another.
    pub order: Val,
    /// The expert of each tile, by its place in the kernel's arrays.
    pub expert: Val,
    /// Its first choice in that order.
    pub begin: Val,
    /// How many are its own; 0 behind the last tile that has some.
    pub size: Val,
    /// The share of each choice, in that order.
    pub share: Val,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "experts' tiles", why })
}

/// The sum over `dim` of `x` where `on` is true; `at`: their two lengths.
fn sum_where(b: &mut ModuleBuilder, on: Val, x: Val, dim: usize, at: Ghost<(u64, u64)>) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && dim < 2 && old(b).has(x) && old(b).type_of(on) == long_of(
            Element::Bool,
            at@.0,
            at@.1,
        ) && old(b).type_of(x) == long_of(Element::I32, at@.0, at@.1) ==> (r matches Ok(v) ==> {
            let left = if dim == 0 {
                at@.1
            } else {
                at@.0
            };
            final(b).has_as(
                v,
                ints(left),
                sum_where_by((old(b).m(on), old(b).m(x)), dim, at@, left),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = b.wf() && dim < 2 && b.has(x) && b.type_of(on) == long_of(
        Element::Bool,
        at@.0,
        at@.1,
    ) && b.type_of(x) == long_of(Element::I32, at@.0, at@.1);
    let off = b.unary(UnaryOperation::Not, on)?;
    let some = put(b, off, 0, x)?;
    let ghost counted = put_by(
        means::unary(UnaryOperation::Not, was.m(on), was.type_of(on)),
        0,
        was.m(x),
        was.type_of(x),
    );
    assert(right ==> b.has_as(some, was.type_of(x), counted));
    let dims: [usize; 1] = [dim];
    let r = b.reduce(Fold::Add, some, &dims);
    proof {
        assert(dims@ =~= seq![dim]);
        if right && r is Ok {
            lemma_left(at@.0, at@.1);
            if dim == 0 {
                assert(seq![dim] == seq![0usize]);
                assert(b.type_of(r->Ok_0) == ints(at@.1));
            } else {
                assert(seq![dim] == seq![1usize]);
                assert(b.type_of(r->Ok_0) == ints(at@.0));
            }
        }
    }
    r
}

/// The choices in their order: for each its expert's place among this chip's, `count` for one that
/// is not here, and its row and share.
fn in_order(b: &mut ModuleBuilder, ids: Val, shares: Val, s: TileSizes) -> (r: Result<
    (Val, Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ids) && old(b).type_of(ids) == long_of(
            Element::I32,
            s.rows,
            s.chosen,
        ) && sizes_fit(s) ==> (r matches Ok((key, order, _)) ==> {
            let line = ints(choices(s) as u64);
            &&& sizes_hold(s)
            &&& final(b).has(key) && final(b).type_of(key) == line
            &&& gives_keys(final(b).m(key), old(b).m(ids), s, old(b).on() as int)
            &&& final(b).has(order) && final(b).type_of(order) == line
            &&& gives_rows(final(b).m(order), s)
        }),
        old(b).wf() && old(b).has(ids) && old(b).type_of(ids) == long_of(
            Element::I32,
            s.rows,
            s.chosen,
        ) && sizes_fit(s) && old(b).has(shares) && old(b).type_of(shares).shape == seq![
            s.rows,
            s.chosen,
        ] ==> (r matches Ok((key, order, share)) ==> {
            &&& final(b).has(share)
            &&& puts_by_keys(
                (final(b).m(key), final(b).m(order), final(b).m(share)),
                old(b).m(shares),
                s,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (Some(all), Some(span)) = (s.rows.checked_mul(s.chosen), s.span()) else {
        return refuse("too many rows");
    };
    // The largest key and row as one number: so a sort that puts the largest first gives the least.
    let Some(over) = s.count.checked_add(1) else {
        return refuse("too many experts");
    };
    let Some(top) = over.checked_mul(span) else {
        return refuse("too many rows and experts for one number");
    };
    // A first expert below 2^30: an expert of at least -1, less a chip's first one, stays an i32.
    if all == 0 || top == 0 || top > i32::MAX as u64 || s.first >= 0x4000_0000 {
        return refuse("too many rows and experts for one number");
    }
    let flat: [u64; 1] = [all];
    let each: [u64; 2] = [s.rows, s.chosen];
    let ghost was = *b;
    let ghost right = b.wf() && b.has(ids) && b.type_of(ids) == long_of(
        Element::I32,
        s.rows,
        s.chosen,
    ) && sizes_fit(s);
    proof {
        assert(flat@ =~= seq![all] && each@ =~= seq![s.rows, s.chosen]);
        assert(seq![s.rows, s.chosen].len() != seq![all].len());
        vstd::arithmetic::mul::lemma_mul_basics(s.rows as int);
    }
    let named = b.reshape(ids, &flat)?;
    // Whatever integer stands there, also in a dead row: of one far below 0 a chip's first expert
    // would not come off without running out of the i32. So each below 0 is the -1 of nobody.
    let named = with(b, BinaryOperation::Maximum, named, -1)?;
    assert(right ==> b.has_as(named, ints(all), named_by(was.m(ids), all)));
    let ghost given = shares;
    let ghost e = was.type_of(shares).element;
    let ghost whole = right && was.has(shares) && was.type_of(shares).shape == seq![
        s.rows,
        s.chosen,
    ];
    let shares = b.reshape(shares, &flat)?;
    assert(whole ==> b.has_as(shares, short_of(e, all), shares_by(was.m(given), e, all)));
    proof {
        if right {
            assert forall|w: RunStart|
                (#[trigger] was.m(ids)(w)).ty.shape == seq![s.rows, s.chosen] by {
                was.lemma_typed(ids, w);
            }
        }
        if whole {
            assert forall|w: RunStart|
                (#[trigger] was.m(given)(w)).ty.shape == seq![s.rows, s.chosen] by {
                was.lemma_typed(given, w);
            }
        }
    }
    let key = key_of_each(b, named, all, s, Ghost(was.m(ids)))?;
    let given = Ghost((was.m(given), e));
    let (order, share) = by_their_keys(b, (key, shares), all, (span, top), s, given)?;
    Ok((key, order, share))
}

/// The key of each choice, whose expert, `named`, is an integer of at least -1: its place among
/// this chip's, or their number for one that is not here. `ids`: what names them.
fn key_of_each(
    b: &mut ModuleBuilder,
    named: Val,
    all: u64,
    s: TileSizes,
    ids: Ghost<HloMeaning>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(named, ints(all), named_by(ids@, all)) && sizes_hold(s) && all
            == choices(s) && (forall|w: RunStart|
            (#[trigger] (ids@)(w)).ty.shape == seq![s.rows, s.chosen]) ==> (r matches Ok(key) ==> {
            &&& final(b).has(key) && final(b).type_of(key) == ints(all)
            &&& gives_keys(final(b).m(key), ids@, s, old(b).on() as int)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost right = b.wf() && b.has_as(named, ints(all), named_by(ids@, all));
    let chips = b.chips();
    let named = if chips > 1 {
        from_the_part(b, named, s.count, chips)?
    } else {
        named
    };
    let ghost own = b.m(named);
    assert(right ==> b.has(named) && b.type_of(named) == ints(all));
    let place = with(b, BinaryOperation::Subtract, named, s.first as i64)?;
    let low = is(b, place, Order::Lt, 0)?;
    let high = is(b, place, Order::Ge, s.count as i64)?;
    let nobodys = b.binary(BinaryOperation::Or, low, high)?;
    let key = put(b, nobodys, s.count as i64, place)?;
    proof {
        if right && sizes_hold(s) && all == choices(s) && (forall|w: RunStart|
            (#[trigger] (ids@)(w)).ty.shape == seq![s.rows, s.chosen]) {
            assert(b.has_as(key, ints(all), key_by(own, all, s)));
            lemma_gives_keys((ids@, own), all, s, chips as int);
        }
    }
    Ok(key)
}

/// Each choice's row and its share, `shares`, by rising key; `by`: a power of two that is no less
/// than the rows, and one more than the largest number that key and row make with it. `given`: the
/// shares as they came, by rows, and their element.
fn by_their_keys(
    b: &mut ModuleBuilder,
    (key, shares): (Val, Val),
    all: u64,
    by: (u64, u64),
    s: TileSizes,
    given: Ghost<(HloMeaning, Element)>,
) -> (r: Result<(Val, Val), EmitError>)
    requires
        0 < by.1 <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(key) && old(b).type_of(key) == ints(all) && sizes_hold(s) && all
            == choices(s) ==> (r matches Ok((order, share)) ==> {
            &&& final(b).has(order) && final(b).type_of(order) == ints(all)
            &&& gives_rows(final(b).m(order), s)
            &&& old(b).has_as(shares, short_of(given@.1, all), shares_by(given@.0, given@.1, all))
                && s.rows <= by.0 && by.1 == (s.count + 1) * by.0 && (forall|w: RunStart|
                (#[trigger] (given@.0)(w)).ty.shape == seq![s.rows, s.chosen]) ==> {
                &&& final(b).has(share)
                &&& puts_by_keys((old(b).m(key), final(b).m(order), final(b).m(share)), given@.0, s)
            }
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (span, top) = by;
    let (flat, each): ([u64; 1], [u64; 2]) = ([all], [s.rows, s.chosen]);
    let ghost was = *b;
    let ghost right = b.wf() && b.has(key) && b.type_of(key) == ints(all) && sizes_hold(s) && all
        == choices(s);
    proof {
        assert(flat@ =~= seq![all] && each@ =~= seq![s.rows, s.chosen]);
        assert(seq![s.rows, s.chosen].len() != seq![all].len());
    }
    let row = b.iota(Element::I32, &each, 0)?;
    let row = b.reshape(row, &flat)?;
    assert(right ==> b.has_as(row, ints(all), rows_by(all, s)));
    let wide = with(b, BinaryOperation::Multiply, key, span as i64)?;
    let both = b.binary(BinaryOperation::Add, wide, row)?;
    let most = b.constant(Number::Int((top - 1) as i64), Element::I32, &flat)?;
    let down = b.binary(BinaryOperation::Subtract, most, both)?;
    let ghost sorts = b.m(down);
    assert(right ==> sorts == down_by((was.m(key), rows_by(all, s)), all, span, top));
    let more = [row, shares];
    let made = b.sort_descending(down, &more)?;
    if made.len() != 3 {
        return refuse("a sort of three arrays that gives others");
    }
    proof {
        if right {
            let (xs, at) = (seq![down] + more@, made@[0].0 as int);
            assert(more@[0] == row && more@[1] == shares);
            assert(xs[1] == row && xs[2] == shares);
            lemma_gives_rows(at, sorts, all, s);
            let (x, e) = given@;
            if was.has_as(shares, short_of(e, all), shares_by(x, e, all)) && s.rows <= span && top
                == (s.count + 1) * span && (forall|w: RunStart|
                (#[trigger] x(w)).ty.shape == seq![s.rows, s.chosen]) {
                lemma_puts_by_keys(at, (was.m(key), x, e), (all, span, top), s);
            }
        }
    }
    Ok((made[1], made[2]))
}

/// How many choices each expert has, and how many tiles they fill.
fn per_expert(b: &mut ModuleBuilder, key: Val, all: u64, s: TileSizes) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    requires
        0 < s.tile < 0x8000_0000,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(key) && old(b).type_of(key) == ints(all) ==> (r matches Ok(
            (each, filled),
        ) ==> {
            let many = each_by(old(b).m(key), all, s);
            &&& final(b).has_as(each, ints(s.count), many)
            &&& final(b).has_as(filled, ints(s.count), filled_by(many, s))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let tile = s.tile as i64;
    let seen: [u64; 2] = [all, s.count];
    proof {
        assert(seen@ =~= seq![all, s.count] && [0usize]@ =~= seq![0usize]);
    }
    let one = b.constant(Number::Int(1), Element::I32, &seen)?;
    let keys = b.broadcast(key, &seen, &[0])?;
    let numbers = b.iota(Element::I32, &seen, 1)?;
    let its = b.compare(Order::Eq, keys, numbers)?;
    let each = sum_where(b, its, one, 0, Ghost((all, s.count)))?;
    let full = with(b, BinaryOperation::Add, each, tile - 1)?;
    let filled = with(b, BinaryOperation::Divide, full, tile)?;
    Ok((each, filled))
}

/// What the experts before each have: their choices and their tiles; where its own tiles end; and
/// all tiles.
fn in_front(b: &mut ModuleBuilder, each: Val, filled: Val, k: u64) -> (r: Result<
    (Val, Val, Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(each) && old(b).has(filled) && old(b).type_of(each) == ints(k)
            && old(b).type_of(filled) == ints(k) ==> (r matches Ok((begins, starts, ends, last))
            ==> {
            let (many, tiles) = (old(b).m(each), old(b).m(filled));
            let (from, one) = (
                before_by(tiles, k),
                Ty { element: Element::I32, shape: Seq::empty() },
            );
            &&& final(b).has_as(begins, ints(k), before_by(many, k))
            &&& final(b).has_as(starts, ints(k), from)
            &&& final(b).has_as(
                ends,
                ints(k),
                means::binary(BinaryOperation::Add, from, tiles, ints(k)),
            )
            &&& final(b).has_as(last, one, means::reduce(Fold::Add, seq![0usize], tiles, one))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let table: [u64; 2] = [k, k];
    proof {
        lemma_left(k, k);
        assert(table@ =~= seq![k, k] && [0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
    }
    let mine = b.iota(Element::I32, &table, 0)?;
    let others = b.iota(Element::I32, &table, 1)?;
    let before = b.compare(Order::Lt, others, mine)?;
    let of_each = b.broadcast(each, &table, &[1])?;
    let begins = sum_where(b, before, of_each, 1, Ghost((k, k)))?;
    let of_tiles = b.broadcast(filled, &table, &[1])?;
    let starts = sum_where(b, before, of_tiles, 1, Ghost((k, k)))?;
    let ends = b.binary(BinaryOperation::Add, starts, filled)?;
    let last = b.reduce(Fold::Add, filled, &[0])?;
    Ok((begins, starts, ends, last))
}

/// Tile by tile, of `many`: whether it has places, and which tile stands there; `last`: how many
/// tiles have places.
fn which_is_used(b: &mut ModuleBuilder, last: Val, many: u64) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(last) && old(b).type_of(last) == (Ty {
            element: Element::I32,
            shape: Seq::empty(),
        }) ==> (r matches Ok((there, used)) ==> {
            &&& final(b).has_as(
                there,
                short_of(Element::Bool, many),
                there_by(old(b).m(last), many),
            )
            &&& final(b).has_as(used, ints(many), used_by(old(b).m(last), many))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let line: [u64; 1] = [many];
    proof {
        let none: [usize; 0] = [];
        assert(none@ =~= Seq::<usize>::empty() && line@ =~= seq![many]);
    }
    let number = b.iota(Element::I32, &line, 0)?;
    let end = b.broadcast(last, &line, &[])?;
    let there = b.compare(Order::Lt, number, end)?;
    let least = with(b, BinaryOperation::Subtract, end, 1)?;
    let least = with(b, BinaryOperation::Maximum, least, 0)?;
    let used = b.binary(BinaryOperation::Minimum, number, least)?;
    Ok((there, used))
}

/// Tile by tile, of `many`, whose it is: whether it has places; and for each of `k` experts which
/// tile stands there, where the expert's tiles begin, and whether it is one of them. A place behind
/// the last tile names that tile's expert, so that the kernel, which asks for one block more, asks
/// for none anew. `v`: what the experts have.
fn whose(
    b: &mut ModuleBuilder,
    (last, starts, ends): (Val, Val, Val),
    (many, k): (u64, u64),
    v: Ghost<Counted>,
) -> (r: Result<(Val, Val, Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(
            last,
            Ty { element: Element::I32, shape: Seq::empty() },
            v@.last,
        ) && old(b).has_as(starts, ints(k), v@.starts) && old(b).has_as(ends, ints(k), v@.ends)
            ==> (r matches Ok((there, used, from, own)) ==> {
            let (wide, truths) = (long_of(Element::I32, many, k), long_of(Element::Bool, many, k));
            let z = Whose {
                there: final(b).m(there),
                used: final(b).m(used),
                from: final(b).m(from),
                own: final(b).m(own),
            };
            &&& z.made(v@, many, k)
            &&& final(b).has(there) && final(b).type_of(there) == short_of(Element::Bool, many)
            &&& final(b).has(used) && final(b).type_of(used) == wide
            &&& final(b).has(from) && final(b).type_of(from) == wide
            &&& final(b).has(own) && final(b).type_of(own) == truths
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let wide: [u64; 2] = [many, k];
    proof {
        assert(wide@ =~= seq![many, k]);
        assert([0usize]@ =~= seq![0usize] && [1usize]@ =~= seq![1usize]);
    }
    let (there, used) = which_is_used(b, last, many)?;
    let used = b.broadcast(used, &wide, &[0])?;
    let from = b.broadcast(starts, &wide, &[1])?;
    let to = b.broadcast(ends, &wide, &[1])?;
    let past = b.compare(Order::Ge, used, from)?;
    let short = b.compare(Order::Lt, used, to)?;
    let own = b.binary(BinaryOperation::And, past, short)?;
    Ok((there, used, from, own))
}

/// The expert, the first choice and the size of each of `many` tiles; `v` and `z`: what the experts
/// have, and whose each tile is.
fn laid(
    b: &mut ModuleBuilder,
    (there, used, from, own): (Val, Val, Val, Val),
    (each, begins): (Val, Val),
    (many, s): (u64, TileSizes),
    v: Ghost<Counted>,
    z: Ghost<Whose>,
) -> (r: Result<(Val, Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(there, short_of(Element::Bool, many), z@.there) && old(
            b,
        ).has_as(used, long_of(Element::I32, many, s.count), z@.used) && old(b).has_as(
            from,
            long_of(Element::I32, many, s.count),
            z@.from,
        ) && old(b).has_as(own, long_of(Element::Bool, many, s.count), z@.own) && old(b).has_as(
            each,
            ints(s.count),
            v@.each,
        ) && old(b).has_as(begins, ints(s.count), v@.begins) ==> (r matches Ok(
            (expert, begin, size),
        ) ==> {
            let l = Laid {
                which: which_by(z@, many, s),
                expert: final(b).m(expert),
                begin: final(b).m(begin),
                size: final(b).m(size),
            };
            &&& l.made(v@, z@, many, s)
            &&& final(b).has(expert) && final(b).type_of(expert) == ints(many)
            &&& final(b).has(begin) && final(b).type_of(begin) == ints(many)
            &&& final(b).has(size) && final(b).type_of(size) == ints(many)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let expert = expert_of_each(b, own, (many, s), z)?;
    let (which, begin) = begin_of_each(b, (used, from, own), begins, (many, s), (v, z))?;
    let size = size_of_each(b, (there, own, which), each, (many, s), (v, z))?;
    Ok((expert, begin, size))
}

/// The expert of each tile, by its place in the kernel's arrays.
fn expert_of_each(
    b: &mut ModuleBuilder,
    own: Val,
    (many, s): (u64, TileSizes),
    z: Ghost<Whose>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has_as(own, long_of(Element::Bool, many, s.count), z@.own) ==> (
        r matches Ok(v) ==> final(b).has_as(v, ints(many), expert_by(z@, many, s))),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let wide: [u64; 2] = [many, s.count];
    assert(wide@ =~= seq![many, s.count]);
    let experts = b.iota(Element::I32, &wide, 1)?;
    let expert = sum_where(b, own, experts, 1, Ghost((many, s.count)))?;
    with(b, BinaryOperation::Add, expert, s.moved as i64)
}

/// How many of its expert's choices stand before each tile, by experts, and where it begins.
fn begin_of_each(
    b: &mut ModuleBuilder,
    (used, from, own): (Val, Val, Val),
    begins: Val,
    (many, s): (u64, TileSizes),
    of: (Ghost<Counted>, Ghost<Whose>),
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (wide, truths) = (
                long_of(Element::I32, many, s.count),
                long_of(Element::Bool, many, s.count),
            );
            let (v, z) = (of.0@, of.1@);
            old(b).wf() && old(b).has_as(used, wide, z.used) && old(b).has_as(from, wide, z.from)
                && old(b).has_as(own, truths, z.own) && old(b).has_as(
                begins,
                ints(s.count),
                v.begins,
            ) ==> (r matches Ok((which, begin)) ==> {
                &&& final(b).has_as(which, wide, which_by(z, many, s))
                &&& final(b).has_as(begin, ints(many), begin_by(v, z, many, s))
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let wide: [u64; 2] = [many, s.count];
    assert(wide@ =~= seq![many, s.count] && [1usize]@ =~= seq![1usize]);
    let which = b.binary(BinaryOperation::Subtract, used, from)?;
    let which = with(b, BinaryOperation::Multiply, which, s.tile as i64)?;
    let first = b.broadcast(begins, &wide, &[1])?;
    let at = b.binary(BinaryOperation::Add, first, which)?;
    let begin = sum_where(b, own, at, 1, Ghost((many, s.count)))?;
    Ok((which, begin))
}

/// How many places each tile has: what is left of its expert's choices, and no more than fit.
fn size_of_each(
    b: &mut ModuleBuilder,
    (there, own, which): (Val, Val, Val),
    each: Val,
    (many, s): (u64, TileSizes),
    of: (Ghost<Counted>, Ghost<Whose>),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (wide, truths) = (
                long_of(Element::I32, many, s.count),
                long_of(Element::Bool, many, s.count),
            );
            let (v, z) = (of.0@, of.1@);
            old(b).wf() && old(b).has_as(there, short_of(Element::Bool, many), z.there) && old(
                b,
            ).has_as(own, truths, z.own) && old(b).has_as(which, wide, which_by(z, many, s)) && old(
                b,
            ).has_as(each, ints(s.count), v.each) ==> (r matches Ok(size) ==> final(b).has_as(
                size,
                ints(many),
                size_by(v, z, many, s),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let wide: [u64; 2] = [many, s.count];
    assert(wide@ =~= seq![many, s.count] && [1usize]@ =~= seq![1usize]);
    let of_each = b.broadcast(each, &wide, &[1])?;
    let left = b.binary(BinaryOperation::Subtract, of_each, which)?;
    let left = sum_where(b, own, left, 1, Ghost((many, s.count)))?;
    let some = with(b, BinaryOperation::Minimum, left, s.tile as i64)?;
    let none = b.unary(UnaryOperation::Not, there)?;
    put(b, none, 0, some)
}

/// The expert, the first place and the size of each tile; and every value on the way there.
type ByKeys = ((Val, Val, Val), Ghost<(Counted, Whose, Laid)>);

/// The expert, the first place and the size of each of `many` tiles, from the keys of all `all`
/// choices; and every value on the way there, for the proof.
fn laid_by_keys(b: &mut ModuleBuilder, key: Val, (all, many): (u64, u64), s: TileSizes) -> (r:
    Result<ByKeys, EmitError>)
    requires
        0 < s.tile < 0x8000_0000,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(key) && old(b).type_of(key) == ints(all) ==> (r matches Ok(
            ((expert, begin, size), made),
        ) ==> {
            let (v, z, l) = made@;
            &&& v.key == old(b).m(key) && v.made(all, s) && z.made(v, many, s.count)
            &&& l.made(v, z, many, s)
            &&& final(b).has(expert) && final(b).has(begin) && final(b).has(size)
            &&& l.expert == final(b).m(expert) && l.begin == final(b).m(begin) && l.size
                == final(b).m(size)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (each, filled) = per_expert(b, key, all, s)?;
    let (begins, starts, ends, last) = in_front(b, each, filled, s.count)?;
    let ghost v = Counted {
        key: b.m(key),
        each: b.m(each),
        filled: b.m(filled),
        begins: b.m(begins),
        starts: b.m(starts),
        ends: b.m(ends),
        last: b.m(last),
    };
    let whose_it_is = whose(b, (last, starts, ends), (many, s.count), Ghost(v))?;
    let ghost z = Whose {
        there: b.m(whose_it_is.0),
        used: b.m(whose_it_is.1),
        from: b.m(whose_it_is.2),
        own: b.m(whose_it_is.3),
    };
    let (expert, begin, size) = laid(
        b,
        whose_it_is,
        (each, begins),
        (many, s),
        Ghost(v),
        Ghost(z),
    )?;
    let ghost l = Laid {
        which: which_by(z, many, s),
        expert: b.m(expert),
        begin: b.m(begin),
        size: b.m(size),
    };
    Ok(((expert, begin, size), Ghost((v, z, l))))
}

/// The list for the choice `ids`, `[rows, chosen]` in i32, and its shares in f32. **It is in
/// order** on each chip where the experts are integers, whichever (`makes_a_list`), and has the
/// chip's choices, each once with its row and share (`lists_the_choices`).
///
/// # Errors
/// Sizes that do not fit, or inputs of other types.
pub(crate) fn tiles(b: &mut ModuleBuilder, ids: Val, shares: Val, s: TileSizes) -> (r: Result<
    ExpertTiles,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(ids) && old(b).type_of(ids) == long_of(
            Element::I32,
            s.rows,
            s.chosen,
        ) ==> (r matches Ok(l) ==> {
            &&& final(b).has(l.order) && final(b).has(l.expert) && final(b).has(l.begin)
                && final(b).has(l.size)
            &&& makes_a_list(
                (
                    final(b).m(l.order),
                    final(b).m(l.expert),
                    final(b).m(l.begin),
                    final(b).m(l.size),
                ),
                old(b).m(ids),
                s,
                old(b).on() as int,
            )
            &&& old(b).has(shares) && old(b).type_of(shares).shape == seq![s.rows, s.chosen] ==> {
                &&& final(b).has(l.share)
                &&& lists_the_choices(
                    (
                        final(b).m(l.order),
                        final(b).m(l.expert),
                        final(b).m(l.begin),
                        final(b).m(l.size),
                    ),
                    final(b).m(l.share),
                    (old(b).m(ids), old(b).m(shares)),
                    s,
                    old(b).on() as int,
                )
            }
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let Some(listed) = s.tiles() else {
        return refuse("no tile, or too many");
    };
    let Some(all) = s.rows.checked_mul(s.chosen) else {
        return refuse("too many rows");
    };
    let small = i32::MAX as u64;
    if s.count == 0 || s.count > small || s.tile > small || listed > small || all > small - s.tile
        || s.moved > small - s.count {
        return refuse("sizes that 32 bits do not hold");
    }
    let ghost right = b.wf() && b.has(ids) && b.type_of(ids) == long_of(
        Element::I32,
        s.rows,
        s.chosen,
    );
    let ghost was = *b;
    assert(sizes_fit(s));
    let (key, order, share) = in_order(b, ids, shares, s)?;
    let ((expert, begin, size), made) = laid_by_keys(b, key, (all, listed), s)?;
    proof {
        if right {
            let (v, z, l) = made@;
            let chips = was.on() as int;
            lemma_makes_a_list((v, z, l), (b.m(order), was.m(ids)), (all, listed), s, chips);
            if was.has(shares) && was.type_of(shares).shape == seq![s.rows, s.chosen] {
                lemma_lists_the_choices(
                    (v, z, l),
                    (b.m(order), b.m(share)),
                    (was.m(ids), was.m(shares)),
                    (all, listed),
                    s,
                    chips,
                );
            }
        }
    }
    Ok(ExpertTiles { order, expert, begin, size, share })
}

} // verus!
#[cfg(test)]
mod tests;
