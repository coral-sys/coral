//! Keys and values in pages: the store of a step's rows, and attention over the pages of a request.
//!
//! **Memory.** Keys and values are gathered once, for each row its own copy: first a row's list of
//! pages (a small table), then those pages. So nothing is held for a request beside its rows. As
//! many rows go at a time as have 128 MiB of keys and values. One chip's part of Llama 3.1 8B on
//! eight (4 heads of 128 over 1, 4,096 positions, bf16) has 2 MiB a row, so 64 rows at a time:
//!
//! | Step | Gathered in all | Temporary memory of the program |
//! | --- | --- | --- |
//! | 64 rows of 64 requests, 4,096 positions | 128 MiB | 256 MiB |
//! | 512 rows of 32 requests, 4,096 positions | 1 GiB | 257 MiB |
//! | 32 rows of 32 requests, 8,192 positions | 128 MiB | 256 MiB |
//! | 512 rows of 32 requests, 8,192 positions | 2 GiB | 258 MiB |
//!
//! The last column is what the chips' compiler says of the program for v5e: the rows once as they
//! were gathered and once in the order that the products want. A store alone takes none, and
//! no copy of the pool. A store with an attention behind it in one program has the pool a second
//! time, in the order of the products.
//!
//! **Whole pages or single positions.** Gathered by single positions, that second pool is not
//! there. It is slower all the same, with the same bits: on a v5e chip an attention alone was
//! slower by it at every size of the pool. Behind a store it was quicker only for a pool of 512 MiB
//! a layer, which no chip has beside a model of 32 layers.
//!
//! **What 32 requests at full length cost** (8,192 positions, 64 pages each; one chip's part of
//! Llama 3.1 8B on eight). A page is 64 KiB, so a request's keys and values of one layer are 4 MiB
//! and those of all 32 are 128 MiB: that is what an attention gathers at a time, and twice that is
//! its temporary memory. It is there while one layer attends, not once a layer. What lies on the
//! chip all the time: weights 1.9 GiB (16.1 GB in eight parts), and the pool of 32 layers, 1 GiB
//! for 512 pages. All together 3.1 GiB of the 15.75 GiB that a program can use on a v5e chip. The
//! 512 pages hold 8 requests at full length; 32 of them that share no page need 2,048, a pool of 4
//! GiB, and then it is 6.1 GiB.
//!
//! The pool is integers all the way: only what goes in or was gathered is cast, since a cast of the
//! whole pool makes the chips' compiler keep a second copy of it.
use crate::builder::{copied_call, count, same_element, same_type, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::builder::together;
use crate::calls::believed::grouped::RUNS_MORE;
use crate::calls::{CallRole, PinnedCall, PinnedCalls};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Type, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*, attention::is_attention, store::*, store_once::*, stored::first_words,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

mod storing;
#[cfg(test)]
pub(crate) mod tests;
mod windowed;

verus! {

/// The pictures of a step, whose rows see one another. With them an attention is written by plain
/// operations or by a pinned kernel, and neither text is proved to compute it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pictures {
    /// `[rows]`, i32: neighbours of one request with the same number are one picture's rows, and
    /// each of these sees up to the last of them. Every other row sees up to its own.
    pub high: Val,
    /// How many rows a picture has at the least.
    pub rows: u64,
}

/// The pages of a layer with the tables of a step, on one chip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeyValuePages {
    /// `[P, C, 2, G, D]`: page, position in the page, then all heads' keys and all heads' values.
    /// For an attention over latents ([`super::latent`]) `[P, C, N]`.
    pub pool: Val,
    /// `[Q, M]`, i32: the pages of each request; 0 past them.
    pub pages: Val,
    /// `[Q]`, i32: the positions of each request that stand on its pages, this step's rows among
    /// them. The first of its pages holds the first of them.
    pub lens: Val,
    /// `[Q + 1]`, i32: the rows of request `r` are `starts[r] .. starts[r + 1]`.
    pub starts: Val,
    /// Where a row may see behind its own position: in a step with a picture.
    pub high: Option<Pictures>,
}

fn refuse<T>(at: &'static str, why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at, why })
}

/// The sizes of a pool.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PoolShape {
    /// What its integers are the bits of.
    number: Element,
    /// Positions in all pages, `P * C`.
    places: u64,
    /// Positions a page.
    page: u64,
    /// Key heads.
    heads: u64,
    /// Elements a head.
    dim: u64,
}

/// The sizes of `pool`, whose positions an i32 can number.
fn pool_of(b: &ModuleBuilder, pool: Val, at: &'static str) -> (r: Result<PoolShape, EmitError>)
    ensures
        r matches Ok(z) ==> {
            let t = b.type_of(pool);
            &&& b.has(pool) && (t.element is U16 || t.element is U32)
            &&& t.shape == seq![t.shape[0], z.page, 2, z.heads, z.dim]
            &&& z.places == t.shape[0] * z.page && 0 < z.places <= i32::MAX
        },
{
    let number = match b.element(pool) {
        Element::U16 if b.knows(pool) => Element::Bf16,
        Element::U32 if b.knows(pool) => Element::F32,
        _ => return refuse(at, "the pool is no ui16 or ui32"),
    };
    let shape = b.shape(pool);
    if shape.len() != 5 || shape[2] != 2 {
        return refuse(at, "the pool is not [pages, positions, 2, heads, dim]");
    }
    let places = match shape[0].checked_mul(shape[1]) {
        Some(n) if 0 < n && n <= i32::MAX as u64 => n,
        _ => return refuse(at, "the pool has no positions, or more than an i32 numbers"),
    };
    proof {
        assert(shape@ =~= seq![shape@[0], shape@[1], 2, shape@[3], shape@[4]]);
    }
    Ok(PoolShape { number, places, page: shape[1], heads: shape[3], dim: shape[4] })
}

/// The places `at` of `rows` rows where each that is -1 is another negative number, `-1 - t` for
/// row `t`: rows without a slot then name no place twice either, and store nothing as before.
pub(crate) fn each_its_own(b: &mut ModuleBuilder, at: Val, rows: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        r is Ok ==> rows <= i32::MAX,
        old(b).wf() && old(b).has(at) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            Ty { element: Element::I32, shape: seq![rows] },
            own_places(old(b).m(at), rows),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };
    // The least place is that of the last row, `-rows`.

    if rows > i32::MAX as u64 {
        return refuse("keep", "more rows than an i32 numbers");
    }
    let none = b.constant(Number::Int(-1), Element::I32, &[rows])?;
    let row = b.iota(Element::I32, &[rows], 0)?;
    let own = b.binary(BinaryOperation::Subtract, none, row)?;
    let is_none = b.compare(Order::Eq, at, none)?;
    let made = b.select(is_none, own, at)?;
    proof {
        assert([rows]@ =~= seq![rows]);
    }
    Ok(made)
}

/// The pool with row `t`'s key and value (`[rows, G * D]` each) at pool row `slots[t]`, which is
/// `C *` its page `+` its place there. A negative one stores nothing. No two rows have the same
/// one. The keys and values are integers as the pool is, the bits of their numbers: so what is
/// stored is what was given and everything else stays, bit for bit (`stores`).
///
/// `once`: the program promises the compiler that no two rows have one place, which is quicker on a
/// chip. That it is true is what `stores` asks of the slots.
///
/// # Errors
/// Shapes that do not fit, or keys and values that are floats.
pub fn keep(
    b: &mut ModuleBuilder,
    pool: Val,
    slots: Val,
    (keys, values): (Val, Val),
    once: bool,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(pool);
            let rows = old(b).type_of(slots).shape[0];
            &&& old(b).has(pool) && old(b).has(slots) && old(b).has(keys) && old(b).has(values)
            &&& is_pool(t) && old(b).type_of(slots).shape == seq![rows]
            &&& old(b).type_of(keys) == rows_for(t, rows) && old(b).type_of(values) == rows_for(
                t,
                rows,
            )
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores(
                t,
                rows,
                StoreArrays {
                    pool: old(b).m(pool),
                    slots: old(b).m(slots),
                    keys: old(b).m(keys),
                    values: old(b).m(values),
                },
                final(b).m(v),
            )
        }),
{
    proof {
        reveal(places_of);
    }
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let z = pool_of(b, pool, "keep")?;
    if !b.knows(slots) || b.shape(slots).is_empty() {
        return refuse("keep", "the slots are no list");
    }
    let rows = b.shape(slots)[0];
    if is_float(b.element(keys)) || is_float(b.element(values)) {
        return refuse("keep", "the keys or values are floats, whose bits the chips may change");
    }
    let length = match z.heads.checked_mul(z.dim) {
        Some(n) => n,
        None => return refuse("keep", "a row of the pool has more elements than are counted"),
    };
    if !is_row_of(b, keys, b.element(pool), rows, length) || !is_row_of(
        b,
        values,
        b.element(pool),
        rows,
        length,
    ) {
        return refuse("keep", "the keys and values are not the pool's");
    }
    let pairs = side_by_side(b, keys, values, rows, z)?;
    let ghost m_pairs = b.m(pairs);
    // Every negative number becomes -1 before a slot of 64 bits is cut to 32.
    let none = b.constant(Number::Int(-1), b.element(slots), &[rows])?;
    let at = b.binary(BinaryOperation::Maximum, slots, none)?;
    let at = b.convert(at, Element::I32)?;
    let ghost m_at = b.m(at);
    let made = put_in_pool(b, pool, (at, pairs), (rows, z), once)?;
    proof {
        reveal(is_pool);
        if was.wf() {
            let (t, e) = (was.type_of(pool), was.type_of(slots).element);
            let a = StoreArrays {
                pool: was.m(pool),
                slots: was.m(slots),
                keys: was.m(keys),
                values: was.m(values),
            };
            assert([rows]@ =~= seq![rows]);
            assert(m_at == places_of(a.slots, e, rows));
            assert(m_pairs == paired_rows(t, rows, a));
            assert(in_one_list(t).shape =~= seq![z.places, 2, z.heads, z.dim]);
            if once {
                assert(b.m(made) == kept_once_by_calls(t, rows, e, a));
                lemma_stores_once(was, pool, slots, (keys, values), rows);
            } else {
                assert(b.m(made) == kept_by_calls(t, rows, e, a));
                lemma_stores(was, pool, slots, keys, values, rows);
            }
        }
    }
    let note = LoweringNote::Stored { rows, pool, slots, keys, values, value: made };
    proof {
        b.lemma_keeps(was, pool);
        b.lemma_keeps(was, slots);
        b.lemma_keeps(was, keys);
        b.lemma_keeps(was, values);
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(made)
}

/// The pool with row `t` of `pairs` at pool row `at[t]`, for `rows` rows. `once`: rows at -1 get a
/// place of their own first, and the program promises that all places differ.
fn put_in_pool(
    b: &mut ModuleBuilder,
    pool: Val,
    (at, pairs): (Val, Val),
    (rows, z): (u64, PoolShape),
    once: bool,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let t = old(b).type_of(pool);
            let one = in_one_list(t);
            &&& old(b).wf() && old(b).has(pool) && old(b).has(at) && old(b).has(pairs)
            &&& t.shape == seq![t.shape[0], z.page, 2, z.heads, z.dim]
            &&& one.shape == seq![z.places, 2, z.heads, z.dim]
        }) ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(pool);
            let one = in_one_list(t);
            let flat = means::reshape(old(b).m(pool), one);
            let (m_at, m_pairs) = (old(b).m(at), old(b).m(pairs));
            &&& once ==> rows <= i32::MAX
            &&& final(b).has_as(
                v,
                t,
                means::reshape(
                    if once {
                        means::put_rows_all_differ(flat, own_places(m_at, rows), m_pairs, one)
                    } else {
                        means::put_rows(flat, m_at, m_pairs, one)
                    },
                    t,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let whole = slice_to_vec(b.shape(pool));
    let at = if once {
        each_its_own(b, at, rows)?
    } else {
        at
    };
    let flat = b.reshape(pool, &[z.places, 2, z.heads, z.dim])?;
    proof {
        assert([z.places, 2, z.heads, z.dim]@ =~= seq![z.places, 2, z.heads, z.dim]);
    }
    let put = if once {
        b.put_rows_all_differ(flat, at, pairs)?
    } else {
        b.put_rows(flat, at, pairs)?
    };
    b.reshape(put, &whole)
}

/// Each row's key and value one behind the other, as they lie at a position of the pool:
/// `[rows, 2, G, D]`.
fn side_by_side(b: &mut ModuleBuilder, keys: Val, values: Val, rows: u64, z: PoolShape) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(keys) && old(b).has(values) && old(b).type_of(keys).shape.len()
            == 2 && old(b).type_of(values).shape.len() == 2 ==> (r matches Ok(v) ==> {
            let element = old(b).type_of(keys).element;
            let one = Ty { element, shape: seq![rows, 1, z.heads, z.dim] };
            let two = Ty { element, shape: seq![rows, 2, z.heads, z.dim] };
            let halves = seq![
                means::reshape(old(b).m(keys), one),
                means::reshape(
                    old(b).m(values),
                    Ty { element: old(b).type_of(values).element, ..one },
                ),
            ];
            final(b).has_as(v, two, means::concatenate(1, halves, two))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let key = b.reshape(keys, &[rows, 1, z.heads, z.dim])?;
    let value = b.reshape(values, &[rows, 1, z.heads, z.dim])?;
    let ghost before = *b;
    let pairs = b.concatenate(&[key, value], 1)?;
    proof {
        if was.wf() && was.has(keys) && was.has(values) && was.type_of(keys).shape.len() == 2
            && was.type_of(values).shape.len() == 2 {
            let one = Ty {
                element: was.type_of(keys).element,
                shape: seq![rows, 1, z.heads, z.dim],
            };
            let other = Ty { element: was.type_of(values).element, ..one };
            assert([rows, 1, z.heads, z.dim]@ =~= one.shape);
            let parts = [key, value]@;
            let tys = parts.map_values(|p: Val| before.type_of(p));
            assert(parts =~= seq![key, value]);
            assert(tys =~= seq![one, other]);
            assert(together(tys, 1) == 2) by {
                reveal_with_fuel(together, 3);
                assert(tys.drop_last() =~= seq![one]);
                assert(seq![one].drop_last() =~= Seq::<Ty>::empty());
            }
            assert(one.shape.update(1, 2) =~= seq![rows, 2, z.heads, z.dim]);
            assert(parts.map_values(|p: Val| before.m(p)) =~= seq![
                means::reshape(was.m(keys), one),
                means::reshape(was.m(values), other),
            ]);
        }
    }
    Ok(pairs)
}

/// **The pool that a unit leaves**: [`keep`], with the slots of the rows as the first `rows` words
/// of the table. What it promises is of the arrays that it is given; that they are the contract's
/// is asked beside it ([`crate::proofs::stored`]). `once` as for `keep`.
///
/// # Errors
/// As `keep`, or a table of fewer words.
pub(crate) fn pool_left(
    b: &mut ModuleBuilder,
    pool: Val,
    (table, rows): (Val, u64),
    (keys, values): (Val, Val),
    once: bool,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, tt) = (old(b).type_of(pool), old(b).type_of(table));
            &&& old(b).has(pool) && old(b).has(table) && old(b).has(keys) && old(b).has(values)
            &&& is_pool(t) && tt.shape == seq![tt.shape[0]] && rows <= tt.shape[0]
            &&& old(b).type_of(keys) == rows_for(t, rows) && old(b).type_of(values) == rows_for(
                t,
                rows,
            )
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& stores(
                t,
                rows,
                StoreArrays {
                    pool: old(b).m(pool),
                    slots: first_words(old(b).m(table), tt.element, tt.shape[0], rows),
                    keys: old(b).m(keys),
                    values: old(b).m(values),
                },
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(pool) || !b.knows(keys) || !b.knows(values) {
        return refuse("keep", "the module has no such value");
    }
    if !b.knows(table) || b.shape(table).len() != 1 {
        return refuse("keep", "the slots are no list");
    }
    let words = b.shape(table)[0];
    let ghost was = *b;
    let slots = if words == rows {
        table
    } else {
        b.slice(table, 0, 0, rows)?
    };
    proof {
        if was.wf() {
            let tt = was.type_of(table);
            assert(tt.shape =~= seq![tt.shape[0]]);
            assert(tt.shape.update(0, rows) =~= seq![rows]);
            assert(b.m(slots) == first_words(was.m(table), tt.element, words, rows));
            assert(b.type_of(slots).shape == seq![rows]);
        }
    }
    keep(b, pool, slots, (keys, values), once)
}

/// **An attention by the pinned kernel `call`**, which reads the pool where it lies. It is given
/// the queries by their heads and the pool with a half and its one head exchanged, and its rows
/// come back as they went in (`calls_for`).
///
/// # Errors
/// A kernel that is none for these words and arrays: another role, scale, type or size.
pub(crate) fn attend_by(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    over: KeyValuePages,
    call: &PinnedCall,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(out) ==> {
            let x = AttentionArrays {
                queries: old(b).m(queries),
                pool: old(b).m(over.pool),
                pages: old(b).m(over.pages),
                lens: old(b).m(over.lens),
                starts: old(b).m(over.starts),
            };
            &&& old(b).has(queries) && old(b).type_of(queries) == rows_of(*call)
            &&& old(b).has(over.pool) && old(b).type_of(over.pool) == pool_for(*call)
            &&& old(b).has(over.pages) && old(b).has(over.lens) && old(b).has(over.starts)
            &&& final(b).has(out) && final(b).type_of(out) == rows_of(*call)
            &&& calls_for(*call, attr_words(words@), x, final(b).m(out))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !is_paged_read(call) {
        return refuse("attend", "the kernel is no attention over pages in bf16");
    }
    proof {
        lemma_kernels_types(*call);
    }
    let (rows, heads, dim) = (
        call.inputs[0].shape[0],
        call.inputs[0].shape[1],
        call.inputs[0].shape[2],
    );
    let (pages, page) = (call.inputs[1].shape[0], call.inputs[1].shape[1]);
    if words.len() != 8 || words[0] != 1 || words[1] != heads || words[2] != 1 || words[3] != dim
        || words[4] > 1 || words[5] != 0 || words[6] != 0 {
        return refuse("attend", "the words are not the kernel's");
    }
    let wide = match heads.checked_mul(dim) {
        Some(n) => n,
        None => return refuse("attend", "a row has more numbers than are counted"),
    };
    if !is_row_of(b, queries, Element::Bf16, rows, wide) {
        return refuse("attend", "the queries are not the kernel's");
    }
    if !is_pool_of(b, over.pool, (pages, page, dim)) {
        return refuse("attend", "the pool is not the kernel's");
    }
    if !b.knows(over.pages) || !b.knows(over.lens) || !b.knows(over.starts) {
        return refuse("attend", "a table is no value of the module");
    }
    let ghost was = *b;
    let q = b.reshape(queries, &[rows, heads, dim])?;
    let ghost m_q = b.m(q);
    let pool = b.reshape(over.pool, &[pages, page, 1, 2, dim])?;
    let ghost before = *b;
    let given = b.pinned_call(call, &[q, pool, over.pages, over.lens, over.starts])?;
    if given.len() != 1 {
        return refuse("attend", "the kernel gives more than the rows");
    }
    let out = b.reshape(given[0], &[rows, wide])?;
    proof {
        if was.wf() {
            let x = AttentionArrays {
                queries: was.m(queries),
                pool: was.m(over.pool),
                pages: was.m(over.pages),
                lens: was.m(over.lens),
                starts: was.m(over.starts),
            };
            let vs = [q, pool, over.pages, over.lens, over.starts]@;
            assert(vs =~= seq![q, pool, over.pages, over.lens, over.starts]);
            lemma_kernels_types(*call);
            let (qt, pt) = (call.inputs@[0].spec(), call.inputs@[1].spec());
            assert(was.type_of(queries).shape.len() == 2 && qt.shape.len() == 3);
            assert(was.type_of(over.pool).shape[2] == 2 && pt.shape[2] == 1);
            assert([rows, heads, dim]@ =~= qt.shape);
            assert([pages, page, 1, 2, dim]@ =~= pt.shape);
            assert([rows, wide]@ =~= rows_of(*call).shape);
            assert(before.type_of(vs[2]) == call.inputs@[2].spec());
            assert(before.type_of(vs[3]) == call.inputs@[3].spec());
            assert(before.type_of(vs[4]) == call.inputs@[4].spec());
            assert(m_q == means::reshape(x.queries, qt)) by {
                assert(qt == (Ty { element: Element::Bf16, shape: [rows, heads, dim]@ }));
            }
            assert(before.m(pool) == means::reshape(x.pool, pt)) by {
                assert(pt == (Ty { element: Element::U16, shape: [pages, page, 1, 2, dim]@ }));
            }
            assert(before.m(q) == m_q && before.m(over.pages) == x.pages && before.m(over.lens)
                == x.lens && before.m(over.starts) == x.starts);
            assert(vs.map_values(|v: Val| before.m(v)) =~= handed(*call, x));
            assert(call.outputs@[0].spec() == qt);
            assert(b.m(out) == means::reshape(
                means::called(call.kernel(), handed(*call, x), 0, qt),
                rows_of(*call),
            ));
            was.lemma_typed_as(queries);
            was.lemma_typed_as(over.pool);
            before.lemma_typed_as(over.pages);
            before.lemma_typed_as(over.lens);
            before.lemma_typed_as(over.starts);
            assert(words_fit(attr_words(words@), sizes_of(*call))) by {
                reveal(words_fit);
            }
            reveal(calls_for);
        }
    }
    Ok(out)
}

/// [`attend_by`], with the note of what it made: the check of the unit reads which kernel was asked
/// for what.
///
/// # Errors
/// As `attend_by`.
pub(crate) fn attend_noted(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    over: KeyValuePages,
    call: &PinnedCall,
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(out) ==> final(b).has(out),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let own = copied_call(call);
    let value = attend_by(b, words, queries, over, &own)?;
    let note = LoweringNote::Attended {
        words: slice_to_vec(words),
        call: own,
        queries,
        pool: over.pool,
        pages: over.pages,
        lens: over.lens,
        starts: over.starts,
        value,
    };
    proof {
        b.lemma_keeps(was, queries);
        b.lemma_keeps(was, over.pool);
        b.lemma_keeps(was, over.pages);
        b.lemma_keeps(was, over.lens);
        b.lemma_keeps(was, over.starts);
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(value)
}

/// `pool` is `[pages, page, 2, 1, dim]` of 16 bits, as `[pages, page, dim]` says.
fn is_pool_of(b: &ModuleBuilder, pool: Val, (pages, page, dim): (u64, u64, u64)) -> (r: bool)
    ensures
        r ==> b.has(pool) && b.type_of(pool) == (Ty {
            element: Element::U16,
            shape: seq![pages, page, 2, 1, dim],
        }),
{
    let shape = b.shape(pool);
    let known = b.knows(pool) && same_element(b.element(pool), Element::U16);
    proof {
        assert(shape@.len() == 5 ==> shape@ =~= seq![
            shape@[0],
            shape@[1],
            shape@[2],
            shape@[3],
            shape@[4],
        ]);
    }
    known && shape.len() == 5 && shape[0] == pages && shape[1] == page && shape[2] == 2 && shape[3]
        == 1 && shape[4] == dim
}

/// Whether `call` attends over pages by its role, its types and its one constant.
fn is_paged_read(call: &PinnedCall) -> (r: bool)
    ensures
        r ==> is_attention(*call, sizes_of(*call)) && in_bf16(*call),
{
    let role = match call.role {
        CallRole::AttendPagedRead => true,
        CallRole::AttendPaged
        | CallRole::RecurrentStep
        | CallRole::ExpertsTiled
        | CallRole::AttendRunsRead
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => false,
    };
    let (given, gives) = (&call.inputs, &call.outputs);
    if !role || given.len() != 5 || gives.len() != 1 || call.constants.len() != 1 {
        return false;
    }
    let (q, p, l) = (&given[0].shape, &given[1].shape, &given[2].shape);
    let (n, s) = (&given[3].shape, &given[4].shape);
    if q.len() != 3 || p.len() != 5 || l.len() != 2 || n.len() != 1 || s.len() != 1 {
        return false;
    }
    let sizes = q[1] > 0 && q[2] > 0 && p[1] > 0 && p[2] == 1 && p[3] == 2 && p[4] == q[2];
    let tables = n[0] == l[0] && n[0] < u64::MAX && s[0] == n[0] + 1;
    let elements = same_element(given[0].element, Element::Bf16) && same_element(
        given[1].element,
        Element::U16,
    );
    // A score is divided by the root of a head's length.
    let own = &call.constants[0];
    let scaled = match own.1.checked_mul(q[2]) {
        Some(n) => n == own.2 && n > 0,
        None => false,
    };
    let scale = scaled && same_text(own.0.as_str(), "score_scale_squared");
    let r = sizes && tables && elements && scale && q[1].checked_mul(q[2]).is_some() && same_type(
        &gives[0],
        &given[0],
    );
    proof {
        if r {
            lemma_is_attention(*call);
            reveal(in_bf16);
        }
    }
    r
}

/// `x` is a row of `length` numbers of type `element` for each of `rows` rows.
fn is_row_of(b: &ModuleBuilder, x: Val, element: Element, rows: u64, length: u64) -> (r: bool)
    ensures
        r ==> b.has(x) && b.type_of(x) == (Ty { element, shape: seq![rows, length] }),
{
    let shape = b.shape(x);
    let known = b.knows(x) && same_element(b.element(x), element);
    proof {
        assert(shape@.len() == 2 ==> shape@ =~= seq![shape@[0], shape@[1]]);
    }
    known && shape.len() == 2 && shape[0] == rows && shape[1] == length
}

} // verus!
/// The words of `coral/attention` and `coral/attention-scaled` that this lowering has: one place a
/// row, and no marks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Words {
    /// Query heads.
    heads: u64,
    /// Key heads.
    kv_heads: u64,
    /// Elements a head.
    dim: u64,
    /// How many positions a row sees at the most, its own among them; 0: all up to its own.
    window: u64,
    /// The number whose root divides the scores.
    divisor: u64,
}

fn words_of(words: &[u64], pool: PoolShape) -> Result<Words, EmitError> {
    let [1, heads, kv_heads, dim, mask, window, 0, format, ref more @ ..] = *words else {
        return refuse(
            "attend",
            "the words are not those of one place a row without marks",
        );
    };
    // Without a word for it the scores are divided by the root of a head's length.
    let divisor = match *more {
        [] => dim,
        [divisor] if divisor > 0 && i64::try_from(divisor).is_ok() => divisor,
        _ => return refuse("attend", "no divisor of the scores, or words behind it"),
    };
    if heads == 0 || kv_heads == 0 || dim == 0 || !heads.is_multiple_of(kv_heads) {
        return refuse("attend", "the key heads do not divide the heads");
    }
    // With one place a member no position behind a row's own is given, so 0 and 1 are the same.
    if mask > 2 || (mask == 2) != (window > 0) || window > i32::MAX as u64 {
        return refuse(
            "attend",
            "a window: the mask is 2 with one that an i32 counts, and there is none without it",
        );
    }
    if (kv_heads, dim) != (pool.heads, pool.dim) {
        return refuse("attend", "the pool has other heads");
    }
    if format != u64::from(pool.number == Element::F32) {
        return refuse("attend", "the pool has another number format");
    }
    Ok(Words {
        heads,
        kv_heads,
        dim,
        window,
        divisor,
    })
}

/// One key head, no window and the operator's own scale, `coral/attention`: the pool's bytes lie as
/// the kernels' own library has them, and the scale says all that such a kernel computes.
fn as_the_library(z: PoolShape, w: Words) -> bool {
    z.heads == 1 && w.window == 0 && w.divisor == w.dim
}

/// What an attention is to a pinned kernel: the shape under which that takes the pool, and the
/// constants that it has to name.
///
/// With one key head a key lies beside its value either way, so such a kernel takes the pool as
/// `[P, C, G, 2, D]`, the order of its own library, and with no window and the root of a head's
/// length for its scale it names that scale alone. All others take the pool as it lies. With two
/// key heads the library's order has the same shape as ours, `[P, C, 2, 2, D]`, and other bytes; so
/// the kernel has to say that it reads all heads' keys before their values, and what window it has,
/// 0 for none.
fn for_kernels(z: PoolShape, w: Words) -> ([u64; 5], Vec<(&'static str, u64, u64)>) {
    let pages = z.places / z.page;
    let scale = ("score_scale_squared", 1, w.divisor);
    if as_the_library(z, w) {
        return ([pages, z.page, 1, 2, z.dim], vec![scale]);
    }
    let window = ("window", w.window, 1);
    let order = ("keys_before_values", 1, 1);
    let constants = vec![scale, window, order];
    ([pages, z.page, 2, z.heads, z.dim], constants)
}

fn types(b: &ModuleBuilder, values: &[Val]) -> Vec<Type> {
    values.iter().map(|v| b.ty(*v).clone()).collect()
}

/// `coral/attention` with these words, or `coral/attention-scaled` where they are nine, for each
/// row of `queries`, `[rows, H * D]`: over the positions of its request up to its own, or the last
/// of them that its window has. The pool comes back, since a pinned kernel hands it on. A seen key
/// whose score is minus infinity has the weight 0, as in every softmax: where the key itself is
/// infinite the core counts the row as faulted by its inputs, whatever is stored here.
///
/// # Errors
/// Shapes or words that do not fit.
pub fn attend(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    over: KeyValuePages,
    calls: &PinnedCalls,
) -> Result<(Val, Val), EmitError> {
    let (z, w, rows) = fits(b, words, queries, over)?;
    let (pool, constants) = for_kernels(z, w);
    let heads = Type {
        element: z.number,
        shape: vec![rows, w.heads, w.dim],
    };
    let kept = Type {
        element: b.element(over.pool),
        shape: pool.to_vec(),
    };
    let mut inputs = vec![heads.clone(), kept];
    inputs.extend(types(b, &[over.pages, over.lens, over.starts]));
    inputs.extend(types(b, &over.high.map_or(vec![], |p| vec![p.high])));
    let role = match over.high {
        None => CallRole::AttendPagedRead,
        Some(_) => CallRole::AttendRunsRead,
    };
    if let Some(call) = calls.fitting(role, &constants, &inputs, &[heads])? {
        let out = if let Some(Pictures { high, rows: one }) = over.high {
            has_room(rows, one)?;
            // **This call is not checked.** No note is written of it, so the proved check has
            // nothing to read back and refuses the unit: no unit with this kernel counts as one
            // whose text was held against its contract. What would have to be believed of the four
            // texts, that they attend as the contract says (`attends_group`), is written down as a
            // hypothesis (`kernel_attends_grouped`), and it is not in force. So that a program with
            // one keeps its contract is believed whole (`xla-program-contract`).
            let q = b.reshape(queries, &[rows, w.heads, w.dim])?;
            let pool = b.reshape(over.pool, &pool)?;
            let given = [q, pool, over.pages, over.lens, over.starts, high];
            let out = b.pinned_call(call, &given)?;
            b.reshape(out[0], &[rows, w.heads * w.dim])?
        } else if as_the_library(z, w) {
            attend_noted(b, words, queries, over, call)?
        } else {
            windowed::attend_as_it_lies(b, words, queries, over, call)?
        };
        return Ok((out, over.pool));
    }
    Ok((plain(b, z, w, queries, over, AT_ONCE)?, over.pool))
}

/// The kernel for pictures works by runs of rows, and has places for one a request and
/// [`RUNS_MORE`] beside. A picture cuts its request's rows into two runs more at the most, and a
/// step of `rows` rows has no more pictures than `rows / one`, where one has `one` rows.
///
/// # Errors
/// There may be more runs than places: then rows would come back without an answer, and nothing
/// would say so.
fn has_room(rows: u64, one: u64) -> Result<(), EmitError> {
    let pictures = rows.checked_div(one);
    if pictures.is_some_and(|n| n <= RUNS_MORE / 2) {
        return Ok(());
    }
    refuse(
        "attend",
        "a step may have more pictures than the kernel has places for runs of rows",
    )
}

/// The kernel that stores the keys and values of a step's `rows` rows in `pool` and attends over it
/// in one call, for tables of `requests` requests of `listed` pages. `None` where none is for such
/// arrays, or the shapes do not: then the store and [`attend`] stand one behind the other and say
/// why. That the list lacks such a kernel is not said ([`PinnedCalls::found`]). Nothing is written
/// here.
///
/// # Errors
/// The kernel that fits is for other chips. Or, of one that takes the pool as it lies, that for
/// just these arrays names another order of the pool, another window or another scale: with two key
/// heads the wrong order has the same types. Or the step has more rows than the window: such a
/// kernel stores in its last block of queries, which begins to read a window before itself, and the
/// first new rows of a longer prompt would be lost without a word.
pub fn storing_call<'c>(
    b: &ModuleBuilder,
    words: &[u64],
    (rows, pool): (u64, Val),
    [requests, listed]: [u64; 2],
    calls: &'c PinnedCalls,
) -> Result<Option<&'c PinnedCall>, EmitError> {
    let Ok(z) = pool_of(b, pool, "attend") else {
        return Ok(None);
    };
    let Ok(w) = words_of(words, z) else {
        return Ok(None);
    };
    let (kept, constants) = for_kernels(z, w);
    let of = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let row = |heads| of(z.number, &[rows, heads, w.dim]);
    let kept = of(b.element(pool), &kept);
    let inputs = [
        row(w.heads),
        row(w.kv_heads),
        row(w.kv_heads),
        kept.clone(),
        of(Element::I32, &[requests, listed]),
        of(Element::I32, &[requests]),
        of(Element::I32, &[requests + 1]),
    ];
    let (role, outputs) = (CallRole::AttendPaged, [row(w.heads), kept]);
    let found = calls.found(role, &constants, &inputs, &outputs)?;
    if as_the_library(z, w) {
        return Ok(found);
    }
    let for_these = |c: &&PinnedCall| c.role == role && c.inputs == inputs && c.outputs == outputs;
    if found.is_none() && calls.all().iter().any(|c| for_these(&c)) {
        return refuse(
            "attend",
            "a kernel that stores into just these arrays, but in another order of keys and values, or with another window or scale",
        );
    }
    if found.is_some() && w.window > 0 && rows > w.window {
        return refuse(
            "attend",
            "a kernel that stores the step's rows too, for more rows than its window: it would lose the first of them",
        );
    }
    Ok(found)
}

/// [`attend`] over the pool behind the store of the step's `keys` and `values`, a row a step row,
/// by the one call that does both, and that pool. `over` has the pool as it was before the step.
///
/// `slots`, the launch's table, is named in the note alone.
/// The kernel is given no slots: it finds the place of a row from its request's length, rows and
/// pages. So whoever asks for it has it from the launch that the slots are these places, that no
/// two are one, that none is a place that a request had before the step, and that each row is one
/// of a request.
///
/// The note of the call says which kernel was given what (`storing`); what the kernel does with
/// it is believed of its text (`xla-emitted-text`).
///
/// # Errors
/// Shapes or words that do not fit, or are not `call`'s.
pub fn attend_and_keep(
    b: &mut ModuleBuilder,
    call: &PinnedCall,
    words: &[u64],
    queries: Val,
    [keys, values, slots]: [Val; 3],
    over: KeyValuePages,
) -> Result<(Val, Val), EmitError> {
    let (z, w, _) = fits(b, words, queries, over)?;
    if as_the_library(z, w) {
        return storing::store_and_attend(b, words, queries, (keys, values, slots), over, call);
    }
    // The pool as it lies, with key heads, a window or a scale of its own.
    windowed::store_as_it_lies(b, words, queries, (keys, values, slots), over, call)
}

/// The sizes of the pool, the words and the number of rows, once all shapes fit.
fn fits(
    b: &ModuleBuilder,
    words: &[u64],
    queries: Val,
    over: KeyValuePages,
) -> Result<(PoolShape, Words, u64), EmitError> {
    let z = pool_of(b, over.pool, "attend")?;
    let w = words_of(words, z)?;
    tables_fit(b, over, z.page)?;
    let [rows, wide] = b.shape(queries)[..] else {
        return refuse("attend", "the queries are not [rows, length]");
    };
    if rows == 0 || wide != w.heads * w.dim || b.element(queries) != z.number {
        return refuse("attend", "the queries are not the words' or not the pool's");
    }
    Ok((z, w, rows))
}

/// The tables are those of one step over pages of `page` positions.
pub(super) fn tables_fit(
    b: &ModuleBuilder,
    over: KeyValuePages,
    page: u64,
) -> Result<(), EmitError> {
    let ints = |v| b.element(v) == Element::I32;
    if !(ints(over.pages) && ints(over.lens) && ints(over.starts)) {
        return refuse("attend", "a table is no i32");
    }
    let [requests, listed] = b.shape(over.pages)[..] else {
        return refuse("attend", "the pages are not [requests, pages]");
    };
    if requests == 0
        || listed == 0
        || b.shape(over.lens) != [requests]
        || b.shape(over.starts) != [requests + 1]
        || listed.saturating_mul(page) > i32::MAX as u64
    {
        return refuse("attend", "the tables do not fit each other");
    }
    Ok(())
}

/// The bytes of keys and values that are gathered at once, at the most, if more than one row is:
/// 128 MiB.
pub(super) const AT_ONCE: u64 = 1 << 27;

/// [`attend`] by plain operations, as many rows at a time as have `at_once` bytes of keys and
/// values.
fn plain(
    b: &mut ModuleBuilder,
    z: PoolShape,
    w: Words,
    queries: Val,
    over: KeyValuePages,
    at_once: u64,
) -> Result<Val, EmitError> {
    let rows = b.shape(queries)[0];
    let listed = b.shape(over.pages)[1];
    let (own, request, pages) = places_of_rows(b, over, rows)?;
    let last = match over.high {
        None => own,
        Some(p) => last_of_group(b, own, request, p.high)?,
    };

    let a_row = [listed, z.page, 2, z.heads, z.dim, z.number.bytes()];
    let a_row = count(&a_row).unwrap_or(u64::MAX).max(1);
    let step = (at_once / a_row).clamp(1, rows);
    let mut parts = vec![];
    let mut from = 0;
    while from < rows {
        let to = rows.min(from + step);
        let q = b.slice(queries, 0, from, to)?;
        let own = b.slice(own, 0, from, to)?;
        let last = if over.high.is_some() {
            b.slice(last, 0, from, to)?
        } else {
            own
        };
        let pages = b.slice(pages, 0, from, to)?;
        parts.push(some_rows(b, w, q, [own, last], pages, over.pool)?);
        from = to;
    }
    b.concatenate(&parts, 0)
}

/// For each of `rows` rows its position in its request, `[rows]`, and that request's pages,
/// `[rows, M]`; between them which request that is, `[rows]`.
pub(super) fn places_of_rows(
    b: &mut ModuleBuilder,
    over: KeyValuePages,
    rows: u64,
) -> Result<(Val, Val, Val), EmitError> {
    let [requests, _] = b.shape(over.pages)[..] else {
        return refuse("attend", "the pages are not [requests, pages]");
    };
    // The request of row `t` is the number of requests that end at `t` or before.
    let ends = b.slice(over.starts, 0, 1, requests + 1)?;
    let row = b.iota(Element::I32, &[rows], 0)?;
    let across = b.broadcast(row, &[rows, requests], &[0])?;
    let bounds = b.broadcast(ends, &[rows, requests], &[1])?;
    let ended = b.compare(Order::Le, bounds, across)?;
    let ended = b.convert(ended, Element::I32)?;
    let request = b.reduce(Fold::Add, ended, &[1])?;
    // Its position is `lens - end + t`, and its pages are its request's.
    let shift = b.binary(BinaryOperation::Subtract, over.lens, ends)?;
    let shift = b.take_rows(shift, request)?;
    let own = b.binary(BinaryOperation::Add, shift, row)?;
    let pages = b.take_rows(over.pages, request)?;
    Ok((own, request, pages))
}

/// The last position that each row sees, counted as `own` is: of a picture's rows, neighbours of
/// one request with one `high`, the last of these; else its own. `[rows]` each.
fn last_of_group(
    b: &mut ModuleBuilder,
    own: Val,
    request: Val,
    high: Val,
) -> Result<Val, EmitError> {
    let rows = b.shape(own)[0];
    let square = [rows, rows];
    let mut same = |x: Val| -> Result<Val, EmitError> {
        let mine = b.broadcast(x, &square, &[0])?;
        let others = b.broadcast(x, &square, &[1])?;
        b.compare(Order::Eq, mine, others)
    };
    let (of_one, ends) = (same(request)?, same(high)?);
    let of_one = b.binary(BinaryOperation::And, of_one, ends)?;
    let theirs = b.broadcast(own, &square, &[1])?;
    let none = b.constant(Number::Int(-1), Element::I32, &square)?;
    let theirs = b.select(of_one, theirs, none)?;
    b.reduce(Fold::Maximum, theirs, &[1])
}

/// The attention of the rows `q` (`[n, H * D]`), row `i` at position `own[i]` of the request with
/// the pages `pages[i]` (`[n, M]`), up to position `last[i]`.
fn some_rows(
    b: &mut ModuleBuilder,
    w: Words,
    q: Val,
    [own, last]: [Val; 2],
    pages: Val,
    pool: Val,
) -> Result<Val, EmitError> {
    let (n, number) = (b.shape(q)[0], b.element(q));
    let places = b.shape(pages)[1] * b.shape(pool)[1];
    let shared = w.heads / w.kv_heads;
    let every = [n, w.kv_heads, shared, places];

    // Position `j` is seen if it is the row's own or before, and less than a window before it.
    let at = b.iota(Element::I32, &[n, places], 1)?;
    let up_to = b.broadcast(last, &[n, places], &[0])?;
    let mut seen = b.compare(Order::Le, at, up_to)?;
    if w.window > 0 {
        let window = b.constant(Number::Int(w.window as i64), Element::I32, &[n, places])?;
        let own = if own == last {
            up_to
        } else {
            b.broadcast(own, &[n, places], &[0])?
        };
        let before = b.binary(BinaryOperation::Subtract, own, window)?;
        let within = b.compare(Order::Gt, at, before)?;
        seen = b.binary(BinaryOperation::And, seen, within)?;
    }

    // What is not seen is 0 from here on: nobody may have written it, and 0 times a NaN is a NaN.
    let kv = b.take_rows(pool, pages)?;
    let kv = b.reshape(kv, &[n, places, 2, w.kv_heads, w.dim])?;
    let shape = b.shape(kv).to_vec();
    let wide = b.broadcast(seen, &shape, &[0, 1])?;
    let zero = b.constant(Number::Int(0), b.element(kv), &shape)?;
    let kv = b.select(wide, kv, zero)?;
    let kv = b.bits_as(kv, number)?;
    let one = [n, places, w.kv_heads, w.dim];
    let k = b.slice(kv, 2, 0, 1)?;
    let k = b.reshape(k, &one)?;
    let v = b.slice(kv, 2, 1, 2)?;
    let v = b.reshape(v, &one)?;

    // The scores of query head `g * shared + s` against key head `g`: `[n, g, s, j]`.
    let q = b.reshape(q, &[n, w.kv_heads, shared, w.dim])?;
    let scores = b.dot(q, k, (&[0, 1], &[0, 2]), (&[3], &[3]), Element::F32)?;
    let root = b.constant(Number::Int(w.divisor as i64), Element::F32, &every)?;
    let root = b.unary(UnaryOperation::Sqrt, root)?;
    let scores = b.binary(BinaryOperation::Divide, scores, root)?;

    let weights = weights(b, scores, seen)?;
    let weights = b.convert(weights, number)?;
    let out = b.dot(weights, v, (&[0, 1], &[0, 2]), (&[3], &[1]), Element::F32)?;
    let out = b.convert(out, number)?;
    b.reshape(out, &[n, w.heads * w.dim])
}

/// The softmax of the scores `[n, G, S, places]` over the positions that are `seen`, `[n, places]`.
pub(super) fn weights(b: &mut ModuleBuilder, scores: Val, seen: Val) -> Result<Val, EmitError> {
    let every = b.shape(scores).to_vec();
    let seen = b.broadcast(seen, &every, &[0, 3])?;
    let never = b.constant(Number::MinusInfinity, Element::F32, &every)?;
    let scores = b.select(seen, scores, never)?;
    let most = b.reduce(Fold::Maximum, scores, &[3])?;
    let most = b.broadcast(most, &every, &[0, 1, 2])?;
    let scores = b.binary(BinaryOperation::Subtract, scores, most)?;
    let weights = b.unary(UnaryOperation::Exponential, scores)?;
    let total = b.reduce(Fold::Add, weights, &[3])?;
    let total = b.broadcast(total, &every, &[0, 1, 2])?;
    b.binary(BinaryOperation::Divide, weights, total)
}
