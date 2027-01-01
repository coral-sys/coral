//! **The entry that stands for a block of tokens** (`coral/block-entry`): a mean of the block's raw
//! rows, number by number, weighed by the softmax of their gates over the rows.
//!
//! The rows are given as they are read out of the pool, `[rows, most, all]` with a mark for each
//! place ([`crate::proofs::last_rows`]). With `before`, a row has two halves, and the first half of
//! its numbers counts in the block after its own: so the places of the block before take the first
//! half, and those of the block itself the second (`own_halves`).
//!
//! **Where there is no row the gate is minus infinity and the value 0**, whatever stood there: the
//! exponential of minus infinity is 0, so the place has no share, and a block that has none before
//! it is made of its own rows alone. The largest gate goes off all of them first, so that no
//! exponential runs over; that changes no share.
//!
//! **The gates have the weight of the row's place in its block already**: it was added where the
//! raw row was made and stored (`coral/lookup-in-block`), and neither the operator nor this adds
//! it. Values and gates of a raw row lie in one line of the store, so a text cuts the two out of
//! what it read (`lemma_part_of_line`).
//!
//! What is shown (`lemma_entries`) is of any list of rows, each by itself: a program may make the
//! entries of the rows that close a block alone.
use super::dense::{format, in_format};
use crate::builder::{same_element, same_shape, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::builder::{alike, lengths_left, sliced_from, together};
use crate::ir::{BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    experts::weights::{lemma_cancel, lemma_powers, powers},
    greedy::lemma_folded_same,
    indices::{lemma_folded_sum, lemma_length_of_line},
    last_rows::*,
    rows::*,
};
use crate::meaning::RunStart;
use crate::why::EmitError;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::{
    sum::*,
    vector::{softmax, softmax_den},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::*;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

#[cfg(test)]
mod tests;

verus! {

// ---------------------------------------------------------------- The sizes and the calls
/// The sizes of an entry's arrays.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct EntrySizes {
    /// The rows that get an entry.
    pub rows: u64,
    /// The places that each is made of: those of a block, or of two.
    pub most: u64,
    /// The numbers of an entry.
    pub width: u64,
}

/// Element `[i, p, e]`.
pub(crate) open spec fn at_three(v: HloValue, c: int, (i, p, e): (int, int, int)) -> HloNum {
    (v.at)(c, seq![i, p, e])
}

impl EntrySizes {
    /// The type of an entry a row.
    pub(crate) open spec fn one(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, self.width] }
    }

    /// The type of the numbers at every place.
    pub(crate) open spec fn each(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, self.most, self.width] }
    }

    /// `x` where the mark says that there is a row, else `none`.
    pub(crate) open spec fn marked(
        self,
        x: HloMeaning,
        there: HloMeaning,
        none: Number,
    ) -> HloMeaning {
        let on = means::broadcast(
            seq![0usize, 1],
            there,
            Ty { element: Element::Bool, shape: self.each().shape },
        );
        means::select(on, x, means::constant(none, self.each()), self.each())
    }

    /// A number for each of a row's `width`, at every place.
    pub(crate) open spec fn over_places(self, x: HloMeaning) -> HloMeaning {
        means::broadcast(seq![0usize, 2], x, self.each())
    }

    /// `x` folded over the places.
    pub(crate) open spec fn of_places(self, f: Fold, x: HloMeaning) -> HloMeaning {
        means::reduce(f, seq![1usize], x, self.one())
    }

    /// The exponentials of the gates less the largest.
    pub(crate) open spec fn raised(self, gates: HloMeaning) -> HloMeaning {
        let top = self.over_places(self.of_places(Fold::Maximum, gates));
        means::unary(
            UnaryOperation::Exponential,
            means::binary(BinaryOperation::Subtract, gates, top, self.each()),
            self.each(),
        )
    }

    /// The share of each place.
    pub(crate) open spec fn shares(self, gates: HloMeaning) -> HloMeaning {
        let all = self.raised(gates);
        means::binary(
            BinaryOperation::Divide,
            all,
            self.over_places(self.of_places(Fold::Add, all)),
            self.each(),
        )
    }

    /// **The mean of the values by those shares.**
    pub(crate) open spec fn mean(self, values: HloMeaning, gates: HloMeaning) -> HloMeaning {
        self.of_places(
            Fold::Add,
            means::binary(BinaryOperation::Multiply, self.shares(gates), values, self.each()),
        )
    }
}

/// Each place has the numbers that count for its own block: `out` takes at place `p` the half
/// `p / block` of `x`.
#[verifier::opaque]
pub(crate) open spec fn own_halves(
    z: EntrySizes,
    block: u64,
    out: HloMeaning,
    x: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int, p: int, e: int|
        w.exact && 0 <= p < z.most && 0 <= e < z.width ==> #[trigger] at_three(out(w), c, (i, p, e))
            == at_three(x(w), c, (i, p, p / block as int * z.width + e))
}

/// The half of each row that counts at its place, where a row has two.
fn halves(b: &mut ModuleBuilder, x: Val, (block, width): (u64, u64), z: Ghost<EntrySizes>) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && 0 < block && z@.most == 2 * block && z@.width == width
            && old(b).type_of(x) == (Ty {
            element: Element::F32,
            shape: seq![z@.rows, z@.most, (2 * width) as u64],
        }) && 2 * width <= u64::MAX ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == z@.each()
            &&& own_halves(z@, block, final(b).m(v), old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (Some(most), Some(all)) = (block.checked_mul(2), width.checked_mul(2)) else {
        return Err(EmitError::Shape { at: "block-entry", why: "more places than are counted" });
    };
    let first = b.slice(x, 1, 0, block)?;
    let ghost m_first = b.m(first);
    let first = b.slice(first, 2, 0, width)?;
    let own = b.slice(x, 1, block, most)?;
    let ghost m_own = b.m(own);
    let own = b.slice(own, 2, width, all)?;
    let ghost (left, right, laid) = (b.m(first), b.m(own), *b);
    let parts = [first, own];
    let made = b.concatenate(&parts, 1)?;
    proof {
        if old(b).wf() && old(b).has(x) && 0 < block && z@.most == 2 * block && z@.width == width
            && old(b).type_of(x) == (Ty {
            element: Element::F32,
            shape: seq![z@.rows, z@.most, (2 * width) as u64],
        }) {
            let part = Ty { element: Element::F32, shape: seq![z@.rows, block, width] };
            let tys = parts@.map_values(|p: Val| laid.type_of(p));
            assert(laid.type_of(first).shape =~= part.shape);
            assert(laid.type_of(own).shape =~= part.shape);
            assert(tys =~= seq![part, part]);
            assert(together(tys, 1) == most) by {
                reveal_with_fuel(together, 3);
                assert(tys.drop_last() =~= seq![part]);
                assert(seq![part].drop_last() =~= Seq::<Ty>::empty());
            }
            assert(b.type_of(made).shape =~= z@.each().shape);
            assert(parts@.map_values(|p: Val| laid.m(p)) =~= seq![left, right]);
            let wide = Ty { element: Element::F32, shape: seq![z@.rows, block, all] };
            assert(old(b).type_of(x).shape.update(1, block) =~= wide.shape);
            assert(wide.shape.update(2, width) =~= part.shape);
            lemma_halves(z@, block, old(b).m(x), (m_first, m_own), (wide, part));
        }
    }
    Ok(made)
}

/// The two cuts and what they give one behind the other.
proof fn lemma_halves(
    z: EntrySizes,
    block: u64,
    x: HloMeaning,
    (m_first, m_own): (HloMeaning, HloMeaning),
    (wide, part): (Ty, Ty),
)
    requires
        0 < block && z.most == 2 * block && 2 * z.width <= u64::MAX,
        part == (Ty { element: Element::F32, shape: seq![z.rows, block, z.width] }),
        m_first == means::slice(sliced_from(3, 1, 0), x, wide),
        m_own == means::slice(sliced_from(3, 1, block), x, wide),
    ensures
        own_halves(
            z,
            block,
            means::concatenate(
                1,
                seq![
                    means::slice(sliced_from(3, 2, 0), m_first, part),
                    means::slice(sliced_from(3, 2, z.width), m_own, part),
                ],
                z.each(),
            ),
            x,
        ),
{
    let left = means::slice(sliced_from(3, 2, 0), m_first, part);
    let right = means::slice(sliced_from(3, 2, z.width), m_own, part);
    let out = means::concatenate(1, seq![left, right], z.each());
    assert forall|w: RunStart, c: int, i: int, p: int, e: int|
        w.exact && 0 <= p < z.most && 0 <= e < z.width implies #[trigger] at_three(
        out(w),
        c,
        (i, p, e),
    ) == at_three(x(w), c, (i, p, p / block as int * z.width + e)) by {
        let parts = means::all_in(seq![left, right], w);
        let at = seq![i, p, e];
        assert(parts =~= seq![left(w), right(w)]);
        assert(parts.drop_first() =~= seq![right(w)]);
        reveal_with_fuel(behind, 3);
        if p < block {
            vstd::arithmetic::div_mod::lemma_basic_div(p, block as int);
            lemma_cut((m_first, part), (2, 0), (w, c), at);
            assert(at.update(2, e + 0) =~= at);
            lemma_cut((x, wide), (1, 0), (w, c), at);
            assert(at.update(1, p + 0) =~= at);
            assert(0 * z.width + e == e);
        } else {
            let q = p - block;
            assert(p / block as int == 1) by {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    p,
                    block as int,
                    1,
                    q,
                );
            }
            let there = at.update(1, q);
            assert(there =~= seq![i, q, e]);
            lemma_cut((m_own, part), (2, z.width), (w, c), there);
            let next = there.update(2, e + z.width);
            lemma_cut((x, wide), (1, block), (w, c), next);
            assert(next.update(1, q + block) =~= seq![i, p, 1 * z.width + e]);
        }
    }
    reveal(own_halves);
}

/// An element of a cut along one dimension.
proof fn lemma_cut(
    (x, to): (HloMeaning, Ty),
    (dim, from): (int, u64),
    (w, c): (RunStart, int),
    i: HloIndex,
)
    requires
        i.len() == 3 && 0 <= dim < 3 && w.exact,
    ensures
        (means::slice(sliced_from(3, dim, from), x, to)(w).at)(c, i) == (x(w).at)(
            c,
            i.update(dim, i[dim] + from),
        ),
{
    let s = sliced_from(3, dim, from);
    assert(Seq::new(i.len(), |d: int| i[d] + s[d]) =~= i.update(dim, i[dim] + from));
}

/// `many` numbers of each member, from number `from` on.
pub(crate) open spec fn part_of_lines(members: Seq<TensorNumbers>, (from, many): (int, int)) -> Seq<
    TensorNumbers,
> {
    Seq::new(
        members.len(),
        |m: int| TensorNumbers { numbers: members[m].numbers.subrange(from, from + many) },
    )
}

/// **What is cut out of the lines that were read stands as they do**, by the same mark: the values
/// of a raw row, or its gates.
pub(crate) proof fn lemma_part_of_line(
    (x, there): (HloMeaning, HloMeaning),
    (from, many, to): (u64, int, Ty),
    (w, c, t): (RunStart, int, int),
    places: int,
    members: Seq<TensorNumbers>,
)
    requires
        w.exact && 0 <= many && stands_last((x(w), there(w)), (c, t), places, members),
        forall|m: int| 0 <= m < members.len() ==> from + many <= (#[trigger] members[m]).len(),
    ensures
        stands_last(
            (means::slice(sliced_from(3, 2, from), x, to)(w), there(w)),
            (c, t),
            places,
            part_of_lines(members, (from as int, many)),
        ),
{
    let (cut, parts) = (
        means::slice(sliced_from(3, 2, from), x, to)(w),
        part_of_lines(members, (from as int, many)),
    );
    let first = places - members.len();
    assert forall|p: int, e: int|
        first <= p < places && 0 <= e < parts[p - first].len() implies #[trigger] number_at(
        cut,
        c,
        (t, p),
        e,
    ) == parts[p - first].get(e) by {
        let i = seq![t, p, e];
        assert(from + many <= members[p - first].len());
        lemma_cut((x, to), (2, from), (w, c), i);
        assert(i.update(2, e + from) =~= seq![t, p, e + from]);
        assert(number_at(x(w), c, (t, p), e + from) == members[p - first].get(e + from));
    }
    assert(parts.len() - places == -first);
}

/// The calls of the mean ([`EntrySizes::mean`]), of the numbers at every place and of the mark.
fn mean_of(
    b: &mut ModuleBuilder,
    (values, gates, there): (Val, Val, Val),
    z: Ghost<EntrySizes>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(values) && old(b).has(gates) && old(b).has(there) && old(
            b,
        ).type_of(values) == z@.each() && old(b).type_of(gates) == z@.each() && old(b).type_of(
            there,
        ).element is Bool ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            z@.one(),
            z@.mean(
                z@.marked(old(b).m(values), old(b).m(there), Number::Int(0)),
                z@.marked(old(b).m(gates), old(b).m(there), Number::MinusInfinity),
            ),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let each = slice_to_vec(b.shape(values));
    let (along, rows, ends): ([usize; 1], [usize; 2], [usize; 2]) = ([1], [0, 1], [0, 2]);
    proof {
        lemma_places_left(z@.rows, z@.most, z@.width);
        assert(along@ =~= seq![1usize] && rows@ =~= seq![0usize, 1] && ends@ =~= seq![0usize, 2]);
    }
    let on = b.broadcast(there, &each, &rows)?;
    let none = b.constant(Number::Int(0), Element::F32, &each)?;
    let values = b.select(on, values, none)?;
    let none = b.constant(Number::MinusInfinity, Element::F32, &each)?;
    let gates = b.select(on, gates, none)?;
    let top = b.reduce(Fold::Maximum, gates, &along)?;
    let top = b.broadcast(top, &each, &ends)?;
    let less = b.binary(BinaryOperation::Subtract, gates, top)?;
    let raised = b.unary(UnaryOperation::Exponential, less)?;
    let all = b.reduce(Fold::Add, raised, &along)?;
    let all = b.broadcast(all, &each, &ends)?;
    let shares = b.binary(BinaryOperation::Divide, raised, all)?;
    let parts = b.binary(BinaryOperation::Multiply, shares, values)?;
    b.reduce(Fold::Add, parts, &along)
}

/// Whether the module has a value of this type there.
fn is_array(b: &ModuleBuilder, x: Val, element: Element, shape: &[u64]) -> (r: bool)
    ensures
        r ==> b.has(x) && b.type_of(x) == (Ty { element, shape: shape@ }),
{
    b.knows(x) && same_element(b.element(x), element) && same_shape(b.shape(x), shape)
}

/// `coral/block-entry`, words block, before, width, format, of the last rows of each request:
/// `values` and `gates` in f32, `[rows, most, all]`, and the mark `there`, `[rows, most]`.
///
/// # Errors
/// Words of no such operator, or arrays that do not fit them.
pub(crate) fn block_entry(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    (values, gates, there): (Val, Val, Val),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[2]]
            &&& makes_entries(
                attr_words(words@),
                rows,
                (old(b).m(values), old(b).m(gates), old(b).m(there)),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "block-entry";
    if words.len() != 4 || words[0] == 0 || words[1] > 1 || words[2] == 0 {
        return Err(EmitError::Shape { at: AT, why: "the words are of no such entry" });
    }
    let (block, width, stored) = (words[0], words[2], format(AT, words[3])?);
    let (Some(most), Some(all)) = (
        block.checked_mul(words[1] + 1),
        width.checked_mul(words[1] + 1),
    ) else {
        return Err(EmitError::Shape { at: AT, why: "more places than are counted" });
    };
    let given = [rows, most, all];
    let marks = [rows, most];
    if !is_array(b, values, Element::F32, &given) || !is_array(b, gates, Element::F32, &given)
        || !is_array(b, there, Element::Bool, &marks) {
        return Err(EmitError::Shape { at: AT, why: "the rows are not as the words say" });
    }
    let ghost z = EntrySizes { rows, most, width };
    let ghost was = *b;
    proof {
        lemma_once_or_twice(block as int, words@[1] + 1);
        lemma_once_or_twice(width as int, words@[1] + 1);
        assert(given@ =~= seq![rows, most, all] && marks@ =~= seq![rows, most]);
        assert(words@[1] == 0 ==> given@ == z.each().shape);
    }
    let (own_values, own_gates) = if words[1] == 1 {
        (halves(b, values, (block, width), Ghost(z))?, halves(b, gates, (block, width), Ghost(z))?)
    } else {
        proof {
            lemma_one_half(z, block, b.m(values));
            lemma_one_half(z, block, b.m(gates));
        }
        (values, gates)
    };
    let ghost (m_values, m_gates) = (b.m(own_values), b.m(own_gates));
    let mean = mean_of(b, (own_values, own_gates, there), Ghost(z))?;
    let ghost m_mean = b.m(mean);
    let made = in_format(b, mean, stored)?;
    proof {
        if was.wf() {
            let ws = attr_words(words@);
            assert(ws =~= seq![block as nat, words@[1] as nat, width as nat, words@[3] as nat]);
            assert(entry_fits(ws, z));
            assert(b.type_of(made).shape == z.one().shape);
            b.lemma_typed_as(made);
            lemma_entries(
                ws,
                z,
                (was.m(values), was.m(gates), was.m(there)),
                (m_values, m_gates),
                (m_mean, b.m(made), stored),
            );
        }
    }
    Ok(made)
}

// ---------------------------------------------------------------- What it is
/// An operator's two operands, each a list of rows of f32.
pub(crate) open spec fn two_lists(v: ListMeaning, g: ListMeaning) -> Seq<OperandMeaning> {
    seq![OperandMeaning::List(Element::F32, v), OperandMeaning::List(Element::F32, g)]
}

/// **`out` is the operator's entry of each row's list**, of values and of gates, in each run in
/// which the arrays have that row's list at the end of its places. Which item the row is for is the
/// list's own word.
#[verifier::opaque]
pub(crate) open spec fn makes_entries(
    words: Seq<nat>,
    rows: u64,
    (values, gates, there): (HloMeaning, HloMeaning, HloMeaning),
    out: HloMeaning,
) -> bool {
    let most = ((1 + words[1]) * words[0]) as int;
    forall|v: ListMeaning, g: ListMeaning, w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows && stands_last(
            (values(w), there(w)),
            (c, i),
            most,
            v(w, c, i),
        ) && stands_last((gates(w), there(w)), (c, i), most, g(w, c, i)) ==> #[trigger] lowers_at::<
            ShapedOp<BlockEntry>,
        >(words, two_lists(v, g), out, w, c, i)
}

/// A number once is that number, and twice is two of it.
proof fn lemma_once_or_twice(n: int, k: int)
    requires
        0 <= n && 1 <= k <= 2,
    ensures
        n * k == k * n && k * n == (if k == 1 {
            n
        } else {
            2 * n
        }),
{
    vstd::arithmetic::mul::lemma_mul_basics(n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, k);
    if k == 1 {
        vstd::arithmetic::mul::lemma_mul_inequality(k, 1, n);
        vstd::arithmetic::mul::lemma_mul_inequality(1, k, n);
    } else {
        let twice = 2int;
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(n, 1, 1);
        vstd::arithmetic::mul::lemma_mul_inequality(k, twice, n);
        vstd::arithmetic::mul::lemma_mul_inequality(twice, k, n);
    }
}

/// A row that has one half counts with all its numbers.
proof fn lemma_one_half(z: EntrySizes, block: u64, x: HloMeaning)
    requires
        z.most == block && 0 < block,
    ensures
        own_halves(z, block, x, x),
{
    assert forall|w: RunStart, c: int, i: int, p: int, e: int|
        w.exact && 0 <= p < z.most && 0 <= e < z.width implies #[trigger] at_three(
        x(w),
        c,
        (i, p, e),
    ) == at_three(x(w), c, (i, p, p / block as int * z.width + e)) by {
        vstd::arithmetic::div_mod::lemma_basic_div(p, block as int);
        assert(0 * z.width + e == e);
    }
    reveal(own_halves);
}

// ---------------------------------------------------------------- Folds over the places
/// Folding away the middle one of three dimensions leaves the other two.
proof fn lemma_places_left(rows: u64, most: u64, width: u64)
    ensures
        lengths_left(seq![rows, most, width], seq![1usize]) == seq![rows, width],
        left_of(3, seq![1usize]) == seq![0int, 2int],
        lengths(seq![rows, most, width], seq![1usize]) == seq![most],
{
    reveal_with_fuel(left_of, 4);
    let dims = seq![1usize];
    assert(dims[0] == 1usize);
    assert(dims.contains(1usize) && !dims.contains(0usize) && !dims.contains(2usize));
    assert(left_of(1, dims) =~= seq![0int]);
    assert(left_of(2, dims) =~= seq![0int]);
    assert(left_of(3, dims) =~= seq![0int, 2int]);
    assert(lengths_left(seq![rows, most, width], dims) =~= seq![rows, width]);
    assert(lengths(seq![rows, most, width], dims) =~= seq![most]);
}

/// The index of place `k` in such a fold.
proof fn lemma_at_place(most: u64, k: int, (i, e): (int, int))
    requires
        0 <= k < most,
    ensures
        woven(3, seq![1usize], unflat(seq![most], k), seq![i, e]) == seq![i, k, e],
{
    let dims = seq![1usize];
    lemma_places_left(0, most, 0);
    reveal_with_fuel(unflat, 2);
    assert(seq![most].drop_last() =~= Seq::<u64>::empty());
    assert(dims[0] == 1usize);
    assert(dims.contains(1usize) && !dims.contains(0usize) && !dims.contains(2usize));
    let left = left_of(3, dims);
    assert(left[0] == 0int && left[1] == 2int);
    assert(left.contains(0int) && left.contains(2int));
    assert(dims.index_of(1usize) == 0 && left.index_of(0int) == 0 && left.index_of(2int) == 1);
    assert(unflat(seq![most], k) =~= seq![k]) by {
        vstd::arithmetic::div_mod::lemma_small_mod(k as nat, most as nat);
    }
    assert(woven(3, dims, seq![k], seq![i, e]) =~= seq![i, k, e]);
}

/// Where a number is looked at: the run, the chip, the row and which of the row's numbers.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct OneNumber {
    /// The run.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The row.
    pub i: int,
    /// Which number.
    pub e: int,
}

impl OneNumber {
    /// Its element at place `p`.
    pub(crate) open spec fn at(self, x: HloMeaning, p: int) -> HloNum {
        at_three(x(self.w), self.c, (self.i, p, self.e))
    }

    /// The element of an array without places.
    pub(crate) open spec fn of(self, x: HloMeaning) -> HloNum {
        cell(x(self.w), self.c, self.i, self.e)
    }
}

/// A fold over the places, for one number.
proof fn lemma_folded(z: EntrySizes, f: Fold, x: HloMeaning, n: OneNumber)
    requires
        x(n.w).ty.shape == z.each().shape && n.w.exact,
    ensures
        n.of(z.of_places(f, x)) == folded(f, Element::F32, |k: int| n.at(x, k), z.most as int),
{
    let v = x(n.w);
    lemma_places_left(z.rows, z.most, z.width);
    lemma_length_of_line(z.rows, z.most);
    let sizes = lengths(v.ty.shape, seq![1usize]);
    let g = |k: int| (v.at)(n.c, woven(3, seq![1usize], unflat(sizes, k), seq![n.i, n.e]));
    let h = |k: int| n.at(x, k);
    assert forall|k: int| 0 <= k < z.most implies #[trigger] g(k) == h(k) by {
        lemma_at_place(z.most, k, (n.i, n.e));
    }
    lemma_folded_same(f, Element::F32, g, h, z.most as int);
    reveal(reduce);
}

/// The largest of some numbers behind some that are minus infinity is a number.
proof fn lemma_folded_top(g: spec_fn(int) -> HloNum, gates: Tensor, gap: int, n: int) -> (top: real)
    requires
        0 <= gap < n <= gap + gates.len(),
        forall|k: int| 0 <= k < gap ==> #[trigger] g(k) is Low,
        forall|k: int| gap <= k < n ==> #[trigger] g(k) == HloNum::Real(gates[k - gap]),
    ensures
        folded(Fold::Maximum, Element::F32, g, n) == HloNum::Real(top),
    decreases n,
{
    assert(g(n - 1) == HloNum::Real(gates[n - 1 - gap]));
    if n == 1 {
        gates[0]
    } else {
        reveal(two);
        reveal(two_reals);
        let last = gates[n - 1 - gap];
        if n == gap + 1 {
            lemma_folded_low(g, gap);
            last
        } else {
            let top = lemma_folded_top(g, gates, gap, n - 1);
            if top >= last {
                top
            } else {
                last
            }
        }
    }
}

/// The largest of minus infinities is one.
proof fn lemma_folded_low(g: spec_fn(int) -> HloNum, n: int)
    requires
        1 <= n && forall|k: int| 0 <= k < n ==> #[trigger] g(k) is Low,
    ensures
        folded(Fold::Maximum, Element::F32, g, n) is Low,
    decreases n,
{
    assert(g(n - 1) is Low);
    if n > 1 {
        lemma_folded_low(g, n - 1);
        reveal(two);
    }
}

/// What stands behind zeros adds up to the same.
proof fn lemma_behind_zeros(h: spec_fn(int) -> real, g: spec_fn(int) -> real, gap: int, n: int)
    requires
        0 <= gap && 0 <= n,
        forall|p: int| 0 <= p < gap ==> #[trigger] h(p) == 0real,
        forall|m: int| 0 <= m < n ==> #[trigger] g(m) == h(m + gap),
    ensures
        sum_range(h, 0, gap + n) == sum_range(g, 0, n),
{
    lemma_sum_range_split(h, 0, gap, gap + n);
    lemma_sum_range_zero(h, 0, gap);
    lemma_sum_range_shift(h, g, gap, 0, n);
}

// ---------------------------------------------------------------- One number
/// The gates of one number at the places, and its values: `gap` places have no row.
#[verifier::opaque]
spec fn has_places(
    z: EntrySizes,
    (values, gates): (HloMeaning, HloMeaning),
    n: OneNumber,
    gap: int,
    (v, g): (Tensor, Tensor),
) -> bool {
    &&& n.w.exact && 0 <= gap && 1 <= g.len() && v.len() == g.len() && z.most == gap + g.len()
    &&& values(n.w).ty == z.each() && gates(n.w).ty == z.each()
    &&& forall|p: int| 0 <= p < gap ==> #[trigger] n.at(gates, p) is Low
    &&& forall|p: int| gap <= p < z.most ==> #[trigger] n.at(gates, p) == HloNum::Real(g[p - gap])
    &&& forall|p: int| 0 <= p < gap ==> #[trigger] n.at(values, p) == HloNum::Real(0real)
    &&& forall|p: int| gap <= p < z.most ==> #[trigger] n.at(values, p) == HloNum::Real(v[p - gap])
}

/// The exponential at place `p`, less the largest gate `top`.
spec fn lifted(g: Tensor, top: real, gap: int) -> spec_fn(int) -> real {
    |p: int|
        if p < gap {
            0real
        } else {
            exp(g[p - gap] - top)
        }
}

/// A number that is the same at every place.
proof fn lemma_over_places(z: EntrySizes, x: HloMeaning, n: OneNumber, p: int)
    requires
        n.w.exact,
    ensures
        n.at(z.over_places(x), p) == n.of(x),
{
    let (dims, i) = (seq![0usize, 2], seq![n.i, p, n.e]);
    assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![n.i, n.e]);
}

/// The exponentials, and what they add up to.
proof fn lemma_raised(
    z: EntrySizes,
    (values, gates): (HloMeaning, HloMeaning),
    n: OneNumber,
    gap: int,
    (v, g): (Tensor, Tensor),
) -> (top: real)
    requires
        has_places(z, (values, gates), n, gap, (v, g)),
    ensures
        forall|p: int|
            0 <= p < z.most ==> #[trigger] n.at(z.raised(gates), p) == HloNum::Real(
                lifted(g, top, gap)(p),
            ),
        n.of(z.of_places(Fold::Add, z.raised(gates))) == HloNum::Real(exp(-top) * softmax_den(g)),
{
    reveal(has_places);
    let all = |p: int| n.at(gates, p);
    lemma_folded(z, Fold::Maximum, gates, n);
    let top = lemma_folded_top(all, g, gap, z.most as int);
    let most = z.of_places(Fold::Maximum, gates);
    let h = lifted(g, top, gap);
    assert forall|p: int| 0 <= p < z.most implies #[trigger] n.at(z.raised(gates), p)
        == HloNum::Real(h(p)) by {
        lemma_over_places(z, most, n, p);
        reveal(two);
        reveal(two_reals);
        reveal(one);
        if p < gap {
            assert(n.at(gates, p) is Low);
        } else {
            assert(n.at(gates, p) == HloNum::Real(g[p - gap]));
        }
    }
    lemma_folded(z, Fold::Add, z.raised(gates), n);
    let raised = |p: int| n.at(z.raised(gates), p);
    lemma_folded_sum(Element::F32, raised, h, z.most as int);
    lemma_powers(g, top);
    lemma_behind_zeros(h, powers(g, top), gap, g.len() as int);
    top
}

/// **One number of a mean** is the sum of its values by the softmax of its gates.
proof fn lemma_mean(
    z: EntrySizes,
    (values, gates): (HloMeaning, HloMeaning),
    n: OneNumber,
    gap: int,
    (v, g): (Tensor, Tensor),
)
    requires
        has_places(z, (values, gates), n, gap, (v, g)),
    ensures
        n.of(z.mean(values, gates)) == HloNum::Real(
            sum_range(|m: int| softmax(g)[m] * v[m], 0, g.len() as int),
        ),
{
    let top = lemma_raised(z, (values, gates), n, gap, (v, g));
    reveal(has_places);
    lemma_powers(g, top);
    let (h, u, d) = (lifted(g, top, gap), exp(-top), softmax_den(g));
    let raised = z.raised(gates);
    let parts = means::binary(BinaryOperation::Multiply, z.shares(gates), values, z.each());
    let own = |p: int|
        if p < gap {
            0real
        } else {
            v[p - gap]
        };
    let term = |p: int| h(p) / (u * d) * own(p);
    let want = |m: int| softmax(g)[m] * v[m];
    assert(u * d > 0real) by {
        lemma_cancel(u, 1real, d);
    }
    assert forall|p: int| 0 <= p < z.most implies #[trigger] n.at(parts, p) == HloNum::Real(
        term(p),
    ) by {
        lemma_over_places(z, z.of_places(Fold::Add, raised), n, p);
        assert(n.at(raised, p) == HloNum::Real(h(p)));
        assert(n.at(values, p) == HloNum::Real(own(p)));
        reveal(two);
        reveal(two_reals);
    }
    lemma_folded(z, Fold::Add, parts, n);
    lemma_folded_sum(Element::F32, |p: int| n.at(parts, p), term, z.most as int);
    assert forall|p: int| 0 <= p < gap implies #[trigger] term(p) == 0real by {
        let share = h(p) / (u * d);
        assert(share * 0real == 0real);
    }
    assert forall|m: int| 0 <= m < g.len() implies #[trigger] want(m) == term(m + gap) by {
        assert(powers(g, top)(m) == u * exp(g[m]));
        lemma_cancel(u, exp(g[m]), d);
    }
    lemma_behind_zeros(term, want, gap, g.len() as int);
}

// ---------------------------------------------------------------- One row
/// The numbers for `e` of the last members of a list, at the places that have one.
spec fn read_numbers(words: Seq<nat>, x: Seq<Tensor>, e: int) -> Tensor {
    let most = (1 + words[1]) * words[0];
    Seq::new(
        steps_read(x.len(), most),
        |m: int| read_at(words, x, m)[column_at(words, block_place(words, x.len(), m), e)],
    )
}

/// Which place of which half a number is taken from.
proof fn lemma_column(words: Seq<nat>, p: int, e: int)
    requires
        words.len() == 4 && words[0] >= 1,
        0 <= p < (1 + words[1]) * words[0] && 0 <= e < words[2],
    ensures
        0 <= p / words[0] as int <= words[1],
        0 <= column_at(words, p, e) < (1 + words[1]) * words[2],
{
    let (block, width, q) = (words[0] as int, words[2] as int, p / words[0] as int);
    let halves = (1 + words[1]) as int;
    vstd::arithmetic::mul::lemma_mul_is_commutative(halves, block);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(p, block, halves);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(p, block);
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, halves, width);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width, q, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(q, width);
}

/// What a place has of a list, behind the mark: the member's number, or `none`.
proof fn lemma_marked(
    words: Seq<nat>,
    z: EntrySizes,
    given: Seq<TensorNumbers>,
    (x, there, halved): (HloMeaning, HloMeaning, HloMeaning),
    none: Number,
    (n, p): (OneNumber, int),
)
    requires
        entry_fits(words, z) && own_halves(z, words[0] as u64, halved, x),
        stands_last((x(n.w), there(n.w)), (n.c, n.i), z.most as int, given),
        has_members(words, given) && n.w.exact && 0 <= n.e < z.width && 0 <= p < z.most,
    ensures
        ({
            let (read, got) = (
                read_numbers(words, list_of(given), n.e),
                n.at(z.marked(halved, there, none), p),
            );
            let gap = z.most - read.len();
            if p < gap {
                got == number(none, Element::F32)
            } else {
                got == HloNum::Real(read[p - gap])
            }
        }),
{
    let (t, k) = (list_of(given), column_at(words, p, n.e));
    lemma_column(words, p, n.e);
    assert(t.len() == given.len()) by {
        reveal(list_of);
    }
    reveal(select);
    let (dims, i) = (seq![0usize, 1], seq![n.i, p, n.e]);
    assert(Seq::new(dims.len(), |d: int| i[dims[d] as int]) =~= seq![n.i, p]);
    let read = read_numbers(words, t, n.e);
    let (gap, j) = (z.most - read.len(), given.len() - z.most + p);
    assert(read.len() == given.len());
    assert(told_at(there(n.w), n.c, (n.i, p)) == truth(gap <= p));
    if gap <= p {
        assert(n.at(halved, p) == at_three(x(n.w), n.c, (n.i, p, k))) by {
            reveal(own_halves);
            assert(at_three(halved(n.w), n.c, (n.i, p, n.e)) == at_three(
                x(n.w),
                n.c,
                (n.i, p, p / words[0] as int * z.width + n.e),
            ));
        }
        reveal(has_members);
        assert(given[j].len() == (1 + words[1]) * words[2]);
        assert(number_at(x(n.w), n.c, (n.i, p), k) == given[j].get(k));
        reveal(is_list);
        reveal(list_of);
        assert(is_known(Element::F32, given[j].get(k)));
        assert(t[j][k] == real_of(given[j].get(k)));
        assert(block_place(words, t.len(), p - gap) == p);
        assert(read_at(words, t, p - gap) == t[j]);
    }
}

/// The two operands of a row, behind the mark, for number `e`.
proof fn lemma_has_places(
    words: Seq<nat>,
    z: EntrySizes,
    (lv, lg): (Seq<TensorNumbers>, Seq<TensorNumbers>),
    (values, gates, there): (HloMeaning, HloMeaning, HloMeaning),
    (own_values, own_gates): (HloMeaning, HloMeaning),
    n: OneNumber,
)
    requires
        entry_fits(words, z) && n.w.exact && 0 <= n.e < z.width,
        stands_last((values(n.w), there(n.w)), (n.c, n.i), z.most as int, lv),
        stands_last((gates(n.w), there(n.w)), (n.c, n.i), z.most as int, lg),
        has_members(words, lv) && has_members(words, lg) && 1 <= lg.len() == lv.len(),
        own_halves(z, words[0] as u64, own_values, values) && own_halves(
            z,
            words[0] as u64,
            own_gates,
            gates,
        ),
    ensures
        has_places(
            z,
            (
                z.marked(own_values, there, Number::Int(0)),
                z.marked(own_gates, there, Number::MinusInfinity),
            ),
            n,
            z.most - lg.len(),
            (read_numbers(words, list_of(lv), n.e), read_numbers(words, list_of(lg), n.e)),
        ),
{
    let (a, b) = (
        z.marked(own_values, there, Number::Int(0)),
        z.marked(own_gates, there, Number::MinusInfinity),
    );
    let (rv, rg) = (read_numbers(words, list_of(lv), n.e), read_numbers(words, list_of(lg), n.e));
    let gap = z.most - lg.len();
    assert(rv.len() == lv.len() && rg.len() == lg.len()) by {
        reveal(list_of);
    }
    assert forall|p: int| 0 <= p < z.most implies #[trigger] n.at(a, p) == HloNum::Real(
        if p < gap {
            0real
        } else {
            rv[p - gap]
        },
    ) by {
        lemma_marked(words, z, lv, (values, there, own_values), Number::Int(0), (n, p));
        reveal(number);
    }
    assert forall|p: int| 0 <= p < z.most implies #[trigger] n.at(b, p) == (if p < gap {
        HloNum::Low
    } else {
        HloNum::Real(rg[p - gap])
    }) by {
        lemma_marked(words, z, lg, (gates, there, own_gates), Number::MinusInfinity, (n, p));
        reveal(number);
    }
    assert(a(n.w).ty == z.each() && b(n.w).ty == z.each()) by {
        reveal(select);
    }
    reveal(has_places);
}

/// Number `e` of the operator's value is the mean of what is read by the softmax of the gates.
proof fn lemma_value(words: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int)
    requires
        ins.len() == 2 && ins[1].len() == ins[0].len(),
    ensures
        ({
            let (v, g) = (read_numbers(words, ins[0], e), read_numbers(words, ins[1], e));
            BlockEntry::at(words, ins, e) == sum_range(
                |m: int| softmax(g)[m] * v[m],
                0,
                g.len() as int,
            )
        }),
{
    let (v, g) = (read_numbers(words, ins[0], e), read_numbers(words, ins[1], e));
    let share = entry_shares(words, ins, e);
    assert(share == softmax(g)) by {
        reveal(entry_shares);
    }
    let theirs = |m: int|
        share[m] * read_at(words, ins[0], m)[column_at(
            words,
            block_place(words, ins[0].len(), m),
            e,
        )];
    let mine = |m: int| softmax(g)[m] * v[m];
    lemma_sum_range_ext(theirs, mine, 0, g.len() as int);
}

/// One row's entry, where the operator has one.
proof fn lemma_entry(
    words: Seq<nat>,
    z: EntrySizes,
    (v, g): (ListMeaning, ListMeaning),
    (values, gates, there): (HloMeaning, HloMeaning, HloMeaning),
    (own_values, own_gates): (HloMeaning, HloMeaning),
    out: HloMeaning,
    (w, c, i): (RunStart, int, int),
)
    requires
        entry_fits(words, z) && w.exact && 0 <= c < w.chips,
        stands_last((values(w), there(w)), (c, i), z.most as int, v(w, c, i)),
        stands_last((gates(w), there(w)), (c, i), z.most as int, g(w, c, i)),
        own_halves(z, words[0] as u64, own_values, values) && own_halves(
            z,
            words[0] as u64,
            own_gates,
            gates,
        ),
        float_format(out(w).ty.element) && out(w).ty.shape == seq![z.rows, z.width],
        same_numbers(
            out,
            z.mean(
                z.marked(own_values, there, Number::Int(0)),
                z.marked(own_gates, there, Number::MinusInfinity),
            ),
        ),
    ensures
        lowers_at::<ShapedOp<BlockEntry>>(words, two_lists(v, g), out, w, c, i),
{
    reveal(tensors_at);
    let xs = two_lists(v, g);
    let ins = tensors_of(xs, w, c, i);
    reveal(lowers_at);
    if all_known(xs, w, c, i) && ShapedOp::<BlockEntry>::exact(words, ins) is Some {
        let want = ShapedOp::<BlockEntry>::exact(words, ins)->0;
        let (lv, lg) = (v(w, c, i), g(w, c, i));
        assert(is_list(Element::F32, lv) && is_list(Element::F32, lg) && ins[0] == list_of(lv)
            && ins[1] == list_of(lg)) by {
            reveal(all_known);
            assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some);
        }
        lemma_members(words, (lv, lg), ins);
        let (a, b) = (
            z.marked(own_values, there, Number::Int(0)),
            z.marked(own_gates, there, Number::MinusInfinity),
        );
        assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(out(w), c, i, e)
            == HloNum::Real(want[e]) by {
            let n = OneNumber { w, c, i, e };
            let read = (read_numbers(words, ins[0], e), read_numbers(words, ins[1], e));
            let own = (own_values, own_gates);
            lemma_has_places(words, z, (lv, lg), (values, gates, there), own, n);
            lemma_mean(z, (a, b), n, z.most - lg.len(), read);
            lemma_value(words, ins, e);
            assert(read.1.len() == ins[1].len());
            assert(n.of(z.mean(a, b)) == HloNum::Real(want[e]));
            assert(z.mean(a, b)(w).ty == z.one()) by {
                reveal(reduce);
            }
            reveal(same_numbers);
            assert(is_known(Element::F32, (z.mean(a, b)(w).at)(c, seq![i, e])));
        }
        lemma_row_is(out(w), c, i, want);
    }
}

/// Each member of a list has the words' length, and its numbers are known.
#[verifier::opaque]
spec fn has_members(words: Seq<nat>, l: Seq<TensorNumbers>) -> bool {
    is_list(Element::F32, l) && forall|j: int|
        0 <= j < l.len() ==> (#[trigger] l[j]).len() == (1 + words[1]) * words[2]
}

/// The members of two lists that the operator takes: as many of the one as of the other, and each
/// of the words' length.
proof fn lemma_members(
    words: Seq<nat>,
    (v, g): (Seq<TensorNumbers>, Seq<TensorNumbers>),
    ins: Seq<Seq<Tensor>>,
)
    requires
        words.len() == 4 && is_list(Element::F32, v) && is_list(Element::F32, g),
        ins.len() == 2 && ins[0] == list_of(v) && ins[1] == list_of(g),
        ShapedOp::<BlockEntry>::exact(words, ins) is Some,
    ensures
        ins[0].len() >= 1 && ins[1].len() == ins[0].len(),
        v.len() == ins[0].len() && g.len() == ins[1].len(),
        has_members(words, v) && has_members(words, g),
{
    let all = (1 + words[1]) * words[2];
    reveal(list_of);
    assert forall|j: int| 0 <= j < v.len() implies (#[trigger] v[j]).len() == all by {
        assert(ins[0][j].len() == v[j].len());
    }
    assert forall|j: int| 0 <= j < g.len() implies (#[trigger] g[j]).len() == all by {
        assert(ins[1][j].len() == g[j].len());
    }
    reveal(has_members);
}

/// The words are those of the operator, for these sizes.
spec fn entry_fits(words: Seq<nat>, z: EntrySizes) -> bool {
    &&& words.len() == 4 && 1 <= words[0] <= u64::MAX && words[2] == z.width
    &&& z.most == (1 + words[1]) * words[0]
}

/// **The calls give each row the operator's entry.**
proof fn lemma_entries(
    words: Seq<nat>,
    z: EntrySizes,
    (values, gates, there): (HloMeaning, HloMeaning, HloMeaning),
    (own_values, own_gates): (HloMeaning, HloMeaning),
    (mean, out, to): (HloMeaning, HloMeaning, Element),
)
    requires
        entry_fits(words, z) && float_format(to),
        own_halves(z, words[0] as u64, own_values, values) && own_halves(
            z,
            words[0] as u64,
            own_gates,
            gates,
        ),
        mean == z.mean(
            z.marked(own_values, there, Number::Int(0)),
            z.marked(own_gates, there, Number::MinusInfinity),
        ),
        same_numbers(out, mean) && typed_as(out, Ty { element: to, shape: seq![z.rows, z.width] }),
    ensures
        makes_entries(words, z.rows, (values, gates, there), out),
{
    reveal(makes_entries);
    reveal(typed_as);
    assert forall|v: ListMeaning, g: ListMeaning, w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows && stands_last(
            (values(w), there(w)),
            (c, i),
            z.most as int,
            v(w, c, i),
        ) && stands_last(
            (gates(w), there(w)),
            (c, i),
            z.most as int,
            g(w, c, i),
        ) implies #[trigger] lowers_at::<ShapedOp<BlockEntry>>(
        words,
        two_lists(v, g),
        out,
        w,
        c,
        i,
    ) by {
        let own = (own_values, own_gates);
        lemma_entry(words, z, (v, g), (values, gates, there), own, out, (w, c, i));
    }
}

} // verus!
