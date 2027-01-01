//! **Rows that are joined to one** (`coral/concat`): on all inputs of the widths that its words say
//! the operator has a value, and each of its numbers is one of an input. `concat` takes its numbers
//! from all its inputs, so it is no [`HasResult`](super::operators::HasResult), which names one.
use super::lengths::*;
#[cfg(verus_keep_ghost)]
use super::operators::stands_in;
use super::values::NumbersFrom;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words};
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_row, row};
use coral_op_dense::copy::*;
use coral_op_dense::places::*;
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The words are those of joined rows, one width for each port, and each port has one member of so
/// many numbers.
pub open spec fn widths_fit(w: Seq<nat>, ys: Seq<PortSeen>) -> bool {
    &&& Concat::wf(w) && w.len() == ys.len() + 1
    &&& forall|k: int| 0 <= k < ys.len() ==> (#[trigger] ys[k]).one && ys[k].len == w[0] * w[k + 1]
}

/// Then the inputs are such rows.
pub open spec fn rows_fit(w: Seq<nat>, us: Seq<Seq<Tensor>>) -> bool {
    &&& Concat::wf(w) && w.len() == us.len() + 1
    &&& forall|k: int|
        0 <= k < us.len() ==> (#[trigger] us[k]).len() == 1 && us[k][0].len() == w[0] * w[k + 1]
}

/// So say the ports.
pub proof fn lemma_inputs_fit(w: Seq<nat>, us: Seq<Seq<Tensor>>, ys: Seq<PortSeen>)
    requires
        widths_fit(w, ys) && as_seen(us, ys),
    ensures
        rows_fit(w, us),
{
    assert forall|k: int| 0 <= k < us.len() implies (#[trigger] us[k]).len() == 1 && us[k][0].len()
        == w[0] * w[k + 1] by {
        assert(ys[k].one);
        assert(members_right(ys[k], us[k].len()));
    }
}

/// Whether a number is one that `n` says, over the ports' tensors `ins`; none is a chosen word.
pub open spec fn number_of(n: NumbersFrom, ins: Seq<Seq<Tensor>>) -> spec_fn(real) -> bool {
    |v: real|
        match n {
            NumbersFrom::Zeros => v == 0real,
            NumbersFrom::Port(p) => v == 0real || ins[p as int].len() >= 1 && stands_in(
                ins[p as int][0],
                v,
            ),
            NumbersFrom::Words(_) => false,
        }
}

/// The pieces of a row one after the other have the widths' sum, and their numbers are the pieces'.
proof fn lemma_flat(w: Seq<nat>, ts: Seq<Tensor>, z: spec_fn(real) -> bool)
    requires
        ts.len() < w.len(),
        forall|k: int| 0 <= k < ts.len() ==> (#[trigger] ts[k]).len() == w[k + 1],
        forall|k: int, c: int| 0 <= k < ts.len() && 0 <= c < ts[k].len() ==> z(#[trigger] ts[k][c]),
    ensures
        ts.flatten_alt().len() == width_upto(w, ts.len()),
        forall|c: int| 0 <= c < ts.flatten_alt().len() ==> z(#[trigger] ts.flatten_alt()[c]),
    decreases ts.len(),
{
    if ts.len() > 0 {
        let head = ts.drop_last();
        assert forall|k: int, c: int| 0 <= k < head.len() && 0 <= c < head[k].len() implies z(
            #[trigger] head[k][c],
        ) by {
            assert(head[k] == ts[k]);
            assert(z(ts[k][c]));
        }
        lemma_flat(w, head, z);
        let (all, front, last) = (ts.flatten_alt(), head.flatten_alt(), ts.last());
        assert(all == front.add(last));
        assert(last == ts[ts.len() - 1]);
        assert forall|c: int| 0 <= c < all.len() implies z(#[trigger] all[c]) by {
            if c < front.len() {
                assert(all[c] == front[c]);
            } else {
                assert(all[c] == ts[ts.len() - 1][c - front.len()]);
            }
        }
    }
}

/// **Joined rows have a value on all inputs of their widths**, and what holds of every number of
/// the inputs holds of its numbers.
pub proof fn lemma_joined(w: Seq<nat>, us: Seq<Seq<Tensor>>, z: spec_fn(real) -> bool) -> (t:
    Tensor)
    requires
        rows_fit(w, us),
        forall|k: int, e: int|
            0 <= k < us.len() && 0 <= e < us[k][0].len() ==> #[trigger] z(us[k][0][e]),
    ensures
        acceptable::<Concat>(w, us, t),
        t.len() == w[0] * width_upto(w, us.len()),
        forall|e: int| 0 <= e < t.len() ==> z(#[trigger] t[e]),
{
    let (n, width) = (us.len(), width_upto(w, us.len()));
    let f = |p: nat| pieces_at(w, us, p).flatten();
    let t = by_row(w[0], width, f);
    assert(acceptable::<Concat>(w, us, t)) by {
        reveal(concat_exact);
        reveal(single);
    }
    lemma_by_row_len(w[0], width, f);
    assert forall|e: int| 0 <= e < t.len() implies z(#[trigger] t[e]) by {
        let (p, c) = ((e / width as int) as nat, e % width as int);
        lemma_index_digits(e as nat, w[0], width);
        let ts = pieces_at(w, us, p);
        assert forall|k: int| 0 <= k < ts.len() implies (#[trigger] ts[k]).len() == w[k + 1] && (
        forall|x: int| 0 <= x < ts[k].len() ==> z(#[trigger] ts[k][x])) by {
            lemma_row(us[k][0], w[0], w[k + 1], p);
            assert forall|x: int| 0 <= x < ts[k].len() implies z(#[trigger] ts[k][x]) by {
                assert(ts[k][x] == us[k][0][(p * w[k + 1] + x) as int]);
                assert(z(us[k][0][(p * w[k + 1] + x) as int]));
            }
        }
        assert forall|k: int, x: int| 0 <= k < ts.len() && 0 <= x < ts[k].len() implies z(
            #[trigger] ts[k][x],
        ) by {
            assert(ts[k].len() == w[k + 1]);
        }
        lemma_flat(w, ts, z);
        ts.lemma_flatten_and_flatten_alt_are_equivalent();
        reveal(by_row);
        assert(t[e] == f(p)[c]);
    }
    t
}

/// How long joined rows are, if the words `w` fit the ports.
pub fn joined_len(w: &[u64], ys: &[PortSeen]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> widths_fit(attr_words(w@), ys@) && n == w@[0] * width_upto(
            attr_words(w@),
            ys@.len(),
        ),
{
    if Concat::check(w).is_none() || w.len() - 1 != ys.len() {
        return None;
    }
    let (mut width, mut k): (u64, usize) = (0, 0);
    while k < ys.len()
        invariant
            k <= ys@.len() && w@.len() == ys@.len() + 1,
            width == width_upto(attr_words(w@), k as nat),
            forall|i: int|
                0 <= i < k ==> (#[trigger] ys@[i]).one && ys@[i].len == w@[0] * w@[i + 1],
        decreases ys@.len() - k,
    {
        if !has_one(ys, k, product(w[0], w[k + 1])) {
            return None;
        }
        width = width.checked_add(w[k + 1])?;
        k += 1;
    }
    product(w[0], width)
}

} // verus!
