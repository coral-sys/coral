//! **The boxes of a kernel's tensor maps** ([`boxes_of`]): what the plan verifier checks for each
//! map (`coral_plan_devices::boxes`), taken from the maps that the launch digest covers. A box has
//! its map's sizes and strides, given by the same steps from which the packing computes them at the
//! launch, the bytes of an element, and whether the kernel writes through the map. The block that
//! one transfer moves is not part of it: the hardware clips that block at the map's sizes.
//!
//! The check matches boxes to the arguments that take one by their order alone. `lemma_box_of_run`
//! proves that the order is right: the argument that a tensor map is made from takes that map's
//! box.
use crate::layout::{elem_bytes_of, ByValue};
#[cfg(verus_keep_ghost)]
use crate::layout::args::{args_ask, ask_of, by_value_to, rows_ask, ParamSays};
#[cfg(verus_keep_ghost)]
use crate::layout::maps::all_without_maps;
#[cfg(verus_keep_ghost)]
use crate::layout::{
    by_value_view, elem_bytes, layout_view, map_view, maps_in, takes, ByValueView, ByteRun,
};
use coral_plan_devices::boxes::TensorBoxSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::slot_asks::{boxes_to, ArgumentRequirement};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// **`b` is the box of map `i` of parameter `v`.** If the map's element type is none that
/// `elem_bytes` knows, its box has 0 bytes per element, which the plan verifier refuses.
pub closed spec fn box_says(b: TensorBoxSpec, v: ByValueView, i: int) -> bool {
    &&& b.element_bytes == (match elem_bytes(v.maps[i].codes.0) {
        Some(n) => n,
        None => 0,
    })
    &&& b.size_expressions@ == v.steps && b.dims@ == v.maps[i].sizes.0 && b.strides@
        == v.maps[i].sizes.1 && b.written == v.maps[i].written
}

/// How many maps the first `n` parameters of `l` have.
pub closed spec fn maps_before(l: Seq<ByValueView>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        maps_before(l, n - 1) + l[n - 1].maps.len()
    }
}

/// `boxes` are those of the first `n` parameters of `l`, each parameter's in the order of its maps.
pub closed spec fn boxes_by(boxes: Seq<TensorBoxSpec>, l: Seq<ByValueView>, n: int) -> bool {
    &&& boxes.len() == maps_before(l, n)
    &&& forall|p: int, i: int|
        0 <= p < n && 0 <= i < l[p].maps.len() ==> #[trigger] box_says(
            boxes[maps_before(l, p) + i],
            l[p],
            i,
        )
}

/// **`boxes` are those of the parameters `l`**, in the order of their bytes in the launch.
pub closed spec fn boxes_say(boxes: Seq<TensorBoxSpec>, l: Seq<ByValueView>) -> bool {
    boxes_by(boxes, l, l.len() as int)
}

/// The maps of parameter `p` and of those before it are among the maps of the first `n` parameters.
proof fn lemma_maps_before(l: Seq<ByValueView>, p: int, n: int)
    requires
        0 <= p < n <= l.len(),
    ensures
        maps_before(l, p) + l[p].maps.len() <= maps_before(l, n),
    decreases n,
{
    if p < n - 1 {
        lemma_maps_before(l, p, n - 1);
    }
}

/// `b` is the box of map `i` of parameter `v`, field by field.
// verus-lint: allow(no-new-open-spec): five fields of a box, each a map's: what a reader of `lemma_map_stays` gets
pub open spec fn box_of_map(b: TensorBoxSpec, v: ByValue, i: int) -> bool {
    &&& b.size_expressions@ == v.steps@ && b.dims@ == v.maps@[i].dims@ && b.strides@
        == v.maps@[i].strides@ && b.written == v.maps@[i].written
    &&& b.element_bytes == (match elem_bytes(v.maps@[i].elem) {
        Some(n) => n,
        None => 0,
    })
}

/// **The box of map `i` of parameter `p` is in the list**, right after the boxes of the maps before
/// it.
pub proof fn lemma_box_said(boxes: Seq<TensorBoxSpec>, l: Seq<ByValue>, p: int, i: int)
    requires
        boxes_say(boxes, layout_view(l)),
        0 <= p < l.len() && 0 <= i < l[p].maps@.len(),
    ensures
        maps_before(layout_view(l), p) + i < boxes.len(),
        box_of_map(boxes[maps_before(layout_view(l), p) + i], l[p], i),
{
    let v = layout_view(l);
    assert(v[p] == by_value_view(l[p]) && v[p].maps[i] == map_view(l[p].maps@[i]));
    lemma_maps_before(v, p, v.len() as int);
    assert(box_says(boxes[maps_before(v, p) + i], v[p], i));
}

/// Appends the boxes of parameter `v`.
fn add_boxes(out: &mut Vec<TensorBoxSpec>, v: &ByValue)
    ensures
        final(out)@.len() == old(out)@.len() + v.maps@.len(),
        forall|k: int| 0 <= k < old(out)@.len() ==> final(out)@[k] == old(out)@[k],
        forall|i: int|
            0 <= i < v.maps@.len() ==> #[trigger] box_says(
                final(out)@[old(out)@.len() + i],
                by_value_view(*v),
                i,
            ),
{
    let mut i: usize = 0;
    while i < v.maps.len()
        invariant
            i <= v.maps@.len() && out@.len() == old(out)@.len() + i,
            forall|k: int| 0 <= k < old(out)@.len() ==> out@[k] == old(out)@[k],
            forall|k: int|
                0 <= k < i ==> #[trigger] box_says(out@[old(out)@.len() + k], by_value_view(*v), k),
        decreases v.maps@.len() - i,
    {
        let m = &v.maps[i];
        let elem = elem_bytes_of(m.elem).unwrap_or(0);
        let (steps, dims) = (slice_to_vec(v.steps.as_slice()), slice_to_vec(m.dims.as_slice()));
        let b = TensorBoxSpec {
            element_bytes: elem,
            size_expressions: steps,
            dims,
            strides: slice_to_vec(m.strides.as_slice()),
            written: m.written,
        };
        assert(by_value_view(*v).maps[i as int] == map_view(*m));
        out.push(b);
        i += 1;
    }
}

/// **The boxes of the maps of the parameters `l`.**
pub fn boxes_of(l: &[ByValue]) -> (r: Vec<TensorBoxSpec>)
    ensures
        boxes_say(r@, layout_view(l@)),
{
    let mut out: Vec<TensorBoxSpec> = Vec::new();
    let mut p: usize = 0;
    let ghost v = layout_view(l@);
    while p < l.len()
        invariant
            p <= l@.len() && v == layout_view(l@),
            boxes_by(out@, v, p as int),
        decreases l@.len() - p,
    {
        let ghost before = out@;
        add_boxes(&mut out, &l[p]);
        assert(v[p as int] == by_value_view(l@[p as int]));
        assert forall|q: int, i: int|
            0 <= q < p + 1 && 0 <= i < v[q].maps.len() implies #[trigger] box_says(
            out@[maps_before(v, q) + i],
            v[q],
            i,
        ) by {
            if q < p {
                lemma_maps_before(v, q, p as int);
                assert(box_says(before[maps_before(v, q) + i], v[q], i));
            }
        }
        p += 1;
    }
    out
}

// ---------------------------------------------------------------- The order of the two lists
/// `a` is a prefix of `b`.
spec fn starts(a: Seq<ArgumentRequirement>, b: Seq<ArgumentRequirement>) -> bool {
    a.len() <= b.len() && forall|k: int| 0 <= k < a.len() ==> a[k] == #[trigger] b[k]
}

/// How many boxes the first `n` slots take does not depend on the slots after them.
proof fn lemma_same_start(a: Seq<ArgumentRequirement>, b: Seq<ArgumentRequirement>, n: int)
    requires
        n <= a.len() && starts(a, b),
    ensures
        boxes_to(a, n) == boxes_to(b, n),
    decreases n,
{
    if n > 0 {
        lemma_same_start(a, b, n - 1);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// Two lists joined take as many boxes as the two take separately.
proof fn lemma_behind(a: Seq<ArgumentRequirement>, b: Seq<ArgumentRequirement>, n: int)
    requires
        0 <= n <= b.len(),
    ensures
        boxes_to(a + b, a.len() + n) == boxes_to(a, a.len() as int) + boxes_to(b, n),
    decreases n,
{
    if n > 0 {
        lemma_behind(a, b, n - 1);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    } else {
        lemma_same_start(a, a + b, a.len() as int);
    }
}

/// The arguments of the first `n` runs take one box for each map among those runs.
proof fn lemma_rows_take(rows: Seq<ByteRun>, n: int)
    ensures
        boxes_to(rows_ask(rows, n), rows_ask(rows, n).len() as int) == maps_in(rows, n),
    decreases n,
{
    if n > 0 {
        lemma_rows_take(rows, n - 1);
        let (a, b) = (rows_ask(rows, n - 1), rows_ask(rows, n));
        lemma_same_start(a, b, a.len() as int);
    }
}

/// The argument of run `i`, which holds a map, comes right after those of the runs before it.
proof fn lemma_row_at(rows: Seq<ByteRun>, i: int, n: int)
    requires
        0 <= i < n <= rows.len(),
        rows[i].run is Map,
    ensures
        starts(rows_ask(rows, i), rows_ask(rows, n)),
        rows_ask(rows, i).len() < rows_ask(rows, n).len(),
        rows_ask(rows, n)[rows_ask(rows, i).len() as int] == ask_of(rows[i]),
    decreases n,
{
    if i < n - 1 {
        lemma_row_at(rows, i, n - 1);
    } else {
        assert(takes(rows[i].run));
    }
}

/// Taking more parameters into account only appends to the arguments, and to the parameters passed
/// by value, of the first `m`.
proof fn lemma_longer(says: Seq<ParamSays>, sizes: Seq<usize>, m: int, n: int)
    requires
        0 <= m <= n <= says.len(),
    ensures
        starts(args_ask(says, m), args_ask(says, n)),
        by_value_to(says, sizes, m).len() <= by_value_to(says, sizes, n).len(),
        forall|k: int|
            0 <= k < by_value_to(says, sizes, m).len() ==> by_value_to(says, sizes, m)[k]
                == #[trigger] by_value_to(says, sizes, n)[k],
    decreases n,
{
    if m < n {
        lemma_longer(says, sizes, m, n - 1);
    }
}

/// Each parameter of `l` has as many maps as it has runs that hold one.
#[verifier::opaque]
pub open spec fn maps_whole(l: Seq<ByValueView>) -> bool {
    forall|q: int|
        0 <= q < l.len() ==> (#[trigger] l[q]).maps.len() == maps_in(
            l[q].spans,
            l[q].spans.len() as int,
        )
}

/// No parameter that is a single argument takes a box: a tensor map is always described by a run,
/// in a struct or alone.
#[verifier::opaque]
pub open spec fn boxes_in_rows(says: Seq<ParamSays>) -> bool {
    forall|p: int|
        0 <= p < says.len() ==> (#[trigger] says[p] matches ParamSays::One(k) ==> !(k.kind is Box))
}

/// The arguments of the first `n` parameters take as many boxes as those parameters have maps.
proof fn lemma_args_take(says: Seq<ParamSays>, sizes: Seq<usize>, l: Seq<ByValueView>, n: int)
    requires
        0 <= n <= says.len(),
        maps_whole(l) && boxes_in_rows(says),
        all_without_maps(l) == by_value_to(says, sizes, says.len() as int),
    ensures
        by_value_to(says, sizes, n).len() <= l.len(),
        boxes_to(args_ask(says, n), args_ask(says, n).len() as int) == maps_before(
            l,
            by_value_to(says, sizes, n).len() as int,
        ),
    decreases n,
{
    reveal(maps_whole);
    reveal(boxes_in_rows);
    lemma_longer(says, sizes, n, says.len() as int);
    if n > 0 {
        lemma_args_take(says, sizes, l, n - 1);
        let (a, q) = (args_ask(says, n - 1), by_value_to(says, sizes, n - 1).len() as int);
        match says[n - 1] {
            ParamSays::Rows(r) => {
                lemma_rows_take(r@, r@.len() as int);
                lemma_behind(
                    a,
                    rows_ask(r@, r@.len() as int),
                    rows_ask(r@, r@.len() as int).len() as int,
                );
                assert(by_value_to(says, sizes, n)[q].spans == r@);
                assert(all_without_maps(l)[q].spans == l[q].spans);
            },
            ParamSays::One(k) => {
                lemma_behind(a, seq![k], 1);
                assert(boxes_to(seq![k], 1) == boxes_to(seq![k], 0));
            },
        }
    }
}

/// **The argument that a tensor map is made from takes that map's box.** Run `i` of parameter `p`
/// holds a map. Its argument, which follows those of the parameters and runs before it, takes a
/// box. The number of arguments before it that take one equals the number of the kernel's maps
/// before this one: `maps_before` counts those of the by-value parameters before `p`, and `maps_in`
/// those of `p` itself. So the plan verifier's two lists, slots and boxes, are in the same order.
pub proof fn lemma_box_of_run(
    says: Seq<ParamSays>,
    sizes: Seq<usize>,
    l: Seq<ByValueView>,
    p: int,
    i: int,
) -> (q: int)
    requires
        maps_whole(l) && boxes_in_rows(says),
        all_without_maps(l) == by_value_to(says, sizes, says.len() as int),
        0 <= p < says.len(),
        says[p] matches ParamSays::Rows(r) && 0 <= i < r@.len() && r@[i].run is Map,
    ensures
        0 <= q < l.len() && q == by_value_to(says, sizes, p).len() && l[q].param == p as u32
            && l[q].spans == says[p]->Rows_0@,
        ({
            let (all, at) = (
                args_ask(says, says.len() as int),
                args_ask(says, p).len() + rows_ask(l[q].spans, i).len(),
            );
            at < all.len() && all[at as int].kind is Box && boxes_to(all, at as int) == maps_before(
                l,
                q,
            ) + maps_in(l[q].spans, i)
        }),
{
    let r = says[p]->Rows_0@;
    let (n, q) = (says.len() as int, by_value_to(says, sizes, p).len() as int);
    let (all, a, b) = (args_ask(says, n), args_ask(says, p), rows_ask(r, r.len() as int));
    let at = a.len() + rows_ask(r, i).len();
    lemma_longer(says, sizes, p + 1, n);
    lemma_args_take(says, sizes, l, p);
    assert(args_ask(says, p + 1) == a + b);
    assert(by_value_to(says, sizes, p + 1)[q].spans == r && by_value_to(says, sizes, p + 1)[q].param
        == p as u32);
    assert(all_without_maps(l)[q].spans == l[q].spans && all_without_maps(l)[q].param
        == l[q].param);
    lemma_row_at(r, i, r.len() as int);
    assert(all[at as int] == (a + b)[at as int]);
    assert(boxes_to(all, at as int) == boxes_to(a + b, at as int)) by {
        lemma_same_start(a + b, all, at as int);
    }
    lemma_behind(a, b, rows_ask(r, i).len() as int);
    lemma_same_start(rows_ask(r, i), b, rows_ask(r, i).len() as int);
    lemma_rows_take(r, i);
    q
}

/// The index among all parameters of the `q`-th parameter passed by value.
pub proof fn lemma_param_of(says: Seq<ParamSays>, sizes: Seq<usize>, q: int, n: int) -> (p: int)
    requires
        0 <= n <= says.len(),
        0 <= q < by_value_to(says, sizes, n).len(),
    ensures
        0 <= p < n && says[p] is Rows && by_value_to(says, sizes, p).len() == q,
        by_value_to(says, sizes, n)[q].spans == says[p]->Rows_0@,
    decreases n,
{
    if q < by_value_to(says, sizes, n - 1).len() {
        lemma_param_of(says, sizes, q, n - 1)
    } else {
        n - 1
    }
}

} // verus!
