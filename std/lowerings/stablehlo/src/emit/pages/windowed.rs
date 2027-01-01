//! **An attention by a kernel that takes the pool as it lies**: with key heads, a window or a scale
//! of its own, one that only reads (`attend_as_it_lies`) and one that also stores the step's rows
//! (`store_as_it_lies`). The call is written for every such kernel, and the note
//! of it only for one that the signed list has with the window and the scale of the words: of
//! another nothing is believed, and the check refuses its node by name.
use super::{is_row_of, refuse, KeyValuePages};
use crate::builder::{copied_call, same_element, same_type, ModuleBuilder};
use crate::calls::{believed::sighted::sight, CallRole, PinnedCall};
use crate::checked::{
    attended::{windowed::WindowedNote, windowed_storing::StoredWindowedNote},
    note::LoweringNote,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    rows::typed_as,
    store::is_pool,
    storing_call::{gives_bf16_rows, StoringArrays},
    windowed_call::*,
    windowed_storing::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Whether `call` is by its role and its types an attention that takes the pool as it lies, in
/// bf16.
fn reads_as_it_lies(call: &PinnedCall) -> (r: bool)
    ensures
        r ==> {
            let s = |i: int| call.inputs@[i].spec().shape;
            &&& call.role is AttendPagedRead && call.inputs@.len() == 5 && in_bf16(*call)
            &&& is_pool(call.inputs@[1].spec())
            &&& s(0).len() == 3 && s(1).len() == 5 && s(2).len() == 2 && s(3).len() == 1 && s(
                4,
            ).len() == 1
            &&& 0 < s(0)[1] && 0 < s(0)[2] && 0 < s(1)[1] && 0 < s(1)[3]
            &&& s(0)[1] as int % s(1)[3] as int == 0 && s(1)[2] == 2 && s(1)[4] == s(0)[2]
            &&& s(3)[0] == s(2)[0] && s(4)[0] == s(2)[0] + 1
        },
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
    if !role || given.len() != 5 || gives.len() != 1 {
        return false;
    }
    let (q, p, l) = (&given[0].shape, &given[1].shape, &given[2].shape);
    let (n, s) = (&given[3].shape, &given[4].shape);
    if q.len() != 3 || p.len() != 5 || l.len() != 2 || n.len() != 1 || s.len() != 1 {
        return false;
    }
    let sizes = q[1] > 0 && q[2] > 0 && p[1] > 0 && p[3] > 0 && p[2] == 2 && p[4] == q[2];
    if !sizes || q[1] % p[3] != 0 || n[0] != l[0] || n[0] == u64::MAX || s[0] != n[0] + 1 {
        return false;
    }
    let places = match p[0].checked_mul(p[1]) {
        Some(places) => 0 < places && places <= i32::MAX as u64,
        None => false,
    };
    let elements = same_element(given[0].element, Element::Bf16) && same_element(
        given[1].element,
        Element::U16,
    );
    let r = places && elements && p[3].checked_mul(p[4]).is_some() && q[1].checked_mul(
        q[2],
    ).is_some() && same_type(&gives[0], &given[0]);
    proof {
        if r {
            reveal(in_bf16);
            reveal(is_pool);
        }
    }
    r
}

/// Whether the signed list has the kernel, with the window and the scale that the words ask for.
fn sees_as_asked(call: &PinnedCall, words: &[u64]) -> (r: bool)
    ensures
        r ==> fits_windowed(*call, attr_words(words@)),
{
    if !reads_as_it_lies(call) || words.len() != 9 {
        return false;
    }
    let Some(own) = sight(call) else {
        return false;
    };
    let (heads, kv_heads, dim) = (
        call.inputs[0].shape[1],
        call.inputs[1].shape[3],
        call.inputs[0].shape[2],
    );
    let window = if own.window == 0 {
        words[4] <= 1
    } else {
        words[4] == 2 && words[5] == own.window
    };
    let r = window && words[0] == 1 && words[1] == heads && words[2] == kv_heads && words[3] == dim
        && words[6] == 0 && words[8] == own.divisor && own.divisor > 0;
    proof {
        if r {
            lemma_fits_windowed(*call, attr_words(words@));
        }
    }
    r
}

/// The attention of each row of `queries` over the pages of `over`, by `call`: the queries go in by
/// their heads, the pool as it lies, and the rows come back as they went in.
///
/// # Errors
/// A value that is not of the kernel's type.
pub(super) fn attend_as_it_lies(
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
    if own.inputs.len() != 5 || own.inputs[0].shape.len() != 3 {
        return refuse("attend", "the kernel is no attention over pages");
    }
    let (rows, heads, dim) = (
        own.inputs[0].shape[0],
        own.inputs[0].shape[1],
        own.inputs[0].shape[2],
    );
    let wide = match heads.checked_mul(dim) {
        Some(n) => n,
        None => return refuse("attend", "a row has more numbers than are counted"),
    };
    if !is_row_of(b, queries, own.inputs[0].element, rows, wide) {
        return refuse("attend", "the queries are not the kernel's");
    }
    if !b.knows(over.pool) || !b.knows(over.pages) || !b.knows(over.lens) || !b.knows(over.starts) {
        return refuse("attend", "the pool or a table is no value of the module");
    }
    let noted = sees_as_asked(&own, words);
    let ghost kernel = own;
    let q = b.reshape(queries, &[rows, heads, dim])?;
    let ghost before = *b;
    let given = b.pinned_call(&own, &[q, over.pool, over.pages, over.lens, over.starts])?;
    if given.len() != 1 {
        return refuse("attend", "the kernel gives more than the rows");
    }
    let value = b.reshape(given[0], &[rows, wide])?;
    if !noted {
        return Ok(value);
    }
    let note = WindowedNote {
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
        let x = AttentionArrays {
            queries: was.m(queries),
            pool: was.m(over.pool),
            pages: was.m(over.pages),
            lens: was.m(over.lens),
            starts: was.m(over.starts),
        };
        let vs = [q, over.pool, over.pages, over.lens, over.starts]@;
        assert(vs =~= seq![q, over.pool, over.pages, over.lens, over.starts]);
        assert(fits_windowed(kernel, attr_words(words@)));
        assert(in_bf16(kernel)) by {
            reveal(fits_windowed);
        }
        let qt = kernel.inputs@[0].spec();
        assert(kernel.outputs@[0].spec() == qt && qt.element is Bf16) by {
            reveal(in_bf16);
        }
        assert([rows, heads, dim]@ =~= qt.shape);
        assert([rows, wide]@ =~= rows_of(kernel).shape);
        assert(was.type_of(queries).shape.len() == 2 && qt.shape.len() == 3);
        assert(before.m(q) == means::reshape(x.queries, qt)) by {
            assert(qt == (Ty { element: Element::Bf16, shape: [rows, heads, dim]@ }));
        }
        assert(before.type_of(vs[1]) == kernel.inputs@[1].spec());
        assert(before.type_of(vs[2]) == kernel.inputs@[2].spec());
        assert(before.type_of(vs[3]) == kernel.inputs@[3].spec());
        assert(before.type_of(vs[4]) == kernel.inputs@[4].spec());
        assert(vs.map_values(|v: Val| before.m(v)) =~= handed_as_it_lies(kernel, x));
        assert(b.m(value) == means::reshape(
            means::called(kernel.kernel(), handed_as_it_lies(kernel, x), 0, qt),
            rows_of(kernel),
        ));
        was.lemma_typed_as(queries);
        before.lemma_typed_as(over.pool);
        before.lemma_typed_as(over.pages);
        before.lemma_typed_as(over.lens);
        before.lemma_typed_as(over.starts);
        assert(calls_windowed(kernel, attr_words(words@), x, b.m(value))) by {
            reveal(calls_windowed);
        }
        b.lemma_keeps(was, queries);
        b.lemma_keeps(was, over.pool);
        b.lemma_keeps(was, over.pages);
        b.lemma_keeps(was, over.lens);
        b.lemma_keeps(was, over.starts);
        assert(note.words@ == words@);
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::AttendedWindowed(note));
    Ok(value)
}

/// Whether `call` stores and attends by its role and its types, with the pool as it lies, in bf16.
fn stores_as_it_lies(call: &PinnedCall) -> (r: bool)
    ensures
        r ==> {
            let s = |i: int| call.inputs@[i].spec().shape;
            &&& call.role is AttendPaged && call.inputs@.len() == 7 && gives_bf16_rows(*call)
            &&& is_pool(call.inputs@[3].spec()) && call.inputs@[3].spec().element is U16
            &&& call.inputs@[1].spec().element is Bf16 && call.inputs@[2].spec().element is Bf16
            &&& s(0).len() == 3 && 0 < s(0)[1] && 0 < s(0)[2]
            &&& s(1).len() == 3 && s(1)[0] == s(0)[0] && s(1)[1] == s(3)[3] && s(1)[2] == s(0)[2]
            &&& s(2) == s(1) && s(3).len() == 5 && 0 < s(3)[1] && 0 < s(3)[3]
            &&& s(3)[2] == 2 && s(3)[4] == s(0)[2] && s(0)[1] as int % s(3)[3] as int == 0
            &&& s(4).len() == 2 && s(5).len() == 1 && s(5)[0] == s(4)[0] && s(6).len() == 1
            &&& s(6)[0] == s(4)[0] + 1
        },
{
    let role = match call.role {
        CallRole::AttendPaged => true,
        CallRole::AttendPagedRead
        | CallRole::RecurrentStep
        | CallRole::ExpertsTiled
        | CallRole::AttendRunsRead
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => false,
    };
    let (given, gives) = (&call.inputs, &call.outputs);
    if !role || given.len() != 7 || gives.len() != 2 {
        return false;
    }
    let (q, k, p) = (&given[0].shape, &given[1].shape, &given[3].shape);
    let (l, n, s) = (&given[4].shape, &given[5].shape, &given[6].shape);
    if q.len() != 3 || k.len() != 3 || p.len() != 5 || l.len() != 2 || n.len() != 1 || s.len()
        != 1 {
        return false;
    }
    let sizes = q[1] > 0 && q[2] > 0 && p[1] > 0 && p[3] > 0 && p[2] == 2 && p[4] == q[2];
    if !sizes || q[1] % p[3] != 0 || n[0] != l[0] || n[0] == u64::MAX || s[0] != n[0] + 1 {
        return false;
    }
    let new = k[0] == q[0] && k[1] == p[3] && k[2] == q[2] && same_type(&given[2], &given[1]);
    let places = match p[0].checked_mul(p[1]) {
        Some(places) => 0 < places && places <= i32::MAX as u64,
        None => false,
    };
    let elements = same_element(given[0].element, Element::Bf16) && same_element(
        given[1].element,
        Element::Bf16,
    ) && same_element(given[3].element, Element::U16);
    let r = new && places && elements && p[3].checked_mul(p[4]).is_some() && q[1].checked_mul(
        q[2],
    ).is_some() && same_type(&gives[0], &given[0]) && same_type(&gives[1], &given[3]);
    proof {
        if r {
            reveal(gives_bf16_rows);
            reveal(is_pool);
        }
    }
    r
}

/// Whether the signed list has the storing kernel, with the window and the scale that the words ask
/// for.
fn stores_as_asked(call: &PinnedCall, words: &[u64]) -> (r: bool)
    ensures
        r ==> fits_storing(*call, attr_words(words@)),
{
    if !stores_as_it_lies(call) || words.len() != 9 {
        return false;
    }
    let Some(own) = sight(call) else {
        return false;
    };
    let (heads, kv_heads, dim) = (
        call.inputs[0].shape[1],
        call.inputs[3].shape[3],
        call.inputs[0].shape[2],
    );
    let window = if own.window == 0 {
        words[4] <= 1
    } else {
        words[4] == 2 && words[5] == own.window
    };
    let r = window && words[0] == 1 && words[1] == heads && words[2] == kv_heads && words[3] == dim
        && words[6] == 0 && words[8] == own.divisor && own.divisor > 0;
    proof {
        if r {
            lemma_fits_storing(*call, attr_words(words@));
        }
    }
    r
}

/// Such a call in the text, by what its results are.
proof fn lemma_stores_so(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, left): (HloMeaning, HloMeaning),
)
    requires
        fits_storing(call, words),
        typed_as(x.queries, rows_of(call)) && typed_as(x.keys, heads_of_rows(call)) && typed_as(
            x.values,
            heads_of_rows(call),
        ),
        typed_as(x.pool, call.inputs@[3].spec()) && typed_as(x.pages, call.inputs@[4].spec()),
        typed_as(x.lens, call.inputs@[5].spec()) && typed_as(x.starts, call.inputs@[6].spec()),
        out == means::reshape(
            means::called(call.kernel(), storing_lies(call, x), 0, call.outputs@[0].spec()),
            rows_of(call),
        ),
        left == means::called(call.kernel(), storing_lies(call, x), 1, call.outputs@[1].spec()),
    ensures
        stores_windowed(call, words, x, (out, left)),
{
    reveal(stores_windowed);
}

/// The step's `keys` and `values` stored in the pool `over` has, and each row's attention over the
/// pool behind them, both by `call`: the rows go in by their heads, the pool as it lies. The rows
/// come back as they went in, and the pool. `slots`, the launch's table, is named in the note
/// alone.
///
/// # Errors
/// A value that is not of the kernel's type.
pub(super) fn store_as_it_lies(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    (keys, values, slots): (Val, Val, Val),
    over: KeyValuePages,
    call: &PinnedCall,
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok((out, left)) ==> final(b).has(out) && final(b).has(left),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let own = copied_call(call);
    if own.inputs.len() != 7 || own.inputs[0].shape.len() != 3 || own.inputs[1].shape.len() != 3 {
        return refuse("attend", "the kernel is no attention over pages that stores");
    }
    let (rows, heads, dim) = (
        own.inputs[0].shape[0],
        own.inputs[0].shape[1],
        own.inputs[0].shape[2],
    );
    let (new, kv_heads, long) = (
        own.inputs[1].shape[0],
        own.inputs[1].shape[1],
        own.inputs[1].shape[2],
    );
    let (Some(wide), Some(kept)) = (heads.checked_mul(dim), kv_heads.checked_mul(long)) else {
        return refuse("attend", "a row has more numbers than are counted");
    };
    if !is_row_of(b, queries, own.inputs[0].element, rows, wide) || !is_row_of(
        b,
        keys,
        own.inputs[1].element,
        new,
        kept,
    ) || !is_row_of(b, values, own.inputs[1].element, new, kept) {
        return refuse("attend", "the queries, the keys or the values are not the kernel's");
    }
    if !b.knows(over.pool) || !b.knows(over.pages) || !b.knows(over.lens) || !b.knows(over.starts)
        || !b.knows(slots) {
        return refuse("attend", "the pool or a table is no value of the module");
    }
    let noted = stores_as_asked(&own, words);
    let ghost kernel = own;
    let q = b.reshape(queries, &[rows, heads, dim])?;
    let ghost m_q = b.m(q);
    let k = b.reshape(keys, &[new, kv_heads, long])?;
    let ghost m_k = b.m(k);
    let v = b.reshape(values, &[new, kv_heads, long])?;
    let ghost before = *b;
    let given = b.pinned_call(&own, &[q, k, v, over.pool, over.pages, over.lens, over.starts])?;
    if given.len() != 2 {
        return refuse("attend", "the kernel does not give rows and a pool");
    }
    let ghost after = *b;
    let value = b.reshape(given[0], &[rows, wide])?;
    let left = given[1];
    if !noted {
        return Ok((value, left));
    }
    let note = StoredWindowedNote {
        words: slice_to_vec(words),
        call: own,
        queries,
        keys,
        values,
        pool: over.pool,
        pages: over.pages,
        lens: over.lens,
        starts: over.starts,
        slots,
        value,
        left,
    };
    proof {
        let x = StoringArrays {
            queries: was.m(queries),
            keys: was.m(keys),
            values: was.m(values),
            pool: was.m(over.pool),
            pages: was.m(over.pages),
            lens: was.m(over.lens),
            starts: was.m(over.starts),
        };
        let vs = [q, k, v, over.pool, over.pages, over.lens, over.starts]@;
        assert(vs =~= seq![q, k, v, over.pool, over.pages, over.lens, over.starts]);
        lemma_storing_shapes(kernel, attr_words(words@));
        let (qt, kt) = (kernel.inputs@[0].spec(), kernel.inputs@[1].spec());
        assert([rows, heads, dim]@ =~= qt.shape);
        assert([new, kv_heads, long]@ =~= kt.shape);
        assert([rows, wide]@ =~= rows_of(kernel).shape);
        assert(was.type_of(queries).shape.len() == 2 && was.type_of(keys).shape.len() == 2
            && was.type_of(values).shape.len() == 2);
        assert(qt == (Ty { element: Element::Bf16, shape: [rows, heads, dim]@ }));
        assert(kt == (Ty { element: Element::Bf16, shape: [new, kv_heads, long]@ }));
        assert(m_q == means::reshape(x.queries, qt) && m_k == means::reshape(x.keys, kt));
        assert(before.m(v) == means::reshape(x.values, kt));
        assert(before.m(q) == m_q && before.m(k) == m_k);
        assert(before.type_of(vs[3]) == kernel.inputs@[3].spec());
        assert(before.type_of(vs[4]) == kernel.inputs@[4].spec());
        assert(before.type_of(vs[5]) == kernel.inputs@[5].spec());
        assert(before.type_of(vs[6]) == kernel.inputs@[6].spec());
        assert(vs.map_values(|v: Val| before.m(v)) =~= storing_lies(kernel, x));
        assert(after.m(given@[1]) == means::called(
            kernel.kernel(),
            storing_lies(kernel, x),
            1,
            kernel.outputs@[1].spec(),
        ));
        assert(b.m(value) == means::reshape(
            means::called(kernel.kernel(), storing_lies(kernel, x), 0, qt),
            rows_of(kernel),
        ));
        was.lemma_typed_as(queries);
        was.lemma_typed_as(keys);
        was.lemma_typed_as(values);
        before.lemma_typed_as(over.pool);
        before.lemma_typed_as(over.pages);
        before.lemma_typed_as(over.lens);
        before.lemma_typed_as(over.starts);
        lemma_stores_so(kernel, attr_words(words@), x, (b.m(value), b.m(left)));
        b.lemma_keeps(was, queries);
        b.lemma_keeps(was, keys);
        b.lemma_keeps(was, values);
        b.lemma_keeps(was, over.pool);
        b.lemma_keeps(was, over.pages);
        b.lemma_keeps(was, over.lens);
        b.lemma_keeps(was, over.starts);
        b.lemma_keeps(was, slots);
        assert(note.words@ == words@);
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::StoredWindowed(note));
    Ok((value, left))
}

} // verus!
