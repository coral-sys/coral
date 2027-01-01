//! **The one call that stores a step's rows and attends over the pool behind them**
//! (`store_and_attend`), and the note of it. The kernel is believed of nothing here: the note says
//! which one was given what, and the check of a unit asks of the kernel what it needs.
use super::{is_pool_of, is_row_of, KeyValuePages};
use crate::builder::{copied_call, refuse, same_element, same_type, ModuleBuilder};
use crate::calls::{CallRole, PinnedCall};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::*, attention_stores::*, storing_call::*};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Whether `call` stores and attends by its role, its types and its one constant.
fn is_paged_store(call: &PinnedCall) -> (r: bool)
    ensures
        r ==> call.role is AttendPaged && is_storing(*call, storing_sizes(*call))
            && gives_bf16_rows(*call),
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
    if !role || given.len() != 7 || gives.len() != 2 || call.constants.len() != 1 {
        return false;
    }
    let (q, k, p) = (&given[0].shape, &given[1].shape, &given[3].shape);
    let (l, n, s) = (&given[4].shape, &given[5].shape, &given[6].shape);
    if q.len() != 3 || k.len() != 3 || p.len() != 5 || l.len() != 2 || n.len() != 1 || s.len()
        != 1 {
        return false;
    }
    let sizes = q[1] > 0 && q[2] > 0 && p[1] > 0 && p[2] == 1 && p[3] == 2 && p[4] == q[2];
    let new = k[0] == q[0] && k[1] == 1 && k[2] == q[2] && same_type(&given[2], &given[1]);
    let tables = n[0] == l[0] && n[0] < u64::MAX && s[0] == n[0] + 1;
    let elements = same_element(given[0].element, Element::Bf16) && same_element(
        given[1].element,
        Element::Bf16,
    ) && same_element(given[3].element, Element::U16);
    // A score is divided by the root of a head's length.
    let own = &call.constants[0];
    let scaled = match own.1.checked_mul(q[2]) {
        Some(n) => n == own.2 && n > 0,
        None => false,
    };
    let scale = scaled && same_text(own.0.as_str(), "score_scale_squared");
    let r = sizes && new && tables && elements && scale && q[1].checked_mul(q[2]).is_some()
        && same_type(&gives[0], &given[0]) && same_type(&gives[1], &given[3]);
    proof {
        if r {
            lemma_is_storing(*call);
            reveal(gives_bf16_rows);
        }
    }
    r
}

/// The step's `keys` and `values` stored in the pool `over` has, and each row's attention over the
/// pool behind them, both by `call`. The rows come back, and the pool.
///
/// # Errors
/// The kernel is no attention that stores in bf16, or a value or a word is not its.
fn store_and_attend_by(
    b: &mut ModuleBuilder,
    words: &[u64],
    queries: Val,
    (keys, values): (Val, Val),
    over: KeyValuePages,
    call: &PinnedCall,
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok((out, left)) ==> {
            let x = StoringArrays {
                queries: old(b).m(queries),
                keys: old(b).m(keys),
                values: old(b).m(values),
                pool: old(b).m(over.pool),
                pages: old(b).m(over.pages),
                lens: old(b).m(over.lens),
                starts: old(b).m(over.starts),
            };
            &&& old(b).has(queries) && old(b).type_of(queries) == rows_of(*call)
            &&& old(b).has(keys) && old(b).type_of(keys) == new_rows_of(*call)
            &&& old(b).has(values) && old(b).type_of(values) == new_rows_of(*call)
            &&& old(b).has(over.pool) && old(b).type_of(over.pool) == pool_kept(*call)
            &&& old(b).has(over.pages) && old(b).has(over.lens) && old(b).has(over.starts)
            &&& final(b).has(out) && final(b).type_of(out) == rows_of(*call)
            &&& final(b).has(left) && final(b).type_of(left) == pool_kept(*call)
            &&& stores_and_attends(
                *call,
                attr_words(words@),
                x,
                (final(b).m(out), final(b).m(left)),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !is_paged_store(call) {
        return refuse("attend", "the kernel is no attention over pages in bf16 that stores");
    }
    proof {
        lemma_storing_types(*call);
    }
    let (rows, heads, dim) = (
        call.inputs[0].shape[0],
        call.inputs[0].shape[1],
        call.inputs[0].shape[2],
    );
    let (pages, page) = (call.inputs[3].shape[0], call.inputs[3].shape[1]);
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
    if !is_row_of(b, keys, Element::Bf16, rows, dim) || !is_row_of(
        b,
        values,
        Element::Bf16,
        rows,
        dim,
    ) {
        return refuse("attend", "the step's keys or values are not the kernel's");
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
    let k = b.reshape(keys, &[rows, 1, dim])?;
    let ghost m_k = b.m(k);
    let v = b.reshape(values, &[rows, 1, dim])?;
    let ghost m_v = b.m(v);
    let pool = b.reshape(over.pool, &[pages, page, 1, 2, dim])?;
    let ghost before = *b;
    let given = b.pinned_call(call, &[q, k, v, pool, over.pages, over.lens, over.starts])?;
    if given.len() != 2 {
        return refuse("attend", "the kernel does not give rows and a pool");
    }
    let ghost after = *b;
    let out = b.reshape(given[0], &[rows, wide])?;
    let ghost m_out = b.m(out);
    let left = b.reshape(given[1], &[pages, page, 2, 1, dim])?;
    proof {
        if was.wf() {
            let x = StoringArrays {
                queries: was.m(queries),
                keys: was.m(keys),
                values: was.m(values),
                pool: was.m(over.pool),
                pages: was.m(over.pages),
                lens: was.m(over.lens),
                starts: was.m(over.starts),
            };
            let vs = [q, k, v, pool, over.pages, over.lens, over.starts]@;
            assert(vs =~= seq![q, k, v, pool, over.pages, over.lens, over.starts]);
            let (qt, kt, pt) = (
                call.inputs@[0].spec(),
                call.inputs@[1].spec(),
                call.inputs@[3].spec(),
            );
            assert([rows, heads, dim]@ =~= qt.shape);
            assert([rows, 1, dim]@ =~= kt.shape);
            assert([pages, page, 1, 2, dim]@ =~= pt.shape);
            assert([rows, wide]@ =~= rows_of(*call).shape);
            assert([pages, page, 2, 1, dim]@ =~= pool_kept(*call).shape);
            assert(before.type_of(vs[4]) == call.inputs@[4].spec());
            assert(before.type_of(vs[5]) == call.inputs@[5].spec());
            assert(before.type_of(vs[6]) == call.inputs@[6].spec());
            assert(qt == (Ty { element: Element::Bf16, shape: [rows, heads, dim]@ }));
            assert(kt == (Ty { element: Element::Bf16, shape: [rows, 1, dim]@ }));
            assert(pt == (Ty { element: Element::U16, shape: [pages, page, 1, 2, dim]@ }));
            assert(m_q == means::reshape(x.queries, qt));
            assert(m_k == means::reshape(x.keys, kt));
            assert(m_v == means::reshape(x.values, kt));
            assert(before.m(pool) == means::reshape(x.pool, pt));
            assert(before.m(q) == m_q && before.m(k) == m_k && before.m(v) == m_v && before.m(
                over.pages,
            ) == x.pages && before.m(over.lens) == x.lens && before.m(over.starts) == x.starts);
            assert(vs.map_values(|v: Val| before.m(v)) =~= handed_to_store(*call, x));
            assert(after.m(given@[1]) == means::called(
                call.kernel(),
                handed_to_store(*call, x),
                1,
                pt,
            ));
            assert(m_out == means::reshape(
                means::called(call.kernel(), handed_to_store(*call, x), 0, qt),
                rows_of(*call),
            ));
            assert(b.m(out) == m_out);
            assert(b.m(left) == means::reshape(
                means::called(call.kernel(), handed_to_store(*call, x), 1, pt),
                pool_kept(*call),
            ));
            was.lemma_typed_as(queries);
            was.lemma_typed_as(keys);
            was.lemma_typed_as(values);
            was.lemma_typed_as(over.pool);
            before.lemma_typed_as(over.pages);
            before.lemma_typed_as(over.lens);
            before.lemma_typed_as(over.starts);
            assert(words_fit(attr_words(words@), storing_sizes(*call))) by {
                reveal(words_fit);
            }
            reveal(stores_and_attends);
        }
    }
    Ok((out, left))
}

/// [`store_and_attend_by`], with the note of what it made: the check of the unit reads which kernel
/// was asked for what.
/// `slots` is the table that the launch's slots stand in: the kernel is not given it, and the note
/// names it for the check.
///
/// # Errors
/// As `store_and_attend_by`.
pub(super) fn store_and_attend(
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
    if !b.knows(slots) {
        return refuse("attend", "the slots are no value of the module");
    }
    let ghost was = *b;
    let own = copied_call(call);
    let (value, left) = store_and_attend_by(b, words, queries, (keys, values), over, &own)?;
    let note = LoweringNote::StoredAndAttended {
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
        b.lemma_keeps(was, queries);
        b.lemma_keeps(was, keys);
        b.lemma_keeps(was, values);
        b.lemma_keeps(was, over.pool);
        b.lemma_keeps(was, over.pages);
        b.lemma_keeps(was, over.lens);
        b.lemma_keeps(was, over.starts);
        b.lemma_keeps(was, slots);
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok((value, left))
}

} // verus!
