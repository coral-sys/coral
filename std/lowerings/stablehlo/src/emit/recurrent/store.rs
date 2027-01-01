//! The two ends of a store of states: what each request starts from, and where its state goes.
use crate::builder::{same_element, ModuleBuilder};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{is_float, Element, Number, Order, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::volume;
#[cfg(verus_keep_ghost)]
use crate::proofs::states::*;
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Which rows and which states a step has, all i32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateTables {
    /// `[Q + 1]`: the rows of request `r` are `starts[r] .. starts[r + 1]`.
    pub starts: Val,
    /// `[Q]`: the unit that the request starts from.
    pub from: Val,
    /// `[Q]`: the unit that its state goes to. Unit 0 is nobody's: a request past the live ones
    /// names it, and it is not written.
    pub to: Val,
    /// `[Q]`: 1 if it has a state, 0 if it starts from none.
    pub has: Val,
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "states", why })
}

/// How many requests `table` has a word for. The store is integers: the chips may change the bits
/// of a float that they only move.
fn requests_of(b: &ModuleBuilder, store: Val, table: Val) -> (r: Result<u64, EmitError>)
    ensures
        r matches Ok(n) ==> b.has(store) && b.has(table) && is_states(b.type_of(store))
            && b.type_of(table) == a_word_each(n),
{
    if !b.knows(store) || is_float(b.element(store)) || b.shape(store).is_empty() {
        return refuse("the store is no list of units in integers");
    }
    if !b.knows(table) || !same_element(b.element(table), Element::I32) || b.shape(table).len()
        != 1 {
        return refuse("the table is not one i32 a request");
    }
    let requests = b.shape(table)[0];
    proof {
        reveal(is_states);
        assert(b.type_of(table).shape =~= seq![requests]);
    }
    Ok(requests)
}

/// What stands in the unit that each request starts from, `[Q, unit..]` (`takes_states`).
///
/// # Errors
/// A store or a table that does not fit, or a store of floats.
pub fn taken(b: &mut ModuleBuilder, store: Val, runs: StateTables) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let t = old(b).type_of(store);
            let requests = old(b).type_of(runs.from).shape[0];
            &&& old(b).has(store) && old(b).has(runs.from)
            &&& is_states(t) && old(b).type_of(runs.from) == a_word_each(requests)
            &&& final(b).has(v) && final(b).type_of(v) == states_for(t, requests)
            &&& takes_states(t, requests, (old(b).m(store), old(b).m(runs.from)), final(b).m(v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let requests = requests_of(b, store, runs.from)?;
    b.never_cast(store);
    let made = b.take_rows(store, runs.from)?;
    proof {
        if was.wf() {
            let t = was.type_of(store);
            assert(a_word_each(requests).shape + t.shape.skip(1) =~= states_for(t, requests).shape)
                by {
                reveal(is_states);
            }
            assert(b.type_of(made) == states_for(t, requests));
            lemma_takes_states(was, store, runs.from, requests);
        }
    }
    let note = LoweringNote::Taken { requests, store, from: runs.from, value: made };
    proof {
        if was.wf() {
            b.lemma_keeps(was, store);
            b.lemma_keeps(was, runs.from);
        }
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(made)
}

/// The store with request `r`'s `new` state in unit `to[r]`, in the shape that a unit has there.
/// Unit 0 and every unit that no request names keep their bits (`puts_states`).
///
/// # Errors
/// States or a table that do not fit, or a store of floats.
pub fn put(b: &mut ModuleBuilder, store: Val, runs: StateTables, new: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (t, tn) = (old(b).type_of(store), old(b).type_of(new));
            let requests = old(b).type_of(runs.to).shape[0];
            let to = states_for(t, requests);
            &&& old(b).has(store) && old(b).has(runs.to) && old(b).has(new)
            &&& is_states(t) && old(b).type_of(runs.to) == a_word_each(requests)
            &&& tn.element == t.element && volume(tn.shape) == volume(to.shape)
            &&& final(b).has(v) && final(b).type_of(v) == t
            &&& puts_states(
                t,
                requests,
                StateArrays {
                    store: old(b).m(store),
                    to: old(b).m(runs.to),
                    new: in_shape(old(b).m(new), tn, to),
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

    b.has_right_books();
    let ghost was = *b;
    let requests = requests_of(b, store, runs.to)?;
    if !b.knows(new) {
        return refuse("the new states are no value");
    }
    let mut shape = slice_to_vec(b.shape(store));
    proof {
        reveal(is_states);
    }
    shape[0] = requests;
    let nobody = b.constant(Number::Int(0), Element::I32, &[requests])?;
    let nowhere = b.constant(Number::Int(-1), Element::I32, &[requests])?;
    let dead = b.compare(Order::Eq, runs.to, nobody)?;
    let at = b.select(dead, nowhere, runs.to)?;
    let ghost m_at = b.m(at);
    let shaped = b.reshape(new, shape.as_slice())?;
    let ghost mid = *b;
    let made = b.put_rows(store, at, shaped)?;
    proof {
        let (t, tn) = (was.type_of(store), was.type_of(new));
        let to = states_for(t, requests);
        let a = StateArrays {
            store: was.m(store),
            to: was.m(runs.to),
            new: in_shape(was.m(new), tn, to),
        };
        assert([requests]@ =~= seq![requests]);
        assert(shape@ =~= to.shape);
        assert(mid.type_of(shaped) == to && mid.m(shaped) == a.new);
        assert(m_at == goals_of(a.to, requests));
        assert(b.m(made) == put_by_calls(t, requests, a));
        lemma_puts_states(mid, store, runs.to, shaped, requests);
    }
    let note = LoweringNote::Put { requests, store, to: runs.to, new: shaped, value: made };
    proof {
        b.lemma_keeps(was, store);
        b.lemma_keeps(was, runs.to);
        b.lemma_keeps(mid, shaped);
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(made)
}

} // verus!
