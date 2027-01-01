//! **Each pointer of a launch is one thing to its program** (`check_slots`): an argument, or the
//! place of a new result.
#[cfg(verus_keep_ghost)]
use crate::data::*;
use coral_plan_ir::data::{ArgData, LaunchData};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::fits::*;
use coral_plan_schema::program::{ProgramResultWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The `n`-th thing that the program names, its arguments first and then its results, is under slot
/// `s`.
spec fn names(w: ProgramWire, n: int, s: int) -> bool {
    if n < w.takes@.len() {
        0 <= n && w.takes@[n].slot == s
    } else {
        n - w.takes@.len() < w.gives@.len() && (w.gives@[n
            - w.takes@.len()].into matches ProgramResultWire::Fresh(slot) && slot == s)
    }
}

/// Just one thing is under slot `s`.
spec fn named_once(w: ProgramWire, s: int) -> bool {
    exists|n: int| #[trigger] names(w, n, s) && forall|k: int| #[trigger] names(w, k, s) ==> k == n
}

/// `named_once`, soundly.
fn check_named_once(w: &ProgramWire, s: u32) -> (ok: bool)
    ensures
        ok ==> named_once(*w, s as int),
{
    let mut found = false;
    let ghost mut at: int = -1;
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            found ==> names(*w, at, s as int),
            forall|k: int| k < i && #[trigger] names(*w, k, s as int) ==> found && k == at,
        decreases w.takes@.len() - i,
    {
        if w.takes[i].slot == s {
            if found {
                return false;
            }
            found = true;
            proof {
                at = i as int;
            }
        }
        i += 1;
    }
    let mut r: usize = 0;
    let ghost before = w.takes@.len() as int;
    while r < w.gives.len()
        invariant
            before == w.takes@.len(),
            r <= w.gives@.len(),
            found ==> names(*w, at, s as int),
            forall|k: int| k < before + r && #[trigger] names(*w, k, s as int) ==> found && k == at,
        decreases w.gives@.len() - r,
    {
        if let ProgramResultWire::Fresh(slot) = w.gives[r].into {
            if slot == s {
                if found {
                    return false;
                }
                found = true;
                proof {
                    at = before + r;
                }
            }
        }
        r += 1;
    }
    proof {
        if found {
            assert(names(*w, at, s as int));
        }
    }
    found
}

/// Whether the program names each slot of the launch once and no other, and all of them are
/// pointers.
pub fn check_slots(w: &ProgramWire, l: &LaunchData) -> (ok: bool)
    ensures
        ok ==> forall|file: Seq<u8>| #[trigger] slots_named(data_of(*w, file), l.den()),
{
    if l.args.len() > u32::MAX as usize {
        return false;
    }
    let mut s: usize = 0;
    while s < l.args.len()
        invariant
            s <= l.args@.len() <= u32::MAX,
            forall|k: int| 0 <= k < s ==> (#[trigger] l.args@[k]) is Ptr,
            forall|k: int| 0 <= k < s ==> #[trigger] named_once(*w, k),
        decreases l.args@.len() - s,
    {
        if !matches!(l.args[s], ArgData::Ptr { .. }) || !check_named_once(w, s as u32) {
            return false;
        }
        s += 1;
    }
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] w.takes@[k]).slot < l.args@.len(),
        decreases w.takes@.len() - i,
    {
        if w.takes[i].slot as usize >= l.args.len() {
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < w.gives.len()
        invariant
            r <= w.gives@.len(),
            forall|k: int|
                0 <= k < r ==> ((#[trigger] w.gives@[k]).into matches ProgramResultWire::Fresh(slot)
                    ==> slot < l.args@.len()),
        decreases w.gives@.len() - r,
    {
        if let ProgramResultWire::Fresh(slot) = w.gives[r].into {
            if slot as usize >= l.args.len() {
                return false;
            }
        }
        r += 1;
    }
    proof {
        assert forall|file: Seq<u8>| #[trigger] slots_named(data_of(*w, file), l.den()) by {
            lemma_slots(*w, *l, file);
        }
    }
    true
}

/// What the loops of `check_slots` have shown, in the words of the statement.
proof fn lemma_slots(w: ProgramWire, l: LaunchData, file: Seq<u8>)
    requires
        forall|k: int| 0 <= k < l.args@.len() ==> (#[trigger] l.args@[k]) is Ptr,
        forall|k: int| 0 <= k < l.args@.len() ==> #[trigger] named_once(w, k),
        forall|k: int| 0 <= k < w.takes@.len() ==> (#[trigger] w.takes@[k]).slot < l.args@.len(),
        forall|k: int|
            0 <= k < w.gives@.len() ==> ((
            #[trigger] w.gives@[k]).into matches ProgramResultWire::Fresh(slot) ==> slot
                < l.args@.len()),
    ensures
        slots_named(data_of(w, file), l.den()),
{
    reveal(slots_named);
    reveal(LaunchData::den);
    let (p, d, t) = (data_of(w, file), l.den(), w.takes@.len() as int);
    assert(d.slots.len() == l.args@.len());
    assert forall|i: int, s: int| #[trigger] takes_slot(p, s, i) implies names(w, i, s) && 0 <= s
        < d.slots.len() by {
        assert(p.takes[i].slot == w.takes@[i].slot);
    }
    assert forall|r: int, s: int| #[trigger] gives_slot(p, s, r) implies names(w, t + r, s) && 0
        <= s < d.slots.len() by {
        assert(p.gives[r].slot == slot_of_result(w, r));
        assert(p.in_place[r] == argument_of(w, r));
        assert(w.gives@[r].into is Fresh);
    }
    assert forall|s: int| 0 <= s < d.slots.len() implies #[trigger] slot_named(p, s) by {
        reveal(slot_named);
        assert(named_once(w, s));
        let n = choose|n: int| #[trigger]
            names(w, n, s) && forall|k: int| #[trigger] names(w, k, s) ==> k == n;
        if n < t {
            assert(takes_slot(p, s, n));
        } else {
            assert(gives_slot(p, s, n - t));
        }
    }
    assert forall|s: int| 0 <= s < d.slots.len() implies #[trigger] d.slots[s] is Ptr by {
        assert(l.args@[s] is Ptr);
    }
    assert forall|s: int, n: int, k: int| #[trigger]
        names(w, n, s) && #[trigger] names(w, k, s) && 0 <= s < d.slots.len() implies n == k by {
        assert(named_once(w, s));
    }
}

} // verus!
