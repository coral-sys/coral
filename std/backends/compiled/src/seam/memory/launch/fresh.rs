//! **Values that a launch makes for its arguments**: the host's bytes, or zeros, as an array for
//! each chip that has them.
use super::super::super::lies::type_on;
use super::super::super::spread;
#[cfg(verus_keep_ghost)]
use super::super::super::spread::{dealt_whole, listed};
use super::super::super::stopped::{told, CallStopped};
use super::super::settle::free;
#[cfg(verus_keep_ghost)]
use super::super::given_up::gave_up;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{lost, ChipValues};
#[cfg(verus_keep_ghost)]
use super::grown::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::DeviceOwner;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use crate::own::{did, line::*, not_done, with_value, OwnerError};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_plan_schema::program::ProgramArrayWire;
use vstd::prelude::*;

verus! {

/// The bytes of a value that is made: the host's, or as many zeros as it has.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn made_of(w: ProgramArrayWire, from: Option<Seq<u8>>) -> Seq<
    u8,
> {
    match from {
        Some(bytes) => bytes,
        None => Seq::new(size_of(kind_of(w)), |i: int| 0u8),
    }
}

/// The bytes that are given, for proofs.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn from_bytes(from: Option<Vec<u8>>) -> Option<Seq<u8>> {
    match from {
        Some(bytes) => Some(bytes@),
        None => None,
    }
}

/// The values of the list were added, behind calls that ran nothing.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn grew<D: ProgramDriver>(
    old: DeviceOwner<D>,
    new: DeviceOwner<D>,
    values: Seq<(usize, DeviceValue)>,
) -> bool {
    new.wf() && added(old.view(), new.view(), values) && quiet(
        old.view().calls,
        new.view().calls,
        did::<D>(),
    )
}

/// The driver's list begins with what it was: also when the owner ended.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn calls_grew<D: ProgramDriver>(
    old: DeviceOwner<D>,
    new: DeviceOwner<D>,
) -> bool {
    old.view().calls.is_prefix_of(new.view().calls)
}

/// One stretch of calls behind another.
pub(in crate::seam::memory) proof fn lemma_calls_grew<D: ProgramDriver>(
    a: DeviceOwner<D>,
    b: DeviceOwner<D>,
    c: DeviceOwner<D>,
)
    requires
        calls_grew(a, b),
        calls_grew(b, c),
    ensures
        calls_grew(a, c),
{
    let (x, y, z) = (a.view().calls, b.view().calls, c.view().calls);
    assert(x =~= z.subrange(0, x.len() as int)) by {
        assert forall|i: int| 0 <= i < x.len() implies x[i] == z[i] by {
            assert(y[i] == x[i]);
        }
    }
}

/// Calls that ran nothing begin with what was there.
pub(in crate::seam::memory) proof fn lemma_quiet_grew<D: ProgramDriver>(
    a: DeviceOwner<D>,
    b: DeviceOwner<D>,
)
    requires
        quiet(a.view().calls, b.view().calls, did::<D>()),
    ensures
        calls_grew(a, b),
{
    reveal(quiet);
}

/// **A call of the owner's that was not done**, after the values of the list were added: refused,
/// they are there still; and the driver's list begins with what it was in either case.
proof fn lemma_not_done<D: ProgramDriver>(
    o: DeviceOwner<D>,
    o1: DeviceOwner<D>,
    o2: DeviceOwner<D>,
    values: Seq<(usize, DeviceValue)>,
    why: OwnerError,
)
    requires
        grew(o, o1, values),
        o2.wf(),
        not_done(o1, o2, why),
    ensures
        calls_grew(o, o2),
        why is Refused ==> grew(o, o2, values),
{
    lemma_quiet_grew(o, o1);
    if why is Refused {
        lemma_added_calls(o.view(), o1.view(), o2.view(), values);
        lemma_quiet_joins(o.view().calls, o1.view().calls, o2.view().calls, did::<D>());
        lemma_quiet_grew(o1, o2);
    }
    lemma_calls_grew(o, o1, o2);
}

/// The arrays of a value of `wire` that holds the bytes `from`, or zeros. When it is refused,
/// nothing is left of it.
pub(super) fn value<D: ProgramDriver>(
    owner: &mut DeviceOwner<D>,
    wire: &ProgramArrayWire,
    from: Option<Vec<u8>>,
) -> (r: Result<ChipValues, CallStopped>)
    requires
        old(owner).wf(),
        is_whole(wire.place),
    ensures
        final(owner).wf(),
        r matches Ok(values) ==> grew(*old(owner), *final(owner), values@) && values_hold(
            final(owner).view(),
            *wire,
            values@,
            made_of(*wire, from_bytes(from)),
        ),
        r matches Err(why) ==> !why.lost_it() ==> final(owner).wf() && went_on(
            old(owner).view(),
            final(owner).view(),
            did::<D>(),
        ),
        calls_grew(*old(owner), *final(owner)),
{
    let mut values: ChipValues = Vec::new();
    proof {
        lemma_added_none(owner.view());
        lemma_quiet_none(owner.view().calls, did::<D>());
    }
    let filled = match from {
        Some(bytes) => fill(owner, wire, bytes, &mut values),
        None => fill_zeros(owner, wire, &mut values),
    };
    match filled {
        Ok(()) => Ok(values),
        Err(why) => {
            if !why.is_lost() {
                let ghost before = *owner;
                let freed = free(owner, &values);
                proof {
                    lemma_calls_grew(*old(owner), before, *owner);
                    if freed is Ok {
                        lemma_added_gone(old(owner).view(), before.view(), owner.view(), values@);
                        reveal(gave_up);
                    }
                }
                freed?;
            }
            Err(why)
        },
    }
}

fn fill_zeros<D: ProgramDriver>(
    owner: &mut DeviceOwner<D>,
    wire: &ProgramArrayWire,
    values: &mut ChipValues,
) -> (r: Result<(), CallStopped>)
    requires
        old(owner).wf(),
        is_whole(wire.place),
        old(values)@.len() == 0,
    ensures
        final(owner).wf(),
        r is Ok ==> grew(*old(owner), *final(owner), final(values)@) && values_hold(
            final(owner).view(),
            *wire,
            final(values)@,
            made_of(*wire, None::<Seq<u8>>),
        ),
        r matches Err(why) ==> !why.lost_it() ==> grew(*old(owner), *final(owner), final(values)@),
        calls_grew(*old(owner), *final(owner)),
{
    let ghost (v0, all) = (owner.view(), made_of(*wire, None::<Seq<u8>>));
    let chips = owner.chips();
    let mut chip: usize = 0;
    proof {
        assert(values@ =~= Seq::empty());
        lemma_added_none(v0);
        lemma_quiet_none(v0.calls, did::<D>());
        reveal(each_holds);
    }
    while chip < chips
        invariant
            chip <= chips,
            chips == owner.view().chips,
            is_whole(wire.place),
            all == made_of(*wire, None::<Seq<u8>>),
            v0 == old(owner).view(),
            grew(*old(owner), *owner, values@),
            each_holds(owner.view(), *wire, values@, all),
            forall|k: int| 0 <= k < values@.len() ==> (#[trigger] values@[k]).0 < chip,
            forall|j: int, k: int|
                0 <= j < k < values@.len() ==> (#[trigger] values@[j]).0 < (
                #[trigger] values@[k]).0,
            forall|c: int|
                0 <= c < chip && #[trigger] chips_of(wire.place, chips as int).contains(c)
                    ==> has_chip(values@, c),
        decreases chips - chip,
    {
        let ghost (v1, had, o1) = (owner.view(), values@, *owner);
        if let Some(of) = type_on(wire, chip) {
            let answer = owner.declare(chip, of);
            let ghost said = answer;
            proof {
                if let Err(why) = said {
                    lemma_not_done(*old(owner), o1, *owner, had, why);
                }
            }
            let value = told(answer)?;
            let ghost (v2, o2) = (owner.view(), *owner);
            values.push((chip, value));
            proof {
                lemma_added_one(v0, v1, had, (chip, value), v2.values[value]);
                assert(values@.drop_last() =~= had);
            }
            let answer = owner.zeros(value);
            let ghost said = answer;
            proof {
                if let Err(why) = said {
                    lemma_not_done(*old(owner), o2, *owner, values@, why);
                }
            }
            told(answer)?;
            proof {
                lemma_added_set(v0, v2, values@, owner.view().values[value]);
                assert(owner.view().values =~= v1.values.insert(value, owner.view().values[value]));
                lemma_one_more(v1, owner.view(), *wire, had, all, (chip, value));
            }
        }
        proof {
            lemma_more_chips(had, values@, chip);
        }
        chip += 1;
    }
    proof {
        lemma_all_hold(owner.view(), *wire, values@, all);
        lemma_quiet_grew(*old(owner), *owner);
    }
    Ok(())
}

/// A chip that has the value got a part, so it has an array.
proof fn lemma_chip_dealt_to(
    w: ProgramArrayWire,
    mesh: int,
    all: Seq<u8>,
    dealt: Seq<(usize, std::sync::Arc<Vec<u8>>)>,
    values: Seq<(usize, DeviceValue)>,
    c: int,
)
    requires
        dealt_whole(w, mesh, all, dealt),
        chips_as(values, dealt) && values.len() == dealt.len(),
        0 <= c < mesh && chips_of(w.place, mesh).contains(c),
    ensures
        has_chip(values, c),
{
    reveal(dealt_whole);
    reveal(listed);
    reveal(has_chip);
    let k = choose|k: int| 0 <= k < dealt.len() && (#[trigger] dealt[k]).0 == c;
    assert(values[k].0 == c);
}

/// The chips of the arrays so far are those of the parts so far.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
spec fn chips_as<T>(values: Seq<(usize, DeviceValue)>, parts: Seq<(usize, T)>) -> bool {
    values.len() <= parts.len() && forall|k: int|
        0 <= k < values.len() ==> (#[trigger] values[k]).0 == parts[k].0
}

fn fill<D: ProgramDriver>(
    owner: &mut DeviceOwner<D>,
    wire: &ProgramArrayWire,
    bytes: Vec<u8>,
    values: &mut ChipValues,
) -> (r: Result<(), CallStopped>)
    requires
        old(owner).wf(),
        is_whole(wire.place),
        old(values)@.len() == 0,
    ensures
        final(owner).wf(),
        r is Ok ==> grew(*old(owner), *final(owner), final(values)@) && values_hold(
            final(owner).view(),
            *wire,
            final(values)@,
            bytes@,
        ),
        r matches Err(why) ==> !why.lost_it() ==> grew(*old(owner), *final(owner), final(values)@),
        calls_grew(*old(owner), *final(owner)),
{
    let ghost (v0, all) = (owner.view(), bytes@);
    let chips = owner.chips();
    let mut parts = spread::deal(wire, chips, bytes);
    let ghost dealt = parts@;
    proof {
        assert(values@ =~= Seq::empty());
        assert(dealt.skip(0) =~= dealt);
        lemma_added_none(v0);
        lemma_quiet_none(v0.calls, did::<D>());
        reveal(each_holds);
    }
    while !parts.is_empty()
        invariant
            chips == owner.view().chips,
            is_whole(wire.place),
            v0 == old(owner).view(),
            dealt_whole(*wire, chips as int, all, dealt),
            grew(*old(owner), *owner, values@),
            each_holds(owner.view(), *wire, values@, all),
            chips_as(values@, dealt),
            parts@ == dealt.skip(values@.len() as int),
        decreases parts@.len(),
    {
        let ghost (v1, had, o1) = (owner.view(), values@, *owner);
        proof {
            lemma_quiet_grew(*old(owner), *owner);
            assert(parts@[0] == dealt[had.len() as int]);
            reveal(dealt_whole);
        }
        let (chip, part) = parts.remove(0);
        let of = lost(type_on(wire, chip))?;
        let answer = owner.declare(chip, of);
        let ghost said = answer;
        proof {
            if let Err(why) = said {
                lemma_not_done(*old(owner), o1, *owner, had, why);
            }
        }
        let value = told(answer)?;
        let ghost (v2, o2) = (owner.view(), *owner);
        values.push((chip, value));
        proof {
            lemma_added_one(v0, v1, had, (chip, value), v2.values[value]);
            assert(parts@ =~= dealt.skip(values@.len() as int));
        }
        let answer = owner.put(value, part);
        let ghost said = answer;
        proof {
            if let Err(why) = said {
                lemma_not_done(*old(owner), o2, *owner, values@, why);
            }
        }
        told(answer)?;
        proof {
            lemma_added_set(v0, v2, values@, owner.view().values[value]);
            assert(owner.view().values =~= v1.values.insert(value, owner.view().values[value]));
            lemma_one_more(v1, owner.view(), *wire, had, all, (chip, value));
        }
    }
    proof {
        assert(values@.len() == dealt.len());
        assert forall|c: int|
            0 <= c < chips && #[trigger] chips_of(wire.place, chips as int).contains(
                c,
            ) implies has_chip(values@, c) by {
            lemma_chip_dealt_to(*wire, chips as int, all, dealt, values@, c);
        }
        assert forall|j: int, k: int| 0 <= j < k < values@.len() implies (#[trigger] values@[j]).0
            < (#[trigger] values@[k]).0 by {
            reveal(dealt_whole);
            let _ = (dealt[j], dealt[k]);
        }
        lemma_all_hold(owner.view(), *wire, values@, all);
        lemma_quiet_grew(*old(owner), *owner);
    }
    Ok(())
}

/// A chip that a list has, a longer one has too, and the last one is in it.
proof fn lemma_more_chips(
    had: Seq<(usize, DeviceValue)>,
    now: Seq<(usize, DeviceValue)>,
    chip: usize,
)
    requires
        now == had || (now.len() == had.len() + 1 && now.drop_last() == had && now.last().0
            == chip),
    ensures
        forall|c: int| #[trigger] has_chip(had, c) ==> has_chip(now, c),
        now != had ==> has_chip(now, chip as int),
{
    reveal(has_chip);
    assert forall|c: int| #[trigger] has_chip(had, c) implies has_chip(now, c) by {
        let k = choose|k: int| 0 <= k < had.len() && (#[trigger] had[k]).0 == c;
        assert(now[k] == had[k]);
    }
    if now != had {
        assert(now[now.len() - 1].0 == chip);
    }
}

} // verus!
