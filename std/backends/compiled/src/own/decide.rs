//! **What may be done, and which host bytes have to be sent before it.** Each function reads what
//! the owner holds and the request, calls nobody and changes nothing. [`may`] says what a yes to a
//! step means.
use coral_backend_compiled_driver::arrays::{ArrayType, ProgramSignature};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::{size_of, CallMade};

use super::held::{Contents, OwnerHeld};
use super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::view::*;
use super::words::{ChipValues, OwnerRefusal, RequestPlace, ResultGoes, StepRequest};
#[cfg(verus_keep_ghost)]
use may::*;
use seen::Named;
#[cfg(verus_keep_ghost)]
use seen::*;
use vstd::prelude::*;

pub(super) mod may;
mod seen;

verus! {

/// A new value of `of` on `chip`. Gives its bytes.
pub(super) fn declare<D: ProgramDriver>(held: &OwnerHeld<D>, chip: usize, of: &ArrayType) -> (r:
    Result<u64, OwnerRefusal>)
    requires
        held.wf(),
    ensures
        r matches Ok(n) ==> chip < held@.chips && n == size_of(of.kind()) && n <= usize::MAX,
{
    if chip >= held.chips() {
        return Err(OwnerRefusal::NoSuchChip { chip, chips: held.chips() });
    }
    if !held.has_room(1) {
        return Err(OwnerRefusal::TooMany);
    }
    match of.bytes() {
        Some(whole) if usize::try_from(whole).is_ok() => Ok(whole),
        _ => Err(OwnerRefusal::TooLarge(of.clone())),
    }
}

/// The value gets `given` bytes as its whole contents.
pub(super) fn put<D: ProgramDriver>(held: &OwnerHeld<D>, value: DeviceValue, given: u64) -> (r:
    Result<(), OwnerRefusal>)
    requires
        held.wf(),
    ensures
        r is Ok ==> held@.values.contains_key(value) && given == size_of(held@.values[value].kind),
{
    let has = held.value(value)?.bytes;
    if given != has {
        return Err(OwnerRefusal::WrongLength { value, given, has });
    }
    Ok(())
}

/// The value has to lie on its chip. Gives whether its bytes have to be sent for that.
pub(super) fn on_chip<D: ProgramDriver>(held: &OwnerHeld<D>, value: DeviceValue) -> (r: Result<
    bool,
    OwnerRefusal,
>)
    requires
        held.wf(),
    ensures
        r matches Ok(send) ==> held@.values.contains_key(value) && held@.values[value].bytes is Some
            && send == held@.on_host().contains(value),
{
    match held.value(value)?.contents {
        Contents::Nothing => Err(OwnerRefusal::Empty(value)),
        Contents::Host(_) => Ok(true),
        Contents::Device { .. } => Ok(false),
    }
}

/// What was read of a request so far.
struct SeenOfStep {
    /// By a value's place, what the step does with it.
    named: Vec<Named>,
    /// The values whose host bytes have to be sent.
    sends: Vec<DeviceValue>,
    /// How many new values it asks for.
    new: usize,
}

/// The arguments before argument `arg` of chip `chip`, and the results before result `res`, are
/// right, and `seen` is what they are.
spec fn right_so_far(
    v: OwnerView,
    on_host: ISet<DeviceValue>,
    r: StepRequest,
    seen: SeenOfStep,
    chip: int,
    arg: int,
    res: int,
) -> bool {
    &&& arguments_so_far(v, r, chip, arg)
    &&& arguments_noted(asked_of(v, r).donated, r, seen.named@, chip, arg)
    &&& sends_so_far(v, on_host, r, seen.named@, seen.sends@)
    &&& results_so_far(v, r, seen.named@, chip, res)
}

/// What is held, as the owner that `step` speaks of. Whether it is live, and which calls its driver
/// got, is no part of a yes.
spec fn owner_of<D: ProgramDriver>(held: OwnerHeld<D>) -> OwnerView {
    held@.owner(true, Seq::empty())
}

/// `value` stands at `place`, where the program has `asked`.
fn fits<D: ProgramDriver>(
    held: &OwnerHeld<D>,
    place: RequestPlace,
    chip: usize,
    value: DeviceValue,
    asked: &ArrayType,
) -> (r: Result<(), OwnerRefusal>)
    requires
        held.wf(),
    ensures
        r is Ok ==> lies_as(owner_of(*held), value, chip as int, asked.kind()),
{
    let found = held.value(value)?;
    if found.chip != chip {
        return Err(OwnerRefusal::OtherChip { place, value, lies_on: found.chip });
    }
    if !found.of.same_type(asked) {
        return Err(
            OwnerRefusal::OtherType { place, value, is: found.of.clone(), asked: asked.clone() },
        );
    }
    Ok(())
}

/// The arguments of one chip, as many as the program takes.
fn takes<D: ProgramDriver>(
    held: &OwnerHeld<D>,
    signature: &ProgramSignature,
    chip: usize,
    own: &ChipValues,
    seen: &mut SeenOfStep,
    Ghost(r): Ghost<StepRequest>,
) -> (gave: Result<(), OwnerRefusal>)
    requires
        held.wf(),
        says(asked_of(owner_of(*held), r), *signature),
        chip < r.chips@.len(),
        *own == r.chips@[chip as int],
        own.takes@.len() == signature.inputs@.len(),
        right_so_far(owner_of(*held), held@.on_host(), r, *old(seen), chip as int, 0, 0),
    ensures
        gave is Ok ==> right_so_far(
            owner_of(*held),
            held@.on_host(),
            r,
            *final(seen),
            chip as int,
            own.takes@.len() as int,
            0,
        ),
{
    let ghost v = owner_of(*held);
    let ghost host = held@.on_host();
    let mut at = 0;
    while at < own.takes.len() && at < signature.inputs.len()
        invariant
            held.wf(),
            v == owner_of(*held),
            host == held@.on_host(),
            says(asked_of(v, r), *signature),
            chip < r.chips@.len(),
            *own == r.chips@[chip as int],
            own.takes@.len() == signature.inputs@.len(),
            at <= own.takes@.len(),
            right_so_far(v, host, r, *seen, chip as int, at as int, 0),
        decreases own.takes@.len() - at,
    {
        let value = own.takes[at];
        let input = &signature.inputs[at];
        let place = RequestPlace::Argument { chip, at };
        fits(held, place, chip, value, &input.of)?;
        let i = value.at as usize;
        if i >= seen.named.len() {
            return Err(OwnerRefusal::NoSuchValue(value));
        }
        let was = seen.named[i];
        // Asked at every step: nobody else asks by name whether an array that the program takes for
        // good stands a second time in the step. A miss would be wrong words without an error,
        // since the array is written over in place while another argument reads it.
        if input.donated && was.donated {
            return Err(OwnerRefusal::DonatedTwice(value));
        }
        if (input.donated && was.lent) || (!input.donated && was.donated) {
            return Err(OwnerRefusal::DonatedAndLent(value));
        }
        let ghost named = seen.named@;
        let ghost sends = seen.sends@;
        if on_chip(held, value)? && !was.lent {
            seen.sends.push(value);
        }
        seen.named[i] = Named {
            donated: was.donated || input.donated,
            lent: was.lent || !input.donated,
            given: was.given,
        };
        proof {
            lemma_says(asked_of(v, r), *signature, at as int);
            assert(r.chips@[chip as int].takes@[at as int] == value);
            assert(is_taken(r, value)) by {
                reveal(is_taken);
            }
            assert(one_a_place(v)) by {
                reveal(one_a_place);
                assert forall|x: DeviceValue, y: DeviceValue| #[trigger]
                    v.values.contains_key(x) && #[trigger] v.values.contains_key(y) && x.at
                        == y.at implies x == y by {
                    held.lemma_one_value_a_place(x, y);
                }
            }
            assert(seen.named@ == noted(named, value, input.donated));
            lemma_one_more_argument(v, r, named, chip as int, at as int);
            lemma_argument_noted(asked_of(v, r).donated, r, named, chip as int, at as int);
            lemma_one_more_send(v, host, r, named, sends, value, input.donated);
            lemma_results_stay(v, r, named, chip as int, 0, value, input.donated);
        }
        at += 1;
    }
    Ok(())
}

/// The places for the results of one chip, as many as the program gives.
fn gives<D: ProgramDriver>(
    held: &OwnerHeld<D>,
    signature: &ProgramSignature,
    chip: usize,
    own: &ChipValues,
    seen: &mut SeenOfStep,
    Ghost(r): Ghost<StepRequest>,
) -> (gave: Result<(), OwnerRefusal>)
    requires
        held.wf(),
        says(asked_of(owner_of(*held), r), *signature),
        chip < r.chips@.len(),
        *own == r.chips@[chip as int],
        own.gives@.len() == signature.outputs@.len(),
        right_so_far(
            owner_of(*held),
            held@.on_host(),
            r,
            *old(seen),
            chip as int,
            own.takes@.len() as int,
            0,
        ),
    ensures
        gave is Ok ==> right_so_far(
            owner_of(*held),
            held@.on_host(),
            r,
            *final(seen),
            chip as int,
            own.takes@.len() as int,
            own.gives@.len() as int,
        ),
{
    let ghost v = owner_of(*held);
    let ghost host = held@.on_host();
    let ghost args = own.takes@.len() as int;
    let mut at = 0;
    while at < own.gives.len() && at < signature.outputs.len()
        invariant
            held.wf(),
            v == owner_of(*held),
            host == held@.on_host(),
            says(asked_of(v, r), *signature),
            chip < r.chips@.len(),
            *own == r.chips@[chip as int],
            own.gives@.len() == signature.outputs@.len(),
            args == own.takes@.len(),
            at <= own.gives@.len(),
            right_so_far(v, host, r, *seen, chip as int, args, at as int),
        decreases own.gives@.len() - at,
    {
        let of = &signature.outputs[at];
        let ghost named = seen.named@;
        proof {
            lemma_says(asked_of(v, r), *signature, at as int);
            assert(r.chips@[chip as int].gives@[at as int] == own.gives@[at as int]);
        }
        match own.gives[at] {
            ResultGoes::Into(value) => {
                fits(held, RequestPlace::Result { chip, at }, chip, value, of)?;
                let i = value.at as usize;
                if i >= seen.named.len() {
                    return Err(OwnerRefusal::NoSuchValue(value));
                }
                let was = seen.named[i];
                if was.given {
                    return Err(OwnerRefusal::GivenTwice(value));
                }
                seen.named[i] = Named { given: true, ..was };
                proof {
                    assert(seen.named@ == given_at(named, value));
                    lemma_one_more_result(v, r, named, chip as int, at as int, value);
                    lemma_arguments_stay(
                        asked_of(v, r).donated,
                        r,
                        named,
                        chip as int,
                        args,
                        value,
                    );
                    lemma_sends_stay(v, host, r, named, seen.sends@, value);
                }
            },
            ResultGoes::New => {
                if of.bytes().is_none() {
                    return Err(OwnerRefusal::TooLarge(of.clone()));
                }
                // More than the number holds are more than there is room for.

                let Some(new) = seen.new.checked_add(1) else {
                    return Err(OwnerRefusal::TooMany);
                };
                seen.new = new;
                proof {
                    lemma_one_more_elsewhere(v, r, named, chip as int, at as int);
                }
            },
            ResultGoes::Nowhere => {
                proof {
                    lemma_one_more_elsewhere(v, r, named, chip as int, at as int);
                }
            },
        }
        at += 1;
    }
    Ok(())
}

/// **One step.** Gives the values whose host bytes have to be sent first, each once. When that is
/// done, every argument holds an array of the right chip and type, no array is taken for good that
/// anybody else reads or takes in this step, and every result has one place of its own.
pub(super) fn step<D: ProgramDriver>(held: &OwnerHeld<D>, request: &StepRequest) -> (r: Result<
    Vec<DeviceValue>,
    OwnerRefusal,
>)
    requires
        held.wf(),
    ensures
        r matches Ok(first) ==> sent_first(held@.on_host(), *request, first@) && forall|
            live: bool,
            calls: Seq<CallMade>,
        | #[trigger]
            may_send(held@.owner(live, calls), *request),
{
    let signature = &held.program(request.program)?.signature;
    if held.steps() >= held.limit() {
        return Err(OwnerRefusal::TooManySteps { limit: held.limit() });
    }
    if request.chips.len() != held.chips() {
        return Err(
            OwnerRefusal::WrongChipCount { given: request.chips.len(), chips: held.chips() },
        );
    }
    let ghost v = owner_of(*held);
    let ghost host = held@.on_host();
    assert(says(asked_of(v, *request), *signature)) by {
        reveal(says);
    }
    let unnamed = Named { donated: false, lent: false, given: false };
    let mut seen = SeenOfStep { named: vec![unnamed; held.places()], sends: Vec::new(), new: 0 };
    proof {
        lemma_nothing_seen(v, host, *request, seen.named@);
    }
    let mut chip = 0;
    while chip < request.chips.len()
        invariant
            held.wf(),
            v == owner_of(*held),
            host == held@.on_host(),
            0 <= request.program.place() < v.programs.len(),
            says(asked_of(v, *request), *signature),
            request.chips@.len() == v.chips,
            chip <= request.chips@.len(),
            forall|c: int|
                0 <= c < chip ==> (#[trigger] request.chips@[c]).takes@.len()
                    == signature.inputs@.len() && request.chips@[c].gives@.len()
                    == signature.outputs@.len(),
            right_so_far(v, host, *request, seen, chip as int, 0, 0),
        decreases request.chips@.len() - chip,
    {
        let own = &request.chips[chip];
        if own.takes.len() != signature.inputs.len() {
            return Err(
                OwnerRefusal::WrongArgumentCount {
                    chip,
                    given: own.takes.len(),
                    takes: signature.inputs.len(),
                },
            );
        }
        if own.gives.len() != signature.outputs.len() {
            return Err(
                OwnerRefusal::WrongResultCount {
                    chip,
                    given: own.gives.len(),
                    gives: signature.outputs.len(),
                },
            );
        }
        takes(held, signature, chip, own, &mut seen, Ghost(*request))?;
        gives(held, signature, chip, own, &mut seen, Ghost(*request))?;
        proof {
            lemma_next_chip(v, *request, seen.named@, chip as int);
        }
        chip += 1;
    }
    if !held.has_room(seen.new) {
        return Err(OwnerRefusal::TooMany);
    }
    proof {
        lemma_counts(asked_of(v, *request), *signature);
        assert(as_many(v, *request)) by {
            reveal(as_many);
        }
        lemma_all_seen(v, host, *request, seen.named@, seen.sends@);
        assert forall|live: bool, calls: Seq<CallMade>| #[trigger]
            may_send(held@.owner(live, calls), *request) by {
            lemma_may_send_stays(v, held@.owner(live, calls), *request);
        }
    }
    Ok(seen.sends)
}

/// Signature `s` says what the loaded program `p` is.
#[verifier::opaque]
pub(super) open spec fn says(p: LoadedView, s: ProgramSignature) -> bool {
    &&& p.takes == s.kinds().inputs
    &&& p.gives == s.kinds().outputs
    &&& p.donated.len() == s.inputs@.len()
    &&& forall|i: int| 0 <= i < p.donated.len() ==> #[trigger] p.donated[i] == s.inputs@[i].donated
}

/// How many arrays the program takes and gives.
proof fn lemma_counts(p: LoadedView, s: ProgramSignature)
    requires
        says(p, s),
    ensures
        p.takes.len() == s.inputs@.len(),
        p.donated.len() == s.inputs@.len(),
        p.gives.len() == s.outputs@.len(),
{
    reveal(says);
}

/// What argument and result `i` are.
proof fn lemma_says(p: LoadedView, s: ProgramSignature, i: int)
    requires
        says(p, s),
        0 <= i,
    ensures
        i < s.inputs@.len() ==> p.takes[i] == s.inputs@[i].of.kind() && p.donated[i]
            == s.inputs@[i].donated,
        i < s.outputs@.len() ==> p.gives[i] == s.outputs@[i].kind(),
{
    reveal(says);
}

} // verus!
