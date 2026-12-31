//! **A launch's words, pushed for the driver**: each in its order, with its bytes and its kind, and
//! none left out.
use super::{PassedRef, PassedWords, Slot};
#[cfg(verus_keep_ghost)]
use super::{words_of, Passed};
use coral_driver_ffi::checks::args::KernelArgs;
#[cfg(verus_keep_ghost)]
use coral_driver_ffi::checks::args::{address, number, Arg, PushedAs};
use vstd::prelude::*;

verus! {

/// The argument that the driver gets for word `w`. A null is a number: 8 bytes of zero.
pub closed spec fn arg_of(w: Passed) -> Arg {
    match w {
        Passed::Plain(Slot::Ptr(addr)) => address(addr),
        Passed::Plain(Slot::Null) => number(0, 8),
        Passed::Plain(Slot::Scalar { value, width }) => number(value, width),
        Passed::Struct(bytes) => Arg { kind: PushedAs::Struct, bytes: bytes@ },
    }
}

/// The arguments that the driver gets for `words`.
pub closed spec fn args_of(words: Seq<Passed>) -> Seq<Arg> {
    words.map_values(|w: Passed| arg_of(w))
}

/// A push takes `w` where there is room: a number has 1 to 8 bytes, and a struct has some and fewer
/// than 4 GiB.
pub closed spec fn goes(w: Passed) -> bool {
    match w {
        Passed::Plain(Slot::Scalar { value: _, width }) => 1 <= width <= 8,
        Passed::Plain(_) => true,
        Passed::Struct(bytes) => 1 <= bytes@.len() <= u32::MAX,
    }
}

/// **The words `words` of a launch with the arguments `slots`, pushed.** The error is the place of
/// the first word that does not go, or of the first behind the 64 that a launch takes.
pub(super) fn pushed(words: &PassedWords, slots: &[Slot]) -> (r: Result<KernelArgs, usize>)
    ensures
        r matches Ok(a) ==> a.args() == args_of(words_of(*words, slots@)),
        r matches Err(i) ==> {
            let all = words_of(*words, slots@);
            &&& i < all.len() && i <= 64
            &&& i == 64 || !goes(all[i as int])
            &&& forall|j: int| 0 <= j < i ==> goes(#[trigger] all[j])
        },
{
    let ghost all = words_of(*words, slots@);
    let mut args = KernelArgs::new();
    let mut i: usize = 0;
    assert(args_of(all.subrange(0, 0)) =~= Seq::empty());
    while let Some(w) = words.at(slots, i)
        invariant
            all == words_of(*words, slots@),
            i <= all.len() && args.args().len() == i,
            args.args() == args_of(all.subrange(0, i as int)),
            i <= 64,
            forall|j: int| 0 <= j < i ==> goes(#[trigger] all[j]),
        ensures
            i == all.len(),
        decreases all.len() - i,
    {
        let went = match w {
            PassedRef::Plain(Slot::Ptr(addr)) => args.add_address(addr),
            PassedRef::Plain(Slot::Null) => args.add_number(0, 8),
            PassedRef::Plain(Slot::Scalar { value, width }) => args.add_number(value, width),
            PassedRef::Struct(bytes) => args.add_struct(bytes.as_slice()),
        };
        if !went {
            return Err(i);
        }
        assert(args.args() =~= args_of(all.subrange(0, i + 1)));
        i += 1;
    }
    assert(all.subrange(0, i as int) =~= all);
    Ok(args)
}

} // verus!
