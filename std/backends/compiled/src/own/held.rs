//! **What an owner holds** ([`OwnerHeld`]), and how it changes. No function here calls the driver.
//!
//! [`state`] has the words that proofs say of it with, and `steps` what a step does to it. **The
//! invariant** ([`OwnerHeld::wf`]): a value's array holds the value's bytes on the value's chip and
//! is of its kind; of every copy on its way to a chip the host still has the bytes, and they are
//! those of the array that it brings; a place that may get a value has none; every event and
//! reading is of the owner's device; the numbers that were given are those from 1 to the last.
use std::collections::VecDeque;

use coral_backend_compiled_driver::arrays::{ArrayType, ProgramSignature};
use coral_backend_compiled_driver::driver::ProgramDriver;

use super::bytes::ValueBytes;
use super::ids::{DeviceValue, LoadedProgram};
use super::arrived::SentCopy;
#[cfg(verus_keep_ghost)]
use super::arrived::*;
#[cfg(verus_keep_ghost)]
use super::line::{copy_too, LineView};
#[cfg(verus_keep_ghost)]
use super::view::ValueView;
use super::words::{ArrayAsked, OwnerEnd, OwnerRefusal, Unended};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::{size_of, ChipBytes, HoldsBytes};
use vstd::prelude::*;
use vstd::resource::Loc;

mod arrive;
pub mod state;
pub(super) mod steps;

#[cfg(verus_keep_ghost)]
use state::*;

verus! {

/// How an array comes to its chip.
pub enum Arrival {
    /// A step made it there.
    Made,
    /// It was sent. Its own copy is number `nth` of all that were begun, counted from 0: once that
    /// many and one more were seen over, its bytes are there.
    Sent { nth: u64 },
}

/// What a value holds.
pub enum Contents<A> {
    Nothing,
    Host(ValueBytes),
    Device { array: A, arrival: Arrival },
}

pub struct OwnedValue<A> {
    pub chip: usize,
    pub of: ArrayType,
    /// The type's bytes.
    pub bytes: u64,
    pub contents: Contents<A>,
}

/// One place for a value.
struct Slot<A> {
    turn: u32,
    value: Option<OwnedValue<A>>,
}

pub struct HeldProgram<P> {
    pub loaded: P,
    pub signature: ProgramSignature,
}

/// Something that was begun, and that nobody saw the end of.
pub struct RunBegun<D: ProgramDriver> {
    pub number: u64,
    pub event: D::Event,
    pub what: What<D::Array>,
}

/// What was begun.
pub enum What<A> {
    /// A step, and what is freed when it is over.
    Step { after: Vec<A> },
    /// A read-back.
    Read,
}

impl<A> What<A> {
    fn is_step(&self) -> bool {
        match self {
            What::Step { .. } => true,
            What::Read => false,
        }
    }
}

/// A read-back whose bytes nobody took.
pub struct HeldReading<D: ProgramDriver> {
    pub number: u64,
    /// How many bytes come.
    pub bytes: u64,
    pub reading: D::Reading,
}

/// A copy to a chip that nobody saw the end of.
///
/// **The host's bytes of a copy are here and nowhere else in the owner, beside the copy's own
/// end.** So they stay until just that end was seen, whatever takes the array meanwhile, and
/// wherever it goes.
struct CopyBegun<E> {
    event: E,
    /// What it brings, for the operator.
    brings: ArrayAsked,
    /// The bytes that it brings.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "held so that the bytes live, and read by proofs only"))]
    host: ValueBytes,
}

/// An array that left its value while its own copy to the chip ran. Nobody frees it before that
/// copy is over.
struct LeftArray<A> {
    /// How many copies were begun before its own.
    nth: u64,
    array: A,
}

/// **All that a live owner holds.** Arrays of the device are here and nowhere else. No field is
/// seen from outside: Verus reads a struct's fields there only when all of them are.
pub struct OwnerHeld<D: ProgramDriver> {
    chips: usize,
    /// How many steps may be in flight.
    limit: usize,
    slots: Vec<Slot<D::Array>>,
    /// The places without a value that may get one.
    vacant: Vec<u32>,
    programs: Vec<HeldProgram<D::Program>>,
    /// Steps and read-backs in one line, in the order of their numbers. An end is seen at its front
    /// alone, so whatever is said to be over has nothing before it that runs or failed.
    runs: VecDeque<RunBegun<D>>,
    /// The number of the last call, one that was only noted too.
    last: u64,
    reads: Vec<HeldReading<D>>,
    /// The arrivals that nobody has seen yet, in the order of the sending. They stand beside the
    /// line of `runs`: that one is over says nothing of a step.
    copies: VecDeque<CopyBegun<D::Event>>,
    /// How many copies were begun, and how many of them were seen over: they are seen over in that
    /// order.
    begun: u64,
    seen: u64,
    /// Those that were begun, for proofs.
    brought: Ghost<Seq<SentCopy>>,
    left: Vec<LeftArray<D::Array>>,
    /// The open device, for proofs.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
    device: Ghost<Loc>,
    /// Behind how many calls of the driver each number was given, for proofs.
    line: Ghost<IMap<nat, int>>,
}

// ---------------------------------------------------------------- The places of the values
/// The value named `x` is in its place.
spec fn is_in<A>(slots: Seq<Slot<A>>, x: DeviceValue) -> bool {
    x.at < slots.len() && slots[x.at as int].turn == x.turn && slots[x.at as int].value is Some
}

/// The values that are in their places.
#[verifier::opaque]
spec fn values_in<A: HoldsBytes>(slots: Seq<Slot<A>>) -> IMap<DeviceValue, ValueView> {
    IMap::new(
        |x: DeviceValue| is_in(slots, x),
        |x: DeviceValue| value_view(slots[x.at as int].value->0),
    )
}

/// Those that hold an array.
#[verifier::opaque]
spec fn on_chip_in<A>(slots: Seq<Slot<A>>) -> ISet<DeviceValue> {
    ISet::new(|x: DeviceValue| is_in(slots, x) && slots[x.at as int].value->0.contents is Device)
}

/// Each value is right.
#[verifier::opaque]
spec fn slots_ok<A: HoldsBytes>(slots: Seq<Slot<A>>, chips: int) -> bool {
    forall|i: int|
        0 <= i < slots.len() ==> ((#[trigger] slots[i]).value matches Some(v) ==> value_ok(
            v,
            chips,
        ))
}

/// What each value says of its array's arrival is right by the list of copies.
#[verifier::opaque]
spec fn ways_right<A: HoldsBytes>(slots: Seq<Slot<A>>, b: Brought) -> bool {
    forall|i: int|
        0 <= i < slots.len() ==> ((#[trigger] slots[i]).value matches Some(v) ==> way_in(
            v.contents,
            b,
        ))
}

/// Which copy brings the array that is held, by its place among all that were begun: its very own,
/// whatever others brought. `None`: a step made it.
spec fn copy_of<A>(c: Contents<A>) -> Option<int> {
    match c {
        Contents::Device { arrival, .. } => copy_by(arrival),
        _ => None,
    }
}

/// The same of the way on which it came.
spec fn copy_by(a: Arrival) -> Option<int> {
    match a {
        Arrival::Sent { nth } => Some(nth as int),
        Arrival::Made => None,
    }
}

/// The copy of value `x` in the list `of`.
spec fn copy_in(of: IMap<DeviceValue, int>, x: DeviceValue) -> Option<int> {
    if of.contains_key(x) {
        Some(of[x])
    } else {
        None
    }
}

/// The list `of`, with `copy` for value `x`.
spec fn with_copy(of: IMap<DeviceValue, int>, x: DeviceValue, copy: Option<int>) -> IMap<
    DeviceValue,
    int,
> {
    match copy {
        Some(n) => of.insert(x, n),
        None => of.remove(x),
    }
}

/// The same of each value.
#[verifier::opaque]
spec fn copies_own<A>(slots: Seq<Slot<A>>) -> IMap<DeviceValue, int> {
    IMap::new(
        |x: DeviceValue| is_in(slots, x) && copy_of(slots[x.at as int].value->0.contents) is Some,
        |x: DeviceValue| copy_of(slots[x.at as int].value->0.contents)->0,
    )
}

/// A value in its place holds something else.
proof fn lemma_copy_set<A>(slots: Seq<Slot<A>>, x: DeviceValue, s: Slot<A>)
    requires
        is_in(slots, x),
        s.turn == x.turn && s.value is Some,
    ensures
        copy_of(slots[x.at as int].value->0.contents) == copy_in(copies_own(slots), x),
        copies_own(slots.update(x.at as int, s)) == with_copy(
            copies_own(slots),
            x,
            copy_of(s.value->0.contents),
        ),
{
    reveal(copies_own);
    assert(copies_own(slots.update(x.at as int, s)) =~= with_copy(
        copies_own(slots),
        x,
        copy_of(s.value->0.contents),
    ));
}

/// The same of what one value holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn way_in<A: HoldsBytes>(c: Contents<A>, b: Brought) -> bool {
    c matches Contents::Device { array, arrival } ==> way_right(arrival, array.holds(), b)
}

/// It holds after the next copy began, and after the first one that runs was seen over.
proof fn lemma_ways_stay<A: HoldsBytes>(slots: Seq<Slot<A>>, b: Brought, one: SentCopy)
    requires
        ways_right(slots, b),
    ensures
        ways_right(slots, b.and(one)),
        ways_right(slots, b.one_over()),
{
    reveal(ways_right);
    assert forall|n: int| 0 <= n < b.all.len() implies b.and(one).all[n] == b.all[n] by {}
}

/// As many copies were begun as the list has, and those that were not seen over wait.
#[verifier::opaque]
spec fn counts_right(begun: u64, seen: u64, waits: nat, all: nat) -> bool {
    begun == all && seen <= begun && waits == begun - seen
}

/// A place that may get a value is there, has none, and is named once.
#[verifier::opaque]
spec fn vacant_ok<A>(slots: Seq<Slot<A>>, vacant: Seq<u32>) -> bool {
    &&& vacant.no_duplicates()
    &&& forall|j: int|
        0 <= j < vacant.len() ==> (#[trigger] vacant[j]) < slots.len()
            && slots[vacant[j] as int].value is None
}

/// `on` with `x`, or without it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn set_to(on: ISet<DeviceValue>, x: DeviceValue, is: bool) -> ISet<DeviceValue> {
    if is {
        on.insert(x)
    } else {
        on.remove(x)
    }
}

/// Place `x.at` gets a value, in the place of one of the same name or of none.
proof fn lemma_slot_set<A: HoldsBytes>(slots: Seq<Slot<A>>, x: DeviceValue, s: Slot<A>, chips: int)
    requires
        slots_ok(slots, chips),
        x.at < slots.len(),
        s.turn == x.turn,
        slots[x.at as int].turn == x.turn,
        s.value matches Some(v) && value_ok(v, chips),
    ensures
        slots_ok(slots.update(x.at as int, s), chips),
        values_in(slots.update(x.at as int, s)) == values_in(slots).insert(
            x,
            value_view(s.value->0),
        ),
        on_chip_in(slots.update(x.at as int, s)) == set_to(
            on_chip_in(slots),
            x,
            s.value->0.contents is Device,
        ),
        values_in(slots).contains_key(x) == (slots[x.at as int].value is Some),
{
    reveal(slots_ok);
    reveal(values_in);
    reveal(on_chip_in);
    let after = slots.update(x.at as int, s);
    assert(values_in(after) =~= values_in(slots).insert(x, value_view(s.value->0)));
    assert(on_chip_in(after) =~= set_to(on_chip_in(slots), x, s.value->0.contents is Device));
}

/// One place more, with a value.
proof fn lemma_slot_more<A: HoldsBytes>(slots: Seq<Slot<A>>, x: DeviceValue, s: Slot<A>, chips: int)
    requires
        slots_ok(slots, chips),
        x.at == slots.len(),
        s.turn == x.turn,
        s.value matches Some(v) && value_ok(v, chips),
    ensures
        slots_ok(slots.push(s), chips),
        !values_in(slots).contains_key(x),
        values_in(slots.push(s)) == values_in(slots).insert(x, value_view(s.value->0)),
        on_chip_in(slots.push(s)) == set_to(on_chip_in(slots), x, s.value->0.contents is Device),
{
    reveal(slots_ok);
    reveal(values_in);
    reveal(on_chip_in);
    let after = slots.push(s);
    assert(values_in(after) =~= values_in(slots).insert(x, value_view(s.value->0)));
    assert(on_chip_in(after) =~= set_to(on_chip_in(slots), x, s.value->0.contents is Device));
}

/// Place `x.at` loses its value `x`.
proof fn lemma_slot_out<A: HoldsBytes>(slots: Seq<Slot<A>>, x: DeviceValue, s: Slot<A>, chips: int)
    requires
        slots_ok(slots, chips),
        is_in(slots, x),
        s.value is None,
    ensures
        slots_ok(slots.update(x.at as int, s), chips),
        values_in(slots.update(x.at as int, s)) == values_in(slots).remove(x),
        on_chip_in(slots.update(x.at as int, s)) == on_chip_in(slots).remove(x),
{
    reveal(slots_ok);
    reveal(values_in);
    reveal(on_chip_in);
    let after = slots.update(x.at as int, s);
    assert(values_in(after) =~= values_in(slots).remove(x));
    assert(on_chip_in(after) =~= on_chip_in(slots).remove(x));
}

/// A place that has a value may not get one, so another value in it changes nothing of that.
proof fn lemma_vacant_stays<A>(slots: Seq<Slot<A>>, vacant: Seq<u32>, at: int, s: Slot<A>)
    requires
        vacant_ok(slots, vacant),
        0 <= at < slots.len(),
        s.value is None || !vacant.contains(at as u32),
        at <= u32::MAX,
    ensures
        vacant_ok(slots.update(at, s), vacant),
{
    reveal(vacant_ok);
    assert forall|j: int| 0 <= j < vacant.len() implies (#[trigger] vacant[j]) < slots.len()
        && slots.update(at, s)[vacant[j] as int].value is None by {
        assert(vacant.contains(vacant[j]));
    }
}

// ---------------------------------------------------------------- What runs, and the reads
/// The signatures that are kept are the programs'.
#[verifier::opaque]
spec fn programs_ok<D: ProgramDriver>(programs: Seq<HeldProgram<D::Program>>) -> bool {
    forall|i: int| 0 <= i < programs.len() ==> program_ok::<D>(#[trigger] programs[i])
}

/// The line, front first.
spec fn begun_in<D: ProgramDriver>(runs: Seq<RunBegun<D>>) -> Seq<super::line::BegunView> {
    runs.map_values(|b: RunBegun<D>| begun_view(b))
}

/// The copies to the chips that nobody saw arrive, by their calls.
spec fn copies_in<D: ProgramDriver>(copies: Seq<CopyBegun<D::Event>>) -> Seq<int> {
    copies.map_values(|c: CopyBegun<D::Event>| D::call_of(&c.event))
}

/// **Of every copy that was not seen over, the host still has the bytes**: those of the very array
/// that it brings.
#[verifier::opaque]
spec fn host_has<E>(copies: Seq<CopyBegun<E>>, b: Brought) -> bool {
    forall|i: int|
        0 <= i < copies.len() && b.seen + i < b.all.len() ==> {
            let array = b.all[b.seen + i].array;
            (#[trigger] copies[i]).host.bytes_of(array.bytes.len()) == array.bytes
        }
}

/// The read-backs whose bytes nobody took.
spec fn reads_in<D: ProgramDriver>(reads: Seq<HeldReading<D>>) -> Seq<ReadView> {
    reads.map_values(|r: HeldReading<D>| read_view(r))
}

/// What runs is of this device.
#[verifier::opaque]
spec fn runs_of<D: ProgramDriver>(runs: Seq<RunBegun<D>>, device: Loc) -> bool {
    forall|i: int| 0 <= i < runs.len() ==> D::made_by(&(#[trigger] runs[i]).event) == device
}

/// The copies are of this device.
#[verifier::opaque]
spec fn copies_of<D: ProgramDriver>(copies: Seq<CopyBegun<D::Event>>, device: Loc) -> bool {
    forall|i: int| 0 <= i < copies.len() ==> D::made_by(&(#[trigger] copies[i]).event) == device
}

/// The readings are of this device, and each has a number that was given.
#[verifier::opaque]
spec fn reads_ok<D: ProgramDriver>(reads: Seq<HeldReading<D>>, device: Loc, last: nat) -> bool {
    &&& forall|i: int|
        0 <= i < reads.len() ==> D::read_on(&(#[trigger] reads[i]).reading) == device && 0
            < reads[i].number <= last
    &&& reads_apart(reads_in(reads))
}

/// The numbers that were given are those from 1 to the last.
#[verifier::opaque]
spec fn numbers_ok(line: IMap<nat, int>, last: nat) -> bool {
    forall|n: nat| #[trigger] line.contains_key(n) <==> 0 < n <= last
}

/// One thing that runs got another list of what goes after it: nothing that the line says changed.
proof fn lemma_run_kept<D: ProgramDriver>(
    runs: Seq<RunBegun<D>>,
    at: int,
    b: RunBegun<D>,
    device: Loc,
)
    requires
        0 <= at < runs.len(),
        runs_of(runs, device),
        b.number == runs[at].number && b.event == runs[at].event,
    ensures
        runs_of(runs.update(at, b), device),
        begun_in(runs.update(at, b)) == begun_in(runs),
{
    reveal(runs_of);
    assert(begun_in(runs.update(at, b)) =~= begun_in(runs));
}

fn gone() -> OwnerEnd {
    OwnerEnd::StateWrong("a value is gone")
}

impl<D: ProgramDriver> OwnerHeld<D> {
    /// All of it.
    pub closed spec fn view(&self) -> HeldView {
        HeldView {
            device: self.device@,
            chips: self.chips as int,
            values: values_in(self.slots@),
            on_chip: on_chip_in(self.slots@),
            programs: self.programs@.map_values(|p: HeldProgram<D::Program>| loaded_view::<D>(p)),
            line: LineView {
                last: self.last as nat,
                line: self.line@,
                begun: begun_in(self.runs@),
                copies: copies_in::<D>(self.copies@),
                brought: Brought { all: self.brought@, seen: self.seen as int },
            },
            reads: reads_in(self.reads@),
        }
    }

    /// **The invariant.**
    pub closed spec fn wf(&self) -> bool {
        &&& slots_ok(self.slots@, self.chips as int)
        &&& vacant_ok(self.slots@, self.vacant@)
        &&& programs_ok::<D>(self.programs@)
        &&& runs_of(self.runs@, self.device@)
        &&& copies_of::<D>(self.copies@, self.device@)
        &&& reads_ok(self.reads@, self.device@, self.last as nat)
        &&& numbers_ok(self.line@, self.last as nat)
        &&& ways_right(self.slots@, Brought { all: self.brought@, seen: self.seen as int })
        &&& counts_right(self.begun, self.seen, self.copies@.len(), self.brought@.len())
        &&& host_has(self.copies@, Brought { all: self.brought@, seen: self.seen as int })
    }

    /// **Which copy is that of a value's array**: the place of its own sending among all copies
    /// that were begun.
    pub closed spec fn own_copy(&self) -> IMap<DeviceValue, int> {
        copies_own(self.slots@)
    }

    /// **The copy of just the array that value `x` holds was seen over.** Another one that brought
    /// the same bytes is not meant.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn own_has_come(&self, x: DeviceValue) -> bool {
        self.own_copy().contains_key(x) && self.own_copy()[x] < self@.line.brought.seen
    }

    /// How many places for values were ever made.
    pub closed spec fn place_count(&self) -> int {
        self.slots@.len() as int
    }

    /// A value that is there has one of the places.
    pub(in crate::own) proof fn lemma_place(&self, x: DeviceValue)
        requires
            self@.values.contains_key(x),
        ensures
            x.at < self.place_count(),
    {
        reveal(values_in);
    }

    /// Two values that are there and have one place are one.
    pub(in crate::own) proof fn lemma_one_value_a_place(&self, x: DeviceValue, y: DeviceValue)
        requires
            self@.values.contains_key(x),
            self@.values.contains_key(y),
            x.at == y.at,
        ensures
            x == y,
    {
        reveal(values_in);
    }

    /// A value that holds an array is there.
    pub proof fn lemma_on_chip_is_there(&self, x: DeviceValue)
        requires
            self@.on_chip.contains(x),
        ensures
            self@.values.contains_key(x),
            self@.values[x].bytes is Some,
    {
        reveal(values_in);
        reveal(on_chip_in);
    }

    pub fn empty(chips: usize, limit: usize, Ghost(device): Ghost<Loc>) -> (r: Self)
        ensures
            r.wf(),
            r@ == (HeldView {
                device,
                chips: chips as int,
                values: IMap::empty(),
                on_chip: ISet::empty(),
                programs: Seq::empty(),
                line: LineView {
                    last: 0,
                    line: IMap::empty(),
                    begun: Seq::empty(),
                    copies: Seq::empty(),
                    brought: Brought::none(),
                },
                reads: Seq::empty(),
            }),
    {
        let r = OwnerHeld {
            chips,
            limit,
            slots: Vec::new(),
            vacant: Vec::new(),
            programs: Vec::new(),
            runs: VecDeque::new(),
            last: 0,
            reads: Vec::new(),
            copies: VecDeque::new(),
            begun: 0,
            seen: 0,
            brought: Ghost(Seq::empty()),
            left: Vec::new(),
            device: Ghost(device),
            line: Ghost(IMap::empty()),
        };
        proof {
            reveal(slots_ok);
            reveal(vacant_ok);
            reveal(programs_ok);
            reveal(runs_of);
            reveal(copies_of);
            reveal(reads_ok);
            reveal(reads_apart);
            reveal(numbers_ok);
            reveal(ways_right);
            reveal(counts_right);
            reveal(host_has);
            reveal(values_in);
            reveal(on_chip_in);
            assert(r@.values =~= IMap::empty());
            assert(r@.on_chip =~= ISet::empty());
            assert(r@.programs =~= Seq::empty());
            assert(r@.line.begun =~= Seq::empty());
            assert(r@.line.copies =~= Seq::empty());
            assert(r@.reads =~= Seq::empty());
        }
        r
    }

    pub fn value(&self, value: DeviceValue) -> (r: Result<&OwnedValue<D::Array>, OwnerRefusal>)
        requires
            self.wf(),
        ensures
            r matches Ok(of) ==> {
                &&& self@.values.contains_key(value)
                &&& self@.values[value] == value_view(*of)
                &&& value_ok(*of, self@.chips) && way_in(of.contents, self@.line.brought)
                &&& self@.on_chip.contains(value) == (of.contents is Device)
            },
            r matches Err(why) ==> !self@.values.contains_key(value) && why
                == OwnerRefusal::NoSuchValue(value),
    {
        proof {
            reveal(values_in);
            reveal(on_chip_in);
            reveal(slots_ok);
            reveal(ways_right);
        }
        let at = value.at as usize;
        if at >= self.slots.len() || self.slots[at].turn != value.turn {
            return Err(OwnerRefusal::NoSuchValue(value));
        }
        match &self.slots[at].value {
            Some(of) => Ok(of),
            None => Err(OwnerRefusal::NoSuchValue(value)),
        }
    }

    pub fn program(&self, program: LoadedProgram) -> (r: Result<
        &HeldProgram<D::Program>,
        OwnerRefusal,
    >)
        requires
            self.wf(),
        ensures
            r is Ok <==> 0 <= program.place() < self@.programs.len(),
            r matches Ok(p) ==> self@.programs[program.place()] == loaded_view::<D>(*p)
                && program_ok::<D>(*p),
            r matches Err(why) ==> why == OwnerRefusal::NoSuchProgram(program),
    {
        proof {
            reveal(programs_ok);
            program.lemma_place();
        }
        let at = program.at as usize;
        if at >= self.programs.len() {
            return Err(OwnerRefusal::NoSuchProgram(program));
        }
        Ok(&self.programs[at])
    }

    /// The place of one more program.
    pub fn next_program(&self) -> (r: Result<LoadedProgram, OwnerRefusal>)
        ensures
            r matches Ok(p) ==> p.place() == self@.programs.len(),
            r matches Err(why) ==> why is TooMany,
    {
        match u32::try_from(self.programs.len()) {
            Ok(at) => {
                let next = LoadedProgram { at };
                proof {
                    next.lemma_place();
                }
                Ok(next)
            },
            Err(_) => Err(OwnerRefusal::TooMany),
        }
    }

    /// One more program, at [`next_program`](Self::next_program).
    pub fn add_program(&mut self, program: HeldProgram<D::Program>)
        requires
            old(self).wf(),
            program_ok::<D>(program),
        ensures
            final(self).wf(),
            final(self)@ == (HeldView {
                programs: old(self)@.programs.push(loaded_view::<D>(program)),
                ..old(self)@
            }),
    {
        self.programs.push(program);
        proof {
            reveal(programs_ok);
            assert(self@.programs =~= old(self)@.programs.push(loaded_view::<D>(program)));
        }
    }

    /// How many chips the device has.
    pub fn chips(&self) -> (r: usize)
        ensures
            r == self@.chips,
    {
        self.chips
    }

    /// How many steps may be in flight.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// How many places for values were ever made.
    pub fn places(&self) -> (r: usize)
        ensures
            r == self.place_count(),
    {
        self.slots.len()
    }

    /// Whether `n` more values have a place.
    pub fn has_room(&self, n: usize) -> bool {
        n <= self.vacant.len() || (self.slots.len() <= u32::MAX as usize && n - self.vacant.len()
            <= u32::MAX as usize - self.slots.len())
    }

    /// One more value.
    pub fn add(&mut self, value: OwnedValue<D::Array>) -> (r: Result<DeviceValue, OwnerRefusal>)
        requires
            old(self).wf(),
            value_ok(value, old(self)@.chips) && way_in(value.contents, old(self)@.line.brought),
        ensures
            final(self).wf(),
            r matches Ok(x) ==> !old(self)@.values.contains_key(x) && final(self)@ == (HeldView {
                values: old(self)@.values.insert(x, value_view(value)),
                on_chip: set_to(old(self)@.on_chip, x, value.contents is Device),
                ..old(self)@
            }),
            r matches Err(why) ==> why is TooMany && final(self)@ == old(self)@,
    {
        let ghost had = self.slots@;
        let ghost free = self.vacant@;
        proof {
            reveal(ways_right);
        }
        if let Some(at) = self.vacant.pop() {
            proof {
                lemma_place_taken(had, free);
            }
            let place = at as usize;
            if place < self.slots.len() {
                let turn = self.slots[place].turn;
                self.slots[place].value = Some(value);
                let ghost x = DeviceValue { at, turn };
                proof {
                    let s = Slot { turn, value: Some(value) };
                    assert(self.slots@ =~= had.update(at as int, s));
                    lemma_slot_set(had, x, s, self.chips as int);
                    lemma_vacant_stays(had, self.vacant@, at as int, s);
                }
                return Ok(DeviceValue { at, turn });
            }
        }
        let Ok(at) = u32::try_from(self.slots.len()) else {
            return Err(OwnerRefusal::TooMany);
        };
        self.slots.push(Slot { turn: 0, value: Some(value) });
        proof {
            let s = Slot { turn: 0, value: Some(value) };
            let x = DeviceValue { at, turn: 0 };
            assert(self.slots@ =~= had.push(s));
            lemma_slot_more(had, x, s, self.chips as int);
            assert(vacant_ok(self.slots@, self.vacant@)) by {
                reveal(vacant_ok);
            }
        }
        Ok(DeviceValue { at, turn: 0 })
    }

    /// Puts `contents` into a value. Gives what it held. **The one function that changes what array
    /// a value holds**, but for [`add`](Self::add) and [`take_value_out`](Self::take_value_out).
    fn swap(&mut self, value: DeviceValue, contents: Contents<D::Array>) -> (r: Result<
        Contents<D::Array>,
        OwnerEnd,
    >)
        requires
            old(self).wf(),
            old(self)@.values.contains_key(value) ==> contents_ok(
                contents,
                old(self)@.values[value].chip,
                old(self)@.values[value].kind,
            ),
            way_in(contents, old(self)@.line.brought),
        ensures
            final(self).wf(),
            r matches Ok(was) ==> {
                let v = old(self)@.values[value];
                &&& old(self)@.values.contains_key(value)
                &&& contents_ok(was, v.chip, v.kind) && v.bytes == bytes_in(was, v.kind)
                &&& way_in(was, old(self)@.line.brought)
                &&& old(self)@.on_chip.contains(value) == (was is Device)
                &&& final(self)@ == (HeldView {
                    values: old(self)@.values.insert(
                        value,
                        ValueView { bytes: bytes_in(contents, v.kind), ..v },
                    ),
                    on_chip: set_to(old(self)@.on_chip, value, contents is Device),
                    ..old(self)@
                })
            },
            r is Err ==> !old(self)@.values.contains_key(value) && final(self)@ == old(self)@,
            r matches Ok(was) ==> {
                &&& copy_of(was) == copy_in(old(self).own_copy(), value)
                &&& final(self).own_copy() == with_copy(
                    old(self).own_copy(),
                    value,
                    copy_of(contents),
                )
            },
    {
        let ghost had = self.slots@;
        proof {
            reveal(values_in);
            reveal(on_chip_in);
            reveal(slots_ok);
            reveal(ways_right);
        }
        let at = value.at as usize;
        if at >= self.slots.len() || self.slots[at].turn != value.turn {
            return Err(gone());
        }
        let mut other = contents;
        match &mut self.slots[at].value {
            Some(of) => {
                std::mem::swap(&mut of.contents, &mut other);
                proof {
                    let s = Slot {
                        turn: value.turn,
                        value: Some(OwnedValue { contents, ..had[at as int].value->0 }),
                    };
                    assert(self.slots@ =~= had.update(at as int, s));
                    lemma_slot_set(had, value, s, self.chips as int);
                    lemma_copy_set(had, value, s);
                    assert(!self.vacant@.contains(value.at)) by {
                        reveal(vacant_ok);
                    }
                    lemma_vacant_stays(had, self.vacant@, at as int, s);
                }
                Ok(other)
            },
            None => {
                proof {
                    assert(self.slots@ =~= had);
                }
                Err(gone())
            },
        }
    }

    /// Puts `contents` into a value. Gives the array to free now, as [`put_away`](Self::put_away).
    pub fn put_contents(&mut self, value: DeviceValue, contents: Contents<D::Array>) -> (r: Result<
        Option<D::Array>,
        OwnerEnd,
    >)
        requires
            old(self).wf(),
            old(self)@.values.contains_key(value) ==> contents_ok(
                contents,
                old(self)@.values[value].chip,
                old(self)@.values[value].kind,
            ),
            way_in(contents, old(self)@.line.brought),
        ensures
            final(self).wf(),
            r is Ok ==> old(self)@.values.contains_key(value) && final(self)@ == (HeldView {
                values: old(self)@.values.insert(
                    value,
                    ValueView {
                        bytes: bytes_in(contents, old(self)@.values[value].kind),
                        ..old(self)@.values[value]
                    },
                ),
                on_chip: set_to(old(self)@.on_chip, value, contents is Device),
                ..old(self)@
            }),
            r is Err ==> !old(self)@.values.contains_key(value) && final(self)@ == old(self)@,
    {
        let was = self.swap(value, contents)?;
        Ok(self.put_away(was))
    }

    /// Takes a value out for ever. Gives the array to free now, as [`put_away`](Self::put_away).
    pub fn take_value_out(&mut self, value: DeviceValue) -> (r: Result<Option<D::Array>, OwnerEnd>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> old(self)@.values.contains_key(value) && final(self)@ == (HeldView {
                values: old(self)@.values.remove(value),
                on_chip: old(self)@.on_chip.remove(value),
                ..old(self)@
            }),
            r is Err ==> !old(self)@.values.contains_key(value) && final(self)@ == old(self)@,
    {
        let array = self.put_contents(value, Contents::Nothing)?;
        let ghost had = self.slots@;
        let ghost free = self.vacant@;
        proof {
            reveal(ways_right);
            assert(values_in(had) == self@.values);
            assert(values_in(had).contains_key(value));
            assert(is_in(had, value)) by {
                reveal(values_in);
            }
        }
        let at = value.at as usize;
        if at < self.slots.len() {
            self.slots[at].value = None;
            proof {
                let s = Slot { turn: value.turn, value: None };
                assert(self.slots@ =~= had.update(at as int, s));
                lemma_vacant_stays(had, free, at as int, s);
                lemma_slot_out(had, value, s, self.chips as int);
            }
            // A place whose turns are used up gets no value any more.
            let turn = self.slots[at].turn;
            if turn < u32::MAX {
                self.slots[at].turn = turn + 1;
                self.vacant.push(value.at);
                proof {
                    let s = Slot { turn: (turn + 1) as u32, value: None };
                    assert(self.slots@ =~= had.update(at as int, s));
                    lemma_vacant_stays(had, free, at as int, s);
                    lemma_slot_out(had, value, s, self.chips as int);
                    assert(vacant_ok(self.slots@, self.vacant@)) by {
                        reveal(vacant_ok);
                    }
                }
            }
        }
        proof {
            assert(self@.values =~= old(self)@.values.remove(value));
            assert(self@.on_chip =~= old(self)@.on_chip.remove(value));
        }
        Ok(array)
    }

    /// The bytes of `value` have gone to its chip as `array`. `comes` ends when they are there.
    pub fn arrived(
        &mut self,
        value: DeviceValue,
        array: D::Array,
        sent: ValueBytes,
        comes: D::Event,
    ) -> (r: Result<(), OwnerEnd>)
        requires
            old(self).wf(),
            D::made_by(&comes) == old(self)@.device,
            old(self)@.values.contains_key(value) ==> {
                let v = old(self)@.values[value];
                &&& array.holds() == (ChipBytes {
                    chip: v.chip,
                    kind: v.kind,
                    bytes: array.holds().bytes,
                })
                &&& v.bytes == Some(array.holds().bytes) && array.holds().bytes.len() == size_of(
                    v.kind,
                )
                &&& sent.bytes_of(size_of(v.kind)) == array.holds().bytes
            },
        ensures
            final(self).wf(),
            r is Ok ==> old(self)@.values.contains_key(value) && final(self)@ == (HeldView {
                on_chip: old(self)@.on_chip.insert(value),
                line: copy_too(old(self)@.line, D::call_of(&comes), array.holds()),
                ..old(self)@
            }),
            r is Ok ==> final(self).own_copy().contains_key(value) && final(self).own_copy()[value]
                == old(self)@.line.brought.all.len(),
    {
        let brings = match self.value(value) {
            Ok(of) => ArrayAsked { chip: of.chip, bytes: of.bytes },
            Err(_) => return Err(gone()),
        };
        let nth = self.begun;
        let Some(begun) = nth.checked_add(1) else {
            return Err(OwnerEnd::StateWrong("no number is left for a copy"));
        };
        let ghost one = SentCopy { call: D::call_of(&comes), array: array.holds() };
        self.copies.push_back(CopyBegun { event: comes, brings, host: sent });
        self.begun = begun;
        self.brought = Ghost(self.brought@.push(one));
        proof {
            reveal(copies_of);
            reveal(counts_right);
            reveal(host_has);
            lemma_ways_stay(self.slots@, old(self)@.line.brought, one);
            assert(copies_in::<D>(self.copies@) =~= copies_in::<D>(old(self).copies@).push(
                D::call_of(&comes),
            ));
        }
        let arrival = Arrival::Sent { nth };
        self.swap(value, Contents::Device { array, arrival })?;
        proof {
            assert(self@.values =~= old(self)@.values);
        }
        Ok(())
    }

    /// The first copy to a chip that nobody saw arrive.
    pub fn first_copy(&self) -> (r: Option<&D::Event>)
        requires
            self.wf(),
        ensures
            r is Some <==> self@.line.copies.len() > 0,
            r matches Some(e) ==> D::made_by(e) == self@.device && D::call_of(e)
                == self@.line.copies[0],
    {
        proof {
            reveal(copies_of);
        }
        if self.copies.len() > 0 {
            Some(&self.copies[0].event)
        } else {
            None
        }
    }

    /// The first copy arrived.
    pub fn copy_over(&mut self)
        requires
            old(self).wf(),
            old(self)@.line.copies.len() > 0,
        ensures
            final(self).wf(),
            final(self)@ == (HeldView {
                line: LineView {
                    copies: old(self)@.line.copies.drop_first(),
                    brought: old(self)@.line.brought.one_over(),
                    ..old(self)@.line
                },
                ..old(self)@
            }),
            final(self).own_copy() == old(self).own_copy(),
    {
        proof {
            reveal(counts_right);
            reveal(host_has);
            lemma_ways_stay(self.slots@, self@.line.brought, arbitrary());
        }
        // Its event says no more, and the host lets its bytes go.
        let _over = self.copies.pop_front();
        self.seen += 1;
        proof {
            reveal(copies_of);
            assert(self@.line.copies =~= old(self)@.line.copies.drop_first());
        }
    }

    /// The place in the line of the last step that runs.
    fn last_step(&self) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.runs@.len(),
    {
        let mut i = self.runs.len();
        while i > 0
            invariant
                i <= self.runs@.len(),
            decreases i,
        {
            i -= 1;
            if self.runs[i].what.is_step() {
                return Some(i);
            }
        }
        None
    }

    /// No value holds `contents` any more. An array whose copy runs is kept until that is over. One
    /// that a step may use is freed after the last step; this gives it back when there is none.
    fn put_away(&mut self, contents: Contents<D::Array>) -> (r: Option<D::Array>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@,
    {
        let (array, arrival) = match contents {
            Contents::Device { array, arrival } => (array, arrival),
            Contents::Nothing | Contents::Host(_) => return None,
        };
        if let Some(nth) = self.not_come(&arrival) {
            self.left.push(LeftArray { nth, array });
            return None;
        }
        self.after_steps(array)
    }

    /// Nobody asks for `array` any more, and its copy is over. It is freed after the last step;
    /// this gives it back when there is none.
    fn after_steps(&mut self, array: D::Array) -> (r: Option<D::Array>)
        requires
            old(self).wf(),
        ensures
            final(self).slots@ == old(self).slots@,
            final(self).left@ == old(self).left@,
            final(self).wf(),
            final(self)@ == old(self)@,
    {
        let Some(i) = self.last_step() else {
            return Some(array);
        };
        let ghost had = self.runs@;
        let r = match &mut self.runs[i].what {
            What::Step { after } => {
                after.push(array);
                None
            },
            What::Read => Some(array),
        };
        proof {
            lemma_run_kept(had, i as int, self.runs@[i as int], self.device@);
            assert(self.runs@ =~= had.update(i as int, self.runs@[i as int]));
        }
        r
    }

    /// One more that runs. Gives its number. `calls`: how many calls the driver has got.
    fn begin(&mut self, event: D::Event, what: What<D::Array>, Ghost(calls): Ghost<int>) -> (r:
        Result<u64, OwnerEnd>)
        requires
            old(self).wf(),
            D::made_by(&event) == old(self)@.device,
        ensures
            final(self).wf(),
            r matches Ok(n) ==> n == old(self)@.line.last + 1 && final(self)@ == (HeldView {
                line: begun_too(old(self)@.line, calls, D::call_of(&event)),
                ..old(self)@
            }),
    {
        let number = self.note(Ghost(calls))?;
        let ghost had = self.runs@;
        self.runs.push_back(RunBegun { number, event, what });
        proof {
            reveal(runs_of);
            assert(self@.line.begun =~= old(self)@.line.begun.push(
                super::line::BegunView { number: number as nat, call: D::call_of(&event) },
            ));
        }
        Ok(number)
    }

    /// The first in the line, if its number is `upto` at most.
    pub fn first_to(&self, upto: u64) -> (r: Option<&RunBegun<D>>)
        requires
            self.wf(),
        ensures
            r matches Some(b) ==> self@.line.begun.len() > 0 && self@.line.begun[0] == begun_view(
                *b,
            ) && b.number <= upto && D::made_by(&b.event) == self@.device,
            r is None ==> self@.line.begun.len() == 0 || self@.line.begun[0].number > upto,
    {
        proof {
            reveal(runs_of);
        }
        let n = self.runs.len();
        if n > 0 && self.runs[0].number <= upto {
            Some(&self.runs[0])
        } else {
            None
        }
    }

    /// The first in the line ended well. Gives what is to be freed.
    pub fn first_over(&mut self) -> (r: Vec<D::Array>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            old(self)@.line.begun.len() == 0 ==> final(self)@ == old(self)@,
            old(self)@.line.begun.len() > 0 ==> final(self)@ == (HeldView {
                line: LineView { begun: old(self)@.line.begun.drop_first(), ..old(self)@.line },
                ..old(self)@
            }),
    {
        let Some(begun) = self.runs.pop_front() else {
            return Vec::new();
        };
        proof {
            reveal(runs_of);
            assert(begun_in(self.runs@) =~= old(self)@.line.begun.drop_first());
        }
        match begun.what {
            What::Step { after } => after,
            What::Read => Vec::new(),
        }
    }

    /// A call with nothing to run on the device. It gets the next number and no place in the line:
    /// it is over once all before it are. `calls`: how many calls the driver has got.
    pub fn note(&mut self, Ghost(calls): Ghost<int>) -> (r: Result<u64, OwnerEnd>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(n) ==> {
                &&& n == old(self)@.line.last + 1
                &&& !old(self)@.line.line.contains_key(n as nat)
                &&& final(self)@ == (HeldView {
                    line: numbered(old(self)@.line, calls),
                    ..old(self)@
                })
            },
            r is Err ==> final(self)@ == old(self)@,
    {
        if self.last == u64::MAX {
            return Err(OwnerEnd::StateWrong("no number is left for a call"));
        }
        self.last += 1;
        self.line = Ghost(self.line@.insert(self.last as nat, calls));
        proof {
            reveal(numbers_ok);
            reveal(reads_ok);
        }
        Ok(self.last)
    }

    /// The number of the last call.
    pub fn last(&self) -> (r: u64)
        ensures
            r == self@.line.last,
    {
        self.last
    }

    /// How many steps are in flight.
    pub fn steps(&self) -> (r: usize)
        ensures
            r <= self@.line.begun.len(),
    {
        let mut steps = 0;
        let mut i = 0;
        while i < self.runs.len()
            invariant
                steps <= i <= self.runs@.len(),
            decreases self.runs@.len() - i,
        {
            if self.runs[i].what.is_step() {
                steps += 1;
            }
            i += 1;
        }
        steps
    }

    /// The oldest step, by its number, when as many are in flight as the limit allows.
    pub fn in_the_way(&self) -> (r: Option<u64>)
        ensures
            r matches Some(n) ==> exists|i: int|
                0 <= i < self@.line.begun.len() && (#[trigger] self@.line.begun[i]).number == n,
    {
        if self.steps() < self.limit {
            return None;
        }
        let mut i = 0;
        while i < self.runs.len()
            invariant
                i <= self.runs@.len(),
            decreases self.runs@.len() - i,
        {
            if self.runs[i].what.is_step() {
                let number = self.runs[i].number;
                assert(self@.line.begun[i as int].number == number);
                return Some(number);
            }
            i += 1;
        }
        None
    }

    /// A read-back was begun. Gives its number. `calls`: how many calls the driver has got.
    pub fn reading(
        &mut self,
        bytes: u64,
        reading: D::Reading,
        event: D::Event,
        Ghost(calls): Ghost<int>,
    ) -> (r: Result<u64, OwnerEnd>)
        requires
            old(self).wf(),
            D::made_by(&event) == old(self)@.device,
            D::read_on(&reading) == old(self)@.device,
        ensures
            final(self).wf(),
            r matches Ok(n) ==> {
                &&& n == old(self)@.line.last + 1
                &&& !old(self)@.line.line.contains_key(n as nat)
                &&& final(self)@ == (HeldView {
                    line: begun_too(old(self)@.line, calls, D::call_of(&event)),
                    reads: old(self)@.reads.push(
                        ReadView {
                            number: n as nat,
                            call: D::read_by(&reading),
                            bytes: bytes as nat,
                        },
                    ),
                    ..old(self)@
                })
                &&& final(self)@.read_calls() == old(self)@.read_calls().insert(
                    n as nat,
                    D::read_by(&reading),
                )
            },
    {
        let number = self.begin(event, What::Read, Ghost(calls))?;
        let ghost had = self.reads@;
        self.reads.push(HeldReading { number, bytes, reading });
        proof {
            let r = ReadView {
                number: number as nat,
                call: D::read_by(&reading),
                bytes: bytes as nat,
            };
            assert(reads_in(self.reads@) =~= reads_in(had).push(r));
            assert(!old(self)@.line.line.contains_key(number as nat)) by {
                reveal(numbers_ok);
            }
            reveal(reads_ok);
            assert forall|i: int| 0 <= i < reads_in(had).len() implies (#[trigger] reads_in(
                had,
            )[i]).number != r.number by {
                assert(old(self).reads@[i].number <= old(self).last);
            }
            lemma_read_more(reads_in(had), r);
        }
        Ok(number)
    }

    /// The place among `reads` of the read-back with this number.
    pub fn read_at(&self, number: u64) -> (r: Result<usize, OwnerRefusal>)
        requires
            self.wf(),
        ensures
            r matches Ok(i) ==> {
                &&& i < self@.reads.len() && self@.reads[i as int].number == number
                &&& self@.read_calls().contains_key(number as nat)
                &&& self@.read_calls()[number as nat] == self@.reads[i as int].call
            },
            r matches Err(why) ==> why is NoSuchRead && !self@.read_calls().contains_key(
                number as nat,
            ),
    {
        let mut i = 0;
        while i < self.reads.len()
            invariant
                self.wf(),
                i <= self.reads@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self@.reads[j]).number != number,
            decreases self.reads@.len() - i,
        {
            if self.reads[i].number == number {
                proof {
                    reveal(reads_ok);
                    lemma_read_at(self@.reads, i as int);
                }
                return Ok(i);
            }
            i += 1;
        }
        proof {
            lemma_no_read(self@.reads, number as nat);
        }
        Err(OwnerRefusal::NoSuchRead)
    }

    /// Takes the read-back at this place among `reads` out.
    pub fn take_read(&mut self, at: usize) -> (r: Option<HeldReading<D>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Some <==> at < old(self)@.reads.len(),
            r is None ==> final(self)@ == old(self)@,
            r matches Some(x) ==> {
                &&& read_view(x) == old(self)@.reads[at as int]
                &&& D::read_on(&x.reading) == old(self)@.device
                &&& final(self)@ == (HeldView {
                    reads: old(self)@.reads.update(at as int, old(self)@.reads.last()).drop_last(),
                    ..old(self)@
                })
                &&& final(self)@.read_calls() == old(self)@.read_calls().remove(x.number as nat)
            },
    {
        if at < self.reads.len() {
            let taken = self.reads.swap_remove(at);
            proof {
                let had = reads_in(old(self).reads@);
                reveal(reads_ok);
                assert(reads_in(self.reads@) =~= had.update(at as int, had.last()).drop_last());
                lemma_read_out(had, at as int);
            }
            Some(taken)
        } else {
            None
        }
    }

    /// Every array that a value holds, taken out.
    pub fn all_arrays(&mut self) -> (r: Vec<D::Array>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self)@ == (HeldView {
                values: IMap::empty(),
                on_chip: ISet::empty(),
                ..old(self)@
            }),
    {
        let mut slots = Vec::new();
        std::mem::swap(&mut self.slots, &mut slots);
        // No place is left that may get a value.
        self.vacant = Vec::new();
        proof {
            reveal(slots_ok);
            reveal(ways_right);
            reveal(vacant_ok);
            reveal(values_in);
            reveal(on_chip_in);
            assert(self@.values =~= IMap::empty());
            assert(self@.on_chip =~= ISet::empty());
        }
        let mut arrays = Vec::new();
        for slot in slots {
            if let Some(value) = slot.value {
                if let Contents::Device { array, .. } = value.contents {
                    arrays.push(array);
                }
            }
        }
        arrays
    }

    /// Every program, taken out.
    pub fn all_programs(&mut self) -> (r: Vec<HeldProgram<D::Program>>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self)@ == (HeldView { programs: Seq::empty(), ..old(self)@ }),
    {
        let mut programs = Vec::new();
        std::mem::swap(&mut self.programs, &mut programs);
        proof {
            reveal(programs_ok);
            assert(self@.programs =~= Seq::empty());
        }
        programs
    }

    /// How many arrays the values hold.
    fn kept(&self) -> usize {
        let mut kept = 0;
        let mut i = 0;
        while i < self.slots.len()
            invariant
                kept <= i <= self.slots@.len(),
            decreases self.slots@.len() - i,
        {
            if let Some(value) = &self.slots[i].value {
                if let Contents::Device { .. } = &value.contents {
                    kept += 1;
                }
            }
            i += 1;
        }
        kept
    }

    /// What is left when all this is given up.
    pub fn left(&self) -> Vec<Unended> {
        let steps = self.steps();
        let reads = self.runs.len() - steps;
        let mut arrays = self.kept().saturating_add(self.left.len());
        let mut i = 0;
        while i < self.runs.len()
            decreases self.runs@.len() - i,
        {
            if let What::Step { after } = &self.runs[i].what {
                arrays = arrays.saturating_add(after.len());
            }
            i += 1;
        }
        let mut left = Vec::new();
        if steps > 0 {
            left.push(Unended::Steps(steps));
        }
        if reads > 0 {
            left.push(Unended::Reads(reads));
        }
        if self.copies.len() > 0 {
            left.push(Unended::Copies(self.copies.len()));
        }
        if arrays > 0 {
            left.push(Unended::Arrays(arrays));
        }
        let programs = self.programs.len();
        if programs > 0 {
            left.push(Unended::Programs(programs));
        }
        left
    }
}

/// The last place that may get a value has none, and the others stay as they were.
proof fn lemma_place_taken<A>(slots: Seq<Slot<A>>, vacant: Seq<u32>)
    requires
        vacant_ok(slots, vacant),
        vacant.len() > 0,
    ensures
        vacant_ok(slots, vacant[..vacant.len() - 1]),
        vacant.last() < slots.len(),
        slots[vacant.last() as int].value is None,
        !vacant[..vacant.len() - 1].contains(vacant.last()),
{
    reveal(vacant_ok);
    let less = vacant[..vacant.len() - 1];
    assert(forall|j: int| 0 <= j < less.len() ==> #[trigger] less[j] == vacant[j]);
}

} // verus!
