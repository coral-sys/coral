//! **What lies at the numbers of the map** ([`LaidTable`]), and what was noted of them.
//!
//! A launch takes thousands of arrays, nearly all of them the same ones as the launch before it.
//! The map says which number has all bytes of an argument's range. What lies at that number is
//! looked up once, and noted with its kind ([`Flat`]) for the launches to come.
//!
//! **A note is true for as long as its number is in the table** ([`note_says`]), and nobody has to
//! strike it out: no number is given twice, and an array is never changed under its number. What is
//! laid anew over a range has a new number. A note says nothing of a program or of an argument: one
//! that stands at a wrong place is not used, or it is right.
use super::super::super::own::{DeviceValue, LoadedProgram};
use super::launch::Source;
#[cfg(verus_keep_ghost)]
use super::launch::taking::one_array;
use super::{CutArray, Laid, LaidArray};
use coral_backend_compiled_driver::arrays::number_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::kind_of;
use coral_backend_compiled_ranges::LaidId;
use coral_collections::by_number::NumberMap;
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramTakesWire};
use vstd::prelude::*;

verus! {

/// **The kind of one chip's array, in one piece**: its format's number, its chip and its lengths,
/// four at most. Two of them are compared without a look anywhere else.
#[derive(Clone, Copy)]
pub(in crate::seam) struct Flat {
    chip: u32,
    element: u8,
    many: u8,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
}

/// Length `i`, or 0 where there are not so many.
#[allow(clippy::ptr_arg, reason = "a program's data hold a Vec, and its view is what the statements read")]
fn length_at(shape: &Vec<u64>, i: usize) -> (n: u64)
    ensures
        i < shape@.len() ==> n == shape@[i as int],
{
    if i < shape.len() {
        shape[i]
    } else {
        0
    }
}

impl Flat {
    /// The lengths.
    spec fn dims(self) -> Seq<u64> {
        seq![self.a, self.b, self.c, self.d].take(self.many as int)
    }

    /// It is the kind and the place of `wire`.
    pub(in crate::seam) closed spec fn is_of(self, wire: ProgramArrayWire) -> bool {
        &&& wire.place == ProgramPlaceWire::OnChip(self.chip)
        &&& self.element == format_of(wire.element).0
        &&& self.many <= 4 && wire.shape@ == self.dims()
    }

    /// Two arrays of one flat kind are one array to a program.
    proof fn lemma_one(self, a: ProgramArrayWire, b: ProgramArrayWire)
        requires
            self.is_of(a) && self.is_of(b),
        ensures
            one_array(a, b),
    {
        assert(kind_of(a).dims =~= kind_of(b).dims);
    }

    /// The flat kind of an array that lies on one chip and has four lengths at most.
    pub(in crate::seam) fn of(wire: &ProgramArrayWire) -> (r: Option<Flat>)
        ensures
            r matches Some(flat) ==> flat.is_of(*wire),
    {
        let ProgramPlaceWire::OnChip(chip) = wire.place else {
            return None;
        };
        let long = wire.shape.len();
        if long > 4 {
            return None;
        }
        let r = Flat {
            chip,
            element: number_of(wire.element),
            many: long as u8,
            a: length_at(&wire.shape, 0),
            b: length_at(&wire.shape, 1),
            c: length_at(&wire.shape, 2),
            d: length_at(&wire.shape, 3),
        };
        assert(wire.shape@ =~= r.dims());
        Some(r)
    }

    fn same(&self, other: &Flat) -> (r: bool)
        ensures
            r == (*self == *other),
    {
        self.chip == other.chip && self.element == other.element && self.many == other.many
            && self.a == other.a && self.b == other.b && self.c == other.c && self.d == other.d
    }
}

/// The flat kinds are those of the arguments that the program only reads. `None`: it takes the
/// argument for good, or the kind has no flat form, and nothing is noted of it.
pub(in crate::seam) closed spec fn flats_right(
    flats: Seq<Option<Flat>>,
    takes: Seq<ProgramTakesWire>,
) -> bool {
    &&& flats.len() == takes.len()
    &&& forall|i: int|
        0 <= i < flats.len() ==> (#[trigger] flats[i] matches Some(flat) ==> flat.is_of(
            takes[i].array,
        ) && !takes[i].donated)
}

/// What `flats_right` says of one argument.
pub(in crate::seam) proof fn lemma_flat(
    flats: Seq<Option<Flat>>,
    takes: Seq<ProgramTakesWire>,
    i: int,
)
    requires
        flats_right(flats, takes),
    ensures
        flats.len() == takes.len(),
        0 <= i < flats.len() ==> (flats[i] matches Some(flat) ==> flat.is_of(takes[i].array)
            && !takes[i].donated),
{
}

/// The flat kinds of a program's arguments.
#[allow(clippy::ptr_arg, reason = "a program's data hold a Vec, and its view is what the statements read")]
pub(in crate::seam) fn flats_of(takes: &Vec<ProgramTakesWire>) -> (r: Vec<Option<Flat>>)
    ensures
        flats_right(r@, takes@),
{
    let mut r: Vec<Option<Flat>> = Vec::with_capacity(takes.len());
    while r.len() < takes.len()
        invariant
            r@.len() <= takes@.len(),
            forall|i: int|
                0 <= i < r@.len() ==> (#[trigger] r@[i] matches Some(flat) ==> flat.is_of(
                    takes@[i].array,
                ) && !takes@[i].donated),
        decreases takes@.len() - r@.len(),
    {
        let one = &takes[r.len()];
        r.push(
            if one.donated {
                None
            } else {
                Flat::of(&one.array)
            },
        );
    }
    r
}

/// **What was seen at a number**: one chip's array of this kind.
#[derive(Clone, Copy)]
struct Note {
    id: u64,
    value: DeviceValue,
    flat: Flat,
}

/// The note says this array.
spec fn note_says(n: Note, a: LaidArray) -> bool {
    n.flat.is_of(a.wire) && a.values@ == seq![(n.flat.chip as usize, n.value)]
}

/// The notes that a program's launches made, by the places of its arguments. Nothing rests on whose
/// they are.
struct NotesOf {
    program: LoadedProgram,
    of: Vec<Option<Note>>,
}

/// Each note is of a number that an array was laid at, and says that array.
spec fn notes_right(notes: Seq<NotesOf>, arrays: Map<u64, LaidArray>) -> bool {
    forall|k: int, i: int|
        0 <= k < notes.len() && 0 <= i < notes[k].of@.len() ==> (
        #[trigger] notes[k].of@[i] matches Some(n) ==> arrays.contains_key(n.id) && note_says(
            n,
            arrays[n.id],
        ))
}

/// The table has the arrays of `arrays` at their numbers and at no other, and no number above
/// `last`.
spec fn table_right(laid: Map<u64, Laid>, last: u64, arrays: Map<u64, LaidArray>) -> bool {
    &&& forall|n: u64| #[trigger] arrays.contains_key(n) ==> n <= last
    &&& forall|n: u64| #[trigger]
        laid.contains_key(n) ==> n <= last && match laid[n] {
            Laid::Array(a) => arrays.contains_key(n) && arrays[n] == a,
            Laid::Host { .. } => !arrays.contains_key(n),
        }
}

/// **What lies at each number of the map**, with the notes of the launches.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
pub(super) struct LaidTable {
    laid: NumberMap<Laid>,
    /// The highest number that anything was laid at.
    last: u64,
    /// The notes, a list for each program whose launches made some.
    notes: Vec<NotesOf>,
    /// Every array that was ever laid, by its number, for proofs.
    arrays: Ghost<Map<u64, LaidArray>>,
}

impl View for LaidTable {
    type V = Map<u64, Laid>;

    closed spec fn view(&self) -> Map<u64, Laid> {
        self.laid@
    }
}

impl LaidTable {
    #[verifier::type_invariant]
    closed spec fn wf(&self) -> bool {
        table_right(self.laid@, self.last, self.arrays@) && notes_right(self.notes@, self.arrays@)
    }

    /// A copy of the host's was at this number, and nothing else ever.
    pub(super) closed spec fn had_copy(&self, n: u64) -> bool {
        n <= self.last && !self.arrays@.contains_key(n)
    }

    pub(super) fn new() -> (r: Self)
        ensures
            r@ == Map::<u64, Laid>::empty(),
    {
        LaidTable {
            laid: NumberMap::new(),
            last: 0,
            notes: Vec::new(),
            arrays: Ghost(Map::empty()),
        }
    }

    /// What lies at a number, if it has something.
    pub(super) fn get(&self, n: &u64) -> (r: Option<&Laid>)
        ensures
            match r {
                Some(it) => self@.contains_key(*n) && *it == self@[*n],
                None => !self@.contains_key(*n),
            },
    {
        self.laid.get(n)
    }

    /// Takes out what lies at a number.
    pub(super) fn remove(&mut self, n: &u64) -> (r: Option<Laid>)
        ensures
            match r {
                Some(it) => old(self)@.contains_key(*n) && it == old(self)@[*n] && final(self)@
                    == old(self)@.remove(*n) && (it is Host ==> final(self).had_copy(*n)),
                None => !old(self)@.contains_key(*n) && final(self)@ == old(self)@,
            },
    {
        let mut had = LaidTable::new();
        core::mem::swap(self, &mut had);
        proof {
            use_type_invariant(&had);
        }
        let LaidTable { laid, last, notes, arrays } = had;
        let mut laid = laid;
        let r = laid.remove(n);
        *self = LaidTable { laid, last, notes, arrays };
        r
    }

    /// Lays something at a NEW number: one above every number before it. Else nothing changes, and
    /// it says no.
    pub(super) fn add(&mut self, n: u64, it: Laid) -> (r: bool)
        ensures
            r ==> !old(self)@.contains_key(n) && final(self)@ == old(self)@.insert(n, it),
            !r ==> final(self)@ == old(self)@,
    {
        proof {
            use_type_invariant(&*self);
        }
        if n <= self.last {
            return false;
        }
        let ghost was = self.arrays@;
        let ghost now = if it is Array {
            was.insert(n, it->Array_0)
        } else {
            was
        };
        let mut had = LaidTable::new();
        core::mem::swap(self, &mut had);
        proof {
            use_type_invariant(&had);
        }
        let LaidTable { laid, last: _, notes, arrays: _ } = had;
        let mut laid = laid;
        laid.insert(n, it);
        assert(notes_right(notes@, now)) by {
            assert forall|k: int, i: int|
                0 <= k < notes@.len() && 0 <= i < notes@[k].of@.len() implies (
            #[trigger] notes@[k].of@[i] matches Some(x) ==> now.contains_key(x.id) && note_says(
                x,
                now[x.id],
            )) by {
                if let Some(x) = notes@[k].of@[i] {
                    assert(was.contains_key(x.id));
                }
            }
        }
        *self = LaidTable { laid, last: n, notes, arrays: Ghost(now) };
        true
    }

    /// Lays a copy of the host's at the number where it was.
    pub(super) fn put_copy(&mut self, n: u64, bytes: Vec<u8>, cuts: Vec<CutArray>)
        requires
            old(self).had_copy(n),
        ensures
            final(self)@ == old(self)@.insert(n, Laid::Host { bytes, cuts }),
    {
        let mut had = LaidTable::new();
        core::mem::swap(self, &mut had);
        proof {
            use_type_invariant(&had);
        }
        let LaidTable { laid, last, notes, arrays } = had;
        let mut laid = laid;
        laid.insert(n, Laid::Host { bytes, cuts });
        *self = LaidTable { laid, last, notes, arrays };
    }

    /// Where the notes of a program are.
    pub(super) fn notes_of(&self, program: LoadedProgram) -> (r: Option<usize>) {
        let mut k: usize = 0;
        while k < self.notes.len()
            decreases self.notes@.len() - k,
        {
            if self.notes[k].program.same(program) {
                return Some(k);
            }
            k += 1;
        }
        None
    }

    /// **The array at number `id`, by what was noted**, if it is noted at place `i` of the notes
    /// `k` and its kind is `flat`: what lies at that number, as long as something does.
    pub(super) fn noted(&self, k: Option<usize>, i: usize, id: LaidId, flat: &Flat) -> (r: Option<
        DeviceValue,
    >)
        ensures
            r matches Some(value) ==> self@.contains_key(id.0) ==> (self@[id.0] matches Laid::Array(
                a,
            ) && flat.is_of(a.wire) && a.values@ == seq![(flat.on(), value)]),
    {
        proof {
            use_type_invariant(self);
        }
        let k = k?;
        if k >= self.notes.len() || i >= self.notes[k].of.len() {
            return None;
        }
        let Some(n) = self.notes[k].of[i] else {
            return None;
        };
        if n.id == id.0 && n.flat.same(flat) {
            Some(n.value)
        } else {
            None
        }
    }

    /// Notes what lies at the number that argument `i` came from.
    fn see(&mut self, k: usize, i: usize, id: LaidId, flat: &Flat)
        ensures
            final(self)@ == old(self)@,
    {
        proof {
            use_type_invariant(&*self);
        }
        let Some(Laid::Array(a)) = self.laid.get(&id.0) else {
            return;
        };
        let Some(own) = Flat::of(&a.wire) else {
            return;
        };
        if !own.same(flat) || a.values.len() != 1 || a.values[0].0 != flat.chip as usize {
            return;
        }
        let value = a.values[0].1;
        let n = Note { id: id.0, value, flat: *flat };
        proof {
            let a = self.arrays@[id.0];
            assert(a.values@ =~= seq![(flat.chip as usize, value)]);
            assert(note_says(n, a));
        }
        if k >= self.notes.len() || i >= self.notes[k].of.len() {
            return;
        }
        let mut had = LaidTable::new();
        core::mem::swap(self, &mut had);
        let LaidTable { laid, last, notes, arrays } = had;
        let ghost before = notes@;
        let mut notes = notes;
        let mut own: Vec<Option<Note>> = Vec::new();
        core::mem::swap(&mut notes[k].of, &mut own);
        let ghost had_own = own@;
        own.set(i, Some(n));
        core::mem::swap(&mut notes[k].of, &mut own);
        proof {
            assert forall|x: int, y: int|
                0 <= x < notes@.len() && 0 <= y < notes@[x].of@.len() implies (
            #[trigger] notes@[x].of@[y] matches Some(m) ==> arrays@.contains_key(m.id) && note_says(
                m,
                arrays@[m.id],
            )) by {
                if x == k {
                    let _ = before[x].of@[y];
                    assert(y != i ==> notes@[x].of@[y] == had_own[y]);
                } else {
                    assert(notes@[x] == before[x]);
                }
            }
        }
        *self = LaidTable { laid, last, notes, arrays };
    }

    /// Notes the arrays that a launch only read, so that the next one need not look them up. What
    /// is noted already stays.
    pub(super) fn note(
        &mut self,
        program: LoadedProgram,
        flats: &[Option<Flat>],
        sources: &[Source],
    )
        ensures
            final(self)@ == old(self)@,
    {
        proof {
            use_type_invariant(&*self);
        }
        let k = match self.notes_of(program) {
            Some(k) => k,
            None => {
                let mut of: Vec<Option<Note>> = Vec::with_capacity(flats.len());
                while of.len() < flats.len()
                    invariant
                        of@.len() <= flats@.len(),
                        forall|i: int| 0 <= i < of@.len() ==> #[trigger] of@[i] is None,
                    decreases flats@.len() - of@.len(),
                {
                    of.push(None);
                }
                let mut had = LaidTable::new();
                core::mem::swap(self, &mut had);
                let LaidTable { laid, last, notes, arrays } = had;
                let mut notes = notes;
                let k = notes.len();
                notes.push(NotesOf { program, of });
                *self = LaidTable { laid, last, notes, arrays };
                k
            },
        };
        let mut i: usize = 0;
        while i < flats.len() && i < sources.len()
            invariant
                self@ == old(self)@,
            decreases flats@.len() - i,
        {
            if let (Some(flat), Source::Laid(id)) = (&flats[i], sources[i]) {
                if self.noted(Some(k), i, id, flat).is_none() {
                    self.see(k, i, id, flat);
                }
            }
            i += 1;
        }
    }
}

impl Flat {
    /// The chip that the array lies on.
    pub(in crate::seam) closed spec fn on(self) -> usize {
        self.chip as usize
    }

    /// `on`, computed.
    pub(in crate::seam) fn chip(&self) -> (r: usize)
        ensures
            r == self.on(),
    {
        self.chip as usize
    }

    /// What was found by a note is one array to a program that asks for this kind.
    pub(super) proof fn lemma_same_kind(self, a: ProgramArrayWire, b: ProgramArrayWire)
        requires
            self.is_of(a) && self.is_of(b),
        ensures
            one_array(a, b),
    {
        self.lemma_one(a, b);
    }
}

} // verus!
#[cfg(test)]
impl super::RangeContents {
    /// How many arrays are noted.
    pub(in crate::seam) fn notes(&self) -> usize {
        self.laid.notes.iter().flat_map(|n| &n.of).flatten().count()
    }
}
