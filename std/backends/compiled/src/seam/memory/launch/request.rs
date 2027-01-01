//! **What is asked of the arrays' owner**: each chip gives its own array of each argument, in their
//! order, and gets each result where the program says.
use super::super::super::programs::Loaded;
use super::super::super::words;
use super::super::super::stopped::CallStopped;
use super::super::{lost, on_chip, ChipValues, Flat, Laid, RangeContents};
#[cfg(verus_keep_ghost)]
use super::deals::*;
use super::{has_some, Made, Source};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
use crate::own;
use crate::own::{DeviceValue, ResultGoes, StepRequest};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramGivesWire;
use coral_plan_schema::program::ProgramResultWire;
use coral_collections::nested_lists::NestedLists;
use vstd::prelude::*;

verus! {

/// The arrays that a source names, if it names some.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn arrays_from(
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    source: Source,
) -> Option<Seq<(usize, DeviceValue)>> {
    match source {
        Source::Laid(id) => if laid.contains_key(id.0) && laid[id.0] is Array {
            Some(laid[id.0]->Array_0.values@)
        } else {
            None
        },
        Source::Cut(id, at) => if laid.contains_key(id.0) && laid[id.0] is Host && at
            < laid[id.0]->cuts@.len() {
            Some(laid[id.0]->cuts@[at as int].values@)
        } else {
            None
        },
        Source::Zeros(at) => if at < made.len() {
            Some(made[at as int].array.values@)
        } else {
            None
        },
    }
}

/// The arrays of each argument.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn all_arrays(
    laid: Map<u64, Laid>,
    made: Seq<Made>,
    sources: Seq<Source>,
) -> Seq<ArgumentArrays> {
    Seq::new(
        sources.len(),
        |i: int| ArgumentArrays { values: arrays_from(laid, made, sources[i])->0 },
    )
}

/// Each list names a chip once at most, and the chips rise.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn chips_rise(all: Seq<ArgumentArrays>) -> bool {
    forall|i: int, j: int, k: int|
        0 <= i < all.len() && 0 <= j < k < all[i].values.len() ==> (#[trigger] all[i].values[j]).0
            < (#[trigger] all[i].values[k]).0
}

/// The list with the array that a chip has, if it has one.
spec fn with_own(had: Seq<DeviceValue>, own: Option<DeviceValue>) -> Seq<DeviceValue> {
    match own {
        Some(value) => had.push(value),
        None => had,
    }
}

/// Where chip `chip` gets its part of the first `n` results: in place of its array of the argument,
/// or in a new one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn goes_on(
    gives: Seq<ProgramGivesWire>,
    all: Seq<ArgumentArrays>,
    chips: int,
    chip: int,
    n: int,
) -> Seq<ResultGoes>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        let before = goes_on(gives, all, chips, chip, n - 1);
        if chips_of(gives[n - 1].array.place, chips).contains(chip) {
            before.push(
                match gives[n - 1].into {
                    ProgramResultWire::InPlace(argument) => ResultGoes::Into(
                        array_on(all[argument as int].values, chip)->0,
                    ),
                    ProgramResultWire::Fresh(_) => ResultGoes::New,
                },
            )
        } else {
            before
        }
    }
}

/// In a list that rises by the chips any array of a chip is the first.
proof fn lemma_first_is_own(
    values: Seq<(usize, DeviceValue)>,
    chip: usize,
    own: Option<DeviceValue>,
)
    requires
        forall|j: int, k: int|
            0 <= j < k < values.len() ==> (#[trigger] values[j]).0 < (#[trigger] values[k]).0,
        own matches Some(x) ==> exists|k: int|
            0 <= k < values.len() && #[trigger] values[k] == (chip, x),
        own is None ==> !super::super::view::has_chip(values, chip as int),
    ensures
        own == array_on(values, chip as int),
{
    match own {
        Some(x) => {
            let k = choose|k: int| 0 <= k < values.len() && #[trigger] values[k] == (chip, x);
            lemma_array_on(values, k);
        },
        None => {
            reveal(super::super::view::has_chip);
            lemma_no_array_on(values, chip as int);
        },
    }
}

/// The array of a list that rises by the chips.
fn array_of(values: &ChipValues, chip: usize) -> (r: Option<DeviceValue>)
    requires
        forall|j: int, k: int|
            0 <= j < k < values@.len() ==> (#[trigger] values@[j]).0 < (#[trigger] values@[k]).0,
    ensures
        r == array_on(values@, chip as int),
{
    let own = on_chip(values, chip);
    proof {
        lemma_first_is_own(values@, chip, own);
    }
    own
}

impl RangeContents {
    /// The arrays of an argument.
    fn values<'a>(&'a self, source: Source, made: &'a [Made]) -> (r: Result<
        &'a ChipValues,
        CallStopped,
    >)
        ensures
            r matches Ok(values) ==> arrays_from(self.laid@, made@, source) == Some(values@),
            r matches Err(why) ==> why.lost_it(),
    {
        match source {
            Source::Laid(id) => {
                if let Some(Laid::Array(array)) = self.laid.get(&id.0) {
                    return Ok(&array.values);
                }
            },
            Source::Cut(id, at) => {
                if let Some(Laid::Host { cuts, .. }) = self.laid.get(&id.0) {
                    if at < cuts.len() {
                        return Ok(&cuts[at].values);
                    }
                }
            },
            Source::Zeros(at) => {
                if at < made.len() {
                    return Ok(&made[at].array.values);
                }
            },
        }
        Err(CallStopped::lost(words::LOST_ARRAY))
    }

    /// What each chip takes and gives: its own arrays of `takes` and `gives`, in that order.
    pub(super) fn request(
        &self,
        chips: usize,
        (program, notes): (&Loaded, Option<usize>),
        sources: &[Source],
        made: &[Made],
    ) -> (r: Result<StepRequest, CallStopped>)
        requires
            ported(program.wire),
            forall|i: int|
                0 <= i < sources@.len() ==> arrays_from(
                    self.laid@,
                    made@,
                    #[trigger] sources@[i],
                ) is Some,
            program.wire.mesh == chips,
            chips_rise(all_arrays(self.laid@, made@, sources@)),
        ensures
            r matches Ok(asked) ==> asked.program == program.id && asked.chips@.len() == chips
                && forall|c: int|
                0 <= c < chips ==> (#[trigger] asked.chips@[c]).takes@ == picked(
                    all_arrays(self.laid@, made@, sources@),
                    c,
                    sources@.len() as int,
                ) && asked.chips@[c].gives@ == goes_on(
                    program.wire.gives@,
                    all_arrays(self.laid@, made@, sources@),
                    chips as int,
                    c,
                    program.wire.gives@.len() as int,
                ),
            r matches Err(why) ==> why.lost_it(),
    {
        let ghost all_of = all_arrays(self.laid@, made@, sources@);
        let mut dealt = self.takes_of(chips, (program.flats.as_slice(), notes), sources, made)?;
        let mut all: Vec<own::ChipValues> = Vec::with_capacity(chips);
        let mut chip: usize = 0;
        while chip < chips
            invariant
                chip <= chips,
                all@.len() == chip,
                ported(program.wire),
                program.wire.mesh == chips,
                all_of == all_arrays(self.laid@, made@, sources@),
                chips_rise(all_of),
                dealt@.len() == chips,
                forall|c: int|
                    chip <= c < chips ==> #[trigger] dealt@[c] == picked(
                        all_of,
                        c,
                        sources@.len() as int,
                    ),
                forall|c: int|
                    0 <= c < chip ==> (#[trigger] all@[c]).takes@ == picked(
                        all_of,
                        c,
                        sources@.len() as int,
                    ) && all@[c].gives@ == goes_on(
                        program.wire.gives@,
                        all_of,
                        chips as int,
                        c,
                        program.wire.gives@.len() as int,
                    ),
            decreases chips - chip,
        {
            let takes = lost(dealt.swap_list(chip, Vec::new()))?;
            let gives = self.gives_of(chip, program, sources, made)?;
            all.push(own::ChipValues { takes, gives });
            chip += 1;
        }
        Ok(StepRequest { program: program.id, chips: all })
    }

    /// The arrays that each chip takes, in the order of the arguments. **Each argument is looked up
    /// once**, or not at all where the launch before noted its array, and each of its arrays goes
    /// to its chip's list.
    fn takes_of(
        &self,
        chips: usize,
        (flats, notes): (&[Option<Flat>], Option<usize>),
        sources: &[Source],
        made: &[Made],
    ) -> (r: Result<NestedLists<DeviceValue>, CallStopped>)
        requires
            forall|i: int|
                0 <= i < sources@.len() ==> arrays_from(
                    self.laid@,
                    made@,
                    #[trigger] sources@[i],
                ) is Some,
            chips_rise(all_arrays(self.laid@, made@, sources@)),
        ensures
            r matches Ok(dealt) ==> dealt@.len() == chips && forall|c: int|
                0 <= c < chips ==> #[trigger] dealt@[c] == picked(
                    all_arrays(self.laid@, made@, sources@),
                    c,
                    sources@.len() as int,
                ),
            r matches Err(why) ==> why.lost_it(),
    {
        let ghost all = all_arrays(self.laid@, made@, sources@);
        let mut dealt: NestedLists<DeviceValue> = NestedLists::with_lists(chips);
        let mut i: usize = 0;
        while i < sources.len()
            invariant
                i <= sources@.len(),
                all == all_arrays(self.laid@, made@, sources@),
                chips_rise(all),
                dealt@.len() == chips,
                forall|c: int| 0 <= c < chips ==> #[trigger] dealt@[c] == picked(all, c, i as int),
                forall|i: int|
                    0 <= i < sources@.len() ==> arrays_from(
                        self.laid@,
                        made@,
                        #[trigger] sources@[i],
                    ) is Some,
            decreases sources@.len() - i,
        {
            if let Some((chip, value)) = self.noted_at(notes, i, flats, sources[i]) {
                let ghost before = dealt@;
                let ghost one = seq![(chip, value)];
                assert(arrays_from(self.laid@, made@, sources@[i as int]) == Some(one));
                assert(all[i as int].values == one);
                if chip < chips && dealt.push(chip, value).is_err() {
                    return Err(CallStopped::lost(words::LOST_ARRAY));
                }
                proof {
                    assert(one.take(0) =~= Seq::empty());
                    assert(one.take(1) =~= one);
                    assert forall|c: int| 0 <= c < chips implies #[trigger] dealt@[c] == with_own(
                        picked(all, c, i as int),
                        array_on(one, c),
                    ) by {
                        let _ = before[c];
                        lemma_array_on_next(one, 0, c);
                    }
                }
                i += 1;
                continue;
            }
            let values = self.values(sources[i], made)?;
            assert(all[i as int].values == values@);
            assert(values@.take(0) =~= Seq::empty());
            let mut k: usize = 0;
            while k < values.len()
                invariant
                    k <= values@.len(),
                    i < all.len(),
                    all[i as int].values == values@,
                    chips_rise(all),
                    dealt@.len() == chips,
                    forall|c: int|
                        0 <= c < chips ==> #[trigger] dealt@[c] == with_own(
                            picked(all, c, i as int),
                            array_on(values@.take(k as int), c),
                        ),
                decreases values@.len() - k,
            {
                let (chip, value) = values[k];
                let ghost before = dealt@;
                if chip < chips && dealt.push(chip, value).is_err() {
                    return Err(CallStopped::lost(words::LOST_ARRAY));
                }
                proof {
                    let had = values@.take(k as int);
                    assert(array_on(had, chip as int) is None) by {
                        assert forall|j: int| 0 <= j < had.len() implies (#[trigger] had[j]).0
                            != chip by {
                            reveal(chips_rise);
                            assert(all[i as int].values[j].0 < all[i as int].values[k as int].0);
                        }
                        lemma_no_array_on(had, chip as int);
                    }
                    assert forall|c: int| 0 <= c < chips implies #[trigger] dealt@[c] == with_own(
                        picked(all, c, i as int),
                        array_on(values@.take(k + 1), c),
                    ) by {
                        let _ = before[c];
                        lemma_array_on_next(values@, k as int, c);
                    }
                }
                k += 1;
            }
            assert(values@.take(values@.len() as int) =~= values@);
            i += 1;
        }
        Ok(dealt)
    }

    /// The one array of a source, by what was noted of its number.
    fn noted_at(
        &self,
        notes: Option<usize>,
        i: usize,
        flats: &[Option<Flat>],
        source: Source,
    ) -> (r: Option<(usize, DeviceValue)>)
        ensures
            r matches Some(x) ==> source is Laid && (self.laid@.contains_key(source->Laid_0.0) ==> (
            self.laid@[source->Laid_0.0] matches Laid::Array(a) && a.values@ == seq![x])),
    {
        let Source::Laid(id) = source else {
            return None;
        };
        if i >= flats.len() {
            return None;
        }
        let Some(flat) = &flats[i] else {
            return None;
        };
        let value = self.laid.noted(notes, i, id, flat)?;
        Some((flat.chip(), value))
    }

    /// Where chip `chip` gets its part of each result.
    fn gives_of(&self, chip: usize, program: &Loaded, sources: &[Source], made: &[Made]) -> (r:
        Result<Vec<ResultGoes>, CallStopped>)
        requires
            ported(program.wire),
            chip < program.wire.mesh,
            chips_rise(all_arrays(self.laid@, made@, sources@)),
        ensures
            r matches Ok(gives) ==> gives@ == goes_on(
                program.wire.gives@,
                all_arrays(self.laid@, made@, sources@),
                program.wire.mesh as int,
                chip as int,
                program.wire.gives@.len() as int,
            ),
            r matches Err(why) ==> why.lost_it(),
    {
        let ghost all = all_arrays(self.laid@, made@, sources@);
        let mut gives: Vec<ResultGoes> = Vec::new();
        let mut i: usize = 0;
        while i < program.wire.gives.len()
            invariant
                i <= program.wire.gives@.len(),
                ported(program.wire),
                chip < program.wire.mesh,
                all == all_arrays(self.laid@, made@, sources@),
                chips_rise(all),
                gives@ == goes_on(
                    program.wire.gives@,
                    all,
                    program.wire.mesh as int,
                    chip as int,
                    i as int,
                ),
            decreases program.wire.gives@.len() - i,
        {
            let of = &program.wire.gives[i];
            proof {
                reveal(ported);
                assert(on_one_chip(
                    program.wire.gives@[i as int].array.place,
                    program.wire.mesh as int,
                ));
            }
            if has_some(&of.array, chip) {
                gives.push(
                    match of.into {
                        ProgramResultWire::InPlace(argument) => {
                            let place = argument as usize;
                            if place >= sources.len() {
                                return Err(CallStopped::lost(words::LOST_ARRAY));
                            }
                            let values = self.values(sources[place], made)?;
                            proof {
                                assert(all[place as int].values == values@);
                                reveal(chips_rise);
                            }
                            ResultGoes::Into(lost(array_of(values, chip))?)
                        },
                        ProgramResultWire::Fresh(_) => ResultGoes::New,
                    },
                );
            }
            i += 1;
        }
        Ok(gives)
    }
}

} // verus!
