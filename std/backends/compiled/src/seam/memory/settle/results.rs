//! **What the step did to the values that a launch names, for proofs** ([`Settling`]): each result
//! is in the array that the request says, holds the bytes that the launch's note has of it
//! (`lemma_result`), and every value that is no array of an argument taken for good is as it was
//! (`lemma_others`).
#[cfg(verus_keep_ghost)]
use super::super::super::programs::*;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::deals::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::kept::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::ranges::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::request::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::send::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::spans::*;
#[cfg(verus_keep_ghost)]
use super::super::launch::taking::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
#[cfg(verus_keep_ghost)]
use super::sent::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::{DeviceValue, ResultGoes};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::{of_kinds, SignatureView};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use super::super::super::programs::Loaded;
use super::super::launch::{Launched, Made};
use super::super::RangeContents;
use super::sent::StepWas;
use crate::own::view::OwnerView;
use coral_backend_compiled_model::calls::RanLists;
use vstd::prelude::*;

verus! {

/// **What is being settled**: the memory from which the step was sent, the launch, and the owner
/// that the step left.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
pub(super) ghost struct Settling {
    /// The memory.
    pub c: RangeContents,
    /// The program.
    pub program: Loaded,
    /// The launch.
    pub launch: Launched,
    /// The zeros that it made.
    pub made: Seq<Made>,
    /// The step as it was sent.
    pub was: StepWas,
    /// The owner after it.
    pub after: OwnerView,
    /// What an end of a program lets anyone say.
    pub file_did: spec_fn(Seq<u8>, RanLists) -> bool,
}

/// The step that the settling is told of, by its one witness.
pub(super) proof fn lemma_settling(
    c: RangeContents,
    program: Loaded,
    launch: Launched,
    made: Seq<Made>,
    after: OwnerView,
    fresh: Seq<DeviceValue>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> (w: Settling)
    requires
        after.chips > 0,
        made.len() <= usize::MAX,
        exists|was: StepWas| #[trigger]
            was_sent(c, program, launch, made, was, after, file_did) && fresh == was.sent.made@,
    ensures
        w.right(),
        w.c == c && w.program == program && w.launch == launch && w.made == made,
        w.after == after && w.fresh() == fresh,
{
    let was = choose|was: StepWas| #[trigger]
        was_sent(c, program, launch, made, was, after, file_did) && fresh == was.sent.made@;
    Settling { c, program, launch, made, was, after, file_did }
}

/// The last of the numbers below `n` of which `p` holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn last_of(p: spec_fn(int) -> bool, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        None
    } else if p(n - 1) {
        Some(n - 1)
    } else {
        last_of(p, n - 1)
    }
}

/// It is one of them, and without one there is none.
pub(super) proof fn lemma_last_of(p: spec_fn(int) -> bool, n: int)
    ensures
        last_of(p, n) matches Some(g) ==> 0 <= g < n && p(g),
        last_of(p, n) is None ==> forall|g: int| 0 <= g < n ==> !#[trigger] p(g),
    decreases n,
{
    if n > 0 {
        lemma_last_of(p, n - 1);
    }
}

/// Port `g` has a value on chip `ch`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn has_port(ports: Seq<ProgramPort>, ch: int, g: int) -> bool {
    0 <= g < ports.len() && ports[g].chips.contains(ch)
}

/// Each place of a chip's list is that of a port that the chip has.
pub(super) proof fn lemma_port_at(ports: Seq<ProgramPort>, ch: int, n: int, j: int) -> (g: int)
    requires
        0 <= n <= ports.len(),
        0 <= j < place_on(ports, ch, n),
    ensures
        0 <= g < n,
        has_port(ports, ch, g),
        place_on(ports, ch, g) == j,
    decreases n,
{
    if ports[n - 1].chips.contains(ch) && j == place_on(ports, ch, n - 1) {
        n - 1
    } else {
        lemma_port_at(ports, ch, n - 1, j)
    }
}

/// What the request asks for result `g` of chip `ch`: the array that it has of the argument in
/// whose place the result comes back, or a new one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn goes_back(
    wire: ProgramWire,
    all: Seq<ArgumentArrays>,
    ch: int,
    g: int,
) -> ResultGoes {
    match wire.gives@[g].into {
        ProgramResultWire::InPlace(i) => ResultGoes::Into(array_on(all[i as int].values, ch)->0),
        ProgramResultWire::Fresh(_) => ResultGoes::New,
    }
}

/// **The request's list of a chip has each result at its place.**
pub(super) proof fn lemma_goes_on(
    wire: ProgramWire,
    file: Seq<u8>,
    all: Seq<ArgumentArrays>,
    ch: int,
    n: int,
)
    requires
        0 <= n <= wire.gives@.len(),
    ensures
        ({
            let (ports, list) = (
                data_of(wire, file).gives,
                goes_on(wire.gives@, all, wire.mesh as int, ch, n),
            );
            &&& list.len() == place_on(ports, ch, n)
            &&& forall|g: int|
                0 <= g < n && #[trigger] has_port(ports, ch, g) ==> 0 <= place_on(ports, ch, g)
                    < list.len() && list[place_on(ports, ch, g)] == goes_back(wire, all, ch, g)
        }),
    decreases n,
{
    if n > 0 {
        let ports = data_of(wire, file).gives;
        lemma_goes_on(wire, file, all, ch, n - 1);
        assert(ports[n - 1].chips == chips_of(wire.gives@[n - 1].array.place, wire.mesh as int));
        assert forall|g: int| 0 <= g < n && #[trigger] has_port(ports, ch, g) implies 0 <= place_on(
            ports,
            ch,
            g,
        ) < goes_on(wire.gives@, all, wire.mesh as int, ch, n).len() && goes_on(
            wire.gives@,
            all,
            wire.mesh as int,
            ch,
            n,
        )[place_on(ports, ch, g)] == goes_back(wire, all, ch, g) by {
            lemma_places_rise(ports, ch, g, n - 1);
        }
    }
}

/// Values hold other bytes for the owner once each has them, and all else of them is as it was.
pub(super) proof fn lemma_hold_new(
    o: OwnerView,
    o2: OwnerView,
    w: ProgramArrayWire,
    values: Seq<(usize, DeviceValue)>,
    had: Seq<u8>,
    new: Seq<u8>,
)
    requires
        values_hold(o, w, values, had),
        o2.chips == o.chips,
        gets(o, o2, values, new),
    ensures
        values_hold(o2, w, values, new),
{
    reveal(values_hold);
    reveal(gets);
}

/// Each value of the list has the bytes `new` for `o2`, and is what it was else.
#[verifier::opaque]
pub(super) open spec fn gets(
    o: OwnerView,
    o2: OwnerView,
    values: Seq<(usize, DeviceValue)>,
    new: Seq<u8>,
) -> bool {
    forall|k: int|
        0 <= k < values.len() ==> o2.values.contains_key((#[trigger] values[k]).1)
            && o2.values[values[k].1] == (ValueView { bytes: Some(new), ..o.values[values[k].1] })
}

/// What source `i` of a launch that was prepared has.
proof fn lemma_found_at(p: Prepared, o: OwnerView, wire: ProgramWire, n: int, i: int)
    requires
        p.found(o, wire, n),
        0 <= i < n,
    ensures
        source_right(
            o,
            p.c.laid@,
            p.made,
            wire.takes@[i].array,
            wanted(p.m, p.dev, p.arguments[i]),
            p.sources[i],
        ),
{
    reveal(Prepared::found);
    let _ = p.arguments[i];
}

/// The lists of one chip.
proof fn lemma_on_chip(
    p: ProgramData,
    takes: Seq<ProgramTakesWire>,
    kinds: SignatureView,
    donated: Seq<bool>,
    ch: int,
)
    requires
        same_on_chips(p, takes, kinds, donated),
        0 <= ch < p.chips,
    ensures
        kinds_on(p.gives, ch, kinds.outputs),
        donated_on(p.takes, takes, ch, donated),
{
    reveal(same_on_chips);
}

impl Settling {
    /// The step was sent from this memory.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn right(self) -> bool {
        &&& was_sent(
            self.c,
            self.program,
            self.launch,
            self.made,
            self.was,
            self.after,
            self.file_did,
        )
        &&& self.after.chips > 0 && self.made.len() <= usize::MAX
    }

    /// The new values that the step gave.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn fresh(self) -> Seq<DeviceValue> {
        self.was.sent.made@
    }

    /// Its device.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn dev(self) -> DeviceId {
        self.c.told().dev
    }

    /// The program's data.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn p(self) -> ProgramData {
        self.program.data()
    }

    /// The arrays of each argument.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn all(self) -> Seq<ArgumentArrays> {
        all_arrays(self.c.laid@, self.made, self.launch.sources@)
    }

    /// What the step gave, over the ranges of the results.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn gives(self) -> Seq<LaidBytes> {
        gives_of(self.program, self.dev(), self.launch.results@, self.after)
    }

    /// The program as the owner has it.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn loaded(self) -> LoadedView {
        self.was.owner.programs[self.program.id.place()]
    }

    /// The memory, the ranges and the program of the launch.
    pub(super) proof fn lemma_shape(self)
        requires
            self.right(),
        ensures
            self.c.wf(self.was.owner, self.dev()),
            made_apart(self.was.owner, self.c.laid@, self.c.mem(), self.dev(), self.made),
            self.launch.sources@.len() == self.program.wire.takes@.len(),
            self.launch.arguments@.len() == self.program.wire.takes@.len(),
            self.launch.results@.len() == self.program.wire.gives@.len(),
            self.program.wire.mesh == self.after.chips,
            self.after.chips == self.was.owner.chips,
            self.was.request.program == self.program.id,
            self.was.request.chips@.len() == self.after.chips,
            wire_right(self.program.wire),
            one_chip_each(self.p()),
            same_on_chips(
                self.p(),
                self.program.wire.takes@,
                SignatureView { inputs: self.loaded().takes, outputs: self.loaded().gives },
                self.loaded().donated,
            ),
            arguments_right(self.program.wire, self.was.at, self.c.map@, self.launch.arguments@),
            results_right(
                self.program.wire,
                self.was.at,
                self.c.map@,
                self.launch.arguments@,
                self.launch.results@,
            ),
            sources_placed(
                self.program.wire,
                self.c.map@,
                self.made,
                self.launch.arguments@,
                self.launch.sources@,
            ),
            all_end(self.launch.arguments@) && all_end(self.launch.results@),
    {
        reveal(was_sent);
        reveal(sent_from);
        reveal(step_ran);
        reveal(prepared);
        reveal(program_fits);
        reveal(Prepared::asked);
        reveal(arguments_right);
        reveal(results_right);
    }

    /// What the owner says of the step.
    pub(super) proof fn lemma_did(self)
        requires
            self.right(),
        ensures
            step_done(
                self.was.owner,
                self.after,
                self.was.request,
                self.fresh(),
                ran_last(self.after).gives,
            ),
            of_kinds(ran_last(self.after).gives, self.after.chips, self.loaded().gives),
            forall|ch: int|
                0 <= ch < self.after.chips ==> (#[trigger] self.was.request.chips@[ch]).takes@
                    == picked(self.all(), ch, self.launch.sources@.len() as int)
                    && self.was.request.chips@[ch].gives@ == goes_on(
                    self.program.wire.gives@,
                    self.all(),
                    self.after.chips,
                    ch,
                    self.program.wire.gives@.len() as int,
                ),
    {
        reveal(was_sent);
        reveal(sent_from);
        reveal(step_ran);
        reveal(Prepared::asked);
        self.lemma_shape();
    }

    /// The values of argument `i` hold bytes for the owner that was asked, as the program's kind of
    /// array.
    pub(super) proof fn lemma_argument(self, i: int) -> (had: Seq<u8>)
        requires
            self.right(),
            0 <= i < self.program.wire.takes@.len(),
        ensures
            values_hold(
                self.was.owner,
                self.program.wire.takes@[i].array,
                self.all()[i].values,
                had,
            ),
            arrays_from(self.c.laid@, self.made, self.launch.sources@[i]) == Some(
                self.all()[i].values,
            ),
    {
        self.lemma_shape();
        reveal(was_sent);
        reveal(sent_from);
        let p = Prepared {
            c: self.c,
            m: self.c.mem(),
            dev: self.dev(),
            made: self.made,
            arguments: self.launch.arguments@,
            sources: self.launch.sources@,
        };
        let wire = self.program.wire;
        assert(p.found(self.was.owner, wire, p.sources.len() as int));
        lemma_found_at(p, self.was.owner, wire, p.sources.len() as int, i);
        reveal(source_right);
        let want = wanted(p.m, p.dev, p.arguments[i]);
        want.bytes()
    }

    /// Chip `ch` has its array of argument `i`, if the argument lies on it.
    pub(super) proof fn lemma_array_there(self, i: int, ch: int) -> (k: int)
        requires
            self.right(),
            0 <= i < self.program.wire.takes@.len(),
            0 <= ch < self.after.chips,
            chips_of(self.program.wire.takes@[i].array.place, self.after.chips).contains(ch),
        ensures
            0 <= k < self.all()[i].values.len(),
            self.all()[i].values[k].0 == ch,
            array_on(self.all()[i].values, ch) == Some(self.all()[i].values[k].1),
    {
        self.lemma_shape();
        let _ = self.lemma_argument(i);
        let values = self.all()[i].values;
        reveal(values_hold);
        assert(has_chip(values, ch));
        reveal(has_chip);
        let k = choose|k: int| 0 <= k < values.len() && (#[trigger] values[k]).0 == ch;
        lemma_array_on(values, k);
        k
    }

    /// A result has a chip.
    pub(super) proof fn lemma_has_chip(self, g: int) -> (ch: int)
        requires
            self.right(),
            0 <= g < self.program.wire.gives@.len(),
        ensures
            0 <= ch < self.after.chips,
            has_port(self.p().gives, ch, g),
    {
        self.lemma_shape();
        reveal(all_fit);
        reveal(ported);
        let place = self.program.wire.gives@[g].array.place;
        assert(super::super::super::lies::fits_mesh(
            self.program.wire.gives@[g].array,
            self.program.wire.mesh as int,
        ));
        assert(on_one_chip(place, self.program.wire.mesh as int));
        match place {
            ProgramPlaceWire::OnChip(own) => own as int,
            _ => 0,
        }
    }

    /// The request says where result `g` goes on its chip.
    proof fn lemma_asked_at(self, g: int, ch: int)
        requires
            self.right(),
            0 <= ch < self.after.chips,
            has_port(self.p().gives, ch, g),
        ensures
            ({
                let (j, list) = (
                    place_on(self.p().gives, ch, g),
                    self.was.request.chips@[ch].gives@,
                );
                &&& 0 <= j < list.len()
                &&& list[j] == goes_back(self.program.wire, self.all(), ch, g)
            }),
    {
        self.lemma_shape();
        self.lemma_did();
        let _ = self.was.request.chips@[ch];
        lemma_goes_on(
            self.program.wire,
            self.program.file@,
            self.all(),
            ch,
            self.p().gives.len() as int,
        );
    }

    /// What the chip gave of result `g`: of its kind, and the bytes that the launch's note has.
    proof fn lemma_gave_at(self, g: int, ch: int)
        requires
            self.right(),
            0 <= ch < self.after.chips,
            has_port(self.p().gives, ch, g),
        ensures
            self.loaded().gives[place_on(self.p().gives, ch, g)] == kind_of(
                self.program.wire.gives@[g].array,
            ),
            self.gives()[g].bytes == ran_last(self.after).gives[ch].arrays[place_on(
                self.p().gives,
                ch,
                g,
            )].bytes,
            self.gives()[g].bytes.len() == size_of(kind_of(self.program.wire.gives@[g].array)),
    {
        self.lemma_shape();
        self.lemma_did();
        let (p, kinds) = (self.p(), self.loaded().gives);
        let gave = ran_last(self.after).gives;
        let j = place_on(p.gives, ch, g);
        lemma_on_chip(
            p,
            self.program.wire.takes@,
            SignatureView { inputs: self.loaded().takes, outputs: kinds },
            self.loaded().donated,
            ch,
        );
        assert(p.gives[g].chips.contains(ch));
        assert(0 <= j < kinds.len() && kinds[j] == p.gives[g].kind) by {
            reveal(kinds_on);
        }
        assert(gave[ch].arrays.len() == kinds.len() && gave[ch].arrays[j].bytes.len() == size_of(
            kinds[j],
        )) by {
            reveal(of_kinds);
        }
        assert(chip_of(p.gives[g], p.chips) == ch) by {
            lemma_chip_of(p.gives[g], p.chips, ch);
            reveal(one_chip_each);
        }
    }

    /// **Result `g` is where the request says on its chip**, with the bytes that the launch's note
    /// has of it.
    pub(super) proof fn lemma_result(self, g: int, ch: int)
        requires
            self.right(),
            0 <= ch < self.after.chips,
            has_port(self.p().gives, ch, g),
        ensures
            ({
                let j = place_on(self.p().gives, ch, g);
                &&& 0 <= j < self.was.request.chips@[ch].gives@.len()
                &&& self.was.request.chips@[ch].gives@[j] == goes_back(
                    self.program.wire,
                    self.all(),
                    ch,
                    g,
                )
                &&& goes_to(self.was.request, self.fresh(), ch, j) matches Some(x)
                    && self.after.values.contains_key(x) && self.after.values[x] == (ValueView {
                    chip: ch,
                    kind: kind_of(self.program.wire.gives@[g].array),
                    bytes: Some(self.gives()[g].bytes),
                })
            }),
            self.gives()[g].bytes.len() == size_of(kind_of(self.program.wire.gives@[g].array)),
    {
        self.lemma_asked_at(g, ch);
        self.lemma_gave_at(g, ch);
        self.lemma_shape();
        self.lemma_did();
        let j = place_on(self.p().gives, ch, g);
        assert(goes_to(self.was.request, self.fresh(), ch, j) is Some);
        reveal(step_done);
    }

    /// **Result `g` lies over its range, whole.** The range has bytes and ends below the last
    /// address.
    pub(super) proof fn lemma_over(self, g: int)
        requires
            self.right(),
            0 <= g < self.program.wire.gives@.len(),
        ensures
            self.gives().len() == self.program.wire.gives@.len(),
            self.gives()[g].at == on_device(self.dev(), self.launch.results@[g]),
            self.gives()[g].bytes.len() == self.launch.results@[g].len,
            self.launch.results@[g].len == size_of(kind_of(self.program.wire.gives@[g].array)),
            self.launch.results@[g].len > 0,
            self.launch.results@[g].at + self.launch.results@[g].len <= u64::MAX,
    {
        self.lemma_shape();
        let ch = self.lemma_has_chip(g);
        self.lemma_result(g, ch);
        let wire = self.program.wire;
        let _ = wire.gives@[g];
        let _ = self.launch.results@[g];
        reveal(results_right);
        reveal(all_end);
        reveal(all_fit);
        if let Some(i) = argument_of(wire, g) {
            reveal(arguments_right);
            reveal(in_place_right);
            let _ = self.launch.arguments@[i];
        }
    }

    /// The argument in whose place result `g` comes back: the program takes it for good, and the
    /// result has its range.
    pub(super) proof fn lemma_in_place(self, g: int, i: int)
        requires
            self.right(),
            0 <= g < self.program.wire.gives@.len(),
            argument_of(self.program.wire, g) == Some(i),
        ensures
            0 <= i < self.program.wire.takes@.len(),
            self.program.wire.takes@[i].donated,
            self.launch.results@[g] == self.launch.arguments@[i],
            is_placed(self.c.map@, self.made, self.launch.sources@[i], self.launch.arguments@[i]),
            kind_of(self.program.wire.takes@[i].array) == kind_of(
                self.program.wire.gives@[g].array,
            ),
            self.program.wire.takes@[i].array.place == self.program.wire.gives@[g].array.place,
    {
        self.lemma_shape();
        reveal(in_place_right);
        reveal(results_right);
        reveal(sources_placed);
        let _ = self.program.wire.gives@[g];
        let _ = self.launch.results@[g];
        let _ = self.launch.sources@[i];
    }

    /// **The arrays of an argument that came back in place hold the result now.**
    pub(super) proof fn lemma_back(self, g: int, i: int)
        requires
            self.right(),
            0 <= g < self.program.wire.gives@.len(),
            argument_of(self.program.wire, g) == Some(i),
        ensures
            gets(self.was.owner, self.after, self.all()[i].values, self.gives()[g].bytes),
            self.all()[i].values.len() > 0,
    {
        self.lemma_shape();
        self.lemma_in_place(g, i);
        let had = self.lemma_argument(i);
        let (o, values) = (self.was.owner, self.all()[i].values);
        let own = self.lemma_has_chip(g);
        let _ = self.lemma_array_there(i, own);
        assert forall|k: int| 0 <= k < values.len() implies self.after.values.contains_key(
            (#[trigger] values[k]).1,
        ) && self.after.values[values[k].1] == (ValueView {
            bytes: Some(self.gives()[g].bytes),
            ..o.values[values[k].1]
        }) by {
            reveal(values_hold);
            let ch = values[k].0 as int;
            assert(has_port(self.p().gives, ch, g));
            lemma_array_on(values, k);
            self.lemma_result(g, ch);
            assert(goes_back(self.program.wire, self.all(), ch, g) == ResultGoes::Into(
                values[k].1,
            ));
        }
        reveal(gets);
    }

    /// **Every other value is as it was**: one that is no array of an argument taken for good, if
    /// each new result has a value of the step's.
    pub(super) proof fn lemma_others(self, x: DeviceValue)
        requires
            self.right(),
            self.was.owner.values.contains_key(x),
            forall|i: int|
                0 <= i < self.program.wire.takes@.len() && self.program.wire.takes@[i].donated
                    ==> !listed((#[trigger] self.all()[i]).values).contains(x),
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
        ensures
            self.after.values.contains_key(x),
            self.after.values[x] == self.was.owner.values[x],
    {
        self.lemma_shape();
        self.lemma_did();
        let (o, r) = (self.was.owner, self.was.request);
        if got_result(r, self.fresh(), x) {
            self.lemma_no_result(x);
        }
        if is_donated(o, r, x) {
            self.lemma_not_taken(x);
        }
        reveal(step_done);
    }

    proof fn lemma_no_result(self, x: DeviceValue)
        requires
            self.right(),
            self.was.owner.values.contains_key(x),
            forall|i: int|
                0 <= i < self.program.wire.takes@.len() && self.program.wire.takes@[i].donated
                    ==> !listed((#[trigger] self.all()[i]).values).contains(x),
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
        ensures
            !got_result(self.was.request, self.fresh(), x),
    {
        self.lemma_shape();
        let r = self.was.request;
        assert forall|ch: int, j: int|
            0 <= ch < r.chips@.len() && 0 <= j
                < r.chips@[ch].gives@.len() implies #[trigger] goes_to(r, self.fresh(), ch, j)
            != Some(x) by {
            self.lemma_goes_elsewhere(x, ch, j);
        }
        reveal(got_result);
    }

    /// Place `j` of chip `ch` leaves its result in another value.
    proof fn lemma_goes_elsewhere(self, x: DeviceValue, ch: int, j: int)
        requires
            self.right(),
            self.was.owner.values.contains_key(x),
            forall|i: int|
                0 <= i < self.program.wire.takes@.len() && self.program.wire.takes@[i].donated
                    ==> !listed((#[trigger] self.all()[i]).values).contains(x),
            news_there(self.program.wire, self.was.request, self.p().gives, self.fresh()),
            0 <= ch < self.was.request.chips@.len(),
            0 <= j < self.was.request.chips@[ch].gives@.len(),
        ensures
            goes_to(self.was.request, self.fresh(), ch, j) != Some(x),
    {
        self.lemma_shape();
        let g = self.lemma_place_of(ch, j);
        self.lemma_asked_at(g, ch);
        match argument_of(self.program.wire, g) {
            Some(i) => {
                self.lemma_in_place(g, i);
                let k = self.lemma_array_there(i, ch);
                assert(listed(self.all()[i].values).contains(self.all()[i].values[k].1)) by {
                    reveal(listed);
                }
            },
            None => {
                let at = new_before(self.was.request, ch, j);
                assert(0 <= at < self.fresh().len()) by {
                    reveal(news_there);
                }
                self.lemma_did();
                assert(!self.was.owner.values.contains_key(self.fresh()[at])) by {
                    reveal(step_done);
                }
            },
        }
    }

    /// The result at place `j` of the chip's list.
    proof fn lemma_place_of(self, ch: int, j: int) -> (g: int)
        requires
            self.right(),
            0 <= ch < self.after.chips,
            0 <= j < self.was.request.chips@[ch].gives@.len(),
        ensures
            has_port(self.p().gives, ch, g),
            place_on(self.p().gives, ch, g) == j,
    {
        self.lemma_shape();
        self.lemma_did();
        let _ = self.was.request.chips@[ch];
        let n = self.p().gives.len() as int;
        lemma_goes_on(self.program.wire, self.program.file@, self.all(), ch, n);
        lemma_port_at(self.p().gives, ch, n, j)
    }

    proof fn lemma_not_taken(self, x: DeviceValue)
        requires
            self.right(),
            forall|i: int|
                0 <= i < self.program.wire.takes@.len() && self.program.wire.takes@[i].donated
                    ==> !listed((#[trigger] self.all()[i]).values).contains(x),
        ensures
            !is_donated(self.was.owner, self.was.request, x),
    {
        self.lemma_shape();
        self.lemma_did();
        let r = self.was.request;
        let (ports, n) = (self.p().takes, self.p().takes.len() as int);
        let donated = self.loaded().donated;
        assert forall|ch: int, j: int|
            0 <= ch < r.chips@.len() && 0 <= j < r.chips@[ch].takes@.len()
                && #[trigger] r.chips@[ch].takes@[j] == x implies !donated[j] by {
            assert forall|i: int| 0 <= i < n implies (array_on(
                (#[trigger] self.all()[i]).values,
                ch,
            ) is Some <==> ports[i].chips.contains(ch)) by {
                if ports[i].chips.contains(ch) {
                    let _ = self.lemma_array_there(i, ch);
                } else {
                    let _ = self.lemma_argument(i);
                    reveal(values_hold);
                    lemma_no_array_on(self.all()[i].values, ch);
                }
            }
            lemma_picked(ports, self.all(), ch, n);
            let i = lemma_port_at(ports, ch, n, j);
            assert(ports[i].chips.contains(ch));
            lemma_on_chip(
                self.p(),
                self.program.wire.takes@,
                SignatureView { inputs: self.loaded().takes, outputs: self.loaded().gives },
                donated,
                ch,
            );
            assert(donated[j] == self.program.wire.takes@[i].donated) by {
                reveal(donated_on);
            }
            let k = self.lemma_array_there(i, ch);
            assert(Some(x) == array_on(self.all()[i].values, ch));
            assert(listed(self.all()[i].values).contains(x)) by {
                reveal(listed);
            }
        }
        reveal(is_donated);
    }
}

/// The step gave a value for each result that goes into a new one.
#[verifier::opaque]
pub(super) open spec fn news_there(
    wire: ProgramWire,
    r: crate::own::StepRequest,
    ports: Seq<ProgramPort>,
    fresh: Seq<DeviceValue>,
) -> bool {
    forall|ch: int, g: int|
        0 <= ch < r.chips@.len() && #[trigger] has_port(ports, ch, g) && argument_of(
            wire,
            g,
        ) is None ==> 0 <= new_before(r, ch, place_on(ports, ch, g)) < fresh.len()
}

} // verus!
