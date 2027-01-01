//! **The programs of a device**: what the start asks of each, and which one a launch means.
//!
//! **What is shown.** The table (`Programs::table`) has one program for each text. The program at
//! place `k` is loaded, and the owner has it with the digest of the file that was given for that
//! text, and with the kinds of the table on each chip (`program_fits`). A launch that is taken
//! names the text of its program, and each of its words is the address that the call has
//! (`call_says`).
//!
//! **A table that is not covered** (`Programs::covered`) has a program with a value cut over the
//! chips inside it, or with a result on several chips. It is loaded all the same, and nothing is
//! promised of its programs.
use super::lies;
use super::lies::{type_on, ArrayWrong};
#[cfg(verus_keep_ghost)]
use super::memory::flats_right;
use super::memory::{flats_of, Flat};
use super::stopped::CallStopped;
use super::words;
use super::ProgramFile;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::{DeviceOwner, LoadedProgram};
use crate::start_check::program_refusal;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::SignatureView;
use coral_backend_compiled_driver::arrays::{
    ArrayType, CompiledProgram, ProgramParameter, ProgramSignature,
};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramTakesWire;
use coral_plan_schema::program::{ProgramGivesWire, ProgramResultWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::{ints, sent_of};
use coral_runtime_plugin::plugin::resolve::{ResolvedCall, ResolvedWord};
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Sent, SlotWord};
use std::fmt;
pub(super) use variants::ProgramWhy;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
pub(super) use super::lies::same_lengths;

verus! {

/// A program that the device has.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub(super) struct Loaded {
    /// The owner's number of it.
    pub(super) id: LoadedProgram,
    /// What it takes and gives.
    pub(super) wire: ProgramWire,
    /// The kinds of the arguments that it only reads, in one piece of memory: a launch compares
    /// each with what was noted of the array that lies there.
    pub(super) flats: Vec<Option<Flat>>,
    /// How many bytes each argument has.
    pub(super) lens: Vec<Option<u64>>,
    /// How many arguments a launch of it has.
    pub(super) slots: usize,
    /// The digest of its file.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub(super) file: Ghost<Seq<u8>>,
}

/// A launch that the device takes: its program, and the address of each of its arguments.
pub(super) struct Call {
    /// The program's place in the table.
    pub(super) program: usize,
    /// The digest of the launch that it was made from. The table is asked by it once more when the
    /// call is sent.
    pub(super) text: [u8; 32],
    /// The addresses, in the order of the arguments.
    pub(super) at: Vec<u64>,
}

/// Every program of the device, each text once. They are few, and a digest is searched as a launch
/// is packed.
pub(super) struct Programs {
    list: Vec<Loaded>,
}

/// A program that was checked, before it is loaded.
struct Checked {
    file: ProgramFile,
    signature: ProgramSignature,
    slots: usize,
}

/// Why the programs were not taken: the text of the one that was refused, and what is wrong with
/// it.
pub(super) struct ProgramRefused {
    /// The digest of its text.
    pub(super) text: [u8; 32],
    /// The cause.
    pub(super) why: ProgramWhy,
}

/// **`kinds` are the arrays that chip `c` has of the values `ports`**, in their order: the list of
/// one chip.
#[verifier::opaque]
pub(super) open spec fn kinds_on(ports: Seq<ProgramPort>, c: int, kinds: Seq<ArrayKind>) -> bool {
    &&& kinds.len() == place_on(ports, c, ports.len() as int)
    &&& forall|i: int|
        0 <= i < ports.len() && #[trigger] ports[i].chips.contains(c) ==> 0 <= place_on(ports, c, i)
            < kinds.len() && kinds[place_on(ports, c, i)] == ports[i].kind
}

/// `donated` says of each argument that chip `c` has whether the program takes it for good.
#[verifier::opaque]
pub(super) open spec fn donated_on(
    ports: Seq<ProgramPort>,
    takes: Seq<ProgramTakesWire>,
    c: int,
    donated: Seq<bool>,
) -> bool {
    &&& donated.len() == place_on(ports, c, ports.len() as int)
    &&& forall|i: int|
        0 <= i < ports.len() && #[trigger] ports[i].chips.contains(c) ==> 0 <= place_on(ports, c, i)
            < donated.len() && donated[place_on(ports, c, i)] == takes[i].donated
}

/// What the program takes for good comes back in place.
#[verifier::opaque]
pub(super) open spec fn taken_back(wire: ProgramWire) -> bool {
    forall|i: int|
        0 <= i < wire.takes@.len() && (#[trigger] wire.takes@[i]).donated ==> exists|r: int|
            0 <= r < wire.gives@.len() && #[trigger] argument_of(wire, r) == Some(i)
}

/// Each value has bytes, their count fits a number, and the chip that it lies on is there.
#[verifier::opaque]
pub(super) open spec fn all_fit(wire: ProgramWire) -> bool {
    &&& forall|i: int|
        0 <= i < wire.takes@.len() ==> lies::fits_mesh(
            (#[trigger] wire.takes@[i]).array,
            wire.mesh as int,
        )
    &&& forall|r: int|
        0 <= r < wire.gives@.len() ==> lies::fits_mesh(
            (#[trigger] wire.gives@[r]).array,
            wire.mesh as int,
        )
}

/// Each slot of a port is one of the `n` words of a launch.
#[verifier::opaque]
pub(super) open spec fn slots_in(p: ProgramData, n: int) -> bool {
    &&& forall|i: int| 0 <= i < p.takes.len() ==> 0 <= (#[trigger] p.takes[i]).slot < n
    &&& forall|r: int| 0 <= r < p.gives.len() ==> 0 <= (#[trigger] p.gives[r]).slot < n
}

/// What the start asks of a program that has a port for each value, whoever loads it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn wire_right(wire: ProgramWire) -> bool {
    ported(wire) && in_place_right(wire) && taken_back(wire) && all_fit(wire)
}

/// The lists that a program takes and gives are those of the ports `p`, on each chip.
#[verifier::opaque]
pub(super) open spec fn same_on_chips(
    p: ProgramData,
    takes: Seq<ProgramTakesWire>,
    kinds: SignatureView,
    donated: Seq<bool>,
) -> bool {
    forall|c: int|
        #![trigger kinds_on(p.takes, c, kinds.inputs)]
        #![trigger kinds_on(p.gives, c, kinds.outputs)]
        #![trigger donated_on(p.takes, takes, c, donated)]
        0 <= c < p.chips ==> kinds_on(p.takes, c, kinds.inputs) && kinds_on(
            p.gives,
            c,
            kinds.outputs,
        ) && donated_on(p.takes, takes, c, donated)
}

/// **The loaded program `l` is the program `p` of the table, as the owner `v` has it.** No value of
/// it is cut, each result lies on one chip, a result comes in place only of an argument that is
/// taken for good, and what is taken for good comes back. The owner loaded the file of `p`, and on
/// each chip its lists are the ports that lie there, in their order.
#[verifier::opaque]
pub(super) open spec fn program_fits(l: Loaded, p: ProgramData, v: OwnerView) -> bool {
    let of = v.programs[l.id.place()];
    &&& p == data_of(l.wire, p.file) && p.chips == v.chips
    &&& wire_right(l.wire) && one_chip_each(p) && flats_right(l.flats@, l.wire.takes@)
    &&& lies::lens_right(l.lens@, l.wire.takes@)
    &&& 0 <= l.id.place() < v.programs.len() && of.file == p.file
    &&& same_on_chips(
        p,
        l.wire.takes@,
        SignatureView { inputs: of.takes, outputs: of.gives },
        of.donated,
    )
}

/// Each of these sizes is 1, and there is one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn all_one(sizes: Seq<int>) -> bool {
    sizes.len() > 0 && forall|i: int| 0 <= i < sizes.len() ==> #[trigger] sizes[i] == 1
}

/// Word `k` of a launch is an address of device `dev`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn points_to(dev: DeviceId, at: u64) -> SlotWord {
    SlotWord::Ptr(Some(Addr { device: dev, offset: at as int }))
}

impl Call {
    /// **This call is the launch `sent` on device `dev`**: it names the text of the launch, which
    /// belongs to no group of devices and has a grid and a block of 1, and each word of the launch
    /// is the address that the call has there.
    #[verifier::opaque]
    pub(super) open spec fn is_of(&self, sent: Sent, dev: DeviceId) -> bool {
        &&& sent.code == self.text@
        &&& sent.comm is None && all_one(sent.grid) && all_one(sent.block)
        &&& sent.words.len() == self.at@.len()
        &&& forall|k: int|
            0 <= k < self.at@.len() ==> #[trigger] sent.words[k] == points_to(dev, self.at@[k])
    }
}

/// **Call `c` says what the launch `sent` says, on device `dev`**, and its program is the one of
/// the table whose text the launch names. Each port of the program is under a word of the launch.
#[verifier::opaque]
pub(super) open spec fn call_says(
    table: Seq<ProgramData>,
    sent: Sent,
    dev: DeviceId,
    c: Call,
) -> bool {
    &&& c.is_of(sent, dev)
    &&& c.program < table.len() && sent.code == table[c.program as int].text
    &&& slots_in(table[c.program as int], c.at@.len() as int)
}

/// **A value that lies whole where the call points is where the launch points.**
pub(super) proof fn lemma_at_pointer(
    table: Seq<ProgramData>,
    sent: Sent,
    dev: DeviceId,
    c: Call,
    port: ProgramPort,
    a: Laid,
)
    requires
        call_says(table, sent, dev, c),
        table[c.program as int].takes.contains(port) || table[c.program as int].gives.contains(
            port,
        ),
        a.at.addr() == (Addr { device: dev, offset: c.at@[port.slot] as int }),
        a.at.device == dev,
        a.at.len == port.len,
        laid_whole(a),
    ensures
        at_pointer(sent, dev, port, a),
{
    reveal(call_says);
    reveal(Call::is_of);
    reveal(slots_in);
    assert(sent.words[port.slot] == points_to(dev, c.at@[port.slot]));
}

/// **A call of which `Programs::of` gave the program says what its launch said**, by the table of
/// today.
pub(super) proof fn lemma_call_says(
    table: Seq<ProgramData>,
    sent: Sent,
    dev: DeviceId,
    c: Call,
    slots: int,
)
    requires
        c.is_of(sent, dev),
        c.program < table.len(),
        table[c.program as int].text == c.text@,
        slots_in(table[c.program as int], slots),
        c.at@.len() == slots,
    ensures
        call_says(table, sent, dev, c),
{
    reveal(call_says);
    reveal(Call::is_of);
}

impl Loaded {
    /// The program as the model has it.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub(super) open spec fn data(&self) -> ProgramData {
        data_of(self.wire, self.file@)
    }
}

impl Programs {
    /// **The programs as the model has them**, by their places.
    pub(super) closed spec fn table(&self) -> Seq<ProgramData> {
        self.list@.map_values(|l: Loaded| l.data())
    }

    /// What was loaded: the wire of each program, and the digest of its file.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub(super) closed spec fn files(&self) -> Seq<(ProgramWire, Seq<u8>)> {
        self.list@.map_values(|l: Loaded| (l.wire, l.file@))
    }

    /// The table is what was loaded, in the words of the model.
    pub(super) proof fn lemma_files(&self)
        ensures
            self.table().len() == self.files().len(),
            forall|k: int|
                #![trigger self.table()[k]]
                #![trigger self.files()[k]]
                0 <= k < self.files().len() ==> self.table()[k] == data_of(
                    self.files()[k].0,
                    self.files()[k].1,
                ),
    {
    }

    /// **The claim speaks of these programs**: each has a port for each of its values, and each
    /// result lies on one chip.
    pub(super) closed spec fn covered(&self) -> bool {
        forall|k: int| 0 <= k < self.list@.len() ==> ported((#[trigger] self.list@[k]).wire)
    }

    /// What holds of the table by itself.
    pub(super) closed spec fn kept(&self) -> bool {
        &&& one_text_one_program(self.table())
        &&& self.covered() ==> table_taken(self.table())
        &&& forall|k: int|
            0 <= k < self.list@.len() ==> slots_in(
                (#[trigger] self.list@[k]).data(),
                self.list@[k].slots as int,
            )
    }

    /// **The table is right, and the owner `v` has its programs.**
    pub(super) closed spec fn wf(&self, v: OwnerView) -> bool {
        &&& self.kept()
        &&& forall|k: int|
            0 <= k < self.list@.len() && ported((#[trigger] self.list@[k]).wire) ==> program_fits(
                self.list@[k],
                self.list@[k].data(),
                v,
            )
    }

    /// What `wf` says of the table alone.
    pub(super) proof fn lemma_kept(&self, v: OwnerView)
        requires
            self.wf(v),
        ensures
            self.kept(),
            one_text_one_program(self.table()),
            self.covered() ==> table_taken(self.table()),
    {
    }

    /// **An owner that has the same programs keeps the table right**, whatever became of its
    /// values.
    pub(super) proof fn lemma_stays(&self, v: OwnerView, v2: OwnerView)
        requires
            self.wf(v),
            v2.programs == v.programs,
            v2.chips == v.chips,
        ensures
            self.wf(v2),
    {
        reveal(program_fits);
    }
}

/// A list with one more slot has that one, and all that it had.
proof fn lemma_one_more_named(had: Seq<u32>, slot: u32)
    ensures
        had.push(slot).contains(slot),
        forall|x: u32| #[trigger] had.contains(x) ==> had.push(slot).contains(x),
{
    let named = had.push(slot);
    assert(named[had.len() as int] == slot);
    assert forall|x: u32| #[trigger] had.contains(x) implies named.contains(x) by {
        let at = choose|at: int| 0 <= at < had.len() && had[at] == x;
        assert(named[at] == x);
    }
}

/// The argument slots that the program names, in its own order.
fn named_slots(wire: &ProgramWire) -> (r: Vec<u32>)
    ensures
        forall|i: int| 0 <= i < wire.takes@.len() ==> r@.contains((#[trigger] wire.takes@[i]).slot),
        forall|k: int|
            0 <= k < wire.gives@.len() ==> ((
            #[trigger] wire.gives@[k]).into matches ProgramResultWire::Fresh(slot) ==> r@.contains(
                slot,
            )),
{
    let mut named: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < wire.takes.len()
        invariant
            i <= wire.takes@.len(),
            named@.len() == i,
            forall|k: int| 0 <= k < i ==> named@[k] == (#[trigger] wire.takes@[k]).slot,
        decreases wire.takes@.len() - i,
    {
        named.push(wire.takes[i].slot);
        i += 1;
    }
    assert forall|k: int| 0 <= k < wire.takes@.len() implies named@.contains(
        (#[trigger] wire.takes@[k]).slot,
    ) by {
        assert(named@[k] == wire.takes@[k].slot);
    }
    let mut i: usize = 0;
    while i < wire.gives.len()
        invariant
            i <= wire.gives@.len(),
            forall|k: int|
                0 <= k < wire.takes@.len() ==> named@.contains((#[trigger] wire.takes@[k]).slot),
            forall|k: int|
                0 <= k < i ==> ((#[trigger] wire.gives@[k]).into matches ProgramResultWire::Fresh(
                    slot,
                ) ==> named@.contains(slot)),
        decreases wire.gives@.len() - i,
    {
        if let ProgramResultWire::Fresh(slot) = wire.gives[i].into {
            let ghost had = named@;
            named.push(slot);
            proof {
                lemma_one_more_named(had, slot);
            }
        }
        i += 1;
    }
    named
}

fn names(named: &[u32], slot: usize) -> bool {
    let mut i: usize = 0;
    while i < named.len()
        decreases named@.len() - i,
    {
        if named[i] as usize == slot {
            return true;
        }
        i += 1;
    }
    false
}

/// How many arguments a launch of `wire` has. It names each of them, or it is refused.
fn slots(wire: &ProgramWire) -> (r: Result<usize, ProgramWhy>)
    requires
        in_place_right(*wire),
    ensures
        r matches Ok(n) ==> forall|file: Seq<u8>| #[trigger]
            slots_in(data_of(*wire, file), n as int),
{
    let named = named_slots(wire);
    // Every slot before `all` is named.
    let mut all: usize = 0;
    while all < named.len() && names(named.as_slice(), all)
        invariant
            all <= named@.len(),
        decreases named@.len() - all,
    {
        all += 1;
    }
    let mut i: usize = 0;
    while i < named.len()
        invariant
            i <= named@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] named@[k] < all,
        decreases named@.len() - i,
    {
        if named[i] as usize >= all {
            return Err(ProgramWhy::Unnamed { at: all });
        }
        i += 1;
    }
    proof {
        assert forall|x: u32| #[trigger] named@.contains(x) implies x < all by {}
        assert forall|file: Seq<u8>| #[trigger] slots_in(data_of(*wire, file), all as int) by {
            reveal(slots_in);
            reveal(in_place_right);
            assert forall|r: int| 0 <= r < wire.gives@.len() implies 0 <= #[trigger] slot_of_result(
                *wire,
                r,
            ) < all by {
                let gives = wire.gives@[r];
                if let Some(i) = argument_of(*wire, r) {
                    assert(named@.contains(wire.takes@[i].slot));
                }
            }
        }
    }
    Ok(all)
}

/// `place_on`, kept closed. Its definition names the port before, so that a proof over all ports
/// that saw it would walk down them one by one.
#[verifier::opaque]
spec fn spot(ports: Seq<ProgramPort>, c: int, i: int) -> int {
    place_on(ports, c, i)
}

/// The list of chip `c` is empty before the first port, and longer by one behind a port that the
/// chip has.
proof fn lemma_one_more(ports: Seq<ProgramPort>, c: int, i: int)
    requires
        0 <= i < ports.len(),
    ensures
        spot(ports, c, i + 1) == spot(ports, c, i) + if ports[i].chips.contains(c) {
            1int
        } else {
            0
        },
{
    reveal(spot);
}

/// `inputs` are what chip `c` has of the first `i` arguments.
#[verifier::opaque]
spec fn takes_until(
    ports: Seq<ProgramPort>,
    takes: Seq<ProgramTakesWire>,
    c: int,
    i: int,
    inputs: Seq<ProgramParameter>,
) -> bool {
    &&& inputs.len() == spot(ports, c, i)
    &&& forall|k: int|
        0 <= k < i && #[trigger] ports[k].chips.contains(c) ==> 0 <= spot(ports, c, k)
            < inputs.len() && inputs[spot(ports, c, k)].of.kind() == ports[k].kind && inputs[spot(
            ports,
            c,
            k,
        )].donated == takes[k].donated
}

/// One more argument, which the chip has or has not.
proof fn lemma_takes_more(
    ports: Seq<ProgramPort>,
    takes: Seq<ProgramTakesWire>,
    c: int,
    inputs: Seq<ProgramParameter>,
    i: int,
    one: Option<ProgramParameter>,
)
    requires
        0 <= i < ports.len(),
        takes_until(ports, takes, c, i, inputs),
        one is Some <==> ports[i].chips.contains(c),
        one matches Some(p) ==> p.of.kind() == ports[i].kind && p.donated == takes[i].donated,
    ensures
        one matches Some(p) ==> takes_until(ports, takes, c, i + 1, inputs.push(p)),
        one is None ==> takes_until(ports, takes, c, i + 1, inputs),
{
    reveal(takes_until);
    lemma_one_more(ports, c, i);
}

/// All of them are the chip's list.
proof fn lemma_takes_all(
    ports: Seq<ProgramPort>,
    takes: Seq<ProgramTakesWire>,
    c: int,
    inputs: Seq<ProgramParameter>,
)
    requires
        takes_until(ports, takes, c, ports.len() as int, inputs),
    ensures
        kinds_on(ports, c, inputs.map_values(|p: ProgramParameter| p.of.kind())),
        donated_on(ports, takes, c, inputs.map_values(|p: ProgramParameter| p.donated)),
{
    reveal(spot);
    reveal(takes_until);
    reveal(kinds_on);
    reveal(donated_on);
}

/// What a program with a port for each value says of argument `i`: it lies whole on the chips of
/// its port.
proof fn lemma_takes_port(wire: ProgramWire, i: int)
    requires
        ported(wire),
        0 <= i < wire.takes@.len(),
    ensures
        is_whole(wire.takes@[i].array.place),
        data_of(wire, Seq::empty()).takes[i].chips == chips_of(
            wire.takes@[i].array.place,
            wire.mesh as int,
        ),
        data_of(wire, Seq::empty()).takes[i].kind == kind_of(wire.takes@[i].array),
{
    reveal(ported);
}

/// The ports are the same, whatever the file is called.
proof fn lemma_same_ports(wire: ProgramWire, file: Seq<u8>)
    ensures
        data_of(wire, file).takes == data_of(wire, Seq::empty()).takes,
        data_of(wire, file).gives == data_of(wire, Seq::empty()).gives,
{
}

/// What chip `chip` gives to the program.
fn takes_on(wire: &ProgramWire, chip: usize) -> (r: Vec<ProgramParameter>)
    ensures
        ported(*wire) && chip < wire.mesh ==> takes_until(
            data_of(*wire, Seq::empty()).takes,
            wire.takes@,
            chip as int,
            wire.takes@.len() as int,
            r@,
        ),
{
    let ghost ports = data_of(*wire, Seq::empty()).takes;
    let ghost speaks = ported(*wire) && chip < wire.mesh;
    let mut inputs: Vec<ProgramParameter> = Vec::new();
    let mut i: usize = 0;
    assert(takes_until(ports, wire.takes@, chip as int, 0, inputs@)) by {
        reveal(takes_until);
        reveal(spot);
    }
    while i < wire.takes.len()
        invariant
            i <= wire.takes@.len() == ports.len(),
            ports == data_of(*wire, Seq::empty()).takes,
            speaks == (ported(*wire) && chip < wire.mesh),
            speaks ==> takes_until(ports, wire.takes@, chip as int, i as int, inputs@),
        decreases wire.takes@.len() - i,
    {
        let ghost had = inputs@;
        let of = type_on(&wire.takes[i].array, chip);
        proof {
            if speaks {
                lemma_takes_port(*wire, i as int);
                let one = if of is Some {
                    Some(ProgramParameter { of: of->0, donated: wire.takes@[i as int].donated })
                } else {
                    None
                };
                lemma_takes_more(ports, wire.takes@, chip as int, had, i as int, one);
            }
        }
        if let Some(of) = of {
            inputs.push(ProgramParameter { of, donated: wire.takes[i].donated });
        }
        i += 1;
    }
    inputs
}

/// `outputs` are what chip `c` has of the first `i` results.
#[verifier::opaque]
spec fn gives_until(ports: Seq<ProgramPort>, c: int, i: int, outputs: Seq<ArrayType>) -> bool {
    &&& outputs.len() == spot(ports, c, i)
    &&& forall|k: int|
        0 <= k < i && #[trigger] ports[k].chips.contains(c) ==> 0 <= spot(ports, c, k)
            < outputs.len() && outputs[spot(ports, c, k)].kind() == ports[k].kind
}

/// One more result, which the chip has or has not.
proof fn lemma_gives_more(
    ports: Seq<ProgramPort>,
    c: int,
    outputs: Seq<ArrayType>,
    i: int,
    one: Option<ArrayType>,
)
    requires
        0 <= i < ports.len(),
        gives_until(ports, c, i, outputs),
        one is Some <==> ports[i].chips.contains(c),
        one matches Some(a) ==> a.kind() == ports[i].kind,
    ensures
        one matches Some(a) ==> gives_until(ports, c, i + 1, outputs.push(a)),
        one is None ==> gives_until(ports, c, i + 1, outputs),
{
    reveal(gives_until);
    lemma_one_more(ports, c, i);
}

/// All of them are the chip's list.
proof fn lemma_gives_all(ports: Seq<ProgramPort>, c: int, outputs: Seq<ArrayType>)
    requires
        gives_until(ports, c, ports.len() as int, outputs),
    ensures
        kinds_on(ports, c, outputs.map_values(|a: ArrayType| a.kind())),
{
    reveal(spot);
    reveal(gives_until);
    reveal(kinds_on);
}

/// What a program with a port for each value says of result `i`: it lies whole on the chips of its
/// port.
proof fn lemma_gives_port(wire: ProgramWire, i: int)
    requires
        ported(wire),
        0 <= i < wire.gives@.len(),
    ensures
        is_whole(wire.gives@[i].array.place),
        data_of(wire, Seq::empty()).gives[i].chips == chips_of(
            wire.gives@[i].array.place,
            wire.mesh as int,
        ),
        data_of(wire, Seq::empty()).gives[i].kind == kind_of(wire.gives@[i].array),
{
    reveal(ported);
    assert(on_one_chip(wire.gives@[i].array.place, wire.mesh as int));
}

/// What chip `chip` gets from the program.
fn gives_on(wire: &ProgramWire, chip: usize) -> (r: Vec<ArrayType>)
    ensures
        ported(*wire) && chip < wire.mesh ==> gives_until(
            data_of(*wire, Seq::empty()).gives,
            chip as int,
            wire.gives@.len() as int,
            r@,
        ),
{
    let ghost ports = data_of(*wire, Seq::empty()).gives;
    let ghost speaks = ported(*wire) && chip < wire.mesh;
    let mut outputs: Vec<ArrayType> = Vec::new();
    let mut i: usize = 0;
    assert(gives_until(ports, chip as int, 0, outputs@)) by {
        reveal(gives_until);
        reveal(spot);
    }
    while i < wire.gives.len()
        invariant
            i <= wire.gives@.len() == ports.len(),
            ports == data_of(*wire, Seq::empty()).gives,
            speaks == (ported(*wire) && chip < wire.mesh),
            speaks ==> gives_until(ports, chip as int, i as int, outputs@),
        decreases wire.gives@.len() - i,
    {
        let of = type_on(&wire.gives[i].array, chip);
        proof {
            if speaks {
                lemma_gives_port(*wire, i as int);
                lemma_gives_more(ports, chip as int, outputs@, i as int, of);
            }
        }
        if let Some(of) = of {
            outputs.push(of);
        }
        i += 1;
    }
    outputs
}

/// Which arguments a signature takes for good.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn donated_by(s: ProgramSignature) -> Seq<bool> {
    s.inputs@.map_values(|p: ProgramParameter| p.donated)
}

/// The signature is what chip `c` gives and gets.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn signed_for(wire: ProgramWire, c: int, s: ProgramSignature) -> bool {
    forall|file: Seq<u8>|
        #![trigger data_of(wire, file)]
        {
            let p = data_of(wire, file);
            &&& kinds_on(p.takes, c, s.kinds().inputs) && kinds_on(p.gives, c, s.kinds().outputs)
            &&& donated_on(p.takes, wire.takes@, c, donated_by(s))
        }
}

fn signature_on(wire: &ProgramWire, chip: usize) -> (r: ProgramSignature)
    ensures
        ported(*wire) && chip < wire.mesh ==> signed_for(*wire, chip as int, r),
{
    let inputs = takes_on(wire, chip);
    let outputs = gives_on(wire, chip);
    let r = ProgramSignature { inputs, outputs };
    proof {
        if ported(*wire) && chip < wire.mesh {
            let ports = data_of(*wire, Seq::empty()).takes;
            lemma_takes_all(ports, wire.takes@, chip as int, r.inputs@);
            lemma_gives_all(data_of(*wire, Seq::empty()).gives, chip as int, r.outputs@);
            assert forall|file: Seq<u8>|
                #![trigger data_of(*wire, file)]
                {
                    let p = data_of(*wire, file);
                    &&& kinds_on(p.takes, chip as int, r.kinds().inputs)
                    &&& kinds_on(p.gives, chip as int, r.kinds().outputs)
                    &&& donated_on(p.takes, wire.takes@, chip as int, donated_by(r))
                } by {
                lemma_same_ports(*wire, file);
            }
        }
    }
    r
}

fn same_signature(a: &ProgramSignature, b: &ProgramSignature) -> (r: bool)
    ensures
        r ==> a.kinds() == b.kinds() && donated_by(*a) == donated_by(*b),
{
    if a.inputs.len() != b.inputs.len() || a.outputs.len() != b.outputs.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.inputs.len()
        invariant
            i <= a.inputs@.len() == b.inputs@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] a.inputs@[k]).of.kind() == b.inputs@[k].of.kind()
                    && a.inputs@[k].donated == b.inputs@[k].donated,
        decreases a.inputs@.len() - i,
    {
        let (one, other) = (&a.inputs[i], &b.inputs[i]);
        if one.donated != other.donated || !one.of.same_type(&other.of) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < a.outputs.len()
        invariant
            i <= a.outputs@.len() == b.outputs@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] a.outputs@[k]).kind() == b.outputs@[k].kind(),
        decreases a.outputs@.len() - i,
    {
        if !a.outputs[i].same_type(&b.outputs[i]) {
            return false;
        }
        i += 1;
    }
    assert(a.kinds().inputs =~= b.kinds().inputs);
    assert(a.kinds().outputs =~= b.kinds().outputs);
    assert(donated_by(*a) =~= donated_by(*b));
    true
}

/// What each chip gives to the program and gets from it. The text is one for all chips, so the
/// lists are the same for each, or the program is refused.
fn signature(wire: &ProgramWire, chips: usize) -> (r: Result<ProgramSignature, ProgramWhy>)
    requires
        chips == wire.mesh,
    ensures
        r matches Ok(s) ==> ported(*wire) ==> forall|c: int|
            0 <= c < chips ==> #[trigger] signed_for(*wire, c, s),
{
    let first = signature_on(wire, 0);
    let mut chip: usize = 1;
    while chip < chips
        invariant
            1 <= chip,
            chips == wire.mesh,
            ported(*wire) ==> forall|c: int|
                0 <= c < chip && c < chips ==> #[trigger] signed_for(*wire, c, first),
        decreases chips - chip,
    {
        let here = signature_on(wire, chip);
        if !same_signature(&here, &first) {
            return Err(ProgramWhy::OtherChip { chip });
        }
        assert(signed_for(*wire, chip as int, here) ==> signed_for(*wire, chip as int, first));
        chip += 1;
    }
    Ok(first)
}

/// The result `gives` comes back in place of argument `at`.
spec fn is_back_in(gives: ProgramGivesWire, at: int) -> bool {
    gives.into matches ProgramResultWire::InPlace(argument) && argument == at
}

/// Whether a result comes back in place of argument `at`.
fn comes_back(gives: &[ProgramGivesWire], at: usize) -> (r: bool)
    ensures
        r ==> exists|k: int| 0 <= k < gives@.len() && is_back_in(#[trigger] gives@[k], at as int),
{
    let mut i: usize = 0;
    while i < gives.len()
        decreases gives@.len() - i,
    {
        if let ProgramResultWire::InPlace(argument) = gives[i].into {
            if argument as usize == at {
                assert(is_back_in(gives@[i as int], at as int));
                return true;
            }
        }
        i += 1;
    }
    false
}

/// A result that comes back in place of argument `at` is one whose argument is `at`.
proof fn lemma_back_in(wire: ProgramWire, at: int)
    requires
        exists|k: int| 0 <= k < wire.gives@.len() && is_back_in(#[trigger] wire.gives@[k], at),
    ensures
        exists|r: int| 0 <= r < wire.gives@.len() && #[trigger] argument_of(wire, r) == Some(at),
{
    let r = choose|k: int| 0 <= k < wire.gives@.len() && is_back_in(#[trigger] wire.gives@[k], at);
    assert(argument_of(wire, r) == Some(at));
}

/// Whether all that the program takes for good comes back in place; else the first argument that
/// does not.
fn not_back(wire: &ProgramWire) -> (r: Option<usize>)
    ensures
        r is None ==> taken_back(*wire),
{
    let mut at: usize = 0;
    while at < wire.takes.len()
        invariant
            at <= wire.takes@.len(),
            forall|i: int|
                0 <= i < at && (#[trigger] wire.takes@[i]).donated ==> exists|r: int|
                    0 <= r < wire.gives@.len() && #[trigger] argument_of(*wire, r) == Some(i),
        decreases wire.takes@.len() - at,
    {
        if wire.takes[at].donated {
            if !comes_back(wire.gives.as_slice(), at) {
                return Some(at);
            }
            proof {
                lemma_back_in(*wire, at as int);
            }
        }
        at += 1;
    }
    proof {
        reveal(taken_back);
    }
    None
}

/// Why the values of the program cannot lie on the chips, if they cannot.
fn misfit(wire: &ProgramWire) -> (r: Option<ArrayWrong>)
    ensures
        r is None ==> all_fit(*wire),
{
    let chips = wire.mesh as usize;
    let mut i: usize = 0;
    while i < wire.takes.len()
        invariant
            chips == wire.mesh,
            i <= wire.takes@.len(),
            forall|k: int|
                0 <= k < i ==> lies::fits_mesh((#[trigger] wire.takes@[k]).array, wire.mesh as int),
        decreases wire.takes@.len() - i,
    {
        if let Some(why) = lies::refusal(&wire.takes[i].array, chips) {
            return Some(why);
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < wire.gives.len()
        invariant
            chips == wire.mesh,
            i <= wire.gives@.len(),
            forall|k: int|
                0 <= k < i ==> lies::fits_mesh((#[trigger] wire.gives@[k]).array, wire.mesh as int),
        decreases wire.gives@.len() - i,
    {
        if let Some(why) = lies::refusal(&wire.gives[i].array, chips) {
            return Some(why);
        }
        i += 1;
    }
    proof {
        reveal(all_fit);
    }
    None
}

/// What the checks of one program give: `signature` is what each chip gives and gets, and a launch
/// has `slots` words.
#[verifier::opaque]
spec fn passed(wire: ProgramWire, chips: int, signature: ProgramSignature, slots: int) -> bool {
    &&& wire.mesh == chips
    &&& in_place_right(wire) && taken_back(wire) && all_fit(wire)
    &&& forall|file: Seq<u8>| #[trigger] slots_in(data_of(wire, file), slots)
    &&& ported(wire) ==> forall|c: int| 0 <= c < chips ==> #[trigger] signed_for(wire, c, signature)
}

/// What the program takes and gives on each chip, and how many arguments its launch has; else why
/// the device does not take it.
fn checked(wire: &ProgramWire, chips: usize) -> (r: Result<(ProgramSignature, usize), ProgramWhy>)
    ensures
        r matches Ok(it) ==> passed(*wire, chips as int, it.0, it.1 as int),
{
    if let Some(why) = program_refusal(wire) {
        return Err(ProgramWhy::Alone(why));
    }
    if let Some(at) = not_back(wire) {
        return Err(ProgramWhy::NotBack { at });
    }
    if wire.mesh as usize != chips {
        return Err(ProgramWhy::Mesh { mesh: wire.mesh, chips });
    }
    if let Some(why) = misfit(wire) {
        return Err(ProgramWhy::Array(why));
    }
    let signature = signature(wire, chips)?;
    let slots = slots(wire)?;
    proof {
        reveal(passed);
    }
    Ok((signature, slots))
}

/// Each of these programs passed its checks.
#[verifier::opaque]
spec fn all_passed(ready: Seq<Checked>, chips: int) -> bool {
    forall|k: int|
        0 <= k < ready.len() ==> passed(
            (#[trigger] ready[k]).file.wire,
            chips,
            ready[k].signature,
            ready[k].slots as int,
        )
}

/// No text is there twice.
#[verifier::opaque]
spec fn texts_apart(ready: Seq<Checked>) -> bool {
    forall|k: int, k2: int|
        0 <= k < k2 < ready.len() ==> (#[trigger] ready[k]).file.wire.text_sha256@ != (
        #[trigger] ready[k2]).file.wire.text_sha256@
}

/// Checks every program. Each text is there once.
fn check_all(files: Vec<ProgramFile>, chips: usize) -> (r: Result<Vec<Checked>, ProgramRefused>)
    ensures
        r matches Ok(ready) ==> {
            &&& all_passed(ready@, chips as int) && texts_apart(ready@)
            &&& ready@.len() == files@.len()
            &&& forall|k: int| 0 <= k < files@.len() ==> (#[trigger] ready@[k]).file == files@[k]
        },
{
    let ghost all = files@;
    let mut files = files;
    let mut ready: Vec<Checked> = Vec::new();
    proof {
        reveal(all_passed);
        reveal(texts_apart);
    }
    while files.len() > 0
        invariant
            all_passed(ready@, chips as int),
            texts_apart(ready@),
            ready@.len() + files@.len() == all.len(),
            forall|k: int| 0 <= k < ready@.len() ==> (#[trigger] ready@[k]).file == all[k],
            forall|k: int| 0 <= k < files@.len() ==> #[trigger] files@[k] == all[ready@.len() + k],
        decreases files@.len(),
    {
        assert(files@[0] == all[ready@.len() as int]);
        let file = files.remove(0);
        let (signature, slots) = match checked(&file.wire, chips) {
            Ok(it) => it,
            Err(why) => return Err(ProgramRefused { text: file.wire.text_sha256, why }),
        };
        let mut i: usize = 0;
        while i < ready.len()
            invariant
                i <= ready@.len(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] ready@[k]).file.wire.text_sha256@
                        != file.wire.text_sha256@,
            decreases ready@.len() - i,
        {
            if same_bytes(
                ready[i].file.wire.text_sha256.as_slice(),
                file.wire.text_sha256.as_slice(),
            ) {
                return Err(
                    ProgramRefused { text: file.wire.text_sha256, why: ProgramWhy::GivenTwice },
                );
            }
            i += 1;
        }
        ready.push(Checked { file, signature, slots });
        proof {
            reveal(all_passed);
            reveal(texts_apart);
        }
    }
    Ok(ready)
}

/// Whether a launch has this grid or block: there is one of all.
fn is_one(sizes: &[u32]) -> (r: bool)
    ensures
        r ==> all_one(ints(sizes@)),
{
    let mut i: usize = 0;
    while i < sizes.len()
        invariant
            i <= sizes@.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] sizes@[k] == 1,
        decreases sizes@.len() - i,
    {
        if sizes[i] != 1 {
            return false;
        }
        i += 1;
    }
    sizes.len() > 0
}

/// The address that an argument is, on the device of row `row`.
fn address(word: &ResolvedWord, row: u64) -> (r: Result<u64, &'static str>)
    ensures
        r matches Ok(at) ==> word.den() == points_to(DeviceId(row as nat), at),
{
    match word {
        ResolvedWord::Ptr { device, offset } => {
            if *device == row {
                Ok(*offset)
            } else {
                Err(words::OTHER_DEVICE)
            }
        },
        ResolvedWord::Scalar { .. } | ResolvedWord::Null => Err(words::NO_POINTER),
    }
}

/// The wires of the programs `files`, in their order, each with the digest of its own compiled
/// bytes.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): a file is named by the bytes of its digest
pub open spec fn given_files(files: Seq<ProgramFile>) -> Seq<(ProgramWire, Seq<u8>)> {
    Seq::new(files.len(), |k: int| (files[k].wire, spec_sha256(files[k].bytes@)))
}

/// A program that passed its checks and was loaded with its signature is the one of the table.
proof fn lemma_loaded(l: Loaded, signature: ProgramSignature, v: OwnerView)
    requires
        passed(l.wire, v.chips, signature, l.slots as int),
        ported(l.wire) && flats_right(l.flats@, l.wire.takes@),
        lies::lens_right(l.lens@, l.wire.takes@),
        0 <= l.id.place() < v.programs.len(),
        v.programs[l.id.place()].file == l.file@,
        v.programs[l.id.place()].takes == signature.kinds().inputs,
        v.programs[l.id.place()].gives == signature.kinds().outputs,
        v.programs[l.id.place()].donated == donated_by(signature),
    ensures
        program_fits(l, l.data(), v),
{
    reveal(program_fits);
    reveal(passed);
    lemma_ported(l.wire, l.file@);
    let p = l.data();
    let of = v.programs[l.id.place()];
    let kinds = SignatureView { inputs: of.takes, outputs: of.gives };
    assert(same_on_chips(p, l.wire.takes@, kinds, of.donated)) by {
        reveal(same_on_chips);
        assert forall|c: int|
            #![trigger kinds_on(p.takes, c, kinds.inputs)]
            #![trigger kinds_on(p.gives, c, kinds.outputs)]
            #![trigger donated_on(p.takes, l.wire.takes@, c, of.donated)]
            0 <= c < p.chips implies kinds_on(p.takes, c, kinds.inputs) && kinds_on(
            p.gives,
            c,
            kinds.outputs,
        ) && donated_on(p.takes, l.wire.takes@, c, of.donated) by {
            assert(signed_for(l.wire, c, signature));
        }
    }
}

/// A program stays what it is when the owner loads more.
proof fn lemma_one_more_loaded(l: Loaded, v: OwnerView, v2: OwnerView)
    requires
        program_fits(l, l.data(), v),
        v2.chips == v.chips,
        v.programs.is_prefix_of(v2.programs),
    ensures
        program_fits(l, l.data(), v2),
{
    reveal(program_fits);
    assert(v2.programs[l.id.place()] == v.programs[l.id.place()]);
}

impl Programs {
    /// **Checks every program, and then loads every one.** The table has them in the order of
    /// `files`, each with the digest of its own bytes, and it is covered when each has a port for
    /// each value. A refusal names the program by its text.
    pub(super) fn load<D: ProgramDriver>(owner: &mut DeviceOwner<D>, files: Vec<ProgramFile>) -> (r:
        Result<Self, ProgramRefused>)
        requires
            old(owner).wf(),
        ensures
            final(owner).wf(),
            r matches Ok(p) ==> {
                let (was, now) = (old(owner).view(), final(owner).view());
                &&& p.wf(now)
                &&& now == (OwnerView { programs: now.programs, ..was })
                &&& p.files() == given_files(files@)
                &&& (forall|k: int| 0 <= k < files@.len() ==> ported((#[trigger] files@[k]).wire))
                    ==> p.covered()
            },
    {
        let ghost given = files@;
        let mut ready = check_all(files, owner.chips())?;
        let ghost all = ready@;
        let ghost was = owner.view();
        let mut list: Vec<Loaded> = Vec::new();
        while ready.len() > 0
            invariant
                owner.wf(),
                owner.view() == (OwnerView { programs: owner.view().programs, ..was }),
                all_passed(all, was.chips) && texts_apart(all),
                all.len() == given.len(),
                forall|k: int| 0 <= k < all.len() ==> (#[trigger] all[k]).file == given[k],
                list@.len() + ready@.len() == all.len(),
                forall|k: int|
                    0 <= k < ready@.len() ==> #[trigger] ready@[k] == all[list@.len() + k],
                forall|k: int|
                    0 <= k < list@.len() ==> (#[trigger] list@[k]).file@ == spec_sha256(
                        given[k].bytes@,
                    ) && list@[k].wire == all[k].file.wire && slots_in(
                        list@[k].data(),
                        list@[k].slots as int,
                    ),
                forall|k: int|
                    0 <= k < list@.len() && ported((#[trigger] list@[k]).wire) ==> program_fits(
                        list@[k],
                        list@[k].data(),
                        owner.view(),
                    ),
            decreases ready@.len(),
        {
            let ghost n = list@.len() as int;
            let ghost had = owner.view();
            let ghost before = list@;
            assert(ready@[0] == all[n]);
            assert(all[n].file == given[n]);
            let Checked { file, signature, slots } = ready.remove(0);
            let ProgramFile { wire, bytes, sha256 } = file;
            let compiled = CompiledProgram { bytes, sha256, signature };
            let id = match owner.load(&compiled) {
                Ok(id) => id,
                Err(why) => {
                    return Err(
                        ProgramRefused { text: wire.text_sha256, why: ProgramWhy::NotLoaded(why) },
                    );
                },
            };
            let file = Ghost(spec_sha256(compiled.bytes@));
            let (flats, lens) = (flats_of(&wire.takes), lies::lens_of(&wire.takes));
            list.push(Loaded { id, wire, flats, lens, slots, file });
            proof {
                let l = list@[n];
                let now = owner.view();
                assert(passed(l.wire, was.chips, compiled.signature, l.slots as int)) by {
                    reveal(all_passed);
                }
                assert(slots_in(l.data(), l.slots as int)) by {
                    reveal(passed);
                }
                assert(now.programs.last().donated =~= donated_by(compiled.signature));
                assert(had.programs.is_prefix_of(now.programs));
                if ported(l.wire) {
                    lemma_loaded(l, compiled.signature, now);
                }
                assert forall|k: int|
                    0 <= k < list@.len() && ported((#[trigger] list@[k]).wire) implies program_fits(
                    list@[k],
                    list@[k].data(),
                    now,
                ) by {
                    if k < n {
                        assert(list@[k] == before[k]);
                        lemma_one_more_loaded(before[k], had, now);
                    }
                }
            }
        }
        let r = Programs { list };
        proof {
            r.lemma_table(all, owner.view());
            assert(r.files() =~= given_files(given));
        }
        Ok(r)
    }

    /// The table of the programs that were checked.
    proof fn lemma_table(&self, all: Seq<Checked>, v: OwnerView)
        requires
            texts_apart(all),
            self.list@.len() == all.len(),
            forall|k: int|
                0 <= k < all.len() ==> (#[trigger] self.list@[k]).wire == all[k].file.wire
                    && slots_in(self.list@[k].data(), self.list@[k].slots as int),
            forall|k: int|
                0 <= k < all.len() && ported((#[trigger] self.list@[k]).wire) ==> program_fits(
                    self.list@[k],
                    self.list@[k].data(),
                    v,
                ),
        ensures
            self.wf(v),
    {
        let table = self.table();
        assert(one_text_one_program(table)) by {
            reveal(one_text_one_program);
            reveal(texts_apart);
            assert forall|k: int, k2: int| 0 <= k < k2 < table.len() implies (
            #[trigger] table[k]).text != (#[trigger] table[k2]).text by {
                assert(self.list@[k].wire == all[k].file.wire);
                assert(self.list@[k2].wire == all[k2].file.wire);
            }
        }
        if self.covered() {
            assert forall|k: int| 0 <= k < table.len() implies one_chip_each(#[trigger] table[k])
                && 0 < table[k].chips by {
                let l = self.list@[k];
                assert(ported(l.wire));
                assert(program_fits(l, l.data(), v));
                assert(ported(l.wire)) by {
                    reveal(program_fits);
                }
                lemma_ported(l.wire, l.file@);
            }
            assert(table_taken(table)) by {
                reveal(table_taken);
            }
        }
    }

    /// Where the program of the text with this digest stands.
    pub(super) fn place(&self, text: &[u8]) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.table().len() && self.table()[i as int].text == text@,
            r is None ==> forall|k: int|
                0 <= k < self.table().len() ==> (#[trigger] self.table()[k]).text != text@,
    {
        let mut i: usize = 0;
        while i < self.list.len()
            invariant
                i <= self.list@.len() == self.table().len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] self.table()[k]).text != text@,
            decreases self.list@.len() - i,
        {
            if same_bytes(text, self.list[i].wire.text_sha256.as_slice()) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// **The program that a call means.** The call may have been made long before, so the table is
    /// asked again: the place, the text and the number of arguments.
    pub(super) fn of(&self, call: &Call) -> (r: Result<&Loaded, CallStopped>)
        ensures
            r matches Ok(l) ==> {
                &&& call.program < self.table().len()
                &&& l.data() == self.table()[call.program as int]
                &&& l.data().text == call.text@ && call.at@.len() == l.slots
                &&& self.kept() ==> slots_in(l.data(), l.slots as int)
                &&& forall|v: OwnerView| #[trigger]
                    self.wf(v) && self.covered() ==> program_fits(
                        *l,
                        self.table()[call.program as int],
                        v,
                    )
            },
            r matches Err(why) ==> why is Refused,
    {
        if call.program < self.list.len() {
            let l = &self.list[call.program];
            if same_bytes(call.text.as_slice(), l.wire.text_sha256.as_slice()) && call.at.len()
                == l.slots {
                return Ok(l);
            }
        }
        Err(CallStopped::Refused(words::UNKNOWN_PROGRAM))
    }

    /// **The call that a launch means, on the device of row `row`.**
    pub(super) fn call(&self, launch: &ResolvedCall, row: u64) -> (r: Result<Call, &'static str>)
        requires
            self.kept(),
        ensures
            r matches Ok(c) ==> {
                let (sent, dev) = (sent_of(*launch), DeviceId(row as nat));
                c.is_of(sent, dev) && call_says(self.table(), sent, dev, c)
            },
    {
        let Some(program) = self.place(launch.code.as_slice()) else {
            return Err(words::UNKNOWN_PROGRAM);
        };
        if launch.comm.is_some() {
            return Err(words::NO_GROUP);
        }
        if !is_one(launch.grid.as_slice()) || !is_one(launch.block.as_slice()) {
            return Err(words::GRID);
        }
        if launch.words.len() != self.list[program].slots {
            return Err(words::ARGUMENT_COUNT);
        }
        let mut at: Vec<u64> = Vec::with_capacity(launch.words.len());
        let mut i: usize = 0;
        while i < launch.words.len()
            invariant
                i <= launch.words@.len(),
                at@.len() == i,
                forall|k: int|
                    0 <= k < i ==> (#[trigger] launch.words@[k]).den() == points_to(
                        DeviceId(row as nat),
                        at@[k],
                    ),
            decreases launch.words@.len() - i,
        {
            at.push(address(&launch.words[i], row)?);
            i += 1;
        }
        let text = self.list[program].wire.text_sha256;
        let c = Call { program, text, at };
        proof {
            reveal(call_says);
            reveal(Call::is_of);
            assert(self.table()[program as int] == self.list@[program as int].data());
        }
        Ok(c)
    }
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use super::super::lies::ArrayWrong;
    use crate::own::OwnerError;
    use vstd::prelude::*;

    verus! {

/// Why a program was not taken.
pub(in crate::seam) enum ProgramWhy {
    /// What it says of itself alone is refused.
    Alone(String),
    /// It takes an argument for good that does not come back in place.
    NotBack { at: usize },
    /// It is for another number of chips.
    Mesh { mesh: u32, chips: usize },
    /// One of its values cannot lie on the chips.
    Array(ArrayWrong),
    /// A chip has other arguments or results than chip 0.
    OtherChip { chip: usize },
    /// It does not name an argument of its launch.
    Unnamed { at: usize },
    /// Its text was given twice.
    GivenTwice,
    /// The device did not load it.
    NotLoaded(OwnerError),
}

} // verus!
}

// The words of a refused start, for the operator. Nothing is decided by them.

impl fmt::Display for ProgramRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digest: String = self.text.iter().map(|b| format!("{b:02x}")).collect();
        write!(f, "program {digest}: {}", self.why)
    }
}

impl fmt::Display for ProgramWhy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramWhy::Alone(why) => f.write_str(why),
            ProgramWhy::NotBack { at } => write!(
                f,
                "argument {at} is taken for good and does not come back in place"
            ),
            ProgramWhy::Mesh { mesh, chips } => {
                write!(f, "a program for {mesh} chips, and the device has {chips}")
            }
            ProgramWhy::Array(why) => write!(f, "{why}"),
            ProgramWhy::OtherChip { chip } => write!(
                f,
                "chip {chip} has other arguments or results than chip 0, and one text is for all"
            ),
            ProgramWhy::Unnamed { at } => {
                write!(f, "argument {at} of its launch is nothing to the program")
            }
            ProgramWhy::GivenTwice => f.write_str("its text was given twice"),
            ProgramWhy::NotLoaded(why) => write!(f, "{why}"),
        }
    }
}
