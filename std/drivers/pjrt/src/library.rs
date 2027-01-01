// Upstream: https://github.com/openxla/xla @ 7569bb963f908ae63e616c4f6b3ff959b4b8190f
// xla/pjrt/c/pjrt_c_api.h (Apache-2.0)
//
// Changes: Coral's own code; some of its promises quote a sentence of the header, marked [header].
//! **What one call of the plugin promises** ([`PluginCalls`]): the trusted border. Each method is
//! one call of the PJRT C interface, or a few that are of no use apart, and its promise says what
//! that call does, no more. [`Pjrt`] makes the calls and does nothing else; the tests of a driver
//! have a made-up library in its place.
//!
//! What a caller could get wrong is a `requires`, so that the checked driver above has to show it.
//! What a caller could only guess is a condition of the promise. Nobody but [`Pjrt`] makes these
//! calls: the binding's own functions that make them are the crate's alone.
//!
//! In brackets stands what a sentence rests on. "header": the comment of the C interface, version
//! 0.120. "measured": seen on eight v5e chips with libtpu 0.0.55. "not shown": neither, so it is
//! believed bare.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::client::{Executable, LogicalId, OutputType, PjrtClient, PjrtDevice, Plugin};
use crate::exec::{Buffer, PjrtEvent, PjrtReading};
use crate::{BufferType, PjrtError};
use coral_backend_compiled_model::calls::HoldsBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
pub use variants::LibraryCall;
use vstd::prelude::*;

verus! {

/// What stands for each of a program's devices: the buffers that one gets or gives, in the
/// program's order.
pub struct OnDevice<B> {
    /// The buffers.
    pub buffers: Vec<B>,
}

/// An execution that the plugin took.
pub struct CallTaken<B, E> {
    /// What each device gives.
    pub outputs: Vec<OnDevice<B>>,
    /// One event for each device.
    pub done: Vec<E>,
}

/// **The number of a format, and the bytes of one element of it**, as `ArrayKind` has them: the
/// cases of a plan's element formats in their order, by their names.
#[verifier::opaque]
pub open spec fn number_of(t: BufferType) -> (nat, nat) {
    match t {
        BufferType::Pred => (0, 1),
        BufferType::S8 => (1, 1),
        BufferType::S32 => (2, 4),
        BufferType::S64 => (3, 8),
        BufferType::U8 => (4, 1),
        BufferType::U16 => (5, 2),
        BufferType::U32 => (6, 4),
        BufferType::F8E4M3Fn => (7, 1),
        BufferType::Bf16 => (8, 2),
        BufferType::F16 => (9, 2),
        BufferType::F32 => (10, 4),
    }
}

/// No two formats have one number. So a promise about the kind of an array says its format.
proof fn a_number_is_of_one_format(a: BufferType, b: BufferType)
    requires
        number_of(a).0 == number_of(b).0,
    ensures
        a == b,
{
    reveal(number_of);
}

/// What a dense array of this format and these lengths is.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn array_of(t: BufferType, dims: Seq<i64>) -> ArrayKind {
    ArrayKind {
        element: number_of(t).0,
        width: number_of(t).1,
        dims: dims.map_values(|n: i64| n as nat),
    }
}

/// What the buffers of each device hold. **The arrays of device number `c` of the program are said
/// to lie on chip `c`**, whatever that device's place in the client's list is.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn chips_hold<B: HoldsBytes>(all: Seq<OnDevice<B>>) -> Seq<ChipLists> {
    Seq::new(
        all.len(),
        |c: int|
            ChipLists {
                arrays: all[c].buffers@.map_values(|b: B| ChipBytes { chip: c, ..b.holds() }),
            },
    )
}

/// The same of buffers that are lent for a call.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn lent<B: HoldsBytes>(all: Seq<OnDevice<&B>>) -> Seq<ChipLists> {
    Seq::new(
        all.len(),
        |c: int|
            ChipLists {
                arrays: all[c].buffers@.map_values(|b: &B| ChipBytes { chip: c, ..b.holds() }),
            },
    )
}

/// **Row `c` of a program's devices is its replica `c`**, for each row, and there is one partition.
/// The program's own text names a chip by its replica, and the lists of arguments and results go by
/// the rows.
#[verifier::opaque]
pub open spec fn rows_are_replicas(ids: Seq<LogicalId>, devices: int) -> bool {
    &&& ids.len() == devices
    &&& forall|c: int|
        0 <= c < ids.len() ==> (#[trigger] ids[c]).replica == c && ids[c].partition == 0
}

/// Every device of a program of `devices` devices told that its part of call `call` is over.
#[verifier::opaque]
pub open spec fn all_over(calls: Seq<LibraryCall>, call: int, devices: int) -> bool {
    forall|c: int| 0 <= c < devices ==> #[trigger] calls.contains(LibraryCall::Over(call, c))
}

/// Each result lies on its device, is of the program's kind and is as long.
#[verifier::opaque]
pub open spec fn results_are<B: HoldsBytes>(
    all: Seq<OnDevice<B>>,
    places: Seq<int>,
    kinds: Seq<ArrayKind>,
) -> bool {
    forall|c: int, i: int|
        0 <= c < all.len() && 0 <= c < places.len() && 0 <= i < all[c].buffers@.len() && 0 <= i
            < kinds.len() ==> {
            let b = #[trigger] all[c].buffers@[i];
            b.holds().chip == places[c] && b.holds().kind == kinds[i] && b.holds().bytes.len()
                == size_of(kinds[i])
        }
}

/// **The calls of the plugin that a driver uses.** A method that takes `&self` adds nothing to the
/// list of calls.
pub trait PluginCalls: Sized + Send + 'static {
    /// A loaded program.
    type Program: Send + 'static;

    /// A buffer on one device.
    type Buffer: HoldsBytes + Send + 'static;

    /// Something that ends.
    type Event: Send + 'static;

    /// Host memory that a read-back fills.
    type Reading: Send + 'static;

    /// Every call that began something, or may have, and every end that was told. A copy that gave
    /// an error is in it as one that may have begun.
    spec fn calls(&self) -> Seq<LibraryCall>;

    /// **Which client this is.** No two clients of a process have the same number, open or closed,
    /// and no call changes a client's. An object of one client is never handed to a call of
    /// another: closing frees the client, and its objects are of no use then.
    spec fn client(&self) -> int;

    /// **What a compiled file does**: with these arguments, device by device, it may give these
    /// results. A file is named by its SHA-256.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool;

    /// What the program of a file takes on each device. No call tells it: `optimized` gives the
    /// compiler's own form, which has it.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind>;

    /// The digest of the file that a program was loaded from.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file(p: &Self::Program) -> Seq<u8>;

    /// The client that loaded a program.
    spec fn client_of_program(p: &Self::Program) -> int;

    /// The places of the devices that a program runs on, row by row.
    spec fn places(p: &Self::Program) -> Seq<int>;

    /// Which replica and partition each row is.
    spec fn replicas(p: &Self::Program) -> Seq<LogicalId>;

    /// What a program gives on each device.
    spec fn output_kinds(p: &Self::Program) -> Seq<ArrayKind>;

    /// The client that a buffer is of.
    spec fn client_of(b: &Self::Buffer) -> int;

    /// The call that brought a buffer to its device.
    spec fn brought_at(b: &Self::Buffer) -> int;

    /// The client whose call an event tells of.
    spec fn made_by(e: &Self::Event) -> int;

    /// The call whose part an event is, and the device's number in the program's order.
    spec fn part(e: &Self::Event) -> (int, int);

    /// The client that fills a reading.
    spec fn read_on(r: &Self::Reading) -> int;

    /// The call that fills a reading.
    spec fn read_by(r: &Self::Reading) -> int;

    /// No call: the client's number.
    fn number(&self) -> (r: u64)
        ensures
            r == self.client(),
    ;

    /// The library's word for the kind of its device `id`. An id is one device's.
    /// [header: "IDs are unique among devices of this type"]
    spec fn kind_of(&self, id: i32) -> Seq<char>;

    /// `PJRT_Client_AddressableDevices` and what describes a device: its kind is
    /// `PJRT_DeviceDescription_Kind`, "a vendor-dependent string that uniquely identifies the kind
    /// of device". [header; measured: a v5e chip says "TPU v5 lite"] Nothing is promised of the
    /// rest.
    fn devices(&self) -> (r: Result<Vec<PjrtDevice>, PjrtError>)
        ensures
            r matches Ok(v) ==> forall|i: int|
                0 <= i < v@.len() ==> (#[trigger] v@[i]).kind@ == self.kind_of(v@[i].id),
    ;

    /// `PJRT_Executable_DeserializeAndLoad`. The program is that of the bytes. [measured: a cut
    /// file and one with a turned bit are refused; the file's SHA-256 was compared before]
    fn load(&self, bytes: &[u8]) -> (r: Result<Self::Program, PjrtError>)
        ensures
            r matches Ok(p) ==> Self::file(&p) == spec_sha256(bytes@) && Self::client_of_program(&p)
                == self.client(),
    ;

    /// `PJRT_LoadedExecutable_AddressableDevices`: "a list of devices this executable will run on"
    /// \[header\]. Row `c` of the arguments and results goes to entry `c` of it [measured, eight
    /// chips in the client's own order and in the opposite one].
    fn runs_on(&self, program: &Self::Program) -> (r: Result<Vec<usize>, PjrtError>)
        requires
            Self::client_of_program(program) == self.client(),
        ensures
            r matches Ok(v) ==> v@.map_values(|n: usize| n as int) == Self::places(program),
    ;

    /// `PJRT_LoadedExecutable_AddressableDeviceLogicalIds`: "a list of logical device ids this
    /// executable will run on" \[header\], in the order of the devices [measured, eight chips in
    /// the client's own order and in the opposite one: the program itself gave the same replica on
    /// each row].
    fn logical_ids(&self, program: &Self::Program) -> (r: Result<Vec<LogicalId>, PjrtError>)
        requires
            Self::client_of_program(program) == self.client(),
        ensures
            r matches Ok(v) ==> v@ == Self::replicas(program),
    ;

    /// `PJRT_Executable_OutputElementTypes` and `_OutputDimensions`. \[header\]
    fn outputs(&self, program: &Self::Program) -> (r: Result<Vec<OutputType>, PjrtError>)
        requires
            Self::client_of_program(program) == self.client(),
        ensures
            r matches Ok(v) ==> v@.map_values(|t: OutputType| array_of(t.element, t.dims@))
                == Self::output_kinds(program),
    ;

    /// `PJRT_Executable_OptimizedProgram`: the format's name and the bytes. It promises nothing:
    /// whoever reads it may refuse a program by it.
    fn optimized(&self, program: &Self::Program) -> Result<(String, Vec<u8>), PjrtError>
        requires
            Self::client_of_program(program) == self.client(),
    ;

    /// `PJRT_Layouts_PJRT_Executable_GetParameterLayouts` and `.._GetOutputLayouts`: how the
    /// program takes its arguments and gives its results on the device, in the library's own words,
    /// each list in the program's order. It promises nothing: whoever compares them may refuse a
    /// program by it.
    fn layouts(&self, program: &Self::Program) -> Result<(Vec<String>, Vec<String>), PjrtError>
        requires
            Self::client_of_program(program) == self.client(),
    ;

    /// `PJRT_Layouts_PJRT_Client_GetDefaultLayout`: how an array of these elements and lengths lies
    /// on the device that `bring` sends, which names no layout, in the same words. It promises
    /// nothing.
    fn host_layout(&self, element: BufferType, dims: &[i64]) -> Result<String, PjrtError>
        requires
            forall|i: int| 0 <= i < dims@.len() ==> 0 <= #[trigger] dims@[i],
    ;

    /// `PJRT_LoadedExecutable_Destroy`. It promises nothing.
    fn unload(&self, program: Self::Program) -> Result<(), PjrtError>
        requires
            Self::client_of_program(&program) == self.client(),
    ;

    /// `PJRT_Client_BufferFromHostBuffer`, dense and row-major \[header\]. The bytes stay in host
    /// memory until the plugin has done with them. **The plugin is not told how many bytes there
    /// are, and would read past the end** \[header\]: the caller shows the number, and the binding
    /// refuses another one before the call.
    ///
    /// The bytes are on the device once the event of `arrival` is over without an error. If the
    /// copy fails, no call that takes the buffer is over without an error [not shown]. That what
    /// comes is bit for bit what was sent was measured for BF16, U16, F32 and U32, and seen for
    /// small numbers of S32; of the other formats it is not shown. A truth value is 0 or 1, and
    /// nobody says what becomes of another byte.
    ///
    /// An error does not say that nothing began \[header\].
    fn bring(
        &mut self,
        device: usize,
        bytes: Arc<Vec<u8>>,
        element: BufferType,
        dims: &[i64],
    ) -> (r: Result<Self::Buffer, PjrtError>)
        requires
            forall|i: int| 0 <= i < dims@.len() ==> 0 <= #[trigger] dims@[i],
            bytes@.len() == size_of(array_of(element, dims@)),
            element is Pred ==> forall|i: int| 0 <= i < bytes@.len() ==> #[trigger] bytes@[i] <= 1,
        ensures
            final(self).client() == old(self).client(),
            r matches Ok(b) ==> b.holds() == (ChipBytes {
                chip: device as int,
                kind: array_of(element, dims@),
                bytes: bytes@,
            }) && final(self).calls() == old(self).calls().push(LibraryCall::Brought(b.holds())),
            r matches Ok(b) ==> Self::client_of(&b) == old(self).client() && Self::brought_at(&b)
                == old(self).calls().len(),
            r is Err ==> final(self).calls() == old(self).calls().push(LibraryCall::MayHaveBegun),
    ;

    /// `PJRT_Buffer_ReadyEvent`, of a buffer that was brought: "an event that is triggered when
    /// either of the following happens: the data in the PJRT_Buffer becomes ready, or an error has
    /// occurred" \[header\].
    ///
    /// **It is not the event `done_with_host_buffer` of `bring`**, which says "when it's safe to
    /// free `data`" \[header\]: the host's memory is free then, and the bytes may still be on their
    /// way, or lost. That one stays in the binding. Of a buffer that an execution took for good the
    /// event tells an error at once \[header\]. Each call gives an event of its own.
    fn arrival(&self, buffer: &Self::Buffer) -> (r: Result<Self::Event, PjrtError>)
        requires
            Self::client_of(buffer) == self.client(),
            0 <= Self::brought_at(buffer) < self.calls().len(),
            self.calls()[Self::brought_at(buffer)] is Brought,
        ensures
            r matches Ok(e) ==> Self::made_by(&e) == self.client() && Self::part(&e) == (
                Self::brought_at(buffer),
                0int,
            ),
    ;

    /// `PJRT_Buffer_IsDeleted`. It promises nothing: the header says it of a deleted buffer alone,
    /// and not of one that an execution took. A driver that asks finds a fault early.
    fn is_deleted(&self, buffer: &Self::Buffer) -> Result<bool, PjrtError>
        requires
            Self::client_of(buffer) == self.client(),
    ;

    /// `PJRT_Buffer_Destroy`. "The device memory will be freed when all async operations using the
    /// buffer have completed" \[header\]. Whoever has the buffer gives it up here, so nothing is to
    /// be promised.
    fn destroy_buffer(&self, buffer: Self::Buffer) -> Result<(), PjrtError>
        requires
            Self::client_of(&buffer) == self.client(),
    ;

    /// `PJRT_Buffer_ToHostBuffer`, dense and row-major \[header\]. The host gets what the buffer
    /// held at this call [measured, 10 of 10, also when it was given away or destroyed meanwhile].
    /// Of a buffer that an execution took for good BEFORE this call, the call is an error
    /// \[measured\], so nothing is promised of what it held. The error may come by the event alone.
    /// An error of the call does not say that nothing began \[header\].
    fn read(&mut self, buffer: &Self::Buffer) -> (r: Result<
        (Self::Reading, Self::Event),
        PjrtError,
    >)
        requires
            Self::client_of(buffer) == old(self).client(),
        ensures
            final(self).client() == old(self).client(),
            r matches Ok(x) ==> {
                &&& Self::read_on(&x.0) == old(self).client() && Self::made_by(&x.1) == old(
                    self,
                ).client()
                &&& Self::read_by(&x.0) == old(self).calls().len() && Self::part(&x.1) == (
                    old(self).calls().len() as int,
                    0int,
                )
                &&& final(self).calls() == old(self).calls().push(
                    LibraryCall::BeganRead(buffer.holds()),
                )
            },
            r is Err ==> final(self).calls() == old(self).calls().push(LibraryCall::MayHaveBegun),
    ;

    /// No call: the memory that a read-back filled. It is asked for only once the read is over.
    fn bytes(&self, reading: Self::Reading) -> (r: Result<Vec<u8>, PjrtError>)
        requires
            Self::read_on(&reading) == self.client(),
            all_over(self.calls(), Self::read_by(&reading), 1),
        ensures
            r matches Ok(v) ==> (self.calls()[Self::read_by(
                &reading,
            )] matches LibraryCall::BeganRead(array) && v@ == array.bytes),
    ;

    /// `PJRT_LoadedExecutable_Execute`, with the places of the arguments that it may not take for
    /// good. The buffers have to lie on the program's devices.
    ///
    /// **It takes a buffer of another kind with as many bytes without a word**
    /// [measured: F32 for S32], and nothing is said of what it does then. A buffer that an earlier
    /// execution took for good makes it an error [measured, code 3], and so does one that the
    /// program takes for good at one place and gets at another place too [measured, code 3]. It
    /// does not say which buffers it took: it may take one that is only lent, unless `keep` names
    /// it \[header\], and the next call that is given it is an error then. An error says nothing of
    /// what ran [measured of its own checks alone]. A buffer that an earlier execution only reads,
    /// and that this one takes for good, is not written before the earlier one has read it
    /// [measured with calls from C++: the earlier one read the buffer at its very end, the later
    /// one was sent while it ran and wrote in place, and the old bytes were read in 300 of 300
    /// rounds on one chip and in 1,600 of 1,600 on eight, a round on each chip counted once. It
    /// does not show whether the plugin waits for the buffer, or the chip runs programs in the
    /// order in which they were sent].
    fn execute(
        &mut self,
        program: &Self::Program,
        inputs: Vec<OnDevice<&Self::Buffer>>,
        keep: &[i64],
    ) -> (r: Result<CallTaken<Self::Buffer, Self::Event>, PjrtError>)
        requires
            Self::client_of_program(program) == old(self).client(),
            inputs@.len() == Self::places(program).len(),
            rows_are_replicas(Self::replicas(program), inputs@.len() as int),
            forall|c: int, i: int|
                0 <= c < inputs@.len() && 0 <= i < inputs@[c].buffers@.len() ==> (
                #[trigger] inputs@[c].buffers@[i]).holds().chip == Self::places(program)[c]
                    && Self::client_of(inputs@[c].buffers@[i]) == old(self).client(),
        ensures
            final(self).client() == old(self).client(),
            r matches Ok(t) ==> {
                &&& final(self).calls() == old(self).calls().push(
                    LibraryCall::Executed(
                        Self::file(program),
                        RanLists { takes: lent(inputs@), gives: chips_hold(t.outputs@) },
                    ),
                )
                // What a result is comes from the output types and lengths [header]. The lists of
                // `outputs` and `done` have the lengths that the binding gave them. The driver
                // counts them.
                &&& results_are(t.outputs@, Self::places(program), Self::output_kinds(program))
                &&& forall|c: int, i: int|
                    0 <= c < t.outputs@.len() && 0 <= i < t.outputs@[c].buffers@.len()
                        ==> Self::client_of(#[trigger] &t.outputs@[c].buffers@[i]) == old(
                        self,
                    ).client()
                &&& forall|c: int|
                    #![trigger t.done@[c]]
                    0 <= c < t.done@.len() ==> Self::made_by(&t.done@[c]) == old(self).client()
                        && Self::part(&t.done@[c]) == (old(self).calls().len() as int, c)
            },
            r is Err ==> final(self).calls() == old(self).calls().push(
                LibraryCall::MayHaveExecuted,
            ),
    ;

    /// `PJRT_Event_IsReady` and `_Error`. It does not wait, and promises what `wait` does.
    fn ready(&mut self, event: &Self::Event) -> (r: Result<bool, PjrtError>)
        requires
            Self::made_by(event) == old(self).client(),
        ensures
            final(self).client() == old(self).client(),
            r matches Ok(true) ==> final(self).calls() == old(self).calls().push(
                LibraryCall::Over(Self::part(event).0, Self::part(event).1),
            ),
            !(r matches Ok(true)) ==> final(self).calls() == old(self).calls(),
    ;

    /// `PJRT_Event_OnReady`, for a limit. `true`: this device's part is over, without an error:
    /// "each `PJRT_Event` will become ready once the corresponding device execution is complete"
    /// [header; not shown of an execution]. A failed part gives an error. `false`: the limit
    /// passed.
    fn wait(&mut self, event: &Self::Event, limit: Duration) -> (r: Result<bool, PjrtError>)
        requires
            Self::made_by(event) == old(self).client(),
        ensures
            final(self).client() == old(self).client(),
            r matches Ok(true) ==> final(self).calls() == old(self).calls().push(
                LibraryCall::Over(Self::part(event).0, Self::part(event).1),
            ),
            !(r matches Ok(true)) ==> final(self).calls() == old(self).calls(),
    ;

    /// `PJRT_Event_Destroy`. What the event tells of goes on. It promises nothing.
    fn forget(event: Self::Event) -> Result<(), PjrtError>;

    /// `PJRT_Client_Destroy`: "shuts down and frees `client`" \[header\]. It does not say that
    /// nothing runs any more, so nothing is promised.
    fn close(self) -> Result<(), PjrtError>;

    /// **The one sentence about programs.** An execution whose every part is over did what its file
    /// does, if the arrays that it was given are of the kinds that the file takes. The caller shows
    /// that each part is over.
    ///
    /// **Believed with it**: that the arrays lie in the memory that the file takes, and have the
    /// layout on the device that it takes. The plugin takes any array of the right size there
    /// without a word [measured of lengths and formats]. The layouts are compared at load, by the
    /// library's own words for both, and not proved: the driver refuses a program of which the
    /// plugin tells another layout for an argument or a result than for an array of that type and
    /// lengths from the host, or tells none. The results are asked too since the next program takes
    /// them without the host: both lie as the host's array does, so they lie alike.
    proof fn an_execution_did_what_its_file_does(&self, call: int)
        requires
            0 <= call < self.calls().len(),
            self.calls()[call] is Executed,
            all_over(self.calls(), call, self.calls()[call]->Executed_1.takes.len() as int),
        ensures
            are_of(
                self.calls()[call]->Executed_1.takes,
                Self::file_takes(self.calls()[call]->Executed_0),
            ) ==> Self::file_ran(self.calls()[call]->Executed_0, self.calls()[call]->Executed_1),
    ;
}

// ---------------------------------------------------------------- The binding itself
/// The binding of the PJRT C interface. **Its client is its own**: nobody else has it, so no call
/// reaches it that is not in the list.
pub struct Pjrt {
    client: PjrtClient,
    /// Its number among the clients of the process.
    number: u64,
}

impl Pjrt {
    /// `PJRT_Client_Create`, which takes the devices for this process. It is the one way to a
    /// `Pjrt`, so a client that has worked for somebody else is never taken for one that did
    /// nothing yet.
    #[verifier::external_body]
    pub fn open(plugin: Plugin) -> (r: Result<Pjrt, PjrtError>)
        ensures
            r matches Ok(p) ==> p.calls().len() == 0,
    {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let client = PjrtClient::create(plugin, &[])?;
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        Ok(Pjrt { client, number })
    }
}

impl HoldsBytes for Buffer {
    uninterp spec fn holds(&self) -> ChipBytes;
}

impl PluginCalls for Pjrt {
    type Program = Executable;

    type Buffer = Buffer;

    type Event = PjrtEvent;

    type Reading = PjrtReading;

    uninterp spec fn calls(&self) -> Seq<LibraryCall>;

    uninterp spec fn client(&self) -> int;

    uninterp spec fn kind_of(&self, id: i32) -> Seq<char>;

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    uninterp spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool;

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    uninterp spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind>;

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    uninterp spec fn file(p: &Executable) -> Seq<u8>;

    uninterp spec fn client_of_program(p: &Executable) -> int;

    uninterp spec fn places(p: &Executable) -> Seq<int>;

    uninterp spec fn replicas(p: &Executable) -> Seq<LogicalId>;

    uninterp spec fn output_kinds(p: &Executable) -> Seq<ArrayKind>;

    uninterp spec fn client_of(b: &Buffer) -> int;

    uninterp spec fn brought_at(b: &Buffer) -> int;

    uninterp spec fn made_by(e: &PjrtEvent) -> int;

    uninterp spec fn part(e: &PjrtEvent) -> (int, int);

    uninterp spec fn read_on(r: &PjrtReading) -> int;

    uninterp spec fn read_by(r: &PjrtReading) -> int;

    #[verifier::external_body]
    fn number(&self) -> u64 {
        self.number
    }

    #[verifier::external_body]
    fn devices(&self) -> Result<Vec<PjrtDevice>, PjrtError> {
        self.client.devices()
    }

    #[verifier::external_body]
    fn load(&self, bytes: &[u8]) -> Result<Executable, PjrtError> {
        self.client.load(bytes)
    }

    #[verifier::external_body]
    fn runs_on(&self, program: &Executable) -> Result<Vec<usize>, PjrtError> {
        program.devices()
    }

    #[verifier::external_body]
    fn logical_ids(&self, program: &Executable) -> Result<Vec<LogicalId>, PjrtError> {
        program.logical_ids()
    }

    #[verifier::external_body]
    fn outputs(&self, program: &Executable) -> Result<Vec<OutputType>, PjrtError> {
        program.outputs()
    }

    #[verifier::external_body]
    fn optimized(&self, program: &Executable) -> Result<(String, Vec<u8>), PjrtError> {
        program.optimized()
    }

    #[verifier::external_body]
    fn layouts(&self, program: &Executable) -> Result<(Vec<String>, Vec<String>), PjrtError> {
        program.layouts()
    }

    #[verifier::external_body]
    fn host_layout(&self, element: BufferType, dims: &[i64]) -> Result<String, PjrtError> {
        self.client.host_layout(element, dims)
    }

    #[verifier::external_body]
    fn unload(&self, program: Executable) -> Result<(), PjrtError> {
        program.destroy()
    }

    #[verifier::external_body]
    fn bring(
        &mut self,
        device: usize,
        bytes: Arc<Vec<u8>>,
        element: BufferType,
        dims: &[i64],
    ) -> Result<Buffer, PjrtError> {
        Buffer::from_host(&self.client, device, bytes, element, dims)
    }

    #[verifier::external_body]
    fn arrival(&self, buffer: &Buffer) -> Result<PjrtEvent, PjrtError> {
        buffer.arrival()
    }

    #[verifier::external_body]
    fn is_deleted(&self, buffer: &Buffer) -> Result<bool, PjrtError> {
        buffer.is_deleted()
    }

    #[verifier::external_body]
    fn destroy_buffer(&self, buffer: Buffer) -> Result<(), PjrtError> {
        buffer.destroy()
    }

    #[verifier::external_body]
    fn read(&mut self, buffer: &Buffer) -> Result<(PjrtReading, PjrtEvent), PjrtError> {
        buffer.read()
    }

    #[verifier::external_body]
    fn bytes(&self, reading: PjrtReading) -> Result<Vec<u8>, PjrtError> {
        reading.into_bytes()
    }

    #[verifier::external_body]
    fn execute(
        &mut self,
        program: &Executable,
        inputs: Vec<OnDevice<&Buffer>>,
        keep: &[i64],
    ) -> Result<CallTaken<Buffer, PjrtEvent>, PjrtError> {
        program.execute(&inputs, keep)
    }

    #[verifier::external_body]
    fn ready(&mut self, event: &PjrtEvent) -> Result<bool, PjrtError> {
        event.ready()
    }

    #[verifier::external_body]
    fn wait(&mut self, event: &PjrtEvent, limit: Duration) -> Result<bool, PjrtError> {
        event.wait(limit)
    }

    #[verifier::external_body]
    fn forget(event: PjrtEvent) -> Result<(), PjrtError> {
        event.destroy()
    }

    #[verifier::external_body]
    fn close(self) -> Result<(), PjrtError> {
        self.client.close()
    }

    #[verifier::external_body]
    proof fn an_execution_did_what_its_file_does(&self, call: int) {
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
    use coral_backend_compiled_model::calls::{ChipBytes, RanLists};
    use vstd::prelude::*;

    verus! {

/// One call that the plugin got.
pub ghost enum LibraryCall {
    /// Bytes were brought to the device at place `chip`.
    Brought(ChipBytes),
    /// A program was executed: its file's digest, and what each of its devices got and gave.
    Executed(Seq<u8>, RanLists),
    /// The execute call gave an error.
    MayHaveExecuted,
    /// A copy to a device or from one gave an error. It may have begun, and nobody has its object.
    MayHaveBegun,
    /// A copy to the host was begun.
    BeganRead(ChipBytes),
    /// Device `.1` of the program told that its part of call `.0` is over, without an error. Of a
    /// read: 0.
    Over(int, int),
}

} // verus!
}

/// What Verus is told of the binding's types: the plain ones as they are, the objects opaque.
mod known {
    #![cfg_attr(
        not(verus_keep_ghost),
        allow(dead_code, reason = "type specifications, read by Verus only")
    )]
    use crate::client::{Executable, LogicalId, OutputType, PjrtClient, PjrtDevice, Plugin};
    use crate::exec::{Buffer, PjrtEvent, PjrtReading};
    use crate::{BufferType, PjrtError};
    use vstd::prelude::*;

    verus! {

/// What a `LogicalId` is, for Verus.
#[verifier::external_type_specification]
pub struct ExLogicalId(LogicalId);

/// What a `BufferType` is, for Verus.
#[verifier::external_type_specification]
pub struct ExBufferType(BufferType);

/// What a `PjrtError` is, for Verus.
#[verifier::external_type_specification]
pub struct ExPjrtError(PjrtError);

/// What an `OutputType` is, for Verus.
#[verifier::external_type_specification]
pub struct ExOutputType(OutputType);

/// What a `PjrtDevice` is, for Verus.
#[verifier::external_type_specification]
pub struct ExPjrtDevice(PjrtDevice);

/// The plugin, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExPlugin(Plugin);

/// The client, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExPjrtClient(PjrtClient);

/// A program, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExExecutable(Executable);

/// A buffer, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExBuffer(Buffer);

/// An event, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExPjrtEvent(PjrtEvent);

/// A read-back, opaque.
#[verifier::external_type_specification]
#[verifier::external_body]
pub struct ExPjrtReading(PjrtReading);

} // verus!
}
