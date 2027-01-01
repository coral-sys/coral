//! **How a handle begins and ends.**
use super::memory::{HearsSent, RangeContents, HOST_KEEPS};
#[cfg(verus_keep_ghost)]
use super::programs::given_files;
use super::programs::Programs;
use super::words::{by_the_driver, LastWords};
use super::slots::HostSlots;
#[cfg(verus_keep_ghost)]
use super::slots::lemma_nothing_given;
#[cfg(verus_keep_ghost)]
use super::line::TicketNote;
use super::{CompiledDevice, ProgramFile};
use coral_backend_compiled_fit::data::has_ports;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::ported;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::DriverError;
use crate::own::{refusal, DeviceOwner, OwnerLimits, OwnerRefusal, Watch, WatchThread};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::laid_at;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::same_on;
use coral_backend_compiled_records::device_story::DeviceStory;
use coral_backend_compiled_model::calls::ProgramData;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::{one_text_one_program, table_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copies_carry_on, is_device, Backend};
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind};
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkPermit, MarkUnusable, OpensEager};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{device_checked, host_set, opened_new};
use coral_runtime_plugin::plugin::open::{DeviceOpenRefused, HeldWhy, RegisteredDevice};
use coral_runtime_submission::registration::DeviceRegistration;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::SessionId;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::map::GhostMapAuth;

verus! {

/// **The digest of this device's copy launch**, for the plan builder's copy contracts. It is a name
/// and not the digest of a file: the copy is a call of the driver. Its bytes spell "coral compiled
/// device copy", with zeros behind.
pub const COPY_DIGEST: [u8; 32] = [
    99u8,
    111,
    114,
    97,
    108,
    32,
    99,
    111,
    109,
    112,
    105,
    108,
    101,
    100,
    32,
    100,
    101,
    118,
    105,
    99,
    101,
    32,
    99,
    111,
    112,
    121,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// The `code` of an opening that this device refused. The words are in its `file`.
pub const REFUSED: i32 = -1;

/// **What the start's check showed of a handle's device**, as the handle keeps it from its opening
/// on: the deployment, the home host and the session.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read only by specifications"))]
pub(super) ghost struct Born {
    /// The deployment.
    pub(super) d: Deployment,
    /// The home host.
    pub(super) home: DeviceId,
    /// The session.
    pub(super) sid: SessionId,
}

impl Born {
    /// Every copy on device `dev` carries this device's copy digest, `dev` is a device of the
    /// deployment, and the home host is a host of it.
    #[verifier::opaque]
    pub(super) closed spec fn right(self, dev: DeviceId) -> bool {
        &&& copies_carry_on(self.d, dev, COPY_DIGEST@)
        &&& is_device(self.d, dev)
        &&& is_host(self.d.devices, self.home)
    }

    /// What a registration says is what a handle keeps.
    pub(super) proof fn lemma_checked<B: Backend>(self, at: u64, home: u64, target: Seq<char>)
        requires
            device_checked::<B>(self.d, at, home, target),
            self.home == DeviceId(home as nat),
            B::copy_code() == COPY_DIGEST@,
        ensures
            self.right(DeviceId(at as nat)),
    {
        reveal(device_checked);
        reveal(Born::right);
    }

    /// What the trait's `opened` tells of it.
    pub(super) proof fn lemma_opened(self, dev: DeviceId)
        requires
            self.right(dev),
        ensures
            copies_carry_on(self.d, dev, COPY_DIGEST@),
            is_device(self.d, dev),
            is_host(self.d.devices, self.home),
            host_set(self.d).contains(self.home),
            forall|x: DeviceId| #[trigger]
                host_set(self.d).contains(x) ==> is_host(self.d.devices, x),
    {
        reveal(Born::right);
        reveal(host_set);
    }
}

/// The copy digest as a list.
pub(super) fn copy_digest() -> (c: Vec<u8>)
    ensures
        c@ == COPY_DIGEST@,
{
    let all = COPY_DIGEST;
    let mut c: Vec<u8> = Vec::with_capacity(32);
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            all@ == COPY_DIGEST@,
            c@ == all@.take(i as int),
        decreases 32 - i,
    {
        c.push(all[i]);
        i += 1;
        assert(c@ =~= all@.take(i as int));
    }
    assert(c@ =~= all@);
    c
}

/// The number of the next handle of this process. Each has another one.
exec static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

/// The number of a new handle. No proof rests on two of them being different.
fn new_handle() -> u64 {
    NEXT_HANDLE.fetch_add(1, Ordering::Relaxed)
}

/// What a close of the driver says.
fn at_rest(closed: Result<(), DriverError>) -> Result<(), Fault> {
    match closed {
        Ok(()) => Ok(()),
        Err(why) => Err(Fault::driver(FaultKind::Device, why.code)),
    }
}

/// A refused opening, in words, and how the driver closed after it.
fn not_opened(why: String, closed: Result<(), DriverError>) -> DeviceOpenRefused {
    DeviceOpenRefused {
        code: REFUSED,
        file: Some(why),
        held: match at_rest(closed) {
            Ok(()) => None,
            Err(fault) => Some(HeldWhy::Failed(Some(fault))),
        },
    }
}

/// The words of a refusal, for the operator.
fn words_of_owner(why: &OwnerRefusal) -> String {
    why.to_string()
}

/// The operator's words for a program that the claim does not speak of.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNCOVERED: &'static str =
    "a program has a value that is cut over the chips inside it, or a result that lies on several chips";

/// Each of these programs has a port for each of its values: the claim speaks of it.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
#[verifier::opaque]
pub open spec fn all_ported(files: Seq<(ProgramWire, Seq<u8>)>) -> bool {
    forall|k: int| 0 <= k < files.len() ==> ported((#[trigger] files[k]).0)
}

/// A watch by these limits. **By its trait and not by its type**: what a watch does is plain Rust,
/// and checked code gets there through the trait alone.
fn watch_by<W: Watch>(limits: OwnerLimits) -> Option<W> {
    W::start(limits)
}

/// Whether the claim speaks of each of these programs.
fn covers_all(files: &[ProgramFile]) -> (r: bool)
    ensures
        r <==> forall|k: int| 0 <= k < files@.len() ==> ported((#[trigger] files@[k]).wire),
{
    let mut i: usize = 0;
    while i < files.len()
        invariant
            i <= files@.len(),
            forall|k: int| 0 <= k < i ==> ported((#[trigger] files@[k]).wire),
        decreases files@.len() - i,
    {
        if !has_ports(&files[i].wire) {
            assert(!ported(files@[i as int].wire));
            return false;
        }
        i += 1;
    }
    true
}

/// **The device, ready to open**: the driver of all its chips, and every program that a plan may
/// launch. `EagerOpener { opener }` is what a target gives to the start.
///
/// Its driver has got no call yet: nobody could write down what it did before. Its `open` refuses a
/// program of which the claim does not speak ([`UNCOVERED`]).
#[verifier::reject_recursive_types(D)]
pub struct CompiledOpener<D: ProgramDriver> {
    /// The driver, already open.
    driver: D,
    /// The programs, each text once.
    programs: Vec<ProgramFile>,
    /// The limits of steps in flight and of waits.
    limits: OwnerLimits,
    /// A copy with fewer bytes stays on the host though the chips have all of it.
    keeps: u64,
    /// Who hears what was sent to the chips before the first launch.
    hears: Option<Box<dyn HearsSent>>,
}

impl<D: ProgramDriver> CompiledOpener<D> {
    /// The driver got no call.
    #[verifier::type_invariant]
    closed spec fn unused(&self) -> bool {
        self.driver.calls().len() == 0
    }

    /// Its programs, as [`given_files`] names them.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub closed spec fn files(&self) -> Seq<(ProgramWire, Seq<u8>)> {
        given_files(self.programs@)
    }

    /// The driver, open and without a call yet, and every program of the device, each text once.
    pub fn new(driver: D, programs: Vec<ProgramFile>, limits: OwnerLimits) -> (r: Self)
        requires
            driver.calls().len() == 0,
        ensures
            r.files() == given_files(programs@),
    {
        CompiledOpener { driver, programs, limits, keeps: HOST_KEEPS, hears: None }
    }

    /// The same, and `hears` is told once which weights went to the chips before the first launch.
    /// A copy with fewer than `keeps` bytes stays on the host, whatever took it.
    pub fn telling(self, hears: Box<dyn HearsSent>, keeps: u64) -> (r: Self)
        ensures
            r.files() == self.files(),
    {
        proof {
            use_type_invariant(&self);
        }
        let CompiledOpener { driver, programs, limits, .. } = self;
        CompiledOpener { driver, programs, limits, keeps, hears: Some(hears) }
    }
}

/// What the opener says of the weights that go to the chips before the first launch.
struct Sends {
    keeps: u64,
    hears: Option<Box<dyn HearsSent>>,
}

/// The handle over an owner that did nothing yet but load its programs, with the records of a
/// registration.
///
/// `table` is what its story says of its programs. **Only a story that has the programs' own table
/// speaks of them, and only of programs that the claim covers**: with any other, nothing is
/// promised of the handle.
fn begun_handle<D: ProgramDriver>(
    owner: DeviceOwner<D>,
    programs: Programs,
    sends: Sends,
    row: DeviceRegistration,
    born: Ghost<Born>,
    table: Ghost<Seq<ProgramData>>,
) -> (d: CompiledDevice<D>)
    requires
        owner.wf() && owner.view().live && owner.view().calls.len() == 0,
        programs.wf(owner.view()) && table_taken(table@),
    ensures
        table@ == programs.table() && programs.covered() && born@.sid == row.sid() && born@.right(
            DeviceId(row.at() as nat),
        ) ==> {
            &&& d.handle_wf() && d.files() == programs.files()
            &&& forall|home: u64|
                born@.home == DeviceId(home as nat) ==> #[trigger] opened_new(
                    d.hv(),
                    born@.d,
                    row.at(),
                    home,
                    born@.sid,
                    IMap::empty(),
                )
        },
{
    let number = row.device_id();
    let ghost dev = DeviceId(number as nat);
    let tracked (notes, _none) = GhostMapAuth::<nat, TicketNote>::new(Map::empty());
    let ((log, captures, grants, in_flight), mark) = row.into_marked_records(Ghost(notes.id()));
    proof {
        lemma_nothing_given(dev);
        owner.lemma_calls();
        programs.lemma_kept(owner.view());
    }
    let mut memory = RangeContents::new(Ghost(dev));
    let ghost bare = memory;
    memory.sends_by(sends.keeps, sends.hears);
    proof {
        assert(bare.wf(owner.view(), dev));
    }
    let ghost start = memory.told().laid;
    let story = DeviceStory::new(owner, log, Ghost(start), table);
    proof {
        let (book, calls) = (story.book(), story.calls());
        assert(calls.take(calls.len() as int) =~= calls);
        assert(story.kept_once()) by {
            reveal(DeviceStory::kept_once);
        }
        assert(same_on(dev, memory.mem(), book.memory())) by {
            reveal(same_on);
            assert(laid_at(book.story(), 0) == start);
            memory.lemma_mem();
        }
    }
    let d = CompiledDevice {
        row: number,
        handle: new_handle(),
        story,
        programs,
        memory,
        slots: HostSlots::new(),
        usable: true,
        ended: None,
        said_in_full: false,
        captures,
        grants,
        in_flight,
        born,
        settled: Ghost(true),
        rested: Ghost(None),
        notes: Tracked(notes),
        mark,
    };
    proof {
        if table@ == programs.table() && programs.covered() && born@.sid == row.sid()
            && born@.right(dev) {
            assert(d.on_record()) by {
                reveal(CompiledDevice::on_record);
            }
            assert(d.speaks()) by {
                reveal(CompiledDevice::speaks);
            }
            reveal(CompiledDevice::handle_wf);
        }
        reveal(opened_new);
    }
    d
}

impl<D: ProgramDriver> CompiledOpener<D> {
    /// The owner over the driver, with every program checked and then loaded: what both ways to
    /// open share.
    fn loaded(self) -> (r: Result<(DeviceOwner<D>, Programs, Sends), DeviceOpenRefused>)
        ensures
            r matches Ok(x) ==> {
                &&& x.0.wf() && x.0.view().live && x.0.view().calls.len() == 0
                &&& x.1.wf(x.0.view()) && x.1.files() == self.files()
                &&& (forall|k: int|
                    0 <= k < self.programs@.len() ==> ported((#[trigger] self.programs@[k]).wire))
                    ==> x.1.covered()
            },
    {
        proof {
            use_type_invariant(&self);
        }
        let CompiledOpener { driver, programs, limits, keeps, hears } = self;
        if let Some(why) = refusal(&driver, &limits) {
            return Err(not_opened(words_of_owner(&why), driver.close()));
        }
        let Some(watch) = watch_by::<WatchThread>(limits) else {
            return Err(not_opened(words_of_owner(&OwnerRefusal::NoWatch), driver.close()));
        };
        let mut owner = DeviceOwner::over(driver, limits, watch);
        match Programs::load(&mut owner, programs) {
            Ok(programs) => Ok((owner, programs, Sends { keeps, hears })),
            Err(why) => Err(not_opened(why.to_string(), owner.close().at_rest)),
        }
    }

    /// Opens the device for one row of a session, if the claim speaks of each of its programs.
    /// Before anything is loaded it refuses one of which it does not.
    pub(super) fn open_claimed(self, row: DeviceRegistration, born: Ghost<Born>) -> (r: Result<
        CompiledDevice<D>,
        DeviceOpenRefused,
    >)
        requires
            born@.sid == row.sid(),
            born@.right(DeviceId(row.at() as nat)),
        ensures
            r matches Ok(d) ==> {
                &&& d.handle_wf()
                &&& d.files() == self.files()
                &&& all_ported(self.files())
                &&& forall|home: u64|
                    born@.home == DeviceId(home as nat) ==> #[trigger] opened_new(
                        d.hv(),
                        born@.d,
                        row.at(),
                        home,
                        born@.sid,
                        IMap::empty(),
                    )
            },
    {
        if !covers_all(self.programs.as_slice()) {
            return Err(not_opened(UNCOVERED.to_string(), self.driver.close()));
        }
        proof {
            assert(all_ported(self.files())) by {
                reveal(all_ported);
                assert forall|k: int| 0 <= k < self.files().len() implies ported(
                    (#[trigger] self.files()[k]).0,
                ) by {
                    assert(ported(self.programs@[k].wire));
                }
            }
        }
        let (owner, programs, sends) = match self.loaded() {
            Ok(x) => x,
            Err(why) => return Err(why),
        };
        proof {
            assert(programs.covered());
            programs.lemma_kept(owner.view());
        }
        let ghost table = programs.table();
        Ok(begun_handle(owner, programs, sends, row, born, Ghost(table)))
    }
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// Closes the device. One that has ended before says why it ended, whatever the driver says to
    /// the close.
    pub(super) fn closed(self) -> Result<(), Fault>
        requires
            self.handle_wf(),
    {
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        let ended = self.ended;
        let Err(why) = self.story.into_driver().close().at_rest else {
            return Ok(());
        };
        let words = match ended {
            Some(ended) => ended,
            None => LastWords::of::<WatchThread>(&by_the_driver("close", why)),
        };
        Err(words.fault(FaultKind::Device))
    }

    /// The arrays' owner is kept for ever, with its driver: a program may still run.
    pub(super) fn left_running(self) {
        let _kept = ManuallyDrop::new(self.story);
    }
}

impl<D: ProgramDriver> MarkUnusable for CompiledDevice<D> {
    fn mark_unusable(&mut self, _permit: MarkPermit<'_, Self>) {
        self.set_unusable();
    }
}

impl<D: ProgramDriver> OpensEager for CompiledOpener<D> {
    type D = CompiledDevice<D>;

    /// The driver's word.
    closed spec fn device_target(&self) -> Seq<char> {
        self.driver.device_target()
    }

    /// The device has the programs of the opener, in their order, and the claim speaks of each.
    closed spec fn files_in(&self, d: &CompiledDevice<D>) -> bool {
        d.files() == self.files() && all_ported(self.files())
    }

    fn target(&self) -> (t: String) {
        self.driver.target()
    }

    fn close(self) -> (r: Result<(), Fault>) {
        at_rest(self.driver.close())
    }

    fn open(self, registered: RegisteredDevice<EagerBackend<CompiledDevice<D>>>) -> (r: Result<
        CompiledDevice<D>,
        DeviceOpenRefused,
    >) {
        let ghost born = Born {
            d: registered.d(),
            home: DeviceId(registered.home() as nat),
            sid: registered.sid(),
        };
        let ghost (at, home, target) = (registered.at(), registered.home(), registered.target());
        let (row, _home) = registered.into_registration();
        proof {
            born.lemma_checked::<EagerBackend<CompiledDevice<D>>>(at, home, target);
        }
        self.open_claimed(row, Ghost(born))
    }
}

impl<D: ProgramDriver> CompiledOpener<D> {
    /// What `files_in` says to whoever holds the opener and the device: the device has the opener's
    /// programs, in their order, and the claim speaks of each.
    pub proof fn lemma_files_in(&self, d: &CompiledDevice<D>)
        requires
            self.files_in(d),
        ensures
            d.files() == self.files(),
            all_ported(d.files()),
    {
    }
}

} // verus!
