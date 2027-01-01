//! **What opens a TPU's chips for the checked startup** ([`TpuVendor`]): the PJRT driver under the
//! device over compiled programs. That the opener has the programs that it was given, each with its
//! own data and its own file, is checked here.
//!
//! What cannot stand in checked code is one trait without a promise ([`PlainParts`]): the library's
//! file and its opening, the table of the programs' data, and limits and words. The start checks
//! what the table says, the driver checks what it opens, and nothing rests on the rest.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod table;
mod wires;
mod wires_v6e;

use coral_backend_compiled::own::OwnerLimits;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled::seam::{all_ported, given_files};
pub use coral_backend_compiled::seam::{HostHolds, HOST_HOLDS};
use coral_backend_compiled::seam::{
    CompiledDevice, CompiledOpener, EarlyWeights, EarlyZeros, HearsSent, ProgramFile, HOST_KEEPS,
};
use coral_driver_pjrt::client::Plugin;
use coral_backend_pjrt::TpuDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::KeepsCalls;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::DriverError;
use coral_device_tpu::{ChipKind, LaunchProgram, ProgramVendor};
#[cfg(verus_keep_ghost)]
use coral_device_tpu::{as_programs, files_of, has_its_ports, has_text_among, LoadedFile};
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use std::io::Write as _;
use std::cell::Cell;
use std::marker::PhantomData;
use std::time::{Duration, Instant};
use vstd::prelude::*;

/// How long a call of the driver may take beyond its own wait, and as long again before the process
/// ends. PLACEHOLDER, not measured.
const CALL: Duration = Duration::from_secs(60);

verus! {

/// How many launches may be in flight: two steps, and a prompt step is two programs. If a step
/// becomes three programs, this follows. A launch more is not refused: it waits for the oldest to
/// end.
pub const LAUNCHES_IN_FLIGHT: usize = 4;

/// The chips of a host with 8 of them, by their ids, in the order of a program's replicas. A v5e
/// host and a v6e host have the same ids, and libtpu 0.0.55 says the same places of them.
const CHIPS: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// **Who opens the driver under a [`CompiledVendor`]**, and knows its programs.
pub trait OpensDriver {
    /// The driver of all the chips.
    type Driver: ProgramDriver;

    /// What a launch of the program whose text has the digest `text` takes and gives. `None`:
    /// nobody says it.
    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire>;

    /// Opens the driver with the plugin's library. It has got no call yet: what it did before
    /// nobody could write down.
    ///
    /// # Errors
    /// The driver's own words. Nothing is open then.
    fn open(runtime: PinnedFile) -> (r: Result<Self::Driver, String>)
        ensures
            r matches Ok(d) ==> d.calls().len() == 0,
    ;
}

/// **The plain part of the TPU's opening. It promises nothing.**
pub trait PlainParts {
    /// The plugin of this library, opened on a machine with the chips of `target`. The driver takes
    /// the chips from it and compares them itself.
    fn plugin(runtime: PinnedFile, target: &'static str) -> Result<Plugin, String>;

    /// The row of the program whose text has the digest `text`. The start compares the digest that
    /// the row names.
    fn row(text: &[u8; 32]) -> Option<ProgramWire>;

    /// A refusal of the driver, for the operator.
    fn words(why: DriverError) -> String;

    /// The limits of a session whose step may take so long.
    fn limits(step_limit_secs: u32) -> OwnerLimits;

    /// Who writes into the log which weights went to the chips before the first launch.
    fn hearer() -> Box<dyn HearsSent>;
}

/// The plain part, as this file has it.
pub struct VendorPlain;

// Checked code gets to the plain part by its trait and not by its type: so it can know nothing of
// it but the trait, which promises nothing.
fn row_by<H: PlainParts>(text: &[u8; 32]) -> Option<ProgramWire> {
    H::row(text)
}

fn limits_by<H: PlainParts>(step_limit_secs: u32) -> OwnerLimits {
    H::limits(step_limit_secs)
}

/// The hearer of `H`, by its trait: checked code calls no plain function.
fn hearer_by<H: PlainParts>() -> Box<dyn HearsSent> {
    H::hearer()
}

/// The driver over the plugin that `H` opened.
fn driver_by<H: PlainParts>(runtime: PinnedFile, target: &'static str) -> (r: Result<
    TpuDriver,
    String,
>)
    ensures
        r matches Ok(d) ==> d.calls().len() == 0,
{
    let plugin = H::plugin(runtime, target)?;
    match TpuDriver::open_on(plugin, CHIPS.as_slice()) {
        Ok(driver) => Ok(driver),
        Err(why) => Err(H::words(why)),
    }
}

/// **What the program whose text has the digest `text` takes and gives**, from the table that is
/// made of the emitter's own words (`make_wires.py`). `None`: the table has no such program.
pub fn program_data(text: &[u8; 32]) -> Option<ProgramWire> {
    row_by::<VendorPlain>(text)
}

/// The TPU's plugin under the PJRT driver, on a machine with chips of the kind `K`.
pub struct TpuPlugin<K> {
    of: PhantomData<K>,
}

impl<K: ChipKind> OpensDriver for TpuPlugin<K> {
    type Driver = TpuDriver;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        program_data(text)
    }

    fn open(runtime: PinnedFile) -> (r: Result<TpuDriver, String>) {
        driver_by::<VendorPlain>(runtime, K::target())
    }
}

/// **A device over compiled programs, as the startup's vendor**, over the driver that `P` opens.
/// Its device refuses, as it opens, a program that cuts a value over the chips inside itself or
/// gives a result on several of them: no claim could speak of such a plan.
pub struct CompiledVendor<P> {
    of: PhantomData<P>,
}

/// **The vendor of the TPU with chips of the kind `K`.**
pub type TpuVendor<K> = CompiledVendor<TpuPlugin<K>>;

/// Whether a step has passed its time limit. PLACEHOLDER: always `false`, since the backend does
/// not say it yet for the process as a whole. A wait has its limit all the same, and a call of the
/// driver that does not come back ends the process ([`OwnerLimits`]).
pub fn a_step_is_late() -> bool {
    false
}

/// The programs of a backend's opener or device, in the words of the start.
// verus-lint: allow(bytes): a file is named by the bytes of its digest
pub closed spec fn as_loaded(files: Seq<(ProgramWire, Seq<u8>)>) -> Seq<LoadedFile> {
    files.map_values(|f: (ProgramWire, Seq<u8>)| LoadedFile { wire: f.0, file: f.1 })
}

/// **What the start reads of a device (`held`) is the device's own programs**, in their order.
pub proof fn lemma_held_files<P: OpensDriver + 'static>(d: &CompiledDevice<P::Driver>)
    ensures
        CompiledVendor::<P>::held(d).len() == d.files().len(),
        forall|i: int|
            0 <= i < d.files().len() ==> #[trigger] CompiledVendor::<P>::held(d)[i] == (LoadedFile {
                wire: d.files()[i].0,
                file: d.files()[i].1,
            }),
{
}

// verus-lint: allow(bytes): a file is named by the bytes of its digest
/// A text that one of the device's files has is among the files as the start names them.
proof fn lemma_text_among_loaded(files: Seq<(ProgramWire, Seq<u8>)>, text: Seq<u8>)
    requires
        exists|k: int| 0 <= k < files.len() && (#[trigger] files[k]).0.text_sha256@ == text,
    ensures
        has_text_among(as_loaded(files), text),
{
    reveal(has_text_among);
    let k = choose|k: int| 0 <= k < files.len() && (#[trigger] files[k]).0.text_sha256@ == text;
    assert(as_loaded(files)[k].wire == files[k].0);
}

/// The programs as the backend takes them: each with its own data and its own file.
#[allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
fn program_files(programs: Vec<LaunchProgram>) -> (r: Vec<ProgramFile>)
    ensures
        as_loaded(given_files(r@)) == files_of(programs@),
{
    let mut programs = programs;
    let ghost all = programs@;
    let mut out: Vec<ProgramFile> = Vec::new();
    assert(all.skip(0) =~= all);
    while programs.len() > 0
        invariant
            out@.len() <= all.len(),
            programs@ == all.skip(out@.len() as int),
            forall|k: int|
                0 <= k < out@.len() ==> (#[trigger] out@[k]).wire == all[k].data() && spec_sha256(
                    out@[k].bytes@,
                ) == all[k].file(),
        decreases programs@.len(),
    {
        let ghost at = out@.len() as int;
        let (wire, bytes, sha256) = programs.remove(0).into_compiled();
        out.push(ProgramFile { wire, bytes, sha256 });
        assert(programs@ =~= all.skip(at + 1));
    }
    assert(as_loaded(given_files(out@)) =~= files_of(all));
    out
}

/// The device of these programs, ready to open: the driver, opened, and each program with its data
/// and its file.
fn opener_of<P: OpensDriver>(
    runtime: PinnedFile,
    programs: Vec<LaunchProgram>,
    step_limit_secs: u32,
) -> (r: Result<CompiledOpener<P::Driver>, String>)
    ensures
        r matches Ok(o) ==> as_loaded(o.files()) == files_of(programs@),
{
    let files = program_files(programs);
    match P::open(runtime) {
        Ok(driver) => Ok(
            CompiledOpener::new(driver, files, limits_by::<VendorPlain>(step_limit_secs)).telling(
                hearer_by::<VendorPlain>(),
                HOST_KEEPS,
            ),
        ),
        Err(why) => Err(why),
    }
}

} // verus!
impl PlainParts for VendorPlain {
    /// The binding compares the digest again, and the loader gets these very bytes, from a sealed
    /// file in memory.
    fn plugin((_, bytes, sha256): PinnedFile, target: &'static str) -> Result<Plugin, String> {
        Plugin::open_plugin(&bytes, &sha256, target).map_err(|e| format!("opening the plugin: {e}"))
    }

    fn row(text: &[u8; 32]) -> Option<ProgramWire> {
        table::wire_of(text)
    }

    fn words(why: DriverError) -> String {
        why.to_string()
    }

    fn limits(step_limit_secs: u32) -> OwnerLimits {
        OwnerLimits {
            steps_in_flight: LAUNCHES_IN_FLIGHT,
            wait: Duration::from_secs(u64::from(step_limit_secs)),
            call: CALL,
            end: CALL,
        }
    }

    fn hearer() -> Box<dyn HearsSent> {
        Box::new(StartLog {
            weights: Cell::new(None),
        })
    }
}

/// The start's log, as the one who hears what was sent early.
struct StartLog {
    /// When the last weight had come.
    weights: Cell<Option<Instant>>,
}

impl HearsSent for StartLog {
    fn hears(&self, sent: &EarlyWeights) {
        // Inside a wait of the device: a line that nobody can take any more is no fault.
        writeln!(std::io::stderr().lock(), "{}", said_of(sent)).ok();
        self.weights.set(Some(Instant::now()));
    }

    fn hears_zeros(&self, sent: &EarlyZeros) {
        let took = self.weights.get().map_or(0, |at| at.elapsed().as_millis());
        writeln!(
            std::io::stderr().lock(),
            "tpu: stores that nobody has written, as zeros on the chips before the first launch: {} arrays, {} bytes; {took} ms behind the last weight",
            sent.arrays, sent.bytes
        )
        .ok();
    }
}

/// The line of the log: what is on the chips before the first launch, and what the host still holds
/// of it, each long copy with its reason.
fn said_of(sent: &EarlyWeights) -> String {
    let gb = |bytes: u64| {
        format!(
            "{}.{:02} GB",
            bytes / 1_000_000_000,
            bytes % 1_000_000_000 / 10_000_000
        )
    };
    let mut line = format!(
        "tpu: weights on the chips before the first launch: {} arrays, {}; the host still holds {}",
        sent.arrays,
        gb(sent.bytes),
        gb(sent.on_host)
    );
    for copy in &sent.stayed {
        line += &format!("; a copy of {} bytes stayed: {}", copy.bytes, copy.why);
    }
    line
}

verus! {

impl<P: OpensDriver + 'static> ProgramVendor for CompiledVendor<P> {
    type D = CompiledDevice<P::Driver>;

    type Opener = CompiledOpener<P::Driver>;

    fn wire_of(_text: &[u8], digest: &[u8; 32]) -> Option<ProgramWire> {
        P::wire_of(digest)
    }

    /// The opener's own list, over its real fields.
    closed spec fn loads(o: &Self::Opener) -> Seq<LoadedFile> {
        as_loaded(o.files())
    }

    /// The device's own table, in which a launch looks for its program.
    closed spec fn held(d: &Self::D) -> Seq<LoadedFile> {
        as_loaded(d.files())
    }

    fn opener(runtime: PinnedFile, programs: Vec<LaunchProgram>, step_limit_secs: u32) -> (r:
        Result<Self::Opener, String>) {
        opener_of::<P>(runtime, programs, step_limit_secs)
    }

    proof fn lemma_opened(o: &Self::Opener, d: &Self::D) {
        o.lemma_files_in(d);
        d.lemma_files_shown();
        assert(d.view().programs =~= as_programs(Self::held(d)));
        reveal(all_ported);
        assert forall|k: int| 0 <= k < Self::held(d).len() implies has_its_ports(
            #[trigger] Self::held(d)[k],
        ) by {
            assert(Self::held(d)[k].wire == d.files()[k].0);
        }
    }

    fn has_program(d: &Self::D, text: &[u8]) -> (r: bool) {
        let r = d.has_program(text);
        proof {
            if r {
                lemma_text_among_loaded(d.files(), text@);
            }
        }
        r
    }
}

} // verus!
