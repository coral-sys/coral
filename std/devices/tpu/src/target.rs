//! **The mesh as a served target** ([`MeshTarget`]): it holds the files against its pins, joins
//! each text with its compiled file, and makes the mesh ready to open once every launch of the plan
//! has its program.
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
use crate::line::hex_words;
#[cfg(verus_keep_ghost)]
use crate::line::{joins, made_for, theorem_made_for_one_kind};
use crate::pins::MeshPins;
use crate::programs::{
    all_data, check_all_made_for, check_has_text, join_programs, CheckedPrograms, LaunchProgram,
};
#[cfg(verus_keep_ghost)]
use crate::programs::{all_joined, all_made_for, data_of_all, has_text, lemma_made_for};
use crate::vendor::{ProgramVendor, LONGEST_STEP_SECS};
#[cfg(verus_keep_ghost)]
use crate::vendor::{as_programs, files_of, has_its_ports, has_text_among, LoadedFile};
use coral_kernel_tpu_declarations::ChipKind;
#[cfg(verus_keep_ghost)]
use coral_kernel_tpu_declarations::{V5e, V6e};
use coral_backend_compiled_fit::named::check_copies_named;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::named::copies_named;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::{data::ported, said::files_say};
use coral_backend_compiled_fit::sent_back::check_none_sent_back;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::sent_back::no_kept_source;
use coral_backend_compiled_fit::plans::{
    check_moves, check_plans, find_cut_inside, is_running_program, ProgramMisfitAt,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::plans::{copies_floats, cut_inside, plans_fit, runs_program};
use coral_collections::same::same;
use coral_plan_ir::data::{DeploymentData, DeviceData, EventData, LaunchData};
use coral_plan_schema::program::ProgramWire;
use coral_plan_program_head::check_head;
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::text_says;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::eager::{EagerBackend, EagerOpener, NoComm};
use coral_runtime_plugin::plugin::pinned::{pinned_files, set_digest, NamedBytes, PinnedFile};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::pinned::set_pinned;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_plugin::plugin::open::AtDevice;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{files_kept, BackendOpener};
use std::marker::PhantomData;
use vstd::prelude::*;
use vstd::string::StringExecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::{encode_utf8, is_ascii_chars, is_ascii_chars_encode_utf8};

verus! {

/// **The chips of one host as one device**, all of the kind `K`, opened by `V`, with the pins of
/// the files they open. The serving root gives the pins: the plugin's, and that of the programs of
/// the model that it serves.
pub struct MeshTarget<V: ProgramVendor, K: ChipKind> {
    pins: MeshPins,
    vendor: PhantomData<(V, K)>,
}

impl<V: ProgramVendor, K: ChipKind> MeshTarget<V, K> {
    /// The target that opens the files of `pins`.
    pub const fn pinned(pins: MeshPins) -> (t: Self)
        ensures
            t.pins() == pins,
    {
        MeshTarget { pins, vendor: PhantomData }
    }

    /// Its pins.
    pub closed spec fn pins(&self) -> MeshPins {
        self.pins
    }
}

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// **`manifest` says that its program was compiled for eight chips of the kind `K`**, and for no
/// other chips.
pub closed spec fn is_for_kind<K: ChipKind>(manifest: Seq<u8>) -> bool {
    exists|chip: Seq<char>| #[trigger] K::is_chip(chip) && made_for(manifest, encode_utf8(chip))
}

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// **No manifest is for both kinds**, so no compiled file goes to chips of both: a target of one
/// kind takes no manifest that a target of the other takes.
pub proof fn theorem_for_one_kind(manifest: Seq<u8>)
    ensures
        !(is_for_kind::<V5e>(manifest) && is_for_kind::<V6e>(manifest)),
{
    if is_for_kind::<V5e>(manifest) && is_for_kind::<V6e>(manifest) {
        let (a, b) = ("v5e"@, "v6e"@);
        reveal_strlit("v5e");
        reveal_strlit("v6e");
        assert(is_ascii_chars(a) && is_ascii_chars(b));
        is_ascii_chars_encode_utf8(a);
        is_ascii_chars_encode_utf8(b);
        theorem_made_for_one_kind(manifest, encode_utf8(a), encode_utf8(b));
        assert(encode_utf8(a)[1] == 0x35 && encode_utf8(b)[1] == 0x36);
    }
}

/// Each of `manifests` is for the kind `K`.
spec fn all_for_kind<K: ChipKind>(manifests: Seq<PinnedFile>) -> bool {
    exists|chip: Seq<char>| #[trigger]
        K::is_chip(chip) && all_made_for(manifests, encode_utf8(chip))
}

/// **The refusal of a manifest of other chips than the target's**, before a program is joined: one
/// text may have a compiled file for each kind of chip, and only the file's own manifest tells them
/// apart. The kind there is the build tool's word, believed as `xla-file-of-text` is, and not read
/// out of the compiled file. The kind of the chips themselves is another thing: the library says it
/// when they open.
fn check_kind<K: ChipKind>(manifests: &[PinnedFile]) -> (r: Result<(), TargetRefused>)
    ensures
        r is Ok ==> all_for_kind::<K>(manifests@),
{
    let chip = K::chip();
    match check_all_made_for(manifests, chip) {
        Ok(()) => {
            assert(K::is_chip(chip@) && all_made_for(manifests@, encode_utf8(chip@)));
            Ok(())
        },
        Err(why) => Err(files_refused("kernel manifests", why)),
    }
}

/// The files are those that `p` names, every manifest is for chips of the kind `K`, and every
/// program is joined by one of the manifests.
#[verifier::opaque]
closed spec fn files_pinned<K: ChipKind>(f: CheckedPrograms, p: MeshPins) -> bool {
    &&& all_for_kind::<K>(f.manifests@)
    &&& set_pinned(f.runtime@, p.runtime@) && f.runtime@.len() == 1
    &&& set_pinned(f.manifests@, p.kernel_manifests@)
    &&& all_joined(f.programs@, f.manifests@)
}

/// Every launch of `launches` that runs a program has its text among `programs`.
spec fn launches_have(
    programs: Seq<LaunchProgram>,
    devices: Seq<DeviceData>,
    launches: Seq<LaunchData>,
) -> bool {
    forall|l: int|
        0 <= l < launches.len() ==> (runs_program(devices, #[trigger] launches[l]) ==> has_text(
            programs,
            launches[l].digest@,
        ))
}

/// The same of every event.
spec fn events_have(
    programs: Seq<LaunchProgram>,
    devices: Seq<DeviceData>,
    events: Seq<EventData>,
) -> bool {
    forall|e: int|
        0 <= e < events.len() ==> launches_have(programs, devices, (#[trigger] events[e]).launches@)
}

/// **Every launch of the plan that runs a program has its text among `programs`.**
pub closed spec fn plan_has(programs: Seq<LaunchProgram>, d: DeploymentData) -> bool {
    forall|c: int|
        0 <= c < d.contracts@.len() ==> events_have(
            programs,
            d.devices@,
            (#[trigger] d.contracts@[c]).events@,
        )
}

/// The first launch without its text.
fn launch_without(
    programs: &[LaunchProgram],
    devices: &[DeviceData],
    launches: &[LaunchData],
) -> (r: Option<usize>)
    ensures
        r matches Some(l) ==> l < launches@.len(),
        r is None ==> launches_have(programs@, devices@, launches@),
{
    let mut l: usize = 0;
    while l < launches.len()
        invariant
            l <= launches@.len(),
            forall|k: int|
                0 <= k < l ==> (runs_program(devices@, #[trigger] launches@[k]) ==> has_text(
                    programs@,
                    launches@[k].digest@,
                )),
        decreases launches@.len() - l,
    {
        let x = &launches[l];
        if is_running_program(devices, x) && !check_has_text(programs, x.digest.as_slice()) {
            return Some(l);
        }
        l += 1;
    }
    None
}

/// The first event, and the launch in it, without its text.
fn event_without(programs: &[LaunchProgram], devices: &[DeviceData], events: &[EventData]) -> (r:
    Option<(usize, usize)>)
    ensures
        r matches Some(x) ==> x.0 < events@.len() && x.1 < events@[x.0 as int].launches@.len(),
        r is None ==> events_have(programs@, devices@, events@),
{
    let mut e: usize = 0;
    while e < events.len()
        invariant
            e <= events@.len(),
            forall|k: int|
                0 <= k < e ==> launches_have(
                    programs@,
                    devices@,
                    (#[trigger] events@[k]).launches@,
                ),
        decreases events@.len() - e,
    {
        if let Some(l) = launch_without(programs, devices, events[e].launches.as_slice()) {
            return Some((e, l));
        }
        e += 1;
    }
    None
}

/// Whether [`plan_has`] holds, or the words that name the first launch without its text.
fn check_plan(programs: &[LaunchProgram], d: &DeploymentData) -> (r: Result<(), String>)
    ensures
        r is Ok ==> plan_has(programs@, *d),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|k: int|
                0 <= k < c ==> events_have(
                    programs@,
                    d.devices@,
                    (#[trigger] d.contracts@[k]).events@,
                ),
        decreases d.contracts@.len() - c,
    {
        let events = d.contracts[c].events.as_slice();
        if let Some((e, l)) = event_without(programs, d.devices.as_slice(), events) {
            let why = "launch ".to_owned().concat(l.to_string().as_str()).concat(
                " of event ",
            ).concat(e.to_string().as_str()).concat(" of contract ").concat(
                c.to_string().as_str(),
            ).concat(" names the program ").concat(
                hex_words(events[e].launches[l].digest.as_slice()).as_str(),
            ).concat(", whose text was not given");
            return Err(why);
        }
        c += 1;
    }
    Ok(())
}

/// The group named `name`, taken out of `given`.
fn take(given: &mut Vec<NamedGroup>, name: &'static str) -> (r: Result<
    Vec<NamedBytes>,
    TargetRefused,
>) {
    let mut i: usize = 0;
    while i < given.len()
        invariant
            i <= given@.len(),
        decreases given@.len() - i,
    {
        let found = given[i].0.as_str();
        if same(found.as_bytes(), name.as_bytes()) {
            return Ok(given.remove(i).1);
        }
        i += 1;
    }
    Err(files_refused(name, "it was not given".to_owned()))
}

/// The refusal of the group `name`. No device was open.
fn files_refused(name: &'static str, why: String) -> TargetRefused {
    TargetRefused::Files { group: name.to_owned(), why, held: None }
}

/// Whether `pin` is one that nobody has filled in (`pins::PLACEHOLDER`).
fn is_placeholder(pin: &[u8; 32]) -> (r: bool)
    ensures
        r == (forall|i: int| 0 <= i < 32 ==> #[trigger] pin@[i] == 0),
{
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            forall|j: int| 0 <= j < i ==> #[trigger] pin@[j] == 0,
        decreases 32 - i,
    {
        if pin[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// The group named `name`, taken out of `given` and held against its pin.
fn pinned(given: &mut Vec<NamedGroup>, name: &'static str, pin: &[u8; 32]) -> (r: Result<
    Vec<PinnedFile>,
    TargetRefused,
>)
    ensures
        r matches Ok(x) ==> set_pinned(x@, pin@),
{
    let files = match pinned_files(take(given, name)?, pin) {
        Ok(x) => {
            if !is_placeholder(pin) {
                return Ok(x);
            }
            x
        },
        Err(x) => x,
    };
    let says = if is_placeholder(pin) {
        "its pin is a placeholder that nobody has filled in".to_owned()
    } else {
        "it is not the pinned one, but another model's or another build: the pin is ".to_owned().concat(
        hex_words(pin.as_slice()).as_str())
    };
    let digest = set_digest(files.as_slice());
    let given = says.concat("; the files given have the digest ");
    Err(files_refused(name, given.concat(hex_words(digest.as_slice()).as_str())))
}

/// **Whether this process may open `devices` devices**, before a file is read: the mesh is one.
pub fn look_first(devices: u32) -> (r: Result<(), String>)
    ensures
        r is Ok ==> devices == 1,
{
    if devices == 1 {
        Ok(())
    } else {
        Err(not_one_mesh())
    }
}

/// The words of a refused number or ordinal of devices.
fn not_one_mesh() -> String {
    "the chips of a host are one device, of ordinal 0, and it was not asked for alone".to_owned()
}

/// The mesh is one device, which has the ordinal 0.
fn one_mesh(at: &[u32]) -> (r: Result<(), TargetRefused>)
    ensures
        r is Ok ==> at@.len() == 1,
{
    if at.len() == 1 && at[0] == 0 {
        Ok(())
    } else {
        Err(TargetRefused::Device { why: not_one_mesh(), held: None })
    }
}

/// The openers of a start of the mesh, each with the device that it opens.
pub type MeshOpeners<V> = Seq<AtDevice<EagerOpener<<V as ProgramVendor>::Opener>>>;

/// The open devices of a start of the mesh.
pub type MeshDevices<V> = Seq<EagerBackend<<V as ProgramVendor>::D>>;

/// **What the start shows of an open mesh `b` and its plan `d`**: every program that the device
/// goes by fits its launch (`plans_fit`), none of them cuts a value inside itself (`cut_inside`),
/// and none copies floats (`copies_floats`).
// verus-lint: allow(no-new-open-spec): the words of the statement, which a reader of the claim has to see
pub open spec fn mesh_fits<V: ProgramVendor>(d: DeploymentData, b: EagerBackend<V::D>) -> bool {
    programs_fit(d, data_held(V::held(&b.inner())))
}

/// **Each program that the open mesh `b` goes by runs the file that the pins `p` name for its
/// text, for chips of the kind `K`.**
#[verifier::opaque]
pub open spec fn mesh_pinned<V: ProgramVendor, K: ChipKind>(
    p: MeshPins,
    b: EagerBackend<V::D>,
) -> bool {
    forall|k: int|
        0 <= k < V::held(&b.inner()).len() ==> pins_name::<K>(
            p,
            (#[trigger] V::held(&b.inner())[k]).wire.text_sha256@,
            V::held(&b.inner())[k].file,
        )
}

/// The same of the programs `ps`.
// verus-lint: allow(no-new-open-spec): the words of the statement, which a reader of the claim has to see
pub open spec fn programs_fit(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    plans_fit(d, ps) && !cut_inside(ps) && !copies_floats(d, ps) && copies_named(d, ps)
}

/// The words of a program that does not fit its launch.
fn misfit(d: &DeploymentData, at: ProgramMisfitAt) -> String {
    let mut named = "a program".to_owned();
    if at.plan < d.plans.len() && at.unit < d.plans[at.plan].units.len() {
        let c = d.plans[at.plan].units[at.unit].contract.0;
        if c < d.contracts.len() as u64 {
            let events = &d.contracts[c as usize].events;
            if !events.is_empty() && !events[0].launches.is_empty() {
                named =
                "the program ".to_owned().concat(
                    hex_words(events[0].launches[0].digest.as_slice()).as_str(),
                );
            }
        }
    }
    "unit ".to_owned().concat(at.unit.to_string().as_str()).concat(" of plan ").concat(
        at.plan.to_string().as_str(),
    ).concat(" launches ").concat(named.as_str()).concat(
        ", which does not fit its contract: ",
    ).concat(at.why.words())
}

/// **The first lines of each text say just what the start works with as the program's data**
/// (`text_says`).
#[verifier::opaque]
pub closed spec fn texts_say(programs: Seq<LaunchProgram>) -> bool {
    forall|i: int|
        0 <= i < programs.len() ==> text_says(
            (#[trigger] programs[i]).text_bytes(),
            programs[i].data(),
        )
}

/// Whether `texts_say`, or the words that name the first text that does not.
fn check_texts(programs: &[LaunchProgram]) -> (r: Result<(), String>)
    ensures
        r is Ok ==> texts_say(programs@),
{
    let mut i: usize = 0;
    while i < programs.len()
        invariant
            i <= programs@.len(),
            forall|j: int|
                0 <= j < i ==> text_says(
                    (#[trigger] programs@[j]).text_bytes(),
                    programs@[j].data(),
                ),
        decreases programs@.len() - i,
    {
        let p = &programs[i];
        if !check_head(p.text(), p.wire()) {
            return Err(
                "the text of the program ".to_owned().concat(
                    hex_words(p.text_sha256().as_slice()).as_str(),
                ).concat(" does not begin with the lines that say what it takes and gives"),
            );
        }
        i += 1;
    }
    proof {
        reveal(texts_say);
    }
    Ok(())
}

/// **The programs fit the plan** (`programs_fit`). Else the words that name the first that does
/// not. One that cuts a value over the chips inside itself is refused by name, since the plan does
/// not say what each chip has; and one in which an operator hands on a float.
fn check_data(programs: &[LaunchProgram], d: &DeploymentData) -> (r: Result<(), String>)
    ensures
        r is Ok ==> programs_fit(*d, data_of_all(programs@)),
{
    let all = all_data(programs);
    if let Some(i) = find_cut_inside(all.as_slice()) {
        return Err(
            "the program ".to_owned().concat(
                hex_words(all[i].text_sha256.as_slice()).as_str(),
            ).concat(
                " cuts a value over the chips inside itself, and this server takes no such program",
            ),
        );
    }
    if let Err(at) = check_moves(d, all.as_slice()) {
        return Err(misfit(d, at));
    }
    fits(d, all.as_slice())?;
    // Behind the formats: a float that is copied is refused as such.
    if let Err(at) = check_copies_named(d, all.as_slice()) {
        return Err(misfit(d, at));
    }
    Ok(())
}

/// Whether every program among `all` that a unit of `d` runs fits its launch, or the words that
/// name the first that does not. Plans none of whose launches runs a program are refused too:
/// nothing was asked of them.
#[allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
fn fits(d: &DeploymentData, all: &[&ProgramWire]) -> (r: Result<(), String>)
    ensures
        r is Ok ==> plans_fit(*d, all@),
{
    match check_plans(d, all) {
        Ok(asked) => if asked == 0 && !d.plans.is_empty() {
            Err("no launch of the plans runs a program".to_owned())
        } else {
            Ok(())
        },
        Err(at) => Err(misfit(d, at)),
    }
}

/// The words of plans in which a page may come back from the host's memory.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SENDS_BACK: &'static str =
    "a plan may send a page back from the host's memory, and a device that runs compiled programs takes no such plan";

/// What is wrong with a group that is left over.
fn left_over(name: &str) -> String {
    let n = name.as_bytes();
    if same(n, "TPU runtime".as_bytes()) || same(n, "kernel manifests".as_bytes()) || same(
        n,
        "code objects".as_bytes(),
    ) || same(n, "compiled programs".as_bytes()) {
        "it was given twice".to_owned()
    } else {
        "the TPU opens no such group".to_owned()
    }
}

impl<V: ProgramVendor, K: ChipKind> ServedTarget for MeshTarget<V, K> {
    type B = EagerBackend<V::D>;

    type Comm = NoComm;

    type Opener = EagerOpener<V::Opener>;

    type Join = ();

    type Files = CheckedPrograms;

    /// The texts and the compiled files have no pin of their own: the manifests, which have one,
    /// name the digest of each.
    closed spec fn pin(&self, name: Seq<char>, devices: nat) -> Option<[u8; 32]> {
        if name == "TPU runtime"@ {
            Some(self.pins.runtime)
        } else if name == "kernel manifests"@ {
            Some(self.pins.kernel_manifests)
        } else {
            None
        }
    }

    closed spec fn checked(&self, f: &CheckedPrograms, devices: nat) -> bool {
        devices == 1 && files_pinned::<K>(*f, self.pins)
    }

    /// The opener loads the programs of `f`, each with the file that `f` has for its text and with
    /// data that name that text. This says nothing of the plugin's library: `openers` hands it to
    /// the vendor, which promises nothing about it.
    closed spec fn opens(&self, f: &CheckedPrograms, o: &EagerOpener<V::Opener>) -> bool {
        V::loads(&o.opener) == files_of(f.programs@)
    }

    /// Every launch of `d` that runs a program has its text among those of `f`, and what is said of
    /// that program fits what the launch's contract says (`programs_fit`): the same bytes, whole
    /// numbers where a port is copied, and every value on a chip that has what it is made of; no
    /// program cuts a value inside itself, and none copies floats. And each text begins with the
    /// lines that say this of its program (`texts_say`). And no plan sends a page back from the
    /// host (`no_kept_source`).
    closed spec fn suits(&self, f: &CheckedPrograms, d: &DeploymentData) -> bool {
        &&& plan_has(f.programs@, *d)
        &&& texts_say(f.programs@)
        &&& programs_fit(*d, data_of_all(f.programs@))
        &&& no_kept_source(d.den())
    }

    closed spec fn holds(b: &EagerBackend<V::D>, l: LaunchData) -> bool {
        has_text_among(V::held(&b.inner()), l.digest@)
    }

    fn check(&self, given: Vec<NamedGroup>, at: &[u32]) -> (r: Result<
        (CheckedPrograms, Vec<NamedDigest>),
        TargetRefused,
    >) {
        one_mesh(at)?;
        let mut given = given;
        let manifests = pinned(&mut given, "kernel manifests", &self.pins.kernel_manifests)?;
        check_kind::<K>(manifests.as_slice())?;
        let runtime = pinned(&mut given, "TPU runtime", &self.pins.runtime)?;
        if runtime.len() != 1 {
            let why = "it is one file, the plugin's library".to_owned();
            return Err(files_refused("TPU runtime", why));
        }
        let texts = take(&mut given, "code objects")?;
        let compiled = take(&mut given, "compiled programs")?;
        if !given.is_empty() {
            let group = given.remove(0).0;
            let why = left_over(group.as_str());
            return Err(TargetRefused::Files { group, why, held: None });
        }
        let programs = match join_programs::<V>(manifests.as_slice(), texts, compiled) {
            Ok(x) => x,
            Err((group, why)) => return Err(files_refused(group, why)),
        };
        let f = CheckedPrograms { runtime, manifests, programs };
        let mut digests: Vec<NamedDigest> = Vec::new();
        digests.push(("kernel manifests".to_owned(), self.pins.kernel_manifests));
        digests.push(("TPU runtime".to_owned(), self.pins.runtime));
        proof {
            reveal(files_pinned);
            reveal_strlit("kernel manifests");
            reveal_strlit("TPU runtime");
            assert("kernel manifests"@.len() == 16 && "TPU runtime"@.len() == 11);
            assert(digests@[0].0@ == "kernel manifests"@);
            assert(digests@[1].0@ == "TPU runtime"@);
        }
        Ok((f, digests))
    }

    fn openers(
        &self,
        f: CheckedPrograms,
        d: &DeploymentData,
        at: &[u32],
        step_limit_secs: u32,
    ) -> (r: Result<Vec<EagerOpener<V::Opener>>, TargetRefused>) {
        one_mesh(at)?;
        if step_limit_secs == 0 || step_limit_secs > LONGEST_STEP_SECS {
            let why = "a step's limit is 1 to 600 seconds, not ".to_owned().concat(
                step_limit_secs.to_string().as_str(),
            );
            return Err(TargetRefused::Device { why, held: None });
        }
        if !check_none_sent_back(d) {
            return Err(TargetRefused::Device { why: SENDS_BACK.to_owned(), held: None });
        }
        if let Err(why) = check_plan(f.programs.as_slice(), d) {
            return Err(files_refused("code objects", why));
        }
        if let Err(why) = check_data(f.programs.as_slice(), d) {
            return Err(files_refused("code objects", why));
        }
        if let Err(why) = check_texts(f.programs.as_slice()) {
            return Err(files_refused("code objects", why));
        }
        proof {
            reveal(files_pinned);
        }
        let mut runtime = f.runtime;
        match V::opener(runtime.remove(0), f.programs, step_limit_secs) {
            Ok(opener) => {
                let mut out: Vec<EagerOpener<V::Opener>> = Vec::new();
                out.push(EagerOpener { opener });
                Ok(out)
            },
            Err(why) => Err(TargetRefused::Device { why, held: None }),
        }
    }

    fn has_code(b: &EagerBackend<V::D>, l: &LaunchData) -> (r: bool) {
        V::has_program(b.device(), l.digest.as_slice())
    }
}

/// What a launch of each of the programs `files` takes and gives.
// verus-lint: allow(no-new-open-spec): one field of each, which the target's theorem speaks of
pub open spec fn data_held<'a>(files: Seq<LoadedFile>) -> Seq<&'a ProgramWire> {
    Seq::new(files.len(), |i: int| &files[i].wire)
}

// verus-lint: allow(bytes): a digest is bytes, as SHA-256 gives them
/// **The pins name the file `file` for the text `text`, for chips of the kind `K`**: one of a set
/// of manifests that has the digest of the pin begins with the line that joins the two, and says
/// that this file was compiled for eight such chips.
pub closed spec fn pins_name<K: ChipKind>(p: MeshPins, text: Seq<u8>, file: Seq<u8>) -> bool {
    exists|manifests: Seq<PinnedFile>, j: int|
        set_pinned(manifests, p.kernel_manifests@) && 0 <= j < manifests.len() && joins(
            (#[trigger] manifests[j]).1@,
            text,
            file,
        ) && is_for_kind::<K>(manifests[j].1@)
}

impl<V: ProgramVendor, K: ChipKind> MeshTarget<V, K> {
    /// **Each program of the open mesh runs the file that the pins name for its text.** A launch
    /// names a program by its text, so whichever program of the device it means, the file is one
    /// that a pinned manifest joins with it, for chips of the target's kind. That the file was
    /// compiled from the text, and for those chips, is the manifest's word, and nothing here shows
    /// it.
    pub proof fn theorem_programs_are_pinned(
        &self,
        f: &CheckedPrograms,
        devices: nat,
        o: &EagerOpener<V::Opener>,
        b: &EagerBackend<V::D>,
    )
        requires
            self.checked(f, devices),
            self.opens(f, o),
            o.files_in(b),
        ensures
            forall|k: int|
                0 <= k < V::held(&b.inner()).len() ==> pins_name::<K>(
                    self.pins(),
                    (#[trigger] V::held(&b.inner())[k]).wire.text_sha256@,
                    V::held(&b.inner())[k].file,
                ),
    {
        reveal(files_pinned);
        o.lemma_files_in(b);
        V::lemma_opened(&o.opener, &b.inner());
        let held = V::held(&b.inner());
        assert forall|k: int| 0 <= k < held.len() implies pins_name::<K>(
            self.pins(),
            (#[trigger] held[k]).wire.text_sha256@,
            held[k].file,
        ) by {
            let p = f.programs@[k];
            assert(held[k] == files_of(f.programs@)[k]);
            assert(p.hashed());
            p.lemma_data();
            p.lemma_named(f.manifests@);
            let j = choose|j: int|
                0 <= j < f.manifests@.len() && joins(
                    (#[trigger] f.manifests@[j]).1@,
                    p.digest(),
                    p.file(),
                );
            assert(set_pinned(f.manifests@, self.pins.kernel_manifests@));
            assert(joins(f.manifests@[j].1@, held[k].wire.text_sha256@, held[k].file));
            let chip = choose|chip: Seq<char>| #[trigger]
                K::is_chip(chip) && all_made_for(f.manifests@, encode_utf8(chip));
            lemma_made_for(f.manifests@, encode_utf8(chip), j);
            assert(is_for_kind::<K>(f.manifests@[j].1@));
        }
    }

    /// **A checked mesh is one device**, and no plan that suits it sends a page back from the host.
    pub proof fn theorem_one_mesh(&self, f: &CheckedPrograms, devices: nat, d: &DeploymentData)
        requires
            self.checked(f, devices),
            self.suits(f, d),
        ensures
            devices == 1,
            no_kept_source(d.den()),
    {
    }

    /// **What the start shows of each program and its text**, for the programs that the open mesh's
    /// view names, in its order: the text begins with the lines that say the program's data, the
    /// digest by which a launch names the program is the SHA-256 of that text, and the claim speaks
    /// of the program. No call changes that list, so it is said of the handle that a session holds
    /// later too (`same_devices`). That the compiled file was made from the text is not said: it is
    /// believed (`xla-file-of-text`).
    pub proof fn theorem_files_say(
        &self,
        f: &CheckedPrograms,
        devices: nat,
        d: &DeploymentData,
        o: &EagerOpener<V::Opener>,
        b: &EagerBackend<V::D>,
    )
        requires
            self.checked(f, devices),
            self.suits(f, d),
            self.opens(f, o),
            o.files_in(b),
        ensures
            files_say(b.view().programs, f.texts()),
    {
        o.lemma_files_in(b);
        V::lemma_opened(&o.opener, &b.inner());
        let held = V::held(&b.inner());
        reveal(files_pinned);
        reveal(texts_say);
        reveal(files_say);
        f.lemma_texts();
        b.lemma_view();
        let files = b.view().programs;
        assert(files == as_programs(held));
        assert forall|k: int|
            #![trigger files[k]]
            #![trigger f.texts()[k]]
            0 <= k < files.len() implies text_says(f.texts()[k].bytes, files[k].0)
            && files[k].0.text_sha256@ == spec_sha256(f.texts()[k].bytes) && ported(files[k].0) by {
            let p = f.programs@[k];
            assert(held[k] == files_of(f.programs@)[k]);
            assert(p.hashed() && has_its_ports(held[k]));
            p.lemma_hashed();
            p.lemma_data();
        }
    }

    /// **The open mesh has just the programs whose data were held to the plan**: what `suits` says
    /// of the data is said of what the device goes by when it launches.
    pub proof fn theorem_programs_fit(
        &self,
        f: &CheckedPrograms,
        d: &DeploymentData,
        o: &EagerOpener<V::Opener>,
        b: &EagerBackend<V::D>,
    )
        requires
            self.suits(f, d),
            self.opens(f, o),
            o.files_in(b),
        ensures
            mesh_fits::<V>(*d, *b),
    {
        o.lemma_files_in(b);
        V::lemma_opened(&o.opener, &b.inner());
        assert(data_held(V::held(&b.inner())) =~= data_of_all(f.programs@));
    }

    /// The same of every device that was opened with the files of its opener, as a start opens
    /// them.
    pub proof fn theorem_opened_fit(
        &self,
        f: &CheckedPrograms,
        d: &DeploymentData,
        os: MeshOpeners<V>,
        devs: MeshDevices<V>,
    )
        requires
            self.suits(f, d),
            files_kept(os, devs),
            forall|i: int| 0 <= i < os.len() ==> self.opens(f, &(#[trigger] os[i]).opener),
        ensures
            forall|i: int| 0 <= i < devs.len() ==> mesh_fits::<V>(*d, #[trigger] devs[i]),
    {
        reveal(files_kept);
        assert forall|i: int| 0 <= i < devs.len() implies mesh_fits::<V>(
            *d,
            #[trigger] devs[i],
        ) by {
            assert(self.opens(f, &os[i].opener));
            self.theorem_programs_fit(f, d, &os[i].opener, &devs[i]);
        }
    }

    /// Every device that was opened with the files of its opener runs the files that the pins name,
    /// as a start opens them.
    pub proof fn theorem_opened_pinned(
        &self,
        f: &CheckedPrograms,
        devices: nat,
        os: MeshOpeners<V>,
        devs: MeshDevices<V>,
    )
        requires
            self.checked(f, devices),
            files_kept(os, devs),
            forall|i: int| 0 <= i < os.len() ==> self.opens(f, &(#[trigger] os[i]).opener),
        ensures
            forall|i: int|
                0 <= i < devs.len() ==> mesh_pinned::<V, K>(self.pins(), #[trigger] devs[i]),
    {
        reveal(files_kept);
        reveal(mesh_pinned);
        assert forall|i: int| 0 <= i < devs.len() implies mesh_pinned::<V, K>(
            self.pins(),
            #[trigger] devs[i],
        ) by {
            assert(self.opens(f, &os[i].opener));
            self.theorem_programs_are_pinned(f, devices, &os[i].opener, &devs[i]);
        }
    }

    /// **A launch that the mesh has code for runs a program of the device**, one whose text has the
    /// digest that the launch names, and the file of that program is the one that the pins name for
    /// this text.
    pub proof fn theorem_launch_runs_its_file(
        &self,
        f: &CheckedPrograms,
        devices: nat,
        o: &EagerOpener<V::Opener>,
        b: &EagerBackend<V::D>,
        l: LaunchData,
    )
        requires
            self.checked(f, devices),
            self.opens(f, o),
            o.files_in(b),
            Self::holds(b, l),
        ensures
            exists|k: int|
                0 <= k < V::held(&b.inner()).len() && (#[trigger] V::held(
                    &b.inner(),
                )[k]).wire.text_sha256@ == l.digest@ && pins_name::<K>(
                    self.pins(),
                    l.digest@,
                    V::held(&b.inner())[k].file,
                ),
    {
        reveal(has_text_among);
        self.theorem_programs_are_pinned(f, devices, o, b);
    }
}

} // verus!
