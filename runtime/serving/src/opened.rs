//! **The one startup** (`open`), for any target and any library: from plain data to a certified
//! deployment on open devices, in one call. It checks every file against its pin, converts the
//! model and the plan, has the plan verifier check them against the declarations of the target's
//! own kernels, compares the load plan's host memory with what the host has, reads every weight's
//! elements, and only then opens a device. No caller holds a certified plan or an open device
//! apart: both are inside `OpenedTarget`.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
mod codes;

use crate::refused::{
    devices as devices_refused, host_memory as host_refused, startup as startup_refused, file_text,
    plan as plan_refused, target as target_refused,
};
use crate::forever::forever;
use crate::refused::TargetNotOpened;
use codes::check_codes;
use coral_runtime_execution::session::opened_plans::{stays::CopyStreamRefusal, OpenedPlans};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_runner::host_memory::{fits_host, host_memory, HostMemory};
use coral_runtime_runner::loader::same_words;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_ir::each_part::Threaded;
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_ir::model::ModelData;
use coral_plan_devices::model_bytes::model_digest;
use coral_plan_verifier::model_wire::model_of;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_dataflow::table_writer::NamedArguments;
use coral_plan_verifier::verify::verify_deployment_by;
use coral_plan_schema::open::{
    ArgumentPlaces, HostCopyQueue, HostPieceWire, FileGroup, GroupDigest, NamedFile, OpenConfig,
    OpenRefusedWire, OpenedWith, OtherOperator, WeightBytes,
};
use coral_runtime_plugin::plugin::backend::{Backend, FaultAt, HostKernel, HostKernelIn};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::pieces::{digests_of_files, FileBytes};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::{closes, lemma_rest_closes};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::close::at_rest;
use coral_runtime_plugin::plugin::close::Closed;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices, OpenedParts};
use coral_runtime_plugin::plugin::pinned::NamedBytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_rows::seal_for;
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_plugin::plugin::serving::seal::OpenSeal;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::{startup_says, pins_of};
use coral_runtime_plugin::plugin::target::{NamedGroup as Group, NamedDigest as Digest, ServedTarget};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
use vstd::thread::{spawn, JoinHandle};
#[cfg(verus_keep_ghost)]
use {
    coral_plan_devices::contract_bytes::key::tree_bytes,
    coral_plan_devices::declared::all_declared,
    coral_plan_devices::model_bytes::model_tree,
    coral_plan_ir::model::model_matches,
    coral_plan_verifier::{
        from_wire::plan_is,
        model_wire::same_model,
        verify::{library_facts, verified, VerifiedDeployment},
    },
    coral_plan_schema::model::ModelWire,
    coral_runtime_plugin::plugin::checkpoint::{
        nats,
        served::{serves_checkpoint, Checkpoint},
    },
    coral_runtime_plugin::plugin::step_rule::{rule_checked, rule_of_row},
    coral_runtime_plugin::plugin::joined::opened_once,
    coral_runtime_plugin::plugin::open::{
        device_of_target, devices_of_targets, devices_opened, each_new, files_kept, opened_new,
    },
    coral_runtime_plugin::plugin::pinned::{set_list, set_pinned},
    coral_tcb::digest::{spec_file_digest, spec_sha256},
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::plan_verifier::{
        env_matches, is_host, plans_have_contracts, Deployment,
    },
    coral_spec::execution::session::{PinnedFiles, PinnedStartup},
    coral_spec::model::value::RuleIx,
};

/// For tests: `check_codes`, in a build with `--cfg coral_fake_driver`, which no served build sets.
/// It is the function that verified startup calls and Verus checks: no function of its own stands
/// behind the cfg.
#[cfg(coral_fake_driver)]
pub use codes::check_codes as codes_on_each;

verus! {

/// `digest` is the SHA-256 of model `m`'s bytes (`model_digest`): different models have different
/// bytes.
#[verifier::opaque]
pub open spec fn model_digest_is(digest: [u8; 32], m: ModelData) -> bool {
    digest@ == spec_sha256(tree_bytes(model_tree(m)))
}

/// `files` are the checkpoint files `given`, all of them, in order: each one's bytes, whose digest
/// is the one pinned for it.
#[verifier::opaque]
pub open spec fn weights_are<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    given: Seq<WeightBytes>,
) -> bool {
    files.len() == given.len() && forall|i: int|
        0 <= i < files.len() ==> (#[trigger] files[i]).bytes() == given[i].header@ + given[i].data@
            && spec_file_digest(files[i].bytes()) == given[i].digest@
}

/// `digests` are those of `files`, in order.
#[verifier::opaque]
pub open spec fn digests_of<F: CheckpointFormat>(
    digests: Seq<[u8; 32]>,
    files: Seq<CheckpointFile<F>>,
) -> bool {
    digests.len() == files.len() && forall|i: int|
        0 <= i < digests.len() ==> spec_file_digest(files[i].bytes()) == (#[trigger] digests[i])@
}

/// Every launch of `d` on device id `row`, except a copy, names code that `dev` holds. (A copy
/// carries the backend's own code, which verified startup checked.)
#[verifier::opaque]
pub open spec fn device_loaded<T: ServedTarget>(d: DeploymentData, dev: T::B, row: u64) -> bool {
    forall|c: int, e: int, l: int|
        0 <= c < d.contracts@.len() && 0 <= e < d.contracts@[c].events@.len() && 0 <= l
            < d.contracts@[c].events@[e].launches@.len() ==> {
            let x = #[trigger] d.contracts@[c].events@[e].launches@[l];
            x.device == row && x.peer is None ==> T::holds(&dev, x)
        }
}

/// Every device holds the code of every launch on its device id.
#[verifier::opaque]
pub open spec fn codes_loaded<T: ServedTarget>(d: DeploymentData, devs: Seq<T::B>) -> bool {
    forall|i: int, row: u64|
        0 <= i < devs.len() && (#[trigger] devs[i]).view().device == DeviceId(row as nat)
            ==> #[trigger] device_loaded::<T>(d, devs[i], row)
}

/// Target `t` checked `f` for as many devices as there are, opener `i` opens a device with `f`
/// (`opens`), and device `i` was opened with the files of that opener (`files_in`).
#[verifier::opaque]
pub open spec fn devices_from<T: ServedTarget>(
    t: T,
    f: T::Files,
    os: Seq<AtDevice<T::Opener>>,
    devs: Seq<T::B>,
) -> bool {
    &&& t.checked(&f, devs.len()) && files_kept(os, devs)
    &&& forall|i: int| 0 <= i < os.len() ==> t.opens(&f, &(#[trigger] os[i]).opener)
}

/// Target `t` checked `f` for `devices` devices, and plan `d` suits these files by the target's own
/// word (`ServedTarget::suits`).
#[verifier::opaque]
pub open spec fn plan_suits<T: ServedTarget>(
    t: T,
    f: T::Files,
    devices: nat,
    d: DeploymentData,
) -> bool {
    t.checked(&f, devices) && t.suits(&f, &d)
}

/// **The devices `devs` were opened by target `t` for `c`, to run plan `d`**: `t` checked the files
/// `f`, opener `i` of `os` opened device `i` with them, as many as `c` names; `d` is the plan that
/// `c` holds and suits those files by the target's own word; and the code of each launch that is no
/// copy is on its device.
// verus-lint: allow(no-new-open-spec): what the claim says of verified startup beside `read_from`; a reader of the claim has to see it
pub open spec fn opened_by<T: ServedTarget>(
    t: T,
    f: T::Files,
    os: Seq<AtDevice<T::Opener>>,
    devs: Seq<T::B>,
    d: DeploymentData,
    c: OpenConfig,
) -> bool {
    &&& devices_from::<T>(t, f, os, devs) && devs.len() == c.devices@.len()
    &&& plan_is(c.plan, d) && plan_suits::<T>(t, f, devs.len(), d) && every_launch_loaded::<T>(
        d,
        devs,
    )
}

/// **The code of every launch is on its device**: each launch of `d` that is no copy, on a device
/// id that is not a host's, has an open device with that id, which holds the code that the launch
/// names. So this covers a plan's launches on every rank, each on its own device.
#[verifier::opaque]
pub open spec fn every_launch_loaded<T: ServedTarget>(d: DeploymentData, devs: Seq<T::B>) -> bool {
    forall|c: int, e: int, l: int|
        0 <= c < d.contracts@.len() && 0 <= e < d.contracts@[c].events@.len() && 0 <= l
            < d.contracts@[c].events@[e].launches@.len() ==> {
            let x = #[trigger] d.contracts@[c].events@[e].launches@[l];
            x.peer is None && x.device < d.den().devices.len() && !(
            d.den().devices[x.device as int].kind is Host) ==> exists|i: int|
                0 <= i < devs.len() && (#[trigger] devs[i]).view().device == DeviceId(
                    x.device as nat,
                ) && T::holds(&devs[i], x)
        }
}

/// **The open devices are those of `d`'s table**: each device of it that is no host has a handle,
/// and each handle is that of a device of the table.
#[verifier::opaque]
pub open spec fn table_opened<B: Backend>(d: Deployment, devs: Seq<B>) -> bool {
    &&& forall|x: DeviceId|
        x.0 < d.devices.len() && !#[trigger] is_host(d.devices, x) ==> exists|i: int|
            0 <= i < devs.len() && (#[trigger] devs[i]).view().device == x
    &&& forall|i: int|
        0 <= i < devs.len() ==> {
            let x = (#[trigger] devs[i]).view().device;
            x.0 < d.devices.len() && !is_host(d.devices, x)
        }
}

/// The parts of verified startup are of the whole table.
proof fn lemma_table<B: Backend>(p: OpenedParts<B>, d: Deployment)
    requires
        p.right(d),
    ensures
        table_opened(d, p.devs@),
{
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(each_new);
    reveal(opened_once);
    reveal(opened_new);
    reveal(devices_of_targets);
    reveal(device_of_target);
    reveal(table_opened);
    let (devs, ids) = (p.devs@, p.device_ids@);
    assert forall|x: DeviceId|
        x.0 < d.devices.len() && !#[trigger] is_host(d.devices, x) implies exists|i: int|
        0 <= i < devs.len() && (#[trigger] devs[i]).view().device == x by {
        assert(!(d.devices[x.0 as int].kind is Host));
        let i = choose|i: int| 0 <= i < ids.len() && #[trigger] ids[i] == x.0 as int;
        assert(devs[i].view().device == x);
    }
    assert forall|i: int| 0 <= i < devs.len() implies {
        let x = (#[trigger] devs[i]).view().device;
        x.0 < d.devices.len() && !is_host(d.devices, x)
    } by {
        assert(device_of_target(d, ids[i], p.targets@[i].name));
    }
}

/// The devices are all of `d`'s, and each holds the code of the launches on its own device id: so
/// no launch is without its code.
proof fn lemma_every_launch<T: ServedTarget>(p: OpenedParts<T::B>, d: DeploymentData)
    requires
        p.right(d.den()),
        codes_loaded::<T>(d, p.devs@),
    ensures
        every_launch_loaded::<T>(d, p.devs@),
{
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(each_new);
    reveal(opened_once);
    reveal(opened_new);
    reveal(codes_loaded);
    reveal(device_loaded);
    reveal(every_launch_loaded);
    let (devs, rows) = (p.devs@, p.device_ids@);
    assert forall|c: int, e: int, l: int|
        0 <= c < d.contracts@.len() && 0 <= e < d.contracts@[c].events@.len() && 0 <= l
            < d.contracts@[c].events@[e].launches@.len() implies {
        let x = #[trigger] d.contracts@[c].events@[e].launches@[l];
        x.peer is None && x.device < d.den().devices.len() && !(
        d.den().devices[x.device as int].kind is Host) ==> exists|i: int|
            0 <= i < devs.len() && (#[trigger] devs[i]).view().device == DeviceId(x.device as nat)
                && T::holds(&devs[i], x)
    } by {
        let x = d.contracts@[c].events@[e].launches@[l];
        if x.peer is None && x.device < d.den().devices.len() && !(
        d.den().devices[x.device as int].kind is Host) {
            let i = choose|i: int| 0 <= i < rows.len() && #[trigger] rows[i] == x.device as int;
            assert(devs[i].view().device == DeviceId(x.device as nat));
            assert(device_loaded::<T>(d, devs[i], x.device));
        }
    }
}

/// **The weights that load were checked**, before a device opened: `files` have the SHA-256 `pins`;
/// every weight of the model has its tensor there, each element a finite number; and plan `load` of
/// the deployment loads them, each entry a weight as its file stores it
/// (`CheckedLoadPlan::checked`).
#[verifier::opaque]
pub open spec fn weights_checked<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    o: VerifiedStartup<'static, L, R, F, B, K>,
    load: int,
    files: Seq<CheckpointFile<F>>,
    pins: Seq<[u8; 32]>,
) -> bool {
    o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
        o.served().model(),
        o.served().raw(),
        load,
        files,
        pins,
    )
}

/// What the verified startup `o` is of, whatever it was made for: the certified data is about its
/// own model and means what the library says, its weights are those of its files, and its rule is
/// the one that its row of the decode table describes.
#[verifier::opaque]
spec fn startup_read<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: VerifiedStartup<'static, L, R, F, B, K>) -> bool {
    &&& model_matches(o.served().model(), o.served().raw()) && o.served().raw().den()
        == o.served().d() && o.served().pe() == L::env(o.served().raw())
    &&& rule_of_row::<L::Ops, R>(o.served().raw(), o.step_rule(), o.spec_rule_index())
        && rule_checked::<L::Ops, R>(o.served().d(), o.served().pe(), o.step_rule())
    &&& verified(o.served().d(), o.served().pe()) && all_declared::<L>(o.served().raw())
        && library_facts::<L>(o.served().raw())
    &&& serves_checkpoint::<F, L::Codecs>(
        o.served().d(),
        o.spec_opened_plans().spec_checked_checkpoint().weights(),
        Checkpoint {
            model: o.served().model(),
            files: o.opened_from().files,
            pins: o.opened_from().pins,
        },
    )
}

/// What the engine's startup checked of the weights it was given.
fn weights_read<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'static, L, R, F, B, K>)
    ensures
        weights_checked::<L, R, F, B, K>(
            *o,
            o.opened_from().load_plan,
            o.opened_from().files,
            o.opened_from().pins,
        ),
        o.served().raw().den() == o.served().d(),
        startup_read::<L, R, F, B, K>(*o),
{
    o.facts();
    o.serves_files();
    o.deployment().rule_facts();
    o.deployment().declared_facts();
    proof {
        coral_plan_verifier::verify::lemma_plan_rule_facts::<L>(
            o.served().raw(),
            o.served().keys(),
        );
    }
    proof {
        reveal(startup_read);
        reveal(weights_checked);
    }
}

/// The digests told are the target's pins for `devices` devices, each under its group's name, and
/// no pinned group is left out.
#[verifier::opaque]
pub open spec fn digests_match_pins<T: ServedTarget>(
    t: T,
    devices: nat,
    named_digests: Seq<GroupDigest>,
) -> bool {
    &&& forall|i: int|
        0 <= i < named_digests.len() ==> t.pin((#[trigger] named_digests[i]).name@, devices)
            == Some(named_digests[i].digest)
    &&& forall|name: Seq<char>| #[trigger]
        t.pin(name, devices) is Some ==> exists|i: int|
            0 <= i < named_digests.len() && (#[trigger] named_digests[i]).name@ == name
}

/// `ops` has the operator of this id and these words.
spec fn one_of(ops: Seq<OtherOperator>, id: Seq<char>, words: Seq<u64>) -> bool {
    exists|i: int| 0 <= i < ops.len() && (#[trigger] ops[i]).id@ == id && ops[i].words@ == words
}

/// Plan `d` has the operator of this id and these words.
spec fn plan_has(d: DeploymentData, id: Seq<char>, words: Seq<u64>) -> bool {
    exists|i: int|
        0 <= i < d.policy.ops@.len() && (#[trigger] d.policy.ops@[i]).id@ == id
            && d.policy.ops@[i].attributes@ == words
}

/// The operator that node `n` of model `m`'s graph computes. A row of the model's table that no
/// node uses is no node's.
spec fn computed_at(m: ModelData, n: int) -> Option<RegisteredSpec> {
    if m.graph.nodes@[n].op < m.ops@.len() {
        Some(m.ops@[m.graph.nodes@[n].op as int])
    } else {
        None
    }
}

/// A node of model `m`'s graph computes the operator of this id and these words.
spec fn model_computes(m: ModelData, id: Seq<char>, words: Seq<u64>) -> bool {
    exists|n: int|
        0 <= n < m.graph.nodes@.len() && (#[trigger] computed_at(m, n) matches Some(o) && o.id@
            == id && o.attributes@ == words)
}

/// A node of model `m`'s graph computes an operator of this id, with any words.
spec fn model_names(m: ModelData, id: Seq<char>) -> bool {
    exists|n: int|
        0 <= n < m.graph.nodes@.len() && (#[trigger] computed_at(m, n) matches Some(o) && o.id@
            == id)
}

/// **`ops` are the operators of plan `d`, each its id and its words, that no node of model `m`'s
/// graph computes**, all of them and no other; and each says whether the model computes one of its
/// id.
#[verifier::opaque]
spec fn others_are(ops: Seq<OtherOperator>, m: ModelData, d: DeploymentData) -> bool {
    &&& forall|id: Seq<char>, words: Seq<u64>| #[trigger]
        one_of(ops, id, words) <==> plan_has(d, id, words) && !model_computes(m, id, words)
    &&& forall|i: int|
        0 <= i < ops.len() ==> (#[trigger] ops[i]).id_in_model == model_names(m, ops[i].id@)
}

/// `w` tells what `c` gave: the digest of a checked model that is the one `c` names, the operators
/// of the plan of `c` that no node of this model's graph computes (`others_are`), each checkpoint
/// file's pinned SHA-256, in order, and its devices.
pub closed spec fn matches_config(w: OpenedWith, c: OpenConfig) -> bool {
    &&& exists|m: ModelData, d: DeploymentData| #[trigger]
        same_model(c.model, m) && #[trigger] plan_is(c.plan, d) && model_digest_is(w.model, m)
            && others_are(w.other_operators@, m, d)
    &&& w.weights@.len() == c.weights@.len()
    &&& forall|i: int|
        0 <= i < c.weights@.len() ==> #[trigger] w.weights@[i]@ == c.weights@[i].digest@
    &&& w.devices@ == c.devices@
}

/// `p` are the digests of what `c` gave, one a file: those that `c` pins for the checkpoint's
/// files, in order, and that of the bytes of model `m`. `m` is the model that is served:
/// `opened_for` ties it to the one that `c` names.
#[verifier::opaque]
pub open spec fn pins_are(p: PinnedFiles, m: ModelData, c: OpenConfig) -> bool {
    &&& p.checkpoint.len() == c.weights@.len() && forall|i: int|
        0 <= i < c.weights@.len() ==> #[trigger] p.checkpoint[i] == c.weights@[i].digest@
    &&& p.model == spec_sha256(tree_bytes(model_tree(m)))
}

/// **`o` was read from what `c` gave, and how**: `v` is a deployment about the model that `c`
/// names, which the plan verifier's check passes (`verified`), and in which every unit that is no
/// work of the host and no checked copy runs a contract that the library's own kernels declare
/// (`all_declared`); `at` is the decode rule and its number; `files.0` are the checkpoint files of
/// `c`, with the digests `files.1`. The meaning of the operators is the library's, the weights are
/// what those files hold, and the digests in `o` are those of these files.
///
/// What the check found stands here by name, for a value under an `exists` need not come from the
/// verifier. Of what an accepted deployment holds (`VerifiedPlan::inv`, coral-plan-verifier) this
/// leaves out what a client is not told: how the session keeps state between records, the order of
/// a buffer's writers, the forms of the plans' keys and of what they read out, and that an output
/// lies in its contract's writes.
#[verifier::opaque]
pub open spec fn read_as<L: SessionLibrary, R: StepRule<L::Ops>, F: CheckpointFormat>(
    o: PinnedStartup,
    c: OpenConfig,
    v: VerifiedDeployment<'static, L>,
    at: (RuleIx, R),
    files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
) -> bool {
    &&& o == startup_says::<L, R>(v, at, o.weights, o.pins) && pins_are(o.pins, v.model(), c)
    &&& same_model(c.model, v.model()) && model_matches(v.model(), v.raw()) && v.raw().den()
        == v.d() && v.pe() == L::env(v.raw())
    &&& verified(v.d(), v.pe()) && all_declared::<L>(v.raw())
    &&& rule_of_row::<L::Ops, R>(v.raw(), at.1, at.0) && rule_checked::<L::Ops, R>(
        v.d(),
        v.pe(),
        at.1,
    )
    &&& weights_are(files.0, c.weights@) && serves_checkpoint::<F, L::Codecs>(
        o.d,
        o.weights,
        Checkpoint { model: v.model(), files: files.0, pins: files.1 },
    )
}

/// **`o` was read from what `c` gave, with the decode rule `at.1`, which has number `at.0`**
/// (`read_as`): every field of it, the deployment, its meaning, the declared contracts, the
/// weights, the rule and the digests. The release claim says only which digests its startup names;
/// this says that the rest was read from those files.
///
/// The rule stands outside the `exists`: two rules of one type can have the same id and words and
/// still differ, so whoever says this names the very rule that runs.
#[verifier::opaque]
pub open spec fn read_from<L: SessionLibrary, R: StepRule<L::Ops>, F: CheckpointFormat>(
    o: PinnedStartup,
    c: OpenConfig,
    at: (RuleIx, R),
) -> bool {
    exists|v: VerifiedDeployment<'static, L>, files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>)|
     #[trigger]
        read_as::<L, R, F>(o, c, v, at, files)
}

/// Where the devices of an open target came from: the target, its checked files and the openers.
type OpenedFrom<T> = (T, <T as ServedTarget>::Files, Seq<AtDevice<<T as ServedTarget>::Opener>>);

/// **An open target with what it was opened for**: the certified deployment (the plan, the model
/// and the verifier's proof about them), the devices opened for exactly that deployment, and the
/// checkpoint's checked bytes for the loader. Only `open` makes one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "`from` is for the proofs alone"))]
pub struct OpenedTarget<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> {
    devices: OpenedParts<T::B>,
    weights: Vec<CheckpointFile<F>>,
    startup: VerifiedStartup<'static, L, R, F, T::B, K>,
    with: OpenedWith,
    /// The one seal of the session that these devices are of: what it was opened from.
    seal: Tracked<OpenSeal>,
    /// Where the devices came from.
    from: Ghost<OpenedFrom<T>>,
}

/// Verified startup was made from these files, whose digests are told, its model is the one whose
/// digest is told, and it still has the host's units.
#[verifier::opaque]
spec fn checked_parts<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    o: VerifiedStartup<'static, L, R, F, B, K>,
    files: Seq<CheckpointFile<F>>,
    w: OpenedWith,
) -> bool {
    &&& o.opened_from().files == files && o.opened_from().pins == w.weights@
    &&& digests_of(w.weights@, files) && model_digest_is(w.model, o.served().model())
    &&& o.spec_opened_plans().units_own()
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> OpenedTarget<L, R, F, T, K> {
    /// Verified startup is the engine's own, on these files: the plan is certified for this model,
    /// every weight of the model is in the files, each element finite, and the plans serve this
    /// rule. The devices were opened for that plan, each with the files that the target checked
    /// (what that means is the target's `checked` and `opens` and its opener's `files_in`), and
    /// hold the code of every launch. The digests are those of the checkpoint's files, and the
    /// target's pins.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& checked_parts::<L, R, F, T::B, K>(self.startup, self.weights@, self.with)
        &&& self.devices.right(self.startup.served().d()) && codes_loaded::<T>(
            self.startup.served().raw(),
            self.devices.devs@,
        )
        &&& devices_from::<T>(self.from@.0, self.from@.1, self.from@.2, self.devices.devs@)
        &&& digests_match_pins(self.from@.0, self.with.devices@.len(), self.with.files@)
        &&& plan_suits::<T>(
            self.from@.0,
            self.from@.1,
            self.devices.devs@.len(),
            self.startup.served().raw(),
        )
        &&& seal_for::<L, R, F, T::B, K>(self.seal@, self.startup, self.devices.devs@)
    }

    /// The engine's startup.
    pub closed spec fn startup_v(&self) -> VerifiedStartup<'static, L, R, F, T::B, K> {
        self.startup
    }

    /// The checkpoint files it holds.
    pub closed spec fn weights(&self) -> Seq<CheckpointFile<F>> {
        self.weights@
    }

    /// The target it opened.
    pub closed spec fn target(&self) -> T {
        self.from@.0
    }

    /// The files that its target checked, with which its devices were opened.
    pub closed spec fn checked_files(&self) -> T::Files {
        self.from@.1
    }

    /// The session's one seal.
    pub closed spec fn ghost_seal(&self) -> OpenSeal {
        self.seal@
    }

    /// What it reports.
    pub closed spec fn with(&self) -> OpenedWith {
        self.with
    }

    /// **It was opened for `c`**: its model is the one that `c` names, and its plan the one that
    /// `c` holds; its checkpoint files are those of `c`, in order, each with the SHA-256 that `c`
    /// gives; its load plan and the shape of a row are those of `c`; and the devices are those of
    /// `c`. The plan of `c` is a proposal, checked from scratch: its load plan loads those files'
    /// weights, each element of them a finite number, the plan suits the target's files by the
    /// target's own word (`lemma_suits`), and the code of every launch is on the launch's own
    /// device.
    pub closed spec fn opened_for(&self, c: OpenConfig) -> bool {
        &&& same_model(c.model, self.startup.served().model()) && plan_is(
            c.plan,
            self.startup.served().raw(),
        ) && weights_are(self.weights@, c.weights@)
        &&& self.startup.opened_from().load_plan == c.load_plan
            && self.startup.opened_from().row_shape == nats(c.input_token_shape@)
        &&& self.with.devices@ == c.devices@ && self.devices.devs@.len() == c.devices@.len()
        &&& weights_checked::<L, R, F, T::B, K>(
            self.startup,
            c.load_plan as int,
            self.weights@,
            self.with.weights@,
        )
        &&& self.loaded() && self.suited() && table_opened(
            self.startup.served().d(),
            self.devices.devs@,
        )
        &&& read_as::<L, R, F>(
            OpenSeal::says(&self.seal@),
            c,
            self.startup.served(),
            (self.startup.spec_rule_index(), self.startup.step_rule()),
            (self.weights@, self.with.weights@),
        ) && library_facts::<L>(self.startup.served().raw())
    }

    /// The certified plan suits the files that the target checked, which are the ones that the
    /// devices were opened with.
    pub closed spec fn suited(&self) -> bool {
        devices_from::<T>(self.from@.0, self.from@.1, self.from@.2, self.devices.devs@)
            && plan_suits::<T>(
            self.from@.0,
            self.from@.1,
            self.handles().len(),
            self.startup.served().raw(),
        )
    }

    /// The files that the seal names are those of `c`, by their digests, the model is that of `c`,
    /// and all that the seal says was read from them.
    pub proof fn lemma_pins(self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            pins_are(OpenSeal::says(&self.ghost_seal()).pins, self.startup_v().served().model(), c),
            same_model(c.model, self.startup_v().served().model()),
            read_from::<L, R, F>(
                OpenSeal::says(&self.ghost_seal()),
                c,
                (self.startup_v().spec_rule_index(), self.startup_v().step_rule()),
            ),
            self.handles().len() == c.devices@.len() && self.with().devices@ == c.devices@,
    {
        reveal(read_as);
        reveal(read_from);
    }

    /// **By which target, with which files and for which plan its devices were opened**
    /// (`opened_by`), of a target opened for `c`: the files are `x.0`, which the target checked and
    /// the certified plan suits by the target's own word, and `x.1` are the openers.
    pub proof fn lemma_suits(self, c: OpenConfig) -> (x: (T::Files, Seq<AtDevice<T::Opener>>))
        requires
            self.opened_for(c),
        ensures
            x.0 == self.checked_files(),
            opened_by::<T>(
                self.target(),
                x.0,
                x.1,
                self.handles(),
                self.startup_v().served().raw(),
                c,
            ),
            self.target().checked(&x.0, self.handles().len()) && self.target().suits(
                &x.0,
                &self.startup_v().served().raw(),
            ),
    {
        reveal(plan_suits);
        (self.from@.1, self.from@.2)
    }

    /// **Its handles are those of the plan's table, and no other**, of a target opened for `c`. So
    /// one handle means one device beside the hosts.
    pub proof fn lemma_table_opened(self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            table_opened(self.startup_v().served().d(), self.handles()),
    {
    }

    /// **Each unit of its plan names a contract that the plan has**, of a target opened for `c`:
    /// the plan verifier said yes to the very plan for which the devices were opened
    /// (`lemma_suits`).
    pub proof fn lemma_plan_has_contracts(self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            self.startup_v().served().raw().den() == self.startup_v().served().d(),
            plans_have_contracts(self.startup_v().served().d()),
    {
        reveal(read_as);
    }

    /// **Its plan's tables are read by the server's own lists**, of a target opened for `c`: what
    /// the plan verifier found of them (`library_facts`), and the operators and number formats
    /// that the seal names are those of that environment.
    pub proof fn lemma_plan_by_library(self, c: OpenConfig)
        requires
            self.opened_for(c),
        ensures
            library_facts::<L>(self.startup_v().served().raw()),
            env_matches(
                L::env(self.startup_v().served().raw()),
                OpenSeal::says(&self.ghost_seal()).sem,
            ),
    {
        reveal(read_as);
    }

    /// The code of every launch of the plan is on the launch's own device.
    pub closed spec fn loaded(&self) -> bool {
        every_launch_loaded::<T>(self.startup.served().raw(), self.devices.devs@)
    }

    /// `c` is the close of its own devices: each one, in order, at rest. A `Closed` alone does not
    /// say whose devices ended.
    pub closed spec fn closed_by(&self, c: Closed) -> bool {
        &&& c.views().len() == self.devices.devs@.len()
        &&& forall|i: int|
            0 <= i < self.devices.devs@.len() ==> at_rest(
                self.devices.devs@[i].view(),
                #[trigger] c.views()[i],
            )
    }

    /// The devices' handles, in the order of the plan's table.
    pub closed spec fn handles(&self) -> Seq<T::B> {
        self.devices.devs@
    }

    /// `c` is the close of its own devices, each once and in order, whatever was done with them
    /// since they were open: all that was handed to a device had ended, and no graph of it is left.
    /// A session that took the devices closes them so.
    pub closed spec fn ended_by(&self, c: Closed) -> bool {
        closes(self.handles(), c)
    }

    /// The engine's startup, on the files held and their digests: `VerifiedStartup::premises` of it
    /// gives `weights_loaded`, of the checkpoint that these files are.
    pub fn startup(&self) -> (o: &VerifiedStartup<'static, L, R, F, T::B, K>)
        ensures
            *o == self.startup_v() && o.checkpoint().files == self.weights() && o.checkpoint().pins
                == self.with().weights@,
    {
        proof {
            use_type_invariant(self);
            reveal(checked_parts);
        }
        &self.startup
    }

    /// **What it was opened with.** The digests of the target's own files are its pins, one for
    /// each pinned group.
    pub fn opened_with(&self) -> (w: OpenedWith)
        ensures
            forall|c: OpenConfig| #[trigger] self.opened_for(c) ==> matches_config(w, c),
            digests_match_pins(self.target(), w.devices@.len(), w.files@),
    {
        proof {
            use_type_invariant(self);
            reveal(checked_parts);
        }
        let w = &self.with;
        let r = OpenedWith {
            model: w.model,
            weights: slice_to_vec(w.weights.as_slice()),
            files: copy_digests::<T>(
                Ghost(self.from@.0),
                Ghost(w.devices@.len()),
                w.files.as_slice(),
            ),
            devices: slice_to_vec(w.devices.as_slice()),
            other_operators: other_operators(
                self.startup.deployment().model_data(),
                self.startup.deployment().data(),
            ),
            copies: copies_queue(self.startup.plans()),
        };
        proof {
            assert forall|c: OpenConfig| #[trigger] self.opened_for(c) implies matches_config(
                r,
                c,
            ) by {
                reveal(digests_of);
                reveal(weights_are);
                assert forall|i: int| 0 <= i < c.weights@.len() implies #[trigger] r.weights@[i]@
                    == c.weights@[i].digest@ by {
                    let f = self.weights@[i];
                }
                assert(same_model(c.model, self.startup.served().model()) && plan_is(
                    c.plan,
                    self.startup.served().raw(),
                ));
            }
        }
        r
    }

    /// The memory that holds the checkpoint's files, a share of each: once the session has loaded
    /// the weights and dropped its own, whoever has these can give it back when that holds nobody
    /// up.
    pub fn checkpoint_memory(&self) -> (r: Vec<Arc<Vec<u8>>>) {
        let mut r: Vec<Arc<Vec<u8>>> = Vec::with_capacity(self.weights.len());
        for file in self.weights.iter() {
            r.push(file.memory());
        }
        r
    }

    /// **Its parts, for a session.** The devices are those that it held, so what closes them closes
    /// the target's own (`ended_by`).
    pub(crate) fn into_parts(self) -> (r: TargetParts<L, R, F, T::B, K>)
        ensures
            r.startup == self.startup_v() && r.weights@ == r.startup.opened_from().files
                && r.devices.d() == r.startup.served().d(),
            r.devices.handles() == self.handles() && r.startup.spec_opened_plans().units_own(),
            r.seal@ == self.ghost_seal() && seal_for::<L, R, F, T::B, K>(
                r.seal@,
                r.startup,
                r.devices.handles(),
            ),
            forall|c: Closed| closes(self.handles(), c) ==> #[trigger] self.ended_by(c),
    {
        proof {
            use_type_invariant(&self);
            reveal(checked_parts);
        }
        let ghost d = self.startup.served().d();
        TargetParts {
            devices: self.devices.whole(Ghost(d)),
            weights: self.weights,
            startup: self.startup,
            seal: self.seal,
        }
    }

    /// **Closes the devices**: each waits for its streams, then every communicator ends, then the
    /// memory is freed. A fault gives every device up and comes back.
    pub fn close(self) -> (r: Result<Closed, FaultAt>)
        ensures
            r matches Ok(c) ==> self.closed_by(c) && self.ended_by(c),
    {
        proof {
            use_type_invariant(&self);
        }
        let ghost devs = self.devices.devs@;
        let r = self.devices.close(Ghost(self.startup.served().d()));
        proof {
            if r is Ok {
                lemma_rest_closes(devs, r->Ok_0);
            }
        }
        r
    }
}

/// An open target, taken apart for the session that starts over it.
pub(crate) struct TargetParts<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> {
    /// The devices, opened for verified startup's own deployment.
    pub(crate) devices: OpenedDevices<B>,
    /// The checkpoint's files, which verified startup was made from.
    pub(crate) weights: Vec<CheckpointFile<F>>,
    /// The engine's startup.
    pub(crate) startup: VerifiedStartup<'static, L, R, F, B, K>,
    /// The session's one seal, which its gate is made of.
    pub(crate) seal: Tracked<OpenSeal>,
}

/// `f` has the bytes of `w`, whose digest is the one pinned for it.
spec fn file_is<F: CheckpointFormat>(f: CheckpointFile<F>, w: WeightBytes) -> bool {
    f.bytes() == w.header@ + w.data@ && spec_file_digest(f.bytes()) == w.digest@
}

/// The checkpoint files, each checked against its pin; the bytes hashed are the bytes kept. At most
/// `most` threads (and one at least) sum the pieces of all files side by side, so no file waits for
/// a longer one. A refusal is the first refused file's in the order given.
fn check_files<F: CheckpointFormat>(files: Vec<WeightBytes>, most: u64) -> (r: Result<
    Vec<CheckpointFile<F>>,
    OpenRefusedWire,
>)
    ensures
        r matches Ok(x) ==> weights_are(x@, files@),
{
    let ghost given = files@;
    let mut pins: Vec<(String, [u8; 32])> = Vec::new();
    let mut bytes: Vec<FileBytes> = Vec::new();
    for x in it: files
        invariant
            given == files@,
            pins@.len() == it.index@ == bytes@.len(),
            forall|i: int|
                0 <= i < it.index@ ==> (#[trigger] bytes@[i]).header@ == given[i].header@
                    && bytes@[i].data@ == given[i].data@ && pins@[i].1 == given[i].digest,
    {
        pins.push((x.name, x.digest));
        bytes.push(FileBytes { header: Arc::new(x.header), data: Arc::new(x.data) });
    }
    let Some(digests) = digests_of_files(bytes.as_slice(), &Threaded { most }) else {
        return Err(
            OpenRefusedWire::Session {
                why: "a file of the checkpoint is longer than this machine can count".to_owned(),
            },
        );
    };
    let mut out: Vec<CheckpointFile<F>> = Vec::new();
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len() == given.len(),
            pins@.len() == given.len() == digests@.len(),
            out@.len() == i,
            forall|i: int|
                0 <= i < given.len() ==> (#[trigger] bytes@[i]).header@ == given[i].header@
                    && bytes@[i].data@ == given[i].data@ && pins@[i].1 == given[i].digest,
            forall|i: int|
                0 <= i < given.len() ==> (#[trigger] digests@[i])@ == spec_file_digest(
                    bytes@[i].bytes(),
                ),
            forall|k: int| 0 <= k < i ==> file_is(#[trigger] out@[k], given[k]),
        decreases bytes@.len() - i,
    {
        let file = &bytes[i];
        let checked = CheckpointFile::<F>::check_digest(
            file.header.as_slice(),
            file.data.clone(),
            digests[i],
            &pins[i].1,
        );
        match checked {
            Ok(f) => out.push(f),
            Err(why) => return Err(
                OpenRefusedWire::Weight {
                    name: pins[i].0.clone(),
                    why: file_text(&why).to_owned(),
                },
            ),
        }
        i += 1;
    }
    proof {
        reveal(weights_are);
    }
    Ok(out)
}

/// What the thread of all checkpoint files gives back.
type FilesAnswer<F> = Result<Vec<CheckpointFile<F>>, OpenRefusedWire>;

/// [`check_files`] on a thread of its own, which takes the files. The plans are checked meanwhile:
/// their check needs no weight's bytes, and this one needs no plan.
fn check_files_beside<F: CheckpointFormat + Send + 'static>(
    files: Vec<WeightBytes>,
    most: u64,
) -> (h: JoinHandle<FilesAnswer<F>>)
    ensures
        forall|r: FilesAnswer<F>| #[trigger]
            h.predicate(r) ==> (r matches Ok(x) ==> weights_are(x@, files@)),
{
    spawn(
        move || -> (r: FilesAnswer<F>)
            ensures
                r matches Ok(x) ==> weights_are(x@, files@),
            { check_files::<F>(files, most) },
    )
}

/// The files as the backend's checks take them.
fn named(files: Vec<NamedFile>) -> (r: Vec<NamedBytes>) {
    let mut out: Vec<NamedBytes> = Vec::new();
    for file in files {
        out.push((file.name, file.bytes));
    }
    out
}

/// The digest of each checked checkpoint file, as computed from the bytes it holds.
fn weight_digests<F: CheckpointFormat>(files: &[CheckpointFile<F>]) -> (r: Vec<[u8; 32]>)
    ensures
        digests_of(r@, files@),
{
    let mut out: Vec<[u8; 32]> = Vec::new();
    let mut i: usize = 0;
    while i < files.len()
        invariant
            i <= files@.len(),
            out@.len() == i,
            forall|k: int|
                0 <= k < i ==> spec_file_digest(files@[k].bytes()) == (#[trigger] out@[k])@,
        decreases files@.len() - i,
    {
        out.push(files[i].digest());
        i += 1;
    }
    proof {
        reveal(digests_of);
    }
    out
}

/// Whether a node of the model's graph computes the operator `spec`, and whether one computes an
/// operator of its id.
fn computes(m: &ModelData, spec: &RegisteredSpec) -> (r: (bool, bool))
    ensures
        r.0 == model_computes(*m, spec.id@, spec.attributes@) && r.1 == model_names(*m, spec.id@),
{
    let (mut same, mut named) = (false, false);
    let mut n: usize = 0;
    while n < m.graph.nodes.len()
        invariant
            n <= m.graph.nodes@.len(),
            same ==> model_computes(*m, spec.id@, spec.attributes@),
            named ==> model_names(*m, spec.id@),
            forall|k: int|
                0 <= k < n ==> (#[trigger] computed_at(*m, k) matches Some(o) ==> o.id@ == spec.id@
                    ==> named && (o.attributes@ == spec.attributes@ ==> same)),
        decreases m.graph.nodes@.len() - n,
    {
        let op = m.graph.nodes[n].op;
        if op < m.ops.len() as u64 {
            let o = &m.ops[op as usize];
            assert(computed_at(*m, n as int) == Some(*o));
            if same_text(o.id.as_str(), spec.id.as_str()) {
                named = true;
                same = same || same_words(o.attributes.as_slice(), spec.attributes.as_slice());
            }
        }
        n += 1;
    }
    (same, named)
}

/// A list that gets one operator more has that one and all that it had.
proof fn lemma_one_more(ops: Seq<OtherOperator>)
    ensures
        forall|o: OtherOperator| one_of(#[trigger] ops.push(o), o.id@, o.words@),
        forall|o: OtherOperator, id: Seq<char>, words: Seq<u64>|
            one_of(ops, id, words) ==> #[trigger] one_of(ops.push(o), id, words),
{
    assert forall|o: OtherOperator| one_of(#[trigger] ops.push(o), o.id@, o.words@) by {
        assert(ops.push(o)[ops.len() as int] == o);
    }
    assert forall|o: OtherOperator, id: Seq<char>, words: Seq<u64>|
        one_of(ops, id, words) implies #[trigger] one_of(ops.push(o), id, words) by {
        let k = choose|k: int|
            0 <= k < ops.len() && (#[trigger] ops[k]).id@ == id && ops[k].words@ == words;
        assert(ops.push(o)[k] == ops[k]);
    }
}

/// Which queue startup gave the copies to the host's memory. It is told, and nothing is stated of
/// it.
fn copies_queue<U>(plans: &OpenedPlans<U>) -> HostCopyQueue {
    match plans.copy_stream_refusal() {
        None => HostCopyQueue::Own,
        Some(CopyStreamRefusal::NoCopy) => HostCopyQueue::Unused,
        Some(why) => HostCopyQueue::Steps { why: why.refusal_name(), plan: why.plan() },
    }
}

/// The operators of plan `d` that no node of model `m`'s graph computes, in the order of the plan's
/// table.
fn other_operators(m: &ModelData, d: &DeploymentData) -> (r: Vec<OtherOperator>)
    ensures
        others_are(r@, *m, *d),
{
    let specs = &d.policy.ops;
    let mut out: Vec<OtherOperator> = Vec::new();
    let mut i: usize = 0;
    while i < specs.len()
        invariant
            i <= specs@.len() && specs@ == d.policy.ops@,
            forall|k: int|
                0 <= k < out@.len() ==> plan_has(*d, (#[trigger] out@[k]).id@, out@[k].words@)
                    && !model_computes(*m, out@[k].id@, out@[k].words@),
            forall|k: int|
                0 <= k < out@.len() ==> (#[trigger] out@[k]).id_in_model == model_names(
                    *m,
                    out@[k].id@,
                ),
            forall|k: int|
                0 <= k < i ==> model_computes(*m, (#[trigger] specs@[k]).id@, specs@[k].attributes@)
                    || one_of(out@, specs@[k].id@, specs@[k].attributes@),
        decreases specs@.len() - i,
    {
        let spec = &specs[i];
        assert(plan_has(*d, spec.id@, spec.attributes@)) by {
            assert(d.policy.ops@[i as int] == *spec);
        }
        let (same, id_in_model) = computes(m, spec);
        if !same {
            proof {
                lemma_one_more(out@);
            }
            out.push(
                OtherOperator {
                    id: spec.id.as_str().to_owned(),
                    words: slice_to_vec(spec.attributes.as_slice()),
                    id_in_model,
                },
            );
        }
        i += 1;
    }
    proof {
        reveal(others_are);
    }
    out
}

/// The places of the kernels' arguments as verified startup takes them.
fn arguments_of(places: Vec<ArgumentPlaces>) -> (r: Vec<NamedArguments>) {
    let mut out: Vec<NamedArguments> = Vec::new();
    for one in places {
        out.push(NamedArguments { digest: one.digest, places: one.places });
    }
    out
}

/// The groups as the target takes them.
fn groups(files: Vec<FileGroup>) -> (r: Vec<Group>) {
    let mut out: Vec<Group> = Vec::new();
    for group in files {
        out.push((group.name, named(group.files)));
    }
    out
}

/// The digests of `given`, told under the same names, are the target's pins, none left out.
proof fn lemma_digests_match_pins<T: ServedTarget>(
    t: T,
    devices: nat,
    given: Seq<Digest>,
    named_digests: Seq<GroupDigest>,
)
    requires
        named_digests.len() == given.len(),
        forall|i: int|
            0 <= i < given.len() ==> (#[trigger] named_digests[i]).name@ == given[i].0@
                && named_digests[i].digest == given[i].1,
        forall|i: int|
            0 <= i < given.len() ==> t.pin((#[trigger] given[i]).0@, devices) == Some(given[i].1),
        forall|name: Seq<char>| #[trigger]
            t.pin(name, devices) is Some ==> exists|i: int|
                0 <= i < given.len() && (#[trigger] given[i]).0@ == name,
    ensures
        digests_match_pins(t, devices, named_digests),
{
    reveal(digests_match_pins);
    assert forall|i: int| 0 <= i < named_digests.len() implies t.pin(
        (#[trigger] named_digests[i]).name@,
        devices,
    ) == Some(named_digests[i].digest) by {
        assert(t.pin(given[i].0@, devices) == Some(given[i].1));
    }
    assert forall|name: Seq<char>| #[trigger] t.pin(name, devices) is Some implies exists|i: int|
        0 <= i < named_digests.len() && (#[trigger] named_digests[i]).name@ == name by {
        let i = choose|i: int| 0 <= i < given.len() && (#[trigger] given[i]).0@ == name;
        assert(named_digests[i].name@ == name);
    }
}

/// The same names and digests are told as well.
proof fn lemma_same_digests_match_pins<T: ServedTarget>(
    t: T,
    devices: nat,
    a: Seq<GroupDigest>,
    b: Seq<GroupDigest>,
)
    requires
        digests_match_pins(t, devices, a),
        a.len() == b.len(),
        forall|i: int|
            0 <= i < a.len() ==> (#[trigger] b[i]).name@ == a[i].name@ && b[i].digest
                == a[i].digest,
    ensures
        digests_match_pins(t, devices, b),
{
    reveal(digests_match_pins);
    assert forall|i: int| 0 <= i < b.len() implies t.pin((#[trigger] b[i]).name@, devices) == Some(
        b[i].digest,
    ) by {
        assert(t.pin(a[i].name@, devices) == Some(a[i].digest));
    }
    assert forall|name: Seq<char>| #[trigger] t.pin(name, devices) is Some implies exists|i: int|
        0 <= i < b.len() && (#[trigger] b[i]).name@ == name by {
        let i = choose|i: int| 0 <= i < a.len() && (#[trigger] a[i]).name@ == name;
        assert(b[i].name@ == name);
    }
}

/// The digests `files` again, for the caller to keep.
fn copy_digests<T: ServedTarget>(t: Ghost<T>, devices: Ghost<nat>, files: &[GroupDigest]) -> (r:
    Vec<GroupDigest>)
    requires
        digests_match_pins(t@, devices@, files@),
    ensures
        digests_match_pins(t@, devices@, r@),
{
    let mut out: Vec<GroupDigest> = Vec::new();
    let mut i: usize = 0;
    while i < files.len()
        invariant
            i <= files@.len() && out@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] out@[k]).name@ == files@[k].name@ && out@[k].digest
                    == files@[k].digest,
        decreases files@.len() - i,
    {
        out.push(GroupDigest { name: files[i].name.as_str().to_owned(), digest: files[i].digest });
        i += 1;
    }
    proof {
        lemma_same_digests_match_pins(t@, devices@, files@, out@);
    }
    out
}

/// The groups' digests as they are told.
fn group_digests<T: ServedTarget>(t: Ghost<T>, devices: Ghost<nat>, digests: Vec<Digest>) -> (r:
    Vec<GroupDigest>)
    requires
        forall|i: int|
            0 <= i < digests@.len() ==> t@.pin((#[trigger] digests@[i]).0@, devices@) == Some(
                digests@[i].1,
            ),
        forall|name: Seq<char>| #[trigger]
            t@.pin(name, devices@) is Some ==> exists|i: int|
                0 <= i < digests@.len() && (#[trigger] digests@[i]).0@ == name,
    ensures
        digests_match_pins(t@, devices@, r@),
{
    let ghost given = digests@;
    let mut out: Vec<GroupDigest> = Vec::new();
    for named_digests in it: digests
        invariant
            given == digests@ && out@.len() == it.index@,
            forall|i: int|
                0 <= i < out@.len() ==> (#[trigger] out@[i]).name@ == given[i].0@ && out@[i].digest
                    == given[i].1,
    {
        out.push(GroupDigest { name: named_digests.0, digest: named_digests.1 });
    }
    proof {
        lemma_digests_match_pins(t@, devices@, given, out@);
    }
    out
}

/// The ids of the devices in `d`'s table, in order, and the id of its first host. Verified startup
/// checks that each is right for its device.
fn device_ids_of(d: &DeploymentData) -> (r: (Vec<u64>, Option<u64>)) {
    let mut rows: Vec<u64> = Vec::new();
    let mut host: Option<u64> = None;
    let mut i: usize = 0;
    while i < d.devices.len()
        invariant
            i <= d.devices@.len(),
        decreases d.devices@.len() - i,
    {
        match &d.devices[i].kind {
            DeviceKindData::Host => if host.is_none() {
                host = Some(i as u64);
            },
            DeviceKindData::Device { .. } => rows.push(i as u64),
        }
        i += 1;
    }
    (rows, host)
}

/// The first launch of `d` on device id `row` whose code `dev` does not hold.
fn unloaded<T: ServedTarget>(dev: &T::B, d: &DeploymentData, row: u64) -> (r: Option<
    (usize, usize, usize),
>)
    ensures
        r is None ==> device_loaded::<T>(*d, *dev, row),
{
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            forall|c1: int, e: int, l: int|
                0 <= c1 < c && 0 <= e < d.contracts@[c1].events@.len() && 0 <= l
                    < d.contracts@[c1].events@[e].launches@.len() ==> {
                    let x = #[trigger] d.contracts@[c1].events@[e].launches@[l];
                    x.device == row && x.peer is None ==> T::holds(dev, x)
                },
        decreases d.contracts@.len() - c,
    {
        let events = &d.contracts[c].events;
        let mut e: usize = 0;
        while e < events.len()
            invariant
                e <= events@.len(),
                forall|e1: int, l: int|
                    0 <= e1 < e && 0 <= l < events@[e1].launches@.len() ==> {
                        let x = #[trigger] events@[e1].launches@[l];
                        x.device == row && x.peer is None ==> T::holds(dev, x)
                    },
            decreases events@.len() - e,
        {
            let launches = &events[e].launches;
            let mut l: usize = 0;
            while l < launches.len()
                invariant
                    l <= launches@.len(),
                    forall|l1: int|
                        0 <= l1 < l ==> {
                            let x = #[trigger] launches@[l1];
                            x.device == row && x.peer is None ==> T::holds(dev, x)
                        },
                decreases launches@.len() - l,
            {
                if launches[l].device == row && launches[l].peer.is_none() && !T::has_code(
                    dev,
                    &launches[l],
                ) {
                    return Some((c, e, l));
                }
                l += 1;
            }
            assert(launches@ == events@[e as int].launches@);
            assert forall|e1: int, l: int|
                0 <= e1 < e + 1 && 0 <= l < events@[e1].launches@.len() implies {
                let x = #[trigger] events@[e1].launches@[l];
                x.device == row && x.peer is None ==> T::holds(dev, x)
            } by {
                if e1 == e {
                    assert(events@[e1].launches@[l] == launches@[l]);
                }
            }
            e += 1;
        }
        assert(events@ == d.contracts@[c as int].events@);
        assert forall|c1: int, e: int, l: int|
            0 <= c1 < c + 1 && 0 <= e < d.contracts@[c1].events@.len() && 0 <= l
                < d.contracts@[c1].events@[e].launches@.len() implies {
            let x = #[trigger] d.contracts@[c1].events@[e].launches@[l];
            x.device == row && x.peer is None ==> T::holds(dev, x)
        } by {
            if c1 == c {
                assert(d.contracts@[c1].events@[e].launches@[l] == events@[e].launches@[l]);
            }
        }
        c += 1;
    }
    proof {
        reveal(device_loaded);
    }
    None
}

/// All that is checked before a device opens.
struct Checked<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> {
    startup: VerifiedStartup<'static, L, R, F, T::B, K>,
    weights: Vec<CheckpointFile<F>>,
    target: T,
    files: T::Files,
    with: OpenedWith,
    step_limit_secs: u32,
}

impl<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
> Checked<L, R, F, T, K> {
    /// Verified startup is on these files, whose digests are told with the target's pins.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        &&& checked_parts::<L, R, F, T::B, K>(self.startup, self.weights@, self.with)
        &&& self.target.checked(&self.files, self.with.devices@.len()) && digests_match_pins(
            self.target,
            self.with.devices@.len(),
            self.with.files@,
        )
    }
}

/// The load plan's frame fits a host with `has` bytes to give, each parameter at its largest; else
/// both numbers and the largest pieces. A number that no plan has passes: the engine's startup
/// refuses it by its own name.
///
/// `takes`: what the load takes at once, where the card's device says it. That number is compared
/// in place of the frame, in which every weight has its slot at once: such a device gives each copy
/// back as soon as it has it.
fn fits_the_host(d: &DeploymentData, load: usize, takes: Option<u64>, has: u64) -> Result<
    (),
    OpenRefusedWire,
> {
    if let Some(total) = takes {
        return match fits_host(&HostMemory { total, pieces: Vec::new() }, has) {
            Ok(()) => Ok(()),
            Err(full) => {
                let holds = "what the load takes at once, as the card's device says it".to_owned();
                let whole = HostPieceWire { bytes: total, holds, number: None };
                Err(
                    OpenRefusedWire::HostMemory {
                        needs: full.needs,
                        has: full.has,
                        largest: vec![whole],
                    },
                )
            },
        };
    }
    if load >= d.plans.len() {
        return Ok(());
    }
    let params = &d.plans[load].frame.params;
    let mut ints: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < params.len()
        invariant
            i <= params@.len(),
        decreases params@.len() - i,
    {
        ints.push(params[i].1);
        i += 1;
    }
    let m = match host_memory(d, load, ints.as_slice()) {
        Ok(m) => m,
        Err(_) => return Err(
            OpenRefusedWire::Session {
                why: "the load plan's host memory cannot be added up".to_owned(),
            },
        ),
    };
    match fits_host(&m, has) {
        Ok(()) => Ok(()),
        Err(full) => Err(host_refused(d, load, full)),
    }
}

/// The checks of [`open`].
fn check<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat + Send + 'static,
    T: ServedTarget,
    K: HostKernelIn<T::B, L::Ops, L::Codecs, J>,
    I,
    J: 'static,
>(c: OpenConfig, takes: Option<u64>, target: T, kernel: K) -> (r: Result<
    Checked<L, R, F, T, K>,
    TargetNotOpened,
>) where L::Decodes: DecodeAt<L::Ops, R, I>
    ensures
        r matches Ok(x) ==> same_model(c.model, x.startup.served().model()) && plan_is(
            c.plan,
            x.startup.served().raw(),
        ) && weights_are(x.weights@, c.weights@) && x.startup.opened_from().load_plan == c.load_plan
            && x.startup.opened_from().row_shape == nats(c.input_token_shape@) && x.with.devices@
            == c.devices@ && x.target == target,
        r matches Ok(x) ==> weights_checked::<L, R, F, T::B, K>(
            x.startup,
            c.load_plan as int,
            x.weights@,
            x.with.weights@,
        ),
        r matches Ok(x) ==> read_as::<L, R, F>(
            x.startup.says(pins_of(x.startup.served().model(), x.with.weights@)),
            c,
            x.startup.served(),
            (x.startup.spec_rule_index(), x.startup.step_rule()),
            (x.weights@, x.with.weights@),
        ) && library_facts::<L>(x.startup.served().raw()),
{
    let ghost given = c;
    let OpenConfig {
        model,
        plan,
        weights,
        files,
        load_plan: load,
        input_token_shape: row_shape,
        argument_places: arguments,
        declaration_origins: origins,
        devices,
        host_memory_bytes: has,
        step_limit_secs,
        checkpoint_check_threads: threads,
    } = c;
    if devices.is_empty() {
        return Err(TargetNotOpened::before_any_gpu(OpenRefusedWire::NoDevice));
    }
    // First, as it needs no weight: a device that the target does not open, or a file off its pin,
    // is refused at once.

    let (files, digests) = match target.check(groups(files), devices.as_slice()) {
        Ok(x) => x,
        Err(why) => return Err(target_refused(why)),
    };
    if load > usize::MAX as u64 {
        return Err(
            TargetNotOpened::before_any_gpu(
                OpenRefusedWire::Session { why: "the load plan's number is too large".to_owned() },
            ),
        );
    }
    // Both take long, the sums over the files on many threads and the check of the plans, whose
    // long questions are asked on as many.

    let summing = check_files_beside::<F>(weights, threads);
    // Kept for the rest of the process: the session borrows both and moves to another thread.
    let model = model_of(model);
    let model: &'static ModelData = forever(model);
    let data: &'static DeploymentData = forever(deployment_of(plan));
    let origins: &'static Vec<Option<OriginData>> = forever(origins_of(origins));
    let hands = Threaded { most: threads };
    let checked = verify_deployment_by::<L, Threaded>(model, data, origins.as_slice(), &hands);
    // A file off its pin is told before a plan that is refused, whichever was found first.
    let weights = match summing.join() {
        Ok(Ok(x)) => x,
        Ok(Err(why)) => return Err(TargetNotOpened::before_any_gpu(why)),
        Err(()) => return Err(
            TargetNotOpened::before_any_gpu(
                OpenRefusedWire::Session {
                    why: "the thread that checked the checkpoint's files panicked".to_owned(),
                },
            ),
        ),
    };
    let with = OpenedWith {
        model: model_digest(model),
        weights: weight_digests(weights.as_slice()),
        files: group_digests::<T>(Ghost(target), Ghost(devices@.len()), digests),
        devices,
        other_operators: other_operators(model, data),
        // The plans are opened later: `opened_with` fills this in from them.
        copies: HostCopyQueue::Unused,
    };
    let deployment = match checked {
        Ok(v) => v,
        Err(why) => return Err(TargetNotOpened::before_any_gpu(plan_refused(why))),
    };
    // Before verified startup reads the weights, which takes long.
    if let Err(why) = fits_the_host(data, load as usize, takes, has) {
        return Err(TargetNotOpened::before_any_gpu(why));
    }
    let startup = {
        let arguments = arguments_of(arguments);
        let from = Sources {
            load_plan: load as usize,
            files: weights.as_slice(),
            pins: with.weights.as_slice(),
            row_shape: row_shape.as_slice(),
            arguments: arguments.as_slice(),
        };
        proof {
            from.lemma_view();
        }
        match VerifiedStartup::<'static, L, R, F, T::B, K>::open_by::<I, J, Threaded>(
            deployment,
            kernel,
            &from,
            &hands,
        ) {
            Ok(o) => o,
            Err(why) => return Err(TargetNotOpened::before_any_gpu(startup_refused(why))),
        }
    };
    weights_read::<L, R, F, T::B, K>(&startup);
    proof {
        reveal(model_digest_is);
        reveal(checked_parts);
        lemma_pins::<F>(startup.served().model(), (weights@, with.weights@), given);
        reveal(startup_read);
        reveal(read_as);
    }
    Ok(Checked { startup, weights, target, files, with, step_limit_secs })
}

/// The digests that verified startup computed are those of what it was given.
proof fn lemma_pins<F: CheckpointFormat>(
    m: ModelData,
    weights: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    c: OpenConfig,
)
    requires
        weights_are(weights.0, c.weights@),
        digests_of(weights.1, weights.0),
    ensures
        pins_are(pins_of(m, weights.1), m, c),
{
    reveal(weights_are);
    reveal(digests_of);
    reveal(pins_are);
    let p = pins_of(m, weights.1);
    assert forall|i: int| 0 <= i < c.weights@.len() implies #[trigger] p.checkpoint[i]
        == c.weights@[i].digest@ by {
        let (f, x) = (weights.0[i], weights.1[i]);
    }
}

/// Opens `x`'s deployment: the devices with their files, and every launch of the plan matched with
/// what was loaded.
fn open_checked<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
>(x: Checked<L, R, F, T, K>) -> (r: Result<OpenedTarget<L, R, F, T, K>, TargetNotOpened>)
    ensures
        r matches Ok(o) ==> o.startup_v() == x.startup && o.weights() == x.weights@ && o.with()
            == x.with && o.loaded() && o.suited() && o.target() == x.target,
        r matches Ok(o) ==> table_opened(o.startup_v().served().d(), o.handles()),
        r matches Ok(o) ==> o.handles().len() == x.with.devices@.len(),
        r matches Ok(o) ==> OpenSeal::says(&o.ghost_seal()) == x.startup.says(
            pins_of(x.startup.served().model(), x.with.weights@),
        ),
{
    proof {
        use_type_invariant(&x);
    }
    let Checked { startup, weights, target, files, with, step_limit_secs } = x;
    let data = startup.deployment().data();
    let (rows, host) = device_ids_of(data);
    let home = match host {
        Some(home) => home,
        None => return Err(TargetNotOpened::before_any_gpu(OpenRefusedWire::Table)),
    };
    if rows.len() != with.devices.len() {
        return Err(TargetNotOpened::before_any_gpu(OpenRefusedWire::Table));
    }
    let ghost f = files;
    let openers = match target.openers(files, data, with.devices.as_slice(), step_limit_secs) {
        Ok(o) => o,
        Err(why) => return Err(target_refused(why)),
    };
    let ghost given = openers@;
    let mut at: Vec<AtDevice<T::Opener>> = Vec::new();
    for opener in it: openers
        invariant
            given == openers@ && given.len() == rows@.len() && at@.len() == it.index@,
            forall|i: int| 0 <= i < given.len() ==> target.opens(&f, #[trigger] &given[i]),
            forall|i: int| 0 <= i < at@.len() ==> target.opens(&f, &(#[trigger] at@[i]).opener),
    {
        assert(target.opens(&f, &given[at@.len() as int]));
        at.push(AtDevice { device_id: rows[at.len()], home, opener });
    }
    let ghost os = at@;
    let mut devices = match OpenedDevices::open(startup.deployment(), at) {
        Ok(x) => x.into_parts(),
        Err(why) => return Err(devices_refused(why, with.devices.as_slice())),
    };
    proof {
        reveal(OpenedParts::right);
        reveal(devices_opened);
        reveal(each_new);
    }
    if let Err(why) = check_codes::<T>(devices.devs.as_slice(), data) {
        // The devices are open, so they are closed as at the end, and the refusal says how that
        // went.
        return Err(TargetNotOpened::after_close(why, devices.close(Ghost(startup.served().d()))));
    }
    weights_read::<L, R, F, T::B, K>(&startup);
    proof {
        lemma_table(devices, startup.served().d());
        lemma_every_launch::<T>(devices, startup.served().raw());
        assert(devices.devs@.len() == os.len()) by {
            reveal(files_kept);
        }
        reveal(devices_from);
        reveal(plan_suits);
        // The seal is made of the very files that the verified startup was made from, and names
        // their pins.
        assert(startup.opened_from().files == weights@ && startup.opened_from().pins
            == with.weights@) by {
            reveal(checked_parts);
        }
    }
    // The last step: a refusal before it leaves no seal.
    let seal = seal_of::<L, R, F, T::B, K>(&startup, weights.as_slice(), &mut devices);
    proof {
        reveal(seal_for);
    }
    Ok(OpenedTarget { devices, weights, startup, with, seal, from: Ghost((target, f, os)) })
}

/// **Opens `target` for `c`, in one call.** In this order: the devices' ordinals and the target's
/// files, by the target; the checkpoint's files against their pins; the model and the plan
/// converted; the plan checked from scratch, and each of its contracts against the declarations of
/// the target's own kernels; the load plan's host memory, or `takes` where the card's device says
/// what a load takes at once, against what the host has; the engine's
/// startup, which finds every weight and reads every element of it; the devices opened and their
/// files loaded; every launch matched with what was loaded. A refusal closes what was open and says
/// whether each device came to rest ([`TargetNotOpened`]): one whose rank is still in the vendor's
/// call is given up, and the communicator of a rank that panicked once it had one is not ended.
/// `kernel` runs the plans' host units. `I` and `J` are places in the library's lists, which the
/// compiler finds.
pub fn open<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat + Send + 'static,
    T: ServedTarget,
    K: HostKernelIn<T::B, L::Ops, L::Codecs, J>,
    I,
    J: 'static,
>(c: OpenConfig, takes: Option<u64>, target: T, kernel: K) -> (r: Result<
    OpenedTarget<L, R, F, T, K>,
    TargetNotOpened,
>) where L::Decodes: DecodeAt<L::Ops, R, I>
    ensures
        r matches Ok(o) ==> o.opened_for(c) && o.target() == target,
{
    let x = check::<L, R, F, T, K, I, J>(c, takes, target, kernel)?;
    open_checked(x)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{check_files, fits_the_host};
    use crate::digest::file_digest;
    use coral_graph_ir::data::{GraphData, PaddingSpecData};
    use coral_plan_ir::data::{
        AllocData, BufferData, DeploymentData, DeviceData, DeviceKindData, FrameData, LinearData,
        PlanData, PolicyData,
    };
    use coral_plan_schema::open::{OpenRefusedWire, WeightBytes};
    use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};

    /// A format of files without a tensor.
    struct Empty;

    impl CheckpointFormat for Empty {
        fn prefix_len() -> usize {
            0
        }
        fn header_len(_: &[u8]) -> Option<u64> {
            None
        }
        fn open(_: &[u8], _: u64) -> Result<Vec<TensorEntry>, FormatError> {
            Ok(vec![])
        }
    }

    /// Eight files, those of `wrong` with another pin, checked by `most` threads: the first refused
    /// file's name, or the digests.
    fn eight(most: u64, wrong: &[usize]) -> Result<Vec<[u8; 32]>, String> {
        let file = |i: usize| {
            let mut pin = file_digest(&[i as u8]);
            pin[0] ^= u8::from(wrong.contains(&i));
            WeightBytes {
                name: i.to_string(),
                header: vec![i as u8],
                data: vec![],
                digest: pin,
            }
        };
        match check_files::<Empty>((0..8).map(file).collect(), most) {
            Ok(files) => Ok(files.iter().map(|f| f.digest()).collect()),
            Err(OpenRefusedWire::Weight { name, .. }) => Err(name),
            Err(other) => Err(format!("{other:?}")),
        }
    }

    /// The files keep their order whoever sums them, and of two wrong files the first is named.
    #[test]
    fn the_files_keep_their_order_and_the_first_wrong_one_is_named() {
        let right: Vec<[u8; 32]> = (0..8).map(|i| file_digest(&[i])).collect();
        for most in [0, 1, 3, 8, u64::MAX] {
            assert_eq!(eight(most, &[]), Ok(right.clone()), "{most} threads");
            assert_eq!(eight(most, &[5, 2]), Err("2".to_string()), "{most} threads");
        }
    }

    /// A load plan with one array of `host` bytes on the host and one of 7 on the device.
    fn one_load(host: i64) -> DeploymentData {
        let on = |device, constant| AllocData {
            device,
            tiles: vec![LinearData {
                constant,
                terms: vec![],
                stride_terms: vec![],
            }],
        };
        let buffer = |alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        };
        let device = |ordinal, kind| DeviceData {
            node: 0,
            kind,
            ordinal,
        };
        let backend = "cpu:test".into();
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![
                device(0, DeviceKindData::Host),
                device(0, DeviceKindData::Device { backend }),
            ],
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![],
            plans: vec![PlanData {
                units: vec![],
                streams: 1,
                entry: vec![],
                exit: vec![],
                exit_srcs: vec![],
                frame: FrameData {
                    params: vec![],
                    allocs: vec![on(0, host), on(1, 7)],
                    buffers: vec![buffer(0), buffer(1)],
                },
                captured: None,
                hints: vec![],
            }],
        }
    }

    /// **The host is asked for the device's number where the device says one, and for the load
    /// plan's own sum where it says none.** Either fits a host with just as many bytes and is
    /// refused by one with a byte less, with both numbers. The plan takes 1,000 bytes on the host,
    /// far more than the device's 40, and far less than its 5,000: only the number that is asked
    /// for decides.
    #[test]
    fn the_host_is_asked_for_the_devices_number_or_the_plans() {
        let d = one_load(1_000);
        for (takes, needs) in [(Some(40), 40), (Some(5_000), 5_000), (None, 1_000)] {
            assert!(fits_the_host(&d, 0, takes, needs).is_ok(), "{takes:?}");
            match fits_the_host(&d, 0, takes, needs - 1) {
                Err(OpenRefusedWire::HostMemory {
                    needs: n,
                    has,
                    largest,
                }) => {
                    assert_eq!((n, has), (needs, needs - 1));
                    let [piece] = &largest[..] else {
                        panic!("{largest:?}");
                    };
                    assert_eq!(piece.bytes, needs);
                    let by_the_device = "what the load takes at once, as the card's device says it";
                    assert_eq!(piece.holds == by_the_device, takes.is_some(), "{piece:?}");
                }
                other => panic!("{other:?}"),
            }
        }
        // A host between the two is let through by the device's number alone.
        assert!(fits_the_host(&d, 0, Some(40), 500).is_ok());
        assert!(fits_the_host(&d, 0, None, 500).is_err());
    }
}
