//! **The root of these tests on the mesh** ([`open_for`]): `coral-tpu-sim-root` over the served
//! target, as the chips have it, with the small kernels in place of the served ones. The target's
//! value holds the pins of a test's files. The served root's own list of picks and its constant
//! pins are not opened here: a start on the chips opens them. That the picks are the same is asked
//! in `tests/picks.rs`.
use crate::small::{MergedInRanks, SmallModel};
use coral_device_tpu::{MeshPins, MeshTarget, V5e};
use coral_plan_schema::open::OpenConfig;
use coral_runtime_root_session::{LmNotOpened, LmSession};
use coral_tpu_sim_root::PutInRoot;
use coral_device_tpu_vendor::{CompiledVendor, OpensDriver};

/// The kind of the simulated chips, which their programs are for: what they say of themselves
/// (`chips.rs`).
pub type SmallChips = V5e;

/// The root on the mesh that `V` opens, with the kernels of the model `M`.
pub type SmallRoot<V, M = MergedInRanks> =
    PutInRoot<MeshTarget<CompiledVendor<V>, SmallChips>, <M as SmallModel>::Kernels>;

/// Opens the mesh for the model `M` and `c`, by `V` and with the pins `pins`.
///
/// # Errors
/// What was refused, and whether the mesh came to rest if it was open.
pub fn open_for<M: SmallModel, V: OpensDriver + 'static>(
    c: OpenConfig,
    pins: MeshPins,
) -> Result<LmSession<SmallRoot<V, M>>, LmNotOpened> {
    LmSession::open(PutInRoot::on(MeshTarget::pinned(pins)), c)
}
