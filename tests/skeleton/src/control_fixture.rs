//! The small parts that the refusal controls of this crate build their deployments from: a device
//! table, a launch, a contract of one event, a view of one cell, and constant terms.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A device on machine 0.
pub(crate) open spec fn ex_device(kind: DeviceKind, ordinal: nat) -> DeviceInfo {
    DeviceInfo { node: 0, kind, ordinal }
}

/// One host (device 0) and one GPU (device 1).
pub(crate) open spec fn ex_table() -> Seq<DeviceInfo> {
    seq![ex_device(DeviceKind::Host, 0), ex_device(DeviceKind::Device { backend: seq!['g'] }, 0)]
}

/// A launch on device `dev` with peer `peer`.
pub(crate) open spec fn ex_launch(dev: nat, peer: Option<DeviceId>) -> Launch {
    Launch {
        kernel: KernelId(0),
        rank: RankId(0),
        device: DeviceId(dev),
        digest: Seq::empty(),
        grid: Seq::empty(),
        block: Seq::empty(),
        peer,
        slots: Seq::empty(),
        comm: None,
    }
}

/// A contract of one event with these launches and views.
pub(crate) open spec fn ex_contract(
    launches: Seq<Launch>,
    reads: Seq<View>,
    writes: Seq<View>,
) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches,
                preds: Seq::empty(),
                reads,
                writes,
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: ex_const(1),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// The affine term with value `c`.
pub(crate) open spec fn ex_const(c: int) -> Affine {
    Affine { linear: ex_linear(c), words: Seq::empty() }
}

/// The linear term with value `c`.
pub(crate) open spec fn ex_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// A view of one four-byte cell of buffer `b`, read, or written when `write`.
pub(crate) open spec fn ex_view(b: nat, write: bool) -> View {
    let cells = seq![Cell { buffer: BufferId(b), offset: ex_const(0), dtype: DType { width: 4 } }];
    View {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        cells: if write {
            Seq::empty()
        } else {
            cells
        },
        write_units: if write {
            cells
        } else {
            Seq::empty()
        },
        codec: CodecId(0),
        lane: ex_linear(0),
    }
}

} // verus!
