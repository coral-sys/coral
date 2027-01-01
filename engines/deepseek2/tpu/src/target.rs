//! **The target**: DeepSeek-V2-Lite on the mesh, as the one value that the shared boot takes.
use crate::policy::ShortFirst;
use crate::{pins_v6e, served_plans, OnMesh, CONFIG};
use coral_kernel_tpu::catalog::catalog_dealt;
use coral_kernel_tpu::pools::dealt::REQUESTS;
use coral_plan_schema::open::TargetConstants;
use coral_server_device_tpu::{card, MeshKind, PinsPrograms, NOT_MEASURED};
use coral_server_startup::{Application, Card, Root};

/// The programs that this target opens.
struct Programs;

impl PinsPrograms for Programs {
    const KIND: MeshKind = MeshKind::V6e;
    const KERNEL_MANIFESTS: [u8; 32] = pins_v6e::KERNEL_MANIFESTS;
}

/// What a plan names: the constants of the mesh, with as many lists in the block table as the
/// target has requests.
fn constants() -> TargetConstants {
    let mesh = card::<Programs>();
    TargetConstants {
        max_requests: REQUESTS as u64,
        ..(mesh.root.constants)()
    }
}

/// **DeepSeek-V2-Lite-Chat on the mesh**, the target `tpu-deepseek2`. Up to 256 requests at once, a
/// token of each a step, two steps in flight, and no draft tokens. It is not served: a build that
/// is not for tests refuses its start, for the line of [`STAND_INS`].
///
/// As the value is made it has to be one that a start takes.
pub const fn tpu_deepseek2() -> Application {
    let mesh = card::<Programs>();
    let target = Application {
        name: "tpu-deepseek2",
        card: Card {
            root: Root {
                constants,
                ..mesh.root
            },
            ..mesh
        },
        model: &OnMesh,
        catalog: catalog_dealt,
        plans: |source, m, kernels, at, copies| {
            served_plans(source, m, kernels, at)?.planned(copies)
        },
        pictures: None,
        stand_ins: STAND_INS,
        config: CONFIG,
        policy: || Box::new(ShortFirst),
        measured: NOT_MEASURED,
    };
    assert!(
        target.config.right_for(&target.card),
        "a target that no start takes"
    );
    target
}

/// **What stands between this target and being served.** A target with one of these is refused by
/// every build of `coral` but one for tests, and the command of a served build does not know its
/// name.
pub const STAND_INS: &[&str] =
    &["its answers: no run of today's programs on v6e chips has been judged"];
