//! **What code an open handle holds, asked through `EagerBackend::device`**: a served target sees
//! the backend that Coral's start opened, and the start asks it of every launch.
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_runtime_plugin::plugin::eager::{EagerOpener, NoComm};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use external_simulator::backend::{Opener, Whole};
use external_simulator::kernels::{AFFINE, SUM};
use external_simulator::machine::Machine;
use external_simulator::session::{launch, row_of, session};

/// The simulator as a served target. Only `has_code` is asked here.
struct Simulated;

fn unasked() -> TargetRefused {
    TargetRefused::Device {
        why: "nobody opens this target by its files".to_owned(),
        held: None,
    }
}

impl ServedTarget for Simulated {
    type B = Whole;
    type Comm = NoComm;
    type Opener = EagerOpener<Opener>;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        _: Vec<NamedGroup>,
        _: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        Err(unasked())
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<EagerOpener<Opener>>, TargetRefused> {
        Err(unasked())
    }

    fn has_code(b: &Whole, l: &LaunchData) -> bool {
        b.device().has_kernel(&l.digest)
    }
}

/// Yes for each kernel of the device, and no for a digest that it does not know: one bit off,
/// another name, none at all.
#[test]
fn a_handle_says_which_code_it_holds() {
    let s = session(&Machine::of(1, 0), 1, &[], &[]);
    let asked =
        |digest: &[u8; 32]| Simulated::has_code(&s.devices[0], &launch(row_of(0), digest, &[]));
    assert!(asked(&AFFINE) && asked(&SUM));
    let mut off = AFFINE;
    off[31] ^= 1;
    assert!(!asked(&off) && !asked(&[9; 32]) && !asked(&[0; 32]));
    assert!(s.close().is_ok());
}
