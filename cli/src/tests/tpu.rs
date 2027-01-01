//! The TPU's targets, as `coral serve` has them.

/// Llama on eight TPU chips.
#[test]
#[cfg(not(any(coral_record_calls, coral_fake_driver)))]
fn llama_on_the_tpu_is_served_by_a_plain_build_which_does_not_know_the_flag() {
    super::a_plain_build_serves("tpu", &[]);
}

/// Llama on eight v6e chips.
#[test]
#[cfg(not(any(coral_record_calls, coral_fake_driver)))]
fn llama_on_v6e_chips_is_served_by_a_plain_build_which_does_not_know_the_flag() {
    super::a_plain_build_serves("tpu-v6e", &[]);
}

/// **A plan that leaves the cut over the chips to its programs is on no list**: the same target
/// with one rank is refused as the list is made, and so by the compiler. Control: the target as
/// it is, and one on a card of one part.
#[test]
fn a_target_whose_programs_cut_the_model_is_not_listed() {
    use crate::{openers, Application, ListedTarget, LLAMA_ON_TPU};
    use coral_server_startup::{BootConfig, WorldConfig};
    const UNCUT: Application = Application {
        config: BootConfig {
            world: WorldConfig {
                ranks: 1,
                ..LLAMA_ON_TPU.config.world
            },
            ..LLAMA_ON_TPU.config
        },
        ..LLAMA_ON_TPU
    };
    let world = LLAMA_ON_TPU.config.world;
    assert_eq!((world.devices, world.ranks), (1, 8));
    let right = [&LLAMA_ON_TPU, &coral_llama31_h100::H100];
    assert_eq!(openers(right.map(ListedTarget::One)).len(), 2);
    assert!(std::panic::catch_unwind(|| openers([ListedTarget::One(&UNCUT)]).len()).is_err());
}
