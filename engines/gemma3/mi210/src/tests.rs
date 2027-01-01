//! Starts of Gemma 3 on a host without a GPU. What a start does for every application on the card
//! is tested with Llama (engines/llama31/mi210).
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
use super::*;
use coral_server_startup::{Application, BootConfig, Card, NoSession, Root, MultiGpu, WorldConfig};
use coral_server_device_mi210::CARD;
use coral_server_command::REFUSED;
use std::path::{Path, PathBuf};

mod gemma3;

/// The flag of a build for tests. This crate's tests have it: `dev-dependencies` in Cargo.toml
/// turns its feature on.
const FLAG: &str = "--unverified-test-build";
const LLAMA: &[u8] = include_bytes!("../../../../std/models/configs/llama31_8b.config.json");
/// The card itself, except that it reports two GPUs without looking and 1 TiB of host memory,
/// whatever this machine has, and stops once the root has its config.
const NO_GPU: Card = Card {
    gpus: || Ok(coral_server_startup::Listed { own: 2, all: 2 }),
    host_memory: || Some(1 << 40),
    nodes_memory: || None,
    card_memory: || None,
    root: Root {
        open: |_, _, _, _| Err(NoSession::Stopped),
        ..CARD.root
    },
    ..CARD
};

/// A new directory of the test's own.
fn dir(name: &str) -> Result<PathBuf, std::io::Error> {
    let d = std::env::temp_dir().join(format!("coral-gemma3-mi210-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

/// The variable that is set in a child process, which starts the targets.
const LOOKS: &str = "CORAL_TEST_LOOKS_FIRST";
/// The two reviewed band tables of RCCL: which algorithm runs a collective of which size.
const RING: &str =
    "world=2;ar:0:163840:ring:ll;ar:163841:max:ring:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";
const TREE: &str =
    "world=2;own:1376256;ar:0:344064:tree:ll;ar:344065:max:tree:simple;ag:0:max:ring:simple;bc:0:max:ring:ll";

/// **Each target requires the band table of its own pins and refuses the other reviewed one before
/// it opens or reads anything.** The model directory does not exist, and listing the GPUs fails.
/// Each table is tried in a process of its own, since the start reads the environment. Control:
/// with the right table the start gets as far as listing the GPUs.
#[test]
fn a_band_table_of_other_pins_is_refused_before_anything_is_looked_for(
) -> Result<(), std::io::Error> {
    const NAME: &str = "tests::a_band_table_of_other_pins_is_refused_before_anything_is_looked_for";
    if std::env::var(LOOKS).is_ok() {
        for target in [MI210_GEMMA3, MI210_GEMMA3_PICTURES] {
            let card = Card {
                gpus: || Err("no list of GPUs".to_string()),
                ..target.card
            };
            let target = Application { card, ..target };
            let words = [
                "serve",
                target.name,
                "/no/such/model",
                "127.0.0.1:0",
                FLAG,
                "--gpus",
                "0,1",
            ];
            let (args, mut out) = (words.map(str::to_string), vec![]);
            assert_eq!(
                coral_server_command::run(&args, &[&target], &mut out)?,
                REFUSED
            );
            println!("{}", String::from_utf8_lossy(&out));
        }
        return Ok(());
    }
    for (bands, own) in [(RING, false), (TREE, true)] {
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env(LOOKS, "1")
            .env("CORAL_COLL_BANDS", bands);
        let out = child.output()?;
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{said}");
        for name in [MI210_GEMMA3.name, MI210_GEMMA3_PICTURES.name] {
            assert!(
                said.contains(&format!("coral serve {name}: refused: ")),
                "{said}"
            );
            assert_eq!(
                said.contains(&format!("coral serve {name}: refused: no list of GPUs\n")),
                own,
                "{bands}: {said}"
            );
        }
    }
    Ok(())
}
