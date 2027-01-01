//! **The mesh opens whole**: right files, a verified plan of the small model and its checkpoint, on
//! the simulated chips, up to a session that runs; and one byte of one file is enough to be
//! refused, by that file's group.
use super::Model;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, SessionConfig};
use coral_server_worker::Executor;
use coral_tpu_sim::chips::{hand, SimulatedMesh, EmittedPrograms};
use coral_tpu_sim::root;
use coral_tpu_sim::server::{pins_of, prepared_for};
use coral_tpu_sim::texts;
use std::sync::LazyLock;

/// What the start of `coral serve` hands the root: the plans that it builds, and the files that it
/// reads.
static GIVEN: LazyLock<(OpenConfig, SessionConfig)> =
    LazyLock::new(|| prepared_for::<Model, EmittedPrograms>("opening"));

/// **The device is open and the session starts**, and as it closes nothing is left on the chips.
/// The declarations that the plans are held against are the small table's, asked by the startup
/// itself, and not made up from the plans.
#[test]
fn the_right_files_open_the_mesh_and_start_the_session() {
    let (config, session) = GIVEN.clone();
    let pins = pins_of(&config.files);
    let mut opened = root::open_for::<Model, SimulatedMesh<EmittedPrograms, Model>>(config, pins)
        .map_err(|n| n.into_parts())
        .expect("the mesh opens");
    let with = opened.opened_with().expect("a whole session");
    assert_eq!(with.devices, [0]);
    let running = opened
        .running(session)
        .map_err(|n| n.into_parts().0)
        .expect("the session starts");
    let hand = hand().expect("the chips are open");
    let report = hand.report();
    assert!(!report.closed);
    running.close().map(drop).expect("the chips come to rest");
    let report = hand.report();
    assert!(report.closed);
    assert_eq!((report.arrays_left, report.programs_left), (0, 0));
}

/// Why the root refuses `config` with the pins of the right files.
fn refused(config: OpenConfig) -> OpenRefusedWire {
    let pins = pins_of(&GIVEN.0.files);
    let not = root::open_for::<Model, SimulatedMesh<EmittedPrograms, Model>>(config, pins)
        .err()
        .expect("a refusal");
    let (why, closed) = not.into_parts();
    assert_eq!(closed, Ok(()), "nothing stays open");
    assert!(hand().is_none(), "the chips were not opened");
    why
}

/// **One byte of one file, and the start is refused by that file's group**: each file of each group
/// in its turn. Control: the test above, whose files are these.
#[test]
fn one_changed_byte_is_refused_by_its_files_group() {
    let groups = GIVEN
        .0
        .files
        .iter()
        .map(|g| (g.name.as_str(), g.files.len()));
    let groups: Vec<_> = groups.collect();
    let programs = texts::all_of::<Model>().len();
    assert!(programs > 0, "a mesh with programs");
    let want = [
        ("kernel manifests", programs),
        ("code objects", programs),
        ("compiled programs", programs),
        ("TPU runtime", 1),
    ];
    assert_eq!(groups, want);
    let mut held = 0;
    for (at, (name, files)) in groups.iter().enumerate() {
        for file in 0..*files {
            let mut config = GIVEN.0.clone();
            let bytes = &mut config.files[at].files[file].bytes;
            let middle = bytes.len() / 2;
            bytes[middle] ^= 1;
            let why = refused(config);
            assert!(
                matches!(&why, OpenRefusedWire::Files { group, .. } if group == name),
                "{name} {file}: {why:?}"
            );
            held += 1;
        }
    }
    println!("{held} of {} files changed, each refused", 3 * programs + 1);
    assert_eq!(held, 3 * programs + 1);
}
