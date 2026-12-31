//! Starts on two H100s, on a host without a GPU: each is refused, for what is missing or for what
//! is wrong.
use super::*;
use coral_server_startup::{Card, MultiGpu};

/// The target for two GPUs with its own stand-ins, except that it reports eight GPUs without
/// looking.
const TWO: Application = Application {
    card: finds_eight(H100_TWO.card),
    ..H100_TWO
};

/// **The target is not served, and a start for tests names each piece that is missing**, then
/// builds its plans for two GPUs. It is refused at the first of the H100's files, since none is
/// there.
#[test]
fn two_h100s_are_refused_by_what_they_lack() -> std::io::Result<()> {
    let served = refused(&TWO, "/nowhere", &["--gpus", "0,1"])?;
    let count = format!(
        "refused: this build is not verified ({} stand-ins, ",
        TWO_STAND_INS.len()
    );
    assert!(served.contains(&count), "{served}");
    let root = root("two");
    let options = ["--nccl", "/none", "--tuner", "/none", "--gpus", "0,1", FLAG];
    let said = start(&TWO, &root, LLAMA, &options)?;
    std::fs::remove_dir_all(&root)?;
    for row in TWO_STAND_INS {
        assert!(
            said.contains(&format!("stand-in: {row}\n")),
            "{row}: {said}"
        );
    }
    assert!(said.contains(" plans for 2 GPUs, "), "{said}");
    let no_sums =
        !said.contains("sums over four") && !said.contains("the collective library takes");
    assert!(no_sums, "two GPUs have no sum over four: {said}");
    assert!(
        !said.contains("dearest fact"),
        "a plan that serves evaluates no fact on a step: {said}"
    );
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with(&format!(
            "coral serve h100-two: refused: {}/",
            root.join("none").display()
        )),
        "{said}"
    );
    Ok(())
}

/// **A start asks whether the collective library has room for the plans' calls**, and ends with its
/// answer before it looks for a file of the card. Here the answer is planted: the card's own check
/// says nothing for plans without a sum over four GPUs
/// (`two_h100s_are_refused_by_what_they_lack` gets past it).
#[test]
fn a_start_ends_where_the_library_has_no_room() -> std::io::Result<()> {
    let root = root("room");
    let several = TWO.card.several.map(|s| MultiGpu {
        check_library_capacity: |gpus, d| {
            Err(format!("no room on {gpus} for {} plans", d.plans.len()))
        },
        ..s
    });
    let full = Application {
        card: Card {
            several,
            ..TWO.card
        },
        ..TWO
    };
    let said = start(
        &full,
        &root,
        LLAMA,
        &["--nccl", "/none", "--tuner", "/none", "--gpus", "0,1", FLAG],
    )?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    assert!(last.contains("refused: no room on 2 for "), "{said}");
    Ok(())
}

/// **The target runs on two GPUs and on no other number**, each named once. The served target stays
/// on one GPU: it refuses two, and the options for a group.
#[test]
fn two_gpus_are_two_and_the_served_target_stays_on_one() -> std::io::Result<()> {
    for (target, more, why) in [
        (
            &TWO,
            ["--gpus", "0"],
            "refused: --gpus 0: the H100 target serves on ",
        ),
        (
            &TWO,
            ["--gpus", "0,1,2"],
            "refused: --gpus 0,1,2: the H100 target serves on ",
        ),
        (&TWO, ["--gpus", "1,1"], "refused: --gpus"),
        (
            &NO_LOOK,
            ["--gpus", "0,1"],
            "refused: --gpus 0,1: the H100 target serves on one GPU",
        ),
        (
            &NO_LOOK,
            ["--nccl", "/"],
            "refused: unknown option `--nccl`",
        ),
        (
            &NO_LOOK,
            ["--tuner", "/"],
            "refused: unknown option `--tuner`",
        ),
    ] {
        let said = refused(target, "/nowhere", &[&more[..], &[FLAG]].concat())?;
        assert!(said.contains(why), "{why}: {said}");
    }
    let said = refused(&TWO, "/nowhere", &["--gpus", "1,0", FLAG])?;
    assert!(
        said.contains("/nowhere/coral.pins"),
        "control, two that are there: {said}"
    );
    Ok(())
}
