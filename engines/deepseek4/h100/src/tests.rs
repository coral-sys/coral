//! Starts of `h100-deepseek4` on a host without a GPU, with a few layers of the published
//! configuration on four GPUs, up to the card's files, none of which is there. `tests/whole.rs`
//! tests all 43 layers once a day.
use super::*;
use coral_server_device_h100::NCCL;
use builds::{launched, opened, without_a_build};
use start::{first, start_of, Given, FLAG, NO_LOOK, NO_LOOK_DRAFTS, PUBLISHED};

#[path = "../tests/support/builds.rs"]
mod builds;
mod roots;
#[path = "../tests/support/start.rs"]
mod start;

/// What a start prints, over a checkpoint that has only `config`, and without the card's files.
fn start(name: &str, config: &str, more: &[&str]) -> std::io::Result<String> {
    start_of(&NO_LOOK, name, config, None, more)
}

/// **The target is not served**: without the flag for tests nothing is read, and with it each
/// stand-in is printed.
#[test]
fn it_is_refused_by_what_it_lacks() -> std::io::Result<()> {
    let served = start("served", PUBLISHED, &["--gpus", "0,1,2,3"])?;
    assert!(
        served.contains(&format!("({} stand-ins, ", STAND_INS.len())),
        "{served}"
    );
    let two = start("two", PUBLISHED, &["--gpus", "0,1", FLAG])?;
    for row in STAND_INS {
        assert!(two.contains(&format!("stand-in: {row}\n")), "{row}: {two}");
    }
    assert!(!two.contains("plans for"), "{two}");
    Ok(())
}

/// **The plans of every kind of layer for four GPUs are built from V4's own contracts**: the start
/// is refused only at the first of the card's files. If something stops it earlier, the line
/// `V4 LACKS` says what. Five layers include every kind; `tests/whole.rs` tests all 43, and that
/// they fit the cards.
#[test]
fn the_model_has_plans_for_four_gpus() -> std::io::Result<()> {
    let said = start("four", &first(5), &["--gpus", "0,1,2,3", FLAG])?;
    let last = said.lines().last().unwrap_or_default();
    println!("{said}\nV4 LACKS, five layers on four GPUs: {last}");
    assert!(
        said.contains("h100-deepseek4: 27 plans for 4 GPUs, 35840 pages of 128 rows"),
        "{last}"
    );
    says_its_sums(&said);
    assert!(last.contains("/none"), "{last}");
    Ok(())
}

/// **An application for four H100s that does not count its sums is refused**, before a file of the
/// card is read. Planted: this target with the group of the card's other applications.
#[test]
fn a_target_that_does_not_count_its_sums_is_refused() -> std::io::Result<()> {
    const PLANTED: Application = Application {
        card: Card {
            several: Some(NCCL),
            ..NO_LOOK.card
        },
        ..NO_LOOK
    };
    let said = start_of(
        &PLANTED,
        "uncounted",
        &first(5),
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: the plans have ",
        "`nccl_all_reduce_sum_w4_h4096_bf16`",
        "counts neither places nor memory",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}

/// What a start for four GPUs says of the sums: their places, and the memory of their workspaces.
fn says_its_sums(said: &str) {
    for line in [
        ": sums over four cards by our own kernels, of so many places: ",
        ": beside the plans the collective library takes 385875968 bytes of each GPU",
    ] {
        assert_eq!(said.matches(line).count(), 1, "{line}: {said}");
    }
}

/// **A step size at which the card has no kernel is refused by that size**: planted, one of 768
/// rows between two that it has.
#[test]
fn a_size_without_a_kernel_is_refused_by_its_name() -> std::io::Result<()> {
    const PLANTED: Application = Application {
        catalog: || catalog_for(&[size(1, 1), size(32, 768)], &[]),
        ..NO_LOOK
    };
    let said = start_of(
        &PLANTED,
        "between",
        &first(5),
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: plan builder: Select { class: 1, at: ",
        "Uncovered(",
        "tokens: 768",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}

/// **The same with the drafter.**
#[test]
fn the_model_with_its_drafter_has_plans_for_four_gpus() -> std::io::Result<()> {
    let said = start_of(
        &NO_LOOK_DRAFTS,
        "drafts",
        &first(5),
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    println!("{said}\nV4 LACKS, five layers and the drafter on four GPUs: {last}");
    says_its_sums(&said);
    assert!(
        said.contains(" plans for 4 GPUs, 35840 pages of 128 rows"),
        "{last}"
    );
    assert!(last.contains("/none"), "{last}");
    Ok(())
}

/// **A setting that nobody reads is refused at the start**, by the server alone and with its
/// drafter. Two cases: a key that the model does not know, and one that stands in its object and
/// again under its full name. Each is refused by its name before a plan is made.
#[test]
fn a_setting_that_nobody_reads_is_refused_at_the_start() -> std::io::Result<()> {
    for (target, name) in [(&NO_LOOK, "alone"), (&NO_LOOK_DRAFTS, "drafts")] {
        for (more, key) in [
            ("\"rope_mscale\": 2", "rope_mscale"),
            ("\"rope_scaling.factor\": 16", "rope_scaling.factor"),
        ] {
            let config = first(5).replacen('{', &format!("{{{more},"), 1);
            let said = start_of(
                target,
                &format!("unread-{name}-{key}"),
                &config,
                None,
                &["--gpus", "0,1,2,3", FLAG],
            )?;
            let last = said.lines().last().unwrap_or_default();
            assert!(
                last.contains("refused") && last.contains(key),
                "{name}: {last}"
            );
            assert!(!said.contains("plans for"), "{name}: {said}");
        }
    }
    Ok(())
}

/// The target with the drafter, with so many kept pages of the sliding-window stores that its plans
/// fit no H100, not even with 5 layers.
const MANY_ENDS: Application = Application {
    config: BootConfig {
        world: WorldConfig {
            window_kept_pages: Some(40_000),
            ..H100_DEEPSEEK4_DRAFTS.config.world
        },
        ..H100_DEEPSEEK4_DRAFTS.config
    },
    ..NO_LOOK_DRAFTS
};

/// **Both servers have V4's own memory limit, and that is all that differs from the card's
/// constants.**
#[test]
fn both_servers_have_the_one_limit() {
    let card = (CARD.root.constants)();
    assert_eq!(
        card.max_plan_device_bytes, 83_373_326_336,
        "the other servers of the card keep theirs"
    );
    for target in [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS] {
        let own = (target.card.root.constants)();
        assert_eq!(own.max_plan_device_bytes, 82_031_149_056, "{}", target.name);
        assert_eq!(
            TargetConstants {
                max_plan_device_bytes: card.max_plan_device_bytes,
                ..own
            },
            card,
            "{}",
            target.name
        );
    }
}

/// **V4's step limit is the one that its sums were built for.** They wait 75 s for another card,
/// which is more than the watch needs with a step limit of 60 s (a test of `coral-backend-cuda`
/// compares the two). With a longer limit here the kernels would end a step before the watch says
/// why.
#[test]
fn the_step_limit_is_below_the_bound_of_the_sums() {
    for target in [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS] {
        assert_eq!(target.config.step_limit_secs, 60, "{}", target.name);
    }
}

/// **Plans that no card can hold are refused at the start**, before a weight is read, and not by
/// the card after minutes of loading. The limit is V4's own, which is lower than that of the card's
/// other servers, since V4 needs more memory beside its plans. This tests the limit, not how much
/// 43 layers take, so 5 layers are enough.
#[test]
fn plans_that_no_card_holds_are_refused_at_the_start() -> std::io::Result<()> {
    let said = start_of(
        &MANY_ENDS,
        "many-ends",
        &first(5),
        None,
        &["--gpus", "0,1,2,3", FLAG],
    )?;
    let last = said.lines().last().unwrap_or_default();
    println!("OVER THE LIMIT: {last}");
    let limit = |card: &Card| (card.root.constants)().max_plan_device_bytes;
    let own = limit(&MANY_ENDS.card);
    assert!(own < limit(&CARD), "{own}");
    let library = (NCCL_OF_FOUR.library_bytes)(GPUS as u32);
    assert!(
        last.contains(&format!(" bytes of device memory, over {}:", own - library)),
        "{last}"
    );
    Ok(())
}

/// **Each launch of the plans for four GPUs has its code object**, tested over three folders:
/// `V4_KERNELS`, the kernel tree, in which the two lists of vendor files are empty; `V4_OBJECTS`,
/// the objects, each as `<entry>.cubin`; and `V4_VENDOR`, stand-ins for NCCL and its tuner. The
/// start gets as far as the checkpoint. **With one object taken away it is refused by that object's
/// name.** With 5 layers, which launch the same kernels as all 43, since a start first asks for the
/// host memory of its whole load.
#[test]
#[ignore = "needs the code objects, which are in no checkout: V4_KERNELS, V4_OBJECTS, V4_VENDOR"]
fn each_launch_has_its_object() -> std::io::Result<()> {
    each_has_its_object(&NO_LOOK, &first(5))
}

/// **The same for all 43 layers with the drafter**, whose passes launch kernels, library products
/// and tables that no plan without it has. No host of the pool has enough memory for that load. A
/// start that is refused for it has already looked for missing objects, so its answer counts too.
#[test]
#[ignore = "needs the code objects, which are in no checkout: V4_KERNELS, V4_OBJECTS, V4_VENDOR"]
fn each_launch_with_the_drafter_has_its_object() -> std::io::Result<()> {
    each_has_its_object(&NO_LOOK_DRAFTS, PUBLISHED)
}

fn each_has_its_object(target: &Application, config: &str) -> std::io::Result<()> {
    let folder = |name: &str| std::env::var(name).expect("a folder");
    let (kernels, objects, vendor) = (
        folder("V4_KERNELS"),
        folder("V4_OBJECTS"),
        folder("V4_VENDOR"),
    );
    let given = || {
        Some(Given {
            kernels: &kernels,
            objects: &objects,
            vendor: &vendor,
        })
    };
    let more = ["--gpus", "0,1,2,3", FLAG];
    let said = start_of(target, "objects", config, given(), &more)?;
    println!("{said}");
    let looked = |l: &&str| {
        l.contains("files read: kernel manifests") || l.contains("refused: the load takes ")
    };
    let read = said.lines().find(looked);
    println!(
        "V4 OBJECTS: {}",
        read.or(said.lines().last()).unwrap_or_default()
    );
    assert!(read.is_some() && !said.contains("no file brings"), "{said}");
    // The object to take away must be one that the plans launch: with an empty folder the refusal
    // names each of those.
    let empty = format!("{objects}/none");
    std::fs::create_dir_all(&empty)?;
    let bare = start_of(
        target,
        "none",
        config,
        Some(Given {
            kernels: &kernels,
            objects: &empty,
            vendor: &vendor,
        }),
        &more,
    )?;
    let launched = bare
        .lines()
        .last()
        .and_then(|l| l.split_once("no file brings (")?.1.split_once("): "));
    let entry = launched
        .and_then(|(_, all)| all.split([':', ';', ' ']).next())
        .expect("the plans launch a kernel");
    let (one, away) = (
        format!("{objects}/{entry}.cubin"),
        format!("{objects}/away"),
    );
    std::fs::rename(&one, &away)?;
    let without = start_of(target, "one-away", config, given(), &more);
    std::fs::rename(&away, &one)?;
    let without = without?;
    let last = without.lines().last().unwrap_or_default();
    println!("V4 OBJECTS, {entry} away: {last}");
    assert!(
        last.contains("no file brings (1): ") && last.contains(entry),
        "{last}"
    );
    Ok(())
}

/// **Startup has a build for each launch of V4 with its drafter with exactly its rows or block**,
/// which the launch digest does not tell. Planted: each build is left out once, and the launches
/// that only it runs are named, also where another build has the same digest. With 5 layers, which
/// launch the same kernels as all 43; `tests/whole.rs` tests that.
#[test]
fn each_launch_with_the_drafter_has_its_rows_and_its_block() -> Result<(), String> {
    let (opened, launched) = (opened(), launched(&first(5))?);
    let lacks = without_a_build(&launched, &opened);
    println!("V4 WITHOUT A BUILD OF THEIR ROWS OR BLOCK: {lacks:?}");
    let mut shared = 0;
    for gone in 0..opened.len() {
        let less: Vec<_> = opened
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != gone)
            .map(|(_, b)| b.clone())
            .collect();
        let twin = less.iter().any(|b| b.1 == opened[gone].1);
        shared += usize::from(twin && !without_a_build(&launched, &less).is_empty());
    }
    println!("PLANTED: {shared} builds are missed though another has their digest");
    assert!(lacks.is_empty(), "{lacks:?}");
    assert!(shared > 0 && launched.len() > 60);
    Ok(())
}
