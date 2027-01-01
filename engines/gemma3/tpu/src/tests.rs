//! What a start says of a target that is not served, and the numbers that it would start with.
use crate::{
    plans, tpu_gemma3, window_kept, GREEDY_TWINS, IN_FLIGHT, KIND, PAGES, PARTS, REQUESTS,
    STAND_INS, STEP_SIZES,
};
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_plan_schema::data::{DeviceKindWire, LaunchWire};
use coral_plan_schema::origin::JoinOriginWire;
use coral_planner_lm::merge::{in_programs, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::policy::{ArrivalOrder, CachedTokens, Moment, UnreadTokens, WaitingPrompt};
use coral_server_startup::{Application, Card, Listed, Options};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io::Error;
use std::num::NonZeroU32;
use std::time::Duration;

const FLAG: &str = "--unverified-test-build";
const GEMMA: &[u8] = include_bytes!("../../../../std/models/configs/gemma3_27b.config.json");
const TARGET: Application = tpu_gemma3();

/// The target as it is, but that it finds the mesh without looking and has 1 TiB of host memory
/// whatever this machine has.
const NO_MESH: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 1, all: 1 }),
        host_memory: || Some(1 << 40),
        // Two steps are refused by the card's word on a window, whatever it says of states.
        several_beside_states: true,
        ..TARGET.card
    },
    ..TARGET
};

/// What `coral serve` prints for the published configuration beside a small weight file, in a
/// directory that `name` makes the test's own. Each start is refused.
fn start(name: &str, more: &[&str]) -> Result<String, Error> {
    let root = std::env::temp_dir().join(format!("coral-gemma3-tpu-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), GEMMA)?;
    std::fs::write(root.join("w.safetensors"), [0; 16])?;
    let pins = [
        ("config.json", (NO_MESH.card.root.file_digest)(GEMMA)),
        ("w.safetensors", [0; 32]),
    ];
    let pins = coral_server_command::pins_text(pins);
    std::fs::write(root.join(coral_server_command::PINS), pins)?;
    let [at, files] = [&root, &root.join("none")].map(|p| p.display().to_string());
    let mut words = vec!["serve", NO_MESH.name, &at, "127.0.0.1:0"];
    for option in ["--kernels", "--objects", "--programs", "--libtpu"] {
        words.extend([option, &files]);
    }
    words.extend(more);
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    let end = coral_server_command::run(&args, &[&NO_MESH], &mut out)?;
    std::fs::remove_dir_all(&root)?;
    assert_eq!(end, coral_server_command::REFUSED);
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **A build for tests alone starts it, with its flag**, says each stand-in, and has plans whose
/// programs the mesh's table knows: it ends where the folder of those programs is not
/// there. Two steps under way are refused by name, since no run on the mesh had them beside a store
/// behind a window.
#[test]
fn it_starts_up_to_its_files_and_with_one_step_under_way() -> Result<(), Error> {
    let plain = start("plain", &[])?;
    assert!(plain.contains(FLAG), "{plain}");
    let one = start("flag", &[FLAG])?;
    let two = start("two-steps", &[FLAG, "--max-in-flight", "2"])?;
    let why = "refused: --max-in-flight 2: beside a store behind a window this card takes one batch in flight";
    for (said, last_words) in [(one, "none/manifests: "), (two, why)] {
        for missing in STAND_INS {
            assert!(said.contains(missing), "no {missing}: {said}");
        }
        let last = said.lines().last().unwrap_or_default();
        assert!(
            last.contains("refused: ") && last.contains(last_words),
            "{said}"
        );
    }
    Ok(())
}

/// **The kept pages of the window's store follow from the steps under way**: with one 640 pages are
/// the requests' and 8 the prompts', with two 24 are the prompts'.
#[test]
fn the_kept_pages_are_what_the_requests_leave() {
    assert_eq!([1, 2].map(window_kept), [760, 744]);
    let world = NO_MESH.config.world;
    let told = (world.max_in_flight_batches, world.window_kept_pages);
    assert_eq!(told, (IN_FLIGHT, Some(760)));
}

/// **The target reads short prompts first, cuts a prompt behind any token, and holds no row back
/// beside those who write**; and it says that each size has a greedy twin, without which a start
/// would never take one.
#[test]
fn it_reads_short_prompts_first_and_cuts_anywhere() {
    let policy = (NO_MESH.policy)();
    assert_eq!(policy.cuts_prompts_at(), Some(NonZeroU32::MIN));
    assert_eq!(policy.has_greedy_twins(), GREEDY_TWINS);
    let largest = STEP_SIZES.iter().map(|s| s.tokens).max();
    for writing in [1, 4, 5, 63] {
        let most = policy.most_beside_answers(writing).map(u64::from);
        assert_eq!(most, largest, "beside {writing}");
    }
    let of = |tokens, arrival| WaitingPrompt {
        unread_tokens: UnreadTokens(tokens),
        cached_tokens: CachedTokens(0),
        waited: Duration::ZERO,
        resumes_answer: false,
        had_slot: false,
        begun: false,
        arrival: ArrivalOrder(arrival),
    };
    let mut line = [of(24_000, 0), of(1_024, 1), of(1_025, 2), of(3, 3)];
    policy.order(&Moment::default(), &mut line);
    assert_eq!(line.map(|p| p.arrival.0), [1, 3, 0, 2]);
}

/// **A start would lay the two stores as the plans need them**, with eight ranks on the one device,
/// and the plans take no other numbers of pages and of requests. Control: the right ones give
/// plans.
#[test]
fn a_start_gives_the_two_stores_their_pages() -> Result<(), String> {
    let options = Options::default();
    let sizing = NO_MESH.sizing(GEMMA, &options, None)?;
    let at = sizing.placement(PAGES[0], false)?;
    assert_eq!(at.pages, PAGES);
    assert_eq!(at.devices, vec![1; PARTS]);
    assert_eq!(at.slots, REQUESTS);
    let why = |pages: &[u64]| {
        let mut other = at.clone();
        other.pages = pages.to_vec();
        plans(&sizing.model, &sizing.catalog, &other).err()
    };
    let [whole, window] = PAGES;
    for other in [
        &[whole][..],
        &[whole, window + 1],
        &[whole / 2, window],
        &[window, whole],
    ] {
        let said = why(other).unwrap_or_default();
        assert!(said.contains("take no other"), "{other:?}: {said}");
        let pairs = "--max-in-flight 1 with --window-kept-pages 760";
        assert!(said.ends_with(pairs), "{said}");
    }
    assert_eq!(why(&PAGES), None);
    let mut fewer = at.clone();
    fewer.slots = REQUESTS / 2;
    let said = plans(&sizing.model, &sizing.catalog, &fewer).err();
    assert!(said.is_some_and(|s| s.contains("made for 64 requests")));
    Ok(())
}

/// **The programs that the plans launch**, a line for each: the SHA-256 of its text as the mesh's
/// table has it, and last how many merged units the table does not know. For who builds `coral`: a
/// folder of programs is whole if it has every one of these, and the plans say how many they are.
#[test]
#[ignore = "it holds nothing: a build reads what it prints"]
fn the_programs_that_the_plans_launch() -> Result<(), String> {
    let options = Options::default();
    let sizing = NO_MESH.sizing(GEMMA, &options, None)?;
    let at = sizing.placement(PAGES[0], false)?;
    let all = plans(&sizing.model, &sizing.catalog, &at)?;
    print_launched(all, &|_| Merging::WholeStep)
}

/// The same of the target with pictures: the programs of its steps, with a picture and without, and
/// the encoder's.
#[test]
#[ignore = "it holds nothing: a build reads what it prints"]
fn the_programs_that_the_plans_with_pictures_launch() -> Result<(), String> {
    use crate::pictures::{picture_merging, picture_plans, PICTURE_PAGES};
    let target = crate::tpu_gemma3_pictures();
    let target = Application {
        card: Card {
            gpus: NO_MESH.card.gpus,
            host_memory: NO_MESH.card.host_memory,
            ..target.card
        },
        ..target
    };
    let options = Options::default();
    let sizing = target.sizing(GEMMA, &options, None)?;
    let at = sizing.placement(PICTURE_PAGES[0], false)?;
    let all = picture_plans(sizing.source, &sizing.model, &sizing.catalog, &at)?;
    print_launched(all, &picture_merging)
}

fn print_launched(all: Plans, far: &dyn Fn(&PlanRole) -> Merging) -> Result<(), String> {
    let unknown = RefCell::new(BTreeSet::new());
    let program_of = |unit: &JoinOriginWire, buffers| {
        let asked = question_of(unit, buffers)?;
        digest_for(KIND.target(), &asked).or_else(|| {
            unknown.borrow_mut().insert(asked);
            Some([0; 32])
        })
    };
    let d = in_programs(all, far, &program_of);
    let d = d.map_err(|e| format!("{e:?}"))?.deployment;
    let on_the_mesh = |l: &&LaunchWire| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    };
    let units = d.plans.iter().flat_map(|p| &p.units);
    let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let launches = events.flat_map(|e| &e.launches).filter(on_the_mesh);
    let of: BTreeSet<&[u8]> = launches.map(|l| &l.digest[..]).collect();
    for digest in of.iter().filter(|digest| **digest != [0; 32]) {
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        println!("LAUNCHED {hex}");
    }
    println!("UNKNOWN {} merged units", unknown.borrow().len());
    // Whole, as the table's rows have them: `make_wires.py` takes such a line from `rows`.
    for asked in unknown.borrow().iter() {
        println!("ASKED {asked}");
    }
    Ok(())
}

/// **The target with pictures** has one step under way, the kept pages that this leaves, the pages
/// of its own plans, and greedy twins; all else of its settings is the text's.
#[test]
fn the_target_with_pictures_has_one_step_under_way() {
    let (target, text) = (crate::tpu_gemma3_pictures(), TARGET.config.world);
    let world = target.config.world;
    assert_eq!(world.max_in_flight_batches, 1);
    assert_eq!(world.window_kept_pages, Some(760));
    assert_eq!(world.max_pages, Some(crate::PICTURE_PAGES[0]));
    assert_eq!((world.devices, world.ranks), (text.devices, text.ranks));
    assert!(target.pictures.is_some() && !target.stand_ins.is_empty());
    assert_eq!((target.policy)().has_greedy_twins(), GREEDY_TWINS);
}
