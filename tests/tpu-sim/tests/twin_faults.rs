//! **What the start refuses of the small twin of the v6e server, before a program runs**: a plan or
//! a program with a fault inside a step of one program, each by its own reason. A whole step has
//! all layers in it, so most of its values stand in no array at its border.
//!
//! `merged_faults.rs` asks the same of programs of a layer. New here is what only a whole step can
//! have: the weights of two layers exchanged. The start refuses it in the plan, and in a program's
//! data, which have to be the first lines of its text. In what the text computes the words tell it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::ProgramMisfit;
use coral_device_tpu::ChipKind;
use coral_plan_schema::data::{ArgWire, BodyNodeWire, ContractWire, OperandWire};
use coral_plan_schema::open::OpenConfig;
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramResultWire, ProgramWire};
use coral_tpu_sim::chips::{EmittedPrograms, Programs, SimulatedMesh};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::otherwise::{planted, with_name, Otherwise};
use coral_tpu_sim::root::{self, SmallChips};
use coral_tpu_sim::server::{pins_of, prepared_for};
use coral_tpu_sim::small::{SmallModel, TwinWhole as Model};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::LazyLock;

#[path = "both/looks.rs"]
#[allow(dead_code, reason = "each user asks its own part of it")]
mod looks;
use looks::{
    checked, does_not_start, refused, refuses_a_cut_inside_a_program, refuses_by, said, Given, TURN,
};

static GIVEN: LazyLock<Given> =
    LazyLock::new(|| prepared_for::<Model, EmittedPrograms>("twin-faults"));

/// Whether `p` is a step of one program: it alone reads a pool that it has stored itself.
fn is_whole(p: &Emitted) -> bool {
    planted(p, Otherwise::ReadsBefore).1 > 0
}

/// The programs of whole steps, one with each head for each size of a step of answers.
static WHOLE: LazyLock<Vec<&'static Emitted>> = LazyLock::new(|| {
    let all: Vec<_> = all_of::<Model>().iter().filter(|p| is_whole(p)).collect();
    assert_eq!(all.len(), 8, "texts of a whole step");
    all
});

/// The first contract of a whole step that `change` can change.
fn in_a_whole_step(c: &mut OpenConfig, change: impl Fn(&mut ContractWire) -> bool) {
    let runs_one = |c: &&mut ContractWire| {
        let mut launches = c.events.iter().flat_map(|e| &e.launches);
        launches.any(|l| WHOLE.iter().any(|p| p.sha256[..] == l.digest[..]))
    };
    let mut whole = c.plan.contracts.iter_mut().filter(runs_one);
    assert!(whole.any(change), "no whole step has the fault");
}

/// The plan verifier's words for a body that is not the model's graph.
const NOT_THE_GRAPH: &str = "a body node is not a computed node of the derived graph";

/// **The honest plan is taken, and the check of the data holds every launch of it.**
#[test]
fn the_honest_plan_is_taken() {
    assert_eq!(said::<Model>(&GIVEN, |_| ()), None);
    let held = checked::<Model, EmittedPrograms>(&GIVEN.0.plan);
    println!(
        "{} programs, {} of a whole step; launches held by the check of the data: {held:?}",
        all_of::<Model>().len(),
        WHOLE.len()
    );
    assert!(held.is_ok_and(|n| n >= WHOLE.len()));
}

/// **Two parts of a sum over the ranks exchanged inside a whole step are refused.**
#[test]
fn parts_exchanged_in_a_whole_step_are_refused() {
    let ops = &GIVEN.0.plan.policy.ops;
    let why = refused::<Model>(&GIVEN, "parts 3 and 5 of a sum exchanged", |c| {
        in_a_whole_step(c, |of| {
            let is = |n: &BodyNodeWire| {
                let parts = n.args.len() == Model::RANKS && n.args[3] != n.args[5];
                ops[n.op as usize].id == "coral/add" && parts
            };
            let Some(at) = of.body.iter().position(is) else {
                return false;
            };
            of.body[at].args.swap(3, 5);
            true
        });
    });
    assert!(why.contains(NOT_THE_GRAPH), "{why}");
}

/// Two places of `c`'s body with one operator, in different layers, that take an input of the unit
/// as their last argument: the weights of the two.
fn weights_of_two_layers(c: &ContractWire) -> Option<(usize, usize)> {
    let weight = |n: &BodyNodeWire| match n.args.last() {
        Some(OperandWire::Input(at)) if n.args.len() > 1 => Some(*at),
        _ => None,
    };
    let of: Vec<(usize, u64, u64)> = c
        .body
        .iter()
        .enumerate()
        .filter_map(|(i, n)| Some((i, weight(n)?, n.op)))
        .collect();
    // The operator that has the most of them: each layer has as many, one after the other.
    let same = |op: u64| of.iter().filter(move |x| x.2 == op).map(|x| x.0);
    let most = of.iter().max_by_key(|x| same(x.2).count())?.2;
    let same: Vec<usize> = same(most).collect();
    (same.len() >= 2 * Model::RANKS).then(|| (same[0], same[same.len() / 2]))
}

/// **The weights of two layers exchanged inside a whole step are refused**: the model's graph has
/// each at its place.
#[test]
fn the_weights_of_two_layers_exchanged_in_the_plan_are_refused() {
    let why = refused::<Model>(&GIVEN, "the weights of two layers exchanged", |c| {
        in_a_whole_step(c, |of| {
            let Some((a, b)) = weights_of_two_layers(of) else {
                return false;
            };
            let last = of.body[a].args.len() - 1;
            if of.body[b].args.len() != last + 1 || of.body[a].args[last] == of.body[b].args[last] {
                return false;
            }
            let kept = of.body[a].args[last].clone();
            of.body[a].args[last] = of.body[b].args[last].clone();
            of.body[b].args[last] = kept;
            true
        });
    });
    assert!(why.contains(NOT_THE_GRAPH), "{why}");
}

/// **A whole step whose launch leaves a pointer out, or names one twice, is refused.**
#[test]
fn a_launch_with_another_number_of_pointers_is_refused() {
    const NOT_THE_JOIN: &str =
        "the launch of a merged unit is not that of its parts, or has other arguments";
    for twice in [true, false] {
        let what = if twice {
            "a pointer twice"
        } else {
            "a pointer left out"
        };
        let why = refused::<Model>(&GIVEN, what, |c| {
            in_a_whole_step(c, |of| {
                let args = &mut of.events[0].launches[0].args;
                let is = |a: &ArgWire| matches!(a, ArgWire::Ptr { .. });
                if twice {
                    let first = args.iter().find(|a| is(a)).expect("a pointer").clone();
                    args.push(first);
                } else {
                    args.remove(args.iter().rposition(is).expect("a pointer"));
                }
                true
            });
        });
        assert!(why.contains(NOT_THE_JOIN), "{what}: {why}");
    }
}

/// **A whole step without its text is refused by the text's digest**, each of them.
#[test]
fn a_whole_step_without_its_text_is_refused_by_its_digest() {
    for p in &*WHOLE {
        let why = refused::<Model>(&GIVEN, &format!("without {}", p.name), |c| {
            let of = c.files.iter_mut().find(|g| g.name == "code objects");
            let all = &mut of.expect("the texts").files;
            let before = all.len();
            all.retain(|f| f.bytes != p.text.as_bytes());
            assert_eq!(all.len(), before - 1, "{}", p.name);
        });
        let digest: String = p.sha256.iter().map(|b| format!("{b:02x}")).collect();
        let says = format!("names the program {digest}, whose text was not given");
        assert!(why.contains(&says), "{}: {why}", p.name);
    }
}

/// **A program whose manifest is of another kind of chip, or of none, is refused by its name**: the
/// chips here are of the kind that the other manifests say.
#[test]
fn a_program_made_for_other_chips_is_refused_by_its_name() {
    let own = format!("\"mesh\": \"{}-8\"", SmallChips::chip());
    for (other, said) in [("\"mesh\": \"v6e-8\"", "v6e-8"), ("", "")] {
        let name = format!("{}.manifest", WHOLE[0].name);
        let what = format!("the manifest says {other:?} in place of {own:?}");
        let why = refused::<Model>(&GIVEN, &what, |c| {
            let of = c.files.iter_mut().find(|g| g.name == "kernel manifests");
            let all = &mut of.expect("the manifests").files;
            let file = all
                .iter_mut()
                .find(|f| f.name.ends_with(&name))
                .expect("its manifest");
            let text = String::from_utf8(file.bytes.clone()).expect("text");
            assert_eq!(text.matches(&own).count(), 1, "{text}");
            file.bytes = text.replace(&own, other).into_bytes();
        });
        let says = format!("{name} says that its program was compiled for {said}");
        assert!(why.contains(&says), "{why}");
        let alone = format!(
            "this server runs programs for {}-8 alone",
            SmallChips::chip()
        );
        assert!(why.contains(&alone), "{why}");
    }
}

/// The data of `p` with `change` made in it, if it is a whole step.
fn other(p: &Emitted, change: impl Fn(&mut ProgramWire)) -> (ProgramWire, String) {
    let (mut wire, text) = EmittedPrograms::of(p);
    if is_whole(p) {
        change(&mut wire);
    }
    (wire, text)
}

/// The places among what `wire` takes of the float matrices on chip `chip`.
fn matrices(wire: &ProgramWire, chip: u32) -> Vec<usize> {
    let is = |a: &ProgramArrayWire| {
        a.element == ElementWire::Bf16 && a.shape.len() == 2 && a.place == OnChip(chip)
    };
    let takes = wire.takes.iter().enumerate();
    takes
        .filter(|(_, t)| is(&t.array))
        .map(|(at, _)| at)
        .collect()
}

/// Two chips' weights exchanged in the data.
struct ChipsExchanged;

impl Programs for ChipsExchanged {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        other(p, |wire| {
            let (three, five) = (matrices(wire, 3)[0], matrices(wire, 5)[0]);
            wire.takes[three].array.place = OnChip(5);
            wire.takes[five].array.place = OnChip(3);
        })
    }
}

/// **Two chips' weights exchanged in the data of a whole step are refused.**
#[test]
fn weights_of_two_chips_exchanged_are_refused() {
    let what = "weights 3 and 5 exchanged in the data of the whole steps";
    refuses_by::<Model, ChipsExchanged>(&GIVEN, "twin-places", what, ProgramMisfit::SeveralChips);
}

/// Whether an array is that of the picked words.
fn are_tokens(a: &ProgramArrayWire) -> bool {
    a.element == ElementWire::I64 && a.shape.len() == 1
}

/// Every whole step says one token less of each chip's result.
struct SaysOneTokenLess;

impl Programs for SaysOneTokenLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        other(p, |wire| {
            let tokens = wire.gives.iter_mut().filter(|g| are_tokens(&g.array));
            tokens.for_each(|g| g.array.shape[0] -= 1);
        })
    }
}

/// **A whole step that says one token less than its contract writes is refused.**
#[test]
fn a_whole_step_that_says_one_token_less_is_refused() {
    // Words that come back in the array of an argument have to be as long as it.
    let tokens = WHOLE[0].wire.gives.iter().find(|g| are_tokens(&g.array));
    let clause = match tokens.expect("a result of words").into {
        ProgramResultWire::InPlace(_) => ProgramMisfit::InPlace,
        ProgramResultWire::Fresh(_) => ProgramMisfit::WriteNotGiven,
    };
    refuses_by::<Model, SaysOneTokenLess>(&GIVEN, "twin-token", "one token less", clause);
}

/// Every whole step says that its page table has a list less than its step has requests.
struct SaysOneListLess;

impl Programs for SaysOneListLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        other(p, |wire| {
            let is = |a: &ProgramArrayWire| a.element == ElementWire::I32 && a.shape.len() == 2;
            let tables = wire.takes.iter_mut().filter(|t| is(&t.array));
            tables.for_each(|t| t.array.shape[0] -= 1);
        })
    }
}

/// **A whole step that takes one page list less than its contract reads is refused.**
#[test]
fn a_whole_step_that_takes_one_list_less_is_refused() {
    let clause = ProgramMisfit::ReadNotTaken;
    refuses_by::<Model, SaysOneListLess>(&GIVEN, "twin-list", "one page list less", clause);
}

/// **Programs that cut a value over the chips inside themselves are refused by name.**
#[test]
fn a_cut_inside_a_program_is_refused() {
    refuses_a_cut_inside_a_program::<Model>(&GIVEN, "twin-cut");
}

/// The file of a whole step has a token less than is said of it: its last chip's tokens, without
/// the last row's.
struct FileOneTokenLess;

impl Programs for FileOneTokenLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, if is_whole(p) { one_token_less(p) } else { text })
    }
}

/// The text of `p`, whose picked words are one shorter.
fn one_token_less(p: &Emitted) -> String {
    let (body, end) = p.text.rsplit_once("  \"func.return\"(").expect("its end");
    let (values, rest) = end.split_once(") : (").expect("its results");
    let (types, rest) = rest.split_once(") -> ()").expect("their types");
    let mut of: Vec<String> = types.split(", tensor<").map(str::to_string).collect();
    of.iter_mut()
        .skip(1)
        .for_each(|t| t.insert_str(0, "tensor<"));
    let words = |t: &String| {
        t.strip_prefix("tensor<")?
            .strip_suffix("xi64>")?
            .parse::<u64>()
            .ok()
    };
    let at = of.iter().position(|t| words(t).is_some());
    let at = at.unwrap_or_else(|| panic!("{}: {types}", p.name));
    let long = words(&of[at]).expect("a length") - 1;
    let mut values: Vec<&str> = values.split(", ").collect();
    assert_eq!(values.len(), of.len(), "{}", p.name);
    let (from, to) = (of[at].clone(), format!("tensor<{long}xi64>"));
    let less = format!(
        "  %planted = \"stablehlo.slice\"({}) <{{start_indices = array<i64: 0>, limit_indices = array<i64: {long}>, strides = array<i64: 1>}}> : ({from}) -> {to}\n",
        values[at]
    );
    values[at] = "%planted";
    of[at] = to;
    let (now, values) = (of.join(", "), values.join(", "));
    let head = format!("-> ({types}) {{");
    assert_eq!(body.matches(&head).count(), 1, "{}", p.name);
    let body = body.replace(&head, &format!("-> ({now}) {{"));
    format!("{body}{less}  \"func.return\"({values}) : ({now}) -> (){rest}")
}

/// **A file that gives a token less than its program's data say is refused as it is loaded.**
#[test]
fn a_file_with_a_token_less_is_refused_as_it_is_loaded() {
    let (config, _) = prepared_for::<Model, FileOneTokenLess>("twin-file");
    let pins = pins_of(&config.files);
    let not = root::open_for::<Model, SimulatedMesh<FileOneTokenLess, Model>>(config, pins).err();
    let (why, closed) = not.expect("a refusal").into_parts();
    assert_eq!(closed, Ok(()), "nothing stays open");
    let why = format!("{why:?}");
    println!("REFUSED a file with one token less: {why}");
    // The words come back in the array of the picks that stay, so their length is asked there.
    let says = "is written into output 0, which is not of its type";
    assert!(why.contains(says), "{why}");
}

/// The two places among `all` of the last product's weights of an MLP, `[128, 12]`: each layer has
/// them once on a chip.
fn last_products(wire: &ProgramWire, all: &[usize]) -> [usize; 2] {
    let is = |at: &&usize| wire.takes[**at].array.shape == [128, 12];
    let of: Vec<usize> = all.iter().filter(is).copied().collect();
    of.try_into().expect("the last product of each layer")
}

/// Two layers' weights exchanged in the data of each whole step, on every chip.
struct LayersExchanged;

impl Programs for LayersExchanged {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        other(p, |wire| {
            for chip in 0..Model::RANKS as u32 {
                let [first, second] = last_products(wire, &matrices(wire, chip));
                let slot = wire.takes[first].slot;
                wire.takes[first].slot = wire.takes[second].slot;
                wire.takes[second].slot = slot;
            }
        })
    }
}

/// **Two layers' weights exchanged in a program's data are refused, since the data have to be the
/// first lines of the program's own text.** Against the contract they are right: each array is
/// read, whole, on its chip and of its type.
#[test]
fn the_weights_of_two_layers_exchanged_in_the_data_are_refused_by_the_text() {
    let held = checked::<Model, LayersExchanged>(&GIVEN.0.plan);
    println!("the check of the data against the contracts takes them: {held:?}");
    assert!(held.is_ok_and(|n| n > 0));
    let why = does_not_start::<Model, LayersExchanged>("twin-layers", "two layers exchanged");
    let says = "does not begin with the lines that say what it takes and gives";
    assert!(why.contains(says), "{why}");
}

/// Each whole step computes with the weights of the other layer: in what a chip runs the names of
/// the two arrays stand in each other's place, behind the line that names the arguments.
struct ComputesWithTheOther;

impl Programs for ComputesWithTheOther {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        if !is_whole(p) {
            return (wire, text);
        }
        // A chip's own arguments are counted by themselves.
        let on_chip_0 = |a: &ProgramArrayWire| !matches!(a.place, OnChip(c) if c != 0);
        let own: Vec<usize> = (0..wire.takes.len())
            .filter(|at| on_chip_0(&wire.takes[*at].array))
            .collect();
        let of = last_products(&wire, &matrices(&wire, 0));
        let [a, b] = of.map(|at| own.iter().position(|o| *o == at).expect("one of chip 0's"));
        let [a, b] = [a, b].map(|n| format!("%arg{n}"));
        let one = |line: &str| {
            if line.contains("func.func") {
                return line.to_string();
            }
            let line = with_name(line, &a, "%other");
            with_name(&with_name(&line, &b, &a), "%other", &b)
        };
        let other: String = text.split_inclusive('\n').map(one).collect();
        assert_ne!(other, text, "{}: neither is used", p.name);
        (wire, other)
    }
}

/// **A whole step that computes with another layer's weights is seen in the words**, and by nothing
/// else: what a program does with an array is its text's word, which the start believes.
#[test]
fn a_whole_step_that_computes_with_another_layers_weights_changes_the_words() {
    let _turn = TURN.lock();
    let one = &Sure::found::<Model>(950_000, &[9], 1, 8)[0];
    let server = start_for::<Model, ComputesWithTheOther>("twin-other-layer");
    let server = server.unwrap_or_else(|e| panic!("{e:#?}"));
    server.wrong::<Model, ComputesWithTheOther>(one);
}

/// **A fault that is in no program shows nothing**, and the check of every planted fault says so.
#[test]
#[should_panic(expected = "the fault was never reached")]
fn a_fault_that_is_nowhere_is_told() {
    reached::<Model, EmittedPrograms>();
}
