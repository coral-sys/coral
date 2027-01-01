//! **A wrong merged unit over ranks is refused as the server starts, before a program runs.** A
//! layer is one program for all ranks here, so a fault between two of its parts stands in no array
//! at its border. The merge is a proposal of untrusted code: the start joins the declarations of
//! the parts by itself and holds the merged contract to that, and holds each program's data to its
//! launch. Here each of the two is lied to once in each way. The honest plan is taken beside them.
//!
//! The same questions are asked of the real Llama's merged units in
//! `tests/plans/support/mesh_fit.rs`. What only this file has is the start's own answer.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::ProgramMisfit;
use coral_plan_schema::data::{ArgWire, BodyNodeWire, ContractWire, OperandWire};
use coral_plan_schema::open::OpenConfig;
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramResultWire, ProgramWire};
use coral_tpu_sim::chips::{EmittedPrograms, Programs, SimulatedMesh};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::root;
use coral_tpu_sim::server::{pins_of, prepared_for};
use coral_tpu_sim::small::{MergedInRanks, SmallModel};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::LazyLock;

#[path = "both/looks.rs"]
#[allow(dead_code, reason = "each user asks its own part of it")]
mod looks;
use looks::{
    refuses_by, checked, does_not_start, refused, refuses_a_cut_inside_a_program, said, Given, TURN,
};

static GIVEN: LazyLock<Given> =
    LazyLock::new(|| prepared_for::<MergedInRanks, EmittedPrograms>("merged-faults"));

/// Whether a launch of the contract runs a merged unit's program.
fn is_merged(c: &ContractWire) -> bool {
    let launches = c.events.iter().flat_map(|e| &e.launches);
    let mut digests = launches.map(|l| &l.digest[..]);
    let merged: Vec<&Emitted> = all_of::<MergedInRanks>()
        .iter()
        .filter(|p| !p.asked.is_empty())
        .collect();
    digests.any(|d| merged.iter().any(|p| p.sha256[..] == *d))
}

/// The first merged contract that `change` can change. It says whether it did.
fn in_a_merged_contract(c: &mut OpenConfig, change: impl Fn(&mut ContractWire) -> bool) {
    let mut merged = c.plan.contracts.iter_mut().filter(|c| is_merged(c));
    assert!(merged.any(change), "no merged contract has the fault");
}

/// **The honest merged plan is taken, and the check of the data holds every launch of it.** The
/// programs of its launches are all merged units' but those of kernels that stayed alone.
#[test]
fn the_honest_merged_plan_is_taken() {
    assert_eq!(said::<MergedInRanks>(&GIVEN, |_| ()), None);
    let programs = all_of::<MergedInRanks>();
    let merged = programs.iter().filter(|p| !p.asked.is_empty()).count();
    let contracts = GIVEN.0.plan.contracts.iter();
    let contracts = contracts.filter(|c| is_merged(c)).count();
    let held = checked::<MergedInRanks, EmittedPrograms>(&GIVEN.0.plan);
    println!(
        "{merged} of {} programs are of merged units, {contracts} contracts; launches held by the check of the data: {held:?}",
        programs.len()
    );
    assert!(merged > 0 && contracts >= merged);
    assert!(held.is_ok_and(|n| n >= merged));
}

/// Two chips' weights exchanged in the data of each merged program: the first float matrix that
/// lies on chip 3 and the one of the same place in chip 5's.
struct WeightsExchanged;

impl Programs for WeightsExchanged {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        if p.asked.is_empty() {
            return (wire, text);
        }
        let first = |wire: &ProgramWire, chip| {
            wire.takes.iter().position(|t| {
                let a = &t.array;
                a.element == ElementWire::Bf16 && a.shape.len() == 2 && a.place == OnChip(chip)
            })
        };
        if let (Some(three), Some(five)) = (first(&wire, 3), first(&wire, 5)) {
            assert_eq!(wire.takes[three].array.shape, wire.takes[five].array.shape);
            wire.takes[three].array.place = OnChip(5);
            wire.takes[five].array.place = OnChip(3);
        }
        (wire, text)
    }
}

/// **Two ranks' weights exchanged inside a merged unit are refused.**
#[test]
fn weights_exchanged_in_a_merged_unit_are_refused() {
    let what = "weights 3 and 5 exchanged in the data of the merged programs";
    let clause = ProgramMisfit::SeveralChips;
    refuses_by::<MergedInRanks, WeightsExchanged>(&GIVEN, "merged-places", what, clause);
}

/// The places in `c`'s body of eight nodes behind each other of one operator, one for each rank,
/// each of which takes a value of the body as its argument `arg`, and no two the same.
fn a_node_for_each_rank(c: &ContractWire, arg: usize) -> Option<usize> {
    const RANKS: usize = MergedInRanks::RANKS;
    c.body.windows(RANKS).position(|of| {
        let takes: Vec<&OperandWire> = of.iter().filter_map(|n| n.args.get(arg)).collect();
        let from_the_body = takes.iter().all(|a| matches!(a, OperandWire::Body(_)));
        let apart = (1..takes.len()).all(|i| !takes[..i].contains(&takes[i]));
        takes.len() == RANKS && from_the_body && apart && of.iter().all(|n| n.op == of[0].op)
    })
}

/// **Two parts of a joined sum exchanged inside a merged unit**: the model's graph has them in
/// their order.
#[test]
fn parts_exchanged_in_a_merged_unit_are_refused() {
    // Several operators have this name, one for each number of terms.
    let ops = &GIVEN.0.plan.policy.ops;
    let why = refused::<MergedInRanks>(&GIVEN, "parts 3 and 5 of a sum exchanged", |c| {
        in_a_merged_contract(c, |of| {
            let is = |n: &BodyNodeWire| {
                let parts = n.args.len() == MergedInRanks::RANKS && n.args[3] != n.args[5];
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

/// **Rank 3's result given to rank 4's next part**: both ranks' parts are there, and one of them
/// goes on from the other's value. No array at the border of the program says it.
#[test]
fn a_ranks_result_given_to_the_next_rank_is_refused() {
    let why = refused::<MergedInRanks>(&GIVEN, "rank 4 goes on from rank 3's value", |c| {
        in_a_merged_contract(c, |of| {
            let Some(first) = a_node_for_each_rank(of, 0) else {
                return false;
            };
            let of_three = of.body[first + 3].args[0].clone();
            of.body[first + 4].args[0] = of_three;
            true
        });
    });
    assert!(why.contains(NOT_THE_GRAPH), "{why}");
}

/// The plan verifier's words for a body that is not the model's graph: it speaks before the merged
/// contract is held to the joined declaration.
const NOT_THE_GRAPH: &str = "a body node is not a computed node of the derived graph";

/// The start's words for a launch that is not the one that it joins of the parts by itself.
const NOT_THE_JOIN: &str =
    "the launch of a merged unit is not that of its parts, or has other arguments";

/// The arguments of the merged launch of `c`.
fn arguments(c: &mut ContractWire) -> &mut Vec<ArgWire> {
    &mut c.events[0].launches[0].args
}

/// **A merged launch names each pointer once**: one that names its first pointer once more is
/// refused.
#[test]
fn a_merged_launch_with_a_pointer_twice_is_refused() {
    let why = refused::<MergedInRanks>(&GIVEN, "a pointer twice", |c| {
        in_a_merged_contract(c, |of| {
            let args = arguments(of);
            let first = args.iter().find(|a| matches!(a, ArgWire::Ptr { .. }));
            let first = first.expect("a pointer").clone();
            args.push(first);
            true
        });
    });
    assert!(why.contains(NOT_THE_JOIN), "{why}");
}

/// **And one that leaves a pointer out.**
#[test]
fn a_merged_launch_without_a_pointer_is_refused() {
    let why = refused::<MergedInRanks>(&GIVEN, "a pointer left out", |c| {
        in_a_merged_contract(c, |of| {
            let args = arguments(of);
            let last = args.iter().rposition(|a| matches!(a, ArgWire::Ptr { .. }));
            args.remove(last.expect("a pointer"));
            true
        });
    });
    assert!(why.contains(NOT_THE_JOIN), "{why}");
}

/// **Programs that cut a value over the chips inside themselves are refused by name.**
#[test]
fn a_cut_inside_a_merged_program_is_refused() {
    refuses_a_cut_inside_a_program::<MergedInRanks>(&GIVEN, "merged-cut");
}

/// **A launch without its program is refused by the program's digest**, each program in its turn.
#[test]
fn a_launch_without_its_program_is_refused_by_its_digest() {
    let mut held = 0;
    for p in all_of::<MergedInRanks>() {
        let why = refused::<MergedInRanks>(&GIVEN, &format!("without {}", p.name), |c| {
            let of = c.files.iter_mut().find(|g| g.name == "code objects");
            let all = &mut of.expect("the texts").files;
            let before = all.len();
            all.retain(|f| f.bytes != p.text.as_bytes());
            assert_eq!(all.len(), before - 1, "{}", p.name);
        });
        let digest: String = p.sha256.iter().map(|b| format!("{b:02x}")).collect();
        let says = format!("names the program {digest}, whose text was not given");
        assert!(why.contains(&says), "{}: {why}", p.name);
        held += 1;
    }
    println!("{held} programs left out, each refused");
    assert_eq!(held, all_of::<MergedInRanks>().len());
    assert!(held > 0, "no program was left out");
}

/// The text of `p` with one row less in the first of its results that is rows of bits.
fn gives_one_row_less(p: &Emitted) -> String {
    let (body, end) = p.text.rsplit_once("  \"func.return\"(").expect("its end");
    let (values, rest) = end.split_once(") : (").expect("its results");
    let (types, rest) = rest.split_once(") -> ()").expect("their types");
    let mut types: Vec<String> = types.split(", tensor<").map(str::to_string).collect();
    types
        .iter_mut()
        .skip(1)
        .for_each(|t| t.insert_str(0, "tensor<"));
    let all = types.join(", ");
    let rows = |t: &String| {
        let numbers = t.strip_prefix("tensor<")?.strip_suffix("xui16>")?;
        let (rows, width) = numbers.split_once('x')?;
        Some((rows.parse::<u64>().ok()?, width.parse::<u64>().ok()?))
    };
    let of = types.iter().enumerate();
    let of = of.filter_map(|(at, t)| Some((at, rows(t)?))).next();
    let (at, (rows, width)) = of.unwrap_or_else(|| panic!("{}: {all}", p.name));
    let mut values: Vec<&str> = values.split(", ").collect();
    assert_eq!(values.len(), types.len(), "{}", p.name);
    let (from, to) = (
        types[at].clone(),
        format!("tensor<{}x{width}xui16>", rows - 1),
    );
    let less = format!(
        "  %planted = \"stablehlo.slice\"({}) <{{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {}, {width}>, strides = array<i64: 1, 1>}}> : ({from}) -> {to}\n",
        values[at],
        rows - 1
    );
    values[at] = "%planted";
    types[at] = to;
    let (now, values) = (types.join(", "), values.join(", "));
    assert_eq!(
        body.matches(&format!("-> ({all}) {{")).count(),
        1,
        "{}",
        p.name
    );
    let body = body.replace(&format!("-> ({all}) {{"), &format!("-> ({now}) {{"));
    format!("{body}{less}  \"func.return\"({values}) : ({now}) -> (){rest}")
}

/// Whether `p` is the first merged program that has rows of bits among its new results.
fn is_first(p: &Emitted) -> bool {
    let mut merged = all_of::<MergedInRanks>().iter();
    let first = merged.find(|p| !p.asked.is_empty() && new_rows(&p.wire).is_some());
    first.is_some_and(|f| f.sha256 == p.sha256)
}

/// The place of the first new result of `wire` that is rows of bits.
fn new_rows(wire: &ProgramWire) -> Option<usize> {
    wire.gives.iter().position(|g| {
        let bits = g.array.element == ElementWire::U16 && g.array.shape.len() == 2;
        bits && matches!(g.into, ProgramResultWire::Fresh(_))
    })
}

/// The file of a merged program gives one row less than is said of it.
struct FileOneRowLess;

impl Programs for FileOneRowLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        if is_first(p) {
            return (wire, gives_one_row_less(p));
        }
        (wire, text)
    }
}

/// **A file that gives one row less than its program's data say is refused as it is loaded.** The
/// data are right, so no look at them sees it.
#[test]
fn a_file_with_one_row_less_is_refused_as_it_is_loaded() {
    type Chips = SimulatedMesh<FileOneRowLess, MergedInRanks>;
    let (config, _) = prepared_for::<MergedInRanks, FileOneRowLess>("merged-file-row");
    let pins = pins_of(&config.files);
    let not = root::open_for::<MergedInRanks, Chips>(config, pins).err();
    let (why, closed) = not.expect("a refusal").into_parts();
    assert_eq!(closed, Ok(()), "nothing stays open");
    let why = format!("{why:?}");
    println!("REFUSED a file with one row less: {why}");
    assert!(
        why.contains(" of the program is") && why.contains("and its maker says"),
        "{why}"
    );
}

/// The data of `p` with `change` made in its first new result that is rows of bits.
fn says(p: &Emitted, change: impl Fn(&mut ProgramArrayWire)) -> (ProgramWire, String) {
    let (mut wire, text) = EmittedPrograms::of(p);
    if is_first(p) {
        let at = new_rows(&wire).expect("the first one has it");
        change(&mut wire.gives[at].array);
    }
    (wire, text)
}

/// A merged program says one row less of a result.
struct SaysOneRowLess;

impl Programs for SaysOneRowLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        says(p, |a| a.shape[0] -= 1)
    }
}

/// **A merged program that says one row less than its contract writes is refused.**
#[test]
fn a_merged_program_that_says_one_row_less_is_refused() {
    let what = "one row less";
    let clause = ProgramMisfit::WriteNotGiven;
    refuses_by::<MergedInRanks, SaysOneRowLess>(&GIVEN, "merged-row", what, clause);
}

/// A merged program says of a result that it has twice as many rows of half the width.
struct SaysAnotherShape;

impl Programs for SaysAnotherShape {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        says(p, |a| {
            a.shape[0] *= 2;
            a.shape[1] /= 2;
        })
    }
}

/// **A merged program that says another shape is refused by the program that reads the result**:
/// the bytes are as many, so its own contract does not see it.
#[test]
fn a_merged_program_that_says_another_shape_is_refused() {
    let why = does_not_start::<MergedInRanks, SaysAnotherShape>("merged-shape", "another shape");
    assert!(why.contains(ProgramMisfit::OtherArray.words()), "{why}");
}

/// The attention of a merged program reads the table behind its own: the first rows, one more than
/// there are requests, where their lengths are to be, and the other way round.
struct NextTable;

impl Programs for NextTable {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        let list = |at: usize| {
            let a = &wire.takes[at].array;
            let is = a.element == ElementWire::I32 && a.shape.len() == 1;
            is.then(|| a.shape[0])
        };
        let n = wire.takes.len();
        let pairs = (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
        let mut pairs =
            pairs.filter(|(i, j)| list(*i).is_some_and(|long| list(*j) == Some(long + 1)));
        if let (false, Some((lens, starts))) = (p.asked.is_empty(), pairs.next()) {
            let slot = wire.takes[lens].slot;
            wire.takes[lens].slot = wire.takes[starts].slot;
            wire.takes[starts].slot = slot;
        }
        (wire, text)
    }
}

/// **A merged program that reads its table one table further on is refused.**
#[test]
fn a_merged_program_that_reads_the_next_table_is_refused() {
    let what = "the next table";
    let clause = ProgramMisfit::ReadNotTaken;
    refuses_by::<MergedInRanks, NextTable>(&GIVEN, "merged-table", what, clause);
}

/// The attention of each merged program sees its own position and those behind it, in place of
/// those before it.
struct SeesUnwritten;

impl Programs for SeesUnwritten {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        // An attention compares twice so: which rows are of a request, and then which positions a
        // row sees.
        let mask = "comparison_direction LE";
        if p.asked.is_empty() || text.matches(mask).count() < 2 {
            return (wire, text);
        }
        let (before, behind) = text.rsplit_once(mask).expect("the mask");
        (wire, format!("{before}comparison_direction GE{behind}"))
    }
}

/// **A row that reads a position that nobody has written gets no right word**: the chips have a NaN
/// there. No look at a program's data can see it, since the fault is in what the text computes.
#[test]
fn a_merged_program_that_reads_what_nobody_wrote_has_not_the_right_words() {
    let _turn = TURN.lock();
    let one = Sure::by::<MergedInRanks>(prompt(2_016, 9), 8).unwrap_or_else(|why| panic!("{why}"));
    let server = start_for::<MergedInRanks, SeesUnwritten>("merged-unwritten");
    let server = server.unwrap_or_else(|e| panic!("{e:#?}"));
    server.wrong::<MergedInRanks, SeesUnwritten>(&one);
}

/// **A fault that is in no program shows nothing**, and the check of every planted fault says so.
#[test]
#[should_panic(expected = "the fault was never reached")]
fn a_fault_that_is_nowhere_is_told() {
    reached::<MergedInRanks, EmittedPrograms>();
}
