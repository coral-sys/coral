//! **A wrong cut of the model is refused as the server starts, by Coral's own check, before a
//! program runs.** The plan is a proposal of untrusted code. Here it is the small model's in eight
//! ranks, with one lie each: a rank loads another rank's slice of a weight, two ranks load each
//! other's, a slice goes to the other rank's memory, or the parts of a product are joined in
//! another order. The honest plan is taken beside them (`ranks_opening.rs`, and
//! `the_honest_plan_is_taken` here with the same hands).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::ProgramMisfit;
use coral_plan_schema::data::{
    BodyNodeWire, ArgWire, ContractWire, DeploymentWire, DeviceKindWire, LaunchWire, OperandWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramWire};
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::server::prepared_for;
use coral_tpu_sim::small::{LlamaInRanks, SmallModel};
use coral_tpu_sim::texts::Emitted;
use std::collections::BTreeMap;
use std::sync::LazyLock;

static GIVEN: LazyLock<(OpenConfig, SessionConfig)> =
    LazyLock::new(|| prepared_for::<LlamaInRanks, EmittedPrograms>("ranks-faults"));

#[path = "both/looks.rs"]
#[allow(dead_code, reason = "each user asks its own part of it")]
mod looks;
use looks::{does_not_start, exchanged, refused, refuses_by, renamed, said};

/// The two ranks that a lie is about.
const RANKS: [usize; 2] = [3, 5];

#[test]
fn the_honest_plan_is_taken() {
    assert_eq!(said::<LlamaInRanks>(&GIVEN, |_| ()), None);
}

fn on_host(d: &DeploymentWire, l: &LaunchWire) -> bool {
    matches!(d.devices[l.device as usize].kind, DeviceKindWire::Host)
}

/// The units of the load plan that cut the slices of one weight for the two ranks (`cut`), or that
/// bring them to the device: of the first weight that has as many different parts as there are
/// ranks. They stand in the ranks' order.
fn load_units(c: &OpenConfig, cut: bool) -> [usize; 2] {
    let d = &c.plan;
    let units = &d.plans[c.load_plan as usize].units;
    let mut of_weight: BTreeMap<u64, BTreeMap<u64, usize>> = BTreeMap::new();
    for (n, u) in units.iter().enumerate() {
        let launch = &d.contracts[u.contract.0 as usize].events[0].launches[0];
        let cuts = launch.peer.is_none() && on_host(d, launch);
        if let Some(to) = u.binding.outputs.first().filter(|_| cuts == cut) {
            let parts = of_weight.entry(to.node.base.0).or_default();
            parts.entry(to.node.sub).or_insert(n);
        }
    }
    let ranks = LlamaInRanks::RANKS;
    let mut parts = of_weight.into_values().filter(|p| p.len() == ranks);
    let mut parts: Vec<usize> = parts
        .next()
        .expect("a weight in parts")
        .into_values()
        .collect();
    parts.sort_unstable();
    RANKS.map(|r| parts[r])
}

fn contract_of(c: &OpenConfig, unit: usize) -> usize {
    c.plan.plans[c.load_plan as usize].units[unit].contract.0 as usize
}

/// The buffer that a contract writes.
fn written(c: &ContractWire) -> BufferIxWire {
    c.outputs[0].view.cells[0].buffer
}

/// Has unit `to` cut the slice that unit `from` cuts, into its own slot: the launch and all that is
/// said of it, but not whose part the plan says it is.
fn cuts_anothers(c: &mut OpenConfig, honest: &OpenConfig, to: usize, from: usize) {
    let (to, from) = (contract_of(c, to), contract_of(c, from));
    let (own, other) = (
        written(&honest.plan.contracts[to]),
        written(&honest.plan.contracts[from]),
    );
    let mut wrong = honest.plan.contracts[from].clone();
    renamed(&mut wrong, &|b| if b == other { own } else { b });
    assert!(
        wrong != honest.plan.contracts[to],
        "two slices that are the same"
    );
    c.plan.contracts[to] = wrong;
}

/// **One rank loads another rank's slice of a weight.**
#[test]
fn a_rank_that_loads_another_ranks_slice_is_refused() {
    let honest = &GIVEN.0;
    let [three, five] = load_units(honest, true);
    let why = refused::<LlamaInRanks>(&GIVEN, "rank 3 loads slice 5", |c| {
        cuts_anothers(c, honest, three, five)
    });
    assert!(why.starts_with("Plan"), "{why}");
}

/// **Two ranks load each other's slices.** All slices are there, each once.
#[test]
fn two_ranks_that_load_each_others_slices_are_refused() {
    let honest = &GIVEN.0;
    let [three, five] = load_units(honest, true);
    let why = refused::<LlamaInRanks>(&GIVEN, "ranks 3 and 5 load each other's slices", |c| {
        cuts_anothers(c, honest, three, five);
        cuts_anothers(c, honest, five, three);
    });
    assert!(why.starts_with("Plan"), "{why}");
}

/// **The launch cuts another slice than the plan says of it**: only the numbers that the host's
/// kernel is given are the other rank's.
#[test]
fn a_launch_that_cuts_another_slice_than_it_says_is_refused() {
    let honest = &GIVEN.0;
    let [three, five] = load_units(honest, true).map(|u| contract_of(honest, u));
    let why = refused::<LlamaInRanks>(
        &GIVEN,
        "the launch of rank 3 cuts slice 5 and says 3",
        |c| {
            let from = c.plan.contracts[five].events[0].launches[0].args.clone();
            let to = &mut c.plan.contracts[three].events[0].launches[0].args;
            for (to, from) in to.iter_mut().zip(from) {
                if matches!(from, ArgWire::Scalar { .. }) {
                    *to = from;
                }
            }
        },
    );
    // The host's unit means another slice than its launch cuts: what a record of the session can
    // run says it, before a file is looked at.
    let own = why.starts_with("Session") && why.contains("why: OtherMeaning");
    assert!(own, "{why}");
}

/// **Two right slices go to each other's memory on the device.**
#[test]
fn slices_that_go_to_each_others_ranks_are_refused() {
    let honest = &GIVEN.0;
    let [three, five] = load_units(honest, false).map(|u| contract_of(honest, u));
    let why = refused::<LlamaInRanks>(
        &GIVEN,
        "the uploads of ranks 3 and 5 go to each other's buffers",
        |c| {
            let [a, b] = [three, five].map(|n| written(&honest.plan.contracts[n]));
            for n in [three, five] {
                renamed(&mut c.plan.contracts[n], &exchanged(a, b));
            }
        },
    );
    assert!(why.starts_with("Plan"), "{why}");
}

/// The first contract that joins eight parts by `op`, and the place of the join in its body.
fn joining(c: &OpenConfig, op: &str) -> (usize, usize) {
    let is = |n: &BodyNodeWire| {
        n.args.len() == LlamaInRanks::RANKS && c.plan.policy.ops[n.op as usize].id == op
    };
    let mut all = c.plan.contracts.iter().enumerate();
    all.find_map(|(at, of)| Some((at, of.body.iter().position(is)?)))
        .expect("a join")
}

/// **The parts are joined in another order**, side by side or as a sum: the kernel's own
/// declaration says the order.
#[test]
fn parts_joined_in_another_order_are_refused() {
    for op in ["coral/concat", "coral/add"] {
        let why = refused::<LlamaInRanks>(
            &GIVEN,
            &format!("{op} of the parts with 3 and 5 exchanged"),
            |c| {
                let (n, at) = joining(c, op);
                let join = &mut c.plan.contracts[n].body[at];
                assert!(matches!(join.args[3], OperandWire::Body(_)));
                join.args.swap(3, 5);
            },
        );
        assert!(why.starts_with("Plan"), "{op}: {why}");
    }
}

/// **The joined product is a right kernel, given two ranks' weights in each other's place**: what
/// the launch does is as declared, and the parts come out exchanged.
#[test]
fn a_joined_product_with_two_weights_exchanged_is_refused() {
    let why = refused::<LlamaInRanks>(&GIVEN, "the head's weights 3 and 5 exchanged", |c| {
        let n = joining(c, "coral/concat").0;
        let of = &c.plan.contracts[n];
        let weight = |part: usize| {
            let node = &of.body[part];
            let OperandWire::Input(w) = node.args[1] else {
                panic!("a product's weight")
            };
            of.inputs[w as usize].view.cells[0].buffer
        };
        let (a, b) = (weight(3), weight(5));
        renamed(&mut c.plan.contracts[n], &exchanged(a, b));
    });
    assert!(why.starts_with("Plan"), "{why}");
}

/// Chip `one` for chip `other` and the other way round.
fn exchange(a: &mut ProgramArrayWire, one: u32, other: u32) {
    a.place = match a.place {
        OnChip(c) if c == one => OnChip(other),
        OnChip(c) if c == other => OnChip(one),
        place => place,
    };
}

/// The activation's data say of all that ranks 3 and 5 have that it lies on the other's chip.
struct RanksExchanged;

impl Programs for RanksExchanged {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        if p.name.contains("gate_") {
            let takes = wire.takes.iter_mut().map(|t| &mut t.array);
            let gives = wire.gives.iter_mut().map(|g| &mut g.array);
            takes.chain(gives).for_each(|a| exchange(a, 3, 5));
        }
        (wire, text)
    }
}

/// The programs, where one of them says of two ranks' weights that each lies on the other's chip.
/// Its other operands and its results stay where they are. `HEAD`: the head, else the last product
/// of an MLP.
struct PlacesExchanged<const HEAD: bool>;

impl<const HEAD: bool> Programs for PlacesExchanged<HEAD> {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        let of = if HEAD {
            "heads_sampled_"
        } else {
            "products_summed_k12_"
        };
        if p.name.contains(of) {
            // Of all that such a program takes the weights alone are floats at its border.
            let weights = wire.takes.iter_mut().map(|t| &mut t.array);
            let weights = weights.filter(|a| a.element == ElementWire::Bf16);
            assert_eq!(
                weights.map(|a| exchange(a, 3, 5)).count(),
                LlamaInRanks::RANKS
            );
        }
        (wire, text)
    }
}

/// **Two programs that name two chips for one buffer that passes between them.**
#[test]
fn an_array_that_another_program_wrote_on_another_chip_is_refused() {
    let why =
        does_not_start::<LlamaInRanks, RanksExchanged>("two-chips", "two chips for one buffer");
    assert!(why.contains(ProgramMisfit::OtherArray.words()), "{why}");
}

/// **Two ranks' weights exchanged in the data of one program, a product whose parts are summed.**
/// The plan is right and each slice is in its rank's buffer, but the program's data would bring two
/// of them to each other's chip.
#[test]
fn weights_exchanged_in_a_programs_data_are_refused() {
    let what = "weights 3 and 5 of an MLP's last product exchanged in its data";
    let clause = ProgramMisfit::SeveralChips;
    refuses_by::<LlamaInRanks, PlacesExchanged<false>>(&GIVEN, "places-down", what, clause);
}

/// **The same in the head, where no test of words would see it** (`ranks_places.rs`).
#[test]
fn weights_exchanged_in_the_heads_data_are_refused() {
    let what = "weights 3 and 5 of the head exchanged in its data";
    let clause = ProgramMisfit::SeveralChips;
    refuses_by::<LlamaInRanks, PlacesExchanged<true>>(&GIVEN, "places-head", what, clause);
}

/// The first program of a step says one row less of its first result.
struct SaysOneRowLess;

impl Programs for SaysOneRowLess {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        if p.name.starts_with("all8_embed_") {
            wire.gives[0].array.shape[0] -= 1;
        }
        (wire, text)
    }
}

/// **A program that says one row less than its contract writes.**
#[test]
fn a_program_that_says_one_row_less_is_refused() {
    let clause = ProgramMisfit::WriteNotGiven;
    refuses_by::<LlamaInRanks, SaysOneRowLess>(&GIVEN, "ranks-row", "one row less", clause);
}

/// The attention reads the table behind its own: the first rows where the lengths of the requests
/// are to be, and the other way round.
struct NextTable;

impl Programs for NextTable {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        if p.name.starts_with("all8_attend_") {
            let is_list = |i: &usize| wire.takes[*i].array.shape.len() == 1;
            let lists: Vec<usize> = (0..wire.takes.len()).filter(is_list).collect();
            let [lens, starts] = lists[..] else {
                panic!("two lists of numbers, and not {}", lists.len())
            };
            let slot = wire.takes[lens].slot;
            wire.takes[lens].slot = wire.takes[starts].slot;
            wire.takes[starts].slot = slot;
        }
        (wire, text)
    }
}

/// **A program that reads its table one table further on.**
#[test]
fn a_program_that_reads_the_next_table_is_refused() {
    let clause = ProgramMisfit::ReadNotTaken;
    refuses_by::<LlamaInRanks, NextTable>(&GIVEN, "ranks-table", "the next table", clause);
}
