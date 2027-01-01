//! **What goes wrong between the ranks of the small DeepSeek, and who sees it**, with one program a
//! step. Its plans over eight chips are lied to once in each way: a chip has another's rows of a
//! weight, experts, router or part of the pool, or the turned key for the latent. The start refuses
//! each, in the plan and in a program's data. Then the programs compute something else than their
//! data say: what no look at the data can see, the words show.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::ProgramMisfit;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramPlaceWire::OnChip;
use coral_plan_schema::program::{ElementWire, ProgramResultWire, ProgramWire};
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::deepseek::WholeDeepSeek as Model;
use coral_tpu_sim::server::prepared_for;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::LazyLock;

#[path = "both/looks.rs"]
#[allow(dead_code, reason = "each user asks its own part of it")]
mod looks;
use looks::{checked, refused, refuses_a_cut_inside_a_program, refuses_by, said, Given, TURN};

/// The numbers of a row's scores.
const SCORES: &str = "f32";

#[path = "both/ranks.rs"]
#[allow(dead_code, reason = "each user asks its own part of it")]
mod ranks;
use ranks::{
    asked, chosen, copies_differ, exchanged_in_the_plan, is, keeps_its_own, Kind, on_chip,
    places_exchanged, program, RANKS, with_name,
};

static GIVEN: LazyLock<Given> =
    LazyLock::new(|| prepared_for::<Model, EmittedPrograms>("deepseek-faults"));

/// What a rank has for itself, by the shape of its array on a chip.
const DENSE_IN: Kind = (ElementWire::Bf16, &[5, 32]);
const EXPERTS_IN: Kind = (ElementWire::Bf16, &[16, 2, 2, 32]);
const EXPERTS_OUT: Kind = (ElementWire::Bf16, &[16, 32, 2]);
const SHARED_OUT: Kind = (ElementWire::Bf16, &[32, 4]);
const ROUTER: Kind = (ElementWire::Bf16, &[2, 32]);
const POOL: Kind = (ElementWire::U16, &[256, 2, 2, 24]);

/// **The honest plan is taken, and the check of the data holds every launch of it.**
#[test]
fn the_honest_plan_is_taken() {
    assert_eq!(said::<Model>(&GIVEN, |_| ()), None);
    let held = checked::<Model, EmittedPrograms>(&GIVEN.0.plan);
    println!("launches held by the check of the data: {held:?}");
    assert!(held.is_ok_and(|n| n > 0));
}

/// **Programs that cut a value over the chips inside themselves are refused by name.**
#[test]
fn a_cut_inside_a_program_is_refused() {
    refuses_a_cut_inside_a_program::<Model>(&GIVEN, "deepseek-cut");
}

/// **Two ranks with each other's part of a weight, or pool, in the plan are refused.**
#[test]
fn ranks_exchanged_in_the_plan_are_refused() {
    for (what, of) in [
        ("the dense block's rows of ranks 3 and 5", DENSE_IN),
        ("the experts' first products of ranks 3 and 5", EXPERTS_IN),
        ("the experts' last products of ranks 3 and 5", EXPERTS_OUT),
        ("the shared blocks of ranks 3 and 5", SHARED_OUT),
        ("the router's scores of ranks 3 and 5", ROUTER),
    ] {
        exchanged_in_the_plan(what, of);
    }
}

/// **Two chips with each other's part of a pool in the plan are refused**: the launch points one to
/// where the other's pages begin.
#[test]
fn parts_of_a_pool_exchanged_in_the_plan_are_refused() {
    let what = "in the plan: the parts of a pool on chips 3 and 5";
    refused::<Model>(&GIVEN, what, |c| {
        let mut exchanged = 0;
        for c in &mut c.plan.contracts {
            let Some(wire) = program(c).map(|p| &p.wire) else {
                continue;
            };
            let slot = |chip| {
                let mut own = wire.takes.iter().filter(|t| is(&t.array, POOL, chip));
                own.next().map(|t| t.slot as usize)
            };
            if let (Some(a), Some(b)) = (slot(RANKS[0]), slot(RANKS[1])) {
                c.events[0].launches[0].args.swap(a, b);
                exchanged += 1;
            }
        }
        assert!(exchanged > 0, "a step takes a pool");
    });
}

/// The contract of a whole step, and the pools of its layers, in their order: the buffers that a
/// latent and a key are stored in.
fn a_step(all: &mut [ContractWire]) -> (&mut ContractWire, Vec<BufferIxWire>) {
    let whole = |c: &&mut ContractWire| {
        let mut launches = c.events.iter().flat_map(|e| &e.launches);
        launches.next().is_some_and(|l| {
            let mut merged = all_of::<Model>().iter().filter(|p| !p.asked.is_empty());
            merged.any(|p| p.sha256[..] == l.digest[..])
        }) && !c.outputs.iter().all(|o| o.live.is_empty())
    };
    let c = all.iter_mut().find(whole).expect("a step that stores");
    let kept = c.outputs.iter().filter(|o| !o.live.is_empty());
    let mut pools: Vec<_> = kept.map(|o| o.view.cells[0].buffer).collect();
    pools.dedup();
    (c, pools)
}

/// **The turned key where the latent goes, and the latent for the key, is refused**: the unit is
/// not what its parts make together.
#[test]
fn the_key_for_the_latent_is_refused() {
    refused::<Model>(&GIVEN, "in the plan: the key for the latent", |c| {
        let (c, pools) = a_step(&mut c.plan.contracts);
        let of = |o: &coral_plan_schema::data::OutputWire| o.view.cells[0].buffer == pools[1];
        let at: Vec<usize> = (0..c.outputs.len())
            .filter(|n| of(&c.outputs[*n]))
            .collect();
        assert_eq!(at.len(), 2, "a latent and a key");
        let latent = c.outputs[at[0]].source.clone();
        c.outputs[at[0]].source = c.outputs[at[1]].source.clone();
        c.outputs[at[1]].source = latent;
    });
}

/// **A layer whose attention reads another layer's pool is refused.**
#[test]
fn a_layer_that_reads_another_layers_pool_is_refused() {
    refused::<Model>(
        &GIVEN,
        "in the plan: layer 1 reads the pool of layer 2",
        |c| {
            let (c, pools) = a_step(&mut c.plan.contracts);
            let mut read = 0;
            for p in &mut c.inputs {
                for cell in p.view.cells.iter_mut().filter(|c| c.buffer == pools[1]) {
                    cell.buffer = pools[2];
                    read += 1;
                }
            }
            assert_eq!(read, 2, "the kept latents and keys");
        },
    );
}

/// Programs whose data have the array `$of` of the two ranks on each other's chip.
macro_rules! exchanged_in_the_data {
    ($($name:ident, $of:ident;)*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                places_exchanged(p, $of)
            }
        }
    )*};
}
exchanged_in_the_data! {
    DenseExchanged, DENSE_IN;
    ExpertsExchanged, EXPERTS_IN;
    PoolsExchanged, POOL;
}

/// Holds that the start refuses the fault of `P` in the words of the clause `clause`.
fn refused_in_the_data<P: Programs>(name: &'static str, what: &str, clause: ProgramMisfit) {
    refuses_by::<Model, P>(&GIVEN, name, &format!("in the data: {what}"), clause);
}

/// **The same in a program's data**: another chip's rows of the dense block, and another chip's
/// experts.
#[test]
fn weights_exchanged_in_the_data_are_refused() {
    refused_in_the_data::<DenseExchanged>(
        "deepseek-dense",
        "the dense block's rows of ranks 3 and 5",
        ProgramMisfit::SeveralChips,
    );
    refused_in_the_data::<ExpertsExchanged>(
        "deepseek-experts",
        "the experts of ranks 3 and 5",
        ProgramMisfit::SeveralChips,
    );
}

/// **And two chips' parts of a pool.** The attention is every chip's only where the parts lie on
/// the chips in their order, so the clause is that of a value made on several chips.
#[test]
fn pools_exchanged_in_the_data_are_refused() {
    let what = "the pools of ranks 3 and 5";
    refused_in_the_data::<PoolsExchanged>("deepseek-pools", what, ProgramMisfit::SeveralChips);
}

/// The pools are given, and given back, as floats of 16 bits.
struct PoolsOfFloats;
impl Programs for PoolsOfFloats {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        let pool = |t: &coral_plan_schema::program::ProgramArrayWire| {
            (t.element, &t.shape[..]) == (POOL.0, POOL.1)
        };
        for at in 0..wire.takes.len() {
            if pool(&wire.takes[at].array) {
                wire.takes[at].array.element = ElementWire::Bf16;
                let mut back = wire.gives.iter_mut();
                let own = back.find(|g| g.into == ProgramResultWire::InPlace(at as u32));
                own.expect("it comes back").array.element = ElementWire::Bf16;
            }
        }
        (wire, text)
    }
}

/// **A pool of floats is refused**: a chip hands one on with its smallest numbers turned to 0.
#[test]
fn a_pool_of_floats_is_refused() {
    refused_in_the_data::<PoolsOfFloats>(
        "deepseek-floats",
        "the pools as floats",
        ProgramMisfit::InPlace,
    );
}

/// The gain of a score, as the emitter writes it.
fn without_the_gain(text: &str) -> (String, usize) {
    let own = |l: &str| l.contains("\"stablehlo.constant\"") && l.contains("dense<1.26");
    let mut changed = 0;
    let lines = text.split_inclusive('\n').map(|l| {
        if !own(l) {
            return l.to_string();
        }
        let (before, rest) = l.split_once("dense<").expect("a number");
        let behind = rest.split_once('>').expect("its end").1;
        changed += 1;
        format!("{before}dense<1.0>{behind}")
    });
    (lines.collect(), changed)
}

/// Programs whose scores are not multiplied by the gain.
struct NoGain;
impl Programs for NoGain {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, without_the_gain(&text).0)
    }
}

/// **The gain left out changes the words**: it is in no type and no array, so nothing else sees it.
#[test]
fn the_gain_left_out_changes_the_words() {
    let _turn = TURN.lock();
    let gains = all_of::<Model>()
        .iter()
        .map(|p| without_the_gain(&p.text).1);
    let gains: Vec<usize> = gains.collect();
    println!("gains of each program: {gains:?}");
    assert!(gains.contains(&3), "one a layer");
    let (server, right) = asked::<NoGain>("deepseek-gain");
    server.wrong::<Model, NoGain>(&right);
}

/// Chip 3 takes expert 15 - i for each expert i that it is given.
struct KeepsAnotherChoice;
impl Programs for KeepsAnotherChoice {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        keeps_its_own(p, "i32", |name, ids, of| {
            [
                format!("  %{name}l = \"stablehlo.constant\"() <{{value = dense<15> : {of}}}> : () -> {of}\n"),
                format!("  %{name}m = \"stablehlo.subtract\"(%{name}l, {ids}) : ({of}, {of}) -> {of}\n"),
            ]
            .concat()
        })
    }
}

/// **A chip that departs from the choice of experts that it is given is told by its name**: a step
/// gives back each layer's list of experts, and the comparison of the copies sees it.
#[test]
fn another_choice_on_one_chip_is_told() {
    copies_differ::<KeepsAnotherChoice>("deepseek-choice", 3);
}

/// `text` in which every attention reads its pool as the step was given it, and how many do. A
/// store is a scatter into a pool, in this form or shaped flat and back; what leaves the program is
/// what was stored.
fn reads_before(p: &Emitted) -> (String, usize) {
    let on_chip_0 = |t: &&coral_plan_schema::program::ProgramTakesWire| !matches!(t.array.place, OnChip(c) if c != 0);
    let own = p.wire.takes.iter().filter(on_chip_0).enumerate();
    let pools: Vec<String> = own
        .filter(|(_, t)| (t.array.element, &t.array.shape[..]) == (POOL.0, POOL.1))
        .map(|(at, _)| format!("%arg{at}"))
        .collect();
    let made = |l: &str| l.trim().split_once(" = ").map(|m| m.0.to_string());
    let (mut stored, mut last, mut changed) = (vec![], None::<String>, 0);
    let mut out = String::new();
    for line in p.text.split_inclusive('\n') {
        let shaped = last.as_ref().filter(|s| {
            line.contains("\"stablehlo.reshape\"(") && line.contains(&format!("({s})"))
        });
        if let (Some(_), Some(name)) = (shaped, made(line)) {
            *stored.last_mut().expect("a store") = name;
            last = None;
            out.push_str(line);
            continue;
        }
        let mut now = line.to_string();
        if !line.contains("func.return") {
            for (name, pool) in stored.iter().zip(&pools) {
                now = with_name(&now, name, pool);
            }
        }
        changed += usize::from(now != line);
        out.push_str(&now);
        if line.contains("\"stablehlo.scatter\"(") {
            last = made(line);
            stored.extend(last.clone());
        }
    }
    assert_eq!(stored.len(), pools.len(), "{}: a store a pool", p.name);
    (out, changed)
}

/// Programs whose attentions read before the store.
struct ReadsBefore;
impl Programs for ReadsBefore {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        (p.wire.clone(), reads_before(p).0)
    }
}

/// **An attention that reads its pool as it was before the step is seen in the words**: a row does
/// not find itself, nor the rows before it in the same step.
#[test]
fn an_attention_that_reads_before_the_store_changes_the_words() {
    let _turn = TURN.lock();
    let all = all_of::<Model>().iter().map(|p| reads_before(p).1);
    let all: Vec<usize> = all.collect();
    println!("lines that read before the store: {all:?}");
    assert!(all.iter().filter(|n| **n >= 3).count() == 14, "every step");
    let (server, right) = asked::<ReadsBefore>("deepseek-before");
    server.wrong::<Model, ReadsBefore>(&right);
}

/// `text` in which chip 3 gives zeros in the place of its part of every attention, and how many of
/// them there are. An attention gathers the largest scores of the eight chips, a number a row and
/// a head, and the next sum over the chips is that of their parts.
fn without_a_part(text: &str) -> (String, usize) {
    let (mut out, mut waits, mut changed) = (String::new(), false, 0);
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    for (at, line) in lines.iter().enumerate() {
        let gathered = line.contains(" = \"stablehlo.all_gather\"(")
            && line.trim_end().ends_with(&format!("x8x{SCORES}>"))
            && line
                .rsplit_once("-> tensor<")
                .is_some_and(|t| t.1.matches('x').count() == 3);
        waits |= gathered;
        let sum = line
            .split_once(" = \"stablehlo.all_reduce\"(")
            .filter(|_| waits);
        let Some((_, rest)) = sum else {
            out.push_str(line);
            continue;
        };
        let part = rest.split_once(')').expect("its operand").0;
        let end = lines[at..]
            .iter()
            .find(|l| l.starts_with("  }) : ("))
            .expect("its end");
        let of = end
            .rsplit_once("-> tensor<")
            .expect("its type")
            .1
            .trim_end();
        let of = of.strip_suffix('>').expect("its type");
        let (shape, element) = of.rsplit_once('x').expect("a shape");
        let name = format!("gone{changed}");
        out.push_str(&on_chip(&name, 3, shape));
        out.push_str(&format!("  %{name}z = \"stablehlo.constant\"() <{{value = dense<0.0> : tensor<{of}>}}> : () -> tensor<{of}>\n"));
        out.push_str(&chosen(&name, shape, element, &format!("%{name}z"), part));
        out.push_str(&with_name(line, part, &format!("%{name}")));
        (waits, changed) = (false, changed + 1);
    }
    (out, changed)
}

/// Programs in which one chip leaves its part out of every attention.
struct PartLeftOut;
impl Programs for PartLeftOut {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, without_a_part(&text).0)
    }
}

/// **A chip that leaves its part out of the attention changes the words**, and nothing else says
/// it: the arrays lie as they should, so the check of the programs' data takes the plan, and the
/// server starts. That the parts put together are the attention over all pages is believed of the
/// text (`xla-attention-in-parts`).
#[test]
fn a_part_left_out_of_the_attention_changes_the_words_alone() {
    let _turn = TURN.lock();
    let all = all_of::<Model>().iter().map(|p| without_a_part(&p.text).1);
    let all: Vec<usize> = all.collect();
    println!("attentions without chip 3's part, of each program: {all:?}");
    assert!(
        all.iter().filter(|n| **n == 3).count() >= 2,
        "one a layer, in both steps"
    );
    assert!(
        checked::<Model, PartLeftOut>(&GIVEN.0.plan).is_ok_and(|n| n > 0),
        "the start sees it"
    );
    // Pages are given out from each chip in turn, so a prompt of 40 words or more has some on
    // chip 3. The likeliest word hangs on an eighth of the pages now and then alone: of forty
    // requests 25 got other words. So sixteen are asked, and how many get other words is told.
    let all = Sure::found::<Model>(1_500_000, &[40, 60, 100, 160], 16, 4);
    let server = start_for::<Model, PartLeftOut>("deepseek-part").expect("the start takes it");
    let mut other = 0;
    for one in &all {
        let words = server.ask(&one.prompt, one.words.len()).words();
        let words = words.expect("words, right ones or not");
        other += usize::from(words != one.words);
    }
    println!(
        "without chip 3's part {other} of {} requests get other words",
        all.len()
    );
    assert!(other > 0, "the fault is not seen");
    let (code, said) = server.ended();
    assert_eq!(code, 0, "the session goes on: {said:#?}");
}
