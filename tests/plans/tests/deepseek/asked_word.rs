//! **A word that a kernel asks only to be at least a number**, from the plans' builder to the words
//! that a client hears: vLLM's product of the experts compares the first lane of each block with
//! one word, the lanes in use, and leaves out a block past it. In vLLM the host writes the word.
//! Here the experts' kernel of the CPU asks for it as the H100's contracts do: a buffer of one
//! word, a fact that bounds it, and a read of its bytes. The builder puts the word in the step's
//! block, the engine's block writer fills it from the fact, and the kernel reads it.
//!
//! Controls: a contract that asks for too small a number, whose client hears other words than the
//! published ones; and one that reads the word and says nothing of it, which the plan verifier
//! accepts and the startup of the block's writer refuses.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::{asked, ASKING, LANES};
use crate::published::cases;
use crate::session::{as_is, right, side_by_side, with_plans};
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_block_writer, PlanBlockWriter, WriterFault,
};
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::list;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::library::formats;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, CellWire, LinearWire, ViewWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{KernelBuild, BufferRoleWire, BuiltWire, NeedWire, BatchBucketWire};
use coral_test_plans::deepseek::{config, plans_with, reference, CLASSES, TWO};
use coral_test_plans::read::ReadPlans;
use vstd::prelude::Ghost;

type Codecs = list![Bf16, F32, I32, I64, U32];

/// The entry of the experts' product, and the role of the word.
const PRODUCT: &str = "coral.cpu/expert-product-f32";
const ROLE: &str = "filled";
/// The experts that a row takes, in the model's small sizes.
const CHOSEN: u64 = 2;

/// What the contract says of the word: at least the lanes of all rows of the class; at least one
/// lane; nothing.
const ALL: u8 = 0;
const ONE_LANE: u8 = 1;
const NOTHING: u8 = 2;

fn number(constant: i64) -> LinearWire {
    LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn plain(constant: i64) -> AffineWire {
    AffineWire {
        linear: number(constant),
        words: vec![],
    }
}

/// The lanes of all products of a step of `steps` rows.
fn lanes(steps: u64) -> u64 {
    LANES * CHOSEN * steps
}

/// The plain kernel's contract for `need`, with the word: what it says of it is `SAYS`.
fn build<const SAYS: u8>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let entries = coral_cpu_kernels::catalog().entries;
    let entry = entries
        .iter()
        .find(|e| e.id == PRODUCT)
        .ok_or("no product of the experts")?;
    let mut b = entry.build.of(need)?;
    let buffer = BufferIxWire(b.buffers.len() as u64);
    b.buffers.push(BufferRoleWire {
        buffer,
        role: ROLE.to_string(),
        bytes: Some(4),
        scratch: false,
        rank: None,
        persistent: false,
    });
    let [e] = &mut b.contract.events[..] else {
        return Err("one event");
    };
    let [l] = &mut e.launches[..] else {
        return Err("one launch");
    };
    l.digest = ASKING.to_vec();
    l.args.push(ArgWire::Ptr {
        buffer,
        offset: plain(0),
    });
    e.reads.push(ViewWire {
        rank: 1,
        bounds: vec![number(1)],
        guards: vec![],
        cells: vec![CellWire {
            buffer,
            offset: plain(0),
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: number(0),
    });
    let least = match SAYS {
        ALL => lanes(need.bucket.tokens),
        ONE_LANE => 1,
        _ => return Ok(b),
    };
    let word = WordWire {
        buffer,
        index: number(0),
        kind: WordKindWire::I32,
    };
    let conclusion = AffineWire {
        linear: number(-(least as i64)),
        words: vec![(1, word)],
    };
    e.int_pre.push(AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    });
    Ok(b)
}

/// The plans of the model with experts after its first layer, whose product of the experts is
/// `build::<SAYS>`.
fn plans<const SAYS: u8>(classes: &[BatchBucketWire]) -> ReadPlans {
    let change = |k: &mut coral_plan_schema::kernel::KernelCatalogWire| {
        let entry = k
            .entries
            .iter_mut()
            .find(|e| e.id == PRODUCT)
            .expect("the product of the experts");
        entry.build = KernelBuild::Whole(build::<SAYS>);
    };
    plans_with(config(1).expect("the model"), classes, &change).expect("plans")
}

/// The model.
fn model() -> ModelData {
    model_of(reference(1).expect("the model").data)
}

/// Why the plan verifier refuses the plans, if it does.
fn refusal(p: &ReadPlans) -> Option<String> {
    verify_plan::<LmLibrary>(&model(), &p.deployment)
        .err()
        .map(|e| format!("{e:?}"))
}

/// Plan `q`'s writer, opened as a session opens it.
fn writer(
    d: &DeploymentData,
    q: usize,
) -> (InvocationPlaces, Result<PlanBlockWriter, WriterFault>) {
    let places = open_places(d, q, &mut 0).expect("places");
    let fs = formats::<(), Codecs>(d).expect("every codec row has a format");
    let facts = open_plan(
        &d.plans[q].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    let w = open_block_writer(d, q, &places, &facts);
    (places, w)
}

/// Each serving plan: its number, the steps of its class, and the word's place in its inbox as the
/// builder put it.
fn served(p: &ReadPlans) -> Vec<(usize, u64, (u64, usize))> {
    let class = |(q, o): (usize, &coral_test_plans::read::ReadPlan)| match o.role {
        PlanRole::Serving(b) => {
            let home = Home::Shared(ROLE.into());
            let word: Vec<_> = o
                .staged
                .iter()
                .filter(|x| x.1 == home)
                .map(|x| (x.2 .0, x.3 as usize))
                .collect();
            assert_eq!(word.len(), 1, "plan {q}: one word for all its layers");
            Some((q, b.tokens, word[0]))
        }
        _ => None,
    };
    p.plans.iter().enumerate().filter_map(class).collect()
}

/// Every plan is accepted by the plan verifier, and its writer fills the word where the builder put
/// it with the lanes of its own class.
#[test]
fn each_plans_writer_fills_the_word_with_its_own_number() {
    let p = plans::<ALL>(&CLASSES);
    assert_eq!(refusal(&p), None);
    let served = served(&p);
    assert_eq!(served.len(), CLASSES.len());
    for (q, steps, (inbox, at)) in served {
        let (places, w) = writer(&p.deployment, q);
        let w = w.unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        let from = places
            .parts
            .iter()
            .find(|x| x.buffer.0 == inbox)
            .expect("its inbox")
            .start;
        let got: Vec<_> = w.consts_plan.iter().map(|c| (c.at, c.value)).collect();
        assert_eq!(got, [(from + at, lanes(steps) as i64)], "plan {q}");
    }
}

/// The clients hear the published tokens, side by side and with prompts in pieces and token by
/// token, and every launch of the kernel read a number that has room for all its products.
#[test]
fn a_session_serves_with_the_word_that_the_engine_fills() {
    let cases = cases(1);
    with_plans(model(), plans::<ALL>(&CLASSES), 1, &as_is, |mut live| {
        asked();
        assert_eq!(side_by_side(&mut live, &cases, 8), right(&cases));
        assert_eq!(side_by_side(&mut live, &cases[..1], 1), right(&cases[..1]));
        let seen = asked();
        let numbers: Vec<u64> = CLASSES.iter().map(|c| lanes(c.tokens)).collect();
        let mut read: Vec<u64> = vec![];
        for (products, word) in seen {
            let word = u64::try_from(word).expect("a count");
            assert!(
                numbers.contains(&word) && LANES * products <= word,
                "{products} products, the word {word}"
            );
            read.push(word);
        }
        read.sort_unstable();
        read.dedup();
        assert!(
            read.len() > 1,
            "records of two classes, each with its own number: {read:?}"
        );
        live.close();
    });
}

/// **Control: too small a number.** The contract asks for one lane, so the engine writes 1: the
/// plan passes, for the contract is trusted in what it asks, and the kernel makes the first product
/// of a step alone. The client hears other tokens.
#[test]
fn a_contract_that_asks_for_too_little_is_heard() {
    let case = &cases(1)[..1];
    with_plans(model(), plans::<ONE_LANE>(&TWO), 1, &as_is, |mut live| {
        asked();
        let mut alone = [live.admit(&case[0].prompt, case[0].tokens.len() as u32)];
        let ran = live.whole(&mut alone, 1);
        let seen = asked();
        assert!(
            !seen.is_empty() && seen.iter().all(|x| x.1 == 1 && x.0 > 1),
            "{seen:?}"
        );
        assert!(
            ran.is_err() || alone[0].heard() != right(case)[0],
            "no word noticed it"
        );
        if ran.is_ok() {
            live.close();
        }
    });
}

/// **Control: a word that nobody writes.** The kernel reads it and its contract says nothing of it.
/// The plan verifier has nothing against that; the writer of each plan is refused at that word.
#[test]
fn a_word_that_the_contract_does_not_bound_is_refused_at_startup() {
    let p = plans::<NOTHING>(&CLASSES);
    assert_eq!(refusal(&p), None);
    for (q, _, (inbox, at)) in served(&p) {
        let got = writer(&p.deployment, q).1.err();
        assert_eq!(
            got,
            Some(WriterFault::Unwritten {
                buffer: coral_plan_ir::ids::BufferIx(inbox),
                at
            }),
            "plan {q}"
        );
    }
}
