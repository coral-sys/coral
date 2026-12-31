//! **Every word that a contract holds at 0 is held from below too** (`support/zero_words.rs`):
//! over every contract that launches a kernel, of the small models' plans
//! (`tests/llama/zero_words.rs`: of Llama 3.1 8B's). Planted: a contract whose words after the live
//! rows are held as `word <= 0` alone, as the convolution's would be without its lower bound.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "support/zero_words.rs"]
mod floors;

use coral_plan_ir::data::{
    AffineData, AllocData, AssertData, BufferData, CellData, DeploymentData, LinearData, VarData,
    ViewData, WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::qwen36::TinyPart;
use coral_test_plans::tiny::paged::{build_paged, state_ranges};
use floors::in_plans;
use coral_test_plans::{block, deepseek, gemma3, qwen36, tiny};
use coral_spec::model::value::WordKindData;

/// The device that the small plans' kernels run on.
const DEVICE: u64 = 1;

fn paged() -> Result<DeploymentData, String> {
    let mut d = build_paged()?.deployment;
    state_ranges(&mut d);
    Ok(d)
}

#[test]
fn every_word_held_at_zero_has_a_lower_bound() -> Result<(), String> {
    let mut tiny_one = tiny::embed::deployment()?.data;
    state_ranges(&mut tiny_one);
    let blocks = block::plans(block::smallest())?;
    let (small, blocks) = (paged()?, &blocks.data);
    let gemma = gemma3::build_paged()?;
    let deep = deepseek::plans(1, &deepseek::CLASSES)?;
    let qwen = |part| qwen36::build_plans(&qwen36::model(part)?, &qwen36::classes(8));
    let (two_layers, whole) = (qwen(TinyPart::TwoLayersNoExperts)?, qwen(TinyPart::Whole)?);
    let all = [
        ("the small Gemma 3", &gemma.deployment),
        ("the small DeepSeek-V2-Lite", &deep.deployment),
        ("two layers of the small Qwen3.6", &two_layers.deployment),
        ("the small Qwen3.6", &whole.deployment),
        ("the small model with an embedding alone", &tiny_one),
        ("the small model with pages", &small),
        ("the block diffusion model", blocks),
    ];
    for (name, d) in all {
        let (asked, open) = in_plans(d).map_err(|e| format!("{name}: {e}"))?;
        println!("{name}: {asked} contracts");
        assert!(asked > 0, "{name}: no contract was asked");
        assert_eq!(open, Vec::<String>::new(), "{name}");
    }
    Ok(())
}

fn row(first: i64, k: i64) -> LinearData {
    LinearData {
        constant: first,
        terms: vec![(k, VarData::Dim(0))],
        stride_terms: vec![],
    }
}

fn plain(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// `top + sign * word >= 0` for the two words after the first two of buffer `b`.
fn after(b: BufferIx, top: i64, sign: i64) -> AssertData {
    let w = WordData {
        buffer: b,
        index: row(2, 1),
        kind: WordKindData::I32,
    };
    let conclusion = AffineData {
        linear: plain(top),
        words: vec![(sign, w)],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![plain(2)],
        guards: vec![],
        conclusion,
    }
}

#[test]
fn a_zero_without_its_lower_bound_is_named() -> Result<(), String> {
    // The first kernel of the paged plans also reads a table of 4 words in a buffer of its own,
    // with `facts` on the last two.
    let with = |facts: &dyn Fn(BufferIx) -> Vec<AssertData>| {
        let mut d = paged()?;
        d.plans.truncate(1);
        let (plan, contracts) = (&mut d.plans[0], &d.contracts);
        let kernel = |c: usize| {
            contracts[c].events[0]
                .launches
                .iter()
                .any(|l| l.peer.is_none() && l.device == DEVICE)
        };
        let first = plan
            .units
            .iter()
            .map(|u| u.contract.0 as usize)
            .find(|c| kernel(*c))
            .ok_or("no kernel")?;
        let (alloc, b) = (
            plan.frame.allocs.len() as u64,
            BufferIx(plan.frame.buffers.len() as u64),
        );
        plan.frame.allocs.push(AllocData {
            device: DEVICE,
            tiles: vec![plain(16)],
        });
        plan.frame.buffers.push(BufferData {
            alloc,
            first: 0,
            count: 1,
        });
        let cell = CellData {
            buffer: b,
            offset: AffineData {
                linear: row(0, 4),
                words: vec![],
            },
            width: 4,
        };
        let event = &mut d.contracts[first].events[0];
        event.reads.push(ViewData {
            rank: 1,
            bounds: vec![plain(4)],
            guards: vec![],
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: plain(0),
        });
        event.int_pre.extend(facts(b));
        in_plans(&d).map(|(_, open)| open)
    };
    assert_eq!(
        with(&|b| vec![after(b, 0, -1), after(b, 0, 1)])?,
        Vec::<String>::new(),
        "both bounds"
    );
    let open = with(&|b| vec![after(b, 0, -1)])?;
    assert!(
        !open.is_empty()
            && open
                .iter()
                .all(|o| o.contains("none says that it is not below")),
        "{open:?}"
    );
    assert!(
        !with(&|b| vec![after(b, 0, -1), after(b, 1, 1)])?.is_empty(),
        "a lower bound of -1"
    );
    assert_eq!(
        with(&|b| vec![after(b, -1, -1)])?,
        Vec::<String>::new(),
        "words held below 0 are no 0"
    );
    assert_eq!(
        with(&|b| vec![after(b, 1, -1)])?,
        Vec::<String>::new(),
        "words that may be 1 are not held at 0"
    );
    Ok(())
}
