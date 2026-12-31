//! **A plan whose facts tie the position to its store opens with no fact left to evaluate**, on
//! every serving plan of Llama 3.1 8B on one MI210 and on the tiny model: the upload of the rows is
//! made to state, as a kernel's contract may ask it, that a row's position is its place by the
//! store's lengths and starts (`written::place_laws`).
//!
//! Controls: a tie that is one position off, or a page of 128 off, and the same tie of the leaf of
//! settings, which the rule calls no place, are facts that no law gives, and each refuses its plan
//! at that fact, since a served plan would have to evaluate it at each step.
use crate::plans;
use crate::records::{PLACE, SETTINGS};
use crate::written::{opened, placed_by, serving, Codecs};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_uploads::{open_uploads, BlockUpload};
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_runtime_table_checks::staged_facts::written::block::BlockProofFault;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::{
    kind_width, AffineData, AssertData, DeploymentData, LinearData, VarData, WordData,
};
use coral_plan_ir::ids::ParamIx;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::build_paged;
use coral_spec::model::value::WordKindData;

fn linear(constant: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: dims.iter().map(|&(k, d)| (k, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

/// In the order in which `entry_row`, the contract of a DeepSeek-V4 entry, writes them: the two
/// halves of the tie of leaf `node` to the first store, `off` more, as upload `u` leaves the block
/// that `w` writes. `counts`: the parameters that count the steps and the batched requests.
fn tie(
    w: &PlanBlockWriter,
    u: &BlockUpload,
    node: u64,
    off: i64,
    counts: (u64, u64),
) -> Option<[AssertData; 2]> {
    let (leaf, store) = (
        w.leaves_plan.iter().find(|l| l.node.base.0 == node)?,
        w.cells_plans.first()?,
    );
    let whole = |from: usize| u.part.start <= from && from < u.part.end;
    if ![leaf.span_start, store.starts_at, store.lens_at]
        .into_iter()
        .all(whole)
    {
        return None;
    }
    let word = |from: usize, kind: WordKindData, step: i64, d: u64, on: i64| {
        let at = (from - u.part.start) as i64 / kind_width(&kind) as i64;
        WordData {
            buffer: u.dev,
            index: linear(at + on, &[(step, d)]),
            kind,
        }
    };
    let (start, end) = (
        word(store.starts_at, store.kind, 1, 1, 0),
        word(store.starts_at, store.kind, 1, 1, 1),
    );
    let len = word(store.lens_at, store.kind, 1, 1, 0);
    let pos = word(
        leaf.span_start,
        leaf.kind,
        (leaf.row_stride / leaf.elem_stride) as i64,
        0,
        0,
    );
    let says = |c: i64, step: i64, words| AffineData {
        linear: linear(c, &[(step, 0)]),
        words,
    };
    let half = |up: i64| AssertData::AllHold {
        rank: 2,
        bounds: [counts.0, counts.1]
            .map(|p| LinearData {
                constant: 0,
                terms: vec![(1, VarData::Param(ParamIx(p)))],
                stride_terms: vec![],
            })
            .to_vec(),
        guards: vec![
            says(0, 1, vec![(-1, start.clone())]),
            says(-1, -1, vec![(1, end.clone())]),
        ],
        conclusion: says(
            up * off,
            up,
            if up > 0 {
                vec![(1, len.clone()), (-1, end.clone()), (-1, pos.clone())]
            } else {
                vec![(1, pos.clone()), (-1, len.clone()), (1, end.clone())]
            },
        ),
    };
    Some([half(1), half(-1)])
}

/// Plan `q` of `d`, its upload of the rows stating the tie of `node`, `off` more: whether it opens,
/// or the fault, with the first place of the two new facts.
fn asked(
    d: &DeploymentData,
    q: usize,
    node: u64,
    off: i64,
) -> Result<(Result<usize, BlockProofFault>, usize), String> {
    let (places, params, writer, _) = placed_by::<LmLibrary, Codecs>(d, q)?;
    let list = open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
        .map_err(|e| format!("{e:?}"))?;
    let counts = (params.names.steps, params.names.batched_requests);
    let found = list
        .iter()
        .find_map(|u| tie(&writer, u, node, off, counts).map(|t| (u.contract, t)));
    let (contract, facts) = found.ok_or("no upload brings the leaf and the tables")?;
    let mut d = d.clone();
    let said = &mut d.contracts[contract].events[0].int_post;
    let first = said.len();
    said.extend(facts);
    Ok((opened(&d, q)?.1.map(|w| w.asks.places.len()), first))
}

fn every_plan_ties(p: &ReadPlans) -> Result<(), String> {
    let all = serving(p);
    assert!(!all.is_empty());
    for q in all {
        let tied = opened(&p.deployment, q)?
            .1
            .map_err(|e| format!("plan {q}: {e:?}"))?
            .asks
            .tied;
        let [place] = tied.as_slice() else {
            return Err(format!("plan {q}: the rule names {} leaves", tied.len()));
        };
        match asked(&p.deployment, q, place.0, 0)?.0 {
            Ok(ties) => assert_eq!(ties, 1, "plan {q}: one leaf by one store"),
            Err(e) => return Err(format!("plan {q}: {e:?}")),
        }
    }
    Ok(())
}

#[test]
fn every_plan_on_one_gpu_may_tie_its_positions() -> Result<(), String> {
    every_plan_ties(plans(1)?)
}

#[test]
fn every_plan_of_the_tiny_model_may_tie_its_positions() -> Result<(), String> {
    every_plan_ties(&build_paged()?)
}

/// A plan that states no tie asks for none.
#[test]
fn a_plan_without_the_fact_ties_nothing() -> Result<(), String> {
    let p = plans(1)?;
    let w = opened(&p.deployment, serving(p)[0])?
        .1
        .map_err(|e| format!("{e:?}"))?;
    assert!(
        w.asks.places.is_empty() && !w.asks.tied.is_empty(),
        "the rule names the leaf, and no fact asks for it"
    );
    Ok(())
}

/// The tie of `node`, `off` more, is refused at one of its two halves, the `half`-th.
fn refused(node: u64, off: i64, half: usize) -> Result<(), String> {
    let p = plans(1)?;
    match asked(&p.deployment, serving(p)[0], node, off)? {
        (Err(BlockProofFault::Upload(e)), first) => {
            assert_eq!(
                (e.fact, e.cause),
                (first + half, FactCause::NotProved),
                "{off} off"
            );
            Ok(())
        }
        (Err(e), _) => Err(format!("{e:?}")),
        (Ok(_), _) => Err(format!(
            "a tie of leaf {node}, {off} off, was taken for a law"
        )),
    }
}

#[test]
fn a_tie_that_is_one_off_or_a_page_off_is_no_law() -> Result<(), String> {
    for off in [1, 128] {
        refused(PLACE, off, 1)?;
        refused(PLACE, -off, 0)?;
    }
    Ok(())
}

#[test]
fn settings_are_no_place() -> Result<(), String> {
    refused(SETTINGS, 0, 0)
}
