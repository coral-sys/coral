//! What a step for running requests in place asks of the units that its requests read and write is
//! a law of its writer: each request has a state, and it writes the unit that it reads. The words
//! are those of `rows_in_place` of the kernel library, and the numbers those of Qwen3.6's plans for
//! one step a request on an H100.
use super::super::record_check::InboxPart;
use super::super::record_uploads::BlockUpload;
use super::super::record_write_states::StateWritePlan;
use super::laws::is_fact;
use super::state_laws::{state_laws, StatePlan};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;

const DEV: BufferIx = BufferIx(1);
const LIVE: u64 = 2;
/// Each table's first word.
const FROM: i64 = 256;
const TO: i64 = 320;
const HAS: i64 = 384;

/// Whether one of the laws is the fact, for a plan with these `had` and `still`.
fn is_law(a: &AssertData, (had, still): (bool, bool)) -> bool {
    let at = |word: i64| 4 * word as usize;
    let w = StateWritePlan {
        store: 0,
        from_at: at(FROM),
        to_at: at(TO),
        cell_at: None,
        kind: I32,
        has_at: at(HAS),
        has_kind: I32,
        starts_at: None,
        cut_at: None,
        requests: 32,
        keeps: 1,
    };
    let k = StatePlan {
        w,
        params: 4,
        live: LIVE,
        most: 176,
        had,
        still,
    };
    let part = InboxPart {
        buffer: BufferIx(9),
        start: 0,
        end: 4 * 640,
    };
    let u = BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: BufferIx(2),
        dev: DEV,
        from: vec![],
        like: None,
    };
    state_laws(&k).iter().any(|l| is_fact(a, l, &u))
}

/// For each request that runs, `constant` plus these words of its own is at least 0. A word is
/// given by its weight and its table's first word.
fn of_live(constant: i64, words: &[(i64, i64)]) -> AssertData {
    let linear = |constant, var| LinearData {
        constant,
        terms: Vec::from_iter(var),
        stride_terms: vec![],
    };
    let word = |(k, first): &(i64, i64)| {
        (
            *k,
            WordData {
                buffer: DEV,
                index: linear(*first, Some((1, VarData::Dim(0)))),
                kind: I32,
            },
        )
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(0, Some((1, VarData::Param(ParamIx(LIVE)))))],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(constant, None),
            words: words.iter().map(word).collect(),
        },
    }
}

#[test]
fn a_step_in_place_has_its_laws_and_another_step_has_not() {
    let asked = [
        of_live(-1, &[(1, HAS)]),
        of_live(0, &[(1, TO), (-1, FROM)]),
        of_live(0, &[(1, FROM), (-1, TO)]),
    ];
    for (i, fact) in asked.iter().enumerate() {
        assert!(is_law(fact, (true, true)), "fact {i}");
        assert!(
            !is_law(fact, (false, false)),
            "fact {i}, of a plan that does not ask it"
        );
    }
    // The owner of the units does not give even a little more than that.
    let more = [
        of_live(-2, &[(1, HAS)]),
        of_live(-1, &[(1, TO), (-1, FROM)]),
        of_live(-1, &[(1, FROM), (-1, TO)]),
    ];
    for (i, fact) in more.iter().enumerate() {
        assert!(!is_law(fact, (true, true)), "fact {i}, which asks more");
    }
}
