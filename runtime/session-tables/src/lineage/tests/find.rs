//! Which numbers name a live step.
use super::*;
use crate::ids::StepSlot;
use coral_spec::serving::request::ReqId;

/// The numbers of a live step give its token back. Controls: the same numbers after the step was
/// dropped, also when another step has the slot, a generation that does not exist, and a slot that
/// no step ever had.
#[test]
fn numbers_that_name_no_live_step_are_refused() {
    let mut s = Lineage::open(rounds_schema(true), 1);
    let root = |s: &mut Lineage, q: u64| {
        s.register(
            ReqId(q),
            vec![7, 0, 0, 0],
            Ghost::assume_new(),
            Ghost::assume_new(),
            Ghost::assume_new(),
        )
        .ok()
        .unwrap()
    };
    let r = root(&mut s, 0);
    let (slot, generation) = r.parts();
    let again = s.step_at(slot, generation).ok().unwrap();
    assert!(again.parts() == (slot, generation) && s.check_live(&again).is_ok());
    assert!(matches!(
        s.step_at(slot, generation + 1),
        Err(CallRefusal::NotLive)
    ));
    assert!(matches!(
        s.step_at(StepSlot(slot.0 + 1), generation),
        Err(CallRefusal::NotLive)
    ));
    assert!(matches!(
        s.step_at(StepSlot(u64::MAX), generation),
        Err(CallRefusal::NotLive)
    ));
    assert!(s.forget_live_step(r).is_ok());
    assert!(matches!(
        s.step_at(slot, generation),
        Err(CallRefusal::NotLive)
    ));
    let next = root(&mut s, 1);
    assert!(
        next.parts() == (slot, generation + 1),
        "the slot is used again"
    );
    assert!(matches!(
        s.step_at(slot, generation),
        Err(CallRefusal::NotLive)
    ));
    assert!(s.step_at(slot, generation + 1).is_ok());
}
