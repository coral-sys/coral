//! The walks that take seconds: the settings of some ten thousand states with every rule in its
//! place, and each rule taken away. The large ones are the program's, `host-model`.
#![allow(clippy::panic, reason = "a test: it fails loudly")]
use coral_host_model::moves::ModelMet;
use coral_host_model::settings::{all, for_plant};
use coral_host_model::walk::walk;
use coral_host_model::{ModelPlant, Setting};

/// The rules that nothing of this model misses. A page or a unit that is free at once is written by
/// a later record alone, and the GPU runs one after the other: so a record that still reads it
/// finds what was there. They are needed where two streams run side by side, or where the host
/// writes the GPU's memory past its stream.
const NOT_MISSED: [ModelPlant; 2] = [ModelPlant::PageFreeEarly, ModelPlant::UnitFreeEarly];

/// **With every rule in its place each client hears its own tokens, nothing wrong is found, and
/// every run comes to its end**, in the settings with one record on its way. Those with two, and
/// with tokens fed on the GPU, take minutes: the program `host-model` walks them. Together the
/// settings here meet all that a walk can meet but the two things that need two records.
#[test]
fn every_order_of_the_small_settings_is_right() {
    let small = [
        "pages, words from the host",
        "pages, drafts",
        "states, one record",
        "states, drafts",
    ];
    let mut met = 0;
    for s in all().iter().filter(|s| small.contains(&s.name)) {
        let f = walk(s, 1_000_000);
        assert!(!f.cut, "{}: cut at {} states", s.name, f.states);
        assert_eq!(f.wrong, None, "{}", s.name);
        met |= f.met;
    }
    let missed: Vec<ModelMet> = ModelMet::ALL
        .into_iter()
        .filter(|m| met >> *m as u32 & 1 == 0)
        .collect();
    // One record at a time: these two need two.
    assert_eq!(
        missed,
        [ModelMet::FedOnTheGpu, ModelMet::OneRequestSlotInTwoRecords]
    );
}

/// **Each rule that is taken away is heard**, by the tokens and by what can be found, without a
/// look at the owners.
#[test]
fn a_rule_that_is_taken_away_is_heard() {
    for plant in ModelPlant::ALL
        .into_iter()
        .filter(|p| !NOT_MISSED.contains(p))
    {
        let f = walk(
            &Setting {
                by_value_alone: true,
                ..for_plant(plant)
            },
            1_000_000,
        );
        assert!(
            f.wrong.is_some(),
            "{plant:?}: nobody heard it in {} states",
            f.states
        );
    }
}
