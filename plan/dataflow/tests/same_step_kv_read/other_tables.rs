//! A read that names its place by another GPU's table: the attention of `windowed` names member `j`
//! of row `t` as position `zero[t] + j`, with a copy of its own table `low` in `zero`, and says by
//! two guards that the two words are equal. It is checked in its own words, as the read of
//! `windowed` is. Around it stand reads that each lie in one thing.
use super::*;
use coral_plan_dataflow::values_src::CAUSE_OWN_WORDS;

/// The other GPU's table of first positions.
const ZERO: u64 = 8;
/// The words of either table that the copy moves, and as many as there are rows.
const COPIED: i64 = 16;
const ROWS: i64 = 8;

/// `zero[pt[d]]`.
fn zero_at(d: u64) -> WordData {
    word(ZERO, 0, d, WordKindData::I32)
}

/// The guard `a - b >= 0`.
fn gap(a: WordData, b: WordData) -> AffineData {
    aff(lin(0, vec![]), vec![(1, a), (-1, b)])
}

/// The unit that writes the other table, and says that its first `said` words are those of the own
/// one.
fn copied(said: Option<i64>) -> ContractData {
    let cell = || CellData {
        buffer: BufferIx(ZERO),
        offset: aff(lin(0, vec![(4, D(0))]), vec![]),
        width: 4,
    };
    let written = ViewData {
        rank: 1,
        bounds: vec![lin(COPIED, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let mut k = contract(vec![], vec![written], vec![]);
    if let Some(n) = said {
        let own = || word(LOW, 0, 0, WordKindData::I32);
        k.events[0].int_post = vec![
            each(lin(n, vec![]), gap(zero_at(0), own())),
            each(lin(n, vec![]), gap(own(), zero_at(0))),
        ];
    }
    k
}

/// The plan of `windowed` with the units `between` in front of the attention, which is then the
/// last one.
fn with_units(g: Geo, between: Vec<ContractData>) -> DeploymentData {
    let mut d = windowed(g);
    let p = &mut d.plans[0];
    p.frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(4 * COPIED, vec![])],
    });
    p.frame.buffers.push(BufferData {
        alloc: ZERO,
        first: 0,
        count: 1,
    });
    let last = 1 + between.len() as u64;
    for (i, k) in between.into_iter().enumerate() {
        p.units
            .insert(1 + i, unit(d.contracts.len() as u64, vec![], vec![]));
        d.contracts.push(k);
    }
    let ProofHint::Pieces { unit, .. } = &mut p.hints[0];
    *unit = Some(UnitIx(last));
    let read = &mut d.contracts[1].inputs[0].view;
    read.guards.push(gap(low_at(), zero_at(0)));
    read.guards.push(gap(zero_at(0), low_at()));
    p.units[last as usize].binding.inputs[0].index.words = vec![(1, zero_at(0))];
    d
}

/// The refusal of the attention's read, by `why`, where `between` units stand in front of it.
fn refused_behind(between: usize, why: &'static str) -> Result<(), Refusal> {
    let numbers = if why == CAUSE_LINK_UNSHOWN {
        vec![1]
    } else {
        vec![]
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: why,
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(1 + between as u64)),
            contract: None,
            buffer: None,
            port: Some(0),
            node: None,
        },
        values: numbers,
    })
}

/// It gets as far as the same read under its own name
/// (`a_read_behind_a_window_reaches_the_link_check`).
#[test]
fn a_read_by_another_table_reaches_the_link_check() {
    for g in BOTH {
        for said in [COPIED, ROWS] {
            let d = with_units(g, vec![copied(Some(said))]);
            assert_eq!(
                check(&d),
                refused_behind(1, CAUSE_LINK_UNSHOWN),
                "{said} words"
            );
        }
    }
}

/// Planted: the two tables are not known to be one where the attention starts.
#[test]
fn a_read_by_a_table_that_may_be_another_is_refused() {
    let faults = [
        ("nobody copied it", vec![]),
        ("the copy says nothing", vec![copied(None)]),
        (
            "the copy says one word too few",
            vec![copied(Some(ROWS - 1))],
        ),
        (
            "it was written again",
            vec![copied(Some(COPIED)), copied(None)],
        ),
    ];
    for (what, units) in faults {
        let between = units.len();
        assert_eq!(
            check(&with_units(TINY, units)),
            refused_behind(between, CAUSE_OWN_WORDS),
            "{what}"
        );
    }
}

/// Planted: the read itself does not say that the words are equal, or loads a word of a third table
/// for it.
#[test]
fn a_read_that_does_not_say_the_words_are_equal_is_refused() {
    type Edit = fn(&mut ViewData);
    let faults: [(&str, Edit, &str); 4] = [
        ("only at least", |v| drop(v.guards.pop()), CAUSE_OWN_WORDS),
        (
            "at least one more",
            |v| v.guards.last_mut().expect("a guard").linear.constant = 1,
            CAUSE_OWN_WORDS,
        ),
        (
            "a guard of a third table",
            |v| v.guards.push(gap(zero_at(0), listed_at(3))),
            CAUSE_OWN_WORDS,
        ),
        // Without the guard that puts the own word first nothing says which word is the own one.
        (
            "only at most",
            |v| drop(v.guards.remove(v.guards.len() - 2)),
            CAUSE_WINDOW_READ_FORM,
        ),
    ];
    for (what, edit, why) in faults {
        let mut d = with_units(TINY, vec![copied(Some(COPIED))]);
        edit(&mut d.contracts[1].inputs[0].view);
        assert_eq!(check(&d), refused_behind(1, why), "{what}");
    }
}

/// Planted: the words are equal, and the read is another one than its own words say.
#[test]
fn a_read_by_another_table_is_still_checked_as_a_read() {
    let mut d = with_units(TINY, vec![copied(Some(COPIED))]);
    d.plans[0].units[2].binding.inputs[0].index.linear.constant = 1;
    assert_eq!(
        check(&d),
        refused_behind(1, CAUSE_WINDOW_READ_FORM),
        "a place further on"
    );
    let mut d = with_units(TINY, vec![copied(Some(COPIED))]);
    d.contracts[1].inputs[0].view.guards.remove(5);
    assert_eq!(
        check(&d),
        refused_behind(1, CAUSE_WINDOW_READ_FORM),
        "a page that is not listed"
    );
}

/// The facts of the attention in its second event, as a unit on several GPUs has those of the
/// second GPU.
fn said_by_the_second_event(mut d: DeploymentData) -> DeploymentData {
    let second = d.contracts[1].events[0].clone();
    d.contracts[1].events[0].int_pre.clear();
    d.contracts[1].events.push(second);
    let units = &mut d.plans[0].units;
    let attention = units.len() - 1;
    units[attention]
        .int_srcs
        .insert(0, EventFactSourcesData { srcs: vec![] });
    d
}

#[test]
fn a_read_whose_facts_a_later_event_states_reaches_the_link_check() {
    let own = said_by_the_second_event(windowed(TINY));
    assert_eq!(check(&own), refused_behind(0, CAUSE_LINK_UNSHOWN));
    let other = said_by_the_second_event(with_units(TINY, vec![copied(Some(COPIED))]));
    assert_eq!(check(&other), refused_behind(1, CAUSE_LINK_UNSHOWN));
}

/// Planted: nothing says where the second event's facts come from.
#[test]
fn facts_of_a_later_event_without_sources_are_refused() {
    let mut d = said_by_the_second_event(windowed(TINY));
    d.plans[0].units[1].int_srcs.pop();
    assert_eq!(check(&d), refused_behind(0, CAUSE_WINDOW_READ_FORM));
}
