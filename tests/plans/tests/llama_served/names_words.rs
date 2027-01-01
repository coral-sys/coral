//! Where the words that a plan's names read lie (`coral_runtime_execution::session::names::words`):
//! over every plan there is, then one change at a time to a real plan, each refused at the changed
//! unit by the clause's own name.
use super::names_kind::{blocks, llama_8b_deployment};
use coral_runtime_execution::session::names::words::{check_words, WordsFault, WordsRefused};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_plan_ir::data::{
    AffineData, BindingData, ContractData, DeploymentData, LinearData, VarData, WordData,
};
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::closed_block_reads::{check_closed_blocks, CAUSE_CLOSED_NO_STORE};
use coral_plan_units::before_record::find_member_block;
use coral_test_plans::tiny::{embed, paged::build_paged};

fn places(d: &DeploymentData, q: usize) -> InvocationPlaces {
    open_places(d, q, &mut 0).expect("places")
}

/// The pinned ports and the picked units of `d`, whose plans all pass.
fn all_read(d: &DeploymentData) -> (usize, usize) {
    let (mut pinned, mut picked) = (0, 0);
    for q in 0..d.plans.len() {
        assert_eq!(
            check_words(d, q, &places(d, q), &mut CopyChains::of_plan(d, q)),
            Ok(()),
            "plan {q}"
        );
        for u in &d.plans[q].units {
            pinned += u.binding.inputs.iter().filter(|t| t.pin.is_some()).count();
            picked += usize::from(!u.binding.item_index.words.is_empty());
        }
    }
    (pinned, picked)
}

#[test]
fn every_plan_reads_the_blocks_words() {
    assert_eq!(
        all_read(&llama_8b_deployment(false).expect("one GPU")),
        (1984, 138)
    );
    assert_eq!(
        all_read(&llama_8b_deployment(true).expect("two GPUs")),
        (4224, 225)
    );
    assert_eq!(all_read(&build_paged().expect("plans").deployment), (12, 6));
    assert_eq!(all_read(&embed::deployment().expect("plans").data), (0, 0));
    assert_eq!(all_read(&blocks().expect("plans")), (0, 0));
}

/// The first unit of the tiny plan 0 for which `f` holds, changed by `change`, is refused there for
/// `why`. Before, the plan passes.
fn refused(
    why: WordsFault,
    f: impl Fn(&BindingData) -> bool,
    change: impl Fn(&mut ContractData, &mut BindingData),
) {
    let mut d = build_paged().expect("plans").deployment;
    let po = places(&d, 0);
    assert_eq!(
        check_words(&d, 0, &po, &mut CopyChains::of_plan(&d, 0)),
        Ok(())
    );
    let unit = d.plans[0]
        .units
        .iter()
        .position(|x| f(&x.binding))
        .expect("such a unit");
    let x = &mut d.plans[0].units[unit];
    change(&mut d.contracts[x.contract.0 as usize], &mut x.binding);
    assert_eq!(
        check_words(&d, 0, &po, &mut CopyChains::of_plan(&d, 0)),
        Err(WordsRefused { unit, why })
    );
}

fn pinned(b: &BindingData) -> bool {
    b.inputs.iter().any(|t| t.pin.is_some())
}

fn picked(b: &BindingData) -> bool {
    !b.item_index.words.is_empty()
}

fn port(b: &BindingData) -> usize {
    b.inputs
        .iter()
        .position(|t| t.pin.is_some())
        .expect("a pinned port")
}

#[test]
fn another_table_or_form_is_refused() {
    // The pick table one word on, and the items by a constant row.
    refused(WordsFault::Picks, picked, |_, b| {
        b.item_index.words[0].1.index.constant += 1
    });
    refused(WordsFault::Picks, picked, |_, b| b.item_index.words.clear());
    // The binding's pin is not the contract's: its second guard starts a row later.
    refused(WordsFault::Ports, pinned, |_, b| {
        let p = port(b);
        b.inputs[p].pin.as_mut().expect("a pin").guards[1].words[0]
            .1
            .index
            .constant += 1;
    });
    // One member too many, and in both places a guard that lets the row before pass too.
    refused(WordsFault::Form, pinned, |k, b| {
        k.inputs[port(b)].members.linear.constant += 1
    });
    refused(WordsFault::Form, pinned, |k, b| {
        let p = port(b);
        k.inputs[p].pin.as_mut().expect("a pin").guards[1]
            .linear
            .constant += 1;
        b.inputs[p].pin.as_mut().expect("a pin").guards[1]
            .linear
            .constant += 1;
    });
    // The pin ranges over a count that is not the batch's rows.
    refused(WordsFault::Form, pinned, |k, b| {
        let p = port(b);
        k.inputs[p].pin.as_mut().expect("a pin").count.constant += 1;
        b.inputs[p].pin.as_mut().expect("a pin").count.constant += 1;
    });
}

/// What a port with its request's positions from before the record is: how many positions a member
/// stands for, and whether its count is a word of the host and not the sum itself.
const OLD_ROWS: [(i64, bool); 3] = [(1, false), (1, true), (4, true)];

/// Makes such a port of the unit's pinned one, over the tables that it reads already. Its third
/// guard ends its members by `lens[r] - starts[r + 1] + starts[r]`, as `change` leaves these words,
/// and where the count is that sum it has the same words.
fn rows_before_the_record(
    k: &mut ContractData,
    b: &BindingData,
    (block, by_word): (i64, bool),
    change: impl Fn(&mut Vec<(i64, WordData)>),
) {
    let port = &mut k.inputs[port(b)];
    let pin = port.pin.as_ref().expect("a pin");
    let own_start = pin.guards[0].words[0].1.clone();
    let mut words = port.members.words.clone();
    assert_eq!(words.iter().map(|w| w.0).collect::<Vec<_>>(), [1, -1]);
    words.push((1, own_start.clone()));
    change(&mut words);
    let sum = |constant, terms, words| AffineData {
        linear: LinearData {
            constant,
            terms,
            stride_terms: vec![],
        },
        words,
    };
    let end = sum(-block, vec![(-block, VarData::Dim(1))], words.clone());
    let guards = &mut port.view.guards;
    while guards.len() < 2 {
        guards.push(end.clone());
    }
    guards.truncate(2);
    guards.push(end);
    let counted = if by_word { vec![(1, own_start)] } else { words };
    port.members = sum(0, vec![], counted);
}

/// **A port with the positions from before the record ends them by the session's own tables.** It
/// is told by its third guard (`before_record::find_member_block`), whether a member is a position
/// or a block and whether the sum or a word of the host counts them, and with another table, entry
/// or sign in that guard the plan is refused by the name of that question (`check_cut_over`,
/// `WordsFault::OldRows`).
#[test]
fn the_positions_before_the_record_are_ended_by_the_same_tables() {
    type Change = fn(&mut Vec<(i64, WordData)>);
    let wrong: [(&str, Change); 6] = [
        ("the length out of the table of starts", |w| {
            w[0].1 = w[2].1.clone()
        }),
        ("the start out of the table of lengths", |w| {
            w[2].1 = w[0].1.clone()
        }),
        ("the length out of another buffer", |w| w[0].1.buffer.0 += 1),
        ("the next request's length", |w| w[0].1.index.constant += 1),
        ("the next request's start", |w| w[2].1.index.constant += 1),
        ("the start taken away", |w| w[2].0 = -1),
    ];
    for form in OLD_ROWS {
        let mut d = build_paged().expect("plans").deployment;
        let po = places(&d, 0);
        let mut units = d.plans[0].units.iter();
        let x = units.find(|x| pinned(&x.binding)).expect("such a unit");
        let k = &mut d.contracts[x.contract.0 as usize];
        rows_before_the_record(k, &x.binding, form, |_| {});
        let p = &k.inputs[port(&x.binding)];
        assert_eq!(
            find_member_block(&p.view, &p.members),
            Some(form.0 as u64),
            "{form:?}: the port has the positions from before the record"
        );
        assert_eq!(
            check_words(&d, 0, &po, &mut CopyChains::of_plan(&d, 0)),
            Ok(()),
            "{form:?}"
        );
        for (name, change) in wrong {
            println!("{form:?}: {name}");
            refused(WordsFault::OldRows, pinned, |k, b| {
                rows_before_the_record(k, b, form, change);
                let p = &k.inputs[port(b)];
                assert_eq!(
                    find_member_block(&p.view, &p.members),
                    Some(form.0 as u64),
                    "{form:?}: {name}"
                );
            });
        }
    }
}

/// A port is such a one by all of its form: one member more than the sum, or one more for each
/// token, and it is of no kind at all.
#[test]
fn a_count_beside_the_sum_is_refused() {
    refused(WordsFault::Form, pinned, |k, b| {
        rows_before_the_record(k, b, OLD_ROWS[0], |_| {});
        k.inputs[port(b)].members.linear.constant = 1;
    });
    refused(WordsFault::Form, pinned, |k, b| {
        let own = k.inputs[port(b)].members.linear.terms.clone();
        rows_before_the_record(k, b, OLD_ROWS[0], |_| {});
        k.inputs[port(b)].members.linear.terms = own;
    });
}

/// Items that are batch tokens from the second on, beside pins that ask by the first: only a unit
/// that says it has the tokens of one GPU may have them, and this one does not.
#[test]
fn items_from_a_later_token_are_refused() {
    let tokens = |b: &BindingData| pinned(b) && b.item_index.words.is_empty();
    refused(WordsFault::Tokens, tokens, |_, b| {
        b.item_index.linear.constant += 1
    });
}

/// A port named by the ends of blocks reads a cell that no entry fact of this plan keeps so: the
/// plan verifier refuses it by that name, whatever its count is. Where it has no pin verified
/// startup does, by its form.
#[test]
fn a_read_of_closed_blocks_without_its_store_is_refused() {
    let by_ends = |b: &mut BindingData, block: i64| {
        let p = port(b);
        assert!(
            b.inputs[p].index.linear.constant == 0 && b.inputs[p].index.linear.terms.len() == 1,
            "the paged read's name"
        );
        b.inputs[p].index.linear.constant = block - 1;
        b.inputs[p].index.linear.terms[0].0 = block;
    };
    for block in [2, 4, 128] {
        for more in [0, 1] {
            let mut d = build_paged().expect("plans").deployment;
            assert!(
                check_closed_blocks(&d, &[], &mut 0).is_ok(),
                "the plans have no such read"
            );
            let unit = d.plans[0]
                .units
                .iter()
                .position(|x| pinned(&x.binding))
                .expect("such a unit");
            let x = &mut d.plans[0].units[unit];
            let p = port(&x.binding);
            d.contracts[x.contract.0 as usize].inputs[p]
                .members
                .linear
                .constant += more;
            by_ends(&mut x.binding, block);
            let Err(Refusal::Failed { cause, site, .. }) = check_closed_blocks(&d, &[], &mut 0)
            else {
                panic!("a read of blocks of {block} that nothing keeps")
            };
            assert_eq!(
                (cause, site.unit, site.port),
                (
                    CAUSE_CLOSED_NO_STORE,
                    Some(UnitIx(unit as u64)),
                    Some(p as u64)
                )
            );
        }
        refused(WordsFault::Form, pinned, |_, b| {
            by_ends(b, block);
            let p = port(b);
            b.inputs[p].pin = None;
        });
    }
}

/// The unit moved before the upload that fills its device's block: the words are not there yet.
#[test]
fn a_unit_before_its_upload_is_refused() {
    let mut d = build_paged().expect("plans").deployment;
    let po = places(&d, 0);
    let unit = d.plans[0]
        .units
        .iter()
        .position(|x| pinned(&x.binding))
        .expect("a pinned port");
    let moved = d.plans[0].units.remove(unit);
    d.plans[0].units.insert(0, moved);
    assert_eq!(
        check_words(&d, 0, &po, &mut CopyChains::of_plan(&d, 0)),
        Err(WordsRefused {
            unit: 0,
            why: WordsFault::BeforeUpload
        })
    );
}

/// A plan whose places name no row tables.
#[test]
fn a_pin_without_row_tables_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let po = InvocationPlaces {
        cells: Vec::new(),
        ..places(&d, 0)
    };
    let unit = d.plans[0]
        .units
        .iter()
        .position(|x| pinned(&x.binding))
        .expect("a pinned port");
    assert_eq!(
        check_words(&d, 0, &po, &mut CopyChains::of_plan(&d, 0)),
        Err(WordsRefused {
            unit,
            why: WordsFault::NoTables
        })
    );
}
