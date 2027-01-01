use super::all_choices_of_entries;
use crate::pools::v4::{ENTRY_PAGES, REQUESTS};
use coral_plan_schema::contract_data::OperandWire;
use coral_plan_schema::declared::DeclaredWire;

fn made(rows: i64) -> DeclaredWire {
    let sizes = [rows, REQUESTS as i64, ENTRY_PAGES as i64];
    all_choices_of_entries::said(0, &sizes).unwrap_or_else(|e| panic!("{rows} rows: {e:?}"))
}

/// Why the search is not one choice of the eight chips' lists that every chip stores.
fn fault(d: &DeclaredWire) -> Option<String> {
    let words = |n: u64| {
        let op = &d.ops[d.contract.body[n as usize].op as usize];
        let known = op.1.iter().map(|w| w.unwrap_or(u64::MAX));
        (op.0, known.collect::<Vec<_>>())
    };
    let source = |o: &OperandWire| match o {
        OperandWire::Body(n) => Some(*n),
        _ => None,
    };
    let stored: Vec<_> = d
        .contract
        .outputs
        .iter()
        .map(|o| source(&o.source))
        .collect();
    let Some(choice) = stored.first().copied().flatten() else {
        return Some("no node is stored".into());
    };
    if stored.len() != 8 || stored.iter().any(|s| *s != Some(choice)) {
        return Some("a chip stores another choice".into());
    }
    if words(choice) != ("coral/choice-by-scores", vec![8, 512, 32, 1_280]) {
        return Some(format!("the choice is {:?}", words(choice)));
    }
    let lists = &d.contract.body[choice as usize].args;
    for (chip, joined) in lists.iter().enumerate() {
        let joined = source(joined)?;
        if words(joined) != ("coral/concat", vec![1, 1_280, 1]) {
            return Some(format!("list {chip} is {:?}", words(joined)));
        }
        let [list, count] = &d.contract.body[joined as usize].args[..] else {
            return Some(format!("list {chip} is not its scores and their count"));
        };
        let (list, count) = (source(list)?, source(count)?);
        let want = vec![64, 128, 4, 128, 32, 8, chip as u64, 1_280];
        if words(list) != ("coral/block-scores", want) {
            return Some(format!("scores {chip} are {:?}", words(list)));
        }
        // How many entries the part has is no number of the list, which may be rounded: it is a
        // node over the scales that the scores read.
        let of = &d.contract.body[count as usize];
        if words(count) != ("coral/entries-of-part", vec![32, 8, chip as u64, 1_280]) {
            return Some(format!("count {chip} is {:?}", words(count)));
        }
        if of.args != d.contract.body[list as usize].args[3..] {
            return Some(format!("count {chip} reads other entries than its scores"));
        }
        if d.contract.body[list as usize].len.linear.constant != 1_280 {
            return Some(format!("scores {chip} are not one for each place"));
        }
        // The codes and the scales are the chip's own.
        for (at, name) in [(2, "index"), (3, "index_scales")] {
            let OperandWire::Input(p) = &d.contract.body[list as usize].args[at] else {
                return Some(format!("list {chip}: operand {at} is no array"));
            };
            let cell = &d.contract.inputs[*p as usize].view.cells[0];
            let has = d.buffers[cell.buffer.0 as usize].name;
            if has != format!("{name}{chip}") {
                return Some(format!("list {chip} reads {has}"));
            }
        }
    }
    (lists.len() != 8).then(|| format!("{} lists", lists.len()))
}

/// **Chip `k` scores part `k` by its own index, one node chooses from the eight lists, and every
/// chip stores that choice.**
#[test]
fn one_choice_is_made_of_the_lists_of_eight_chips() {
    for rows in [32, 1_024] {
        let d = made(rows);
        assert_eq!(fault(&d), None, "{rows} rows");
        // Planted: list 3 for list 2; chip 5 stores a list and not the choice.
        let OperandWire::Body(choice) = d.contract.outputs[0].source.clone() else {
            panic!("no node is stored");
        };
        let mut twice = d.clone();
        let args = &mut twice.contract.body[choice as usize].args;
        args[2] = args[3].clone();
        assert!(fault(&twice).is_some_and(|f| f.starts_with("scores 2 are")));
        // The count of part 3 for that of part 2; a count over another chip's entries; and the form
        // that left the count to the scores, whose numbers may be any.
        let joined = |chip: usize| match d.contract.body[choice as usize].args[chip] {
            OperandWire::Body(n) => n as usize,
            _ => panic!("no node joins list {chip}"),
        };
        let count = |chip: usize| d.contract.body[joined(chip)].args[1].clone();
        let mut counted = d.clone();
        counted.contract.body[joined(2)].args[1] = count(3);
        assert!(fault(&counted).is_some_and(|f| f.starts_with("count 2 is")));
        let (OperandWire::Body(own), OperandWire::Body(next)) = (count(2), count(3)) else {
            panic!("no node counts");
        };
        let mut foreign = d.clone();
        foreign.contract.body[own as usize].args = d.contract.body[next as usize].args.clone();
        assert!(fault(&foreign).is_some_and(|f| f.starts_with("count 2 reads other")));
        let mut bare = d.clone();
        let scores = d.contract.body[joined(2)].args[0].clone();
        bare.contract.body[choice as usize].args[2] = scores;
        assert!(fault(&bare).is_some_and(|f| f.starts_with("list 2 is")));
        let mut other = d.clone();
        other.contract.outputs[5].source = d.contract.body[choice as usize].args[5].clone();
        assert_eq!(
            fault(&other).as_deref(),
            Some("a chip stores another choice")
        );
    }
}
