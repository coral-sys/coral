//! **Each kernel that a card declares reads what it masks and what it shows** (`masked_read`,
//! `rows_shown`), at small and at large sizes; and a real declaration with one thing off is refused
//! by the question that is asked of it. And in a kernel whose rows go on from the row before
//! (`Carry`), every number of a row hangs on that row ([`each_node_goes_on`]).
use coral_plan_kernel_declarations::kernel_of;
use coral_kernel_h100::declared as h100;
use coral_kernel_mi210::declared as mi210;
use coral_plan_ir::data::{AffineData, VarData};
use coral_plan_ir::plugin::kernels::DeclaredKernel;
use coral_plan_devices::declared::{check_masked_read, check_rows_shown};
use coral_plan_schema::contract_data::{AffineWire, ContractWire, OperandWire};
use coral_plan_schema::declared::{CardKernel, DeclaredWire};
use coral_plan_schema::declared::ONCE;
use std::collections::BTreeSet;

type Ask = fn(&str, u64, &[i64]) -> Option<DeclaredWire>;
const CARDS: [(&str, &[CardKernel], Ask); 2] = [
    ("h100", h100::KERNELS, h100::declared),
    ("mi210", mi210::KERNELS, mi210::declared),
];

/// The sizes at which a kernel is asked: rows, requests, and the pages of three pools. The split
/// pair's last size, behind the pages, is how many blocks a launch has: one for each row or request
/// and one for each full block of rows.
fn sizes(most: &[i64]) -> BTreeSet<Vec<i64>> {
    const ROWS: [i64; 6] = [1, 2, 8, 32, 512, 2_048];
    const POOL: i64 = 16_384;
    let blocks =
        matches!(most, [.., pages, last] if *pages > POOL && *last > POOL && pages != last);
    // DeepSeek-V4's choice of index entries has a declaration at the pages of its own pool alone.
    let v4 = i64::try_from(coral_kernel_h100::pools::V4_INDEX_PAGES).expect("a number of pages");
    let mut out = BTreeSet::new();
    for pages in [64, 31_638, v4] {
        for (r, q) in ROWS.into_iter().flat_map(|r| ROWS.map(|q| (r, q))) {
            if q > r {
                continue;
            }
            let size = |(i, m): (usize, &i64)| match *m > POOL {
                true => pages.min(*m),
                false => [r, q][i.min(1)],
            };
            let mut of: Vec<i64> = most.iter().enumerate().map(size).collect();
            if blocks {
                for (base, a_block) in [(r, 128), (q, 128), (r, 16), (q, 16)] {
                    *of.last_mut().expect("the blocks") = base + r / a_block;
                    out.insert(of.clone());
                }
            } else {
                out.insert(of);
            }
        }
    }
    out
}

/// The contracts of the cards whose rows go on from the row before, as the trust assumption
/// `kernel-contracts` names them.
const GO_ON: [&str; 6] = [
    "conv_drafts_step",
    "conv_runs_step",
    "conv_words_and_runs",
    "gated_delta_drafts_and_runs",
    "gated_delta_drafts_step",
    "gated_delta_prompt",
];

/// Whether each body node of a contract with `Carry` takes a value of the row before, itself or by
/// an earlier node of the row, and all under one condition. `None`: the contract has no `Carry`.
/// Where a row of a request was lost, a call vouches for no number of its later rows
/// (`item_chain_whole`, coral-spec). That costs nothing in a kernel of this form, since each of
/// them was computed from what is lost (`lemma_no_number_after_a_lost_item`, coral-theorems). A
/// kernel with a node beside the chain would lose that node's numbers.
fn each_node_goes_on(c: &ContractWire) -> Option<bool> {
    let taken: Vec<_> = c
        .body
        .iter()
        .flat_map(|n| &n.args)
        .filter_map(|a| match a {
            OperandWire::Carry { init, cont, .. } => Some((init, cont)),
            OperandWire::Extended { init, count, .. } => Some((init, count)),
            OperandWire::Input(_) | OperandWire::Body(_) => None,
        })
        .collect();
    let first = taken.first()?;
    let mut goes_on = vec![];
    for node in &c.body {
        let on = node.args.iter().any(|a| match a {
            OperandWire::Input(_) => false,
            OperandWire::Body(b) => {
                usize::try_from(*b).is_ok_and(|b| goes_on.get(b) == Some(&true))
            }
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => true,
        });
        goes_on.push(on);
    }
    Some(taken.iter().all(|t| t == first) && goes_on.iter().all(|on| *on))
}

/// Every kernel of both cards has a declaration at one of the sizes, and none of them masks or
/// shows what nobody reads.
#[test]
fn every_declared_kernel_reads_what_it_masks_and_shows() {
    let mut go_on = BTreeSet::new();
    for (card, kernels, ask) in CARDS {
        let (mut asked, mut masks, mut wrong) = (0, 0, vec![]);
        for k in kernels {
            let mut any = false;
            // The launches of it that may run once a step are a declaration of their own.
            let first = format!("{}{ONCE}", k.text.name);
            let names = [k.text.name, &first];
            let asks = names
                .into_iter()
                .flat_map(|n| (0..99).map(move |row| (n, row)));
            for (name, row) in asks {
                for size in sizes(k.most) {
                    let Some(of) = ask(name, row, &size) else {
                        continue;
                    };
                    let goes_on = each_node_goes_on(&of.contract);
                    let Some(x) = kernel_of(of) else {
                        continue;
                    };
                    any = true;
                    asked += 1;
                    masks += usize::from(!x.masked.is_empty());
                    if goes_on.is_some() {
                        go_on.insert(k.text.name);
                    }
                    if !check_masked_read(&x) || !check_rows_shown(&x) || goes_on == Some(false) {
                        wrong.push((name.to_string(), row, size));
                    }
                }
            }
            if !any && !k.most.is_empty() {
                wrong.push((k.text.name.to_string(), 99, vec![]));
            }
        }
        println!(
            "{card}: {asked} declarations of {} kernels, {masks} with masked cells",
            kernels.len()
        );
        assert!(asked > 500 && masks > 20, "{card}: {asked}, {masks}");
        assert_eq!(wrong, [], "{card}: kernel, row, sizes");
    }
    assert_eq!(go_on, BTreeSet::from(GO_ON));
}

/// The delta rule's first node takes the state of the row before, and the others that node. One
/// node that takes its row's input alone stands beside the chain, and is seen; so is one that goes
/// on where the others do not.
#[test]
fn a_node_beside_the_chain_is_refused() {
    let rule = || {
        let of = |(row, size): (u64, &[i64])| h100::declared("gated_delta_prompt", row, size);
        let most = h100::KERNELS
            .iter()
            .find(|k| k.text.name == "gated_delta_prompt")
            .expect("the delta rule")
            .most;
        let sizes = sizes(most);
        let x = (0..99)
            .flat_map(|row| sizes.iter().map(move |s| (row, s.as_slice())))
            .find_map(of);
        x.expect("a declaration").contract
    };
    assert_eq!(each_node_goes_on(&rule()), Some(true));
    let mut beside = rule();
    let last = beside.body.last_mut().expect("a node");
    last.args = vec![OperandWire::Input(0)];
    assert_eq!(each_node_goes_on(&beside), Some(false));
    let mut other = rule();
    let more = other.body[0]
        .args
        .iter()
        .find_map(|a| match a {
            OperandWire::Carry { init, body, cont } => Some(OperandWire::Carry {
                init: *init,
                body: *body,
                cont: AffineWire {
                    words: vec![],
                    linear: cont.linear.clone(),
                },
            }),
            OperandWire::Input(_) | OperandWire::Body(_) | OperandWire::Extended { .. } => None,
        })
        .expect("the state of the row before");
    other.body[1].args.push(more);
    assert_eq!(each_node_goes_on(&other), Some(false));
}

fn attention() -> DeclaredKernel {
    let of = |row| mi210::declared("uattn", row, &[32, 8, 1_024]).and_then(kernel_of);
    let x = (0..99).find_map(of).expect("the MI210's attention");
    assert!(!x.masked.is_empty());
    x
}

/// `a >= 0` turned round: `a < 0`.
fn turn_round(a: &mut AffineData) {
    a.linear.constant = -1 - a.linear.constant;
    a.linear.terms.iter_mut().for_each(|t| t.0 = -t.0);
    a.words.iter_mut().for_each(|w| w.0 = -w.0);
}

/// Of the conditions by which the attention says which positions it masks, some are what keeps them
/// inside of the read; without one of those, or with it turned round, they are not shown to be.
#[test]
fn an_attention_that_masks_positions_that_it_does_not_read_is_refused() {
    let right = attention();
    assert!(check_masked_read(&right));
    let guards = right.masked[0].guards.len();
    let refused = |fault: fn(&mut Vec<AffineData>, usize)| {
        let with = |g: &usize| {
            let mut x = attention();
            fault(&mut x.masked[0].guards, *g);
            !check_masked_read(&x)
        };
        (0..guards).filter(with).count()
    };
    let turned = refused(|gs, g| turn_round(&mut gs[g]));
    let gone = refused(|gs, g| {
        gs.remove(g);
    });
    assert!(turned > 0 && gone > 0, "{turned} and {gone} of {guards}");
}

/// The attention's queries go by the item. With one row less read, the last item is shown one that
/// nobody loaded.
#[test]
fn an_attention_that_shows_a_row_more_than_it_reads_is_refused() {
    let mut x = attention();
    assert!(check_rows_shown(&x));
    let by_item = |t: &(i64, VarData)| matches!(t.1, VarData::Dim(0));
    let steps: Vec<_> = x
        .contract
        .inputs
        .iter()
        .flat_map(|p| &p.view.cells)
        .flat_map(|c| {
            c.offset
                .linear
                .terms
                .iter()
                .filter(|t| by_item(t))
                .map(|t| (c.buffer.0, t.0))
        })
        .collect();
    let mut cut = 0;
    for w in x.contract.events.iter_mut().flat_map(|e| &mut e.reads) {
        let of: Vec<usize> = w
            .cells
            .iter()
            .flat_map(|c| c.offset.linear.terms.iter().map(|t| (c.buffer.0, t)))
            .filter_map(|(b, t)| match t.1 {
                VarData::Dim(d) if steps.contains(&(b, t.0)) => usize::try_from(d).ok(),
                _ => None,
            })
            .collect();
        for d in of {
            assert_eq!(w.bounds[d].constant, 32);
            w.bounds[d].constant = 31;
            cut += 1;
        }
    }
    assert!(cut > 0 && !check_rows_shown(&x));
}
