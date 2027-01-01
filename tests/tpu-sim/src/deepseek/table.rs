//! **The table of the small DeepSeek's programs, its pages dealt to eight chips**
//! ([`DeepSeekRanksKernels`]) and the catalog that a plan builder asks, whose rows are the served
//! ones'.
use super::contracts::*;
use super::{DeepSeekInRanks, PAGES, REQUESTS, STEPS, STEPS_OF_FEW, STEPS_OF_MANY};
use crate::table::kernel;
use crate::texts;
use coral_plan_contract_builders::card::of_card;
use coral_plan_kernel_declarations::kernel_of;
use coral_kernel_tpu::catalog::offer::{ranks, OfferedRow, RowNumbers, RowSizes};
use coral_kernel_tpu::offered;
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_plan_schema::declared::CardKernel;
use coral_plan_schema::kernel::KernelCatalogWire;

const ROWS: i64 = 2048;
const HELD: i64 = REQUESTS as i64;
const MOST: i64 = PAGES as i64;

/// The contracts, sorted by name, each with the most of each size.
const KERNELS: &[CardKernel] = &[
    kernel(&all_feeds_once::TEXT, &[ROWS, HELD]),
    kernel(&all_gate::TEXT, &[ROWS]),
    kernel(&dealt_add::TEXT, &[ROWS]),
    kernel(&dealt_angles::TEXT, &[ROWS]),
    kernel(&dealt_attend::TEXT, &[ROWS, HELD, MOST]),
    kernel(&dealt_embed::TEXT, &[ROWS]),
    kernel(&dealt_experts::TEXT, &[ROWS]),
    kernel(&dealt_head::TEXT, &[HELD]),
    kernel(&dealt_head_greedy::TEXT, &[HELD]),
    kernel(&dealt_last_norm::TEXT, &[ROWS]),
    kernel(&dealt_latent_in::TEXT, &[ROWS, HELD, MOST]),
    kernel(&dealt_norm::TEXT, &[ROWS]),
    kernel(&dealt_picked_head::TEXT, &[HELD, ROWS]),
    kernel(&dealt_picked_head_greedy::TEXT, &[HELD, ROWS]),
    kernel(&dealt_product::TEXT, &[ROWS]),
    kernel(&dealt_products::TEXT, &[ROWS]),
    kernel(&dealt_products_summed::TEXT, &[ROWS]),
    kernel(&dealt_routes::TEXT, &[ROWS]),
];

fn digest_of(name: &str) -> Option<[u8; 32]> {
    texts::digest_in::<DeepSeekInRanks>(name)
}

/// What a startup asks of this table.
pub struct DeepSeekRanksAnswer(Question);

impl From<Question> for DeepSeekRanksAnswer {
    fn from(question: Question) -> Self {
        DeepSeekRanksAnswer(question)
    }
}

impl From<DeepSeekRanksAnswer> for MadeUpAnswer {
    fn from(DeepSeekRanksAnswer(q): DeepSeekRanksAnswer) -> Self {
        let found = of_card(KERNELS, digest_of, &q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: "tpu:v5e",
            kernel: found.and_then(kernel_of),
        }
    }
}

/// **The small kernels over ranks, as a startup asks for them**: the answers of the table, whose
/// digests are those of the emitter's texts.
pub type DeepSeekRanksKernels = MadeUp<DeepSeekRanksAnswer>;

/// What a row gives: the variant of its kernel at the sizes that are asked.
type Row<V> = Result<V, &'static str>;

/// Variant `row` of a kernel that has the step's rows alone.
macro_rules! of_rows {
    ($kernel:ident, $row:literal) => {
        offered!(digest_of, RowSizes::Any, |n| {
            let (live, rows) = n.live("ROWS")?;
            $kernel::variant($row, live, rows)
        })
    };
}

fn feeds(n: RowNumbers<'_, '_>) -> Row<all_feeds_once::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_feeds_once::variant(0, live, rows, n.param("prev")?, REQUESTS)
}

fn latent_in(n: RowNumbers<'_, '_>) -> Row<dealt_latent_in::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    dealt_latent_in::variant(0, live, rows, requests, reqs, pages, PAGES, slots)
}

fn attend(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_attend::Variant> {
    let ((live, rows), (requests, reqs)) = (n.live("ROWS")?, n.live("REQS")?);
    let (pages, slots) = (n.param("pages")?, n.param("slots")?);
    dealt_attend::variant(row, live, rows, requests, reqs, pages, PAGES, slots)
}

fn picked(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_picked_head::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    dealt_picked_head::variant(row, picked, picks, live, rows)
}

fn picked_greedy(n: RowNumbers<'_, '_>, row: usize) -> Row<dealt_picked_head_greedy::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    dealt_picked_head_greedy::variant(row, picked, picks, live, rows)
}

/// The rows, in the order of the model: the token out of an earlier step's picks, the embedding,
/// the angles, a layer's attention, the dense layer, a layer's experts, the head.
const OFFERED: &[OfferedRow] = &[
    offered!(digest_of, RowSizes::Any, |n| feeds(n)),
    of_rows!(dealt_embed, 0),
    of_rows!(dealt_angles, 0),
    of_rows!(dealt_norm, 0),
    of_rows!(dealt_product, 0),
    of_rows!(dealt_product, 1),
    offered!(digest_of, RowSizes::Any, |n| latent_in(n)),
    offered!(digest_of, RowSizes::Among(STEPS_OF_MANY), |n| attend(n, 0)),
    offered!(digest_of, RowSizes::Among(STEPS_OF_FEW), |n| attend(n, 1)),
    of_rows!(dealt_product, 2),
    of_rows!(dealt_add, 0),
    of_rows!(dealt_products, 0),
    of_rows!(all_gate, 0),
    of_rows!(dealt_products_summed, 0),
    of_rows!(dealt_routes, 0),
    of_rows!(dealt_experts, 0),
    offered!(digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        dealt_head::variant(0, live, rows)
    }),
    // Behind the last norm alone stands the choice of its rows, which has the same operator.
    offered!(digest_of, RowSizes::SeveralRows, "coral/rms-norm", |n| {
        let (live, rows) = n.live("ROWS")?;
        dealt_last_norm::variant(0, live, rows)
    }),
    offered!(digest_of, RowSizes::SeveralOf(512), |n| picked(n, 0)),
    offered!(digest_of, RowSizes::SeveralOf(1_024), |n| picked(n, 1)),
    offered!(digest_of, RowSizes::SeveralOf(2_048), |n| picked(n, 2)),
    offered!(digest_of, RowSizes::OneRowEach, |n| {
        let (live, rows) = n.live("ROWS")?;
        dealt_head_greedy::variant(0, live, rows)
    }),
    offered!(digest_of, RowSizes::SeveralOf(512), |n| picked_greedy(n, 0)),
    offered!(digest_of, RowSizes::SeveralOf(1_024), |n| {
        picked_greedy(n, 1)
    }),
    offered!(digest_of, RowSizes::SeveralOf(2_048), |n| {
        picked_greedy(n, 2)
    }),
];

/// The kernels of the small DeepSeek over ranks for the served step sizes.
#[must_use]
pub fn catalog() -> KernelCatalogWire {
    ranks::catalog(&[OFFERED], STEPS)
}

#[cfg(test)]
mod tests {
    use super::super::programs::PROGRAMS;
    use super::*;
    use crate::table::against;
    use crate::small::SmallModel;
    use coral_kernel_tpu::catalog::offer::ranks::rank_of;
    use coral_plan_schema::data::ArgWire;
    use coral_plan_schema::program::ProgramPlaceWire::OnChip;
    use std::collections::BTreeSet;

    /// **Each array has the bytes that the contract names**, of every argument of every program,
    /// and lies on the chip of the rank that the buffer's name ends in.
    #[test]
    fn every_array_has_the_bytes_of_its_buffer() {
        let (mut programs, mut arrays, mut pools) = (BTreeSet::new(), 0, 0);
        for k in KERNELS {
            for (requests, rows) in STEPS.iter().map(|s| (s.requests as i64, s.tokens as i64)) {
                // The first count of the head behind picked rows is of the picks.
                let sizes: Vec<i64> = match k.text.name {
                    n if n.starts_with("dealt_picked_") => vec![requests, rows],
                    "all_feeds_once" => vec![rows, HELD],
                    _ if k.most.len() == 3 => vec![rows, requests, MOST],
                    _ => vec![rows],
                };
                // A row that is made for other sizes declares nothing.
                for d in (0..16).filter_map(|row| (k.text.declared)(row, &sizes)) {
                    let [build] = d.builds[..] else {
                        panic!("{} has one launch", k.text.name)
                    };
                    let mut all = PROGRAMS.iter().flat_map(|l| *l);
                    let b = all.find(|b| b.entry == build).expect("its program");
                    let of = DeepSeekInRanks::arrays(b);
                    let args = &d.contract.events[0].launches[0].args;
                    assert_eq!(args.len(), of.len(), "{build}");
                    for (at, (arg, array)) in args.iter().zip(&of).enumerate() {
                        let ArgWire::Ptr { buffer, .. } = arg else {
                            panic!("{build}: argument {at} is no pointer")
                        };
                        let is = &d.buffers[buffer.0 as usize];
                        let own = array.shape.iter().product::<u64>() * array.element.bytes();
                        match is.bytes {
                            Some(n) => {
                                let bytes = n * is.requests.max(1);
                                // A head's words lie in the first rows of those that the chips
                                // keep.
                                let kept = is.name == "out0" && own == 8 * HELD as u64;
                                let fits = own == bytes || kept && bytes <= own;
                                assert!(fits, "{build}, {}: {array:?}, {bytes} bytes", is.name);
                            }
                            // A pool has as many pages as the plan says.
                            None => {
                                assert!(
                                    is.name.contains("pool") || is.name.contains("kv"),
                                    "{build}, {}",
                                    is.name
                                );
                                pools += 1;
                            }
                        }
                        // The ranks are one device, so a buffer says its rank in its name alone;
                        // the one pool lies on eight chips, and the slot says on which.
                        let chip = match array.place {
                            OnChip(chip) => Some(u64::from(chip)),
                            _ => None,
                        };
                        let named = if is.bytes.is_some() {
                            is.name
                        } else {
                            b.params[at].name
                        };
                        assert_eq!(chip, rank_of(named), "{build}, {}", is.name);
                        arrays += 1;
                    }
                    programs.insert(build);
                }
            }
        }
        let listed = PROGRAMS.iter().map(|l| l.len()).sum::<usize>();
        println!(
            "{arrays} arrays of {} of {listed} programs, {pools} of them pools",
            programs.len()
        );
        assert_eq!(programs.len(), listed);
        assert!(arrays > 0, "no array was held");
    }

    /// Every row gives an entry, and each entry its contract.
    #[test]
    fn every_row_is_offered() {
        assert_eq!(ranks::faults(&[OFFERED], STEPS), Vec::<String>::new());
        assert_eq!(catalog().entries.len(), OFFERED.len());
        assert!(!catalog().entries.is_empty(), "no row is held");
        assert_eq!(catalog().unmade(), vec![]);
        println!("{} rows, each with its contract", OFFERED.len());
    }

    /// The served table has none of these programs.
    #[test]
    fn the_served_table_has_none_of_these_programs() {
        against::served_has_none(PROGRAMS);
    }

    /// Each small contract launches its program with the operands of the served one.
    #[test]
    fn the_operands_are_those_of_the_served_contracts() {
        against::operands_are_served(KERNELS, &[32, 256, 512, 1024, 2048]);
    }
}
