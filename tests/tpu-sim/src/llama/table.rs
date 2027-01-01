//! **The table of the small programs over eight ranks** ([`RanksKernels`]) and the catalog that a
//! plan builder asks.
use super::contracts::*;
use super::{LlamaInRanks, MOST_PAGES, MOST_REQUESTS, MOST_ROWS};
use crate::table::{kernel, Row, SIZES};
use crate::texts;
use coral_plan_contract_builders::card::of_card;
use coral_plan_kernel_declarations::kernel_of;
use coral_kernel_tpu::catalog::offer::{ranks, OfferedRow, RowNumbers, RowSizes};
use coral_kernel_tpu::offered;
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_plan_schema::declared::CardKernel;
use coral_plan_schema::kernel::KernelCatalogWire;

const ROWS: i64 = MOST_ROWS as i64;
const REQUESTS: i64 = MOST_REQUESTS as i64;
const PAGES: i64 = MOST_PAGES as i64;

/// The contracts, sorted by name, each with the most of each size.
const KERNELS: &[CardKernel] = &[
    kernel(&all_adds::TEXT, &[ROWS]),
    kernel(&all_angles::TEXT, &[ROWS]),
    kernel(&all_attend::TEXT, &[ROWS, REQUESTS, PAGES]),
    kernel(&all_embeds::TEXT, &[ROWS]),
    kernel(&all_gate::TEXT, &[ROWS]),
    kernel(&all_heads_sampled::TEXT, &[ROWS]),
    kernel(&all_keep::TEXT, &[ROWS, REQUESTS, PAGES]),
    kernel(&all_norms::TEXT, &[ROWS]),
    kernel(&all_picked_heads_sampled::TEXT, &[ROWS, ROWS]),
    kernel(&all_products::TEXT, &[ROWS]),
    kernel(&all_products_summed::TEXT, &[ROWS]),
    kernel(&all_turn::TEXT, &[ROWS]),
];

fn digest_of(name: &str) -> Option<[u8; 32]> {
    texts::digest_in::<LlamaInRanks>(name)
}

/// What a startup asks of this table.
pub struct RanksAnswer(Question);

impl From<Question> for RanksAnswer {
    fn from(question: Question) -> Self {
        RanksAnswer(question)
    }
}

impl From<RanksAnswer> for MadeUpAnswer {
    fn from(RanksAnswer(q): RanksAnswer) -> Self {
        let found = of_card(KERNELS, digest_of, &q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: "tpu:v5e",
            kernel: found.and_then(kernel_of),
        }
    }
}

/// **The small kernels over ranks, as a startup asks for them**: the answers of the table, whose
/// digests are those of the emitter's texts.
pub type RanksKernels = MadeUp<RanksAnswer>;

/// Row `$row` of a contract that has the live rows alone as its count, whose texts have the digests
/// of `$digest_of`.
macro_rules! by_rows {
    ($digest_of:path, $contract:ident, $row:literal) => {
        offered!($digest_of, RowSizes::Any, |n| {
            n.live("ROWS")
                .and_then(|(live, rows)| $contract::variant($row, live, rows))
        })
    };
}

/// The same of a contract over a pool of `$most` pages, whose page is all ranks' together.
macro_rules! by_pages {
    ($digest_of:path, $contract:ident, $row:literal, $most:expr) => {
        offered!($digest_of, RowSizes::Any, |n| {
            n.live("ROWS").and_then(|(live, rows)| {
                let (requests, reqs) = n.live("REQS")?;
                let (pages, slots) = (n.param("pages")?, n.param("slots")?);
                $contract::variant($row, live, rows, requests, reqs, pages, $most, slots)
            })
        })
    };
}

pub(super) use {by_pages, by_rows};

fn picked_row(n: RowNumbers<'_, '_>) -> Row<all_picked_heads_sampled::Variant> {
    let ((picked, picks), (live, rows)) = (n.live("PICKS")?, n.live("ROWS")?);
    all_picked_heads_sampled::variant(0, picked, picks, live, rows)
}

fn head_row(n: RowNumbers<'_, '_>) -> Row<all_heads_sampled::Variant> {
    let (live, rows) = n.live("ROWS")?;
    all_heads_sampled::variant(0, live, rows)
}

/// The rows that a plan builder is offered.
const OFFERED: &[OfferedRow] = &[
    by_rows!(digest_of, all_embeds, 0),
    by_rows!(digest_of, all_angles, 0),
    by_rows!(digest_of, all_norms, 0),
    by_rows!(digest_of, all_adds, 0),
    by_rows!(digest_of, all_products, 0),
    by_rows!(digest_of, all_products, 1),
    by_rows!(digest_of, all_products, 2),
    by_rows!(digest_of, all_products_summed, 0),
    by_rows!(digest_of, all_products_summed, 1),
    offered!(digest_of, RowSizes::OneRowEach, |n| head_row(n)),
    offered!(digest_of, RowSizes::SeveralRows, |n| picked_row(n)),
    by_rows!(digest_of, all_turn, 0),
    by_rows!(digest_of, all_turn, 1),
    by_rows!(digest_of, all_gate, 0),
    by_pages!(digest_of, all_keep, 0, MOST_PAGES),
    by_pages!(digest_of, all_attend, 0, MOST_PAGES),
];

/// The kernels of the small model over ranks for the steps of [`SIZES`].
#[must_use]
pub fn catalog() -> KernelCatalogWire {
    ranks::catalog(&[OFFERED], SIZES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::against;

    /// Every row gives an entry, and each entry its contract.
    #[test]
    fn every_row_is_offered() {
        assert_eq!(ranks::faults(&[OFFERED], SIZES), Vec::<String>::new());
        assert_eq!(catalog().entries.len(), OFFERED.len());
        assert!(!catalog().entries.is_empty(), "no row is held");
        assert_eq!(catalog().unmade(), vec![]);
    }

    /// The served table has none of these programs.
    #[test]
    fn the_served_table_has_none_of_these_programs() {
        against::served_has_none(PROGRAMS);
    }

    /// Each small contract launches its program with the operands of the served one.
    #[test]
    fn the_operands_are_those_of_the_served_contracts() {
        against::operands_are_served(KERNELS, &[8, 32]);
    }
}
