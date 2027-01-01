//! Generated from the headers of the contracts' sources, never edited by hand: `contract-scaffold
//! sync` writes it.
use super::{size, Beside};
use coral_plan_schema::ids::ParamIxWire;

/// Each contract of the list with the calls that ask it.
#[rustfmt::skip]
pub const BESIDE: &[Beside] = &[
    ("H100/fa3", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::attention::fa3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::attention::fa3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::attention::fa3)),
    ("H100/fa3_split_from", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::first_row::fa3_split_from::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::first_row::fa3_split_from::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::first_row::fa3_split_from)),
    ("H100/flash_rows", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::flash_rows::flash_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::flash_rows::flash_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::flash_rows::flash_rows)),
    ("H100/fa3_split", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::flash_split::fa3_split::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::flash_split::fa3_split::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::flash_split::fa3_split)),
    ("H100/kv_write", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::kv_write::kv_write::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::kv_write::kv_write::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::kv_write::kv_write)),
    ("H100/latent_in", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::latent_in::latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::latent_in::latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::latent_in::latent_in)),
    ("H100/latent_in_apart", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::latent_in::latent_in_apart::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::latent_in::latent_in_apart::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::latent_in::latent_in_apart)),
    ("H100/latent_rows_long", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::latent_rows_long::latent_rows_long::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::latent_rows_long::latent_rows_long::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::latent_rows_long::latent_rows_long)),
    ("H100/latent_split", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::latent_split::latent_split::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::latent_split::latent_split::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::latent_split::latent_split)),
    ("H100/split_kv", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::split_kv::split_kv::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ParamIxWire(2), size(args, 1)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::split_kv::split_kv::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), ParamIxWire(from + 2), size(args, 1)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::split_kv::split_kv)),
    ("H100/chosen_attention", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::chosen_attention::chosen_attention::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::chosen_attention::chosen_attention::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::chosen_attention::chosen_attention)),
    ("H100/drafter_means", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::drafter_means::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::drafter_means::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::paged::drafter::drafter_means)),
    ("H100/kept_row_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::kept_row_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::kept_row_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::paged::drafter::kept_row_norm)),
    ("H100/kept_row_alone", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::kept_row_alone::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::kept_row_alone::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::drafter::kept_row_alone)),
    ("H100/query_and_block", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::query_and_block::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::query_and_block::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::drafter::query_and_block)),
    ("H100/block_attention", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::block_attention::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::block_attention::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::drafter::block_attention)),
    ("H100/drafter_chain", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::drafter::drafter_chain::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::drafter::drafter_chain::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::paged::drafter::drafter_chain)),
    ("H100/keep_raw_rows", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::entry_rows::keep_raw_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::entry_rows::keep_raw_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::entry_rows::keep_raw_rows)),
    ("H100/entry_row", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::entry_rows::entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::entry_rows::entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::entry_rows::entry_row)),
    ("H100/split_entry_row", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::entry_rows::split_entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::entry_rows::split_entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::entry_rows::split_entry_row)),
    ("H100/index_choice", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::index_choice::index_choice::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::index_choice::index_choice::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::index_choice::index_choice)),
    ("H100/index_choice_many", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::index_choice::index_choice_many::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::index_choice::index_choice_many::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::index_choice::index_choice_many)),
    ("H100/index_entry_row", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::index_entry::index_entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::index_entry::index_entry_row::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::index_entry::index_entry_row)),
    ("H100/query_and_kept_row", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::kept_rows::query_and_kept_row::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::kept_rows::query_and_kept_row::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::kept_rows::query_and_kept_row)),
    ("H100/prompt_entries", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_entries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_entries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_entries)),
    ("H100/prompt_chosen", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen)),
    ("H100/prompt_chosen_at_once", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen_at_once::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen_at_once::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::prompt_attention::prompt_chosen_at_once)),
    ("H100/window_attention", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::window_attention::window_attention::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::window_attention::window_attention::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::paged::window_attention::window_attention)),
    ("H100/entries_attention", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_h100::contracts::paged::window_attention::entries_attention::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::paged::window_attention::entries_attention::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_h100::contracts::paged::window_attention::entries_attention)),
    ("H100/router", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts::router::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts::router::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::experts::router)),
    ("H100/router_bf16", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts::router_bf16::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts::router_bf16::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::experts::router_bf16)),
    ("H100/few_rows_experts_034", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts::few_rows_experts_034::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts::few_rows_experts_034::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::experts::few_rows_experts_034)),
    ("H100/folded_experts", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts::folded_experts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts::folded_experts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts::folded_experts)),
    ("H100/folded_sorted_experts", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts)),
    ("H100/halved_experts_live", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_experts_live)),
    ("H100/halved_sorted_experts_live", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_sorted_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_sorted_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_halved_live::halved_sorted_experts_live)),
    ("H100/halved_wide_experts_live", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_halved_wide::halved_wide_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_halved_wide::halved_wide_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_halved_wide::halved_wide_experts_live)),
    ("H100/routed_experts_live", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_routed::routed_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_routed::routed_experts_live::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_routed::routed_experts_live)),
    ("H100/folded_many_experts_fp8", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8)),
    ("H100/folded_sorted_experts_fp8", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8)),
    ("H100/sorted_fp4_experts", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_fp4_tiled::sorted_fp4_experts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_fp4_tiled::sorted_fp4_experts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_fp4_tiled::sorted_fp4_experts)),
    ("H100/folded_experts_fp8", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_fp8::folded_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_fp8::folded_experts_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_fp8::folded_experts_fp8)),
    ("H100/experts_in_two_fp8", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8)),
    ("H100/fp8_groups", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_groups::fp8_groups::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_groups::fp8_groups::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_groups::fp8_groups)),
    ("H100/fp8_head", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_head::fp8_head::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_head::fp8_head::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_h100::contracts::products::fp8_head::fp8_head)),
    ("H100/fp8_many1", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many1::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many1::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many1)),
    ("H100/fp8_many2", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many2::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many2::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many2)),
    ("H100/fp8_many3", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_many_rows::fp8_many3)),
    ("H100/fp8_matmul1", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul1)),
    ("H100/fp8_matmul2", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul2)),
    ("H100/fp8_matmul3", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul3)),
    ("H100/matmul1", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_h100::contracts::products::matmul::matmul1)),
    ("H100/matmul1_f32", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul1_f32::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul1_f32::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::matmul::matmul1_f32)),
    ("H100/matmul5_f32", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul5_f32::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul5_f32::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::matmul::matmul5_f32)),
    ("H100/matmul2_f32", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul2_f32::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul2_f32::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::matmul::matmul2_f32)),
    ("H100/matmul2", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::matmul::matmul2)),
    ("H100/matmul3", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::products::matmul::matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::products::matmul::matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::products::matmul::matmul3)),
    ("H100/conv_words_and_runs", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_beside::conv_words_and_runs::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_beside::conv_words_and_runs::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_beside::conv_words_and_runs)),
    ("H100/gated_delta_drafts_and_runs", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_beside::gated_delta_drafts_and_runs::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_beside::gated_delta_drafts_and_runs::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_beside::gated_delta_drafts_and_runs)),
    ("H100/conv_drafts_step", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_drafts::conv_drafts_step::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_drafts::conv_drafts_step::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_drafts::conv_drafts_step)),
    ("H100/gated_delta_drafts_step", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_drafts::gated_delta_drafts_step::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_drafts::gated_delta_drafts_step::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_drafts::gated_delta_drafts_step)),
    ("H100/conv_step_in_place", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_in_place::conv_step_in_place::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_in_place::conv_step_in_place::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_in_place::conv_step_in_place)),
    ("H100/gated_delta_step_in_place", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_in_place::gated_delta_step_in_place::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_in_place::gated_delta_step_in_place::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_in_place::gated_delta_step_in_place)),
    ("H100/conv_runs_step", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_runs::conv_runs_step::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_runs::conv_runs_step::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_runs::conv_runs_step)),
    ("H100/gated_delta_prompt", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_runs::gated_delta_prompt::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_runs::gated_delta_prompt::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_runs::gated_delta_prompt)),
    ("H100/conv_step", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_step::conv_step::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_step::conv_step::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_step::conv_step)),
    ("H100/gated_delta_step", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::recurrent_step::gated_delta_step::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::recurrent_step::gated_delta_step::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::recurrent_step::gated_delta_step)),
    ("H100/add_norm_split", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::add_norm::add_norm_split::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::add_norm::add_norm_split::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::add_norm::add_norm_split)),
    ("H100/sum_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::sum_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::sum_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::collective::sum_join)),
    ("H100/head_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::head_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::head_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_h100::contracts::rows::collective::head_join)),
    ("H100/expert_ids_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::expert_ids_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::expert_ids_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::collective::expert_ids_join)),
    ("H100/draft_token_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::draft_token_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::draft_token_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::collective::draft_token_join)),
    ("H100/choice_of_parts_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::choice_of_parts_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::choice_of_parts_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::collective::choice_of_parts_join)),
    ("H100/sum_to_owner_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::sum_to_owner_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::collective::sum_to_owner_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::collective::sum_to_owner_join)),
    ("H100/gather_rows_join", |row, args| {
        if !args.is_empty() {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::collective::gather_rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), ParamIxWire(1), ParamIxWire(2), ParamIxWire(3), ))
    }, |from, row, _| proposed!(coral_kernel_h100::contracts::rows::collective::gather_rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), ParamIxWire(from + 1), ParamIxWire(from + 2), ParamIxWire(from + 3), )), || text!(coral_kernel_h100::contracts::rows::collective::gather_rows_join)),
    ("H100/cut_silu_and_mul", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::cut_silu_and_mul::cut_silu_and_mul::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::cut_silu_and_mul::cut_silu_and_mul::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::cut_silu_and_mul::cut_silu_and_mul)),
    ("H100/draft_head_start", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::draft_head::draft_head_start::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::draft_head::draft_head_start::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::draft_head::draft_head_start)),
    ("H100/add_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::draft_head::add_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::draft_head::add_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::draft_head::add_rows)),
    ("H100/turn_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::draft_head::turn_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::draft_head::turn_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::draft_head::turn_rows)),
    ("H100/first_largest_at_once", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::draft_head::first_largest_at_once::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::draft_head::first_largest_at_once::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::draft_head::first_largest_at_once)),
    ("H100/mtp_in_fc", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::draft_input::mtp_in_fc::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::draft_input::mtp_in_fc::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::draft_input::mtp_in_fc)),
    ("H100/embed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::embed::embed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::embed::embed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::embed::embed)),
    ("H100/embed_alike", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::embed::embed_alike::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::embed::embed_alike::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::embed::embed_alike)),
    ("H100/feed", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::feed_token::feed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::feed_token::feed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::feed_token::feed)),
    ("H100/attention_gate", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::gate::attention_gate::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::gate::attention_gate::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::gate::attention_gate)),
    ("H100/shared_expert_add", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::gate::shared_expert_add::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::gate::shared_expert_add::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::gate::shared_expert_add)),
    ("H100/recurrent_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::gate::recurrent_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::gate::recurrent_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::gate::recurrent_norm)),
    ("H100/gated_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::gate::gated_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::gate::gated_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::gate::gated_norm)),
    ("H100/gated_act", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::gated_act::gated_act::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::gated_act::gated_act::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::gated_act::gated_act)),
    ("H100/head_rows", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::head_rows::head_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::head_rows::head_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::head_rows::head_rows)),
    ("H100/hyper_out", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_out::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_out::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_out)),
    ("H100/hyper_out_in", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in)),
    ("H100/hyper_copies", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_copies::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_copies::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_copies)),
    ("H100/hyper_in", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_in)),
    ("H100/hyper_in_by_parts", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_in_by_parts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_in_by_parts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_in_by_parts)),
    ("H100/hyper_out_in_by_parts", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in_by_parts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in_by_parts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_out_in_by_parts)),
    ("H100/hyper_last", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::hyper::hyper_last::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::hyper::hyper_last::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::hyper::hyper_last)),
    ("H100/lists_alike", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::lists_alike::lists_alike::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::lists_alike::lists_alike::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::lists_alike::lists_alike)),
    ("H100/one_list_alike", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::lists_alike::one_list_alike::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::lists_alike::one_list_alike::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_h100::contracts::rows::lists_alike::one_list_alike)),
    ("H100/norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm::norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm::norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm::norm)),
    ("H100/norm_by_width", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm::norm_by_width::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm::norm_by_width::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm::norm_by_width)),
    ("H100/norm_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm_plus_one::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm_plus_one::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm_plus_one::norm_plus_one)),
    ("H100/add_norm_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm_plus_one::add_norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm_plus_one::add_norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm_plus_one::add_norm_plus_one)),
    ("H100/norm_rotary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm_rotary::norm_rotary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm_rotary::norm_rotary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm_rotary::norm_rotary)),
    ("H100/add_norm_rounded", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded)),
    ("H100/add_norm_rounded_by_row", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded_by_row::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded_by_row::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded_by_row)),
    ("H100/quantize_by_group", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::quantize::quantize_by_group::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::quantize::quantize_by_group::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::quantize::quantize_by_group)),
    ("H100/quantize_mx_by_group", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::quantize_mx::quantize_mx_by_group::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::quantize_mx::quantize_mx_by_group::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::quantize_mx::quantize_mx_by_group)),
    ("H100/rope", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::rope_rows::rope::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::rope_rows::rope::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::rope_rows::rope)),
    ("H100/rotary_qk", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::rotary::rotary_qk::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::rotary::rotary_qk::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::rotary::rotary_qk)),
    ("H100/router_root_softplus", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::router_root_softplus::router_root_softplus::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::router_root_softplus::router_root_softplus::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::router_root_softplus::router_root_softplus)),
    ("H100/router_choice", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::router_root_softplus::router_choice::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::router_root_softplus::router_choice::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::router_root_softplus::router_choice)),
    ("H100/router_on_each", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::router_root_softplus::router_on_each::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::router_root_softplus::router_on_each::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::router_root_softplus::router_on_each)),
    ("H100/router_weights", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::router_root_softplus::router_weights::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::router_root_softplus::router_weights::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::router_root_softplus::router_weights)),
    ("H100/router_by_token", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::router_root_softplus::router_by_token::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::router_root_softplus::router_by_token::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::router_root_softplus::router_by_token)),
    ("H100/sampler", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::sample::sampler::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::sample::sampler::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_h100::contracts::rows::sample::sampler)),
    ("H100/first_largest", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::sample::first_largest::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::sample::first_largest::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_h100::contracts::rows::sample::first_largest)),
    ("H100/sum_of_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::shared_add::sum_of_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::shared_add::sum_of_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::shared_add::sum_of_one)),
    ("H100/short_norms", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::short_rows::short_norms::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::short_rows::short_norms::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::short_rows::short_norms)),
    ("H100/unturn_and_round", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::short_rows::unturn_and_round::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::short_rows::unturn_and_round::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::short_rows::unturn_and_round)),
    ("H100/silu_and_mul", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_h100::contracts::rows::silu_and_mul::silu_and_mul::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_h100::contracts::rows::silu_and_mul::silu_and_mul::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_h100::contracts::rows::silu_and_mul::silu_and_mul)),
    ("MI210/uattn", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention::uattn::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention::uattn::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention::uattn)),
    ("MI210/split_kv", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention::split_kv::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ParamIxWire(2), size(args, 1)?, ParamIxWire(3), size(args, 2)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention::split_kv::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), ParamIxWire(from + 2), size(args, 1)?, ParamIxWire(from + 3), size(args, 2)?, )), || text!(coral_kernel_mi210::contracts::paged::attention::split_kv)),
    ("MI210/split_kv_rows", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention::split_kv_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention::split_kv_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, )), || text!(coral_kernel_mi210::contracts::paged::attention::split_kv_rows)),
    ("MI210/mixed_kv", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention::mixed_kv::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention::mixed_kv::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention::mixed_kv)),
    ("MI210/mixed_ck", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention::mixed_ck::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention::mixed_ck::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention::mixed_ck)),
    ("MI210/uattn_group", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group)),
    ("MI210/uattn_group_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_group::uattn_group_slid)),
    ("MI210/split_kv_last", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_last::split_kv_last::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ParamIxWire(2), size(args, 1)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_last::split_kv_last::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), ParamIxWire(from + 2), size(args, 1)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_last::split_kv_last)),
    ("MI210/uattn_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_slid::uattn_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_slid::uattn_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_slid::uattn_slid)),
    ("MI210/split_kv_slid", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ParamIxWire(2), size(args, 1)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), ParamIxWire(from + 2), size(args, 1)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_slid)),
    ("MI210/split_kv_rows_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_rows_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_rows_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::attention_slid::split_kv_rows_slid)),
    ("MI210/kv_write", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::kv_write::kv_write::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::kv_write::kv_write::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::kv_write::kv_write)),
    ("MI210/kv_write_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::kv_write_slid::kv_write_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::kv_write_slid::kv_write_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::kv_write_slid::kv_write_slid)),
    ("MI210/pfx_fwd", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::prefix::pfx_fwd::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::prefix::pfx_fwd::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_mi210::contracts::paged::prefix::pfx_fwd)),
    ("MI210/rotary_qk", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::paged::rotary::rotary_qk::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::paged::rotary::rotary_qk::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::paged::rotary::rotary_qk)),
    ("MI210/attend_picture_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::attention::attend_picture_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::attention::attend_picture_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::attention::attend_picture_rows)),
    ("MI210/patches_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::patches_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::patches_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::patches_generated)),
    ("MI210/bias_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::bias_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::bias_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::bias_generated)),
    ("MI210/bias_gelu_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::bias_gelu_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::bias_gelu_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::bias_gelu_generated)),
    ("MI210/bias_add_layer_norm_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::bias_add_layer_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::bias_add_layer_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::bias_add_layer_norm_generated)),
    ("MI210/bias_add_table_layer_norm_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::bias_add_table_layer_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::bias_add_table_layer_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::bias_add_table_layer_norm_generated)),
    ("MI210/mean_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::mean_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::mean_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::mean_generated)),
    ("MI210/norm_plus_one_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::generated::norm_plus_one_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::generated::norm_plus_one_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::generated::norm_plus_one_generated)),
    ("MI210/picture_rows_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::joins::picture_rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::joins::picture_rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::joins::picture_rows_join)),
    ("MI210/patches_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::joins::patches_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::joins::patches_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::joins::patches_join)),
    ("MI210/matmul_picture", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::products::matmul_picture::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::products::matmul_picture::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::products::matmul_picture)),
    ("MI210/matmul_picture_of_part", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::products::matmul_picture_of_part::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::products::matmul_picture_of_part::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::products::matmul_picture_of_part)),
    ("MI210/matmul_picture_turned", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::picture::products::matmul_picture_turned::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::picture::products::matmul_picture_turned::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::picture::products::matmul_picture_turned)),
    ("MI210/store1_by_input", |row, args| {
        if !args.is_empty() {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::by_input::store1_by_input::variant(usize::try_from(row).ok()?, ))
    }, |_, row, _| proposed!(coral_kernel_mi210::contracts::products::by_input::store1_by_input::variant(usize::try_from(row).ok()?, )), || text!(coral_kernel_mi210::contracts::products::by_input::store1_by_input)),
    ("MI210/store2_by_input", |row, args| {
        if !args.is_empty() {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::by_input::store2_by_input::variant(usize::try_from(row).ok()?, ))
    }, |_, row, _| proposed!(coral_kernel_mi210::contracts::products::by_input::store2_by_input::variant(usize::try_from(row).ok()?, )), || text!(coral_kernel_mi210::contracts::products::by_input::store2_by_input)),
    ("MI210/store3_by_input", |row, args| {
        if !args.is_empty() {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::by_input::store3_by_input::variant(usize::try_from(row).ok()?, ))
    }, |_, row, _| proposed!(coral_kernel_mi210::contracts::products::by_input::store3_by_input::variant(usize::try_from(row).ok()?, )), || text!(coral_kernel_mi210::contracts::products::by_input::store3_by_input)),
    ("MI210/few_rows1_by_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::by_input::few_rows1_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::by_input::few_rows1_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::by_input::few_rows1_by_input)),
    ("MI210/few_rows3_by_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::by_input::few_rows3_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::by_input::few_rows3_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::by_input::few_rows3_by_input)),
    ("MI210/matmul1", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul1::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul1)),
    ("MI210/matmul2", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul2::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul2)),
    ("MI210/matmul3", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul3)),
    ("MI210/matmul1_by_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul1_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul1_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul1_by_input)),
    ("MI210/matmul2_by_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul2_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul2_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul2_by_input)),
    ("MI210/matmul3_by_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::matmul::matmul3_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::matmul::matmul3_by_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::matmul::matmul3_by_input)),
    ("MI210/skinny1", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::skinny::skinny1::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::skinny::skinny1::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_mi210::contracts::products::skinny::skinny1)),
    ("MI210/skinny2", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::skinny::skinny2::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::skinny::skinny2::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::skinny::skinny2)),
    ("MI210/skinny3", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::products::skinny::skinny3::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::products::skinny::skinny3::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::products::skinny::skinny3)),
    ("MI210/add_norm_split", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::add_norm::add_norm_split::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::add_norm::add_norm_split::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::add_norm::add_norm_split)),
    ("MI210/sum_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::collective::sum_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::collective::sum_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::collective::sum_join)),
    ("MI210/head_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::collective::head_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::collective::head_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_mi210::contracts::rows::collective::head_join)),
    ("MI210/word_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::collective::word_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::collective::word_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_mi210::contracts::rows::collective::word_join)),
    ("MI210/draft_word_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::collective::draft_word_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::collective::draft_word_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::collective::draft_word_join)),
    ("MI210/draft_head_input", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_input::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_input::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_input)),
    ("MI210/draft_head_start", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_start::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_start::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_start)),
    ("MI210/draft_start_rows", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::draft_head::draft_start_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::draft_head::draft_start_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_mi210::contracts::rows::draft_head::draft_start_rows)),
    ("MI210/rotary_k", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::draft_head::rotary_k::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::draft_head::rotary_k::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::draft_head::rotary_k)),
    ("MI210/draft_head_pick", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_pick::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_pick::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::draft_head::draft_head_pick)),
    ("MI210/embed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::embed::embed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::embed::embed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::embed::embed)),
    ("MI210/embed_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::embed::embed_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::embed::embed_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::embed::embed_rows)),
    ("MI210/embed_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_auxiliary)),
    ("MI210/embed_none_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_none_auxiliary)),
    ("MI210/scale_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::embed_scaled::scale_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::embed_scaled::scale_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::embed_scaled::scale_rows)),
    ("MI210/feed", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::feed_token::feed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::feed_token::feed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_mi210::contracts::rows::feed_token::feed)),
    ("MI210/gated_act", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::gated_act::gated_act::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::gated_act::gated_act::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::gated_act::gated_act)),
    ("MI210/gated_gelu", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::gated_gelu::gated_gelu::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::gated_gelu::gated_gelu::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::gated_gelu::gated_gelu)),
    ("MI210/head_rows", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::head_rows::head_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::head_rows::head_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_mi210::contracts::rows::head_rows::head_rows)),
    ("MI210/norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::norm::norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::norm::norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::norm::norm)),
    ("MI210/norm_of_add_norm_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::norm_generated::norm_of_add_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::norm_generated::norm_of_add_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::norm_generated::norm_of_add_norm_generated)),
    ("MI210/norm_add_norm_add_norm_generated", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::norm_generated::norm_add_norm_add_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::norm_generated::norm_add_norm_add_norm_generated::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::norm_generated::norm_add_norm_add_norm_generated)),
    ("MI210/norm_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::norm_plus_one::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::norm_plus_one::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::norm_plus_one::norm_plus_one)),
    ("MI210/rope", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::rope_rows::rope::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::rope_rows::rope::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::rope_rows::rope)),
    ("MI210/rotary_normed_qk", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::rotary_normed::rotary_normed_qk::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::rotary_normed::rotary_normed_qk::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_mi210::contracts::rows::rotary_normed::rotary_normed_qk)),
    ("MI210/sampler", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_mi210::contracts::rows::sample::sampler::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_mi210::contracts::rows::sample::sampler::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_mi210::contracts::rows::sample::sampler)),
    ("TPU/dealt_embed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_embed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_embed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_embed)),
    ("TPU/dealt_angles", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_angles::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_angles::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_angles)),
    ("TPU/dealt_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_norm)),
    ("TPU/dealt_add", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_add::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_add::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_add)),
    ("TPU/dealt_product", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_product::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_product::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_product)),
    ("TPU/dealt_latent_in", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::dealt::dealt_latent_in)),
    ("TPU/dealt_attend", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_attend::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_attend::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::dealt::dealt_attend)),
    ("TPU/dealt_experts", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_experts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_experts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_experts)),
    ("TPU/dealt_picked_head", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_picked_head::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_picked_head::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_picked_head)),
    ("TPU/dealt_picked_head_greedy", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_picked_head_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_picked_head_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_picked_head_greedy)),
    ("TPU/dealt_products", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_products::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_products::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_products)),
    ("TPU/dealt_products_summed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_products_summed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_products_summed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_products_summed)),
    ("TPU/dealt_routes", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_routes::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_routes::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_routes)),
    ("TPU/dealt_head", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_head::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_head::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_head)),
    ("TPU/dealt_head_greedy", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_head_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_head_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_head_greedy)),
    ("TPU/dealt_last_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::dealt::dealt_last_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::dealt::dealt_last_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::dealt::dealt_last_norm)),
    ("TPU/all_norm_queries", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_norm_queries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_norm_queries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_norm_queries)),
    ("TPU/all_turn_first", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_turn_first::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_turn_first::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_turn_first)),
    ("TPU/all_cut_gates", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_cut_gates::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_cut_gates::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_cut_gates)),
    ("TPU/all_attention_gate", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_attention_gate::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_attention_gate::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_attention_gate)),
    ("TPU/all_keep_own_head", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_keep_own_head::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_keep_own_head::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_keep_own_head)),
    ("TPU/all_attend_own_heads", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::attention::all_attend_own_heads::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::attention::all_attend_own_heads::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::attention::all_attend_own_heads)),
    ("TPU/all_products_in_codes", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::coded::all_products_in_codes::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::coded::all_products_in_codes::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::coded::all_products_in_codes)),
    ("TPU/all_norms_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::dense::all_norms_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::dense::all_norms_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::dense::all_norms_plus_one)),
    ("TPU/all_picked_heads_once_plus_one", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_once_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_once_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_once_plus_one)),
    ("TPU/all_picked_heads_greedy_plus_one", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_greedy_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_greedy_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_greedy_plus_one)),
    ("TPU/all_picked_heads_plus_one", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::dense::all_picked_heads_plus_one)),
    ("TPU/all_routes", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::experts::all_routes::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::experts::all_routes::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::experts::all_routes)),
    ("TPU/all_experts", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::experts::all_experts::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::experts::all_experts::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::experts::all_experts)),
    ("TPU/all_experts_shared", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::experts::all_experts_shared::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::experts::all_experts_shared::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::experts::all_experts_shared)),
    ("TPU/all_latent_in", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::latent::all_latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::latent::all_latent_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::latent::all_latent_in)),
    ("TPU/all_attend_latent", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::latent::all_attend_latent::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::latent::all_attend_latent::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::latent::all_attend_latent)),
    ("TPU/all_picture_patches", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_patches::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_patches::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_patches)),
    ("TPU/all_picture_products", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_products::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_products::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_products)),
    ("TPU/all_picture_biases", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biases::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biases::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biases)),
    ("TPU/all_picture_biased_positions", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_positions::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_positions::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_positions)),
    ("TPU/all_picture_biased_sums", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_sums::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_sums::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_biased_sums)),
    ("TPU/all_picture_layer_norms", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_layer_norms::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_layer_norms::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_layer_norms)),
    ("TPU/all_picture_attends", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_attends::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_attends::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_attends)),
    ("TPU/all_picture_gelus", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_gelus::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_gelus::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_gelus)),
    ("TPU/all_picture_means", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_means::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_means::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_means)),
    ("TPU/all_picture_norms_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_norms_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_norms_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_norms_plus_one)),
    ("TPU/all_picture_projections", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture::all_picture_projections::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture::all_picture_projections::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture::all_picture_projections)),
    ("TPU/all_picture_patches_cut", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_patches_cut::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_patches_cut::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_patches_cut)),
    ("TPU/all_picture_biases_joined", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_biases_joined::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_biases_joined::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_biases_joined)),
    ("TPU/all_picture_layer_norms_joined", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_layer_norms_joined::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_layer_norms_joined::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_layer_norms_joined)),
    ("TPU/all_picture_attends_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_attends_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_attends_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::picture_cut::all_picture_attends_rows)),
    ("TPU/all_embeds_none_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_none_auxiliary)),
    ("TPU/all_embeds_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_embeds_auxiliary)),
    ("TPU/all_attend_group", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group)),
    ("TPU/all_attend_group_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_attend_group_slid)),
    ("TPU/all_picture_projections_kept", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_picture_projections_kept::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_picture_projections_kept::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_picture_projections_kept)),
    ("TPU/all_heads_greedy_unfed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_heads_greedy_unfed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_heads_greedy_unfed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_heads_greedy_unfed)),
    ("TPU/all_picked_heads_greedy_unfed_plus_one", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::pictures::all_picked_heads_greedy_unfed_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::pictures::all_picked_heads_greedy_unfed_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::pictures::all_picked_heads_greedy_unfed_plus_one)),
    ("TPU/all_head_norms", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::recurrent::all_head_norms::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::recurrent::all_head_norms::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::recurrent::all_head_norms)),
    ("TPU/all_attend_window", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window)),
    ("TPU/all_attend_window_groups", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window_groups::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window_groups::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_window_groups)),
    ("TPU/all_attend_entries", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries)),
    ("TPU/all_attend_entries_groups", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries_groups::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries_groups::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_entries_groups)),
    ("TPU/all_attend_taken_entries", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries)),
    ("TPU/all_attend_taken_entries_groups", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries_groups::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries_groups::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_attention::all_attend_taken_entries_groups)),
    ("TPU/all_entry_rows", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows)),
    ("TPU/all_entry_rows_of_128", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows_of_128::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows_of_128::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_entries::all_entry_rows_of_128)),
    ("TPU/all_index_entry_rows", |row, args| {
        if args.len() != 4 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_entries::all_index_entry_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), size(args, 3)?, ParamIxWire(4), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_entries::all_index_entry_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), size(args, 3)?, ParamIxWire(from + 4), )), || text!(coral_kernel_tpu::contracts::ranks::v4_entries::all_index_entry_rows)),
    ("TPU/all_embeds_of_one_table", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_embeds_of_one_table::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_embeds_of_one_table::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_embeds_of_one_table)),
    ("TPU/all_norms_of_one_weight", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_norms_of_one_weight::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_norms_of_one_weight::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_norms_of_one_weight)),
    ("TPU/all_copies", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_copies::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_copies::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_copies)),
    ("TPU/all_mix_in", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_in)),
    ("TPU/all_mix_out_in", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out_in::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out_in::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out_in)),
    ("TPU/all_mix_out", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_out)),
    ("TPU/all_mix_last", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_last::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_last::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_mix_last)),
    ("TPU/all_rounded_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_rounded_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_rounded_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_rounded_rows)),
    ("TPU/all_raw_products", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products)),
    ("TPU/all_raw_products_of_own", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products_of_own::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products_of_own::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_raw_products_of_own)),
    ("TPU/all_products_in_codes_summed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_products_in_codes_summed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_products_in_codes_summed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_products_in_codes_summed)),
    ("TPU/all_grouped_products", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_grouped_products::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_grouped_products::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_grouped_products)),
    ("TPU/all_queries", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_queries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_queries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_queries)),
    ("TPU/all_turned_back", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_turned_back::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_turned_back::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_turned_back)),
    ("TPU/all_routes_biased", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_biased::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_biased::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_biased)),
    ("TPU/all_routes_named", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_named::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_named::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_routes_named)),
    ("TPU/all_cut_gates_mul", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_cut_gates_mul::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_cut_gates_mul::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_cut_gates_mul)),
    ("TPU/all_experts_and_product", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_rows::all_experts_and_product::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_rows::all_experts_and_product::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::v4_rows::all_experts_and_product)),
    ("TPU/all_choices_of_entries", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_search::all_choices_of_entries::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_search::all_choices_of_entries::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_search::all_choices_of_entries)),
    ("TPU/all_window_rows", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_stores::all_window_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_stores::all_window_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_stores::all_window_rows)),
    ("TPU/all_raw_rows", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows)),
    ("TPU/all_raw_rows_of_two", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows_of_two::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows_of_two::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::v4_stores::all_raw_rows_of_two)),
    ("TPU/all_embeds_by_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_by_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_by_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_by_rows)),
    ("TPU/all_embeds_fed_by_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_fed_by_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_fed_by_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_embeds_fed_by_rows)),
    ("TPU/all_scales", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_scales::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_scales::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_scales)),
    ("TPU/all_norms_of_heads", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_norms_of_heads::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_norms_of_heads::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_norms_of_heads)),
    ("TPU/all_gelu_gates", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_gelu_gates::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_gelu_gates::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_gelu_gates)),
    ("TPU/all_attend_scaled", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_scaled::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_scaled::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_scaled)),
    ("TPU/all_keep_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_keep_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_keep_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_keep_slid)),
    ("TPU/all_attend_slid", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_slid::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_slid::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::windowed::all_attend_slid)),
    ("TPU/all_products_summed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_products_summed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_products_summed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_products_summed)),
    ("TPU/all_products", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_products::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_products::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_products)),
    ("TPU/all_embeds", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_embeds::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_embeds::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_embeds)),
    ("TPU/all_angles", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_angles::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_angles::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_angles)),
    ("TPU/all_norms", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_norms::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_norms::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_norms)),
    ("TPU/all_adds", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_adds::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_adds::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_adds)),
    ("TPU/all_turn", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_turn::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_turn::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_turn)),
    ("TPU/all_gate", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_gate::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_gate::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_gate)),
    ("TPU/all_keep", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_keep::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_keep::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::all_keep)),
    ("TPU/all_attend", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_attend::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_attend::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_kernel_tpu::contracts::ranks::all_attend)),
    ("TPU/all_heads_sampled", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_heads_sampled::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_heads_sampled::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_heads_sampled)),
    ("TPU/all_picked_heads_sampled", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_picked_heads_sampled::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_picked_heads_sampled::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_picked_heads_sampled)),
    ("TPU/all_feeds_once", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_feeds_once::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_feeds_once::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_feeds_once)),
    ("TPU/all_embeds_fed", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_embeds_fed::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_embeds_fed::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_embeds_fed)),
    ("TPU/all_heads_once", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_heads_once::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_heads_once::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_heads_once)),
    ("TPU/all_heads_greedy", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_heads_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_heads_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_heads_greedy)),
    ("TPU/all_picked_heads_once", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_picked_heads_once::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_picked_heads_once::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_picked_heads_once)),
    ("TPU/all_picked_heads_greedy", |row, args| {
        if args.len() != 2 {
            return None;
        }
        said!(coral_kernel_tpu::contracts::ranks::all_picked_heads_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ))
    }, |from, row, args| proposed!(coral_kernel_tpu::contracts::ranks::all_picked_heads_greedy::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, )), || text!(coral_kernel_tpu::contracts::ranks::all_picked_heads_greedy)),
    ("CPU/embed_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::contracts::embed_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::contracts::embed_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::contracts::embed_auxiliary)),
    ("CPU/embed_none_auxiliary", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::contracts::embed_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::contracts::embed_none_auxiliary::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::contracts::embed_none_auxiliary)),
    ("CPU/attend_whole", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::contracts::attend_whole::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::contracts::attend_whole::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_cpu_kernels::aux_inputs::contracts::attend_whole)),
    ("CPU/attend_window", |row, args| {
        if args.len() != 3 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::contracts::attend_window::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ParamIxWire(1), size(args, 1)?, ParamIxWire(2), size(args, 2)?, ParamIxWire(3), ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::contracts::attend_window::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, ParamIxWire(from + 1), size(args, 1)?, ParamIxWire(from + 2), size(args, 2)?, ParamIxWire(from + 3), )), || text!(coral_cpu_kernels::aux_inputs::contracts::attend_window)),
    ("CPU/patches_of", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::patches_of::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::patches_of::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::patches_of)),
    ("CPU/product", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::product::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::product::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::product)),
    ("CPU/product_turned", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::product_turned::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::product_turned::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::product_turned)),
    ("CPU/bias", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::bias::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::bias::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::bias)),
    ("CPU/bias_gelu", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::bias_gelu::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::bias_gelu::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::bias_gelu)),
    ("CPU/add_layer_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::add_layer_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::add_layer_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::add_layer_norm)),
    ("CPU/add_table_layer_norm", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::add_table_layer_norm::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::add_table_layer_norm::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::add_table_layer_norm)),
    ("CPU/attend_picture", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::attend_picture::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::attend_picture::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::attend_picture)),
    ("CPU/attend_picture_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::attend_picture_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::attend_picture_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::attend_picture_rows)),
    ("CPU/product_of_rows", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::product_of_rows::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::product_of_rows::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::product_of_rows)),
    ("CPU/patches_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::patches_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::patches_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::patches_join)),
    ("CPU/rows_join", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::rows_join::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::rows_join)),
    ("CPU/mean", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::mean::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::mean::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::mean)),
    ("CPU/norm_plus_one", |row, args| {
        if args.len() != 1 {
            return None;
        }
        said!(coral_cpu_kernels::aux_inputs::encoder::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(0), size(args, 0)?, ))
    }, |from, row, args| proposed!(coral_cpu_kernels::aux_inputs::encoder::norm_plus_one::variant(usize::try_from(row).ok()?, ParamIxWire(from), size(args, 0)?, )), || text!(coral_cpu_kernels::aux_inputs::encoder::norm_plus_one)),
];
