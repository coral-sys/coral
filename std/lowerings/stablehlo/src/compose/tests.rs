//! Units whose contracts are written by hand, run with numbers, and each refusal by its reason.
mod attended;
mod attention;
mod block_entries;
mod by_hand;
mod checked;
mod checked_bytes;
mod checked_carried;
mod checked_choice;
mod checked_experts;
mod checked_facts;
mod checked_storing;
mod checked_storing_heads;
mod checked_words;
mod closed;
mod closing;
mod coded_output;
mod eight_chips;
mod entries_port;
mod cut_picture;
mod experts;
mod feed_word;
mod filled_rows;
mod for_some;
mod for_some_joined;
mod half_form;
mod kept_own_entries;
mod kept_checked;
mod kept_own_rows;
mod kept_rows;
mod gemma;
mod kept_read;
mod kept_pictures;
mod latent;
mod left;
mod merged;
mod merged_layer;
mod merged_ranks;
mod more_rows_than_window;
mod moves;
mod noted_nodes;
mod one_closed_table;
mod one_row;
mod own_copies;
mod own_rows;
mod paged;
mod paged_window;
mod part_scores;
mod shared_out;
mod short_window;
mod pictures_said;
mod places;
mod ranks;
mod raw_entry;
mod recurrent;
mod refusals;
mod rows;
mod scaled;
mod scaled_exchanged;
mod scaled_groups;
mod search;
mod shared_block;
mod stores;
mod tiled;
mod together;
mod unread_experts;
mod v4_ends;
mod weight_copies;
mod window;
mod window_own_rows;
mod windowed_step;

use crate::cases::{write_case, OnChips};
use crate::ir::Module;

/// Case `name` of a module on one chip.
fn case(name: &str, module: &Module, inputs: &[Vec<f64>], outputs: &[Vec<f64>], tolerance: f64) {
    let one = |all: &[Vec<f64>]| {
        all.iter()
            .map(|x| vec![x.clone()])
            .collect::<Vec<OnChips>>()
    };
    write_case(name, module, &one(inputs), &one(outputs), tolerance);
}

/// Arrays that every chip of `chips` has whole.
fn on_all(chips: u64, all: &[Vec<f64>]) -> Vec<OnChips> {
    let each = |x: &Vec<f64>| vec![x.clone(); chips as usize];
    all.iter().map(each).collect()
}

/// `n` whole numbers from -9 to 9, no two neighbours the same, which bf16 has exactly. Another
/// `seed` gives others.
fn numbers(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + seed * 11) % 19) as f64 - 9.0)
        .collect()
}

/// Row `t` of `x`, whose rows have `width` numbers.
fn row(x: &[f64], width: usize, t: usize) -> &[f64] {
    &x[t * width..(t + 1) * width]
}

/// The bits of numbers that bf16 has exactly.
fn bf16_bits(x: &[f64]) -> Vec<f64> {
    let bits = |v: &f64| (*v as f32).to_bits();
    x.iter().map(|v| f64::from(bits(v) >> 16)).collect()
}

/// Any 16 bits: every fourth a bf16 NaN with a payload, every fourth a denormal, the others as they
/// come.
fn any_bits(n: usize) -> Vec<f64> {
    let one = |i: usize| {
        let h = (i as u16 + 1).wrapping_mul(40_503);
        match i % 4 {
            0 => 0x7f81 | h & 0x803f,
            1 => 1 | h & 0x807f,
            _ => h,
        }
    };
    (0..n).map(|i| f64::from(one(i))).collect()
}
