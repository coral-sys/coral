//! **Whose tokens a recurrent state has seen, in the servers of Qwen3.6 on one fake H100**
//! ([`states_are_their_own_chats`]): the load of `chats_again.rs`, whose later questions go on from
//! kept states, with bodies for the kernels around the state.
//!
//! No kernel computes a state here. These do the part of their work that decides whose it is, on
//! the fake GPU's memory. A state says how many tokens it has seen, and a sum that hangs on each of
//! them and on their order:
//! - the embedding notes the token of each row;
//! - `state_unit_init` brings the state that a request reads to the unit that it writes, or clears
//!   that one;
//! - the memory's step of one token, and the one over a prompt, count their tokens into the unit
//!   written;
//! - the one over draft tokens leaves a state behind each row, in the unit that the row's table
//!   names.
//!
//! Each counting is said on standard error: `STATE`, where the store of its layer lies, the unit
//! read and the one written, the place in the row of draft tokens, the tokens, and the count and
//! the sum before and behind them. The client knows each chat's tokens, so it knows the sum of
//! every beginning. Asked of each step: the state that it goes on from is a beginning of a chat's
//! tokens, and the one that it leaves is a longer one of the same. A state of another chat, one
//! that is too old, one written over while somebody could still go on from it, and one behind a
//! draft token that did not stay all fail that.
//!
//! The convolution before the memory keeps a state too, its last three inputs, in units of the same
//! numbers in a store of its own. With [`install_convolution`] its kernels do the same there, in
//! lines `CONV`, and each has to fit as those of the memory do. A server with speculative decoding
//! lays the convolution's states another way, and is not asked for them.
//!
//! The layer that attends keeps keys in pages. With [`install_pages`] the kernel that writes them
//! writes the token of each row, and its place, into the row's keys and values on the GPU itself,
//! so they go wherever a copy of the page goes, and each attention goes through the page table that
//! it is given, over every place that the request has with this step, and sums the tokens that it
//! finds there, in lines `KEYS`: another chat's page, a page too early or too late, and one that
//! nobody wrote are other tokens. The places by which the keys are turned are asked too: a step's
//! first row has the place behind the tokens that were there.
//!
//! The convolution over a prompt takes the rows of a request by a list of blocks: each row has to
//! stand in one block of it. Each recurrent layer has stores of its own, and each store is looked
//! at by itself.
//!
//! **The network that proposes tokens has pages of its own**, and with [`install_pages`] its rows
//! are asked too. Its row at a place is made of the token after that place, so there it has to say
//! the token that the model's own page says one place on. The first pass behind a step reads every
//! row that was there before it, and where one says another token, or none, the draft tokens of
//! that request are wrong ones ([`sampler::looked`]). At the last place of a page it has to say
//! [`BEHIND_A_PAGE`]. Rows before the first one that the pass names for a request are not read:
//! they may be another chat's. Each look is a line `DRAFTS`: the request's place in the step, the
//! places before it, whether a copy out of the host's memory wrote one of them, whether all that
//! were read are right, the first place read, and the first one that is the chat's own.
//!
//! What it does not show: that a kernel computes the right numbers.
use crate::chats_again::{
    goes_on_unheard, none_refused, rows_of_answers, text, went, ALIKE_AT_ONCE, HANG_UP,
    SAYS_ITS_ANSWERS,
};
use crate::kept_places::{
    self, goes_on_from, goes_on_in, more, read_row, spoiled, takes, write_row, write_row_of,
    written, Kind, Said,
};
use crate::sampler;
use coral_ffi_fakes::bodies::{give_body, read, write, Launched};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Error;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

#[path = "drafter_keeps.rs"]
#[allow(dead_code, reason = "a server without a draft model has no passes")]
pub mod keeps;

/// The heads of the memory, each a part of what `state_unit_init` brings; it brings the
/// convolution's units too, in fewer parts.
const HEADS: u32 = 32;
/// The bytes of a unit: as many heads of 128 by 128 numbers of four bytes.
const UNIT: u64 = Kind::Memory.bytes();
/// The parts of what `state_unit_init` brings for the convolution, and the bytes of its unit: three
/// rows of 8,192 numbers of two bytes.
const CONV_PARTS: u32 = 12;
const CONV_UNIT: u64 = Kind::Convolution.bytes();
/// The rows of a block of the convolution over a prompt.
const BLOCK: usize = 8;
/// The rows of the model's table of tokens: the kernel that reads them also gathers other rows,
/// from tables of another size.
const VOCAB: u64 = 248_320;

/// The kernels, by their symbols.
/// What the draft model starts each of its passes with.
const PASS: &str = "q_mtp_in";
const BRING: &str = "coral_state_unit_init";
const STEP: &str = "fused_recurrent_gated_delta_rule_packed_decode_kernel";
const PROMPT: &str = "kernel_cutlass_kernel_flashinfergdn_kernelsdelta_rule_dsldelta_rule_sm90_FullyFusedDeltaRuleSm90_object_at__tensorptrf32gmemalign16o1_tensorptrf32gmemalign16o1_CopyAtom_ThrID10_TVLayoutSr_0";
const CONV_STEP: &str = "_causal_conv1d_update_kernel";
const CONV_PROMPT: &str = "_causal_conv1d_fwd_kernel";
const WRITE: &str = "_ZN4vllm30reshape_and_cache_flash_kernelI13__nv_bfloat16S1_LNS_18Fp8KVCacheDataTypeE0EEEvPKT_S5_PT0_S7_PKlllllliiiPKfSB_i";
/// The attention of a step of one token a request, and that over a prompt.
const ATTEND_STEP: &str = "kernel_unified_attention";
const ATTEND_PROMPT: &str = "_ZN7cutlass13device_kernelIN5flash20enable_sm90_or_laterINS1_16FlashAttnFwdSm90INS1_25CollectiveMainloopFwdSm90ILi2EN4cute5tupleIJNS5_1CILi1EEES8_S8_EEENS6_IJNS7_ILi128EEENS7_ILi80EEENS7_ILi256EEEEEELi256ENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0ELb0ELb1ELb1ELb0ELb0ELb0ELb1ELb1ELb1ELb1ELb0ESE_Li1EEENS1_21CollectiveEpilogueFwdINS6_IJSA_SC_SB_EEES9_SE_SG_Li256ELb1ELb1ELb1ELb0ELi1EEENS1_36VarlenDynamicPersistentTileSchedulerILi128ELi80ELi256ELi128ELb1ELb1ELb1ELb1ELb0ELb1EEEEEEEEEvNT_6ParamsE";
const TABLES: &str = "coral_gdn_guess_tables";
/// The one over draft tokens, with a head of the state in one part, in two and in four: up to two
/// requests take the last, up to four the second.
const DELTA_BUILDS: [&str; 3] = [
    "_ZN50_GLOBAL__N__1da24e87_26_fused_gdn_decode_kernel_cu31gdn_decode_post_conv_mtp_kernelIfLi2ELb0ELi1EEEvPK13__nv_bfloat16S3_S3_PKfPKvPKiS9_S9_PT_S3_S7_PS1_iiiibffNS_16GdnDecodeStridesE",
    "_ZN50_GLOBAL__N__1da24e87_26_fused_gdn_decode_kernel_cu31gdn_decode_post_conv_mtp_kernelIfLi2ELb0ELi2EEEvPK13__nv_bfloat16S3_S3_PKfPKvPKiS9_S9_PT_S3_S7_PS1_iiiibffNS_16GdnDecodeStridesE",
    "_ZN50_GLOBAL__N__1da24e87_26_fused_gdn_decode_kernel_cu31gdn_decode_post_conv_mtp_kernelIfLi2ELb0ELi4EEEvPK13__nv_bfloat16S3_S3_PKfPKvPKiS9_S9_PT_S3_S7_PS1_iiiibffNS_16GdnDecodeStridesE",
];

/// The arguments of [`PROMPT`]: the store and the units written, each the first word of a struct,
/// where the runs start, and one more than the runs.
const STORE: usize = 10;
const WRITTEN: usize = 12;
const STARTS: usize = 15;
const RUNS: usize = 21;

/// The rows that a request may have in a step over draft tokens, and its places in the table of
/// that step: the units that its rows write, and the one that it reads.
const ROWS: usize = 9;
const PLACES: usize = ROWS + 1;

/// The token of each row, from the last launch that read the model's table.
static TOKENS: Mutex<Vec<i32>> = Mutex::new(vec![]);
/// The unit that each request reads, by the one that it writes, from the launches of this step that
/// brought units. 0: none. A step of running requests alone brings none: each goes on in its own
/// unit.
static FROM: Mutex<BTreeMap<i32, i32>> = Mutex::new(BTreeMap::new());

/// The rows of a page, and the entries of a request in the page table.
const PAGE: usize = kept_places::ROWS;
const TABLE_ROW: u64 = 4_096;
/// Where the argument of [`ATTEND_PROMPT`] has the page table, the starts of the requests' rows,
/// their lengths, the first place that each request looks at (null: all from the start on), and how
/// many requests there are.
const PROMPT_AT: [usize; 5] = [408, 1_904, 1_936, 1_944, 2_492];

/// Where the keys and the values of the pages lie, from the last launch that wrote some.
static KEYS_AT: Mutex<[u64; 2]> = Mutex::new([0; 2]);
/// The same of the draft model.
static DRAFT_STORES: Mutex<[u64; 2]> = Mutex::new([0; 2]);
/// The passes after this step so far, and the token of each row of the last one.
static PASSES: Mutex<(usize, Vec<i32>)> = Mutex::new((0, vec![]));
/// What each unit was brought from in this step: the unit read, who had written that one, and what
/// it had seen.
type Brought = (i32, String, Said);
static BROUGHT: Mutex<BTreeMap<(Kind, i32), Brought>> = Mutex::new(BTreeMap::new());
/// The place by which each row was turned, from the last launch that did.
static PLACES_OF: Mutex<Vec<i64>> = Mutex::new(vec![]);

/// A store of states: what its lines begin with, where it lies, and the bytes of a unit.
#[derive(Clone, Copy)]
struct Store(&'static str, u64, u64);

/// That of the memory, and that of the convolution.
fn memory(pool: u64) -> Store {
    Store(STATES, pool, UNIT)
}
fn convolution(pool: u64) -> Store {
    Store(CONVS, pool, CONV_UNIT)
}
fn kind(Store(name, ..): Store) -> Kind {
    if name == CONVS {
        Kind::Convolution
    } else {
        Kind::Memory
    }
}
const KEYS: &str = "KEYS";
pub const STATES: &str = "STATE";
const CONVS: &str = "CONV";

/// Gives the kernels their bodies, in the server's process.
pub fn install() {
    sampler::beside_gather(embed);
    give_body(BRING, bring);
    give_body(STEP, step);
    give_body(PROMPT, prompt);
    give_body(TABLES, tables);
    for build in DELTA_BUILDS {
        give_body(build, follow_drafts);
    }
}

/// The kernels of the convolution too, for a server without speculative decoding.
#[allow(
    dead_code,
    reason = "a server with speculative decoding lays them another way"
)]
pub fn install_convolution() {
    give_body(CONV_STEP, conv_step);
    give_body(CONV_PROMPT, conv_prompt);
}

/// The kernels of the layer that attends too.
#[allow(dead_code, reason = "for the servers whose copies are looked at")]
pub fn install_pages() {
    give_body(PASS, pass);
    keeps::install();
    sampler::beside_turn(rotate);
    give_body(WRITE, write_keys);
    give_body(ATTEND_STEP, attend_step);
    give_body(ATTEND_PROMPT, attend_prompt);
}

/// `tag, tag, tag, tag, ids, ..`, a block a row: the token behind the row's place.
fn pass(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let tokens = i32s(l, argument(l, 4)?, n)?;
    let mut p = PASSES.lock().map_err(|_| "a body panicked")?;
    if p.0 == 0 {
        kept_places::pass_begins();
    }
    keeps::begins()?;
    *p = (p.0 + 1, tokens);
    Ok(())
}

fn i64s(l: &Launched<'_>, at: u64, n: usize) -> Result<Vec<i64>, String> {
    let bytes = read(l.device, at, 8 * n)?;
    Ok(bytes
        .chunks_exact(8)
        .filter_map(|b| b.first_chunk::<8>())
        .map(|b| i64::from_le_bytes(*b))
        .collect())
}

/// `.., positions` as argument 8, in blocks by row.
fn rotate(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    *PLACES_OF.lock().map_err(|_| "a body panicked")? = i64s(l, argument(l, 8)?, n)?;
    Ok(())
}

/// `key, value, key_cache, value_cache, slot_mapping, ..`, a block a row; one whose slot is below 0
/// writes nothing.
fn write_keys(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let places = PLACES_OF.lock().map_err(|_| "a body panicked")?;
    let stores = [argument(l, 2)?, argument(l, 3)?];
    let passes = PASSES.lock().map_err(|_| "a body panicked")?;
    if passes.0 > 0 {
        *DRAFT_STORES.lock().map_err(|_| "a body panicked")? = stores;
        let step = TOKENS.lock().map_err(|_| "a body panicked")?;
        let mut all = vec![];
        for (row, slot) in i64s(l, argument(l, 4)?, n)?.into_iter().enumerate() {
            let Ok(slot) = u64::try_from(slot) else {
                continue;
            };
            let (token, place) = passes
                .1
                .get(row)
                .zip(places.get(row))
                .ok_or(format!("row {row} of a pass has no token"))?;
            let token = if passes.0 == 1 && (slot + 1) % PAGE as u64 == 0 {
                keeps::at_a_page_end(row, *token, &step, &places)
            } else {
                *token
            };
            all.push(keeps::Row {
                slot,
                token,
                place: *place,
            });
        }
        for row in keeps::writes(stores, &step, all)? {
            let said = (row.token, row.place);
            write_row_of(Kind::Drafts, l.device, stores, row.slot, said)?;
        }
        return Ok(());
    }
    let tokens = TOKENS.lock().map_err(|_| "a body panicked")?;
    *KEYS_AT.lock().map_err(|_| "a body panicked")? = stores;
    for (row, slot) in i64s(l, argument(l, 4)?, n)?.into_iter().enumerate() {
        // Below 0: the row writes nothing.
        let Ok(slot) = u64::try_from(slot) else {
            continue;
        };
        let (token, place) = tokens
            .get(row)
            .zip(places.get(row))
            .ok_or(format!("row {row} has no token or no place"))?;
        write_row(l.device, stores, slot, *token, *place)?;
    }
    Ok(())
}

/// The page table is argument 4, the lengths 5, the starts 22 and the number of requests 23.
fn attend_step(l: &Launched<'_>) -> Result<(), String> {
    let n = l
        .args
        .get(23)
        .and_then(|a| a.first_chunk::<4>())
        .ok_or("no number of requests")?;
    attended(
        l,
        (argument(l, 4)?, argument(l, 22)?, argument(l, 5)?, 0),
        i32::from_le_bytes(*n),
    )
}

/// One struct.
fn attend_prompt(l: &Launched<'_>) -> Result<(), String> {
    let all: &[u8] = l.args.first().ok_or("no argument")?;
    let [table, starts, lens, from, n] = PROMPT_AT;
    let word = |i: usize| {
        all.get(i..)
            .and_then(|b| b.first_chunk::<8>())
            .map(|b| u64::from_le_bytes(*b))
            .ok_or("a short struct")
    };
    let n = all
        .get(n..)
        .and_then(|b| b.first_chunk::<4>())
        .ok_or("a short struct")?;
    attended(
        l,
        (word(table)?, word(starts)?, word(lens)?, word(from)?),
        i32::from_le_bytes(*n),
    )
}

/// Each request with rows, through its own row of the page table: the tokens before this step, and
/// with it.
fn attended(
    l: &Launched<'_>,
    (table, starts, lens, hidden): (u64, u64, u64, u64),
    n: i32,
) -> Result<(), String> {
    let n = usize::try_from(n).map_err(|e| e.to_string())?;
    let (starts, lens) = (i32s(l, starts, n + 1)?, i32s(l, lens, n)?);
    if PASSES.lock().map_err(|_| "a body panicked")?.0 > 0 {
        let rows = usize::try_from(starts[n]).map_err(|e| e.to_string())?;
        let first = keeps::attends(rows)?;
        if keeps::wrote_none()? {
            keeps::reads(rows_of_pass(l, table, (&starts, &lens))?)?;
        }
        // A later pass reads the rows of the first that attends again, and beside them what the
        // pass before made of a draft token.
        if !first {
            return Ok(());
        }
        // Without a table of them the network would look at every row of its pages.
        let own = if hidden == 0 {
            vec![0; n]
        } else {
            i32s(l, hidden, n)?
        };
        return drafts_from(l, table, (&starts, &lens, &own));
    }
    if hidden != 0 {
        return Err("a step of the model hides rows of its own chat".to_string());
    }
    let stores = *KEYS_AT.lock().map_err(|_| "a body panicked")?;
    let places = PLACES_OF.lock().map_err(|_| "a body panicked")?;
    for r in 0..n {
        let [first, end, len] =
            [starts[r], starts[r + 1], lens[r]].map(|x| usize::try_from(x).unwrap_or(0));
        if first >= end {
            continue;
        }
        let old = len
            .checked_sub(end - first)
            .ok_or(format!("request {r}: {len} places, {} rows", end - first))?;
        let pages = i32s(l, table + 4 * TABLE_ROW * r as u64, len.div_ceil(PAGE))?;
        keeps::began(&pages[old / PAGE..], old)?;
        let (mut state, mut page) = ((0, 0), (0, 0));
        let mut before = state;
        let mut from = String::new();
        for place in 0..len {
            if place == old {
                before = state;
            }
            let number = u32::try_from(pages[place / PAGE]).map_err(|e| e.to_string())?;
            if place < old && place % PAGE == 0 {
                // Asked before the page is read: a copy that this step stands after moves its bytes
                // then.
                from = kept_places::writer(Kind::Page, stores[0], number);
            }
            // No token is below 0, so a row that nobody wrote is another token.
            let token = read_row(
                l.device,
                stores,
                u64::from(number) * PAGE as u64 + (place % PAGE) as u64,
                place,
            )?;
            state = more(state, token);
            // Of each page the rows that were there before this step, by themselves.
            page = more(if place % PAGE == 0 { (0, 0) } else { page }, token);
            if place < old && (place + 1 == old || place % PAGE == PAGE - 1) {
                goes_on_from(
                    Kind::Page,
                    first,
                    (place / PAGE, pages[place / PAGE]),
                    &from,
                    page,
                );
            }
        }
        takes(
            first,
            old,
            tokens(first, end)?.into_iter().fold((0, 0), more),
        );
        eprintln!(
            "{KEYS} 0 {} {} 0 {} {} {} {} {}",
            pages[0],
            pages[pages.len() - 1],
            end - first,
            before.0,
            before.1,
            state.0,
            state.1
        );
        for (row, place) in (first..end).zip(old..) {
            if places.get(row).copied() != i64::try_from(place).ok() {
                eprintln!(
                    "PLACE request {r}: row {row} is turned by {:?} and stands at {place}",
                    places.get(row)
                );
            }
        }
    }
    Ok(())
}

/// The rows of the last pass, by the tables of its attention.
fn rows_of_pass(
    l: &Launched<'_>,
    table: u64,
    (starts, lens): (&[i32], &[i32]),
) -> Result<Vec<keeps::Row>, String> {
    let passes = PASSES.lock().map_err(|_| "a body panicked")?;
    let mut all = vec![];
    for (r, len) in lens.iter().enumerate() {
        let [first, end, len] =
            [starts[r], starts[r + 1], *len].map(|x| usize::try_from(x).unwrap_or(0));
        let pages = i32s(l, table + 4 * TABLE_ROW * r as u64, len.div_ceil(PAGE))?;
        for row in first..end {
            let place = len
                .checked_sub(end - row)
                .ok_or(format!("request {r}: {len} places, and a row {row}"))?;
            let page = u64::try_from(pages[place / PAGE]).map_err(|e| e.to_string())?;
            let token = passes.1.get(row);
            all.push(keeps::Row {
                slot: page * PAGE as u64 + (place % PAGE) as u64,
                token: *token.ok_or(format!("row {row} of a pass has no token"))?,
                place: place as i64,
            });
        }
    }
    Ok(all)
}

/// What stands for the token behind a row at the last place of a page: the next page has that one,
/// and another chat may go on from this page without it.
const BEHIND_A_PAGE: i32 = 0;

/// **What the network's first pass that attends behind a step reads of each request**: every row
/// from the first one that the request may look at to its own, against the model's own pages. Where
/// a pass before only kept, those of the step's rows that stand before its own are among them.
fn drafts_from(
    l: &Launched<'_>,
    table: u64,
    (starts, lens, own_from): (&[i32], &[i32], &[i32]),
) -> Result<(), String> {
    let own = *KEYS_AT.lock().map_err(|_| "a body panicked")?;
    let stores = *DRAFT_STORES.lock().map_err(|_| "a body panicked")?;
    let turned = PLACES_OF.lock().map_err(|_| "a body panicked")?;
    let mut all = vec![];
    for (r, len) in lens.iter().enumerate() {
        let [first, end, len] =
            [starts[r], starts[r + 1], *len].map(|x| usize::try_from(x).unwrap_or(0));
        if first >= end {
            continue;
        }
        let old = len
            .checked_sub(end - first)
            .ok_or(format!("request {r}: {len} places, {} rows", end - first))?;
        let pages = i32s(l, table + 4 * TABLE_ROW * r as u64, len.div_ceil(PAGE))?;
        let slot = |place: usize| -> Result<u64, String> {
            let page = u64::try_from(pages[place / PAGE]).map_err(|e| e.to_string())?;
            Ok(page * PAGE as u64 + (place % PAGE) as u64)
        };
        // The pass's own row may stand behind others of the same step.
        let began = keeps::rows_before(pages[old / PAGE])?;
        let from = usize::try_from(own_from[r]).map_err(|e| format!("request {r}: {e}"))?;
        let from = keeps::first_read(kept_places::first_read(from, began), began);
        if from > began {
            return Err(format!(
                "request {r}: its first row is {from}, and only {began} stood before the step"
            ));
        }
        // The end of the last page that a copy brought back: the rows from there on are the chat's
        // own, and those before it are not.
        let mut own_from = 0;
        for (n, page) in pages[..began.div_ceil(PAGE)].iter().enumerate() {
            let number = u32::try_from(*page).map_err(|e| e.to_string())?;
            // This pass uses the network's place. Whether its chat came back is asked of the
            // model's own page: the network's rows may have stayed on the card.
            kept_places::writer(Kind::Drafts, stores[0], number);
            if kept_places::brought(Kind::Page, own[0], number) {
                own_from = began.min((n + 1) * PAGE);
            }
        }
        // Where no copy brought a page back, passes kept every row of the chat, and it reads them
        // all.
        if own_from == 0 {
            keeps::reads_from(r, from, began);
        }
        for (row, place) in (first..end).zip(old..) {
            if turned.get(row).copied() != i64::try_from(place).ok() {
                eprintln!(
                    "PLACE request {r} of a pass: row {row} is turned by {:?} and stands at {place}",
                    turned.get(row)
                );
            }
        }
        let mut unfit = keeps::Unfit::default();
        for place in from..old {
            let token = read_row(l.device, stores, slot(place)?, place)?;
            let behind = match (place + 1) % PAGE {
                0 => BEHIND_A_PAGE,
                _ => read_row(l.device, own, slot(place + 1)?, place + 1)?,
            };
            unfit.row(place, token, behind);
        }
        let right = unfit.says(r);
        eprintln!(
            "DRAFTS {r} {began} {} {} {from} {own_from}",
            u8::from(own_from > 0),
            u8::from(right)
        );
        all.push((old as u64..len as u64, right));
    }
    sampler::looked(all);
    Ok(())
}

fn argument(l: &Launched<'_>, i: usize) -> Result<u64, String> {
    l.word(i).ok_or(format!("argument {i} is not 8 bytes"))
}

fn count_at(l: &Launched<'_>, i: usize) -> Result<usize, String> {
    usize::try_from(argument(l, i)?).map_err(|e| e.to_string())
}

fn i32s(l: &Launched<'_>, at: u64, n: usize) -> Result<Vec<i32>, String> {
    let bytes = read(l.device, at, 4 * n)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn unit(Store(_, pool, bytes): Store, u: i32) -> Result<u64, String> {
    u64::try_from(u)
        .map(|u| pool + bytes * u)
        .map_err(|_| format!("unit {u}"))
}

/// What the unit `u` of the store has seen; nothing in unit 0, which is nobody's.
fn said(l: &Launched<'_>, store: Store, u: i32) -> Result<Said, String> {
    if u == 0 {
        return Ok((0, 0));
    }
    let bytes = read(l.device, unit(store, u)?, 16)?;
    let number = |b: &[u8]| b.iter().rev().fold(0u64, |n, b| n << 8 | u64::from(*b));
    Ok((number(&bytes[..8]), number(&bytes[8..])))
}

fn say(l: &Launched<'_>, store: Store, u: i32, (count, sum): Said) -> Result<(), String> {
    write(
        l.device,
        unit(store, u)?,
        &[count.to_le_bytes(), sum.to_le_bytes()].concat(),
    )
}

/// Counts `tokens` after `before` into unit `to` of the store, and says so.
fn counted(
    l: &Launched<'_>,
    store: Store,
    (from, to, place): (i32, i32, usize),
    before: Said,
    tokens: &[i32],
) -> Result<Said, String> {
    let after = tokens.iter().fold(before, |s, w| more(s, *w));
    say(l, store, to, after)?;
    let (Store(name, pool, _), n) = (store, tokens.len());
    eprintln!(
        "{name} {pool} {from} {to} {place} {n} {} {} {} {}",
        before.0, before.1, after.0, after.1
    );
    Ok(after)
}

/// The tokens of rows `from` to `end` of this step.
fn tokens(from: usize, end: usize) -> Result<Vec<i32>, String> {
    let all = TOKENS.lock().map_err(|_| "a body panicked")?;
    all.get(from..end)
        .map(<[i32]>::to_vec)
        .ok_or(format!("rows {from} to {end} of {}", all.len()))
}

/// `tok, table, out, err, rows, n, vocab`.
fn embed(l: &Launched<'_>) -> Result<(), String> {
    if argument(l, 6)? == VOCAB {
        kept_places::step();
        FROM.lock().map_err(|_| "a body panicked")?.clear();
        *PASSES.lock().map_err(|_| "a body panicked")? = (0, vec![]);
        BROUGHT.lock().map_err(|_| "a body panicked")?.clear();
        let mut tokens = TOKENS.lock().map_err(|_| "a body panicked")?;
        keeps::step(l.device, tokens.len())?;
        *tokens = i32s(l, argument(l, 0)?, count_at(l, 4)?)?;
    }
    Ok(())
}

/// `pool, write, read, has_state, n`, in blocks by row and part.
fn bring(l: &Launched<'_>) -> Result<(), String> {
    let store = match l.grid[1] {
        HEADS => memory(argument(l, 0)?),
        CONV_PARTS => convolution(argument(l, 0)?),
        _ => return Ok(()),
    };
    let n = count_at(l, 4)?;
    let (to, from, has) = (
        i32s(l, argument(l, 1)?, n)?,
        i32s(l, argument(l, 2)?, n)?,
        i32s(l, argument(l, 3)?, n)?,
    );
    for ((to, from), has) in to
        .into_iter()
        .zip(from)
        .zip(has)
        .filter(|((to, _), _)| *to != 0)
    {
        let from = if has == 0 { 0 } else { from };
        let (Store(_, pool, _), kind) = (store, kind(store));
        let number = |u: i32| u32::try_from(u).map_err(|_| format!("unit {u}"));
        let by = if from == 0 {
            "-".to_string()
        } else {
            kept_places::writer(kind, pool, number(from)?)
        };
        let mut had = said(l, store, from)?;
        if from == to {
            goes_on_in(kind, pool, number(to)?);
        } else {
            had = if from == 0 { had } else { spoiled(kind, had) };
            written(kind, pool, number(to)?);
        }
        BROUGHT
            .lock()
            .map_err(|_| "a body panicked")?
            .insert((kind, to), (from, by, had));
        say(l, store, to, had)?;
        FROM.lock().map_err(|_| "a body panicked")?.insert(to, from);
    }
    Ok(())
}

/// The unit that was brought to `to`; where none was, `to` itself.
fn brought(to: i32) -> Result<i32, String> {
    Ok(FROM
        .lock()
        .map_err(|_| "a body panicked")?
        .get(&to)
        .copied()
        .unwrap_or(to))
}

/// Says what the unit `to` was brought from, for the request whose rows of this step begin at
/// `row`. Where nothing was, the request goes on in it.
fn from_kept(l: &Launched<'_>, store: Store, to: i32, row: usize) -> Result<(), String> {
    let all = BROUGHT.lock().map_err(|_| "a body panicked")?;
    let Some((from, by, had)) = all.get(&(kind(store), to)) else {
        let (Store(_, pool, _), number) =
            (store, u32::try_from(to).map_err(|_| format!("unit {to}"))?);
        let by = kept_places::writer(kind(store), pool, number);
        goes_on_from(kind(store), row, (0, to), &by, said(l, store, to)?);
        goes_on_in(kind(store), pool, number);
        return Ok(());
    };
    if *from != 0 {
        goes_on_from(kind(store), row, (0, *from), by, *had);
    }
    Ok(())
}

/// `mixed_qkv, a, b, A_log, dt_bias, o, h0, ht, ssm_state_indices, ..`, in blocks by row of numbers
/// and by request and head: a token a request, in the unit written.
fn step(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[1] / HEADS).map_err(|e| e.to_string())?;
    let (old, pool, to) = (
        argument(l, 6)?,
        argument(l, 7)?,
        i32s(l, argument(l, 8)?, n)?,
    );
    if old != pool {
        return Err("it reads another store than it writes".to_string());
    }
    for (row, to) in to.into_iter().enumerate().filter(|(_, to)| *to != 0) {
        from_kept(l, memory(pool), to, row)?;
        counted(
            l,
            memory(pool),
            (brought(to)?, to, 0),
            said(l, memory(pool), to)?,
            &tokens(row, row + 1)?,
        )?;
    }
    Ok(())
}

/// `x, w, conv_state, conv_state_indices, ..`, in blocks by request and part: a token a request, in
/// the unit written.
fn conv_step(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let (store, to) = (convolution(argument(l, 2)?), i32s(l, argument(l, 3)?, n)?);
    for (row, to) in to.into_iter().enumerate().filter(|(_, to)| *to != 0) {
        from_kept(l, store, to, row)?;
        counted(
            l,
            store,
            (brought(to)?, to, 0),
            said(l, store, to)?,
            &tokens(row, row + 1)?,
        )?;
    }
    Ok(())
}

/// `x, w, initial_states, cache_indices, has_initial_states, query_start_loc, batch,
/// token_chunk_offset, ..`, in blocks by chunk and part. A chunk names its request, or none by -1,
/// so the last one that is named says how many there are.
fn conv_prompt(l: &Launched<'_>) -> Result<(), String> {
    let chunks = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let (of, chunk) = (
        i32s(l, argument(l, 6)?, chunks)?,
        i32s(l, argument(l, 7)?, chunks)?,
    );
    let n = of
        .iter()
        .max()
        .and_then(|r| usize::try_from(r + 1).ok())
        .unwrap_or(0);
    let (store, to, starts) = (
        convolution(argument(l, 2)?),
        i32s(l, argument(l, 3)?, n)?,
        i32s(l, argument(l, 5)?, n + 1)?,
    );
    for (r, to) in to.into_iter().enumerate().filter(|(_, to)| *to != 0) {
        let [from, end] =
            [starts[r], starts[r + 1]].map(|at| usize::try_from(at).unwrap_or(usize::MAX));
        let mut has: Vec<i32> = of
            .iter()
            .zip(&chunk)
            .filter(|(of, _)| usize::try_from(**of) == Ok(r))
            .map(|(_, c)| *c)
            .collect();
        has.sort_unstable();
        if !has
            .iter()
            .copied()
            .eq((0..).take(end.saturating_sub(from).div_ceil(BLOCK)))
        {
            return Err(format!(
                "request {r}: rows {from} to {end} in the blocks {has:?}"
            ));
        }
        if from < end {
            from_kept(l, store, to, from)?;
            counted(
                l,
                store,
                (brought(to)?, to, 0),
                said(l, store, to)?,
                &tokens(from, end)?,
            )?;
        }
    }
    Ok(())
}

/// The arguments at [`STORE`], [`WRITTEN`], [`STARTS`] and [`RUNS`]: the rows of a request, in the
/// unit written.
fn prompt(l: &Launched<'_>) -> Result<(), String> {
    let first = |i: usize| -> Result<u64, String> {
        let bytes = l
            .args
            .get(i)
            .and_then(|a| a.first_chunk::<8>())
            .ok_or(format!("argument {i} is no struct"))?;
        Ok(u64::from_le_bytes(*bytes))
    };
    let runs = l
        .args
        .get(RUNS)
        .and_then(|a| a.first_chunk::<4>())
        .ok_or("no number of runs")?;
    let n = usize::try_from(i32::from_le_bytes(*runs) - 1).map_err(|e| e.to_string())?;
    let (pool, to, starts) = (
        first(STORE)?,
        i32s(l, first(WRITTEN)?, n)?,
        i32s(l, first(STARTS)?, n + 1)?,
    );
    for (r, to) in to.into_iter().enumerate().filter(|(_, to)| *to != 0) {
        let [from, end] =
            [starts[r], starts[r + 1]].map(|at| usize::try_from(at).unwrap_or(usize::MAX));
        from_kept(l, memory(pool), to, from)?;
        counted(
            l,
            memory(pool),
            (brought(to)?, to, 0),
            said(l, memory(pool), to)?,
            &tokens(from, end)?,
        )?;
    }
    Ok(())
}

/// `a_log, from, to, wide, places, asked, n`: the table of the step after it, a request's units
/// written and then the one read, and at which place that one stands, counted from 1.
fn tables(l: &Launched<'_>) -> Result<(), String> {
    let n = count_at(l, 6)?;
    let (from, to) = (
        i32s(l, argument(l, 1)?, n)?,
        i32s(l, argument(l, 2)?, n * ROWS)?,
    );
    let places: Vec<u8> = (0..n)
        .flat_map(|r| to[r * ROWS..(r + 1) * ROWS].iter().chain([&from[r]]))
        .flat_map(|u| u.to_le_bytes())
        .collect();
    write(l.device, argument(l, 4)?, &places)?;
    write(
        l.device,
        argument(l, 5)?,
        &(PLACES as i32).to_le_bytes().repeat(n),
    )
}

/// `mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, state, ..`, in
/// blocks by request and head: a state after each row of a request.
fn follow_drafts(l: &Launched<'_>) -> Result<(), String> {
    let n = usize::try_from(l.grid[0]).map_err(|e| e.to_string())?;
    let (places, starts) = (
        i32s(l, argument(l, 5)?, n * PLACES)?,
        i32s(l, argument(l, 6)?, n + 1)?,
    );
    let (asked, pool) = (i32s(l, argument(l, 7)?, n)?, argument(l, 8)?);
    for r in 0..n {
        let [first, end] =
            [starts[r], starts[r + 1]].map(|at| usize::try_from(at).unwrap_or(usize::MAX));
        if first == end {
            continue;
        }
        let of = &places[r * PLACES..(r + 1) * PLACES];
        let read = usize::try_from(asked[r] - 1)
            .ok()
            .and_then(|p| of.get(p))
            .copied();
        let read = read.ok_or(format!("request {r}: it reads place {}", asked[r]))?;
        let mut state = said(l, memory(pool), read)?;
        for (j, token) in tokens(first, end)?.into_iter().enumerate() {
            let to = *of[..ROWS]
                .get(j)
                .filter(|to| **to != 0)
                .ok_or(format!("request {r}: no unit for its row {j}"))?;
            state = counted(l, memory(pool), (read, to, j), state, &[token])?;
        }
    }
    Ok(())
}

/// What the steps of a run did.
#[derive(Debug, Default)]
pub struct Seen {
    /// The countings, and those from no state.
    all: usize,
    fresh: usize,
    /// The states behind a draft token: those that a chat did say, and the others.
    right: usize,
    wrong: usize,
}

/// The countings in `written` that `of` begins, by where the store of their layer lies.
pub fn by_store<'w>(written: &'w str, of: &str) -> BTreeMap<&'w str, Vec<&'w str>> {
    let mut all: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for line in written
        .lines()
        .filter_map(|l| l.strip_prefix(of)?.strip_prefix(' '))
    {
        let (store, said) = line.split_once(' ').unwrap_or((line, ""));
        all.entry(store).or_default().push(said);
    }
    all
}

/// **Every counting in `said`, those of one store, is of one of `texts`**, and each text was taken
/// in to its end. `of`: what the lines begin with.
pub fn looked_at(said: &[&str], of: &str, texts: &[Vec<i32>]) -> Result<Seen, Error> {
    looked_at_with(said, of, texts, &[])
}

/// The same, where a counting may be of one of `beyond` too, which none has to take in to its end.
fn looked_at_with(
    said: &[&str],
    of: &str,
    texts: &[Vec<i32>],
    beyond: &[Vec<i32>],
) -> Result<Seen, Error> {
    let mut known: BTreeMap<Said, BTreeSet<usize>> = BTreeMap::new();
    for (chat, text) in texts.iter().chain(beyond).enumerate() {
        let mut state = (0, 0);
        known.entry(state).or_default().insert(chat);
        for w in text {
            state = more(state, *w);
            known.entry(state).or_default().insert(chat);
        }
    }
    let (mut seen, mut ended) = (Seen::default(), BTreeSet::<usize>::new());
    for line in said {
        let odd = |what: &str| Error::other(format!("{what}: {of} {line}"));
        let n: Vec<u64> = line
            .split(' ')
            .map(|x| x.parse().map_err(|_| odd("no number")))
            .collect::<Result<_, _>>()?;
        let [_from, _to, place, _words, before, sum, after, new] = n[..] else {
            return Err(odd("another form"));
        };
        seen.all += 1;
        seen.fresh += usize::from(before == 0);
        match (known.get(&(before, sum)), known.get(&(after, new))) {
            (Some(_), Some(of)) => {
                seen.right += usize::from(place > 0);
                let whole = |chat: &&usize| {
                    texts
                        .get(**chat)
                        .is_some_and(|text| text.len() as u64 == after)
                };
                ended.extend(of.iter().filter(whole));
            }
            // Behind a draft token that no chat said, and what comes behind it in the same step.
            // Whoever goes on from it later begins at place 0.
            (_, None) if place > 0 => seen.wrong += 1,
            (None, _) => return Err(odd("it goes on from a state that is no chat's beginning")),
            (_, None) => {
                return Err(odd(
                    "its tokens are not those behind the state that it goes on from",
                ))
            }
        }
    }
    let open: Vec<usize> = (0..texts.len())
        .filter(|chat| !ended.contains(chat))
        .collect();
    if !open.is_empty() {
        return Err(Error::other(format!(
            "{of}: no state has all tokens of the chats {open:?}: {seen:?}"
        )));
    }
    Ok(seen)
}

/// The countings of one store, in any order: of each its place in the row of draft tokens, its
/// tokens, and the count and the sum before and behind them.
fn steps<'w>(said: &[&'w str]) -> Vec<Vec<&'w str>> {
    let mut all: Vec<Vec<&str>> = said
        .iter()
        .map(|l| l.split(' ').skip(2).collect())
        .collect();
    all.sort_unstable();
    all
}

/// **Every step goes on from a state of its own chat's tokens, and leaves one**, in each of the
/// `layers` recurrent layers, for `clients` chats side by side. `drafts`: there are draft tokens,
/// and some are rejected.
pub fn states_are_their_own_chats(
    args: &[&str],
    clients: u64,
    layers: usize,
    drafts: bool,
) -> Result<(), Error> {
    went(ALIKE_AT_ONCE, args, clients, &|written, _| {
        judged(written, clients, layers, drafts)
    })
}

/// **The same with nine rows of a request in a step**: the drafter's three draft tokens and up to
/// five of the request's own text behind them, for each chat says its answers before they are
/// given. `args` asks for so many. Some steps had more rows of an answer than the drafter alone
/// gives, and one had all nine.
#[allow(dead_code, reason = "for the server whose texts give draft tokens")]
pub fn states_are_their_own_chats_behind_a_text(
    args: &[&str],
    clients: u64,
    layers: usize,
) -> Result<(), Error> {
    let says = |how| {
        SAYS_ITS_ANSWERS
            .lock()
            .map(|mut s| *s = how)
            .map_err(|_| Error::other("a panic"))
    };
    says(Some(sampler::said_before))?;
    let done = went(ALIKE_AT_ONCE, args, clients, &|written, counts| {
        println!("TEXT-BEHIND, {clients} chats: {counts}");
        if !none_refused(counts, "passes_refused") {
            return Err(Error::other(format!("a pass was refused: {counts}")));
        }
        let rows = rows_of_answers(written)?;
        println!(
            "TEXT-BEHIND, {clients} chats: rows of an answer beside a prompt, and alone: {rows:?}"
        );
        judged(written, clients, layers, true)?;
        let most = rows.iter().filter_map(|n| n.keys().max()).max();
        if most != Some(&(ROWS as u64)) {
            return Err(Error::other(format!(
                "no step had {ROWS} rows of an answer: {rows:?}"
            )));
        }
        Ok(())
    });
    says(None)?;
    done
}

/// **[`states_are_their_own_chats_behind_a_text`], and no client says how long its answer will
/// be**: each counts its tokens and hangs up in the middle of what the server writes, whose draft
/// tokens of the last steps nobody wants any more, and comes back three times with its next
/// question. Every request that nobody hears is ended and its place given on.
#[allow(dead_code, reason = "for the server whose texts give draft tokens")]
pub fn clients_hang_up_behind_a_text(
    args: &[&str],
    clients: u64,
    layers: usize,
) -> Result<(), Error> {
    HANG_UP.store(true, Ordering::SeqCst);
    let done = states_are_their_own_chats_behind_a_text(args, clients, layers);
    HANG_UP.store(false, Ordering::SeqCst);
    done
}

/// The most tokens that a server is let take in behind an answer whose client has hung up.
const UNHEARD: u64 = 400;

/// What the chats go on with where nobody hears it. None where each client says how long its answer
/// is.
fn unheard(clients: u64) -> Vec<Vec<i32>> {
    if !HANG_UP.load(Ordering::SeqCst) {
        return vec![];
    }
    (0..clients)
        .flat_map(|i| goes_on_unheard(i, ALIKE_AT_ONCE, UNHEARD))
        .map(|text| {
            text.into_iter()
                .filter_map(|w| i32::try_from(w).ok())
                .collect()
        })
        .collect()
}

/// All tokens of each client's chat.
pub fn texts(clients: u64) -> Vec<Vec<i32>> {
    (0..clients)
        .map(|i| {
            text(i, ALIKE_AT_ONCE)
                .into_iter()
                .filter_map(|w| i32::try_from(w).ok())
                .collect()
        })
        .collect()
}

/// The same of a run that wrote `written`.
pub fn judged(written: &str, clients: u64, layers: usize, drafts: bool) -> Result<(), Error> {
    // For whoever looks for the cause of a red run: all that the server wrote.
    if let Some(folder) = std::env::var_os("CORAL_STATES_SAID") {
        std::fs::write(
            std::path::Path::new(&folder).join(format!("states-{clients}")),
            written,
        )?;
    }
    let (texts, beyond) = (texts(clients), unheard(clients));
    let memory = by_store(written, STATES);
    let first_of = memory
        .values()
        .next()
        .ok_or(Error::other("no state was counted"))?;
    let (seen, want) = (
        looked_at_with(first_of, STATES, &texts, &beyond)?,
        steps(first_of),
    );
    // What else is kept goes on from the tokens that the first layer's memory goes on from, in
    // every step. A server with speculative decoding is asked for the pages by the tests of its
    // own.
    let kept = [
        (STATES, "the memory", layers),
        (CONVS, "the convolution", layers),
        (KEYS, "the pages of keys", 1),
    ];
    for (of, what, stores) in kept.into_iter().take(if drafts { 1 } else { 3 }) {
        let all = by_store(written, of);
        assert_eq!(
            all.len(),
            stores,
            "{what}: a store for each layer that has one"
        );
        for said in all.values() {
            let its = looked_at_with(said, of, &texts, &beyond)?;
            println!(
                "{what}, {clients} chats: {} countings, each of its own chat: {its:?}",
                its.all
            );
            assert!(
                steps(said) == want,
                "{what} goes on from other tokens than the first layer's memory: {its:?}, {seen:?}"
            );
        }
    }
    let turned: Vec<&str> = written
        .lines()
        .filter(|l| l.starts_with("PLACE "))
        .take(4)
        .collect();
    assert!(turned.is_empty(), "rows at another place: {turned:?}");
    println!(
        "states, {clients} chats: {} countings, each of its own chat: {seen:?}",
        seen.all
    );
    // A question that found nothing begins from no state, and no other does.
    let mut first = BTreeMap::new();
    for row in written
        .lines()
        .filter(|l| l.starts_with("REC "))
        .flat_map(|l| l.split(' ').skip(3))
    {
        let mut parts = row.split(':');
        let (of, from) = parts
            .next()
            .zip(parts.next())
            .ok_or(Error::other(format!("not a row of a record: {row}")))?;
        first.entry(of).or_insert(from);
    }
    let new = first.values().filter(|from| **from == "0").count();
    println!(
        "{} of {} questions went on from a kept state",
        first.len() - new,
        first.len()
    );
    assert_eq!(
        seen.fresh, new,
        "steps from no state, and questions that found nothing: {seen:?}"
    );
    // The longest of forty chats go on from after more than 1,024 words.
    let farthest = first
        .values()
        .filter_map(|from| from.parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    println!("the farthest kept state stands behind {farthest} tokens");
    assert!(clients < 40 || farthest > 1_024, "{farthest}");
    assert_eq!(
        (seen.right > 0, seen.wrong > 0),
        (drafts, drafts),
        "{seen:?}"
    );
    // A row with words of a prompt names the first of them, one that goes on from a word none.
    let beside = |rec: &&str| {
        let rows: Vec<Vec<&str>> = rec
            .split(' ')
            .skip(3)
            .map(|row| row.split(':').collect())
            .collect();
        let prompt = rows
            .iter()
            .any(|r| r.get(1).is_some_and(|from| from.parse::<u64>().is_ok()));
        prompt
            && rows.iter().any(|r| {
                r.get(1).is_some_and(|from| from.parse::<u64>().is_err()) && r.get(2) != Some(&"1")
            })
    };
    let beside = written
        .lines()
        .filter(|l| l.starts_with("REC "))
        .filter(beside)
        .count();
    println!("{beside} records had draft tokens beside words of a prompt");
    assert_eq!(beside > 0, drafts, "draft tokens beside words of a prompt");
    Ok(())
}
