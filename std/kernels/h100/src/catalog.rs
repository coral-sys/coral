//! The H100's kernel catalog: one entry a contract, row and place, as `coral_kernel_mi210::catalog`
//! has them for the MI210.
use crate::places::*;
use crate::pools::{most_pages, page_count, HEADS_16_4, HEADS_32_8};
use coral_kernel_contract_parts::paged::PagedKv;
use coral_plan_schema::contract_entry::{
    self, EntryBuffer, EntryBytes, EntryKey, EntryName, EntryPlace, EntryVariant,
};
use coral_plan_schema::plan_numbers;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::text_read::TextRead;

/// The device kind and architecture every entry runs on, as the manifests name it.
pub const TARGET: &str = "cuda:sm_90a:32";

/// **The kernels for Llama 3.1 8B's widths, for an application with a plan on `devices` GPUs for
/// each step size of `choice`**: 1 or 2 GPUs. An entry has those of the sizes at which its kernel
/// is right, and the plan builder refuses a size that no kernel has, by that size. A contract whose
/// text has a fault has no entry; the crate's test names it.
#[must_use]
pub fn catalog_for(devices: u64, choice: KernelChoice<'_>) -> KernelCatalogWire {
    by_vocab::catalog_of(devices, choice.classes, by_contract(choice))
}

/// **What such an application says of the kernels, checked as it compiles.** Its attention is the
/// choice, that of one GPU and the half on each of two: the entries of both stand in the catalog,
/// whatever its number of GPUs.
///
/// ```compile_fail,E0080
/// # use coral_plan_schema::{family::KernelChoice, kernel::BatchBucketWire};
/// // Three kernels are right for a token of one request, and no line says which runs.
/// const NONE: KernelChoice<'static> = coral_kernel_h100::catalog::checked(KernelChoice {
///     classes: &[BatchBucketWire { requests: 1, tokens: 1 }],
///     preferences: &[],
/// });
/// # let _ = NONE;
/// ```
#[must_use]
pub const fn checked(choice: KernelChoice<'static>) -> KernelChoice<'static> {
    crate::places::checked(
        choice,
        &[&ONE_GPU_ATTENTION.kernels, &TWO_GPU_ATTENTION.kernels],
    )
}

/// The entries of each contract by its name, or the fault of its text, for an application with the
/// choice `choice`.
#[must_use]
pub fn by_contract(
    choice: KernelChoice<'_>,
) -> Vec<(&'static str, Result<Vec<KernelEntryWire>, NoEntry>)> {
    vec![
        ("matmul1", matmul1::entries(choice)),
        ("matmul2", matmul2::entries(choice)),
        ("matmul3", matmul3::entries(choice)),
        ("norm", norm::entries(choice)),
        ("add_norm_split", add_norm::entries(choice)),
        ("feed", feed::entries(choice)),
        ("embed", embed::entries(choice)),
        ("rope", rope::entries(choice)),
        ("head_rows", head_rows::entries(choice)),
        ("sampler", sampler::entries(choice)),
        ("rotary_qk", rotary::entries(choice)),
        ("gated_act", gated_act::entries(choice)),
        ("kv_write", kv_write::entries(choice)),
        ("fa3", fa3::entries(choice)),
        ("fa3_split", fa3_split::entries(choice)),
        ("sum_join", sum_join::entries(choice)),
        ("head_join", head_join::entries(choice)),
    ]
}

use crate::declared::table_digest_of;

/// Where a variant of a contract gets its live counts and the plan's parameters, each with the size
/// that it is captured at.
#[derive(Clone, Copy)]
enum At<'a> {
    /// No plan yet: what a variant covers and what it is called depend on no size.
    Nowhere,
    /// A step size, before there is a plan: whether the contract has a variant for it.
    Size(BatchBucketWire),
    /// The plan's need. A contract names its parameters by numbers of its own
    /// ([`plan_numbers::own_param`]).
    Need(&'a NeedWire<'a>),
}

impl At<'_> {
    /// The live count that a contract captures at `size`.
    fn live(self, size: &str) -> Result<(ParamIxWire, usize), &'static str> {
        match self {
            At::Nowhere => Ok((numbered(size), 1)),
            At::Size(of) => sized(
                size,
                if size == "ROWS" {
                    of.tokens
                } else {
                    of.requests
                },
            ),
            At::Need(need) => plan_numbers::own_live(need, size),
        }
    }

    /// The live count of a contract that is written for multiples of `of` alone, since a launch is
    /// given a place behind so many words of a table.
    fn live_by(self, size: &str, of: usize) -> Result<(ParamIxWire, usize), &'static str> {
        match self {
            At::Nowhere => Ok((numbered(size), of)),
            At::Size(_) | At::Need(_) => self.live(size),
        }
    }

    /// The live count of a contract that runs on the picks, or without a pick table on every token.
    fn picked(self, picked: bool) -> Result<(ParamIxWire, usize), &'static str> {
        match self {
            At::Nowhere => Ok((ParamIxWire(0), 1)),
            At::Size(_) | At::Need(_) => self.live(if picked { "PICKS" } else { "ROWS" }),
        }
    }

    /// Refuses a need that is no join of the parts of one value.
    fn joins_its_parts(self) -> Result<(), &'static str> {
        match self {
            At::Nowhere | At::Size(_) => Ok(()),
            At::Need(need) => {
                let op = need
                    .ops
                    .first()
                    .ok_or("the need has fewer ops than the entry covers")?;
                coral_kernel_contract_parts::need::joins_its_parts(&op.node, &op.inputs)
            }
        }
    }

    /// Refuses a variant over the pool `of` that is captured at other than the most `pages` of that
    /// pool, and a plan whose pages have another size. `of` is what the variant itself says, so the
    /// pool that an entry counts the pages of is no second word for it.
    fn pool_is(self, of: &PagedKv, pages: usize) -> Result<(), &'static str> {
        if pages != most_pages(of) {
            return Err("the variant is captured at the pages of another pool than its own");
        }
        self.page_is(of.PAGE_BYTES as u64)
    }

    /// Refuses a plan whose pool has pages of another size than `bytes`.
    fn page_is(self, bytes: u64) -> Result<(), &'static str> {
        match self {
            At::Nowhere | At::Size(_) => Ok(()),
            At::Need(need) => contract_entry::row_of_pool(&[bytes], need).map(|_| ()),
        }
    }

    /// The plan's parameter `role`.
    fn param(self, role: &str) -> Result<ParamIxWire, &'static str> {
        match self {
            At::Nowhere | At::Size(_) => Ok(ParamIxWire(0)),
            At::Need(need) => plan_numbers::own_param(need, role),
        }
    }
}

/// The number of a live count before a plan has named it. Two counts have two numbers: a contract
/// that finds the size of one by its number would find that of the other.
fn numbered(size: &str) -> ParamIxWire {
    ParamIxWire(match size {
        "ROWS" => 0,
        "PICKS" => 1,
        _ => 2,
    })
}

/// A step size's count, as a contract captures it before a plan has named its live one.
fn sized(size: &str, count: u64) -> Result<(ParamIxWire, usize), &'static str> {
    Ok((
        numbered(size),
        usize::try_from(count).map_err(|_| "the step's count does not fit")?,
    ))
}

/// The most pages of `of`: what a variant over it is captured at.
fn all_pages(of: &PagedKv) -> Result<usize, &'static str> {
    page_count(of, most_pages(of))
}

/// A module over one contract: the catalog entries of its rows, one a place, and the answer of
/// each. What the macro writes for a contract is a type of its own, so this is written once a
/// contract. For each variant its number, whether it runs on picks (none for a contract that is not
/// written for both), its places, and the name of its entries where that is not the first build's:
/// that of the list it takes its build from, or one of its own where a variant before it launches
/// the same builds. Then how the contract's row of that number is made.
macro_rules! entries_of {
    (@ $name:ident, $($contract:ident)::+, [$s:ident: $steps:ty], [$($nth:literal, $picked:expr, $places:expr $(, $called:literal)?);+], |$at:ident, $variant:ident| $made:expr) => {
        #[doc = concat!("The entries of the contract `", stringify!($name), "`.")]
        pub mod $name {
            use super::*;
            /// The contract.
            mod contract {
                #[allow(unused_imports, reason = "a path may begin where the entries are made")]
                use super::*;
                pub use $($contract)::+::*;
            }

            /// The entries; an error is a fault of the contract's text.
            pub fn entries($s: $steps) -> Result<Vec<KernelEntryWire>, NoEntry> {
                let mut out = vec![];
                $(
                    let variant = made($nth, At::Nowhere)?;
                    let (wire, builds, beside) = (variant.contract()?, variant.entries()?, said(&variant)?);
                    let called: &[&str] = &[$($called)?];
                    let name = called.first().map_or(EntryName::Builds(&builds), |name| EntryName::List(name));
                    for place in $places {
                        let buckets = place.step_sizes(&|size| made($nth, At::Size(size)).map(drop))?;
                        // A server without a step of the kernel has no entry of it.
                        if buckets.is_empty() {
                            continue;
                        }
                        let part = place.part();
                        let covers = contract_entry::covers(&wire, &beside, TARGET, &EntryPlace { buckets: &[], part })?;
                        out.push(KernelEntryWire {
                            id: contract_entry::id("coral.h100", &wire, name, $picked, part)?,
                            covers: CoversWire { buckets, ..covers },
                            build: KernelBuild::OfText(text::<$nth>()),
                        });
                    }
                )+
                Ok(out)
            }

            /// Whether the list above has row `nth` on picks: what a contract that is written for
            /// both asks as it is made.
            #[allow(dead_code, reason = "most contracts are written for one of the two")]
            fn on_picks(nth: usize) -> bool {
                [$(($nth, $picked)),+].contains(&(nth, Some(true)))
            }

            fn made($variant: usize, $at: At<'_>) -> Result<contract::Variant, &'static str> {
                $made
            }

            /// What the variant says beside its contract, for its catalog entry.
            fn said(variant: &contract::Variant) -> Result<EntryVariant, &'static str> {
                let place = |n: u64| usize::try_from(n).map_err(|_| "an operation's place does not fit");
                let bytes = variant.bytes()?;
                let buffer = |(buffer, role, used, rank)| {
                    let (_, bytes, most) =
                        bytes.iter().find(|b| b.0 == buffer).ok_or("a buffer of the contract has no size")?;
                    let bytes = match (*bytes, *most) {
                        (None, _) => EntryBytes::Pool,
                        (Some(bytes), 0) => EntryBytes::Known(bytes),
                        (Some(row), most) => EntryBytes::Table { row, most },
                    };
                    Ok(EntryBuffer { buffer, role, usage: used, bytes, rank })
                };
                let keyed = match variant.keyed()?[..] {
                    [] => None,
                    [table] => Some(table),
                    _ => return Err("two tables name the items"),
                };
                Ok(EntryVariant {
                    ops: variant.ops()?,
                    buffers: variant.buffers()?.into_iter().map(buffer).collect::<Result<_, &str>>()?,
                    copied: variant.copies()?.into_iter().map(|n| n.map(place).transpose()).collect::<Result<_, &str>>()?,
                    keyed,
                    keys: variant.keys()?.into_iter().map(|(port, group, index)| EntryKey { port, group, index }).collect(),
                    formats: variant.formats()?,
                    for_value: variant.for_value()?,
                    origin: Some(variant.origin()?),
                })
            }

            const fn text<const VARIANT: usize>() -> TextEntry {
                fn of<const VARIANT: usize>(need: &NeedWire<'_>) -> Result<contract::Variant, &'static str> {
                    made(VARIANT, At::Need(need))
                }
                TextEntry {
                    made: |size| made(VARIANT, At::Size(size))?.contract().map(drop),
                    origin: |need| of::<VARIANT>(need)?.origin(),
                    read: |need| {
                        let variant = of::<VARIANT>(need)?;
                        TextRead::of(variant.contract()?, variant.entries()?, said(&variant)?, variant.once()?)
                    },
                    built: |TextRead { contract, builds, said, once: first }, need| {
                        let built = contract_entry::built(contract.clone(), builds, table_digest_of, said, need)?;
                        match *first {
                            0 => Ok(built),
                            first => contract_entry::apart(built, first),
                        }
                    },
                }
            }
        }
    };
    // `$s` is what the places take: an application's choice or its step sizes, or those by what a
    // server's kernels ask of a step.
    ($name:ident, $($contract:ident)::+, for $s:ident: $steps:ty, [$($nth:literal, $picked:expr, [$($place:expr),+] $(, $called:literal)?);+], |$at:ident, $variant:ident| $made:expr) => {
        entries_of!(@ $name, $($contract)::+, [$s: $steps], [$($nth, $picked, &[$($place),+] $(, $called)?);+], |$at, $variant| $made);
    };
}

/// The same at the step sizes of an application, for a contract whose sizes all follow from the
/// rows of a step.
macro_rules! entries_by_rows {
    ($name:ident, $($contract:ident)::+, [$($nth:literal, [$($place:expr),+] $(, $called:literal)?);+]) => {
        entries_of!($name, $($contract)::+, for c: KernelChoice<'_>, [$($nth, None, [$($place.among(c)),+] $(, $called)?);+], |at, variant| {
            let (live, rows) = at.live("ROWS")?;
            contract::variant(variant, live, rows)
        });
    };
}

entries_of!(
    matmul1,
    crate::contracts::products::matmul::matmul1,
    for c: KernelChoice<'_>,
    [
        0, Some(false), [ONE_GPU.among(c)], "lt_l31_o";
        1, Some(false), [ONE_GPU.among(c)], "lt_l31_down";
        2, Some(false), [ONE_GPU_DECODE.among(c)], "lt_l31_head";
        3, Some(true), [ONE_GPU_MIXED.among(c)], "lt_l31_head";
        15, Some(false), [TWO_GPU_REDUCE_HALF.among(c)], "lt_l31_tp2_o";
        16, Some(false), [TWO_GPU_REDUCE_HALF.among(c)], "lt_l31_tp2_down";
        17, Some(false), [TWO_GPU_DECODE_HALF.among(c)], "lt_l31_tp2_head";
        18, Some(true), [TWO_GPU_MIXED_HALF.among(c)], "lt_l31_tp2_head"
    ],
    |at, variant| {
        let (emitted, most) = at.picked(on_picks(variant))?;
        contract::variant(variant, emitted, most, at.param("rows")?)
    }
);
entries_by_rows!(
    matmul2,
    crate::contracts::products::matmul::matmul2,
    [0, [ONE_GPU], "lt_l31_gate_up"; 5, [TWO_GPU_HALF], "lt_l31_tp2_gate_up"]
);
entries_by_rows!(
    matmul3,
    crate::contracts::products::matmul::matmul3,
    [0, [ONE_GPU], "lt_l31_qkv"; 2, [TWO_GPU_HALF], "lt_l31_tp2_qkv"]
);
entries_by_rows!(
    norm,
    crate::contracts::rows::norm::norm,
    [0, [ONE_GPU, TWO_GPU_COPY]]
);
entries_by_rows!(
    add_norm,
    crate::contracts::rows::add_norm::add_norm_split,
    [0, [ONE_GPU, TWO_GPU_COPY]]
);
entries_by_rows!(
    embed,
    crate::contracts::rows::embed::embed,
    [0, [ONE_GPU, TWO_GPU_COPY]]
);
entries_by_rows!(
    rope,
    crate::contracts::rows::rope_rows::rope,
    [0, [ONE_GPU, TWO_GPU_COPY]]
);
entries_by_rows!(rotary, crate::contracts::rows::rotary::rotary_qk, [0, [ONE_GPU]; 1, [TWO_GPU_HALF]]);
entries_by_rows!(gated_act, crate::contracts::rows::gated_act::gated_act, [0, [ONE_GPU]; 1, [TWO_GPU_HALF]]);
entries_of!(feed, crate::contracts::rows::feed_token::feed, for c: KernelChoice<'_>, [0, None, [ONE_GPU.among(c), TWO_GPU_COPY.among(c)]], |at, variant| {
    let (live, rows) = at.live("ROWS")?;
    contract::variant(variant, live, rows, at.param("prev")?, KEPT_PICKS)
});
entries_of!(
    head_rows,
    crate::contracts::rows::head_rows::head_rows,
    for c: KernelChoice<'_>,
    [0, None, [ONE_GPU_MIXED.among(c), TWO_GPU_MIXED_COPY.among(c)]],
    |at, variant| {
        let ((picks, most), (live, rows)) = (at.live("PICKS")?, at.live("ROWS")?);
        contract::variant(variant, picks, most, live, rows)
    }
);
// Two GPUs sample once, on the one that has the joined logits.
entries_of!(
    sampler,
    crate::contracts::rows::sample::sampler,
    for c: KernelChoice<'_>,
    [0, Some(true), [ONE_GPU.among(c)]; 1, Some(false), [ONE_GPU_DECODE.among(c)]],
    |at, variant| {
        let (emitted, picks) = at.picked(on_picks(variant))?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
entries_of!(sum_join, crate::contracts::rows::collective::sum_join, for c: KernelChoice<'_>, [0, None, [TWO_GPU.among(c)]], |at, variant| {
    at.joins_its_parts()?;
    let (live, rows) = at.live("ROWS")?;
    contract::variant(variant, live, rows)
});
entries_of!(
    head_join,
    crate::contracts::rows::collective::head_join,
    for c: KernelChoice<'_>,
    [0, Some(true), [TWO_GPU_MIXED.among(c)]; 1, Some(false), [TWO_GPU_DECODE.among(c)]],
    |at, variant| {
        at.joins_its_parts()?;
        let (emitted, picks) = at.picked(on_picks(variant))?;
        contract::variant(variant, emitted, picks, at.param("rows")?)
    }
);
entries_of!(
    kv_write,
    crate::contracts::paged::kv_write::kv_write,
    for c: KernelChoice<'_>,
    [0, None, [ONE_GPU.among(c)]; 2, None, [TWO_GPU_HALF.among(c)], "vllm_kv_write_flash_bf16_b512_half"],
    |at, variant| {
        let pages = all_pages(if variant == 0 { &HEADS_32_8 } else { &HEADS_16_4 })?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);
entries_of!(
    fa3,
    crate::contracts::paged::attention::fa3,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(ONE_GPU_ATTENTION, "fa3_prepare_varlen_w1").among(c)];
        1, None, [EntrySteps::kernel(ONE_GPU_ATTENTION, "fa3_prepare_varlen_w2").among(c)];
        2, None, [EntrySteps::kernel(TWO_GPU_ATTENTION, "fa3_prepare_varlen_w1_half").among(c)], "fa3_prepare_varlen_w1_half";
        3, None, [EntrySteps::kernel(TWO_GPU_ATTENTION, "fa3_prepare_varlen_w2_half").among(c)], "fa3_prepare_varlen_w2_half"
    ],
    |at, variant| {
        let pages = all_pages(if variant < 2 { &HEADS_32_8 } else { &HEADS_16_4 })?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);
entries_of!(
    fa3_split,
    crate::contracts::paged::flash_split::fa3_split,
    for c: KernelChoice<'_>,
    [
        0, None, [EntrySteps::kernel(ONE_GPU_ATTENTION, "fa3_prepare_varlen_w1_split").among(c)], "fa3_prepare_varlen_w1_split";
        1, None, [EntrySteps::kernel(ONE_GPU_ATTENTION, "fa3_prepare_varlen_w2_split").among(c)], "fa3_prepare_varlen_w2_split";
        2, None, [EntrySteps::kernel(ONE_GPU_ATTENTION, "fa3_prepare_varlen_w1_split_8").among(c)], "fa3_prepare_varlen_w1_split_8"
    ],
    |at, variant| {
        let pages = all_pages(&HEADS_32_8)?;
        let ((live, rows), (requests, most)) = (at.live("ROWS")?, at.live("REQS")?);
        let variant = contract::variant(variant, live, rows, requests, most, at.param("pages")?, pages, at.param("slots")?)?;
        at.pool_is(&variant.S, pages)?;
        Ok(variant)
    }
);

pub mod by_vocab;
