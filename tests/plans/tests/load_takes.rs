//! **What a start counts for the load of a published model** (`coral_server_startup::load_takes`),
//! against sums of the published files' own headers that another program made: the scales that it
//! makes, and all that the GPUs are sent. A start adds the files' sizes and refuses a host with
//! less.
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_gemma3_mi210::kernels;
use coral_model_deepseek2::DeepSeek;
use coral_model_gemma3::graph::Gemma3Window;
use coral_model_qwen36::{Qwen36, Qwen36Fp8};
use coral_planner_lm::plan::add_moves;
use coral_plan_schema::token_step::TokenFamily;
use coral_server_startup::{LoadTakes, RING_BYTES};
use coral_test_plans::start::load_takes;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, deepseek, deepseek_h100, gemma3_27b, h100, qwen36_h100};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;

/// What the load of `p` takes, for the weights of the model that `text` describes, on the GPUs of
/// the rows `gpus`.
fn takes(
    p: &ReadPlans,
    family: &dyn TokenFamily,
    text: &str,
    gpus: &[u64],
) -> Result<LoadTakes, String> {
    let model = family.read(config(text)?).map_err(|e| format!("{e:?}"))?;
    let takes = load_takes(
        &p.built,
        &[1, 0, 0, 0, 0],
        gpus,
        &model.reference.data.weights,
        (&[], 0),
    )?;
    println!("{}: {takes:?}", family.name());
    assert_eq!(takes.kept, 0, "a start that asks for no places counts none");
    Ok(takes)
}

/// **Of the `sent` bytes that the GPUs get hardly any are pinned**: a ring a GPU, and the slots
/// that are short or that a step may use too, less than one in twenty. The longest that goes
/// through a ring is `longest` bytes.
fn sends(takes: LoadTakes, sent: u64, gpus: u64, longest: u64) {
    assert_eq!(
        (takes.rings, takes.largest_transient_slot_bytes),
        (gpus * RING_BYTES, longest),
        "{takes:?}"
    );
    assert!(
        takes.staged < sent / 20,
        "{takes:?} for {sent} bytes of weights"
    );
}

/// **What the MI210's card counts for the opening of RCCL is of the RCCL that its startup pins.**
/// Another file has another block of code: then read the bytes that its head says it has unpacked,
/// and see what a start on two cards takes.
#[test]
fn the_opening_of_rccl_is_of_the_pinned_file() {
    const RCCL_DIGEST: &str = "807affd27507b36ef46be64d523c9e27af9f8582bfb2b52f025403d8c5c17fe4";
    let pinned: String = coral_device_mi210::pins::RCCL
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        pinned, RCCL_DIGEST,
        "a new RCCL: RCCL_OPENING_BYTES of coral-server-device-mi210 has to be read anew"
    );
    assert_eq!(
        coral_server_device_mi210::CARD
            .several
            .map(|s| s.opening_bytes),
        Some(13_148_237_280)
    );
}

/// The start counts the ring that the backend has.
#[test]
fn a_ring_has_the_bytes_that_are_counted() {
    assert_eq!(RING_BYTES, coral_backend_gpu::device::RING_BYTES);
}

/// The experts of DeepSeek-V2-Lite are a tensor each in her files, and are read there.
#[test]
fn deepseeks_experts_are_no_copy() -> Result<(), String> {
    let p = deepseek_h100::plans_in_halves(&(H100_DEEPSEEK.catalog)(), deepseek_h100::PAGES)?;
    let takes = takes(&p, &DeepSeek, deepseek::LITE, &h100::placement(1).devices)?;
    assert_eq!(takes.made, 0);
    // The experts' two matrices of a layer that go in: 64 of 1,408 by 2,048 each, in 16 bits.
    sends(takes, 31_412_968_448, 1, 2 * 64 * 1_408 * 2_048 * 2);
    Ok(())
}

/// Qwen3.6's FP8 checkpoint has a tensor for each expert too, and verified startup makes the scales
/// of every one of its matrices.
#[test]
fn the_scales_of_qwens_fp8_weights_are_counted() -> Result<(), String> {
    let p = qwen36_h100::fp8_plans_of(
        qwen36_h100::PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let takes = takes(
        &p,
        &Qwen36Fp8,
        qwen36_h100::PUBLISHED_FP8,
        &qwen36_h100::placement(1).devices,
    )?;
    assert_eq!((takes.made, takes.kept), (8_207_360, 0));
    // The table of the tokens.
    sends(takes, 35_712_082_176, 1, 248_320 * 2_048 * 2);
    Ok(())
}

/// A model whose every weight is one tensor has no copy: Qwen3.6 in 16 bits.
#[test]
fn a_weight_of_one_tensor_is_no_copy() -> Result<(), String> {
    let p = qwen36_h100::plans_of(
        qwen36_h100::PUBLISHED,
        &(coral_qwen36_h100::H100_QWEN36.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let takes = takes(
        &p,
        &Qwen36,
        qwen36_h100::PUBLISHED,
        &qwen36_h100::placement(1).devices,
    )?;
    assert_eq!(takes.made, 0);
    // A layer's experts: 256, two matrices of 512 by 2,048 in one tensor.
    sends(takes, 69_321_221_376, 1, 2 * 256 * 512 * 2_048 * 2);
    Ok(())
}

/// On two GPUs a weight that both read whole is sent twice: Gemma's norms. Her embedding is her
/// head too, and each GPU gets its half of it, once for both.
#[test]
fn what_two_gpus_read_whole_is_counted_twice() -> Result<(), String> {
    let text = gemma3_27b::TWENTY_SEVEN_B;
    let takes = takes(
        gemma3_27b::whole()?,
        &Gemma3Window,
        text,
        &gemma3_27b::placement([1, 1]).devices,
    )?;
    assert_eq!(takes.made, 0);
    // A GPU's half of the table of the tokens.
    sends(takes, 54_021_401_600, 2, 131_104 * 5_376 * 2);
    Ok(())
}

/// **The host cache is a part of its own**: of Qwen3.6 a page of 64 tokens has 131,072 bytes in
/// each of the ten layers that attend, and a state has 49,152 and 2,097,152 in each of the thirty
/// others. Nothing of them is counted where none is asked for, and more than a number holds is
/// refused.
#[test]
fn places_for_resting_chats_are_counted() -> Result<(), String> {
    let mut p = qwen36_h100::fp8_plans_of(
        qwen36_h100::PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    let without = takes(
        &p,
        &Qwen36Fp8,
        qwen36_h100::PUBLISHED_FP8,
        &qwen36_h100::placement(1).devices,
    )?;
    add_moves(&mut p.built, &[1, 8, 32], &[1]).map_err(|e| format!("{e:?}"))?;
    let model = Qwen36Fp8
        .read(config(qwen36_h100::PUBLISHED_FP8)?)
        .map_err(|e| format!("{e:?}"))?;
    let gpus = qwen36_h100::placement(1).devices;
    let of = |host_cache_sizes| {
        load_takes(
            &p.built,
            &[1, 0, 0, 0, 0],
            &gpus,
            &model.reference.data.weights,
            host_cache_sizes,
        )
    };
    let (page, state) = (10 * 131_072, 30 * (49_152 + 2_097_152));
    assert_eq!(of((&[], 0))?, without);
    assert_eq!(
        of((&[48_000], 113))?,
        LoadTakes {
            kept: 48_000 * page + 113 * state,
            ..without
        }
    );
    assert!(of((&[u64::MAX], 1)).is_err_and(|why| why.contains("over 2^64 bytes")));
    Ok(())
}

/// **Each store of pages is counted by its own number**: Gemma's plans name the one behind the
/// window first, and a page of it has other bytes than one of the other store, which fewer layers
/// have. A page has its bytes on both GPUs together.
#[test]
fn each_store_of_pages_is_counted_by_its_own_number() -> Result<(), String> {
    let mut p = gemma3_27b::plans_of(
        gemma3_27b::TWENTY_SEVEN_B,
        &kernels::text(),
        gemma3_27b::PAGES,
    )?;
    add_moves(&mut p.built, &[1, 8, 32], &[1]).map_err(|e| format!("{e:?}"))?;
    let model = Gemma3Window
        .read(config(gemma3_27b::TWENTY_SEVEN_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let gpus = gemma3_27b::placement([1, 1]).devices;
    let of = |host_cache_sizes: &[u64]| {
        load_takes(
            &p.built,
            &[1, 0, 0, 0, 0],
            &gpus,
            &model.reference.data.weights,
            (host_cache_sizes, 0),
        )
        .map(|t| t.kept)
    };
    let [near, whole] = &p.built.stores[..] else {
        return Err(format!("{:?}", p.built.stores));
    };
    assert_eq!((near.store, whole.store), (1, 0), "the plans' order");
    let (near, whole) = (2 * near.unit_bytes, 2 * whole.unit_bytes);
    assert!(near > whole && whole > 0, "{near} {whole}");
    assert_eq!((of(&[1, 0])?, of(&[0, 1])?), (near, whole));
    assert_eq!(of(&[2_048, 38_000])?, 2_048 * near + 38_000 * whole);
    Ok(())
}
