//! Kernel-level tests on the simulated CPU device (`coral-cpu-kernels` + `coral-simulated-driver`,
//! test backend, distinct from real GPU/TPU hardware):
//! - prompt-change isolation across `rms_norm`, `expert_choice`, `expert_weights`, and `sample`,
//! - sequential `feed_token` and slot-reuse checks in shared `DeviceMem`,
//! - negative control: a Rust closure performing a cross-request reduction breaks prompt-change
//!   invariance while the real `coral-cpu-kernels` `sample` kernel keeps request 0's output
//!   unchanged.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{codes, table};
use coral_simulated_driver::device::{run_alone, ArgKind, DeviceMem, KernelArg, RunFault};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i64_bytes(xs: &[i64]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32s(mem: &DeviceMem, addr: u64, count: usize) -> Vec<f32> {
    mem.read(addr, 4 * count)
        .expect("read f32s")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect()
}

fn read_i64s(mem: &DeviceMem, addr: u64, count: usize) -> Vec<i64> {
    mem.read(addr, 8 * count)
        .expect("read i64s")
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn alloc_write(mem: &mut DeviceMem, bytes: &[u8]) -> u64 {
    let at = mem.alloc(bytes.len()).expect("alloc");
    mem.write(at, bytes).expect("write");
    at
}

fn ptr_arg(word: u64) -> KernelArg {
    KernelArg {
        kind: ArgKind::Ptr,
        word,
        width: 8,
    }
}

fn scalar_arg(word: u64) -> KernelArg {
    KernelArg {
        kind: ArgKind::Scalar,
        word,
        width: 8,
    }
}

fn launch(name: &str, rows: u32, args: &[KernelArg], mem: &mut DeviceMem) -> Result<(), RunFault> {
    let code = codes().find(|c| c.name == name).expect("kernel code");
    let kernels = table().expect("distinct digests");
    run_alone(&kernels, &code.digest(), [rows, 1, 1], [1, 1, 1], args, mem)
}

/// Run a two-request batch through `rms_norm` -> `expert_choice` -> `expert_weights` -> `sample`,
/// returning request 0's raw output bits so bitwise invariance can be checked.
fn run_two_request_step(
    req_a_hidden: &[f32; 4],
    req_b_hidden: &[f32; 4],
    req_a_logits: &[f32; 4],
    req_b_logits: &[f32; 4],
) -> (Vec<u32>, Vec<i64>, Vec<u32>, i64) {
    let mut mem = DeviceMem::new();
    let hidden: Vec<f32> = req_a_hidden.iter().chain(req_b_hidden).copied().collect();
    let x = alloc_write(&mut mem, &f32_bytes(&hidden));
    let w = alloc_write(&mut mem, &f32_bytes(&[1.0, 1.5, 2.0, 0.5]));
    let y = alloc_write(&mut mem, &f32_bytes(&[0.0; 8]));
    launch(
        "rms_norm",
        2,
        &[
            ptr_arg(x),
            ptr_arg(w),
            ptr_arg(y),
            scalar_arg(4),
            scalar_arg(1),
            scalar_arg(1000),
            scalar_arg(0),
        ],
        &mut mem,
    )
    .expect("rms_norm");
    let norm_a_bits: Vec<u32> = read_f32s(&mem, y, 4)
        .into_iter()
        .map(f32::to_bits)
        .collect();

    // Expert routing over the 4 normed values as 4 experts, top-2 per row.
    let experts_out = alloc_write(&mut mem, &i64_bytes(&[-1; 4]));
    launch(
        "expert_choice",
        2,
        &[
            ptr_arg(y),
            ptr_arg(experts_out),
            scalar_arg(4),
            scalar_arg(2),
        ],
        &mut mem,
    )
    .expect("expert_choice");
    let experts_a = read_i64s(&mem, experts_out, 2);

    let weights_out = alloc_write(&mut mem, &f32_bytes(&[0.0; 4]));
    launch(
        "expert_weights",
        2,
        &[
            ptr_arg(y),
            ptr_arg(experts_out),
            ptr_arg(weights_out),
            scalar_arg(4),
            scalar_arg(2),
            scalar_arg(1),
            scalar_arg(1),
            scalar_arg(1),
        ],
        &mut mem,
    )
    .expect("expert_weights");
    let weights_a_bits: Vec<u32> = read_f32s(&mem, weights_out, 2)
        .into_iter()
        .map(f32::to_bits)
        .collect();

    // Sample over 4-token vocabulary for both requests.
    let logits: Vec<f32> = req_a_logits.iter().chain(req_b_logits).copied().collect();
    let logits_buf = alloc_write(&mut mem, &f32_bytes(&logits));
    let settings_buf = alloc_write(&mut mem, &f32_bytes(&[0.0; 8]));
    let pos_buf = alloc_write(&mut mem, &i32_bytes(&[0, 0]));
    let tok_buf = alloc_write(&mut mem, &i64_bytes(&[-1; 2]));
    launch(
        "sample",
        2,
        &[
            ptr_arg(logits_buf),
            ptr_arg(settings_buf),
            ptr_arg(pos_buf),
            ptr_arg(tok_buf),
            scalar_arg(4),
        ],
        &mut mem,
    )
    .expect("sample");
    let token_a = read_i64s(&mem, tok_buf, 1)[0];

    (norm_a_bits, experts_a, weights_a_bits, token_a)
}

#[test]
fn prompt_change_isolation_through_norm_routing_and_sampling() {
    let a_hidden = [1.5_f32, -2.25, 3.0, 0.75];
    let a_logits = [0.2_f32, 3.4, 1.9, -0.5];
    let baseline = run_two_request_step(
        &a_hidden,
        &[0.5, 0.5, 0.5, 0.5],
        &a_logits,
        &[1.0, 0.0, 0.0, 0.0],
    );

    // Varying request B across normal prompts, huge finite values, and non-finite faults leaves
    // request A's bits identical at every stage.
    let neighbour_cases: &[([f32; 4], [f32; 4])] = &[
        ([-9.0, 4.0, -1.0, 12.0], [0.0, 0.0, 0.0, 9.0]),
        ([1e18, -1e18, 1e18, 1e18], [100.0, -50.0, 200.0, 0.0]),
        ([f32::NAN, 1.0, 2.0, 3.0], [f32::NAN, 0.0, 1.0, 2.0]),
        (
            [f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0],
            [0.0, f32::INFINITY, 0.0, 0.0],
        ),
    ];
    for (b_hidden, b_logits) in neighbour_cases {
        let got = run_two_request_step(&a_hidden, b_hidden, &a_logits, b_logits);
        assert_eq!(got, baseline, "request A changed when request B changed");
    }
}

/// Sequential `feed_token` and slot-reuse isolation check in one `DeviceMem`:
///
/// - Step 0: request A (slot 0) reads normalized prefix values as its logits, while request B
///   (slot 1) uses its own logits, and both sample.
/// - Step 1 (sequential `feed_token` and slot reuse): A reads its step-0 on-device token
///   (`has=1, src=0`), while slot 1 is reused by a new request D (`has=0`, host-fed leaf token)
///   and slot 2 joins; D then overwrites slot 1's logits and both rows sample again.
///
/// Changing B's prompt, D's reused-slot prompt, or slot 2's prompt never changes A's outputs.
#[test]
fn overlap_feed_token_and_slot_reuse_isolation() {
    let run_session = |b_logits: [f32; 4], d_leaf: i32, c_leaf: i32, d_logits: [f32; 4]| {
        let vocab = 4_u64;
        let mut mem = DeviceMem::new();
        // Prefix buffer normalized once and used as request A's step-0 logits.
        let shared_prefix = alloc_write(&mut mem, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        let w = alloc_write(&mut mem, &f32_bytes(&[1.0, 1.0, 1.0, 1.0]));
        let prefix_norm = alloc_write(&mut mem, &f32_bytes(&[0.0; 4]));
        launch(
            "rms_norm",
            1,
            &[
                ptr_arg(shared_prefix),
                ptr_arg(w),
                ptr_arg(prefix_norm),
                scalar_arg(4),
                scalar_arg(1),
                scalar_arg(1000),
                scalar_arg(0),
            ],
            &mut mem,
        )
        .expect("prefix rms_norm");
        let prefix_vals = read_f32s(&mem, prefix_norm, 4);

        // Step 0: A (slot 0) uses shared prefix values as logits; B (slot 1) uses its own logits.
        let mut step0_logits = prefix_vals.clone();
        step0_logits.extend_from_slice(&b_logits);
        let logits_buf = alloc_write(&mut mem, &f32_bytes(&step0_logits));
        let settings_buf = alloc_write(&mut mem, &f32_bytes(&[0.0; 8]));
        let pos_buf = alloc_write(&mut mem, &i32_bytes(&[0, 0]));
        let step0_tokens = alloc_write(&mut mem, &i64_bytes(&[-1; 2]));
        launch(
            "sample",
            2,
            &[
                ptr_arg(logits_buf),
                ptr_arg(settings_buf),
                ptr_arg(pos_buf),
                ptr_arg(step0_tokens),
                scalar_arg(vocab),
            ],
            &mut mem,
        )
        .expect("step 0 sample");
        let a_tok0 = read_i64s(&mem, step0_tokens, 1)[0];

        // Step 1: `feed_token` feeds A from on-device `step0_tokens[0]` while D
        // reuses slot 1 with a host leaf and C joins at slot 2.
        let leaf = alloc_write(&mut mem, &i32_bytes(&[-1, d_leaf, c_leaf]));
        let has = alloc_write(&mut mem, &i32_bytes(&[1, 0, 0]));
        let src = alloc_write(&mut mem, &i32_bytes(&[0, 1, 0]));
        let fed_out = alloc_write(&mut mem, &i64_bytes(&[-1; 3]));
        launch(
            "feed_token",
            3,
            &[
                ptr_arg(leaf),
                ptr_arg(step0_tokens),
                ptr_arg(fed_out),
                ptr_arg(has),
                ptr_arg(src),
                scalar_arg(vocab),
            ],
            &mut mem,
        )
        .expect("step 1 feed_token");
        let a_fed1 = read_i64s(&mem, fed_out, 1)[0];

        // Reuse B's slot 1 in `logits_buf` for D while keeping A's slot 0 intact, then sample.
        mem.write(logits_buf + 16, &f32_bytes(&d_logits))
            .expect("reuse slot 1");
        let step1_tokens = alloc_write(&mut mem, &i64_bytes(&[-1; 2]));
        launch(
            "sample",
            2,
            &[
                ptr_arg(logits_buf),
                ptr_arg(settings_buf),
                ptr_arg(pos_buf),
                ptr_arg(step1_tokens),
                scalar_arg(vocab),
            ],
            &mut mem,
        )
        .expect("step 1 sample");
        let a_tok1 = read_i64s(&mem, step1_tokens, 1)[0];

        (a_tok0, a_fed1, a_tok1)
    };

    let base = run_session([0.0, 5.0, 0.0, 0.0], 1, 2, [5.0, 0.0, 0.0, 0.0]);
    assert_eq!(base, (3, 3, 3));
    for (b_logits, d_leaf, c_leaf, d_logits) in [
        ([9.0, 0.0, 0.0, 0.0], 0, 3, [0.0, 0.0, 9.0, 0.0]),
        ([0.0, 0.0, 0.0, 9.0], 3, 0, [0.0, 9.0, 0.0, 0.0]),
        (
            [f32::NAN, 1.0, 2.0, 3.0],
            2,
            1,
            [f32::INFINITY, 0.0, 0.0, 0.0],
        ),
    ] {
        assert_eq!(
            run_session(b_logits, d_leaf, c_leaf, d_logits),
            base,
            "request A drifted across feed_token or slot reuse"
        );
    }
}

/// Negative control: a Rust closure (not executed on the simulated device) that sums logits across
/// both rows flips request 0's output when request 1 changes, showing the neighbour-change
/// comparison detects a cross-request leak, whereas the real `coral-cpu-kernels` `sample` kernel
/// keeps request 0's output identical across both neighbour inputs.
#[test]
fn negative_control_cross_request_reduction_caught() {
    let vocab = 4_usize;
    let a_logits = [1.0_f32, 4.0, 3.5, -2.0]; // top-2 allowed tokens are {1, 2}
    let allowed_top2 = [1_i64, 2_i64];

    // Rust closure negative control: computes a cross-request batch reduction (sum of all rows'
    // logits) and selects among row 0's top-2 allowed tokens based on the batch sum's sign.
    let leaky_cross_request_sampler = |row0: &[f32; 4], row1: &[f32; 4]| -> i64 {
        let batch_sum: f32 = row0.iter().chain(row1.iter()).sum();
        if batch_sum >= 0.0 {
            allowed_top2[0]
        } else {
            allowed_top2[1]
        }
    };

    let b_pos = [10.0_f32, 10.0, 10.0, 10.0];
    let b_neg = [-50.0_f32, -50.0, -50.0, -50.0];

    let leaky_with_b_pos = leaky_cross_request_sampler(&a_logits, &b_pos);
    let leaky_with_b_neg = leaky_cross_request_sampler(&a_logits, &b_neg);

    // Both outputs are allowed by top-k=2 (so a top-k membership check alone does not flag them).
    assert!(allowed_top2.contains(&leaky_with_b_pos));
    assert!(allowed_top2.contains(&leaky_with_b_neg));
    // The neighbour-change comparison catches the leak: changing B flips A's token.
    assert_ne!(
        leaky_with_b_pos, leaky_with_b_neg,
        "cross-request sampling reduction closure must leak across neighbour change"
    );

    // Real `coral-cpu-kernels` `sample` kernel keeps A's token identical across both B inputs.
    let run_real_sample = |row1: &[f32; 4]| -> i64 {
        let mut mem = DeviceMem::new();
        let logits: Vec<f32> = a_logits.iter().chain(row1).copied().collect();
        let logits_buf = alloc_write(&mut mem, &f32_bytes(&logits));
        let settings_buf = alloc_write(&mut mem, &f32_bytes(&[0.0; 8]));
        let pos_buf = alloc_write(&mut mem, &i32_bytes(&[0, 0]));
        let tok_buf = alloc_write(&mut mem, &i64_bytes(&[-1; 2]));
        launch(
            "sample",
            2,
            &[
                ptr_arg(logits_buf),
                ptr_arg(settings_buf),
                ptr_arg(pos_buf),
                ptr_arg(tok_buf),
                scalar_arg(vocab as u64),
            ],
            &mut mem,
        )
        .expect("real sample");
        read_i64s(&mem, tok_buf, 1)[0]
    };

    let real_with_b_pos = run_real_sample(&b_pos);
    let real_with_b_neg = run_real_sample(&b_neg);
    assert!(allowed_top2.contains(&real_with_b_pos));
    assert_eq!(real_with_b_pos, real_with_b_neg);
}
