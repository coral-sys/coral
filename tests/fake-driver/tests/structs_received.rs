//! **A kernel that takes structs by value gets them byte for byte**, launched and in a captured
//! graph (compiled only with `--cfg coral_fake_driver`, on the recording fake NVIDIA driver):
//! FlashAttention-3's four kernels, with 180 arguments and more in one struct, two structs beside
//! pointers and flags, and a struct of two. (A tensor map: `tensor_map.rs`.)
//!
//! The server's own packing is asked: its reader of a manifest and a struct table
//! (`files::by_value_of`), its packer (`pack::launch_args`), its load, launch, capture and replay
//! on a device. What the driver has to receive is worked out here by a reader of the table of its
//! own, which shares no code with the server's: one call, its grid, block and shared bytes, and
//! each parameter's bytes. `received_words.rs` asks the same of a HIP kernel without a struct.
//!
//! Controls: two numbers side by side in a struct exchanged, at the launch and in the graph; and a
//! code object with another count of parameters than its manifest, which is not launched.
//!
//! It shows nothing about a kernel or an NVIDIA GPU, and the code objects are stand-ins.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::device::CaptureCall;
use coral_backend_gpu::files::{by_value_of, launch_facts_of};
use coral_backend_gpu::layout::ByValue;
use coral_backend_gpu::pack::{launch_args, Slot};
use coral_fake_driver::fake_cuda_device;
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_kernel_manifest::{parse_manifest, CodeForm};
use coral_tcb::digest::sha256;
use std::ffi::CString;
use std::sync::{Mutex, PoisonError};

const FILES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/h100/kernels/sm90-fa3"
);

/// Each kernel with how many arguments it has; 0: over 180.
const KERNELS: [(&str, usize); 4] = [
    ("fa3_prepare_varlen_w1", 29),
    ("fa3_fwd_hd128_bf16_paged_causal_m64", 0),
    ("fa3_fwd_hd128_bf16_paged_split_causal_m64", 0),
    ("fa3_combine_bf16_k128_s32", 45),
];

const GRID: [u32; 3] = [3, 1, 1];
const BLOCK: [u32; 3] = [32, 1, 1];

/// The fakes record every call of the process in one list.
static ALONE: Mutex<()> = Mutex::new(());

/// A kernel, as its committed files say it, over a stand-in for its code.
struct Kernel {
    symbol: CString,
    code: Vec<u8>,
    shared: u32,
    cluster: [u32; 3],
    sizes: Vec<usize>,
    by_value: Vec<ByValue>,
    table: String,
}

fn kernel(entry: &str) -> Kernel {
    let file = |dir: &str, end: &str| {
        std::fs::read(format!("{FILES}/{dir}/{entry}.{end}")).expect("a file")
    };
    let (manifest, table) = (file("manifests", "manifest"), file("structs", "fields"));
    let m = parse_manifest(&manifest).expect("a manifest");
    let CodeForm::Kernel(line) = m.code else {
        panic!("{entry}: no kernel")
    };
    Kernel {
        symbol: CString::new(&manifest[line.symbol.start..line.symbol.end]).expect("a symbol"),
        // No ELF file, so the driver's binding takes it for text, which ends in a NUL.
        code: format!("a stand-in for {entry}\0").into_bytes(),
        shared: line.shared,
        cluster: launch_facts_of(&manifest).expect("its launch").0,
        sizes: m
            .abis
            .iter()
            .map(|a| usize::try_from(a.size).expect("a size"))
            .collect(),
        by_value: by_value_of(&manifest, Some(&table)).expect("its structs"),
        table: String::from_utf8(table).expect("text"),
    }
}

/// The fields of each struct in table `text`, in the order of the parameters: offset, bytes and
/// whether it is a pointer, of each that is an argument.
fn structs(text: &str) -> Vec<Vec<(usize, usize, bool)>> {
    let mut all: Vec<(&str, Vec<(usize, usize, bool)>)> = Vec::new();
    for line in text.lines().filter(|l| l.starts_with("field ")) {
        let words: Vec<&str> = line.split(' ').collect();
        let [_, name, at, kind, ..] = words[..] else {
            panic!("a line of no form: {line}")
        };
        if all.last().is_none_or(|(n, _)| *n != name) {
            all.push((name, Vec::new()));
        }
        let bytes = match kind {
            "ptr" | "i64" | "u64" | "f64" => 8,
            "i32" | "u32" | "f32" => 4,
            "bool" => 1,
            "unread" | "tmap_unread" => continue,
            other => panic!("{name}: no launch here has a field of kind {other}"),
        };
        all.last_mut().expect("a struct").1.push((
            at.parse().expect("an offset"),
            bytes,
            kind == "ptr",
        ));
    }
    all.into_iter().map(|(_, fields)| fields).collect()
}

/// By parameter of `k`: its bytes, and where in them each of its arguments stands. A parameter that
/// is no struct is one argument, and one of 8 bytes a pointer.
fn places(k: &Kernel) -> Vec<(usize, Vec<(usize, usize, bool)>)> {
    let mut tables = structs(&k.table).into_iter();
    let is_struct =
        |i: usize, size: usize| size > 1 && k.by_value.iter().any(|b| b.param as usize == i);
    let out = k
        .sizes
        .iter()
        .enumerate()
        .map(|(i, &size)| match is_struct(i, size) {
            true => (size, tables.next().expect("a struct's fields")),
            false => (size, vec![(0, size, size == 8)]),
        });
    let out: Vec<_> = out.collect();
    assert!(
        tables.next().is_none(),
        "a struct of the table that no parameter is"
    );
    out
}

/// What the driver has to get for `slots`: each parameter's bytes, 0 where no argument stands.
fn wanted(places: &[(usize, Vec<(usize, usize, bool)>)], slots: &[Slot]) -> Vec<Vec<u8>> {
    let mut slots = slots.iter();
    let parameter = |(size, fields): &(usize, Vec<(usize, usize, bool)>)| {
        let mut bytes = vec![0; *size];
        for &(at, n, _) in fields {
            let value = match slots.next().expect("an argument") {
                Slot::Ptr(x) => *x,
                Slot::Scalar { value, .. } => *value,
                Slot::Null => 0,
            };
            bytes[at..at + n].copy_from_slice(&value.to_le_bytes()[..n]);
        }
        bytes
    };
    let out = places.iter().map(parameter).collect();
    assert!(slots.next().is_none(), "an argument too many");
    out
}

/// Whether the driver got one launch since it was asked last, and that one: the grid, the block,
/// the shared bytes and each parameter.
fn received(k: &Kernel, want: &[Vec<u8>]) -> Result<(), String> {
    let calls = take_calls();
    let ran: Vec<&Call> = calls
        .iter()
        .filter(|c| matches!(c, Call::Launch { .. }))
        .collect();
    let [Call::Launch {
        grid,
        block,
        shared,
        args,
        ..
    }] = ran[..]
    else {
        return Err(format!("the driver got {} launches", ran.len()));
    };
    if (*grid, *block, *shared) != (GRID, BLOCK, k.shared) {
        return Err(format!(
            "the driver got grid, block and shared bytes {:?}",
            (grid, block, shared)
        ));
    }
    if args.len() != want.len() {
        return Err(format!(
            "the driver got {} parameters, the kernel has {}",
            args.len(),
            want.len()
        ));
    }
    match args.iter().zip(want).position(|(a, w)| a[..] != w[..]) {
        None => Ok(()),
        Some(i) => Err(format!(
            "parameter {i}: the driver got {:?}, the launch has {:?}",
            args[i], want[i]
        )),
    }
}

#[test]
fn a_struct_reaches_the_driver_byte_for_byte_launched_and_in_a_graph() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    for (ordinal, (entry, arguments)) in (0i32..).zip(KERNELS) {
        let k = kernel(entry);
        let places = places(&k);
        let fields: Vec<(usize, bool)> = places
            .iter()
            .flat_map(|(_, f)| f.iter().map(|f| (f.1, f.2)))
            .collect();
        let n = fields.len();
        assert!(
            if arguments == 0 {
                n > 180
            } else {
                n == arguments
            },
            "{entry}: {n} arguments"
        );
        // A number of its own in each argument, but in a flag.
        let slot = |(i, f): (u64, &(usize, bool))| match f {
            (8, true) => Slot::Ptr(0x1000 * (i + 1)),
            (8, false) => Slot::Scalar {
                value: 0x1000 * (i + 1),
                width: 8,
            },
            (1, _) => Slot::Scalar { value: 1, width: 4 },
            _ => Slot::Scalar {
                value: i + 1,
                width: 4,
            },
        };
        let slots: Vec<Slot> = (0..).zip(&fields).map(slot).collect();
        // The last two numbers of 4 bytes that stand side by side, the wrong way round.
        let at = (0..n - 1)
            .rev()
            .find(|&i| fields[i].0 == 4 && fields[i + 1].0 == 4)
            .expect("two numbers");
        let mut other = slots.clone();
        other.swap(at, at + 1);
        let (want, planted) = (wanted(&places, &slots), wanted(&places, &other));

        register_params(&k.symbol.to_string_lossy(), &k.sizes);
        let mut dev = fake_cuda_device(ordinal, None).expect("a fake H100");
        let id = dev
            .load_in(
                &k.code,
                &sha256(&k.code),
                &k.symbol,
                BLOCK,
                k.shared,
                k.cluster,
            )
            .expect("a load");
        let args = launch_args(&slots, &k.sizes, &k.by_value, &|m| dev.encode_map(m))
            .expect("the arguments");
        for planted_too in [false, true] {
            let check = |what: &str| match (
                received(&k, if planted_too { &planted } else { &want }),
                planted_too,
            ) {
                (Ok(()), false) => {}
                (Err(why), true) if why.starts_with("parameter ") => {}
                (r, _) => panic!("{entry}, {what}, two numbers exchanged: {planted_too}: {r:?}"),
            };
            take_calls();
            let t = dev.launch(0, id, &args, GRID).expect("a launch");
            dev.wait(&t).expect("its end");
            check("launched");
            let calls = [CaptureCall::Kernel {
                id,
                args: &args,
                grid: GRID,
            }];
            let (graph, _) =
                coral_backend_cuda::CudaGpu::capture(&mut dev, &calls).expect("a capture");
            take_calls();
            let t = coral_backend_cuda::CudaGpu::replay(&mut dev, graph, true)
                .expect("a replay")
                .expect("a ticket");
            dev.wait(&t).expect("its end");
            check("in a graph");
            dev.destroy_graph(graph).expect("the graph's end");
        }
        println!("{entry}: {n} arguments reach the driver, launched and in a graph");
    }
}

/// **A code object that says another number of parameters than its manifest is not launched.**
#[test]
fn a_kernel_of_other_parameters_than_its_manifest_is_not_launched() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let k = kernel(KERNELS[0].0);
    register_params(&k.symbol.to_string_lossy(), &k.sizes[1..]);
    let mut dev = fake_cuda_device(8, None).expect("a fake H100");
    let placed = places(&k);
    let slots = placed.iter().flat_map(|(_, f)| f).map(|f| match f.1 {
        8 if f.2 => Slot::Ptr(0x1000),
        8 => Slot::Scalar { value: 1, width: 8 },
        _ => Slot::Scalar { value: 1, width: 4 },
    });
    let args = launch_args(&slots.collect::<Vec<_>>(), &k.sizes, &k.by_value, &|m| {
        dev.encode_map(m)
    })
    .expect("the arguments");
    take_calls();
    let ran = dev
        .load_in(
            &k.code,
            &sha256(&k.code),
            &k.symbol,
            BLOCK,
            k.shared,
            k.cluster,
        )
        .map_err(|e| format!("{e:?}"))
        .and_then(|id| {
            dev.launch(0, id, &args, GRID)
                .map(|_| ())
                .map_err(|e| format!("{:?}", e.err))
        });
    assert!(ran.is_err(), "it ran");
    assert!(
        !take_calls()
            .iter()
            .any(|c| matches!(c, Call::Launch { .. })),
        "nothing was launched"
    );
}
