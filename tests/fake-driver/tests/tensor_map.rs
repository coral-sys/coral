//! **A tensor map from the plan's pointer to the graph's node** (compiled only with
//! `--cfg coral_fake_driver`), on the fake NVIDIA driver with an encoder that writes down what it
//! was asked: the driver is asked for the map's own numbers, each in its place, and for nothing
//! that it may not be asked for; its 128 bytes are the launch's; and a captured node has to give
//! the same back. It shows our calls, and nothing of what a tensor map means or of a GPU.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_cuda::CudaGpu;
use coral_driver_cuda::tensormap::{MapBytes, P32, P64};
use coral_driver_cuda::TensorMapEncoder;
use coral_backend_gpu::backend::REFUSED_BY_VALUE_HERE;
use coral_backend_gpu::device::CaptureCall;
use coral_backend_gpu::layout::{ByValue, ByteRun, Holds, Map, MapAt, SizeExpr, StructBytes};
use coral_backend_gpu::pack::{launch_args, ArgumentPackingRefusal, PackedArgs, Slot};
use coral_fake_driver::maps::{encode, encoded};
use coral_fake_driver::{fake_cuda_device, fake_cuda_device_edited, fake_device_with};
use coral_driver_ffi::{CoreSyms, Handle, LoadedLibrary, VendorError};
use coral_ffi_fakes::graph::register_params;
use std::ffi::{c_int, c_uint, c_void};

/// The fake's own encoder, which refuses an address that ends in 0x40 with code 7, as a driver may
/// refuse what our check lets through.
unsafe extern "C" fn stand_in(
    map: *mut MapBytes,
    dtype: u32,
    rank: u32,
    addr: *mut c_void,
    dims: P64,
    strides: P64,
    tile: P32,
    steps: P32,
    interleave: u32,
    swizzle: u32,
    l2: u32,
    fill: u32,
) -> c_int {
    if addr as u64 & 0xff == 0x40 {
        return 7;
    }
    // SAFETY: the caller's own arguments.
    unsafe {
        encode(
            map, dtype, rank, addr, dims, strides, tile, steps, interleave, swizzle, l2, fill,
        )
    }
}

/// A fake H100 with the stand-in for its encoder.
fn gpu(edit: fn(&mut CoreSyms)) -> CudaGpu {
    let mut gpu = fake_cuda_device_edited(0, None, edit).expect("the fake H100");
    let hold = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    // SAFETY: the stand-in has the driver's signature and writes only the map.
    gpu.fake_maps(unsafe { TensorMapEncoder::with_entry(stand_in, hold) });
    gpu
}

/// A map of three dimensions, every number another one.
fn map() -> MapAt {
    MapAt {
        addr: 0x7000_0000_1230,
        elem: 9,
        dims: vec![2048, 48, 3],
        strides: vec![4096, 4096 * 64],
        tile: vec![8, 32, 2],
        swizzle: 4,
        l2: 2,
        fill: 1,
    }
}

/// **The driver is asked for the map's own numbers, each in its place**, at one to five dimensions,
/// and its bytes and its refusal come back. It is not asked for an address off 16, an element type
/// off the list, no rows, or two batches in one place, each of which the stand-in would have
/// answered.
#[test]
fn the_driver_is_asked_for_the_map_and_for_nothing_else() {
    let gpu = gpu(|_| {});
    let five = MapAt {
        dims: vec![64, 2, 3, 4, 5],
        strides: vec![128, 256, 768, 3072],
        tile: vec![8, 1, 2, 3, 4],
        ..map()
    };
    let one = MapAt {
        dims: vec![64],
        strides: vec![],
        tile: vec![16],
        ..map()
    };
    for m in [map(), five, one] {
        assert_eq!(gpu.encode_map(&m), Ok(encoded(&m)), "{m:?}");
    }
    assert_eq!(
        gpu.encode_map(&MapAt {
            addr: 0x1040,
            ..map()
        })
        .expect_err("the driver's refusal")
        .code(),
        7
    );
    let edits: [fn(&mut MapAt); 4] = [
        |m| m.addr += 8,
        |m| m.elem = 1,
        |m| m.dims[1] = 0,
        |m| m.strides[1] = 0,
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut m = map();
        edit(&mut m);
        assert_eq!(
            gpu.encode_map(&m),
            Err(VendorError::INVALID_VALUE),
            "edit {i}"
        );
    }
}

/// **Every fake H100 has the encoder**, so a server on the fake loads and launches a kernel that
/// takes a map, as on a card.
#[test]
fn a_fake_h100_encodes_as_it_is_opened() {
    let mut gpu = fake_cuda_device(0, None).expect("the fake H100");
    assert_eq!(
        (gpu.open_maps(), gpu.encode_map(&map())),
        (Ok(()), Ok(encoded(&map())))
    );
    let mut other = map();
    other.dims[1] += 1;
    assert_ne!(encoded(&other), encoded(&map()), "a map of one row more");
}

/// **A HIP GPU has no encoder**: it opens none, by name, and encodes nothing.
#[test]
fn a_hip_gpu_has_no_encoder() {
    let mut hip = fake_device_with(0, |_| {}).expect("the fake MI210");
    assert_eq!(hip.open_maps(), Err(REFUSED_BY_VALUE_HERE));
    assert_eq!(hip.encode_map(&map()), Err(VendorError::INVALID_VALUE));
}

/// A struct of a number and a map of `[2048, that number]` bf16, with padding between them.
fn with_map() -> ByValue {
    let run = |at, bytes, run| ByteRun { at, bytes, run };
    let spans = vec![
        run(0, 4, Holds::Number),
        run(4, 124, Holds::Pad),
        run(128, 128, Holds::Map),
    ];
    let steps = vec![
        SizeExpr::Constant(2048),
        SizeExpr::Arg(0),
        SizeExpr::Constant(4096),
        SizeExpr::Constant(8),
    ];
    let map = Map {
        elem: 9,
        dims: vec![0, 1],
        strides: vec![2],
        tile: vec![3, 1],
        swizzle: 4,
        l2: 2,
        fill: 0,
        written: false,
    };
    ByValue {
        param: 0,
        fields: StructBytes { bytes: 256, spans },
        steps,
        maps: vec![map],
    }
}

/// The struct's bytes for 32 rows at `addr`, by the encoder of `gpu`.
fn packed(gpu: &CudaGpu, addr: u64) -> Result<PackedArgs, ArgumentPackingRefusal> {
    let slots = [
        Slot::Scalar {
            value: 32,
            width: 4,
        },
        Slot::Ptr(addr),
    ];
    launch_args(&slots, &[256], &[with_map()], &|m| gpu.encode_map(m))
}

/// The recorder's launch, with one bit of the map changed first.
unsafe extern "C" fn changed_launch(
    f: Handle,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    shared: c_uint,
    stream: Handle,
    params: *mut Handle,
    extra: *mut Handle,
) -> c_int {
    // SAFETY: the kernel has one parameter, of 256 bytes; the runtime passes a pointer to it.
    let mut bytes = unsafe { (*params).cast::<[u8; 256]>().read_unaligned() };
    bytes[128 + 77] ^= 1;
    let mut table = [(&raw mut bytes).cast()];
    // SAFETY: the recorder's own launch, which copies the parameter before it returns.
    unsafe {
        (coral_ffi_fakes::cuda::recording_syms().launch_kernel)(
            f,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            shared,
            stream,
            table.as_mut_ptr(),
            extra,
        )
    }
}

/// **The driver's bytes are the map's place in the struct, whole, and a captured node has to give
/// them back**: with one bit of them changed on the way into the node the capture is refused. The
/// driver's refusal refuses the launch and names the argument.
#[test]
fn the_drivers_bytes_go_into_the_node_unchanged() {
    let captured = |mut gpu: CudaGpu| {
        let args = packed(&gpu, 0x5000).expect("packs");
        let want = MapAt {
            addr: 0x5000,
            elem: 9,
            dims: vec![2048, 32],
            strides: vec![4096],
            tile: vec![8, 32],
            swizzle: 4,
            l2: 2,
            fill: 0,
        };
        let got = args.args().param_bytes();
        assert_eq!(
            (&got[..4], &got[4..128], &got[128..]),
            (&[32, 0, 0, 0][..], &[0; 124][..], &encoded(&want)[..])
        );
        let code = b"a fake code object: a struct with a tensor map\0";
        register_params("k_map", &[256]);
        let id = gpu
            .load(code, &coral_tcb::digest::sha256(code), c"k_map", [1; 3], 0)
            .expect("the kernel");
        gpu.capture(&[CaptureCall::Kernel {
            id,
            args: &args,
            grid: [1; 3],
        }])
        .map(drop)
    };
    captured(gpu(|_| {})).expect("the encoder's bytes come back");
    captured(gpu(|s| s.launch_kernel = changed_launch)).expect_err("one bit of the map is another");
    let refused = packed(&gpu(|_| {}), 0x5040).map(|p| p.args().param_bytes());
    assert!(
        matches!(refused, Err(ArgumentPackingRefusal::Encode { slot: 1, err }) if err.code() == 7),
        "{refused:?}"
    );
}
