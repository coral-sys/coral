//! The AMDGPU metadata reader on synthetic code objects: one ELF with one note section holding the
//! metadata map, as hipcc writes it, bare or in a clang offload bundle. Controls: a kernel the map
//! does not name, a missing note, a non-ELF image, overlapping explicit arguments, a truncated map,
//! and a bundle with no or two AMDGPU entries or cut short each give `None`.

/// What the checked reader says, without its reason.
fn param_sizes(code: &[u8], name: &[u8]) -> Option<Vec<usize>> {
    crate::checks::meta::param_sizes(code, name).ok()
}

/// MessagePack writers (the subset the metadata uses).
fn s(x: &str) -> Vec<u8> {
    let mut v = vec![0xd9, u8::try_from(x.len()).unwrap()];
    v.extend_from_slice(x.as_bytes());
    v
}
fn int(x: u32) -> Vec<u8> {
    let mut v = vec![0xce];
    v.extend_from_slice(&x.to_be_bytes());
    v
}
fn map(ps: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let mut v = vec![0xde];
    v.extend_from_slice(&u16::try_from(ps.len()).unwrap().to_be_bytes());
    for (k, x) in ps {
        v.extend_from_slice(k);
        v.extend_from_slice(x);
    }
    v
}
fn arr(xs: &[Vec<u8>]) -> Vec<u8> {
    let mut v = vec![0xdc];
    v.extend_from_slice(&u16::try_from(xs.len()).unwrap().to_be_bytes());
    for x in xs {
        v.extend_from_slice(x);
    }
    v
}
fn arg(size: u32, offset: u32, kind: &str) -> Vec<u8> {
    map(&[
        (s(".size"), int(size)),
        (s(".offset"), int(offset)),
        (s(".value_kind"), s(kind)),
    ])
}

/// The metadata of one kernel `name` with arguments `args`.
fn meta(name: &str, args: Vec<Vec<u8>>) -> Vec<u8> {
    let k = map(&[
        (s(".name"), s(name)),
        (s(".symbol"), s(&format!("{name}.kd"))),
        (s(".args"), arr(&args)),
    ]);
    map(&[
        (s("amdhsa.version"), arr(&[int(1), int(2)])),
        (s("amdhsa.kernels"), arr(&[k])),
    ])
}

/// A 64-bit little-endian ELF whose one section is a note of type `ty`, name `owner`, descriptor
/// `desc`.
fn elf(owner: &[u8], ty: u32, desc: &[u8]) -> Vec<u8> {
    let pad = |n: usize| (n + 3) & !3;
    let mut note = Vec::new();
    note.extend_from_slice(&u32::try_from(owner.len()).unwrap().to_le_bytes());
    note.extend_from_slice(&u32::try_from(desc.len()).unwrap().to_le_bytes());
    note.extend_from_slice(&ty.to_le_bytes());
    note.extend_from_slice(owner);
    note.resize(12 + pad(owner.len()), 0);
    note.extend_from_slice(desc);
    note.resize(12 + pad(owner.len()) + pad(desc.len()), 0);
    let mut b = vec![0u8; 64];
    b[..4].copy_from_slice(b"\x7fELF");
    b[4] = 2;
    b[5] = 1;
    let note_off = b.len();
    b.extend_from_slice(&note);
    let shoff = b.len();
    b[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
    b[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
    b[0x3c..0x3e].copy_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&[0u8; 64]); // the null section
    let mut sh = [0u8; 64];
    sh[4..8].copy_from_slice(&7u32.to_le_bytes());
    sh[0x18..0x20].copy_from_slice(&(note_off as u64).to_le_bytes());
    sh[0x20..0x28].copy_from_slice(&(note.len() as u64).to_le_bytes());
    b.extend_from_slice(&sh);
    b
}

/// The custom all-reduce's layout: a pointer, the 128-byte RankSignals at 16, two pointers, two
/// ints, then hidden args.
fn car() -> Vec<Vec<u8>> {
    vec![
        arg(8, 0, "global_buffer"),
        arg(128, 16, "by_value"),
        arg(8, 144, "global_buffer"),
        arg(8, 152, "global_buffer"),
        arg(4, 160, "by_value"),
        arg(4, 164, "by_value"),
        arg(4, 168, "hidden_block_count_x"),
        arg(8, 176, "hidden_global_offset_x"),
    ]
}

#[test]
fn reads_the_explicit_parameter_sizes_by_name_and_by_symbol() {
    let e = elf(b"AMDGPU\0", 32, &meta("car", car()));
    assert_eq!(param_sizes(&e, b"car"), Some(vec![8, 128, 8, 8, 4, 4]));
    let by_symbol = map(&[(s(".symbol"), s("car.kd")), (s(".args"), arr(&car()))]);
    let e2 = elf(
        b"AMDGPU\0",
        32,
        &map(&[(s("amdhsa.kernels"), arr(&[by_symbol]))]),
    );
    assert_eq!(param_sizes(&e2, b"car"), Some(vec![8, 128, 8, 8, 4, 4]));
}

#[test]
fn controls_each_give_none() {
    let good = meta("car", car());
    assert_eq!(
        param_sizes(&elf(b"AMDGPU\0", 32, &good), b"other"),
        None,
        "a kernel the map does not name"
    );
    assert_eq!(
        param_sizes(&elf(b"AMDGPU\0", 1, &good), b"car"),
        None,
        "no metadata note (wrong type)"
    );
    assert_eq!(
        param_sizes(&elf(b"GNU\0", 32, &good), b"car"),
        None,
        "no metadata note (wrong owner)"
    );
    assert_eq!(
        param_sizes(
            b"not an elf at all, not an elf at all, not an elf at all, not an elf",
            b"car"
        ),
        None
    );
    let overlap = meta(
        "car",
        vec![arg(8, 0, "global_buffer"), arg(8, 4, "global_buffer")],
    );
    assert_eq!(
        param_sizes(&elf(b"AMDGPU\0", 32, &overlap), b"car"),
        None,
        "overlapping explicit arguments"
    );
    let cut = &good[..good.len() - 3];
    assert_eq!(
        param_sizes(&elf(b"AMDGPU\0", 32, cut), b"car"),
        None,
        "a truncated map"
    );
}

/// A section header table offset next to `usize::MAX` (an untrusted header field) gives `None`: the
/// reader's offset sums are checked, so they neither wrap (a release build would read other bytes)
/// nor panic (a debug build).
#[test]
fn a_header_offset_near_the_address_limit_gives_none() {
    let mut e = elf(b"AMDGPU\0", 32, &meta("car", car()));
    for shoff in [u64::MAX, u64::MAX - 1, u64::MAX - 0x1f] {
        e[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        assert_eq!(param_sizes(&e, b"car"), None, "shoff {shoff:#x}");
    }
}

/// A clang offload bundle (magic, u64 count, per entry u64 offset, size, triple length, then the
/// triple; the objects after the header), as hipcc writes a `.hsaco`.
fn bundle(entries: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut header = b"__CLANG_OFFLOAD_BUNDLE__".to_vec();
    header.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let head_len = header.len() + entries.iter().map(|(t, _)| 24 + t.len()).sum::<usize>();
    let mut offset = head_len;
    let mut body = Vec::new();
    for (triple, object) in entries {
        header.extend_from_slice(&(offset as u64).to_le_bytes());
        header.extend_from_slice(&(object.len() as u64).to_le_bytes());
        header.extend_from_slice(&(triple.len() as u64).to_le_bytes());
        header.extend_from_slice(triple);
        offset += object.len();
        body.extend_from_slice(object);
    }
    header.extend_from_slice(&body);
    header
}

/// **A bundled code object reads as its one AMDGPU entry** (beside the empty host entry, as hipcc
/// writes it), either triple spelling. Controls: no AMDGPU entry, two of them, a cut header and an
/// entry past the end each give `None`.
#[test]
fn a_bundle_reads_through_its_one_amdgpu_entry() {
    let e = elf(b"AMDGPU\0", 32, &meta("car", car()));
    let host: &[u8] = b"host-x86_64-unknown-linux-gnu-";
    for triple in [
        &b"hipv4-amdgcn-amd-amdhsa--gfx90a"[..],
        &b"hip-amdgcn-amd-amdhsa--gfx90a"[..],
    ] {
        let b = bundle(&[(host, &[]), (triple, &e)]);
        assert_eq!(
            param_sizes(&b, b"car"),
            Some(vec![8, 128, 8, 8, 4, 4]),
            "{}",
            String::from_utf8_lossy(triple)
        );
    }
    assert_eq!(
        param_sizes(&bundle(&[(host, &e)]), b"car"),
        None,
        "no AMDGPU entry"
    );
    let two = bundle(&[
        (b"hipv4-amdgcn-amd-amdhsa--gfx90a", &e),
        (b"hipv4-amdgcn-amd-amdhsa--gfx942", &e),
    ]);
    assert_eq!(param_sizes(&two, b"car"), None, "two AMDGPU entries");
    let good = bundle(&[(host, &[]), (b"hipv4-amdgcn-amd-amdhsa--gfx90a", &e)]);
    assert_eq!(param_sizes(&good[..40], b"car"), None, "a cut header");
    assert_eq!(
        param_sizes(&good[..good.len() - 1], b"car"),
        None,
        "an entry past the end"
    );
}

/// **A runtime with no parameter query (HIP) launches a struct kernel its code object describes**:
/// the custom all-reduce's argument list (a pointer, the 128-byte RankSignals blob, two pointers,
/// two 4-byte ints) fits the sizes read from the metadata and reaches the vendor launch. Controls:
/// the same image under a name its metadata does not list has no sizes, so its registration is
/// refused; a 120-byte struct for the 128-byte parameter is refused at launch.
#[test]
fn a_runtime_without_a_param_query_launches_a_struct_kernel_its_code_object_describes() {
    use super::*;
    let code = elf(b"AMDGPU\0", 32, &meta("car", car()));
    let pin = PinnedBytes::check(&code, &sha256(&code)).expect("pinned");
    let mut syms = fake();
    syms.func_get_param_info = None;
    syms.param_sizes_in = Some(param_sizes);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&pin, c"car", [1; 3], [1; 3], 0, false)
        .expect("registered");
    // Negative control: a kernel its code object does not describe.
    let other = rt.register_pinned(&pin, c"other", [1; 3], [1; 3], 0, false);
    assert_eq!(
        other.err(),
        Some(VendorError::NOT_SUPPORTED),
        "no sizes: refused at registration"
    );
    assert_eq!(rt.kernel_param_sizes(k), Some(vec![8, 128, 8, 8, 4, 4]));
    let signals: Vec<u8> = vec![0; 128];
    let mut a = KernelArgs::new();
    a.push_device_addr(0x1000);
    a.push_blob(&signals);
    a.push_device_addr(0x2000).push_device_addr(0x3000);
    a.push_i32(1);
    a.push_i32(2);
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &a, None)),
        0,
        "the described struct kernel launches"
    );
    // Control: a struct argument of the wrong size (120 bytes for the 128-byte RankSignals) is
    // refused.
    let mut short = KernelArgs::new();
    short.push_device_addr(0x1000);
    short.push_blob(&signals[..120]);
    short.push_device_addr(0x2000).push_device_addr(0x3000);
    short.push_i32(1);
    short.push_i32(2);
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &short, None)),
        ERR_INVALID_VALUE,
        "a wrong-size struct"
    );
}
