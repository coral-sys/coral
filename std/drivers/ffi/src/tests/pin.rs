//! Unit tests and negative controls for the verified `pin` module (`PinnedBytes`,
//! `module_image_fits`).
use crate::{module_image_fits, PinnedBytes};
use coral_tcb::digest::sha256;

/// Minimal valid little-endian ELF64 image with 1 program header and 1 section header, both
/// pointing inside the image.
fn valid_elf64() -> Vec<u8> {
    // 64B ELF header + 56B Phdr (at 64) + 64B Shdr (at 120) + 16B payload (at 184) = 200B.
    let mut b = vec![0u8; 200];
    b[0..4].copy_from_slice(b"\x7fELF");
    b[4] = 2; // ELFCLASS64
    b[5] = 1; // ELFDATA2LSB
    b[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    b[0x28..0x30].copy_from_slice(&120u64.to_le_bytes()); // e_shoff
    b[0x36..0x38].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    b[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    b[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    b[0x3c..0x3e].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
                                                        // Phdr 0: p_offset = 184, p_filesz = 16
    b[64 + 8..64 + 16].copy_from_slice(&184u64.to_le_bytes());
    b[64 + 0x20..64 + 0x28].copy_from_slice(&16u64.to_le_bytes());
    // Shdr 0: sh_type = 1 (PROGBITS), sh_offset = 184, sh_size = 16
    b[120 + 4..120 + 8].copy_from_slice(&1u32.to_le_bytes());
    b[120 + 0x18..120 + 0x20].copy_from_slice(&184u64.to_le_bytes());
    b[120 + 0x20..120 + 0x28].copy_from_slice(&16u64.to_le_bytes());
    b
}

#[test]
fn pinned_bytes_matches_sha256_and_refuses_mismatch() {
    let code = b"kernel bytes\0";
    let digest = sha256(code);
    assert_eq!(
        PinnedBytes::check(code, &digest).map(|p| (p.bytes(), p.digest())),
        Ok((code.as_slice(), digest))
    );

    let mut wrong = digest;
    wrong[0] ^= 0x01;
    assert_eq!(PinnedBytes::check(code, &wrong).err(), Some(digest));
}

#[test]
fn module_image_fits_elf64_positive_and_negative_controls() {
    let good = valid_elf64();
    assert!(module_image_fits(&good));

    // SHT_NOBITS (sh_type == 8) may declare a size larger than the file.
    let mut nobits = good.clone();
    nobits[120 + 4..120 + 8].copy_from_slice(&8u32.to_le_bytes());
    nobits[120 + 0x20..120 + 0x28].copy_from_slice(&999_999u64.to_le_bytes());
    assert!(module_image_fits(&nobits));

    // Truncated section payload -> refused.
    let mut bad_sh_size = good.clone();
    bad_sh_size[120 + 0x20..120 + 0x28].copy_from_slice(&17u64.to_le_bytes());
    assert!(!module_image_fits(&bad_sh_size));

    // Truncated program segment -> refused.
    let mut bad_ph_size = good.clone();
    bad_ph_size[64 + 0x20..64 + 0x28].copy_from_slice(&17u64.to_le_bytes());
    assert!(!module_image_fits(&bad_ph_size));

    // Overflowing segment offset + size -> refused.
    let mut overflow_ph = good.clone();
    overflow_ph[64 + 8..64 + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    overflow_ph[64 + 0x20..64 + 0x28].copy_from_slice(&16u64.to_le_bytes());
    assert!(!module_image_fits(&overflow_ph));

    // Extended numbering sentinels (e_phnum == 0xffff or e_shnum == 0) -> refused.
    let mut pn_xnum = good.clone();
    pn_xnum[0x38..0x3a].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(!module_image_fits(&pn_xnum));

    let mut sh_zero = good.clone();
    sh_zero[0x3c..0x3e].copy_from_slice(&0u16.to_le_bytes());
    assert!(!module_image_fits(&sh_zero));

    // Big-endian or 32-bit ELF -> refused.
    let mut be = good.clone();
    be[5] = 2;
    assert!(!module_image_fits(&be));
    let mut elf32 = good;
    elf32[4] = 1;
    assert!(!module_image_fits(&elf32));
}

#[test]
fn module_image_fits_fatbin_bundle_refused_magics_and_ptx() {
    // Valid fatbin: header size 16, payload 8 -> 24 bytes total.
    let mut fatbin = vec![0u8; 24];
    fatbin[0..4].copy_from_slice(&[0x50, 0xed, 0x55, 0xba]);
    fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
    fatbin[8..16].copy_from_slice(&8u64.to_le_bytes());
    assert!(module_image_fits(&fatbin));
    fatbin.pop();
    assert!(!module_image_fits(&fatbin));

    // Valid clang offload bundle with 1 entry.
    let mut bundle = b"__CLANG_OFFLOAD_BUNDLE__".to_vec();
    bundle.extend_from_slice(&1u64.to_le_bytes()); // count = 1
    let id = b"hipv4-amdgcn";
    let payload_off = 24 + 8 + 24 + id.len() as u64;
    bundle.extend_from_slice(&payload_off.to_le_bytes());
    bundle.extend_from_slice(&4u64.to_le_bytes());
    bundle.extend_from_slice(&(id.len() as u64).to_le_bytes());
    bundle.extend_from_slice(id);
    bundle.extend_from_slice(&[1, 2, 3, 4]);
    assert!(module_image_fits(&bundle));
    bundle.pop();
    assert!(!module_image_fits(&bundle));

    // Huge entry count in a short bundle terminates immediately and refuses.
    let mut huge_count = b"__CLANG_OFFLOAD_BUNDLE__".to_vec();
    huge_count.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(!module_image_fits(&huge_count));

    // Refused CUDA container magics (even with trailing NUL).
    for magic in [
        [0xb1, 0x43, 0x62, 0x46],
        [0x46, 0x62, 0x43, 0xb1],
        [0x01, 0x5a, 0xe5, 0x1e],
        [0x1e, 0xe5, 0x5a, 0x01],
    ] {
        let mut container = magic.to_vec();
        container.extend_from_slice(&[0; 32]);
        assert!(!module_image_fits(&container));
    }

    // Plain PTX text needs a NUL terminator.
    assert!(module_image_fits(b".version 8.0\0"));
    assert!(!module_image_fits(b".version 8.0"));
    assert!(!module_image_fits(b""));
}
