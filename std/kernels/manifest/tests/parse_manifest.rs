//! The verified manifest parser's refusals and recorded lines, on small manifests. Each case also
//! guards a planted negative control's property at run time: the header check, the version check
//! and the optional lines.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]

use coral_kernel_manifest::{
    decode_sha256, parse_manifest, AbiLine, BlockDims, CodeForm, KernelLine, ManifestTarget,
    ManifestSpan, ManifestParseError, ParsedManifest, RequiredLine,
};

const BODY: &str = "entry e\nsymbol kernel_x\ncode-sha256 ab12\nblock 128\nshared 44032\n";

fn ok(src: &str) -> ParsedManifest {
    let r = parse_manifest(src.as_bytes());
    assert!(r.is_ok(), "refused {src:?}: {r:?}");
    r.expect("checked above")
}

fn err(src: &str) -> ManifestParseError {
    let r = parse_manifest(src.as_bytes());
    assert!(r.is_err(), "accepted {src:?}: {r:?}");
    r.expect_err("checked above")
}

fn kernel(m: &ParsedManifest) -> KernelLine {
    match m.code {
        CodeForm::Kernel(k) => k,
        CodeForm::Library => panic!("a library-call manifest, not a kernel binary's"),
        CodeForm::Image => panic!("a kernel image manifest, not a kernel binary's"),
    }
}

fn text(src: &str, s: ManifestSpan) -> &str {
    &src[s.start..s.end]
}

#[test]
fn minimal_manifest() {
    let src = format!("coral-code-object 1\n{BODY}");
    let m = ok(&src);
    assert_eq!(text(&src, m.entry), "e");
    assert_eq!(text(&src, kernel(&m).symbol), "kernel_x");
    assert_eq!(text(&src, m.code_sha256), "ab12");
    assert_eq!(
        (kernel(&m).block, kernel(&m).shared),
        (BlockDims { x: 128, y: 1, z: 1 }, 44032)
    );
    assert!(m.params.is_empty() && m.consts.is_empty() && m.provenance.is_empty());
    assert_eq!(m.optional.target, None);
}

#[test]
fn header_is_required_first() {
    assert_eq!(err(BODY), ManifestParseError::Header);
    assert_eq!(err(""), ManifestParseError::Header);
    assert_eq!(
        err(&format!("\ncoral-code-object 1\n{BODY}")),
        ManifestParseError::Header
    );
    assert_eq!(
        err(&format!("{BODY}coral-code-object 1\n")),
        ManifestParseError::Header
    );
}

#[test]
fn only_version_1() {
    assert_eq!(
        err(&format!("coral-code-object 2\n{BODY}")),
        ManifestParseError::Version
    );
    assert_eq!(
        err(&format!("coral-code-object 10\n{BODY}")),
        ManifestParseError::Version
    );
    assert_eq!(
        err(&format!("coral-code-object\n{BODY}")),
        ManifestParseError::Version
    );
    assert_eq!(
        err(&format!("coral-code-object 1 x\n{BODY}")),
        ManifestParseError::Version
    );
}

#[test]
fn a_second_header_is_not_a_form() {
    let src = format!("coral-code-object 1\n{BODY}coral-code-object 1\n");
    assert!(matches!(err(&src), ManifestParseError::Line { .. }));
}

#[test]
fn optional_lines_are_recorded() {
    let src = format!(
        "coral-code-object 1\r\n{BODY}target cuda:sm_90a:32\ngrid [\"ceil(p:gvd, 32)\", \"p:gv\", \"R\"]  \n\
         code-text-sha256 77ff\ncluster 2 1 1\nmode persistent\nrows 64\n\
         provenance source a.cu 00\nprovenance image img@sha256:1\n"
    );
    let m = ok(&src);
    let o = m.optional;
    assert_eq!(o.target.map(|s| text(&src, s)), Some("cuda:sm_90a:32"));
    assert_eq!(
        o.grid.map(|s| text(&src, s)),
        Some("[\"ceil(p:gvd, 32)\", \"p:gv\", \"R\"]")
    );
    assert_eq!(o.code_text_sha256.map(|s| text(&src, s)), Some("77ff"));
    assert_eq!(o.cluster.map(|s| text(&src, s)), Some("2 1 1"));
    assert_eq!(o.mode.map(|s| text(&src, s)), Some("persistent"));
    assert_eq!(o.rows.map(|s| text(&src, s)), Some("64"));
    assert_eq!(o.vendor_lib, None);
    let prov: Vec<&str> = m.provenance.iter().map(|s| text(&src, *s)).collect();
    assert_eq!(prov, ["source a.cu 00", "image img@sha256:1"]);
}

#[test]
fn params_and_consts_in_order() {
    let src = format!(
        "coral-code-object 1\n{BODY}param a ptr 16\nconst BLOCK_M 64\nparam n i32 1 range32\nconst EVEN true\n"
    );
    let m = ok(&src);
    let params: Vec<(&str, &str, u64, Option<&str>)> = m
        .params
        .iter()
        .map(|p| {
            (
                text(&src, p.name),
                text(&src, p.kind),
                p.divisibility,
                p.hint.map(|h| text(&src, h)),
            )
        })
        .collect();
    assert_eq!(
        params,
        [("a", "ptr", 16, None), ("n", "i32", 1, Some("range32"))]
    );
    let consts: Vec<(&str, &str)> = m
        .consts
        .iter()
        .map(|c| (text(&src, c.name), text(&src, c.value)))
        .collect();
    assert_eq!(consts, [("BLOCK_M", "64"), ("EVEN", "true")]);
}

#[test]
fn malformed_lines_are_refused() {
    let base = format!("coral-code-object 1\n{BODY}");
    let at = base.len();
    let refuse = |extra: &str| err(&format!("{base}{extra}\n"));
    assert_eq!(refuse("bogus 1"), ManifestParseError::Line { at });
    assert_eq!(refuse("target"), ManifestParseError::Line { at });
    assert_eq!(refuse("param a ptr"), ManifestParseError::Line { at });
    assert_eq!(refuse("const A"), ManifestParseError::Line { at });
    assert_eq!(refuse("const A 1 2"), ManifestParseError::Line { at });
    assert_eq!(refuse("entry f"), ManifestParseError::Duplicate { at });
    assert_eq!(
        refuse("target x:y:1\ntarget x:y:1"),
        ManifestParseError::Duplicate {
            at: at + "target x:y:1\n".len()
        }
    );
    assert_eq!(refuse("param a ptr x"), ManifestParseError::Number { at });
    assert_eq!(
        refuse("param a ptr 16 range32 y"),
        ManifestParseError::Line { at }
    );
    assert_eq!(refuse("param a ptr +1"), ManifestParseError::Number { at });
    assert_eq!(
        refuse("param a ptr 18446744073709551616"),
        ManifestParseError::Number { at }
    );
    assert_eq!(
        ok(&format!("{base}param a ptr 18446744073709551615\n")).params[0].divisibility,
        u64::MAX
    );
    let big_block =
        "coral-code-object 1\nentry e\nsymbol s\ncode-sha256 ab\nblock 4294967296\nshared 0\n";
    assert!(matches!(err(big_block), ManifestParseError::Number { .. }));
}

#[test]
fn required_lines() {
    let drop = |key: &str| {
        let body: String = BODY
            .lines()
            .filter(|l| !l.starts_with(key))
            .map(|l| format!("{l}\n"))
            .collect();
        err(&format!("coral-code-object 1\n{body}"))
    };
    assert_eq!(
        drop("entry"),
        ManifestParseError::Missing {
            line: RequiredLine::Entry
        }
    );
    assert_eq!(
        drop("symbol"),
        ManifestParseError::Missing {
            line: RequiredLine::Symbol
        }
    );
    assert_eq!(
        drop("code-sha256"),
        ManifestParseError::Missing {
            line: RequiredLine::CodeSha256
        }
    );
    assert_eq!(
        drop("block"),
        ManifestParseError::Missing {
            line: RequiredLine::Block
        }
    );
    assert_eq!(
        drop("shared"),
        ManifestParseError::Missing {
            line: RequiredLine::Shared
        }
    );
}

#[test]
fn blank_lines_and_no_trailing_newline() {
    let src = format!("coral-code-object 1\n\n  \n{}", BODY.trim_end());
    assert_eq!(kernel(&ok(&src)).shared, 44032);
}

#[test]
fn block_dimensions() {
    let with_block = |b: &str| {
        parse_manifest(
            format!(
                "coral-code-object 1\nentry e\nsymbol s\ncode-sha256 ab\nblock {b}\nshared 0\n"
            )
            .as_bytes(),
        )
        .map(|m| kernel(&m).block)
    };
    assert_eq!(with_block("64x16"), Ok(BlockDims { x: 64, y: 16, z: 1 }));
    assert_eq!(with_block("8x4x2"), Ok(BlockDims { x: 8, y: 4, z: 2 }));
    for bad in ["64x", "x16", "1x2x3x4", "64X16", "4294967296x1", "1xx2"] {
        assert!(
            matches!(with_block(bad), Err(ManifestParseError::Number { .. })),
            "{bad}"
        );
    }
}

#[test]
fn family_lines_in_order() {
    let src = format!(
        "coral-code-object 1\n{BODY}family dims n rows\nfamily param y opt readwrite f32 contiguous rows*n  \n\
         family rel Divides 16 n\nfamily end\n"
    );
    let m = ok(&src);
    let fam: Vec<&str> = m.family.iter().map(|s| text(&src, *s)).collect();
    assert_eq!(
        fam,
        [
            "dims n rows",
            "param y opt readwrite f32 contiguous rows*n",
            "rel Divides 16 n",
            "end"
        ]
    );
    assert!(matches!(
        err(&format!("coral-code-object 1\n{BODY}family\n")),
        ManifestParseError::Line { .. }
    ));
}

fn target(t: &str) -> Result<Option<(String, String, u32)>, ManifestParseError> {
    let src = format!("coral-code-object 1\n{BODY}target {t}\n");
    let m = parse_manifest(src.as_bytes())?;
    Ok(m.target.map(|g: ManifestTarget| {
        (
            text(&src, g.vendor).to_string(),
            text(&src, g.arch).to_string(),
            g.warp,
        )
    }))
}

fn want(
    vendor: &str,
    arch: &str,
    warp: u32,
) -> Result<Option<(String, String, u32)>, ManifestParseError> {
    Ok(Some((vendor.to_string(), arch.to_string(), warp)))
}

#[test]
fn target_lines_are_typed() {
    assert_eq!(target("cuda:sm_90:32"), want("cuda", "sm_90", 32));
    assert_eq!(target("cuda:sm_90a:32"), want("cuda", "sm_90a", 32));
    assert_eq!(target("hip:gfx90a:64"), want("hip", "gfx90a", 64));
    assert_eq!(target("x:y:0"), want("x", "y", 0));
    assert_eq!(target("cpu:host:0"), want("cpu", "host", 0));
    let none = format!("coral-code-object 1\n{BODY}");
    assert_eq!(ok(&none).target, None);
}

#[test]
fn malformed_targets_are_refused() {
    let at = format!("coral-code-object 1\n{BODY}").len();
    for bad in [
        "cpu",
        "cpu::0",
        "cuda::32",
        ":sm_90:32",
        "cuda:sm_90:",
        "cuda:sm_90",
        "cuda:sm_90:32:1",
        "cuda:sm_90:4294967296",
        "cuda:sm_90:+32",
        "cuda:sm_90:3x",
    ] {
        assert_eq!(target(bad), Err(ManifestParseError::Target { at }), "{bad}");
    }
    assert_eq!(
        target("cuda:sm_90:32 extra"),
        Err(ManifestParseError::Line { at })
    );
}

#[test]
fn code_digest_decodes_64_lowercase_hex_digits() {
    let hex = "8ae0ca443edb10a538397f6366fabf377fa4267ebdaca13541726946127512a4";
    let digest = |h: &str| {
        decode_sha256(
            h.as_bytes(),
            ManifestSpan {
                start: 0,
                end: h.len(),
            },
        )
    };
    let d = digest(hex);
    assert_eq!(d.map(|d| d[0]), Some(0x8a));
    assert_eq!(d.map(|d| d[31]), Some(0xa4));
    let back: Option<String> = d.map(|d| d.iter().map(|b| format!("{b:02x}")).collect());
    assert_eq!(back.as_deref(), Some(hex));
    assert_eq!(digest(&hex.to_uppercase()), None, "uppercase");
    assert_eq!(digest(&hex[..63]), None, "63 digits");
    assert_eq!(digest(&format!("{hex}0")), None, "65 digits");
    assert_eq!(digest(&format!("{}g", &hex[..63])), None, "non-hex");
    assert_eq!(
        decode_sha256(hex.as_bytes(), ManifestSpan { start: 1, end: 65 }),
        None,
        "out of bounds"
    );
    assert_eq!(
        decode_sha256(hex.as_bytes(), ManifestSpan { start: 10, end: 5 }),
        None,
        "reversed span"
    );
    let src =
        format!("coral-code-object 1\nentry e\nsymbol s\ncode-sha256 {hex}\nblock 1\nshared 0\n");
    let m = ok(&src);
    assert_eq!(decode_sha256(src.as_bytes(), m.code_sha256), d);
}

/// A library call's manifest: `vendor-lib` names the library, `code-sha256` digests its file, and
/// the kernel binary's lines are absent.
const LIB_BODY: &str =
    "entry gemm_m1\ncode-sha256 ab12\nvendor-lib libx.so.1\nrows 0 1\nfamily algo 00\n";

#[test]
fn library_call_manifest_has_no_kernel_lines() {
    let src = format!("coral-code-object 1\n{LIB_BODY}");
    let m = ok(&src);
    assert_eq!(m.code, CodeForm::Library);
    assert_eq!(
        m.optional.vendor_lib.map(|s| text(&src, s)),
        Some("libx.so.1")
    );
    assert_eq!(text(&src, m.code_sha256), "ab12");
    assert_eq!(m.optional.rows.map(|s| text(&src, s)), Some("0 1"));
}

#[test]
fn a_kernel_line_in_a_library_manifest_is_refused() {
    // Negative controls: each kernel binary line, added to a library call's manifest (planted
    // control `mut-manifest-library-takes-symbol` drops the first).
    let with = |extra: &str| err(&format!("coral-code-object 1\n{LIB_BODY}{extra}\n"));
    assert_eq!(
        with("symbol k"),
        ManifestParseError::KernelLineInLibrary {
            line: RequiredLine::Symbol
        }
    );
    assert_eq!(
        with("block 128"),
        ManifestParseError::KernelLineInLibrary {
            line: RequiredLine::Block
        }
    );
    assert_eq!(
        with("shared 0"),
        ManifestParseError::KernelLineInLibrary {
            line: RequiredLine::Shared
        }
    );
    let no_entry: String = LIB_BODY
        .lines()
        .filter(|l| !l.starts_with("entry"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        err(&format!("coral-code-object 1\n{no_entry}")),
        ManifestParseError::Missing {
            line: RequiredLine::Entry
        }
    );
}

/// A kernel image's manifest: one code object (`code-sha256` once), one
/// `kernel <symbol> <block> <shared>` line per entry.
const IMAGE_BODY: &str =
    "entry m\ntarget cuda:sm_90:32\ncode-sha256 ab12\nkernel k_a 256 0\nkernel k_b 64x2 1024\n";

#[test]
fn image_manifest_records_each_kernel_line() {
    let src = format!("coral-code-object 1\n{IMAGE_BODY}provenance source m.cu 00\n");
    let m = ok(&src);
    assert_eq!(m.code, CodeForm::Image);
    assert_eq!(text(&src, m.code_sha256), "ab12");
    let got: Vec<(&str, BlockDims, u32)> = m
        .kernels
        .iter()
        .map(|k| (text(&src, k.symbol), k.block, k.shared))
        .collect();
    assert_eq!(
        got,
        [
            ("k_a", BlockDims { x: 256, y: 1, z: 1 }, 0),
            ("k_b", BlockDims { x: 64, y: 2, z: 1 }, 1024)
        ]
    );
    assert_eq!(m.provenance.len(), 1);
    // A kernel binary records no kernel lines.
    assert!(ok(&format!("coral-code-object 1\n{BODY}"))
        .kernels
        .is_empty());
}

#[test]
fn image_forms_do_not_mix() {
    // Negative controls: a kernel binary's line in an image (planted control
    // `mut-manifest-image-takes-shared` keeps the `shared` line), and an image that is also a
    // vendor library call (`mut-manifest-image-takes-library`).
    let with = |extra: &str| err(&format!("coral-code-object 1\n{IMAGE_BODY}{extra}\n"));
    assert_eq!(
        with("symbol k"),
        ManifestParseError::KernelLineInImage {
            line: RequiredLine::Symbol
        }
    );
    assert_eq!(
        with("block 128"),
        ManifestParseError::KernelLineInImage {
            line: RequiredLine::Block
        }
    );
    assert_eq!(
        with("shared 0"),
        ManifestParseError::KernelLineInImage {
            line: RequiredLine::Shared
        }
    );
    assert_eq!(
        with("vendor-lib libx.so"),
        ManifestParseError::ImageWithLibrary
    );
    // A kernel binary followed by a kernel line is an image with the binary's lines.
    assert_eq!(
        err(&format!("coral-code-object 1\n{BODY}kernel k_a 256 0\n")),
        ManifestParseError::KernelLineInImage {
            line: RequiredLine::Symbol
        }
    );
}

#[test]
fn image_kernel_lines_are_checked() {
    // Negative control: two kernel lines naming one symbol (planted control
    // `mut-manifest-duplicate-kernel`).
    let dup = format!("coral-code-object 1\n{IMAGE_BODY}kernel k_a 128 0\n");
    assert_eq!(
        err(&dup),
        ManifestParseError::DuplicateKernel {
            at: dup.rfind("kernel k_a").expect("line")
        }
    );
    // A symbol that only shares a prefix is another symbol.
    assert_eq!(
        ok(&format!(
            "coral-code-object 1\n{IMAGE_BODY}kernel k_a2 128 0\n"
        ))
        .kernels
        .len(),
        3
    );
    let line = |l: &str| format!("coral-code-object 1\n{IMAGE_BODY}{l}\n");
    let at = |src: &str| src.rfind("kernel").expect("line");
    for bad in ["kernel k_c 256", "kernel k_c 256 0 extra", "kernel"] {
        let src = line(bad);
        assert_eq!(
            err(&src),
            ManifestParseError::Line { at: at(&src) },
            "{bad}"
        );
    }
    for bad in [
        "kernel k_c 2x2x2x2 0",
        "kernel k_c 256 -1",
        "kernel k_c 256 4294967296",
    ] {
        let src = line(bad);
        assert_eq!(
            err(&src),
            ManifestParseError::Number { at: at(&src) },
            "{bad}"
        );
    }
}

#[test]
fn an_image_needs_its_required_lines() {
    // Negative controls: an image without `code-sha256`, and a manifest with zero kernel lines and
    // no kernel binary lines (it is a kernel binary missing its `symbol`).
    let no_digest: String = IMAGE_BODY
        .lines()
        .filter(|l| !l.starts_with("code-sha256"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        err(&format!("coral-code-object 1\n{no_digest}")),
        ManifestParseError::Missing {
            line: RequiredLine::CodeSha256
        }
    );
    let no_kernels: String = IMAGE_BODY
        .lines()
        .filter(|l| !l.starts_with("kernel"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        err(&format!("coral-code-object 1\n{no_kernels}")),
        ManifestParseError::Missing {
            line: RequiredLine::Symbol
        }
    );
}

/// `abi <offset> <size>` lines are kept in order; a line with another token count or a non-number
/// is refused.
#[test]
fn abi_lines_are_recorded_in_order_and_malformed_ones_refused() {
    let m = ok(&format!(
        "coral-code-object 1\n{BODY}param x ptr 16\nabi 0 8\nabi 8 4\n"
    ));
    assert_eq!(
        m.abis,
        vec![
            AbiLine { offset: 0, size: 8 },
            AbiLine { offset: 8, size: 4 }
        ]
    );
    assert!(ok(&format!("coral-code-object 1\n{BODY}")).abis.is_empty());
    for bad in ["abi 0\n", "abi 0 8 1\n", "abi x 8\n", "abi 0 -1\n"] {
        let e = err(&format!("coral-code-object 1\n{BODY}{bad}"));
        assert!(
            matches!(
                e,
                ManifestParseError::Line { .. } | ManifestParseError::Number { .. }
            ),
            "{bad:?}: {e:?}"
        );
    }
}

/// The optional `pdl <rest>` line is kept once (its value is the rest of the line); a second one is
/// refused.
#[test]
fn pdl_line_is_optional_once() {
    let src = format!("coral-code-object 1\n{BODY}pdl wait-first\n");
    let m = ok(&src);
    assert_eq!(m.optional.pdl.map(|s| text(&src, s)), Some("wait-first"));
    assert!(ok(&format!("coral-code-object 1\n{BODY}"))
        .optional
        .pdl
        .is_none());
    assert!(matches!(
        err(&format!("coral-code-object 1\n{BODY}pdl a\npdl b\n")),
        ManifestParseError::Duplicate { .. }
    ));
}
