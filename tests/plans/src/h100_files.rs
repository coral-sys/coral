//! **The H100's kernel and product files that a deployment launches**, as startup is given them,
//! without an object: for the tests that ask what startup asks of the kernels
//! (`coral_backend_gpu::backend::marks::asked_of`) and open no GPU.
use coral_backend_gpu::files::{kernel_files, pick_files, KernelFile, ObjectKind, PickFile};
use coral_backend_gpu::lib_words::product_multiples;
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_device_h100::pins::H100;
use coral_plan_ir::data::DeploymentData;
use coral_tcb::digest::sha256;
use std::collections::BTreeSet;
use std::path::Path;

/// A digest from its 64 digits.
fn pin_of(digits: &str) -> Option<[u8; 32]> {
    let bytes: Option<Vec<u8>> = (0..digits.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(digits.get(i..i + 2)?, 16).ok())
        .collect();
    bytes?.try_into().ok()
}

/// **The kernel of `entry` as startup reads it from its manifest `text` and its struct's `table`**,
/// of a kind of object whose files end in the second word of `of`. An object is not on main, so a
/// stand-in lies in its place while the manifest is read, and the manifest's own pin is put back.
///
/// # Errors
/// The manifest or the table is not as startup reads it.
pub fn without_its_object(
    of: (ObjectKind, &str),
    entry: &str,
    text: &str,
    table: Option<Vec<u8>>,
) -> Result<KernelFile, String> {
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let pin = text
        .lines()
        .find_map(|l| l.strip_prefix("code-sha256 "))
        .ok_or("no pin")?;
    let object = b"no object".to_vec();
    let given = [(
        format!("{entry}.manifest"),
        text.replace(pin, &hex(&sha256(&object))).into_bytes(),
    )];
    let tables: Vec<_> = table
        .into_iter()
        .map(|t| (format!("{entry}.fields"), t))
        .collect();
    let read = kernel_files(
        of.0,
        &given,
        &tables,
        vec![(format!("{entry}.{}", of.1), object)],
    );
    let mut k = read
        .map_err(|e| format!("{}: {:?}", e.manifest, e.why))?
        .kernels
        .pop()
        .ok_or("no kernel")?;
    k.code_sha256 = pin_of(pin).ok_or("the pin is no digest")?;
    Ok(k)
}

/// The H100's kernel files that the launches of `d` name, by the launch digests that startup gives
/// them ([`without_its_object`]).
///
/// # Errors
/// A file is not there or is not as startup reads it.
pub fn kernels_of(d: &DeploymentData) -> Result<Vec<KernelFile>, String> {
    let launches = d
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    let named: BTreeSet<&[u8]> = launches.map(|l| l.digest.as_slice()).collect();
    let mut out = Vec::new();
    let families = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/h100/kernels");
    for family in std::fs::read_dir(families).map_err(|e| e.to_string())? {
        let family = family.map_err(|e| e.to_string())?.path();
        for (entry, listed) in LAUNCH_DIGESTS {
            let Ok(text) =
                std::fs::read_to_string(family.join(format!("manifests/{entry}.manifest")))
            else {
                continue;
            };
            let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
            if !named.iter().any(|n| hex(n) == *listed)
                || !text.lines().any(|l| l.starts_with("symbol "))
            {
                continue;
            }
            let table = std::fs::read(family.join(format!("structs/{entry}.fields"))).ok();
            let k = without_its_object((ObjectKind::Cubin, "cubin"), entry, &text, table)?;
            let digest = kernel_digest(&k).ok_or("no launch digest")?;
            if hex(&digest) != *listed {
                return Err(format!("{entry}: the startup digest is {}", hex(&digest)));
            }
            out.push(k);
        }
    }
    Ok(out)
}

/// The products of the H100's matrix library that the launches of `d` name.
///
/// # Errors
/// As [`kernels_of`].
pub fn products_of(d: &DeploymentData) -> Result<Vec<PickFile>, String> {
    let named: BTreeSet<&[u8]> = d
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .map(|l| l.digest.as_slice())
        .collect();
    let files = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels/h100/kernels/cublaslt/manifests");
    let mut given = Vec::new();
    for file in std::fs::read_dir(files).map_err(|e| e.to_string())? {
        let file = file.map_err(|e| e.to_string())?.path();
        let bytes = std::fs::read(&file).map_err(|e| e.to_string())?;
        let product = pick_parts(&bytes).map_err(|e| format!("{}: {e}", file.display()))?;
        if named.contains(product.digest.as_slice()) {
            given.push((file.display().to_string(), bytes));
        }
    }
    let takes = product_multiples(H100.matrix_operand, H100.matrix_workspace);
    pick_files(given, takes).map_err(|e| format!("{}: {:?}", e.manifest, e.why))
}
