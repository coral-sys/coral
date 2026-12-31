//! A checked checkpoint file tells the digest of the whole file. It is here because this crate
//! names both the file's check and a format; it needs no fake GPU.
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_tcb::digest::sha256;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// The digest a checked file gives is that of the whole file, not of a part.
#[test]
fn a_checked_file_gives_the_whole_files_digest() {
    let head = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    let header = [&(head.len() as u64).to_le_bytes()[..], head].concat();
    let data = vec![1, 2, 3, 4];
    let whole = file_digest(&[&header[..], &data].concat());
    let parts = [sha256(&header), sha256(&data)];
    let got = CheckpointFile::<Safetensors>::check(header, data, &whole).map(|f| f.digest());
    assert_eq!(got.ok(), Some(whole));
    assert!(
        !parts.contains(&whole),
        "control: a part has another digest"
    );
}
