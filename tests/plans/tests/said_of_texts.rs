//! **What each text of a folder says that its program takes and gives**, a line each in the form of
//! the list `programs` that `make_wires.py` reads, for a text that was written without that list.
//! `CORAL_TEXTS_OF`: the folder. The texts are of merged units, and a name is made of its digest.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_lowering_stablehlo::head::program_of;
use coral_tcb::digest::sha256;

#[test]
#[ignore = "it holds nothing: whoever writes the table reads what it prints"]
fn each_text_says_what_it_takes_and_gives() {
    let folder = std::env::var("CORAL_TEXTS_OF").expect("CORAL_TEXTS_OF names a folder");
    let files = std::fs::read_dir(folder).expect("the folder");
    let texts = files.map(|f| f.expect("a file").path());
    let mut said = 0;
    for at in texts.filter(|p| p.extension().is_some_and(|e| e == "mlir")) {
        let text = std::fs::read_to_string(&at).expect("a text");
        let own = sha256(text.as_bytes());
        let hex: String = own.iter().map(|b| format!("{b:02x}")).collect();
        let program = program_of(&text, own).unwrap_or_else(|e| panic!("{at:?}: {e:?}"));
        println!("NAME merged_{} {hex}", &hex[..12]);
        println!("PROGRAM merged_{} {program:?}", &hex[..12]);
        said += 1;
    }
    assert!(said > 0, "no text in the folder");
}
