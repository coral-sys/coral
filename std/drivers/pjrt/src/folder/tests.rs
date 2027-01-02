//! The folder on this machine's own disk.
use super::*;
use crate::library::Pjrt;
use std::os::unix::fs::PermissionsExt;

/// A folder of a test's own, which is gone with it.
struct Own(PathBuf);

impl Own {
    fn new(name: &str) -> Own {
        let path = std::env::temp_dir().join(format!("programs-{name}-{}", std::process::id()));
        let _old = fs::remove_dir_all(&path);
        Own(path)
    }

    fn open(&self) -> ServersFolder<Pjrt> {
        ServersFolder::<Pjrt>::open(&self.0).expect("a folder of our own")
    }
}

impl Drop for Own {
    fn drop(&mut self) {
        let _gone = fs::remove_dir_all(&self.0);
    }
}

fn made(text: u8) -> MadeFrom {
    MadeFrom {
        text: [text; 32],
        options: [2; 32],
        library: [3; 32],
        chips: vec!["TPU v6 lite".into(); 8],
    }
}

fn there(of: &ServersFolder<Pjrt>, m: &MadeFrom) -> Option<Vec<u8>> {
    match of.read(m) {
        KeptEntry::None => None,
        KeptEntry::There(bytes) => Some(bytes),
        KeptEntry::Spoiled(why) => panic!("spoiled: {why}"),
    }
}

fn spoiled(of: &ServersFolder<Pjrt>, m: &MadeFrom) -> String {
    match of.read(m) {
        KeptEntry::Spoiled(why) => why,
        KeptEntry::None => panic!("nothing is there"),
        KeptEntry::There(_) => panic!("it was taken"),
    }
}

/// The one file of the folder with this ending.
fn file(own: &Own, ending: &str) -> PathBuf {
    let all = fs::read_dir(&own.0).expect("the folder");
    let paths = all.map(|f| f.expect("a file").path());
    let mut found = paths.filter(|p| p.extension().is_some_and(|e| e == ending));
    let one = found.next().expect("one such file");
    assert!(found.next().is_none(), "two files with the ending {ending}");
    one
}

#[test]
fn an_entry_comes_back_for_what_it_was_made_from_and_for_nothing_else() {
    let own = Own::new("back");
    let folder = own.open();
    assert_eq!(there(&folder, &made(1)), None);
    folder.write(&made(1), b"a program").expect("written");
    // A start later: the folder is there already.
    let folder = own.open();
    assert_eq!(there(&folder, &made(1)).as_deref(), Some(&b"a program"[..]));
    let others = [
        made(9),
        MadeFrom {
            options: [9; 32],
            ..made(1)
        },
        MadeFrom {
            library: [9; 32],
            ..made(1)
        },
        MadeFrom {
            chips: vec!["TPU v6 lite".into(); 4],
            ..made(1)
        },
        MadeFrom {
            chips: vec!["TPU v5 lite".into(); 8],
            ..made(1)
        },
    ];
    for other in &others {
        assert_eq!(there(&folder, other), None);
    }
    let newer = ServersFolder {
        path: own.0.clone(),
        build: [9; 32],
        of: PhantomData,
    };
    assert_eq!(there(&newer, &made(1)), None, "another build");
    folder.write(&made(1), b"made anew").expect("written again");
    assert_eq!(there(&folder, &made(1)).as_deref(), Some(&b"made anew"[..]));
}

#[test]
fn a_damaged_entry_is_told_and_never_given() {
    let own = Own::new("damaged");
    let folder = own.open();
    let write = || folder.write(&made(1), b"a program").expect("written");
    write();
    let program = file(&own, "program");
    fs::write(&program, b"a progra").expect("cut");
    assert!(spoiled(&folder, &made(1)).contains("another digest"));
    write();
    fs::write(&program, b"a prograM").expect("one letter turned");
    assert!(spoiled(&folder, &made(1)).contains("another digest"));
    write();
    fs::remove_file(file(&own, "sha256")).expect("the digest");
    assert!(spoiled(&folder, &made(1)).contains("its digest cannot be read"));
    // What a write that was cut off leaves.
    let unfinished = program.with_extension("program-unfinished");
    fs::rename(&program, unfinished).expect("renamed");
    assert_eq!(there(&folder, &made(1)), None);
}

#[test]
fn a_folder_that_others_may_write_to_is_refused() {
    let own = Own::new("open");
    let _made = own.open();
    for (mode, good) in [(0o700, true), (0o755, true), (0o720, false), (0o702, false)] {
        fs::set_permissions(&own.0, fs::Permissions::from_mode(mode)).expect("the mode");
        let said = ServersFolder::<Pjrt>::open(&own.0).err();
        assert_eq!(said.is_none(), good, "{mode:o}: {said:?}");
        assert!(good || said.is_some_and(|s| s.contains("written to by other users")));
    }
    let link = own.0.with_extension("link");
    let _old = fs::remove_file(&link);
    std::os::unix::fs::symlink(&own.0, &link).expect("a link");
    let said = ServersFolder::<Pjrt>::open(&link).err().expect("a refusal");
    fs::remove_file(&link).expect("the link");
    assert!(said.contains("a link to one"), "{said}");
}

#[test]
fn each_text_has_an_empty_folder_for_its_plan() {
    let own = Own::new("plan");
    let folder = own.open();
    let (one, two) = (folder.for_plan(&[1; 32]), folder.for_plan(&[2; 32]));
    let (one, two) = (one.expect("one"), two.expect("two"));
    assert_ne!(one, two);
    fs::write(one.join("old"), b"old").expect("a file");
    fs::write(two.join("kept"), b"kept").expect("a file");
    let again = folder.for_plan(&[1; 32]).expect("again");
    assert_eq!(again, one);
    assert_eq!(fs::read_dir(&one).expect("there").count(), 0);
    assert_eq!(fs::read_dir(&two).expect("there").count(), 1);
}
