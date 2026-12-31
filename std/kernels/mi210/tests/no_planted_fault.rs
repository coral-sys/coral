//! The folder the server's opener pins holds no kernel that is broken on purpose. Those that
//! `qualify` has to refuse are in `tests/planted`. Two things tell one: its build spec has a field
//! `planted`, and its spec and its build manifest name the `*_MUT_*` define that breaks it (as a
//! define, a compiler flag or a constant). An `own/` manifest says neither, so it is held to the
//! build manifest of its entry: the same object, in this folder. Controls: each of these put back
//! is refused. What no test here sees is a broken source under an innocent name.
use std::collections::BTreeMap;
use std::path::Path;

type Failure = Box<dyn std::error::Error>;
/// Each file's text, by its file name.
type Files = BTreeMap<String, String>;

/// The files of `dir` with extension `ext`, with `deep` those of its subdirectories too.
fn read(dir: &Path, ext: &str, deep: bool, out: &mut Files) -> Result<(), Failure> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            if deep {
                read(&p, ext, deep, out)?;
            }
        } else if p.extension().is_some_and(|x| x == ext) {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or("a file name that is not UTF-8")?;
            if out
                .insert(name.to_string(), std::fs::read_to_string(&p)?)
                .is_some()
            {
                return Err(format!("{name}: two files").into());
            }
        }
    }
    Ok(())
}

/// The build manifests with the build specs, and the `own/` manifests, of the served folder.
fn served() -> Result<(Files, Files), Failure> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/gfx90a");
    let (mut builds, mut own) = (Files::new(), Files::new());
    read(&dir.join("manifests"), "manifest", false, &mut builds)?;
    read(&dir.join("specs"), "json", false, &mut builds)?;
    read(&dir.join("own"), "manifest", true, &mut own)?;
    Ok((builds, own))
}

fn code_sha(text: &str) -> Option<&str> {
    text.lines().find_map(|l| l.strip_prefix("code-sha256 "))
}

/// Why the folder is refused: a build file that says `planted` or names a `*_MUT_*` define, or an
/// `own/` manifest that is not of a build in it.
fn refusals(builds: &Files, own: &Files) -> Vec<String> {
    let planted = |t: &str| t.contains("_MUT_") || t.contains("\"planted\"");
    let mut out: Vec<String> = builds
        .iter()
        .filter(|(_, t)| planted(t))
        .map(|(n, _)| format!("{n}: a planted fault"))
        .collect();
    out.extend(own.iter().filter_map(|(n, t)| {
        let build = builds.get(n).and_then(|b| code_sha(b));
        (build.is_none() || build != code_sha(t))
            .then(|| format!("own {n}: not the object of a build manifest here"))
    }));
    out
}

#[test]
fn the_served_folder_holds_no_planted_fault() -> Result<(), Failure> {
    let (builds, own) = served()?;
    let specs = builds.keys().filter(|n| n.ends_with(".json")).count();
    assert!(
        specs > 100 && builds.len() - specs > 100 && own.len() > 40,
        "{} files, {} own",
        builds.len(),
        own.len()
    );
    assert_eq!(refusals(&builds, &own), Vec::<String>::new());
    Ok(())
}

#[test]
fn a_planted_fault_put_back_is_refused() -> Result<(), Failure> {
    let (mut builds, mut own) = served()?;
    // The right build with the one line its planted twin adds.
    let name = "sample_bf16_mut_wrong_key.manifest";
    let right = builds
        .get("sample_bf16.manifest")
        .ok_or("no sampler")?
        .clone();
    let bad = right.replacen(
        "provenance ",
        "const SAMPLE_MUT_WRONG_KEY 1\nprovenance ",
        1,
    );
    assert_ne!(bad, right);
    builds.insert(name.to_string(), bad);
    assert_eq!(
        refusals(&builds, &own),
        [format!("{name}: a planted fault")]
    );
    builds.remove(name);
    // The same as a compiler flag alone, which is how a spec without defines would state it.
    let bad = right.replacen(" -O3", " -O3 -DSAMPLE_MUT_WRONG_KEY=1", 1);
    assert_ne!(bad, right);
    builds.insert(name.to_string(), bad);
    assert_eq!(
        refusals(&builds, &own),
        [format!("{name}: a planted fault")]
    );
    builds.remove(name);

    let spec = builds
        .get("sample_bf16.json")
        .ok_or("no sampler spec")?
        .clone();
    let with = |field: &str| spec.replacen("\n}", &format!(",\n {field}\n}}"), 1);
    let specs = [
        with("\"defines\": {\"SAMPLE_MUT_WRONG_KEY\": 1}"),
        with("\"planted\" : \"draw\""),
    ];
    for bad in specs {
        assert_ne!(bad, spec);
        builds.insert("sample_bf16_again.json".to_string(), bad);
        assert_eq!(
            refusals(&builds, &own),
            ["sample_bf16_again.json: a planted fault"]
        );
        builds.remove("sample_bf16_again.json");
    }

    let right = own
        .get("sample_bf16.manifest")
        .ok_or("no own sampler")?
        .clone();
    own.insert(name.to_string(), right.clone());
    assert_eq!(
        refusals(&builds, &own),
        [format!(
            "own {name}: not the object of a build manifest here"
        )]
    );
    own.remove(name);
    // Under the right entry's name, the planted object is another object.
    let sha = code_sha(&right).ok_or("no code-sha256")?;
    own.insert(
        "sample_bf16.manifest".to_string(),
        right.replace(sha, &"0".repeat(64)),
    );
    assert_eq!(
        refusals(&builds, &own),
        ["own sample_bf16.manifest: not the object of a build manifest here"]
    );
    Ok(())
}
