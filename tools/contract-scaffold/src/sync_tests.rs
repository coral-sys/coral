//! The generated files are what the manifests and the contracts give, and each way they can be
//! wrong is refused.

use super::*;
use std::path::PathBuf;

fn checked_in() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std")
}

#[test]
fn the_generated_files_are_current() {
    let old = stale(&checked_in()).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        old.is_empty(),
        "out of date: {old:?}; write them with `{COMMAND}` (from coral/)"
    );
}

/// A `std` with the real manifests, by links, and generated files of its own, and an `engines`
/// beside it; both removed at the end.
struct Tree(PathBuf);

impl Tree {
    fn new(name: &str) -> Tree {
        let dir = std::env::temp_dir()
            .join(format!("coral-sync-{name}-{}", std::process::id()))
            .join("std");
        for sub in [MI210, H100_CRATE] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        for sub in [MI210, H100_CRATE] {
            let real = checked_in()
                .join(sub)
                .join("kernels")
                .canonicalize()
                .unwrap();
            std::os::unix::fs::symlink(real, dir.join(sub).join("kernels")).unwrap();
        }
        let builds = format!("{H100_CRATE}/builds.txt");
        std::fs::copy(checked_in().join(&builds), dir.join(&builds)).unwrap();
        std::fs::create_dir_all(dir.join(ENGINES)).unwrap();
        let t = Tree(dir);
        t.add(&format!("{H100_OPEN}/Cargo.toml"), "");
        t
    }
    fn change(&self, path: &str, of: impl Fn(&str) -> String) {
        let old = std::fs::read_to_string(self.0.join(path)).unwrap();
        let new = of(&old);
        assert_ne!(old, new, "the plant changes {path}");
        std::fs::write(self.0.join(path), new).unwrap();
    }
    fn add(&self, path: &str, text: &str) {
        let to = self.0.join(path);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::write(to, text).unwrap();
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        std::fs::remove_dir_all(self.0.parent().unwrap()).unwrap_or_default();
    }
}

/// The text with its two lines that hold `a` and `b` exchanged.
fn exchanged(text: &str, a: &str, b: &str) -> String {
    let mut lines: Vec<&str> = text.lines().collect();
    let at = |w: &str| lines.iter().position(|l| l.contains(w)).unwrap();
    let (i, j) = (at(a), at(b));
    lines.swap(i, j);
    lines.join("\n") + "\n"
}

/// One run writes every file, a second none; then each planted change is named, and one run repairs
/// it.
#[test]
fn a_stale_file_is_named_and_one_run_repairs_it() {
    let t = Tree::new("stale");
    let all: Vec<String> = files(&t.0).unwrap().into_iter().map(|f| f.0).collect();
    assert_eq!(
        stale(&t.0).unwrap(),
        all,
        "a file that is not there is stale"
    );
    assert_eq!(write(&t.0).unwrap(), all);
    assert_eq!(write(&t.0).unwrap(), Vec::<String>::new());

    let code = format!("{MI210}/src/binaries/code.rs");
    let digests = format!("{MI210}/src/launch_digests.rs");
    let lists = format!("{MI210}/src/picks.rs");
    let neighbour = |s: &str| {
        exchanged(
            s,
            "params: &[by(16, p(\"x_ptr\"",
            "params: &[by(2, p(\"logits\"",
        )
    };
    t.change(&code, neighbour);
    assert_eq!(
        stale(&t.0).unwrap(),
        std::slice::from_ref(&code),
        "an entry's parameters exchanged with its neighbour's"
    );
    t.change(&digests, |s| s.replacen("68178de3", "68178de4", 1));
    assert_eq!(
        stale(&t.0).unwrap(),
        [code.clone(), digests.clone()],
        "one wrong word of a launch digest"
    );
    std::fs::remove_file(t.0.join(&lists)).unwrap();
    let (mut wrote, mut lost) = (write(&t.0).unwrap(), vec![code, lists, digests]);
    wrote.sort();
    lost.sort();
    assert_eq!(wrote, lost);
    assert_eq!(stale(&t.0).unwrap(), Vec::<String>::new());
}

const NORM: &str = "//! A norm. #[kernel_contract] in a comment is no contract.\n\
    use coral_kernel_contract_forms::kernel_contract;\n\n\
    /// One.\n#[kernel_contract(\n    { binary: A, WIDTH: 4096, on: [ONE, TWO] },\n)]\n\
    #[allow(dead_code)]\npub fn norm<const WIDTH: usize>(io: X<{ WIDTH / 2 }>) {}\n\n\
    /// Two.\n#[kernel_contract({ binary: B, on: ONE })]\npub fn add_norm() {}\n";

/// The list names every contract; one that is not in it is refused as a stale file, and none is
/// passed over in silence.
#[test]
fn a_contract_is_never_forgotten() {
    assert_eq!(contracts_in(NORM).unwrap(), ["norm", "add_norm"]);
    let imports = "use coral_kernel_contract_parts::paged::{\n    Page, Table,\n};\n";
    assert_eq!(
        contracts_in(&format!("{imports}{NORM}")).unwrap(),
        ["norm", "add_norm"]
    );
    assert!(contracts_in("kernel_contract_parts; pre_kernel_contract;")
        .unwrap()
        .is_empty());
    let t = Tree::new("contracts");
    let dir = format!("{MI210}/src/contracts");
    write(&t.0).unwrap();
    t.add(&format!("{dir}/rows/norm.rs"), NORM);
    t.add(
        &format!("{dir}/paged/kv.rs"),
        "#[kernel_contract({ binary: C, on: ONE })]\npub fn kv() {}\n",
    );
    let groups = ["paged/mod.rs", "rows/mod.rs", "mod.rs"].map(|f| format!("{dir}/{f}"));
    let all = [&[ASKS.to_string(), TEXTS.to_string()], &groups[..]].concat();
    assert_eq!(write(&t.0).unwrap(), all);
    let of = std::fs::read_to_string(t.0.join(TEXTS)).unwrap();
    let kv =
        "(\"MI210\", \"kv\", coral_kernel_mi210::contracts::paged::kv::kv::declared, 1, \"\"),\n";
    let norm = "(\"MI210\", \"add_norm\", coral_kernel_mi210::contracts::rows::norm::add_norm::declared, 1, \"\"),\n";
    assert!(of.contains(kv) && of.contains(norm), "{of}");
    // How each is asked: by its counts and sizes in the header's order, a size once, a constant not
    // at all.
    let asked = |header: &str| {
        t.change(&format!("{dir}/paged/kv.rs"), |_| {
            format!("#[kernel_contract({{ binary: C, on: ONE }})]\npub fn kv{header}() {{}}\n")
        });
        write(&t.0).unwrap();
        let of = std::fs::read_to_string(t.0.join(ASKS)).unwrap();
        let calls: Vec<&str> = of.split("kv::kv::variant(").skip(1).collect();
        let [own, plans] = calls[..] else {
            panic!("two calls: {of}")
        };
        let [own, plans] = [own, plans].map(|c| c.split("))").next().unwrap().to_string());
        // A plan asks in the same way, its counts from a number of its own on.
        assert_eq!(plans.replace("(from)", "(0)").replace("from + ", ""), own);
        assert_eq!(
            plans.matches("(from").count(),
            own.matches("ParamIxWire(").count()
        );
        own
    };
    let row = "usize::try_from(row).ok()?, ";
    let header = "<const S: Pool<{ 1 }>, n: Live<ROWS>, m: Also<ROWS>, p: Live<PAGES, 1>, BLOCKS: Size, q: Param>";
    let call = "ParamIxWire(0), size(args, 0)?, ParamIxWire(1), ParamIxWire(2), size(args, 1)?, size(args, 2)?, ParamIxWire(3), ";
    assert_eq!(asked(header), format!("{row}{call}"));
    // The file as it was, whose header has nothing.
    assert_eq!(asked(""), row);
    // A digest that stands in the list stays when the list is written again.
    t.change(TEXTS, |s| {
        s.replacen("kv::declared, 1, \"\"", "kv::declared, 1, \"5e\"", 1)
    });
    assert!(std::fs::read_to_string(t.0.join(TEXTS))
        .unwrap()
        .contains("1, \"5e\"),"));
    assert_eq!(stale(&t.0).unwrap(), Vec::<String>::new());
    let text = |f: &str| std::fs::read_to_string(t.0.join(&dir).join(f)).unwrap();
    assert!(
        text("mod.rs").contains("pub mod paged;\npub mod rows;\n")
            && text("mod.rs").contains("= &[paged::ALL, rows::ALL];")
    );
    let rows =
        "    (\"norm\", norm::norm::LAUNCHES),\n    (\"add_norm\", norm::add_norm::LAUNCHES),\n";
    assert!(text("rows/mod.rs").contains("pub mod norm;\n") && text("rows/mod.rs").contains(rows));

    t.change(&groups[1], |s| {
        s.replace("    (\"add_norm\", norm::add_norm::LAUNCHES),\n", "")
    });
    assert_eq!(
        stale(&t.0).unwrap(),
        groups[1..2],
        "a function left out of the list"
    );
    write(&t.0).unwrap();
    t.add(
        &format!("{dir}/rows/embed.rs"),
        "#[kernel_contract({ binary: D, on: ONE })]\npub fn embed() {}\n",
    );
    assert_eq!(
        stale(&t.0).unwrap(),
        [ASKS.to_string(), TEXTS.to_string(), groups[1].clone()],
        "a new file that no list names"
    );
}

/// The H100's contracts stand in several crates, and its own crate names each of them; two that
/// have one module are refused.
#[test]
fn the_h100s_list_names_the_contracts_of_each_of_its_crates() {
    let t = Tree::new("crates");
    let top = format!("{H100_CRATE}/src/contracts/mod.rs");
    t.add(&format!("{H100_CRATE}-a/src/contracts/rows/norm.rs"), NORM);
    write(&t.0).unwrap();
    let rows = |file: &str| format!("{H100_CRATE}-b-c/src/contracts/rows/{file}.rs");
    t.add(
        &rows("embed"),
        "#[kernel_contract({ binary: D, on: ONE })]\npub fn embed() {}\n",
    );
    let mods = ["rows/mod.rs", "mod.rs"].map(|f| format!("{H100_CRATE}-b-c/src/contracts/{f}"));
    assert_eq!(
        write(&t.0).unwrap(),
        [
            &[top.clone(), ASKS.to_string(), TEXTS.to_string()],
            &mods[..]
        ]
        .concat()
    );
    let text = std::fs::read_to_string(t.0.join(&top)).unwrap();
    let uses = "pub mod rows {\n    pub use coral_kernel_h100_b_c::contracts::rows::embed;\n    pub use coral_kernel_h100_a::contracts::rows::norm;\n}\n";
    assert!(text.contains(uses), "{text}");
    let all =
        "&[\n    coral_kernel_h100_a::contracts::rows::ALL,\n    coral_kernel_h100_b_c::contracts::rows::ALL,\n];\n";
    assert!(text.ends_with(all), "{text}");
    let of = std::fs::read_to_string(t.0.join(TEXTS)).unwrap();
    let embed =
        "(\"H100\", \"embed\", coral_kernel_h100::contracts::rows::embed::embed::declared, 1, \"\"),\n";
    assert!(of.contains(embed), "{of}");
    t.add(&rows("norm"), NORM);
    let why = "kernels/h100-b-c: rows/norm.rs: another crate of the H100's has it too";
    assert_eq!(files(&t.0).unwrap_err(), why);
}

/// The simulated device's contracts stand in a folder beside `std`, in any file of it, and a file
/// of it without one adds none.
#[test]
fn the_simulated_devices_contracts_are_in_the_list() {
    let t = Tree::new("cpu");
    let file = |name: &str| format!("{CPU_CONTRACTS}/{name}.rs");
    t.add(&file("contracts"), NORM);
    t.add(&file("bias"), "/// What a kernel computes.\nfn bias() {}\n");
    t.add(&file("encoder"), &NORM.replace("norm", "picture_norm"));
    write(&t.0).unwrap();
    let of = std::fs::read_to_string(t.0.join(TEXTS)).unwrap();
    let norm =
        "(\"CPU\", \"norm\", coral_cpu_kernels::aux_inputs::contracts::norm::declared, 1, \"\"),\n";
    assert!(of.contains(norm), "{of}");
    let picture = "(\"CPU\", \"picture_norm\", coral_cpu_kernels::aux_inputs::encoder::picture_norm::declared, 1, \"\"),\n";
    assert!(of.contains(picture), "{of}");
    assert_eq!(of.matches("(\"CPU\", ").count(), 4, "{of}");
    t.add(&file("contracts"), "kernel_contract");
    assert!(files(&t.0)
        .unwrap_err()
        .contains("is no contract that the list can name"));
}

/// A row's own lists and structs are no rows.
#[test]
fn the_rows_of_an_attribute_are_counted() {
    assert_eq!(
        row_count("kernel_contract(\n    { binary: A, H: S { W: 8 }, on: [ONE, TWO] },\n    { binary: each B, on: ONE },\n)]\n#[allow(x)]\n"),
        2
    );
    assert_eq!(
        row_count("kernel_contract({ binary: A })]\n#[doc = \"{\"]\n"),
        1
    );
    assert_eq!(row_count("kernel_contract()]\n"), 0);
}

#[test]
fn a_contract_that_no_list_can_name_is_refused() {
    let refused = |s: &str| contracts_in(s).unwrap_err();
    let private = refused("#[kernel_contract({ binary: A, on: ONE })]\nfn norm() {}\n");
    assert_eq!(
        private,
        "`#[kernel_contract({ binary: A, on: ONE })]`: no `pub fn` follows the attribute"
    );
    let open = refused("#[kernel_contract({ binary: A\npub fn norm() {}\n");
    assert_eq!(
        open,
        "`#[kernel_contract({ binary: A`: the attribute does not end"
    );
    for hidden in [
        "use coral_kernel_contract_forms::kernel_contract as contract;\n#[contract({ binary: A })]\npub fn norm() {}\n",
        "macro_rules! many { () => { kernel_contract } }\n",
    ] {
        assert!(refused(hidden).ends_with("is no contract that the list can name"), "{hidden}");
    }
    let t = Tree::new("outside");
    t.add(&format!("{MI210}/src/contracts/norm.rs"), NORM);
    assert!(files(&t.0)
        .unwrap_err()
        .ends_with("a contract's file stands in the directory of its group"));
    let t = Tree::new("without");
    t.add(
        &format!("{MI210}/src/contracts/rows/norm.rs"),
        "//! No contract.\n",
    );
    assert!(files(&t.0)
        .unwrap_err()
        .ends_with("rows/norm.rs: holds no contract"));
}

/// A name that no manifest has is refused. A collective has its table and its launch digest, and no
/// line in what a server opens.
#[test]
fn the_h100s_crate_holds_a_collective_and_refuses_a_name_without_a_manifest() {
    let t = Tree::new("cannot-hold");
    let builds = |all: &str| t.change(&format!("{H100_CRATE}/builds.txt"), |_| all.to_string());
    builds("fi_rmsnorm_bf16_v9\n");
    let why = "fi_rmsnorm_bf16_v9: named in the list of builds, and no manifest is of it";
    assert_eq!(files(&t.0).unwrap_err(), why);

    let cast = "nccl_broadcast_h1_i32";
    builds(&format!("fi_rmsnorm_bf16_v8\n{cast}\n"));
    let of: Vec<_> = files(&t.0)
        .unwrap()
        .into_iter()
        .filter(|f| f.0.starts_with(H100_CRATE) && f.1.contains(cast))
        .collect();
    let [(digests, own), (collectives, believed), (path, table)] = &of[..] else {
        panic!("{} files name it", of.len())
    };
    assert_eq!(path, &format!("{H100_BUILDS}/src/binaries/coll.rs"));
    assert_eq!(digests, &format!("{H100_CRATE}/src/launch_digests.rs"));
    // Its digest stands a second time, in the list by which a start holds the first.
    assert_eq!(
        collectives,
        &format!("{H100_CRATE}/src/collective_digests.rs")
    );
    let line = |s: &str| s.lines().find(|l| l.contains(cast)).map(str::to_string);
    assert_eq!(line(believed), line(own));
    assert!(!believed.contains("fi_rmsnorm_bf16_v8"), "{believed}");
    assert!(table.contains("code: 2, barrier: OneWay"), "{table}");
    assert!(files(&t.0)
        .unwrap()
        .iter()
        .all(|f| !f.0.starts_with(H100_OPEN) || !f.1.contains(cast)));
}

/// **A collective is what its manifest's line says.** One that says two ranks where the committed
/// table was made of four makes its two lists of digests stale, is refused by the row that calls it
/// over four, and one that says nothing is refused by its path.
#[test]
fn a_collective_that_says_another_group_moves_its_digests_alone() {
    let t = Tree::new("another-group");
    let (kernels, real) = (
        t.0.join(H100_CRATE).join("kernels"),
        checked_in().join(H100_CRATE).join("kernels"),
    );
    std::fs::remove_file(&kernels).unwrap();
    std::fs::create_dir(&kernels).unwrap();
    for set in names(&real)
        .unwrap()
        .into_iter()
        .filter(|set| set != "nccl")
    {
        std::os::unix::fs::symlink(real.join(&set).canonicalize().unwrap(), kernels.join(&set))
            .unwrap();
    }
    let entry = "nccl_all_gather_w4_vh6_i32";
    let path = format!("{H100_CRATE}/kernels/nccl/manifests/{entry}.manifest");
    t.add(
        &path,
        &std::fs::read_to_string(checked_in().join(&path)).unwrap(),
    );
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| {
        format!("{entry}\n")
    });
    write(&t.0).unwrap();
    assert_eq!(stale(&t.0).unwrap(), [""; 0]);
    t.change(&path, |s| s.replace("all-gather 4", "all-gather 2"));
    assert_eq!(
        stale(&t.0).unwrap(),
        ["launch_digests.rs", "collective_digests.rs"].map(|f| format!("{H100_CRATE}/src/{f}"))
    );
    // With a contract that calls it over four, the row is refused by its name; with the right line
    // it is not.
    let row = format!("{H100_CRATE}-rows/src/contracts/rows/collective.rs");
    let source = std::fs::read_to_string(checked_in().join(&row)).unwrap();
    t.add(&row, &source);
    let why = "rows/collective.rs: NCCL_ALL_GATHER_W4_VH6_I32: called over 4 GPUs, and its manifest says 2";
    assert!(stale(&t.0).unwrap_err().ends_with(why), "{:?}", stale(&t.0));
    t.change(&path, |s| s.replace("all-gather 2", "all-gather 4"));
    stale(&t.0).unwrap();
    t.add(&row, &source.replace("    ranks = WORLD,\n", ""));
    assert!(stale(&t.0)
        .unwrap_err()
        .contains(": called over no number of GPUs, and its manifest says "));
    t.add(&row, &source);
    t.change(&path, |s| s.replace("family coll all-gather 4 i32\n", ""));
    let why =
        format!("{entry}.manifest: 0 `family` lines, where a collective has one, `family coll ..`");
    assert!(stale(&t.0).unwrap_err().ends_with(&why));
}

/// Startup's lists name each file of `builds.txt` once, by the digest of its bytes, in the order of
/// the file names.
#[test]
fn the_h100s_lists_name_the_manifest_of_each_build() {
    let krate = checked_in().join(H100_CRATE);
    let t = h100(
        &krate.join("kernels"),
        "sample_bf16\nfi_rmsnorm_bf16_v8\nlt_dsv2_o_m8_5cd9d979\nlt_dsv2_o_m16_5cd9d979",
    )
    .unwrap();
    let list = served(&krate, &t.code, "x", false).unwrap();
    let lines: Vec<&str> = list.lines().filter(|l| !l.starts_with('#')).collect();
    let words = |l: &str| l.split(' ').map(str::to_string).collect::<Vec<_>>();
    assert_eq!(list.lines().next(), Some(NOT_COMPLETE));
    assert_eq!(
        lines
            .iter()
            .map(|l| words(l)[0].clone())
            .collect::<Vec<_>>(),
        ["fi_rmsnorm_bf16_v8", "sample_bf16"]
    );
    let norm = words(lines[0]);
    assert_eq!(
        norm[1..2],
        ["kernels/sm90-fi-norm/manifests/fi_rmsnorm_bf16_v8.manifest"]
    );
    let bytes = std::fs::read(krate.join(&norm[1])).unwrap();
    let hex: String = coral_tcb::digest::sha256(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!((norm.len(), &norm[2]), (3, &hex));
    // By the file's name: `m16` before `m8`.
    let picks = served(&krate, &t.matmul, "x", true).unwrap();
    let at = |name: &str| picks.find(name).unwrap();
    assert!(at("lt_dsv2_o_m16") < at("lt_dsv2_o_m8_") && picks.starts_with("# complete\n#"));
    // A name that no folder has a manifest of, and one that two have.
    let of = |name: &str| served(&krate, &[pick(name, (0, 1), 1)], "x", true);
    assert!(of("no_such_build")
        .unwrap_err()
        .starts_with("no_such_build: not one manifest is of it"));
    let tree = Tree::new("two-folders");
    let two = |set: &str| tree.add(&format!("two/kernels/{set}/manifests/twice.manifest"), "x");
    let twice = || served(&tree.0.join("two"), &[pick("twice", (0, 1), 1)], "x", true);
    two("one");
    assert!(twice()
        .unwrap()
        .contains("\ntwice kernels/one/manifests/twice.manifest "));
    two("other");
    assert!(twice()
        .unwrap_err()
        .starts_with("twice: not one manifest is of it"));
}

/// Startup's list of struct tables has one line for each build that takes a struct, by the digest
/// of its table's bytes, and none for another. A list changed by hand is stale, and a struct
/// without its table is refused by its name.
#[test]
fn the_h100s_list_of_struct_tables_names_each_builds_table() {
    let krate = checked_in().join(H100_CRATE);
    let (path, fields) = (
        format!("{H100_OPEN}/structs.txt"),
        "kernels/sm90-fa3/structs/fa3_prepare_varlen_w1.fields",
    );
    let t = Tree::new("structs");
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| {
        "sample_bf16\nfa3_prepare_varlen_w1\n".into()
    });
    write(&t.0).unwrap();
    let list = std::fs::read_to_string(t.0.join(&path)).unwrap();
    let lines: Vec<&str> = list.lines().filter(|l| !l.starts_with('#')).collect();
    let bytes = std::fs::read(krate.join(fields)).unwrap();
    let hex: String = coral_tcb::digest::sha256(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(lines, [format!("fa3_prepare_varlen_w1 {fields} {hex}")]);
    assert_eq!(stale(&t.0).unwrap(), [""; 0]);
    t.change(&path, |s| s.replace(&hex, &"0".repeat(64)));
    assert_eq!(stale(&t.0).unwrap(), [path]);
    let manifest =
        std::fs::read(krate.join("kernels/sm90-fa3/manifests/fa3_prepare_varlen_w1.manifest"))
            .unwrap();
    let why = crate::code_object(&manifest, "").map(drop).unwrap_err();
    assert_eq!(
        why,
        "blockm_divmod: a struct of 12 bytes, and its field table has no line of it"
    );
}

/// The lists are whole by one exact line alone; without it, or with it misspelled, nothing says
/// that they are.
#[test]
fn a_list_is_whole_by_its_own_line_alone() {
    assert_eq!(
        has_complete_line("# a word\n# complete\na_build\n"),
        Ok(true)
    );
    assert_eq!(
        has_complete_line("# with the line `# complete`\n# not complete\na_build\n"),
        Ok(false)
    );
    assert_eq!(
        has_complete_line("a_build\n"),
        Ok(false),
        "a line that a merge dropped"
    );
    for near in [
        "# complete ",
        "# Complete",
        "#complete",
        " # complete",
        "# complete.",
    ] {
        assert_eq!(
            has_complete_line(&format!("a_build\n{near}\n")),
            Err(format!(
                "builds.txt: {near:?} is not the line \"# complete\""
            ))
        );
    }
}

/// The crate's library products have a table, a list each and their launch digests, once
/// `builds.txt` names one.
#[test]
fn the_h100s_products_have_their_tables() {
    let t = Tree::new("products");
    let of = |path: &str| {
        files(&t.0)
            .unwrap()
            .into_iter()
            .find(|f| f.0 == path)
            .map(|f| f.1)
    };
    let (matmul, lists) = (
        format!("{H100_BUILDS}/src/binaries/matmul.rs"),
        format!("{H100_BUILDS}/src/picks.rs"),
    );
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| {
        "fi_rmsnorm_bf16_v8\n".into()
    });
    assert_eq!((of(&matmul), of(&lists)), (None, None), "no empty table");
    t.change(&format!("{H100_CRATE}/builds.txt"), |s| {
        format!("{s}lt_l31_o_m1_5cd9d979\nlt_l31_o_m2_5cd9d979\n")
    });
    assert!(of(&matmul).unwrap().contains("by(16, p(\"weight\", Ptr))"));
    assert!(of(&lists)
        .unwrap()
        .contains("    &LT_L31_O_M1_5CD9D979, &LT_L31_O_M2_5CD9D979,\n"));
    assert!(of(&format!("{H100_BUILDS}/src/binaries/mod.rs"))
        .unwrap()
        .contains("pub mod code;\npub mod matmul;\n"));
    let digests = of(&format!("{H100_CRATE}/src/launch_digests.rs")).unwrap();
    let at = |name: &str| digests.find(&format!("(\"{name}\", ")).unwrap();
    assert!(
        at("fi_rmsnorm_bf16_v8") < at("lt_l31_o_m1_5cd9d979")
            && at("lt_l31_o_m1_5cd9d979") < at("lt_l31_o_m2_5cd9d979")
    );
    // DeepSeek-V4's have a table of their own, which the lists read too.
    let own = format!("{H100_BUILDS}/src/binaries/matmul_v4.rs");
    assert_eq!(of(&own), None, "no empty table");
    t.change(&format!("{H100_CRATE}/builds.txt"), |s| {
        format!("{s}lt_v4_markov_m1_5cd9d979\n")
    });
    assert!(
        of(&own).unwrap().contains("&LT_V4_MARKOV_M1_5CD9D979,")
            && !of(&matmul).unwrap().contains("LT_V4_")
    );
    assert!(of(&lists)
        .unwrap()
        .contains("use crate::binaries::matmul::*;\nuse crate::binaries::matmul_v4::*;\n"));
    // Startup's lists go to its crate. Where none stands the run says so: it would check no list,
    // and pass.
    let startup = t.0.join(H100_OPEN).join("Cargo.toml");
    std::fs::remove_file(&startup).unwrap();
    assert!(files(&t.0)
        .unwrap_err()
        .starts_with("std/devices/h100: no crate stands there"));
    assert!(stale(&t.0).is_err());
    std::fs::write(&startup, "").unwrap();
    let opened = of(&format!("{H100_OPEN}/picks.txt")).unwrap();
    assert!(opened.contains(
        "\nlt_l31_o_m2_5cd9d979 kernels/cublaslt/manifests/lt_l31_o_m2_5cd9d979.manifest "
    ));
}

/// Every library product and collective of the H100 reads, and the builds of each product make one
/// list, whether a text names them or not.
#[test]
fn every_library_build_of_the_h100_reads() {
    let kernels = checked_in().join(H100_CRATE).join("kernels");
    let mut sets: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for path in launch_table::manifests(&kernels, true).unwrap() {
        let entry = path.file_stem().unwrap().to_string_lossy().into_owned();
        if path.starts_with(kernels.join("cublaslt")) || path.starts_with(kernels.join("nccl")) {
            let product = entry
                .rsplit_once("_m")
                .filter(|_| entry.starts_with("lt_"))
                .map_or(&entry[..], |(p, _)| p);
            sets.entry(product.to_string()).or_default().push(entry);
        }
    }
    let (mut refused, mut read) = (vec![], 0);
    for (product, entries) in &sets {
        let listed = h100(&kernels, &entries.join("\n")).and_then(|t| {
            read += t.matmul.len() + t.coll.len();
            if t.matmul.is_empty() {
                Ok(())
            } else {
                product_list(product, &mut t.matmul.iter().collect::<Vec<_>>()).map(drop)
            }
        });
        refused.extend(listed.err());
    }
    assert!(refused.is_empty(), "{refused:#?}");
    assert!(read >= 700, "{read} builds");
}

/// A build that rows `on: UNSERVED` alone name has its table and its digest, and no line in the
/// three lists that a server opens. One row for a plan gives it the lines, in another contract too,
/// and by either of a library build's names.
#[test]
fn a_server_opens_no_build_that_nothing_serves() {
    let t = Tree::new("unserved");
    let builds = "fa3_prepare_varlen_w1\nfi_rmsnorm_bf16_v8\nlt_l31_o_m1_5cd9d979\nlt_l31_o_m2_5cd9d979\nsample_bf16\n";
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| builds.into());
    // Five rows by their places: the norm, the product's list, the norm again, one build of the
    // product by its own name, and a kernel that takes a struct.
    let opened = |[norm, list, again, one, planned]: [&str; 5]| {
        let text = format!(
            "#[kernel_contract(\n    {{ binary: FI_RMSNORM_BF16_V8, WIDTH: 8, on: {norm} }},\n)]\npub fn norm() {{}}\n\
             #[kernel_contract({{ binary: each LT_L31_O, K: 8, on: {list} }})]\npub fn o() {{}}\n\
             #[kernel_contract({{ binary: SAMPLE_BF16, on: ONE }}, {{ binary: FI_RMSNORM_BF16_V8, on: {again} }})]\npub fn x() {{}}\n\
             #[kernel_contract({{ binary: LT_L31_O_M1_5CD9D979, on: {one} }})]\npub fn y() {{}}\n\
             #[kernel_contract({{ binary: FA3_PREPARE_VARLEN_W1, on: {planned} }})]\npub fn z() {{}}\n"
        );
        t.add(
            &format!("{H100_CRATE}-rows/src/contracts/rows/all.rs"),
            &text,
        );
        let all = files(&t.0).unwrap();
        let of = |path: &str| &all.iter().find(|f| f.0 == path).unwrap().1;
        let digests = of(&format!("{H100_CRATE}/src/launch_digests.rs"));
        assert!(
            builds
                .lines()
                .all(|b| digests.contains(&format!("(\"{b}\", "))),
            "{digests}"
        );
        let lists = ["kernels.txt", "picks.txt", "structs.txt"]
            .map(|f| of(&format!("{H100_OPEN}/{f}")).lines());
        let names = lists
            .into_iter()
            .flatten()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split(' ').next());
        names.map(str::to_string).collect::<Vec<_>>()
    };
    let [norm, m1, m2] = [
        "fi_rmsnorm_bf16_v8",
        "lt_l31_o_m1_5cd9d979",
        "lt_l31_o_m2_5cd9d979",
    ];
    let (sample, planner, no) = ("sample_bf16", "fa3_prepare_varlen_w1", "UNSERVED");
    assert_eq!(opened([no, no, no, no, no]), [sample]);
    // The product's list is served, the one build by its own name is not; then the other way round.
    assert_eq!(opened([no, "[ONE, TWO]", no, no, no]), [sample, m1, m2]);
    assert_eq!(opened([no, no, no, "ONE", no]), [sample, m1]);
    assert_eq!(opened([no, no, "TWO", no, no]), [norm, sample]);
    // A place of two GPUs is one like another.
    assert_eq!(
        opened([no, "TWO_GPU_HALF", "[TWO_GPU_COPY]", no, no]),
        [norm, sample, m1, m2]
    );
    // Its manifest and the table of its struct.
    assert_eq!(opened([no, no, no, no, "ONE"]), [planner, sample, planner]);
    assert_eq!(
        opened(["ONE", "ONE", no, "ONE", "ONE"]),
        [planner, norm, sample, m1, m2, planner]
    );
}

/// A build that is opened brings each other one whose launch has its digest, here the same product
/// for more rows, and no build besides.
#[test]
fn a_twin_of_an_opened_build_is_opened_too() {
    let names = [
        "lt_dsv2_down_m16384_5cd9d979",
        "lt_dsv2_down_m8192_5cd9d979",
        "lt_l31_o_m1_5cd9d979",
    ];
    let kernels = checked_in().join(H100_CRATE).join("kernels");
    let digests = launch_table::picks(&kernels, &names).unwrap();
    let all: Vec<BuildEntry> = names.iter().map(|n| pick(n, (0, 1), 8)).collect();
    let of = |one: &str| -> Vec<String> {
        let some = with_twins(&all, &|e| e.entry == one, &digests);
        some.into_iter().map(|e| e.entry).collect()
    };
    assert_eq!(of(names[0]), names[..2]);
    assert_eq!(of(names[1]), names[..2]);
    assert_eq!(of(names[2]), names[2..]);
    assert_eq!(of("another"), Vec::<String>::new());
}

/// **A model with lists of its own has those builds that its `opened.txt` names, and no other**,
/// served or not; the dense lists stay as they are. A folder without that text gets no list. An
/// entry that `builds.txt` lacks and one that is there twice are refused by the folder's name.
#[test]
fn a_folder_with_a_list_of_builds_gets_the_three_lists_of_them() {
    let t = Tree::new("own-lists");
    t.add(&format!("{H100_OPEN}/Cargo.toml"), "");
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| {
        "fa3_prepare_varlen_w1\nfi_rmsnorm_bf16_v8\nlt_l31_o_m1_5cd9d979\nsample_bf16\n".into()
    });
    let rows = "#[kernel_contract({ binary: SAMPLE_BF16, on: ONE }, { binary: FI_RMSNORM_BF16_V8, on: UNSERVED })]\npub fn x() {}\n\
                #[kernel_contract({ binary: each LT_L31_O, K: 8, on: UNSERVED })]\npub fn o() {}\n\
                #[kernel_contract({ binary: FA3_PREPARE_VARLEN_W1, on: UNSERVED })]\npub fn z() {}\n";
    t.add(
        &format!("{H100_CRATE}-rows/src/contracts/rows/all.rs"),
        rows,
    );
    t.add(&format!("{ENGINES}/a_model/without/Cargo.toml"), "");
    let own =
        |list: &str| -> Result<[Vec<String>; 3], String> {
            t.add(&format!("{ENGINES}/a_model/other/opened.txt"), list);
            let all = files(&t.0)?;
            assert!(!all.iter().any(|f| f.0.contains("/without/")));
            let of = |f: &str| {
                let text = &all.iter().find(|x| x.0 == f).unwrap().1;
                let lines = text
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                    .filter_map(|l| l.split(' ').next());
                lines.map(str::to_string).collect::<Vec<_>>()
            };
            assert_eq!(
                ["kernels", "picks", "structs"]
                    .map(|f| of(&format!("{H100_OPEN}/{f}.txt")))
                    .concat(),
                ["sample_bf16"],
                "the dense lists"
            );
            Ok(["kernels", "picks", "structs"]
                .map(|f| of(&format!("{ENGINES}/a_model/other/{f}.txt"))))
        };
    let none: [Vec<String>; 3] = Default::default();
    let nobody = own("# nothing yet\n").unwrap_err();
    assert!(
        nobody.contains("a_model/other/opened.txt: no crate stands there"),
        "{nobody}"
    );
    t.add(&format!("{ENGINES}/a_model/other/Cargo.toml"), "");
    assert_eq!(own("# nothing yet\n").unwrap(), none);
    let [norm, product, sample, planner] = [
        "fi_rmsnorm_bf16_v8",
        "lt_l31_o_m1_5cd9d979",
        "sample_bf16",
        "fa3_prepare_varlen_w1",
    ];
    let got = own(&format!("{sample}\n{norm}\n\n{product}\n{planner}\n")).unwrap();
    assert_eq!(
        got,
        [vec![planner, norm, sample], vec![product], vec![planner]]
            .map(|l| l.into_iter().map(String::from).collect::<Vec<_>>())
    );
    for (list, why) in [
        (
            "no_such_build\n".to_string(),
            "other/opened.txt: no_such_build: builds.txt does not name it",
        ),
        (
            format!("{norm}\n{norm}\n"),
            "other/opened.txt: fi_rmsnorm_bf16_v8: it is there twice",
        ),
    ] {
        let said = own(&list).unwrap_err();
        assert!(said.contains(why), "{said}");
    }
}

/// A build that `opened.txt` names has its line in the lists though its rows say `on: UNSERVED`,
/// and no other has. An entry that `builds.txt` lacks, one that a row serves anyway and one that is
/// there twice are refused by name.
#[test]
fn a_server_opens_what_the_list_of_other_catalogs_names() {
    let t = Tree::new("opened");
    t.add(&format!("{H100_OPEN}/Cargo.toml"), "");
    t.change(&format!("{H100_CRATE}/builds.txt"), |_| {
        "fi_rmsnorm_bf16_v8\nlt_l31_o_m1_5cd9d979\nsample_bf16\n".into()
    });
    let rows = "#[kernel_contract({ binary: SAMPLE_BF16, on: ONE }, { binary: FI_RMSNORM_BF16_V8, on: UNSERVED })]\npub fn x() {}\n\
                #[kernel_contract({ binary: each LT_L31_O, K: 8, on: UNSERVED })]\npub fn o() {}\n";
    t.add(
        &format!("{H100_CRATE}-rows/src/contracts/rows/all.rs"),
        rows,
    );
    let opened = |list: &str| -> Result<Vec<String>, String> {
        t.add(&format!("{H100_CRATE}/opened.txt"), list);
        let all = files(&t.0)?;
        let of = |f: &str| {
            &all.iter()
                .find(|x| x.0 == format!("{H100_OPEN}/{f}"))
                .unwrap()
                .1
        };
        let lines = of("kernels.txt")
            .lines()
            .chain(of("picks.txt").lines())
            .filter(|l| !l.starts_with('#'));
        Ok(lines
            .filter_map(|l| l.split(' ').next())
            .map(str::to_string)
            .collect())
    };
    let [norm, product, sample] = ["fi_rmsnorm_bf16_v8", "lt_l31_o_m1_5cd9d979", "sample_bf16"];
    assert_eq!(opened("# nothing\n").unwrap(), [sample]);
    assert_eq!(
        opened(&format!("# two\n{norm}\n{product}\n")).unwrap(),
        [norm, sample, product]
    );
    for (list, why) in [
        (
            "no_such_build\n".to_string(),
            "no_such_build: builds.txt does not name it",
        ),
        (
            format!("{sample}\n"),
            "sample_bf16: a row with a place serves it",
        ),
        (
            format!("{norm}\n{norm}\n"),
            "fi_rmsnorm_bf16_v8: it is there twice",
        ),
    ] {
        let said = opened(&list).unwrap_err();
        assert!(said.contains(why), "{said}");
    }
}

/// What the crate's `builds.txt` names is what its contracts launch: a build that no contract
/// launches is no line of it. A contract is in the catalog, or says that no plan serves it.
#[test]
fn the_h100s_builds_are_those_that_its_contracts_launch() {
    let list = std::fs::read_to_string(checked_in().join(H100_CRATE).join("builds.txt")).unwrap();
    let named: Vec<&str> = list
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let contracts = coral_kernel_h100::contracts::ALL.concat();
    let mut launched: Vec<&str> = contracts
        .iter()
        .flat_map(|c| c.1.iter().flat_map(|l| l.iter().map(|b| b.entry)))
        .collect();
    launched.sort_unstable();
    launched.dedup();
    assert_eq!(
        named, launched,
        "left is std/{H100_CRATE}/builds.txt, sorted, each build once"
    );
    // The catalog says which contracts it has. A build's name does not: two contracts may launch
    // one build, and one of them alone be served. One step size or more for every contract that a
    // server's sizes can reach.
    let sizes = [(1, 1), (2, 2), (8, 8), (32, 32), (32, 512)];
    let sizes = sizes.map(|(requests, rows)| coral_kernel_h100::places::class(requests, rows));
    // With a request's keys in parts where there is such a kernel: beside each stands one that has
    // them in one part.
    let any = coral_kernel_h100::places::ONE_GPU_ATTENTION.kernels[0].preferred;
    let in_parts = [
        ("fa3_prepare_varlen_w2_split", any),
        ("fa3_prepare_varlen_w1_half", any),
    ];
    let mut choice = coral_kernel_h100::catalog::checked(Default::default());
    choice.classes = &sizes;
    choice.preferences = &in_parts;
    let entries = coral_kernel_h100::catalog::by_contract(choice);
    let served = |name: &str| {
        entries
            .iter()
            .any(|(of, e)| *of == name && e.as_ref().is_ok_and(|e| !e.is_empty()))
    };
    let written: Vec<_> = h100_contract_crates(&checked_in())
        .unwrap()
        .iter()
        .flat_map(|of| written::contracts(&checked_in().join(of).join("src/contracts")).unwrap())
        .collect();
    let unserved = |name: &str| {
        written
            .iter()
            .any(|c| c.is_unserved() && c.name.ends_with(&format!("::{name}")))
    };
    for (name, _) in contracts {
        assert_eq!(
            !served(name),
            unserved(name),
            "{name}: left is that the catalog has no entry of it"
        );
    }
}

/// A library matmul of `rows.0 < rows <= rows.1`.
fn pick(entry: &str, rows: (u64, u64), k: u64) -> BuildEntry {
    let consts = [("ROWS_LO", rows.0), ("ROWS_HI", rows.1), ("K", k), ("N", 8)]
        .map(|(n, v)| (n.to_string(), v))
        .to_vec();
    let (block, tune, texts, shown) = ([1, 1, 1], vec![], vec![], vec![]);
    let (params, structs) = (vec![], vec![]);
    BuildEntry {
        entry: entry.into(),
        call: "MatmulLib",
        block,
        consts,
        tune,
        texts,
        shown,
        params,
        structs,
    }
}

#[test]
fn a_list_takes_each_row_count_once() {
    let (one, two) = (
        pick("lt_o_m8_ab", (0, 8), 4),
        pick("lt_o_m16_ab", (8, 16), 4),
    );
    let text = picks(&[two.clone(), one.clone()], &[]).unwrap();
    assert!(
        text.contains("pub const LT_O: &[&Binary] = &[\n    &LT_O_M8_AB, &LT_O_M16_AB,\n];\n"),
        "{text}"
    );
    assert!(
        text.contains("/// `lt_o`, 1 to 16 rows.\n") && text.contains("    (\"LT_O\", LT_O),\n"),
        "{text}"
    );
    let refused = |second: BuildEntry| picks(&[one.clone(), second], &[]).unwrap_err();
    let start = "lt_o_m16_ab: its rows do not start after row 8, where the build before it ends";
    assert_eq!(
        refused(pick("lt_o_m16_ab", (4, 16), 4)),
        start,
        "two builds take rows 5 to 8"
    );
    assert_eq!(
        refused(pick("lt_o_m16_ab", (9, 16), 4)),
        start,
        "no build takes row 9"
    );
    // A class of one row count may stand apart; nothing else may, nor may the first build.
    let class = picks(
        &[
            one.clone(),
            pick("lt_o_m32_ab", (31, 32), 4),
            pick("lt_o_m64_ab", (63, 64), 4),
        ],
        &[],
    )
    .unwrap();
    let line = "/// `lt_o`, 1 to 64 rows, without 9 to 31, 33 to 63.\n";
    assert!(
        class.contains(line) && class.contains("    &LT_O_M8_AB, &LT_O_M32_AB, &LT_O_M64_AB,\n"),
        "{class}"
    );
    let e = refused(pick("lt_o_m32_ab", (30, 32), 4));
    assert_eq!(
        e,
        "lt_o_m32_ab: its rows do not start after row 8, where the build before it ends"
    );
    assert!(
        picks(&[pick("lt_o_m32_ab", (31, 32), 4)], &[]).is_err(),
        "a list starts at one row"
    );
    assert!(
        refused(pick("lt_o_m8_ab", (7, 8), 5)).contains("do not start after row 8"),
        "row 8 is taken twice"
    );
    // The products of one model have the same classes; another model has its own.
    let two = |other: &str, rows: u64| {
        let name = |n: &str, m: u64| format!("lt_{n}_m{m}_ab");
        let (a, b) = (name("a_o", 8), name(other, 8));
        let (c, d, e) = (name("a_o", 32), name("a_o", 64), name(other, 64));
        let mut all = vec![
            pick(&a, (0, 8), 4),
            pick(&c, (31, 32), 4),
            pick(&d, (63, 64), 4),
        ];
        all.extend([
            pick(&b, (0, 8), 4),
            pick(&e, (63, 64), 4),
            pick(&name(other, rows), (rows - 1, rows), 4),
        ]);
        picks(&all, &[])
    };
    assert!(two("a_q", 32).is_ok() && two("b_q", 48).is_ok());
    assert_eq!(
        two("a_q", 48).unwrap_err(),
        "lt_a_q: it leaves out [\"9 to 47\", \"49 to 63\"], and lt_a_o [\"9 to 31\", \"33 to 63\"]"
    );
    // The build below the first class is missed too: without it the gap starts earlier.
    let below = [
        pick("lt_a_o_m4_ab", (0, 4), 4),
        pick("lt_a_o_m8_ab", (4, 8), 4),
        pick("lt_a_o_m32_ab", (31, 32), 4),
    ];
    let less = [
        pick("lt_a_q_m4_ab", (0, 4), 4),
        pick("lt_a_q_m32_ab", (31, 32), 4),
    ];
    assert_eq!(
        picks(&[&below[..], &less[..]].concat(), &[]).unwrap_err(),
        "lt_a_q: it leaves out [\"5 to 31\"], and lt_a_o [\"9 to 31\"]"
    );
    assert_eq!(
        refused(pick("lt_o_m16_ab", (8, 16), 5)),
        "lt_o_m16_ab: another product than lt_o_m8_ab"
    );
    let mut apart = pick("lt_o_m16_ab", (8, 16), 4);
    apart.consts.push(("D_ROW".into(), 4096));
    assert_eq!(
        refused(apart),
        "lt_o_m16_ab: another product than lt_o_m8_ab",
        "its rows stand apart, its neighbour's do not"
    );
    let mut space = pick("lt_o_m16_ab", (8, 16), 4);
    space.consts.push(("WORKSPACE_MAX".into(), 4));
    assert!(
        picks(&[one.clone(), space], &[]).is_ok(),
        "a workspace is each build's own"
    );
    assert_eq!(
        refused(pick("lt_o_m16_ab", (8, 32), 4)),
        "lt_o_m16_ab: its name does not hold `_m32_`"
    );
}

/// The small builds are the chosen ones, in the order of their rows; one that is gone or out of
/// order is refused.
#[test]
fn the_small_builds_are_named_and_there() {
    let all = mi210(&checked_in().join(MI210).join("kernels"))
        .unwrap()
        .code;
    let entries = |b: Vec<&BuildEntry>| b.iter().map(|e| e.entry.clone()).collect::<Vec<_>>();
    assert_eq!(
        small(&all).map(entries).unwrap(),
        SMALL_BATCH_MATMULS_BY_ROWS
    );
    let without: Vec<BuildEntry> = all
        .iter()
        .filter(|e| e.entry != SMALL_BATCH_MATMULS_BY_ROWS[1])
        .cloned()
        .collect();
    assert_eq!(
        small(&without).unwrap_err(),
        "wvsplitk_bf16_y2_u1_n2: serves, and no manifest is of it"
    );
    let mut other = all;
    let consts = other
        .iter_mut()
        .filter(|e| e.entry == SMALL_BATCH_MATMULS_BY_ROWS[1])
        .flat_map(|e| &mut e.consts);
    consts.filter(|c| c.0 == "WV_N").for_each(|c| c.1 = 4);
    let e = small(&other).unwrap_err();
    assert_eq!(
        e,
        "wvsplitk_bf16_k2048_y4_u1_n4: built for no more rows than wvsplitk_bf16_y2_u1_n2"
    );
}

#[test]
fn two_entries_of_one_rust_name_are_refused() {
    let e = table("x", &[pick("a-b", (0, 1), 1), pick("a_b", (0, 1), 1)]).unwrap_err();
    assert_eq!(e, "a-b and a_b have one Rust name");
}

/// A Triton build that states none of its constants reads, and no table takes it.
#[test]
fn a_build_that_states_none_of_its_constants_is_in_no_table() {
    // As it is stated: before two constants are held to one another, which would name the one that
    // is gone.
    let of = |manifest: &str| {
        table(
            "x",
            &[super::super::stated(manifest.as_bytes(), "").unwrap()],
        )
        .map(|_| ())
    };
    let entry = "uattn_bf16_qh16_kvh4_d128_p16_r32";
    let path = format!("{MI210}/kernels/gfx90a/manifests/{entry}.manifest");
    let whole = std::fs::read_to_string(checked_in().join(path)).unwrap();
    let silent: String = whole
        .lines()
        .filter(|l| !l.starts_with("const "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert!(whole.len() > silent.len() && whole.contains("\nprovenance compiler triton "));
    assert_eq!(of(&whole), Ok(()));
    let why = "it states none of its build constants, so its contract would be asked for none";
    assert_eq!(of(&silent).unwrap_err(), format!("{entry}: {why}"));
    // A kernel that is no Triton build may have none.
    let other = silent.replace(
        "\nprovenance compiler triton ",
        "\nprovenance compiler nvcc ",
    );
    assert_eq!(of(&other), Ok(()));
}

/// A build's table names the constants by which a list picks it and the one that masks, and a
/// parameter's multiple.
#[test]
fn a_table_says_what_picks_and_masks_and_the_multiples() {
    let one = table("x", &[pick("lt_o_m8_ab", (0, 8), 4)]).unwrap();
    assert!(
        one.contains("texts: &[], picks: &[\"ROWS_LO\", \"ROWS_HI\"], masks: &[],"),
        "{one}"
    );
    let all = mi210(&checked_in().join(MI210).join("kernels"))
        .unwrap()
        .code;
    let of = |entry: &str| {
        table(
            "x",
            &all.iter()
                .filter(|e| e.entry == entry)
                .cloned()
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    assert!(of(SMALL_BATCH_MATMULS_BY_ROWS[0]).contains("picks: &[\"WV_N\"], masks: &[],"));
    let attention = of("uattn_bf16_qh16_kvh4_d128_p16_r32");
    assert!(
        attention.contains("(\"out_scale\", \"1.0\")")
            && attention.contains("picks: &[], masks: &[\"BLOCK_Q\"],")
    );
    assert!(
        attention.contains("by(16, r(\"query_ptr\", PtrTo(bf16)))"),
        "{attention}"
    );
    // A pointer in a struct whose index has 32 bits.
    let of = |range32| Param {
        name: "a.b".into(),
        kind: "Ptr".into(),
        bytes: 8,
        field: Some((0, 8)),
        range32,
        multiple_of: 16,
    };
    assert_eq!(param(&of(true)), "by(16, n(f(\"a.b\", Ptr, 0, 8, 8)))");
    assert_eq!(param(&of(false)), "by(16, f(\"a.b\", Ptr, 0, 8, 8))");
}

/// Matmuls with a workspace and without one stand in one file, each with the multiples of its own.
#[test]
fn a_matmul_with_a_workspace_has_a_list_of_its_own() {
    let one = |entry: &str, rows: (u64, u64), of: u64| {
        let kind = "Ptr".to_string();
        let p = Param {
            name: "workspace".into(),
            kind,
            bytes: 8,
            field: None,
            range32: false,
            multiple_of: of,
        };
        BuildEntry {
            params: vec![p],
            ..pick(entry, rows, 4)
        }
    };
    let t = table(
        "x",
        &[
            one("lt_o_m16_ab", (8, 16), 256),
            one("lt_o_m8_ab", (0, 8), 1),
        ],
    )
    .unwrap();
    assert!(
        t.contains("const MATMUL: &[BinaryParam] = &[p(\"workspace\", Ptr)];"),
        "{t}"
    );
    assert!(
        t.contains("const MATMUL_WITH_SPACE: &[BinaryParam] = &[by(256, p(\"workspace\", Ptr))];"),
        "{t}"
    );
    // One line an entry, behind the line that names it.
    let list = |name: &str| {
        t.lines()
            .find(|l| l.starts_with(&format!("#[rustfmt::skip] pub const {name}: ")))
            .unwrap()
    };
    assert!(
        list("LT_O_M16_AB").contains("params: MATMUL_WITH_SPACE,")
            && list("LT_O_M8_AB").contains("params: MATMUL,")
    );
}

#[test]
fn a_long_comment_of_a_generated_file_is_broken_at_100_columns() {
    let word = "a".repeat(46);
    let fits = format!("//! {word} {word} b\n");
    let long = format!("/// {word} {word} bb\n");
    let list = format!("    (\"{word}\", \"{word}\", \"// {word}\"),\n");
    assert_eq!((fits.len(), long.len(), list.len() > 101), (100, 101, true));
    assert_eq!(short_comments(&fits), fits);
    assert_eq!(short_comments(&list), list);
    let longer = format!("/// {word} {word} bbb\nfn f() {{}}\n");
    assert_eq!(
        short_comments(&(long.clone() + &longer)),
        format!("{long}/// {word} {word}\n/// bbb\nfn f() {{}}\n")
    );
}
