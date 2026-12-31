//! Asks the texts: a program of some of them asks each contract, and many programs are built side
//! by side. A text that does not compile is asked by itself.
use crate::texts::Ask;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// A text to ask.
#[derive(Debug, Clone, Copy)]
pub struct TextToAsk<'a> {
    /// Its code.
    pub code: &'a str,
    /// The contract in it that is asked, and at what.
    pub asks: &'a Ask,
    /// It has an error of the compiler, by what is said of it: asked by itself, so that no other
    /// text waits for it.
    pub alone: bool,
}

/// How many texts one program asks.
const BATCH: usize = 12;

/// What came of a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextAnswer {
    /// The contract answers.
    Taken,
    /// The contract is refused when it is built, and why.
    Refused(String),
    /// The attributes have no such form there: their error.
    NoForm(String),
    /// An error of rustc.
    Rustc(String),
    /// The builders panic: neither an answer nor a refusal.
    Panics,
}

const USES: &str =
    "use coral_plan_contract_builders::*;\nuse coral_kernel_contract_forms::{kernel_contract, part};\n";
const ASKS: &str = "type Said = fn(u64, &[i64]) -> Result<DeclaredWire, WhyNot>;
fn one(n: usize, said: Said, row: u64, sizes: &[i64]) {
    match std::panic::catch_unwind(|| said(row, sizes)) {
        Ok(Ok(_)) => println!(\"{n} taken \"),
        Ok(Err(why)) => println!(\"{n} refused {why}\"),
        Err(_) => println!(\"{n} panics \"),
    }
}
";
const CRATES: [&str; 3] = [
    "coral_plan_contract_builders",
    "coral_kernel_contract_forms",
    "coral_plan_schema",
];

/// The crates that the texts name, as cargo built them, and a folder for the texts.
pub struct TextRunner {
    names: BTreeMap<&'static str, PathBuf>,
    dir: PathBuf,
}

impl Drop for TextRunner {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.dir) {
            eprintln!("{}: {e}", self.dir.display());
        }
    }
}

impl TextRunner {
    /// Finds the crates and makes the folder `below`.
    ///
    /// # Errors
    /// Cargo fails or names no file of a crate.
    pub fn new(below: &Path) -> Result<TextRunner, String> {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let built = Command::new(cargo)
            .args(["build", "--offline", "--profile", "test", "--lib"])
            .args(["--message-format", "json"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .map_err(|e| e.to_string())?;
        let said = String::from_utf8_lossy(&built.stdout).into_owned();
        let mut names = BTreeMap::new();
        for name in CRATES {
            let file = said
                .lines()
                .flat_map(|l| l.split('"'))
                .filter(|f| {
                    // The crate that cargo is asked for has no number in the name of its file.
                    let own = format!("lib{name}");
                    f.rsplit('/').next().is_some_and(|f| {
                        f.strip_prefix(own.as_str())
                            .is_some_and(|f| f.starts_with(['-', '.']))
                    })
                })
                .rfind(|f| [".rlib", ".so"].iter().any(|end| f.ends_with(end)));
            let file = file.ok_or(format!(
                "cargo names no file of {name}: {}",
                String::from_utf8_lossy(&built.stderr)
            ))?;
            names.insert(name, PathBuf::from(file));
        }
        let dir = below.join(format!("malformed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(TextRunner { names, dir })
    }

    /// rustc on the file `name`.rs with `text`: whether it is content, and what it says.
    fn rustc(&self, name: &str, text: &str, more: &[&str]) -> Result<(bool, String), String> {
        let file = self.dir.join(format!("{name}.rs"));
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
        let mut run = Command::new("rustc");
        run.args(["--edition", "2021", "--error-format", "short"]);
        // As the crates of the kernels have it: a name of an author that nothing uses is an error
        // there.
        run.args(["-D", "unused_variables"]);
        run.args(["--color", "never"]).args(more);
        for (name, file) in &self.names {
            run.arg("--extern")
                .arg(format!("{name}={}", file.display()));
            if let Some(beside) = file.parent() {
                run.arg("-L")
                    .arg(format!("dependency={}", beside.display()));
            }
        }
        let out = run
            .arg(&file)
            .arg("-o")
            .arg(self.dir.join(format!("{name}.out")))
            .output()
            .map_err(|e| format!("rustc: {e}"))?;
        Ok((
            out.status.success(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    /// What rustc has against the text `n`; none when it compiles.
    fn against(&self, n: usize, code: &str) -> Result<Option<TextAnswer>, String> {
        let text = format!("{USES}{code}");
        let kind = ["--crate-type", "lib", "--emit", "metadata"];
        let (good, said) = self.rustc(&format!("t{n}"), &text, &kind)?;
        if good {
            return Ok(None);
        }
        let errors: Vec<&str> = said
            .lines()
            .filter(|l| l.contains(": error"))
            .map(|l| l.split_once(".rs:").map_or(l, |(_, rest)| rest))
            .collect();
        let words = errors.join(" | ");
        if errors.is_empty() {
            return Err(format!("rustc fails and has no error: {said}"));
        }
        Ok(Some(
            if words.contains("no form of a contract reads this") {
                TextAnswer::NoForm(words)
            } else {
                TextAnswer::Rustc(words)
            },
        ))
    }

    /// The answers of the texts `of`, by one program; none when they do not all compile.
    fn answers(
        &self,
        all: &[TextToAsk],
        of: &[usize],
    ) -> Result<Option<Vec<(usize, TextAnswer)>>, String> {
        let (mut code, mut main) = (USES.to_string(), String::new());
        for &n in of {
            let TextToAsk {
                code: text, asks, ..
            } = &all[n];
            code += &format!("mod t{n} {{\n{}{text}\n}}\n", USES);
            main += &format!(
                "    one({n}, t{n}::{}::said, {}, &{:?});\n",
                asks.name, asks.row, asks.sizes
            );
        }
        code += ASKS;
        code += &format!("fn main() {{\n{main}}}\n");
        let name = format!("many{}", of.first().ok_or("no text to ask")?);
        let (good, _) = self.rustc(&name, &code, &["--crate-type", "bin", "-C", "debuginfo=0"])?;
        if !good {
            return Ok(None);
        }
        let ran = Command::new(self.dir.join(format!("{name}.out"))).output();
        let ran = ran.map_err(|e| format!("the program of the texts: {e}"))?;
        let mut out = vec![];
        for line in String::from_utf8_lossy(&ran.stdout).lines() {
            let mut words = line.splitn(3, ' ');
            let n = words.next().and_then(|n| n.parse().ok());
            let came = match (words.next(), words.next()) {
                (Some("taken"), _) => TextAnswer::Taken,
                (Some("refused"), Some(why)) => TextAnswer::Refused(why.into()),
                (Some("panics"), _) => TextAnswer::Panics,
                _ => return Err(format!("no answer of a text: {line}")),
            };
            out.push((n.ok_or(format!("no number: {line}"))?, came));
        }
        if out.iter().map(|o| o.0).ne(of.iter().copied()) {
            return Err(format!(
                "the program does not answer each text once: {}",
                ran.status
            ));
        }
        Ok(Some(out))
    }

    /// What comes of the texts `of`: together where they all compile. An error in one hides those
    /// of another, so where they do not each is asked alone.
    fn batch(&self, all: &[TextToAsk], of: &[usize]) -> Result<Vec<(usize, TextAnswer)>, String> {
        let alone = of.iter().any(|&n| all[n].alone);
        if !alone {
            if let Some(out) = self.answers(all, of)? {
                return Ok(out);
            }
        }
        let (mut out, mut good) = (vec![], vec![]);
        for &n in of {
            match self.against(n, all[n].code)? {
                Some(came) => out.push((n, came)),
                None => good.push(n),
            }
        }
        if !good.is_empty() {
            let more = self.answers(all, &good)?;
            out.extend(more.ok_or("the texts compile alone and not together")?);
        }
        Ok(out)
    }

    /// What comes of each text of `all`, in their order.
    ///
    /// # Errors
    /// rustc cannot run, or the program of some texts does not answer.
    pub fn ask(&self, all: &[TextToAsk]) -> Result<Vec<TextAnswer>, String> {
        let (alone, many): (Vec<usize>, Vec<usize>) = (0..all.len()).partition(|&n| all[n].alone);
        let batches: Vec<&[usize]> = many.chunks(BATCH).chain(alone.chunks(1)).collect();
        let (next, found) = (AtomicUsize::new(0), Mutex::new(Ok(BTreeMap::new())));
        let hands = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|s| {
            for _ in 0..hands {
                s.spawn(|| {
                    while let Some(of) = batches.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let came = self.batch(all, of);
                        if let Ok(mut found) = found.lock() {
                            match (&mut *found, came) {
                                (Ok(found), Ok(came)) => found.extend(came),
                                (Ok(_), Err(why)) => *found = Err(why),
                                (Err(_), _) => {}
                            }
                        }
                    }
                });
            }
        });
        let found: BTreeMap<usize, TextAnswer> =
            found.into_inner().map_err(|e| e.to_string())??;
        if found.len() == all.len() {
            Ok(found.into_values().collect())
        } else {
            Err(format!("{} answers of {} texts", found.len(), all.len()))
        }
    }
}
