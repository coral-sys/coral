//! **GCN synchronization listings**: the cross-GPU synchronization each kernel of a pinned MI210
//! (gfx90a) program image compiles to, the evidence a trust assumption on the synchronization of
//! two GPUs can pin. A listing is generated from `llvm-objdump -d` of the image's gfx90a code
//! object by [`listing`], never written by hand, read back by [`parse`], and checked against an
//! assumption's kernel lists by [`listing_errors`].
//!
//! The counts follow the gfx90a memory model (LLVM AMDGPU usage, GFX90A): a release at system scope
//! is the only code that writes back the L2 (`buffer_wbl2`), an acquire at system scope the only
//! code that invalidates it (`buffer_invl2`); agent and narrower scopes use neither. Per kernel (in
//! the image manifest's kernel order), and totalled per program:
//!
//! - `buffer_wbl2`, `buffer_invl2`, `buffer_wbinvl1_vol`, `s_sleep`: instruction counts;
//! - `fence.system`: a `buffer_wbl2` whose next memory instruction (waits skipped) is a
//!   `buffer_invl2` (`__threadfence_system`);
//! - `release_store.system`: a `buffer_wbl2` whose next memory instruction is a store (a
//!   system-scope release store);
//! - `release_atomic.system` / `acquire_atomic.system`: an atomic read-modify-write right after a
//!   `buffer_wbl2` / right before a `buffer_invl2`;
//! - `acquire_load.system`: a load whose next memory instruction is a `buffer_invl2` (a
//!   system-scope acquire load);
//! - `atomic.relaxed`: every other atomic read-modify-write (relaxed: gfx90a encodes no scope for
//!   those, so the source names it).

use std::collections::BTreeMap;

/// The first line of every listing (its format version).
pub const MAGIC: &str = "coral-gcn-sync-listing 1";

/// The counted keys, in listing order.
pub const KEYS: [&str; 10] = [
    "buffer_wbl2",
    "buffer_invl2",
    "buffer_wbinvl1_vol",
    "s_sleep",
    "fence.system",
    "release_store.system",
    "release_atomic.system",
    "acquire_load.system",
    "acquire_atomic.system",
    "atomic.relaxed",
];

/// The keys a kernel with no system-scope synchronization has at zero (atomics included).
pub const SYNC_KEYS: [&str; 8] = [
    "buffer_wbl2",
    "buffer_invl2",
    "fence.system",
    "release_store.system",
    "release_atomic.system",
    "acquire_load.system",
    "acquire_atomic.system",
    "atomic.relaxed",
];

/// The opcodes of each function in an `llvm-objdump -d` text, by symbol, in order.
fn functions(text: &str) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        // `0000000000001000 <l31_add_norm>:`
        let t = line.trim();
        if let Some(rest) = t.strip_suffix(">:") {
            if let Some((addr, name)) = rest.split_once(" <") {
                if !addr.is_empty() && addr.chars().all(|c| c.is_ascii_hexdigit()) {
                    out.entry(name.to_string()).or_default();
                    cur = Some(name.to_string());
                    continue;
                }
            }
        }
        let Some(f) = cur.as_ref() else { continue };
        // `\tbuffer_wbl2                                 // 000000015D7C: E0A0C000 00000000`
        if !line.starts_with('\t') && !line.starts_with("  ") {
            continue;
        }
        let ins = t.split("//").next().unwrap_or("").trim();
        let Some(op) = ins.split_whitespace().next() else {
            continue;
        };
        if !op
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            continue;
        }
        if let Some(v) = out.get_mut(f) {
            v.push(op.to_string());
        }
    }
    out
}

/// Whether `op` is an atomic read-modify-write.
fn is_atomic(op: &str) -> bool {
    ["global_atomic", "flat_atomic", "buffer_atomic"]
        .iter()
        .any(|p| op.starts_with(p))
}

/// Whether `op` is a vector-memory store.
fn is_store(op: &str) -> bool {
    ["global_store", "flat_store", "buffer_store"]
        .iter()
        .any(|p| op.starts_with(p))
}

/// Whether `op` is a vector-memory load.
fn is_load(op: &str) -> bool {
    ["global_load", "flat_load", "buffer_load"]
        .iter()
        .any(|p| op.starts_with(p))
}

/// The next instruction after `i` that is not a wait (`s_waitcnt*`), if any.
fn next_mem(ops: &[String], i: usize) -> Option<&str> {
    ops[i + 1..]
        .iter()
        .map(String::as_str)
        .find(|o| !o.starts_with("s_waitcnt"))
}

/// The previous instruction before `i` that is not a wait, if any.
fn prev_mem(ops: &[String], i: usize) -> Option<&str> {
    ops[..i]
        .iter()
        .rev()
        .map(String::as_str)
        .find(|o| !o.starts_with("s_waitcnt"))
}

/// **The counts of one function** ([`KEYS`], every key present).
pub fn counts(ops: &[String]) -> BTreeMap<&'static str, u64> {
    let mut c: BTreeMap<&'static str, u64> = KEYS.iter().map(|k| (*k, 0)).collect();
    let mut bump = |k: &'static str| *c.entry(k).or_default() += 1;
    for (i, op) in ops.iter().enumerate() {
        let op = op.as_str();
        match op {
            "buffer_wbl2" => {
                bump("buffer_wbl2");
                match next_mem(ops, i) {
                    Some("buffer_invl2") => bump("fence.system"),
                    Some(n) if is_store(n) => bump("release_store.system"),
                    _ => {}
                }
            }
            "buffer_invl2" => bump("buffer_invl2"),
            "buffer_wbinvl1_vol" => bump("buffer_wbinvl1_vol"),
            "s_sleep" => bump("s_sleep"),
            _ if is_atomic(op) => {
                if prev_mem(ops, i) == Some("buffer_wbl2") {
                    bump("release_atomic.system");
                } else if next_mem(ops, i) == Some("buffer_invl2") {
                    bump("acquire_atomic.system");
                } else {
                    bump("atomic.relaxed");
                }
            }
            _ if is_load(op) && next_mem(ops, i) == Some("buffer_invl2") => {
                bump("acquire_load.system")
            }
            _ => {}
        }
    }
    c
}

/// **The listing of program `program`** (the kernels `kernels`, in that order: the image manifest's
/// `kernel` lines) in `dis` (the `llvm-objdump -d` text of the gfx90a code object of the image
/// whose SHA-256 is `code_sha256`), with the disassembler's version line `tool` and the image's
/// object file name `object`. Refused when the text has no function for one of `kernels`.
pub fn listing(
    dis: &str,
    program: &str,
    kernels: &[String],
    code_sha256: &str,
    tool: &str,
    object: &str,
) -> Result<String, String> {
    let fns = functions(dis);
    let mut s = format!(
        "{MAGIC}\ngenerated-by clang-offload-bundler --unbundle (gfx90a) + llvm-objdump -d {object} | \
         coral_offline_litmus::gcn_sync::listing (never edited)\ntool {tool}\ncode-sha256 {code_sha256}\nprogram \
         {program}\n"
    );
    let mut total: BTreeMap<&'static str, u64> = KEYS.iter().map(|k| (*k, 0)).collect();
    for k in kernels {
        let ops = fns
            .get(k)
            .ok_or_else(|| format!("no function {k} in the disassembly of {object}"))?;
        let c = counts(ops);
        s.push_str(&format!("kernel {k}\n"));
        for key in KEYS {
            let n = c.get(key).copied().unwrap_or(0);
            *total.entry(key).or_default() += n;
            s.push_str(&format!("count {key} {n}\n"));
        }
    }
    s.push_str("program-total\n");
    for key in KEYS {
        s.push_str(&format!(
            "count {key} {}\n",
            total.get(key).copied().unwrap_or(0)
        ));
    }
    Ok(s)
}

/// **A parsed listing**.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listing {
    /// The disassembler's version line.
    pub tool: String,
    /// The SHA-256 (hex) of the image the listing is of.
    pub code_sha256: String,
    /// The program (image) name.
    pub program: String,
    /// Each kernel's counts, in listing order.
    pub kernels: Vec<(String, BTreeMap<String, u64>)>,
    /// The program's totals.
    pub total: BTreeMap<String, u64>,
}

impl Listing {
    /// Kernel `k`'s count of `key` (`None` when the listing has no kernel `k`).
    pub fn count(&self, k: &str, key: &str) -> Option<u64> {
        self.kernels
            .iter()
            .find(|(n, _)| n == k)
            .map(|(_, c)| c.get(key).copied().unwrap_or(0))
    }
}

/// **Read a listing**: the format line, then `generated-by`, `tool`, `code-sha256`, `program`, then
/// each `kernel` with its [`KEYS`] counts in order, then `program-total` with its counts, which
/// must be the kernels' sums.
pub fn parse(text: &str) -> Result<Listing, String> {
    let mut lines = text.lines();
    if lines.next() != Some(MAGIC) {
        return Err(format!("not a listing: the first line is not {MAGIC:?}"));
    }
    let mut field = |key: &str| -> Result<String, String> {
        let l = lines.next().ok_or_else(|| format!("no {key} line"))?;
        l.strip_prefix(key)
            .and_then(|r| r.strip_prefix(' '))
            .map(str::to_string)
            .ok_or_else(|| format!("{l:?} is not a {key} line"))
    };
    let _generated = field("generated-by")?;
    let tool = field("tool")?;
    let code_sha256 = field("code-sha256")?;
    let program = field("program")?;
    let rest: Vec<&str> = lines.collect();
    let mut i = 0;
    let read_counts = |i: &mut usize| -> Result<BTreeMap<String, u64>, String> {
        let mut c = BTreeMap::new();
        for key in KEYS {
            let l = rest.get(*i).ok_or_else(|| format!("missing count {key}"))?;
            let n = l
                .strip_prefix("count ")
                .and_then(|r| r.strip_prefix(key))
                .and_then(|r| r.strip_prefix(' '))
                .ok_or_else(|| format!("{l:?} is not `count {key} N`"))?;
            c.insert(
                key.to_string(),
                n.parse::<u64>().map_err(|e| format!("{l:?}: {e}"))?,
            );
            *i += 1;
        }
        Ok(c)
    };
    let mut kernels = Vec::new();
    let total = loop {
        let l = rest.get(i).ok_or("no program-total line")?;
        i += 1;
        if *l == "program-total" {
            break read_counts(&mut i)?;
        }
        let name = l
            .strip_prefix("kernel ")
            .ok_or_else(|| format!("{l:?} is not a kernel line"))?;
        if kernels.iter().any(|(n, _): &(String, _)| n == name) {
            return Err(format!("kernel {name} listed twice"));
        }
        kernels.push((name.to_string(), read_counts(&mut i)?));
    };
    if i != rest.len() {
        return Err(format!("{:?} after the program total", rest[i]));
    }
    for key in KEYS {
        let sum: u64 = kernels
            .iter()
            .map(|(_, c)| c.get(key).copied().unwrap_or(0))
            .sum();
        if total.get(key).copied() != Some(sum) {
            return Err(format!("program-total {key} is not the kernels' sum {sum}"));
        }
    }
    Ok(Listing {
        tool,
        code_sha256,
        program,
        kernels,
        total,
    })
}

/// An assumption's pinned counts of one flag kernel: `(key, count)` pairs (keys of [`KEYS`]).
pub type PinnedCounts<'a> = (&'a str, &'a [(&'a str, u64)]);

/// **Why listing `l` is not the evidence of a two-GPU assumption for program `program`**, one line
/// each: the image manifest pins digest `code_sha256` and lists `kernels`; the assumption names the
/// flag kernels `flag` with the counts it pins for each (the only kernels allowed system-scope
/// synchronization) and the peer writers without synchronization of their own `plain` (every
/// [`SYNC_KEYS`] count zero). Refused: another digest or program; a manifest kernel not listed
/// once, or a listed kernel the manifest lacks; a kernel of the assumption that the program lacks;
/// a flag kernel whose pinned count differs (a system fence removed, or a site moved to a narrower
/// scope, changes `fence.system`, `release_store.system`, `buffer_wbl2`...); a flag kernel with no
/// system-scope release; a kernel outside `flag` with a system-scope release or acquire; a `plain`
/// kernel with any synchronization or atomic.
pub fn listing_errors(
    l: &Listing,
    program: &str,
    code_sha256: &str,
    kernels: &[String],
    flag: &[PinnedCounts<'_>],
    plain: &[&str],
) -> Vec<String> {
    let mut errs = Vec::new();
    if l.code_sha256 != code_sha256 {
        errs.push(format!(
            "the listing is of object {}, the manifest pins {code_sha256}",
            l.code_sha256
        ));
    }
    if l.program != program {
        errs.push(format!(
            "the listing is of program {}, not {program}",
            l.program
        ));
    }
    let listed: Vec<&str> = l.kernels.iter().map(|(n, _)| n.as_str()).collect();
    if listed != kernels.iter().map(String::as_str).collect::<Vec<_>>() {
        errs.push(format!(
            "the listing's kernels are not the manifest's, in order ({} vs {})",
            listed.len(),
            kernels.len()
        ));
    }
    for k in flag.iter().map(|(k, _)| k).chain(plain) {
        if !listed.contains(k) {
            errs.push(format!("row kernel {k} is not in program {program}"));
        }
    }
    for (k, c) in &l.kernels {
        let n = |key: &str| c.get(key).copied().unwrap_or(0);
        if let Some((_, pinned)) = flag.iter().find(|(f, _)| f == k) {
            for (key, want) in pinned.iter() {
                if n(key) != *want {
                    errs.push(format!("{k}: {key} is {}, the row pins {want}", n(key)));
                }
            }
            if n("release_store.system") + n("release_atomic.system") == 0 {
                errs.push(format!("{k}: a flag kernel with no system-scope release"));
            }
        } else if plain.contains(&k.as_str()) {
            for key in SYNC_KEYS {
                if n(key) != 0 {
                    errs.push(format!(
                        "{k}: a peer writer with no synchronization of its own has {key} {}",
                        n(key)
                    ));
                }
            }
        } else if n("buffer_wbl2") != 0 || n("buffer_invl2") != 0 {
            errs.push(format!(
                "{k}: system-scope synchronization (buffer_wbl2 {}, buffer_invl2 {}) outside the row's flag kernels",
                n("buffer_wbl2"),
                n("buffer_invl2")
            ));
        }
    }
    errs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disassembly in `llvm-objdump -d` form: a flag kernel (fence, release store, an acquire
    /// spin of two loads), a plain writer, and a kernel with a relaxed atomic.
    const DIS: &str = "\n/tmp/x.co:\tfile format elf64-amdgpu\n\nDisassembly of section .text:\n\n\
0000000000001000 <k_flag>:\n\
\ts_load_dwordx2 s[0:1], s[4:5], 0x0                         // 000000001000: C0060002 00000000\n\
\tbuffer_wbl2                                                // 000000001008: E0A0C000 00000000\n\
\ts_waitcnt vmcnt(0) lgkmcnt(0)                              // 000000001010: BF8C0070\n\
\tbuffer_invl2                                               // 000000001014: E0A40000 00000000\n\
\tbuffer_wbinvl1_vol                                         // 00000000101C: E0FC0000 00000000\n\
\tbuffer_wbl2                                                // 000000001024: E0A0C000 00000000\n\
\ts_waitcnt vmcnt(0)                                         // 00000000102C: BF8C0F70\n\
\tglobal_store_dword v0, v1, s[0:1]                          // 000000001030: DC708000 00000100\n\
\tglobal_load_dword v1, v0, s[2:3] glc                       // 000000001038: DC518000 01020000\n\
\ts_waitcnt vmcnt(0)                                         // 000000001040: BF8C0F70\n\
\tbuffer_invl2                                               // 000000001044: E0A40000 00000000\n\
\tbuffer_wbinvl1_vol                                         // 00000000104C: E0FC0000 00000000\n\
\ts_sleep 2                                                  // 000000001054: BF8E0002\n\
\tglobal_load_dword v1, v0, s[2:3] glc                       // 000000001058: DC518000 01020000\n\
\ts_waitcnt vmcnt(0)                                         // 000000001060: BF8C0F70\n\
\tbuffer_invl2                                               // 000000001064: E0A40000 00000000\n\
\tbuffer_wbinvl1_vol                                         // 00000000106C: E0FC0000 00000000\n\
\ts_endpgm                                                   // 000000001074: BF810000\n\n\
0000000000002000 <k_copy>:\n\
\tglobal_load_dwordx2 v[0:1], v[0:1], off                    // 000000002000: DC548000 007F0000\n\
\tglobal_store_dwordx2 v[2:3], v[0:1], off                   // 000000002008: DC748000 007F0002\n\
\ts_endpgm                                                   // 000000002010: BF810000\n\n\
0000000000003000 <k_ticket>:\n\
\tglobal_atomic_add v1, v1, v2, s[14:15] glc                 // 000000003000: DD098000 010E0201\n\
\ts_endpgm                                                   // 000000003008: BF810000\n";

    /// The assumption's pins of the flag kernel of [`DIS`].
    const FLAG: &[PinnedCounts<'static>] = &[(
        "k_flag",
        &[
            ("buffer_wbl2", 2),
            ("buffer_invl2", 3),
            ("fence.system", 1),
            ("release_store.system", 1),
            ("acquire_load.system", 2),
        ],
    )];

    fn names() -> Vec<String> {
        ["k_flag", "k_copy", "k_ticket"].map(String::from).to_vec()
    }

    fn listed(dis: &str) -> String {
        listing(dis, "prog", &names(), "ab", "LLVM version 20", "prog.hsaco").expect("listing")
    }

    #[test]
    fn the_counts_follow_the_memory_model() {
        let l = parse(&listed(DIS)).expect("parse");
        let c = |k: &str, key: &str| l.count(k, key).expect("kernel");
        assert_eq!(
            (c("k_flag", "buffer_wbl2"), c("k_flag", "buffer_invl2")),
            (2, 3)
        );
        assert_eq!(
            (
                c("k_flag", "fence.system"),
                c("k_flag", "release_store.system")
            ),
            (1, 1)
        );
        assert_eq!(
            (c("k_flag", "acquire_load.system"), c("k_flag", "s_sleep")),
            (2, 1)
        );
        assert_eq!(c("k_flag", "buffer_wbinvl1_vol"), 3);
        assert!(SYNC_KEYS.iter().all(|k| c("k_copy", k) == 0));
        assert_eq!(
            (
                c("k_ticket", "atomic.relaxed"),
                c("k_ticket", "buffer_wbl2")
            ),
            (1, 0)
        );
        assert_eq!(l.total.get("buffer_wbl2"), Some(&2));
        assert!(
            listing(DIS, "prog", &["k_none".to_string()], "ab", "t", "o").is_err(),
            "a missing kernel is refused"
        );
    }

    /// Controls: the row check refuses a plain writer with a fence, system synchronization outside
    /// the flag kernels, a flag kernel with no release, another digest, and a listing whose total
    /// is not the kernels' sum.
    #[test]
    fn negative_controls_the_row_check_refuses_each_violation() {
        let ok = parse(&listed(DIS)).expect("parse");
        assert!(listing_errors(&ok, "prog", "ab", &names(), FLAG, &["k_copy"]).is_empty());
        let fenced = DIS.replace(
            "\tglobal_store_dwordx2 v[2:3], v[0:1], off",
            "\tbuffer_wbl2\n\tglobal_store_dwordx2 v[2:3], v[0:1], off",
        );
        let l = parse(&listed(&fenced)).expect("parse");
        let e = listing_errors(&l, "prog", "ab", &names(), FLAG, &["k_copy"]);
        assert!(
            e.iter().any(|x| x.starts_with("k_copy: a peer writer")),
            "{e:?}"
        );
        let e = listing_errors(&ok, "prog", "ab", &names(), &[], &["k_copy"]);
        assert!(
            e.iter().any(|x| x.starts_with("k_flag: system-scope")),
            "{e:?}"
        );
        let e = listing_errors(
            &ok,
            "prog",
            "ab",
            &names(),
            &[FLAG[0], ("k_ticket", &[])],
            &["k_copy"],
        );
        assert!(
            e.iter()
                .any(|x| x.starts_with("k_ticket: a flag kernel with no")),
            "{e:?}"
        );
        assert!(!listing_errors(&ok, "prog", "cd", &names(), FLAG, &["k_copy"]).is_empty());
        // A system fence removed, and a release moved to device scope (no buffer_wbl2 before the
        // flag store), each change a pinned count.
        let no_fence = DIS.replacen("buffer_wbl2", "s_nop 0", 1);
        let e = listing_errors(
            &parse(&listed(&no_fence)).expect("parse"),
            "prog",
            "ab",
            &names(),
            FLAG,
            &["k_copy"],
        );
        assert!(
            e.iter().any(|x| x.starts_with("k_flag: fence.system is 0")),
            "{e:?}"
        );
        let second = DIS
            .match_indices("buffer_wbl2")
            .nth(1)
            .map(|(i, _)| i)
            .expect("two buffer_wbl2");
        let device = format!(
            "{}s_nop 0{}",
            &DIS[..second],
            &DIS[second + "buffer_wbl2".len()..]
        );
        let e = listing_errors(
            &parse(&listed(&device)).expect("parse"),
            "prog",
            "ab",
            &names(),
            FLAG,
            &["k_copy"],
        );
        assert!(
            e.iter()
                .any(|x| x.starts_with("k_flag: release_store.system is 0")),
            "{e:?}"
        );
        let bad_total = listed(DIS).replacen(
            "program-total\ncount buffer_wbl2 2",
            "program-total\ncount buffer_wbl2 3",
            1,
        );
        assert!(
            parse(&bad_total).is_err(),
            "a total that is not the kernels' sum is refused"
        );
        assert!(
            parse(&listed(DIS).replacen("kernel k_copy", "kernel k_flag", 1)).is_err(),
            "a kernel listed twice"
        );
    }
}
