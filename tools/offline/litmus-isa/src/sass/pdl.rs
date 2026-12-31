//! **The evidence for a manifest's `pdl` line** (trust assumption `pdl-wait-first`). The line
//! states where the kernel's entry function waits on its programmatic dependency
//! (`griddepcontrol.wait`, [`PDL_WAIT_OPS`] in SASS) and triggers its dependents
//! (`griddepcontrol.launch_dependents`, [`TRIGGER_OPS`]):
//!
//! - `wait-first`: on every path from the entry, the wait runs before any instruction not known to
//!   stay off global memory ([`OFF_GLOBAL_OPS`], an allow-list);
//! - `wait-first-after NAME..`: as `wait-first`, except that global reads ([`EARLY_READ_OPS`]) may
//!   run before the wait (which buffer a load reads is not visible in SASS; the backend gives such
//!   a kernel no early start); no write may;
//! - `trigger-after-wait` (after either form): no trigger runs before the wait on any path (none at
//!   all: the implicit trigger at grid end). Without it, a trigger before the wait is allowed (it
//!   touches no memory).
//!
//! Read from the pinned object's `cuobjdump -sass` text by a walk of the entry's control flow
//! (`walk`); the result is a generated evidence file keyed by the object's digest ([`evidence`],
//! `<set>/pdl/<manifest stem>.pdl`, written by the `coral-sass-pdl` binary) and checked against the
//! manifest ([`evidence_errors`]; the committed files by `tests/committed_pdl_evidence.rs`, the
//! ones a build makes by `coral-sass-pdl` itself).
//!
//! The walk fails closed: an unknown opcode, an indirect branch (`BRX`, `JMX`: not allowed), a
//! register move into a convergence barrier (`BMOV`: not allowed), a call that is neither relative
//! nor the assert idiom (an absolute call straight into `BPT.TRAP`), a branch, call or `BSSY` whose
//! target it cannot read, a `BSYNC` or `BREAK` naming no barrier, a listing with a dropped line, or
//! a path that runs past the function's end before a wait refuses the entry. Convergence barriers
//! are walked as edges to their reconvergence address ([`CONVERGENCE_OPS`]). After a relative call
//! the walk continues at the next instruction and explores the callee too, never assuming the
//! callee waited.

use std::collections::BTreeSet;

use super::{functions, Instruction};

/// The first line of every evidence file (its format version).
pub const MAGIC: &str = "coral-pdl-evidence 2";

/// The SASS opcodes (before the first `.`) of the programmatic dependency wait:
/// `griddepcontrol.wait` on sm_90 (confirmed on a real dump, `fixtures/pdl_plant.sass.txt`). It is
/// the only instruction we know to lower to `ACQBULK`; a wait in any other form is not in this
/// table, so the walk does not stop at it and refuses the entry.
pub const PDL_WAIT_OPS: &[&str] = &["ACQBULK"];

/// The SASS opcodes of the early trigger, `griddepcontrol.launch_dependents` on sm_90 (the FlashMLA
/// decode and FlashInfer norm objects trigger with it after their wait).
pub const TRIGGER_OPS: &[&str] = &["PREEXIT"];

/// **The global reads a `wait-first-after` kernel may run before its wait**: plain and generic
/// loads, the async copy to shared memory, and the tensor-memory load (each reads global memory and
/// writes only registers or shared memory). A bulk copy (`UBLKCP`) is not here: its direction is a
/// modifier, and one direction writes global memory.
pub const EARLY_READ_OPS: &[&str] = &["LDG", "LD", "LDGSTS", "UTMALDG"];

/// **Convergence-barrier control flow** (SASS opcodes before the first `.`): `BSSY Bn, T` names a
/// reconvergence address `T` for barrier `Bn`, and `BREAK Bn` or `BSYNC Bn` may send threads there,
/// an edge that is not in their own operands. The walk takes that edge at the `BSSY`: it goes on to
/// the next instruction and to `T`, and `BREAK` and `BSYNC` go on to the next instruction. A thread
/// can only hold `T` in `Bn` by running that `BSSY` earlier on its path (a barrier is empty at
/// entry and only `BSSY` sets one; `BMOV`, which moves a register into one, is not allowed), so
/// every instruction a thread runs from `T` on before the wait is walked. The FlashMLA decode
/// object has a `BSSY` region before its wait (`fixtures/pdl_flashmla_prefix.sass.txt`).
pub const CONVERGENCE_OPS: &[&str] = &["BSSY", "BSYNC", "BREAK"];

/// **The SASS opcodes (before the first `.`) known to stay off global memory**: integer, float and
/// half arithmetic, compares, selects, conversions, moves and register transfers, warp-level and
/// matrix operations on registers or shared memory, shared, local and constant loads and stores,
/// barriers and fences, and control flow. An allow-list: any other opcode (a global, generic,
/// atomic, texture or surface access, a tensor-memory or bulk copy, a descriptor access, or an
/// opcode this table has never seen) refuses the entry when the walk meets it before the wait, so a
/// new architecture's opcode fails closed. Two exact forms count too: `UTMACCTL.PF`, which
/// prefetches a tensor-map descriptor (a by-value kernel parameter in the kernels with a `pdl`
/// line), not a tensor, and changes no memory; and `BPT.TRAP`, which aborts the grid.
pub const OFF_GLOBAL_OPS: &[&str] = &[
    // integer and logic
    "IADD3",
    "IADD",
    "IMAD",
    "IMUL",
    "ISCADD",
    "LEA",
    "IABS",
    "IMNMX",
    "VIMNMX",
    "VIADD",
    "VIADDMNMX",
    "IDP",
    "LOP3",
    "LOP",
    "SHF",
    "SHL",
    "SHR",
    "PRMT",
    "POPC",
    "FLO",
    "BREV",
    "BMSK",
    "SGXT",
    "ISETP",
    "SEL",
    "PLOP3",
    "PSETP",
    "P2R",
    "R2P",
    // uniform datapath
    "UIADD3",
    "UIMAD",
    "ULEA",
    "UISETP",
    "USEL",
    "UMOV",
    "ULOP3",
    "USHF",
    "UPRMT",
    "UPLOP3",
    "UFLO",
    "UPOPC",
    "UBMSK",
    "USGXT",
    "UBREV",
    "ULDC",
    "S2UR",
    "R2UR",
    "UP2UR",
    "VOTEU",
    // float, half, double
    "FADD",
    "FMUL",
    "FFMA",
    "FMNMX",
    "FSETP",
    "FSEL",
    "FSET",
    "FCHK",
    "FRND",
    "MUFU",
    "HADD2",
    "HMUL2",
    "HFMA2",
    "HMNMX2",
    "HSETP2",
    "HSET2",
    "DADD",
    "DMUL",
    "DFMA",
    "DSETP",
    "DMNMX",
    // conversions and moves
    "F2F",
    "F2I",
    "I2F",
    "I2I",
    "F2FP",
    "I2FP",
    "F2IP",
    "MOV",
    "MOVM",
    "S2R",
    "CS2R",
    "SHFL",
    "VOTE",
    "MATCH",
    "REDUX",
    // matrix operations (registers, or shared memory through a descriptor)
    "HMMA",
    "IMMA",
    "DMMA",
    "HGMMA",
    "IGMMA",
    "QGMMA",
    "BGMMA",
    "WARPGROUP",
    // shared and constant memory
    "LDS",
    "STS",
    "LDSM",
    "STSM",
    "ATOMS",
    "LDC",
    // thread-private local memory (no other grid can write it)
    "LDL",
    "STL",
    // barriers, fences, scheduling
    "BAR",
    "WARPSYNC",
    "SYNCS",
    "ARRIVES",
    "DEPBAR",
    "LDGDEPBAR",
    "MEMBAR",
    "FENCE",
    "ERRBAR",
    "NOP",
    "YIELD",
    "ELECT",
    "NANOSLEEP",
    // control flow (BRA, JMP and CALL are walked; EXIT, RET, KILL and BPT.TRAP end a path)
    "LEPC",
    "BRA",
    "JMP",
    "CALL",
    "EXIT",
    "RET",
    "KILL",
    "BPT",
];
/// The opcode before its first `.` (`LDG.E.128` -> `LDG`).
fn base(op: &str) -> &str {
    op.split('.').next().unwrap_or(op)
}

/// The address a branch, call or `BSSY` names: its last operand, `0x<hex>`.
fn target(x: &Instruction) -> Option<u64> {
    x.args
        .last()
        .and_then(|a| a.strip_prefix("0x"))
        .and_then(|h| u64::from_str_radix(h, 16).ok())
}

/// The convergence barrier an instruction names (`B0`..), if any operand is one.
fn barrier(x: &Instruction) -> Option<&str> {
    x.args
        .iter()
        .map(String::as_str)
        .find(|a| a.len() > 1 && a.starts_with('B') && a[1..].bytes().all(|c| c.is_ascii_digit()))
}

/// The distance between consecutive SASS instructions on the architectures the listings cover
/// (sm_90).
const INS_BYTES: u64 = 0x10;

/// **A `pdl` line's form**: `wait-first` or `wait-first-after NAME..`, then optionally
/// `trigger-after-wait`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdlForm {
    /// The names a `wait-first-after` line lists (empty: `wait-first`).
    pub early_reads: Vec<String>,
    /// Whether the line ends in `trigger-after-wait`.
    pub trigger_after_wait: bool,
}

impl PdlForm {
    /// The form of a `pdl` line's text after `pdl `; refused when it is no form.
    pub fn parse(line: &str) -> Result<PdlForm, String> {
        let mut toks: Vec<&str> = line.split_whitespace().collect();
        let trigger_after_wait = toks.last() == Some(&"trigger-after-wait");
        if trigger_after_wait {
            toks.pop();
        }
        match toks.split_first() {
            Some((&"wait-first", [])) => Ok(PdlForm { early_reads: vec![], trigger_after_wait }),
            Some((&"wait-first-after", names)) if !names.is_empty() && !names.contains(&"trigger-after-wait") => {
                Ok(PdlForm { early_reads: names.iter().map(|n| n.to_string()).collect(), trigger_after_wait })
            }
            _ => Err(format!(
                "`pdl {line}` is no pdl form (wait-first or wait-first-after NAME.., then optionally trigger-after-wait)"
            )),
        }
    }
}

/// **Whether every path through function `ins` from its first instruction keeps form `form` before
/// an unpredicated wait ([`PDL_WAIT_OPS`])**: `Ok`, or why not (the first offending instruction the
/// walk meets, by address and opcode). Before the wait each instruction must stay off global memory
/// ([`OFF_GLOBAL_OPS`]), or be a global read ([`EARLY_READ_OPS`]) under `wait-first-after`, or a
/// trigger ([`TRIGGER_OPS`]) without `trigger-after-wait`. A branch is unconditional only with no
/// `@` predicate and the target as its only operand (`BRA.U !UP0, 0x..` and `BRA.DIV UR4, 0x..`
/// carry their condition as an operand, so they go both ways). A call must be relative (`CALL.REL`)
/// to an address in the function, or absolute straight into an unpredicated `BPT.TRAP` (the
/// compiler's assert-failure idiom: NVIDIA's handler, then a trap that aborts the grid and leaves
/// the CUDA context failed, so nothing on that path reaches a later launch; the callee is not
/// walked). The listing must be whole: instructions `INS_BYTES` apart from address 0, so no line
/// was dropped.
fn walk(ins: &[Instruction], form: &PdlForm) -> Result<(), String> {
    if ins.is_empty() {
        return Err("the function has no instructions".into());
    }
    if let Some((k, x)) = ins
        .iter()
        .enumerate()
        .find(|(k, x)| x.addr != *k as u64 * INS_BYTES)
    {
        return Err(format!(
            "the listing is not whole: instruction {k} is at {:#06x}, not {:#06x}",
            x.addr,
            k as u64 * INS_BYTES
        ));
    }
    let at = |a: u64| ins.iter().position(|y| y.addr == a);
    let mut seen = BTreeSet::new();
    let mut todo = vec![0usize];
    while let Some(i) = todo.pop() {
        let Some(x) = ins.get(i) else {
            return Err("a path runs past the function's end before the wait".into());
        };
        if !seen.insert(i) {
            continue;
        }
        let b = base(&x.op);
        let here = format!("{:#06x} {}", x.addr, x.op);
        if PDL_WAIT_OPS.contains(&b) {
            // An unpredicated wait ends the path; a predicated one may not run, so the path goes on
            // past it.
            if x.is_predicated {
                todo.push(i + 1);
            }
            continue;
        }
        if TRIGGER_OPS.contains(&b) {
            if form.trigger_after_wait {
                return Err(format!(
                    "{here}: an early trigger (launch_dependents) before the wait, under trigger-after-wait"
                ));
            }
            todo.push(i + 1);
            continue;
        }
        let early_read = !form.early_reads.is_empty() && EARLY_READ_OPS.contains(&b);
        if !(OFF_GLOBAL_OPS.contains(&b)
            || CONVERGENCE_OPS.contains(&b)
            || early_read
            || x.op == "UTMACCTL.PF")
        {
            return Err(if form.early_reads.is_empty() {
                format!("{here}: an opcode not known to stay off global memory, before the wait")
            } else {
                format!("{here}: an opcode not known to stay off global memory or only read it, before the wait")
            });
        }
        match b {
            "BRA" | "JMP" => {
                let t = target(x).and_then(at).ok_or_else(|| {
                    format!("{here}: a branch whose target is not in the function")
                })?;
                todo.push(t);
                if x.is_predicated || x.args.len() != 1 {
                    todo.push(i + 1);
                }
            }
            "CALL" if x.op.split('.').any(|m| m == "REL") => {
                let t = target(x)
                    .and_then(at)
                    .ok_or_else(|| format!("{here}: a call whose target is not in the function"))?;
                todo.push(t);
                todo.push(i + 1);
            }
            "CALL" => match ins.get(i + 1) {
                Some(n) if n.op == "BPT.TRAP" && !n.is_predicated => todo.push(i + 1),
                _ => {
                    return Err(format!(
                        "{here}: a call that is neither relative nor into a trap, before the wait"
                    ))
                }
            },
            "BPT" if x.op != "BPT.TRAP" => {
                return Err(format!(
                    "{here}: a breakpoint other than BPT.TRAP, before the wait"
                ))
            }
            "EXIT" | "RET" | "KILL" | "BPT" => {
                if x.is_predicated {
                    todo.push(i + 1);
                }
            }
            "BSSY" => {
                let t = barrier(x).and(target(x)).and_then(at).ok_or_else(|| {
                    format!("{here}: a convergence barrier whose target is not in the function")
                })?;
                todo.push(t);
                todo.push(i + 1);
            }
            "BSYNC" | "BREAK" => {
                barrier(x)
                    .ok_or_else(|| format!("{here}: a convergence barrier op naming no barrier"))?;
                todo.push(i + 1);
            }
            _ => todo.push(i + 1),
        }
    }
    Ok(())
}

/// **The fields of a manifest a `pdl` evidence file is checked against**: `symbol`, `code-sha256`
/// and the `pdl` line's text after `pdl ` (each `None` when the manifest has no such line).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManifestPdl {
    /// The entry function's symbol.
    pub symbol: Option<String>,
    /// The pinned object's SHA-256 (hex).
    pub code_sha256: Option<String>,
    /// The `pdl` line's text after `pdl `.
    pub pdl: Option<String>,
}

/// Read a manifest's [`ManifestPdl`] fields.
pub fn manifest_pdl(text: &str) -> ManifestPdl {
    let mut m = ManifestPdl::default();
    for line in text.lines() {
        let Some((k, v)) = line.split_once(' ') else {
            continue;
        };
        let v = Some(v.trim().to_string());
        match k {
            "symbol" => m.symbol = v,
            "code-sha256" => m.code_sha256 = v,
            "pdl" => m.pdl = v,
            _ => {}
        }
    }
    m
}

/// **The evidence file of `symbol` under `pdl` line `pdl`** (its text after `pdl `) in `sass` (the
/// full `cuobjdump -sass` text of the object whose SHA-256 is `code_sha256`, dumped in container
/// image `tool`). Refused when the text has no function `symbol` or `pdl` is no form.
pub fn evidence(
    sass: &str,
    symbol: &str,
    pdl: &str,
    code_sha256: &str,
    tool: &str,
) -> Result<String, String> {
    let form = PdlForm::parse(pdl)?;
    let fns = functions(sass);
    let ins = fns
        .get(symbol)
        .ok_or_else(|| format!("no function {symbol} in the dump of object {code_sha256}"))?;
    let verdict = match walk(ins, &form) {
        Ok(()) => "holds".to_string(),
        Err(why) => format!("fails {why}"),
    };
    Ok(format!(
        "{MAGIC}\ngenerated-by cuobjdump -sass | coral-sass-pdl (coral_offline_litmus_isa::sass::pdl; never edited)\ntool \
         {tool}\ncode-sha256 {code_sha256}\nsymbol {symbol}\npdl {pdl}\n{verdict}\n"
    ))
}

/// **A parsed evidence file**.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdlEvidence {
    /// The container image the object was dumped in.
    pub tool: String,
    /// The object's SHA-256 (hex).
    pub code_sha256: String,
    /// The entry's symbol.
    pub symbol: String,
    /// The `pdl` line the walk checked (its text after `pdl `).
    pub pdl: String,
    /// `Ok` when the form holds on every path, else why not.
    pub verdict: Result<(), String>,
}

/// **Read an evidence file**: the format line, then `generated-by`, `tool`, `code-sha256`,
/// `symbol`, `pdl`, then one verdict line and nothing else.
pub fn parse(text: &str) -> Result<PdlEvidence, String> {
    let mut lines = text.lines();
    if lines.next() != Some(MAGIC) {
        return Err(format!(
            "not a pdl evidence file: the first line is not {MAGIC:?}"
        ));
    }
    let mut field = |key: &str| -> Result<String, String> {
        let l = lines.next().ok_or_else(|| format!("no {key} line"))?;
        l.strip_prefix(key)
            .and_then(|r| r.strip_prefix(' '))
            .map(str::to_string)
            .ok_or_else(|| format!("{l:?} is not a {key} line"))
    };
    field("generated-by")?;
    let (tool, code_sha256, symbol, pdl) = (
        field("tool")?,
        field("code-sha256")?,
        field("symbol")?,
        field("pdl")?,
    );
    let verdict = match lines.next() {
        Some("holds") => Ok(()),
        Some(l) => match l.strip_prefix("fails ") {
            Some(why) => Err(why.to_string()),
            None => return Err(format!("{l:?} is not a verdict line")),
        },
        None => return Err("no verdict line".into()),
    };
    if let Some(l) = lines.next() {
        return Err(format!("{l:?} after the verdict"));
    }
    Ok(PdlEvidence {
        tool,
        code_sha256,
        symbol,
        pdl,
        verdict,
    })
}

/// **Why evidence `e` does not back manifest `m`'s `pdl` line**: another digest, symbol or `pdl`
/// line, or a verdict that does not hold.
pub fn evidence_errors(e: &PdlEvidence, m: &ManifestPdl) -> Vec<String> {
    let mut errs = Vec::new();
    let mut differ = |what: &str, ours: &str, theirs: &Option<String>| {
        if theirs.as_deref() != Some(ours) {
            errs.push(format!(
                "the pdl evidence is of {what} {ours}, the manifest's is {}",
                theirs.as_deref().unwrap_or("absent")
            ));
        }
    };
    differ("object", &e.code_sha256, &m.code_sha256);
    differ("symbol", &e.symbol, &m.symbol);
    differ("pdl line", &e.pdl, &m.pdl);
    if let Err(why) = &e.verdict {
        errs.push(format!("the pdl line does not hold: {why}"));
    }
    errs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dump of one function `f` with body `body` (lines `addr op args`).
    fn dump(body: &[(u64, &str)]) -> String {
        let mut s = "\t\tFunction : f\n".to_string();
        for (a, ins) in body {
            s.push_str(&format!(
                "        /*{a:04x}*/                   {ins} ;  /* 0x0 */\n"
            ));
        }
        s
    }

    fn under(pdl: &str, body: &[(u64, &str)]) -> Result<(), String> {
        walk(&functions(&dump(body))["f"], &PdlForm::parse(pdl).unwrap())
    }

    fn verdict(body: &[(u64, &str)]) -> Result<(), String> {
        under("wait-first", body)
    }

    #[test]
    fn the_forms_parse_and_others_are_refused() {
        let f = PdlForm::parse("wait-first-after a b trigger-after-wait").unwrap();
        assert_eq!((f.early_reads.len(), f.trigger_after_wait), (2, true));
        assert_eq!(
            PdlForm::parse("wait-first").unwrap(),
            PdlForm {
                early_reads: vec![],
                trigger_after_wait: false
            }
        );
        for bad in [
            "wait-first-after",
            "eager",
            "wait-first late",
            "wait-first-after trigger-after-wait",
            "",
        ] {
            assert!(PdlForm::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_wait_first_holds() {
        let body = [
            (0x00, "S2R R0, SR_TID.X"),
            (0x10, "LDC R1, c[0x0][0x28]"),
            (0x20, "ACQBULK"),
            (0x30, "LDG.E R2, desc[UR4][R4.64]"),
            (0x40, "STG.E desc[UR4][R6.64], R2"),
            (0x50, "EXIT"),
        ];
        assert_eq!(verdict(&body), Ok(()));
        let e = evidence(&dump(&body), "f", "wait-first", "ab", "img").unwrap();
        let p = parse(&e).unwrap();
        assert_eq!(p.verdict, Ok(()));
        let m = manifest_pdl("entry f\nsymbol f\ncode-sha256 ab\npdl wait-first\n");
        assert!(evidence_errors(&p, &m).is_empty());
    }

    #[test]
    fn negctl_a_read_before_the_wait_is_refused() {
        let e = verdict(&[
            (0x00, "LDG.E R2, desc[UR4][R4.64]"),
            (0x10, "ACQBULK"),
            (0x20, "EXIT"),
        ])
        .unwrap_err();
        assert!(
            e.contains("0x0000 LDG.E") && e.contains("not known to stay off global memory"),
            "{e}"
        );
    }

    #[test]
    fn negctl_a_wait_on_one_branch_only_is_refused() {
        // @P0 jumps over the wait to a store.
        let e = verdict(&[
            (0x00, "@P0 BRA 0x20"),
            (0x10, "ACQBULK"),
            (0x20, "STG.E desc[UR4][R6.64], R2"),
            (0x30, "EXIT"),
        ])
        .unwrap_err();
        assert!(e.contains("0x0020 STG.E"), "{e}");
    }

    #[test]
    fn negctl_a_predicated_wait_does_not_count() {
        let e = verdict(&[
            (0x00, "@P1 ACQBULK"),
            (0x10, "LDG.E R2, desc[UR4][R4.64]"),
            (0x20, "EXIT"),
        ])
        .unwrap_err();
        assert!(e.contains("LDG.E"), "{e}");
    }

    #[test]
    fn negctl_a_global_access_in_a_callee_before_the_wait_is_refused() {
        let e = verdict(&[
            (0x00, "CALL.REL.NOINC 0x30"),
            (0x10, "ACQBULK"),
            (0x20, "EXIT"),
            (0x30, "ATOMG.E.ADD.STRONG.GPU PT, R0, desc[UR4][R2.64], R5"),
            (0x40, "RET.REL.NODEC R20 0x0"),
        ])
        .unwrap_err();
        assert!(e.contains("0x0030 ATOMG"), "{e}");
    }

    #[test]
    fn negctl_generic_tma_and_indirect_are_refused() {
        for (op, why) in [
            ("LD.E R2, [R4.64]", "not known to stay off"),
            ("UTMALDG.2D [UR8], [UR4]", "not known to stay off"),
            ("LDGMC.E.ADD R2, [R4.64]", "not known to stay off"),
            ("UTMACCTL.IV [UR4]", "not known to stay off"),
            ("TEXS R0, R2, R4, 0x0", "not known to stay off"),
            ("SUQUERY R0, R2", "not known to stay off"),
            ("BRX R4 -0x40", "not known to stay off"),
            ("BMOV.32 B0, R2", "not known to stay off"),
            ("CALL.ABS.NOINC 0x0", "neither relative nor into a trap"),
            ("BPT.INT 0x1", "other than BPT.TRAP"),
            ("BSYNC", "naming no barrier"),
            ("BSSY B0, 0x400", "target is not in the function"),
        ] {
            let e = verdict(&[(0x00, op), (0x10, "ACQBULK"), (0x20, "EXIT")]).unwrap_err();
            assert!(e.contains(why), "{op}: {e}");
        }
        // A path that falls off the end before any wait.
        assert!(verdict(&[(0x00, "S2R R0, SR_TID.X")])
            .unwrap_err()
            .contains("past the function's end"));
        // A descriptor prefetch is no access; an absolute call straight into a trap ends its path.
        assert_eq!(
            verdict(&[
                (0x00, "UTMACCTL.PF [UR4]"),
                (0x10, "ACQBULK"),
                (0x20, "EXIT")
            ]),
            Ok(())
        );
        let assert_idiom = [
            (0x00, "@P0 BRA 0x30"),
            (0x10, "CALL.ABS.NOINC R8"),
            (0x20, "BPT.TRAP 0x1"),
            (0x30, "ACQBULK"),
        ];
        assert_eq!(verdict(&assert_idiom), Ok(()));
    }

    #[test]
    fn negctl_a_branch_conditioned_through_an_operand_goes_both_ways() {
        for br in ["BRA.U !UP0, 0x20", "BRA.DIV UR4, 0x20"] {
            let e = verdict(&[
                (0x00, br),
                (0x10, "LDG.E R2, desc[UR4][R4.64]"),
                (0x20, "ACQBULK"),
                (0x30, "EXIT"),
            ])
            .unwrap_err();
            assert!(e.contains("0x0010 LDG.E"), "{br}: {e}");
        }
        // Control: the same shape with an unconditional branch skips the load.
        let ok = verdict(&[
            (0x00, "BRA 0x20"),
            (0x10, "LDG.E R2, desc[UR4][R4.64]"),
            (0x20, "ACQBULK"),
            (0x30, "EXIT"),
        ]);
        assert_eq!(ok, Ok(()));
    }

    /// A `BSSY` is walked as an edge to its reconvergence address. Each listing below must fail
    /// without it: read as fall-through, every walked path reaches the wait before the load.
    #[test]
    fn negctl_a_convergence_barrier_edge_past_the_wait_is_walked() {
        for (k, op) in [(0, "BSSY B0, 0x30"), (1, "@P0 BREAK B0"), (1, "BSYNC B0")] {
            let mut body = vec![
                (0x00, "BSSY B0, 0x30"),
                (0x10, "ACQBULK"),
                (0x20, "EXIT"),
                (0x30, "LDG.E R2, desc[UR4][R4.64]"),
                (0x40, "EXIT"),
            ];
            if k == 1 {
                body = vec![
                    (0x00, "BSSY B0, 0x40"),
                    (0x10, op),
                    (0x20, "ACQBULK"),
                    (0x30, "EXIT"),
                    (0x40, "LDG.E R2, desc[UR4][R4.64]"),
                    (0x50, "EXIT"),
                ];
            }
            let e = verdict(&body).unwrap_err();
            assert!(e.contains(" LDG.E"), "{op}: {e}");
        }
        // Control: a region whose reconvergence address is still before the wait holds.
        let ok = verdict(&[
            (0x00, "BSSY B0, 0x30"),
            (0x10, "@P0 BRA 0x20"),
            (0x20, "BSYNC B0"),
            (0x30, "ACQBULK"),
        ]);
        assert_eq!(ok, Ok(()));
    }

    /// The hand-written planted listing (`fixtures/pdl_bssy_plant.sass.txt`): a `BREAK` under `@P0`
    /// sends threads to the `BSSY` reconvergence address, past the wait, straight to an `LDG`. The
    /// walk follows that edge to the `LDG`.
    #[test]
    fn negctl_a_break_past_the_wait_to_a_load_is_refused() {
        let sass = include_str!("fixtures/pdl_bssy_plant.sass.txt");
        let e = walk(
            &functions(sass)["pdl_break_past_wait"],
            &PdlForm::parse("wait-first").unwrap(),
        )
        .unwrap_err();
        assert!(e.starts_with("0x0070 LDG"), "{e}");
    }

    #[test]
    fn negctl_a_listing_with_a_dropped_line_is_refused() {
        let e = verdict(&[
            (0x00, "S2R R0, SR_TID.X"),
            (0x20, "ACQBULK"),
            (0x30, "EXIT"),
        ])
        .unwrap_err();
        assert!(e.contains("not whole"), "{e}");
    }

    #[test]
    fn a_wait_reached_on_every_branch_holds() {
        let body = [
            (0x00, "@P0 BRA 0x30"),
            (0x10, "ACQBULK"),
            (0x20, "BRA 0x40"),
            (0x30, "ACQBULK"),
            (0x40, "LDG.E R2, desc[UR4][R4.64]"),
            (0x50, "EXIT"),
        ];
        assert_eq!(verdict(&body), Ok(()));
    }

    #[test]
    fn wait_first_after_allows_reads_and_refuses_writes_before_the_wait() {
        let read = [
            (0x00, "LDG.E.CONSTANT R2, desc[UR4][R4.64]"),
            (0x10, "ACQBULK"),
            (0x20, "EXIT"),
        ];
        assert_eq!(under("wait-first-after n", &read), Ok(()));
        for w in [
            "STG.E desc[UR4][R2.64], R3",
            "@!P0 RED.E.ADD.STRONG.GPU desc[UR4][R2.64], R3",
            "UBLKCP.G.S [UR4], [UR6], UR8",
        ] {
            let e = under(
                "wait-first-after n",
                &[(0x00, w), (0x10, "ACQBULK"), (0x20, "EXIT")],
            )
            .unwrap_err();
            assert!(
                e.starts_with("0x0000 ") && e.contains("or only read it"),
                "{w}: {e}"
            );
        }
    }

    #[test]
    fn a_trigger_before_the_wait_is_refused_only_under_trigger_after_wait() {
        let early = [(0x00, "PREEXIT"), (0x10, "ACQBULK"), (0x20, "EXIT")];
        assert!(under("wait-first trigger-after-wait", &early)
            .unwrap_err()
            .contains("0x0000 PREEXIT"));
        assert_eq!(
            under("wait-first", &early),
            Ok(()),
            "no trigger claim, no refusal"
        );
        let late = [(0x00, "ACQBULK"), (0x10, "PREEXIT"), (0x20, "EXIT")];
        assert_eq!(under("wait-first trigger-after-wait", &late), Ok(()));
    }

    /// The planted controls (`fixtures/pdl_branch_plant.sass.txt`): a `@P0 BRA` skips the wait to a
    /// global store, and to an early trigger. In address order both come after the wait, so a
    /// straight-line reading passes them; the walk refuses each, and passes the same listings under
    /// the form that allows them.
    #[test]
    fn negctl_a_write_or_a_trigger_on_a_branch_around_the_wait_is_refused() {
        let fns = functions(include_str!("fixtures/pdl_branch_plant.sass.txt"));
        let f = |p: &str| PdlForm::parse(p).unwrap();
        let e = walk(&fns["pdl_write_around_wait"], &f("wait-first-after n")).unwrap_err();
        assert!(e.starts_with("0x0070 STG.E"), "{e}");
        let e = walk(
            &fns["pdl_trigger_around_wait"],
            &f("wait-first-after n trigger-after-wait"),
        )
        .unwrap_err();
        assert!(e.starts_with("0x0070 PREEXIT"), "{e}");
        assert_eq!(
            walk(&fns["pdl_trigger_around_wait"], &f("wait-first-after n")),
            Ok(())
        );
    }

    /// The pinned FlashMLA objects' entries, from the entry to their wait
    /// (`fixtures/pdl_flashmla_prefix.sass.txt`): decode holds `wait-first trigger-after-wait`
    /// across its `BSSY` region and descriptor prefetches; combine holds `wait-first-after` with
    /// its two early `LDG`s and its assert path, and is refused as plain `wait-first`.
    #[test]
    fn the_pinned_flashmla_prefixes_hold_their_lines() {
        let fns = functions(include_str!("fixtures/pdl_flashmla_prefix.sass.txt"));
        let f = |p: &str| PdlForm::parse(p).unwrap();
        assert_eq!(
            walk(
                &fns["flashmla_decode_prefix"],
                &f("wait-first trigger-after-wait")
            ),
            Ok(())
        );
        assert_eq!(
            walk(
                &fns["flashmla_combine_prefix"],
                &f("wait-first-after params.num_splits_ptr")
            ),
            Ok(())
        );
        let e = walk(&fns["flashmla_combine_prefix"], &f("wait-first")).unwrap_err();
        assert!(e.contains("LDG.E.CONSTANT"), "{e}");
    }

    /// The planted kernels built for real (`fixtures/pdl_plant.cu`, its sm_90 dump committed beside
    /// it): the wait is `ACQBULK`; `pdl_wait_first` holds, `pdl_read_first` is refused at its `LDG`
    /// before the wait.
    #[test]
    fn the_real_planted_dump_holds_and_refuses() {
        let sass = include_str!("fixtures/pdl_plant.sass.txt");
        let fns = functions(sass);
        let wf = PdlForm::parse("wait-first").unwrap();
        assert!(
            fns["pdl_wait_first"].iter().any(|x| x.op == "ACQBULK"),
            "griddepcontrol.wait is ACQBULK on sm_90"
        );
        assert_eq!(walk(&fns["pdl_wait_first"], &wf), Ok(()));
        let e = walk(&fns["pdl_read_first"], &wf).unwrap_err();
        assert!(e.starts_with("0x0090 LDG.E"), "{e}");
    }

    #[test]
    fn negctl_evidence_of_other_bytes_or_a_failing_verdict_is_refused() {
        let bad = dump(&[
            (0x00, "LDG.E R2, desc[UR4][R4.64]"),
            (0x10, "ACQBULK"),
            (0x20, "EXIT"),
        ]);
        let p = parse(&evidence(&bad, "f", "wait-first", "ab", "t").unwrap()).unwrap();
        let e = evidence_errors(
            &p,
            &manifest_pdl("symbol g\ncode-sha256 cd\npdl wait-first-after x\n"),
        );
        assert_eq!(e.len(), 4, "{e:?}");
        assert!(
            e[0].contains("object ab") && e[1].contains("symbol f") && e[2].contains("pdl line")
        );
        assert!(e[3].contains("does not hold"));
        assert!(parse(
            "coral-pdl-evidence 2\ngenerated-by x\ntool t\ncode-sha256 ab\nsymbol f\npdl wait-first\nmaybe\n"
        )
        .is_err());
        assert!(evidence(&bad, "g", "wait-first", "ab", "t").is_err());
        assert!(evidence(&bad, "f", "eager", "ab", "t").is_err());
    }
}
