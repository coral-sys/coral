//! **SASS listings**: what a pinned CUDA image's entry evaluates on the special-function unit, as
//! evidence for the figures its declarations cite (`fn_ulps`, a group's cites). A listing is
//! generated from `cuobjdump -sass` of the pinned object by [`listing`], never written by hand (the
//! `coral-sass-listing` binary writes it from the pinned image's dump). [`listing_errors`] checks
//! it against the entry's manifest and citations.
//!
//! A listing counts, in the entry's own function only, each `MUFU.*` operation (predicates and
//! register reuse flags ignored, the operation's modifiers kept), the `MUFU.RCP`s that are the
//! compiler's integer-division idiom (`MUFU.RCP.intdiv`: the source register last written by
//! `I2F*.RP`, the result next read by an add of `0xffffffe`), and the subroutine calls (`CALL`).
//!
//! **The logf fingerprint.** A function that runs libdevice's flush-to-zero `logf` polynomial (an
//! `FFMA.FTZ` adding its leading coefficient, [`LOGF_POLY`]) also lists what identifies each
//! instance of that routine: `logf.poly`, the polynomials started; `logf.chain`, those whose Horner
//! chain (followed through each step's result register, so the schedule does not matter) adds
//! exactly [`LOGF_POLY`] in order; `logf.reduce`, the range reductions `bits - 0x3f2aaaab`
//! (`IADD3 .., -0x3f2aaaab, RZ`, or `VIADD .., 0xc0d55555`, the same 32-bit add); `logf.scale`, the
//! exponent scales (`FFMA.FTZ .., 2^-23, RZ`); `logf.ln2`, the `ln 2` terms
//! (`FFMA.FTZ .., 0.69314718246459960938, R`); and `ftz.<op>`, every flush-to-zero instruction of
//! the function by operation. [`logf_instances`] reads them: two images whose listings it accepts
//! run the same `logf`, instance for instance. A function without that polynomial lists none of
//! these.

use std::collections::{BTreeMap, BTreeSet};

pub mod pdl;

/// The first line of every listing (its format version).
pub const MAGIC: &str = "coral-sass-listing 1";

/// One SASS instruction: its address, whether it is predicated (`@P0 ...`), the opcode (with
/// modifiers) and the operands, predicate and `.reuse` flags stripped.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Instruction {
    addr: u64,
    is_predicated: bool,
    op: String,
    args: Vec<String>,
}

/// The instructions of each function in a `cuobjdump -sass` text, by symbol, in order.
fn functions(text: &str) -> BTreeMap<String, Vec<Instruction>> {
    let mut out: BTreeMap<String, Vec<Instruction>> = BTreeMap::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        if let Some((_, name)) = line.split_once("Function : ") {
            let name = name.trim().to_string();
            out.entry(name.clone()).or_default();
            cur = Some(name);
            continue;
        }
        let Some(f) = cur.as_ref() else { continue };
        // `        /*0140*/                   MUFU.RCP R0, R0 ;      /* 0x... */`
        let t = line.trim_start();
        let Some(rest) = t.strip_prefix("/*") else {
            continue;
        };
        let Some((addr, body)) = rest.split_once("*/") else {
            continue;
        };
        if addr.is_empty() || !addr.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let Some((ins, _)) = body.split_once(';') else {
            continue;
        };
        let Ok(addr) = u64::from_str_radix(addr, 16) else {
            continue;
        };
        let mut words = ins.trim();
        let pred = words.starts_with('@');
        if pred {
            words = words
                .split_once(char::is_whitespace)
                .map_or("", |(_, r)| r.trim_start());
        }
        let (op, args) = words.split_once(char::is_whitespace).unwrap_or((words, ""));
        let args = args
            .split(',')
            .map(|a| a.trim().trim_end_matches(".reuse").to_string())
            .filter(|a| !a.is_empty())
            .collect();
        if let Some(v) = out.get_mut(f) {
            v.push(Instruction {
                addr,
                is_predicated: pred,
                op: op.to_string(),
                args,
            });
        }
    }
    out
}

/// The register an operand names (`-R5`, `|R5|`, `R5.reuse` all name `R5`).
fn reg(a: &str) -> &str {
    a.trim_start_matches(['-', '|', '!']).trim_end_matches('|')
}

/// The reciprocal's bias before `F2I.TRUNC` in the compiler's integer-division seed: `0xffffffe`
/// for a 32-bit division, `0x1ffffffe` for a 64-bit one (`I2F.U64.RP`, `MUFU.RCP`, `+0x1ffffffe`,
/// `F2I.U64.TRUNC`).
pub const INT_DIV_BIAS: [&str; 2] = ["0xffffffe", "0x1ffffffe"];

/// **Whether the `MUFU.RCP` at `i` is the compiler's integer-division idiom**: its source register
/// was last written by a round-toward-+inf integer-to-float conversion (`I2F*.RP`, the divisor),
/// and the next instruction that reads its result adds one of [`INT_DIV_BIAS`] to it, before
/// anything overwrites it. The quotient is then corrected in integer arithmetic, so the
/// reciprocal's error never reaches a value.
fn is_int_div(ins: &[Instruction], i: usize) -> bool {
    let (Some(dst), Some(src)) = (ins[i].args.first(), ins[i].args.get(1)) else {
        return false;
    };
    let (dst, src) = (reg(dst), reg(src));
    let writer = ins[..i]
        .iter()
        .rev()
        .find(|x| x.args.first().map(|a| reg(a)) == Some(src));
    if !writer.is_some_and(|w| w.op.starts_with("I2F") && w.op.split('.').any(|m| m == "RP")) {
        return false;
    }
    for x in &ins[i + 1..] {
        if x.args.iter().skip(1).any(|a| reg(a) == dst) {
            return x.args.iter().any(|a| INT_DIV_BIAS.contains(&a.as_str()));
        }
        if x.args.first().map(|a| reg(a)) == Some(dst) {
            return false;
        }
    }
    false
}

/// The opcodes (before the first `.`) an integer-only subroutine may run: integer arithmetic,
/// compares, selects, moves, logic and shifts, on general or uniform registers, and `RET`. An
/// allow-list, so an operation not named here (any float operation, a memory access, a branch,
/// another call, an opcode this table has never seen) makes the callee not integer-only: fail
/// closed. The integer-division seed's three float-side steps are allowed one by one in
/// `int_only_callee`, not here.
pub const INT_CALLEE_OPS: &[&str] = &[
    "IADD3", "IADD", "IMAD", "IMUL", "ISCADD", "LEA", "ISETP", "SEL", "MOV", "VIADD", "VIMNMX",
    "IMNMX", "IABS", "LOP3", "LOP", "SHF", "SHL", "SHR", "PRMT", "POPC", "FLO", "BREV", "BMSK",
    "SGXT", "PLOP3", "P2R", "R2P", "NOP", "UIADD3", "UIMAD", "ULEA", "UISETP", "USEL", "UMOV",
    "ULOP3", "USHF", "UPRMT", "UPLOP3", "RET",
];

/// **Whether the subroutine at instruction `t` is integer-only**: every instruction from `t` up to
/// its first unpredicated `RET` is one of [`INT_CALLEE_OPS`], or a step of the integer-division
/// seed: `I2F` rounding toward +inf (`.RP`), a `MUFU.RCP` that [`is_int_div`] accepts, `F2I`
/// truncating (`.TRUNC`). No `RET` before the function's end, a branch or call inside, or any other
/// operation: not integer-only. Such a routine computes an exact integer (the 64-bit integer
/// division nvcc emits as a subroutine), so no floating-point rounding reaches a value.
fn int_only_callee(ins: &[Instruction], t: usize) -> bool {
    for (i, x) in ins.iter().enumerate().skip(t) {
        let mut parts = x.op.split('.');
        let base = parts.next().unwrap_or("");
        let ok = INT_CALLEE_OPS.contains(&base)
            || (base == "I2F" && x.op.split('.').any(|m| m == "RP"))
            || (base == "F2I" && x.op.split('.').any(|m| m == "TRUNC"))
            || (x.op == "MUFU.RCP" && is_int_div(ins, i));
        if !ok {
            return false;
        }
        if base == "RET" && !x.is_predicated {
            return true;
        }
    }
    false
}

/// The address a `CALL` jumps to: its first operand, `0x<hex>`.
fn call_target(x: &Instruction) -> Option<u64> {
    x.args
        .first()
        .and_then(|a| a.strip_prefix("0x"))
        .and_then(|h| u64::from_str_radix(h, 16).ok())
}

/// **The counts of one function**: each `MUFU.*` operation, `MUFU.RCP.intdiv`, `CALL` (always
/// present), and, when it calls, `CALL.int`: the calls whose callee (in the same function, the
/// call's target address) is integer-only ([`int_only_callee`]).
fn counts(ins: &[Instruction]) -> BTreeMap<String, u64> {
    let mut c = BTreeMap::new();
    c.insert("CALL".to_string(), 0);
    let mut int_calls = 0;
    for (i, x) in ins.iter().enumerate() {
        if x.op.starts_with("MUFU.") {
            *c.entry(x.op.clone()).or_insert(0) += 1;
            if x.op == "MUFU.RCP" && is_int_div(ins, i) {
                *c.entry("MUFU.RCP.intdiv".to_string()).or_insert(0) += 1;
            }
        } else if x.op.starts_with("CALL") {
            *c.entry("CALL".to_string()).or_insert(0) += 1;
            let at = call_target(x).and_then(|t| ins.iter().position(|y| y.addr == t));
            int_calls += u64::from(at.is_some_and(|t| int_only_callee(ins, t)));
        }
    }
    if c["CALL"] > 0 {
        c.insert("CALL.int".to_string(), int_calls);
    }
    logf_counts(ins, &mut c);
    c
}

/// **libdevice `__nv_logf`'s polynomial** as its flush-to-zero build compiles (Triton 3.8.0's
/// libdevice.10.bc): the coefficients its Horner chain adds, in order, as `cuobjdump` prints them.
pub const LOGF_POLY: [&str; 8] = [
    "0.14084610342979431152",
    "-0.12148627638816833496",
    "0.13980610668659210205",
    "-0.16684235632419586182",
    "0.20012299716472625732",
    "-0.24999669194221496582",
    "0.33333182334899902344",
    "-0.5",
];

/// `FFMA.FTZ d, a, b, c`'s operands when `x` is one: (d, b, c), the result, the running value and
/// the addend.
fn ffma_ftz(x: &Instruction) -> Option<(&str, &str, &str)> {
    match (x.op.as_str(), x.args.as_slice()) {
        ("FFMA.FTZ", [d, _, b, c]) => Some((reg(d), reg(b), c.as_str())),
        _ => None,
    }
}

/// Whether `a` names a general register (`R5`, not `RZ` or an immediate).
fn is_reg(a: &str) -> bool {
    a.strip_prefix('R')
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// **The logf fingerprint of one function** (the module comment), added to `c` when the function
/// starts at least one [`LOGF_POLY`] polynomial.
fn logf_counts(ins: &[Instruction], c: &mut BTreeMap<String, u64>) {
    let mut add = |key: &str, n: u64| *c.entry(key.to_string()).or_insert(0) += n;
    let (mut poly, mut chain) = (0, 0);
    for (k, x) in ins.iter().enumerate() {
        let Some((d, _, first)) = ffma_ftz(x).filter(|f| f.2 == LOGF_POLY[0]) else {
            continue;
        };
        poly += 1;
        let (mut cur, mut seen) = (d, vec![first]);
        for y in &ins[k + 1..] {
            if let Some((d2, _, c2)) =
                ffma_ftz(y).filter(|f| f.1 == cur && LOGF_POLY.contains(&f.2))
            {
                seen.push(c2);
                cur = d2;
                if c2 == LOGF_POLY[7] {
                    break;
                }
            }
        }
        chain += u64::from(seen == LOGF_POLY);
    }
    if poly == 0 {
        return;
    }
    let count = |f: &dyn Fn(&Instruction) -> bool| ins.iter().filter(|x| f(x)).count() as u64;
    let reduce = count(&|x| match (x.op.as_str(), x.args.as_slice()) {
        ("IADD3", [_, _, k, z]) => k == "-0x3f2aaaab" && z == "RZ",
        ("VIADD", [_, _, k]) => k == "0xc0d55555",
        _ => false,
    });
    let scale = count(&|x| {
        matches!(x.args.as_slice(), [_, _, k, z] if x.op == "FFMA.FTZ"
        && k == "1.1920928955078125e-07" && z == "RZ")
    });
    let ln2 = count(&|x| {
        matches!(x.args.as_slice(), [_, _, k, r] if x.op == "FFMA.FTZ"
        && k == "0.69314718246459960938" && is_reg(r))
    });
    for (key, n) in [
        ("logf.poly", poly),
        ("logf.chain", chain),
        ("logf.reduce", reduce),
        ("logf.scale", scale),
        ("logf.ln2", ln2),
    ] {
        add(key, n);
    }
    for x in ins
        .iter()
        .filter(|x| x.op.split('.').skip(1).any(|m| m == "FTZ"))
    {
        add(&format!("ftz.{}", x.op.split('.').next().unwrap_or("")), 1);
    }
}

/// **How many instances of libdevice's flush-to-zero `logf` listing `l` shows**, when every one is
/// that routine whole: `n` polynomials started, each chain exactly [`LOGF_POLY`], `n` range
/// reductions, `n` exponent scales and `n` `ln 2` terms, and no flush-to-zero instruction but those
/// twelve `FFMA.FTZ` per instance. Refused (each reason, one line) otherwise, and when the listing
/// shows no instance. A build of `logf` that keeps the subnormal-operand branch (an operand with no
/// range fact) scales the operand another way and is refused.
pub fn logf_instances(l: &Listing) -> Result<u64, Vec<String>> {
    let n = l.count("logf.poly");
    if n == 0 {
        return Err(vec!["no logf polynomial".to_string()]);
    }
    let mut errs = Vec::new();
    for (key, what) in [
        ("logf.chain", "exact Horner chains"),
        ("logf.reduce", "range reductions"),
        ("logf.scale", "exponent scales"),
        ("logf.ln2", "ln 2 terms"),
    ] {
        if l.count(key) != n {
            errs.push(format!("{} {what} for {n} logf polynomials", l.count(key)));
        }
    }
    for (op, &k) in l.counts.iter().filter(|(op, _)| op.starts_with("ftz.")) {
        if op == "ftz.FFMA" && k == 12 * n {
            continue;
        }
        errs.push(format!(
            "{k} {op} for {n} logf instances (each runs 12 FFMA.FTZ and no other flush-to-zero op)"
        ));
    }
    if l.count("ftz.FFMA") == 0 {
        errs.push(format!("no FFMA.FTZ for {n} logf instances"));
    }
    if errs.is_empty() {
        Ok(n)
    } else {
        Err(errs)
    }
}

/// **The listing of `symbol`** in `sass` (the full `cuobjdump -sass` text of the object whose
/// SHA-256 is `code_sha256`), with the dump tool's version line `tool` and the object's file name
/// `object`. Refused when the text has no function `symbol`.
pub fn listing(
    sass: &str,
    symbol: &str,
    code_sha256: &str,
    tool: &str,
    object: &str,
) -> Result<String, String> {
    let fns = functions(sass);
    let ins = fns
        .get(symbol)
        .ok_or_else(|| format!("no function {symbol} in the dump of {object}"))?;
    let mut s = format!(
        "{MAGIC}\ngenerated-by cuobjdump -sass {object} | coral_offline_litmus::sass::listing (never edited)\ntool \
         {tool}\ncode-sha256 {code_sha256}\nsymbol {symbol}\n"
    );
    for (op, n) in counts(ins) {
        s.push_str(&format!("count {op} {n}\n"));
    }
    Ok(s)
}

/// **A parsed listing**.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listing {
    /// The dump tool's version line.
    pub tool: String,
    /// The object's SHA-256 (hex).
    pub code_sha256: String,
    /// The entry's symbol.
    pub symbol: String,
    /// Each counted operation's count.
    pub counts: BTreeMap<String, u64>,
}

impl Listing {
    /// The count of `op` (0 when absent).
    pub fn count(&self, op: &str) -> u64 {
        self.counts.get(op).copied().unwrap_or(0)
    }
}

/// **Read a listing**: the format line, then `generated-by`, `tool`, `code-sha256`, `symbol`, then
/// `count` lines.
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
    field("generated-by")?;
    let (tool, code_sha256, symbol) = (field("tool")?, field("code-sha256")?, field("symbol")?);
    let mut counts = BTreeMap::new();
    for l in lines {
        let mut w = l.split(' ');
        match (w.next(), w.next(), w.next(), w.next()) {
            (Some("count"), Some(op), Some(n), None) => {
                let n: u64 = n.parse().map_err(|e| format!("{l:?}: {e}"))?;
                if counts.insert(op.to_string(), n).is_some() {
                    return Err(format!("{op} counted twice"));
                }
            }
            _ => return Err(format!("{l:?} is not a count line")),
        }
    }
    if !counts.contains_key("CALL") {
        return Err("no CALL count".into());
    }
    if counts.get("CALL.int").is_some_and(|&n| n > counts["CALL"]) {
        return Err("more integer-only calls than calls".into());
    }
    Ok(Listing {
        tool,
        code_sha256,
        symbol,
        counts,
    })
}

/// The `MUFU` operation an instruction row of the CUDA table compiles to, by the row's name (`None`
/// for a library function, whose software routine is not one operation).
pub fn mufu_of(name: &str) -> Option<&'static str> {
    match name {
        "ex2.approx.f32" | "__expf" => Some("MUFU.EX2"),
        "lg2.approx.f32" => Some("MUFU.LG2"),
        "rcp.approx.f32" => Some("MUFU.RCP"),
        "sqrt.approx.f32" => Some("MUFU.SQRT"),
        "rsqrt.approx.f32" => Some("MUFU.RSQ"),
        "sin.approx.f32" => Some("MUFU.SIN"),
        "cos.approx.f32" => Some("MUFU.COS"),
        "tanh.approx.f32" => Some("MUFU.TANH"),
        _ => None,
    }
}

/// **Why listing `l` is not evidence for an entry**, one line each: the entry's manifest pins
/// symbol `symbol` at digest `code_sha256`; `cited` is every function the entry's declarations cite
/// (its own `fn_ulps`, its group cites); `fast_math` says the image is built with fast math.
/// Refused: another digest or symbol; a cited instruction whose `MUFU` operation the entry never
/// runs. On a fast-math image also: a subroutine call (a library routine or slow path) unless its
/// callee is integer-only (`CALL.int`, an exact integer routine such as the 64-bit division), and,
/// when `declared`, any `MUFU` operation no citation covers (a `MUFU.RCP` in the integer-division
/// idiom is exact and needs none).
pub fn listing_errors(
    l: &Listing,
    code_sha256: &str,
    symbol: &str,
    cited: &BTreeSet<String>,
    fast_math: bool,
    declared: bool,
) -> Vec<String> {
    let mut errs = Vec::new();
    if l.code_sha256 != code_sha256 {
        errs.push(format!(
            "the listing is of object {}, the manifest pins {code_sha256}",
            l.code_sha256
        ));
    }
    if l.symbol != symbol {
        errs.push(format!(
            "the listing is of symbol {}, the manifest's is {symbol}",
            l.symbol
        ));
    }
    let covered: BTreeSet<&str> = cited.iter().filter_map(|f| mufu_of(f)).collect();
    for f in cited {
        if let Some(op) = mufu_of(f) {
            if l.count(op) == 0 {
                errs.push(format!("{f} is cited but the entry runs no {op}"));
            }
        }
    }
    if fast_math {
        let calls = l.count("CALL").saturating_sub(l.count("CALL.int"));
        if calls > 0 {
            errs.push(format!("{calls} subroutine calls on a fast-math image"));
        }
        if declared {
            for (op, &n) in &l.counts {
                if !op.starts_with("MUFU.")
                    || op == "MUFU.RCP.intdiv"
                    || covered.contains(op.as_str())
                {
                    continue;
                }
                let n = if op == "MUFU.RCP" {
                    n.saturating_sub(l.count("MUFU.RCP.intdiv"))
                } else {
                    n
                };
                if n > 0 {
                    errs.push(format!(
                        "{n} {op} on a fast-math image that no citation covers"
                    ));
                }
            }
        }
    }
    errs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-function dump: `f` has an exponent, a row-end reciprocal, an integer division and a
    /// predicated log; `g` a call.
    const DUMP: &str = "\
\t\tFunction : f
        /*0000*/                   FFMA.FTZ R15, R88, R13.reuse, -R49.reuse ;  /* 0x0 */
        /*0010*/                   MUFU.EX2 R15, R15 ;  /* 0x0 */
        /*0020*/                   FADD.FTZ R18, R18, R17 ;  /* 0x0 */
        /*0030*/               @P0 MUFU.RCP R16, R18 ;  /* 0x0 */
        /*0040*/                   I2F.RP R10, R14 ;  /* 0x0 */
        /*0050*/                   MUFU.RCP R10, R10 ;  /* 0x0 */
        /*0060*/                   VIADD R2, R10, 0xffffffe ;  /* 0x0 */
        /*0070*/               @P0 MUFU.LG2 R17, R18 ;  /* 0x0 */
\t\tFunction : g
        /*0000*/                   CALL.REL.NOINC 0xfc0 ;  /* 0x0 */
";

    fn cited(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    /// The counts, the integer-division idiom recognized (and only it), and a listing that reads
    /// back.
    #[test]
    fn a_listing_counts_the_entrys_own_function() {
        let text = listing(DUMP, "f", "ab", "V13.1.80", "f.cubin").expect("f listed");
        let l = parse(&text).expect("reads back");
        assert_eq!(
            (
                l.count("MUFU.EX2"),
                l.count("MUFU.RCP"),
                l.count("MUFU.RCP.intdiv")
            ),
            (1, 2, 1)
        );
        assert_eq!((l.count("MUFU.LG2"), l.count("CALL")), (1, 0));
        assert_eq!(
            parse(&listing(DUMP, "g", "ab", "V13.1.80", "f.cubin").expect("g"))
                .expect("g")
                .count("CALL"),
            1
        );
        assert!(listing(DUMP, "h", "ab", "V13.1.80", "f.cubin").is_err());
        // A reciprocal of a float (no I2F.RP writer) is not integer division, even with the bias
        // after it.
        let float_bias = DUMP.replace("I2F.RP R10, R14", "FADD R10, R14, R1");
        let l = parse(&listing(&float_bias, "f", "ab", "t", "o").expect("f")).expect("f");
        assert_eq!(l.count("MUFU.RCP.intdiv"), 0);
    }

    /// The fast-math entry citing exactly what it runs passes.
    #[test]
    fn cited_instructions_present_pass() {
        let l = parse(&listing(DUMP, "f", "ab", "t", "o").expect("f")).expect("f");
        let c = cited(&["ex2.approx.f32", "lg2.approx.f32", "rcp.approx.f32"]);
        assert_eq!(
            listing_errors(&l, "ab", "f", &c, true, true),
            Vec::<String>::new()
        );
    }

    /// Control: a planted listing lacking `MUFU.EX2` for an entry citing ex2 is refused.
    #[test]
    fn negctl_cited_instruction_missing_is_refused() {
        let planted = listing(DUMP, "f", "ab", "t", "o")
            .expect("f")
            .replace("count MUFU.EX2 1\n", "");
        let l = parse(&planted).expect("planted reads");
        let e = listing_errors(
            &l,
            "ab",
            "f",
            &cited(&["ex2.approx.f32", "lg2.approx.f32", "rcp.approx.f32"]),
            true,
            true,
        );
        assert_eq!(
            e,
            vec!["ex2.approx.f32 is cited but the entry runs no MUFU.EX2".to_string()]
        );
    }

    /// Control: a planted listing of another object (digest) is refused, as is another symbol.
    #[test]
    fn negctl_listing_of_another_object_is_refused() {
        let l = parse(&listing(DUMP, "f", "cd", "t", "o").expect("f")).expect("f");
        let e = listing_errors(
            &l,
            "ab",
            "f",
            &cited(&["ex2.approx.f32", "lg2.approx.f32", "rcp.approx.f32"]),
            true,
            true,
        );
        assert_eq!(e.len(), 1, "{e:?}");
        assert!(e[0].contains("the manifest pins ab"), "{e:?}");
        let e = listing_errors(&l, "cd", "g", &BTreeSet::new(), false, false);
        assert!(e[0].contains("the manifest's is g"), "{e:?}");
    }

    /// Controls: on a fast-math image a declared entry's uncited `MUFU` operation is refused (the
    /// float reciprocal counts, the integer division does not), and so is a subroutine call.
    #[test]
    fn negctl_fast_math_uncovered_operations_are_refused() {
        let l = parse(&listing(DUMP, "f", "ab", "t", "o").expect("f")).expect("f");
        let e = listing_errors(
            &l,
            "ab",
            "f",
            &cited(&["ex2.approx.f32", "lg2.approx.f32"]),
            true,
            true,
        );
        assert_eq!(
            e,
            vec!["1 MUFU.RCP on a fast-math image that no citation covers".to_string()]
        );
        // Not declared: nothing to cover yet; not fast math: library routines may use the unit.
        assert!(listing_errors(&l, "ab", "f", &BTreeSet::new(), true, false).is_empty());
        assert!(listing_errors(&l, "ab", "f", &BTreeSet::new(), false, true).is_empty());
        let g = parse(&listing(DUMP, "g", "ab", "t", "o").expect("g")).expect("g");
        let e = listing_errors(&g, "ab", "g", &BTreeSet::new(), true, false);
        assert_eq!(
            e,
            vec!["1 subroutine calls on a fast-math image".to_string()]
        );
    }

    /// One instance of libdevice's flush-to-zero `logf` as an image runs it (the SGLang GDN
    /// kernel's dump: its range reduction, the Horner chain, the `m^2` step, the exponent scale,
    /// the `ln 2` term and the `+inf` select).
    const LOGF: &str = "\
\t\tFunction : lg
        /*1930*/                   IADD3 R2, R43, -0x3f2aaaab, RZ ;  /* 0x0 */
        /*19a0*/                   FFMA.FTZ R45, R44.reuse, -R47, 0.14084610342979431152 ;  /* 0x0 */
        /*19b0*/                   FMUL R9, R9, R3 ;  /* 0x0 */
        /*19c0*/                   FFMA.FTZ R45, R44, R45, -0.12148627638816833496 ;  /* 0x0 */
        /*19d0*/                   FFMA.FTZ R45, R44, R45, 0.13980610668659210205 ;  /* 0x0 */
        /*19e0*/                   FFMA.FTZ R45, R44, R45, -0.16684235632419586182 ;  /* 0x0 */
        /*19f0*/                   FFMA.FTZ R45, R44, R45, 0.20012299716472625732 ;  /* 0x0 */
        /*1a00*/                   FFMA.FTZ R45, R44, R45, -0.24999669194221496582 ;  /* 0x0 */
        /*1a40*/                   FFMA.FTZ R45, R44, R45, 0.33333182334899902344 ;  /* 0x0 */
        /*1a70*/                   FFMA.FTZ R45, R44.reuse, R45, -0.5 ;  /* 0x0 */
        /*1ab0*/                   FFMA.FTZ R45, R44, R45, R44 ;  /* 0x0 */
        /*1ac0*/                   FFMA.FTZ R0, R0, 1.1920928955078125e-07, RZ ;  /* 0x0 */
        /*1ae0*/                   FFMA.FTZ R0, R0, 0.69314718246459960938, R45 ;  /* 0x0 */
        /*1b00*/               @P3 FFMA.FTZ R0, R43.reuse, R44, +INF  ;  /* 0x0 */
";

    fn logf_listing(dump: &str) -> Listing {
        parse(&listing(dump, "lg", "ab", "t", "o").expect("lg listed")).expect("reads back")
    }

    /// The fingerprint of one instance: every part counted once, twelve `FFMA.FTZ`, and the listing
    /// accepted as one instance; the reduction's `VIADD` encoding counts the same. A function
    /// without the polynomial lists no fingerprint.
    #[test]
    fn a_logf_instance_is_fingerprinted() {
        let l = logf_listing(LOGF);
        let got: Vec<u64> = [
            "logf.poly",
            "logf.chain",
            "logf.reduce",
            "logf.scale",
            "logf.ln2",
            "ftz.FFMA",
        ]
        .map(|k| l.count(k))
        .to_vec();
        assert_eq!(got, vec![1, 1, 1, 1, 1, 12]);
        assert_eq!(logf_instances(&l), Ok(1));
        let viadd = LOGF.replace(
            "IADD3 R2, R43, -0x3f2aaaab, RZ",
            "VIADD R2, R43, 0xc0d55555",
        );
        assert_eq!(logf_instances(&logf_listing(&viadd)), Ok(1));
        let f = parse(&listing(DUMP, "f", "ab", "t", "o").expect("f")).expect("f");
        assert!(
            f.counts
                .keys()
                .all(|k| !k.starts_with("logf.") && !k.starts_with("ftz.")),
            "{f:?}"
        );
        assert!(logf_instances(&f).is_err());
    }

    /// Controls: a chain with one coefficient changed, a missing exponent scale (the
    /// subnormal-operand build scales the operand another way), a missing range reduction, and one
    /// more flush-to-zero operation are each refused.
    #[test]
    fn negctl_another_logf_is_refused() {
        let cases = [
            (
                "-0.16684235632419586182",
                "-0.16684235632419586000",
                "0 exact Horner chains",
            ),
            (
                "FFMA.FTZ R0, R0, 1.1920928955078125e-07, RZ",
                "FMUL R0, R0, 1.1920928955078125e-07",
                "0 exponent scales",
            ),
            (
                "IADD3 R2, R43, -0x3f2aaaab, RZ",
                "IADD3 R2, R43, -0x3f2aaaac, RZ",
                "0 range reductions",
            ),
            ("FMUL R9, R9, R3", "FADD.FTZ R9, R9, R3", "1 ftz.FADD"),
        ];
        for (from, to, why) in cases {
            let e = logf_instances(&logf_listing(&LOGF.replace(from, to))).expect_err(why);
            assert!(e.iter().any(|m| m.starts_with(why)), "{why}: {e:?}");
        }
    }

    /// The 64-bit integer division nvcc calls as a subroutine: the caller's call and the callee's
    /// body (the seed `I2F.U64.RP`, `MUFU.RCP`, `+0x1ffffffe`, `F2I.U64.TRUNC`, integer refinement,
    /// `RET`), as `cuobjdump` prints them.
    const DIV64: &str = "\
\t\tFunction : k
        /*0000*/                   IMAD.MOV.U32 R4, RZ, RZ, R2 ;  /* 0x0 */
        /*0010*/                   CALL.REL.NOINC 0x0030 ;  /* 0x0 */
        /*0020*/                   EXIT ;  /* 0x0 */
        /*0030*/                   IADD3 R3, P0, RZ, -R4, RZ ;  /* 0x0 */
        /*0040*/                   ISETP.GE.AND P2, PT, R0, RZ, PT ;  /* 0x0 */
        /*0050*/                   SEL R2, R3, R4, !P2 ;  /* 0x0 */
        /*0060*/                   I2F.U64.RP R5, R2 ;  /* 0x0 */
        /*0070*/                   MUFU.RCP R5, R5 ;  /* 0x0 */
        /*0080*/                   VIADD R8, R5, 0x1ffffffe ;  /* 0x0 */
        /*0090*/                   F2I.U64.TRUNC R8, R8 ;  /* 0x0 */
        /*00a0*/                   IMAD.WIDE.U32 R10, R8, R2, RZ ;  /* 0x0 */
        /*00b0*/                   ISETP.GE.U32.AND.EX P0, PT, R11, R3, PT, P0 ;  /* 0x0 */
        /*00c0*/                   SEL R10, R10, 0xffffffff, P0 ;  /* 0x0 */
        /*00d0*/                   RET.REL.NODEC R6 0x0 ;  /* 0x0 */
";

    fn div64(dump: &str) -> Listing {
        parse(&listing(dump, "k", "ab", "t", "o").expect("k listed")).expect("reads back")
    }

    /// The 64-bit seed is integer division (`MUFU.RCP.intdiv`), and a call into the integer-only
    /// routine is accepted on a fast-math image, declared or not.
    #[test]
    fn a_call_into_the_64_bit_integer_division_is_accepted() {
        let l = div64(DIV64);
        assert_eq!((l.count("MUFU.RCP"), l.count("MUFU.RCP.intdiv")), (1, 1));
        assert_eq!((l.count("CALL"), l.count("CALL.int")), (1, 1));
        assert_eq!(
            listing_errors(&l, "ab", "k", &BTreeSet::new(), true, true),
            Vec::<String>::new()
        );
    }

    /// A conditional return followed by a float operation: the callee has no unconditional `RET`
    /// before it.
    const PRED_RET: &str = "@P0 RET.REL.NODEC R6 0x0 ;  /* 0x0 */
        /*00e0*/                   FADD R1, R1, R1 ;";

    /// Controls: a callee that runs a float operation, an operation the allow-list does not name, a
    /// branch, or no unconditional `RET` (the first `RET` predicated, a float operation after it)
    /// is not integer-only, and the call is refused on a fast-math image.
    #[test]
    fn negctl_a_call_into_a_float_body_is_refused() {
        let cases = [
            ("IMAD.WIDE.U32 R10, R8, R2, RZ", "FFMA R10, R8, R2, RZ"),
            ("IMAD.WIDE.U32 R10, R8, R2, RZ", "F2F.F64.F32 R10, R8"),
            ("IMAD.WIDE.U32 R10, R8, R2, RZ", "LDG.E R10, [R8]"),
            ("IMAD.WIDE.U32 R10, R8, R2, RZ", "BRA 0x00b0"),
            ("IMAD.WIDE.U32 R10, R8, R2, RZ", "MUFU.SQRT R10, R8"),
            ("RET.REL.NODEC R6 0x0 ;", PRED_RET),
        ];
        for (from, to) in cases {
            let l = div64(&DIV64.replace(from, to));
            assert_eq!((l.count("CALL"), l.count("CALL.int")), (1, 0), "{to}");
            let e = listing_errors(&l, "ab", "k", &BTreeSet::new(), true, false);
            assert_eq!(
                e,
                vec!["1 subroutine calls on a fast-math image".to_string()],
                "{to}"
            );
        }
    }

    /// Control: the 64-bit seed without its `+0x1ffffffe` bias is a plain `MUFU.RCP`, which a
    /// declared fast-math entry must cite, and the callee holding it is not integer-only.
    #[test]
    fn negctl_a_64_bit_seed_without_its_bias_is_a_plain_reciprocal() {
        let l = div64(&DIV64.replace("VIADD R8, R5, 0x1ffffffe", "VIADD R8, R5, 0x1fffffff"));
        assert_eq!(
            (
                l.count("MUFU.RCP"),
                l.count("MUFU.RCP.intdiv"),
                l.count("CALL.int")
            ),
            (1, 0, 0)
        );
        let e = listing_errors(&l, "ab", "k", &BTreeSet::new(), true, true);
        assert!(
            e.contains(&"1 MUFU.RCP on a fast-math image that no citation covers".to_string()),
            "{e:?}"
        );
    }

    /// Malformed listings are refused.
    #[test]
    fn malformed_listings_are_refused() {
        assert!(parse("x").is_err());
        let ok = listing(DUMP, "f", "ab", "t", "o").expect("f");
        assert!(parse(&ok.replace("count CALL 0\n", "")).is_err());
        assert!(parse(&format!("{ok}count MUFU.EX2 3\n")).is_err());
        assert!(parse(&format!("{ok}junk\n")).is_err());
        let calls = listing(DIV64, "k", "ab", "t", "o").expect("k");
        assert!(parse(&calls.replace("count CALL.int 1\n", "count CALL.int 2\n")).is_err());
    }
}
