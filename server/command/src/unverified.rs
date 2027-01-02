//! What makes `coral serve` refuse. Both the refusal and the lines that a build prints before it
//! serves come from here. It covers the target's stand-ins, the open premises and the cfgs of a
//! test build, not everything that is unproved: plain Rust, such as this crate and the HTTP
//! frontend, is not in it, and `docs/guarantee/README.md` says what is trusted and tested. There is
//! no second list: a line goes away when the target drops the stand-in or the premise is closed.

/// The flag that starts a server for tests: one with stand-ins or open premises, or built with a
/// call recorder or a fake device. Nothing that such a server serves is verified. Only a build with
/// the feature `unverified-test-build` has the flag. To any other build, a served one included, it
/// is an unknown option, and no message mentions it.
pub const FLAG: Option<&str> = TAKEN;
#[cfg(feature = "unverified-test-build")]
const TAKEN: Option<&str> = Some("--unverified-test-build");
#[cfg(not(feature = "unverified-test-build"))]
const TAKEN: Option<&str> = None;

/// The end of a refusal, which says that the flag `does` what was refused. Empty in a build without
/// the flag.
pub fn flag_suffix_hint(does: &str) -> String {
    flag_hint(FLAG, does)
}

/// [`flag_suffix_hint`] for the flag `flag`.
pub(crate) fn flag_hint(flag: Option<&str>, does: &str) -> String {
    flag.map_or(String::new(), |flag| format!("; {flag} {does}"))
}

/// An open premise: something that still has to be proved or checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenPremise<'a> {
    /// The premise's name.
    pub name: &'a str,
    /// The id of the decode rule that it is about. `None`: it is about every deployment.
    pub rule: Option<&'a str>,
}

/// The kind of outside plugin a target brings into a deployment. Outside codecs (`policy.codecs`)
/// are not covered by this check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PluginKind {
    /// An operator plugin (`OpSpec`) from outside this repository.
    Operator,
    /// A rewrite law plugin (`LawSpec`) from outside this repository.
    Law,
}

impl PluginKind {
    /// How this plugin kind is named in startup refusals and notices.
    pub const fn label(self) -> &'static str {
        match self {
            PluginKind::Operator => "operator",
            PluginKind::Law => "law",
        }
    }
}

/// Outside plugin stamp metadata declared by the builder via `CORAL_VERUS_STAMPS` when
/// `coral-server-command` is built. This build checks the manifest format only; it does not run
/// Verus or verify the plugin's sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PluginStamp<'a> {
    /// Whether the stamped plugin is an operator or a law.
    pub kind: PluginKind,
    /// The plugin's registered id (`Named::id_exec`), which must not begin with `coral/`.
    pub id: &'a str,
    /// The crate that defines the plugin.
    pub crate_name: &'a str,
    /// Lowercase hex SHA-256 of the plugin sources, as declared by the builder (64 hex digits).
    pub source_sha256: &'a str,
    /// The Verus version declared by the builder.
    pub verus_version: &'a str,
}

impl PluginStamp<'_> {
    /// Whether every field of this stamp is well-formed (non-empty, non-`coral/` id, valid 64-char
    /// lowercase hex SHA-256).
    pub fn is_well_formed(&self) -> bool {
        !self.id.is_empty()
            && !self.id.starts_with(OURS)
            && !self.crate_name.is_empty()
            && is_hex_sha256(self.source_sha256)
            && !self.verus_version.is_empty()
    }
}

/// An outside operator or law plugin declared by a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutsidePlugin<'a> {
    /// Whether the plugin is an operator or a law.
    pub kind: PluginKind,
    /// The plugin's registered id (`Named::id_exec`).
    pub id: &'a str,
    /// The crate that defines the plugin.
    pub crate_name: &'a str,
}

/// Whether `s` is 64 lowercase ASCII hex digits (one SHA-256 digest).
fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// The premises of what is proved of a running session (`release_claim`), and what else marks a
/// build as unverified.
#[derive(Clone, Copy)]
pub struct Premises<'a> {
    /// The open premises.
    pub open: &'a [OpenPremise<'a>],
    /// How many premises are trusted: assumed, not to be proved.
    pub trusted: usize,
    /// The registered ids of the decode rules that a premise may name: those of `std/decode`. They
    /// are read from its sources when this crate is built, so no target can add to them.
    pub rules: &'a [&'a str],
    /// The registered ids of this repository's operators (`OpSpec`), read from `std/ops` and
    /// `std/decode` when this crate is built. Only unknown `coral/` operator ids are refused at
    /// startup; reuse of an exact built-in id (for example `coral/matmul`) is not detected.
    pub ops: &'a [&'a str],
    /// The registered ids of this repository's rewrite laws (`LawSpec`), read from `std/rewrites`
    /// when this crate is built. Only unknown `coral/` law or partition ids are refused at
    /// startup; reuse of an exact built-in id is not detected.
    pub laws: &'a [&'a str],
    /// The cfgs that make this build a test build: each selects code that no proof covers, such as
    /// a recorder or a fake around the devices. If there is one, nothing served is verified.
    pub test_build: &'a [&'a str],
    /// The flag that starts a server for tests, if the build takes one.
    pub flag: Option<&'a str>,
    /// Builder-declared stamps for outside operator and law plugins, read from
    /// `CORAL_VERUS_STAMPS` when this crate is built (format-checked only; not verified by this
    /// build).
    pub plugin_stamps: &'a [PluginStamp<'a>],
}

/// This build's premises, read by the build script: the files of `core/spec/premises` with status
/// `Unresolved`, and the number with status `Trusted`.
pub const PREMISES: Premises<'static> = WRITTEN.1;

/// What the build script wrote: the crate's folder at the time, and what it read. A build that
/// starts from a copied target directory can keep the output of the script from the other tree, and
/// with it that tree's premises; the assertion below then stops the compilation.
///
/// Two cases are not seen, because cargo goes only by file times: another commit in the same folder
/// whose premises are older than the target directory, and a copy that is newer than every source,
/// from which nothing is compiled at all. Whoever reuses a target directory has to give changed
/// sources new times.
const WRITTEN: (&str, Premises<'static>) = include!(concat!(env!("OUT_DIR"), "/ledger.rs"));
const _: () = assert!(
    same(WRITTEN.0.as_bytes(), env!("CARGO_MANIFEST_DIR").as_bytes()),
    "the premises were read in another tree, whose target directory this build started from: run `cargo clean -p coral-server-command`"
);

/// Whether `a` and `b` are equal, usable in a constant.
const fn same(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i == a.len() && i == b.len()
}

/// The cfgs of a test build that this crate itself is compiled with.
#[cfg(coral_record_calls)]
const RECORDS_CALLS: &[&str] = &["coral_record_calls"];
#[cfg(not(coral_record_calls))]
const RECORDS_CALLS: &[&str] = &[];
#[cfg(coral_fake_driver)]
pub(crate) const FAKES_DEVICES: &[&str] = &["coral_fake_driver"];
#[cfg(not(coral_fake_driver))]
const FAKES_DEVICES: &[&str] = &[];
#[cfg(feature = "unverified-test-build")]
const TAKES_FLAG: &[&str] = &["feature=\"unverified-test-build\""];
#[cfg(not(feature = "unverified-test-build"))]
const TAKES_FLAG: &[&str] = &[];

/// **What makes this build a test build.** It is seen in two ways, and either is enough. The build
/// script (`build/flags.rs`) counts every feature of this crate and every cfg that cargo gives it,
/// from `RUSTFLAGS` or from cargo's configuration, that is not rustc's own. And the constants above
/// say which of the known ones this crate was really compiled with, whoever set them, even a
/// wrapper around `rustc`.
///
/// Not seen: a cfg that a wrapper or a build script gives only to other crates, and an unknown one
/// that only a wrapper gives. The served build refuses every cfg and feature in each crate of ours
/// (`tools/served_rustc.sh`).
pub(crate) fn test_build() -> Vec<&'static str> {
    let mut all = PREMISES.test_build.to_vec();
    all.extend(
        [RECORDS_CALLS, FAKES_DEVICES, TAKES_FLAG]
            .concat()
            .into_iter()
            .filter(|name| !PREMISES.test_build.contains(name)),
    );
    all
}

/// **What makes this build a test build** apart from the feature that gives it the flag.
pub(crate) fn without_flag() -> Vec<&'static str> {
    test_build()
        .into_iter()
        .filter(|name| !TAKES_FLAG.contains(name))
        .collect()
}

/// What the ids of this repository's decode rules begin with.
const OURS: &str = "coral/";

/// What is open in one target's build.
#[derive(Clone, Copy)]
pub struct Open<'a> {
    /// The target's stand-ins, one line each: code that runs in place of the verified piece.
    pub stand_ins: &'a [&'a str],
    /// The build's premises.
    pub premises: Premises<'a>,
    /// The ids of the decode rules that the target serves.
    pub rules: &'a [&'a str],
    /// Outside operator and law plugins that the target brings into its plans. Outside codecs
    /// (`policy.codecs`) are not covered by this check.
    pub outside_plugins: &'a [OutsidePlugin<'a>],
}

impl Open<'_> {
    /// **Whether `premise` holds this target back from being served.** A premise about one rule
    /// holds back the targets that name that rule; any other premise holds back every target. A
    /// target that names no rule is held back by every premise.
    fn holds(&self, premise: &OpenPremise<'_>) -> bool {
        self.rules.is_empty() || premise.rule.is_none_or(|rule| self.rules.contains(&rule))
    }

    /// The target's rules that the ledger does not know: rules from outside this repository, and
    /// those of [`Open::misnamed`].
    fn unknown(&self) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|r| !self.premises.rules.contains(r))
            .copied()
            .collect()
    }

    /// The unknown rules whose id begins with [`OURS`]: a slip, or a rule of ours that the build
    /// script did not see. They are never served, so neither can pass for a rule from outside.
    fn misnamed(&self) -> Vec<&str> {
        self.unknown()
            .into_iter()
            .filter(|rule| rule.starts_with(OURS))
            .collect()
    }

    /// Outside plugins whose id is empty or begins with [`OURS`], or whose crate name is empty.
    /// They are never served, even for tests, so an outside plugin cannot masquerade as an in-repo
    /// plugin.
    fn misnamed_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        self.outside_plugins
            .iter()
            .copied()
            .filter(|p| p.id.is_empty() || p.id.starts_with(OURS) || p.crate_name.is_empty())
            .collect()
    }

    /// The matching well-formed build-time Verus stamp for `plugin`, if this build has one.
    fn stamp_for(&self, plugin: OutsidePlugin<'_>) -> Option<PluginStamp<'_>> {
        self.premises.plugin_stamps.iter().copied().find(|s| {
            s.is_well_formed()
                && s.kind == plugin.kind
                && s.id == plugin.id
                && s.crate_name == plugin.crate_name
        })
    }

    /// Validly named outside plugins that lack a matching build-time Verus stamp.
    fn unverified_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        self.outside_plugins
            .iter()
            .copied()
            .filter(|p| {
                !p.id.is_empty()
                    && !p.id.starts_with(OURS)
                    && !p.crate_name.is_empty()
                    && self.stamp_for(*p).is_none()
            })
            .collect()
    }

    /// Whether the target's rules or outside plugin declarations keep it from being served at all,
    /// even for tests: it names no rule, a rule with our prefix that does not exist, or an outside
    /// plugin with an invalid or reserved id.
    pub(crate) fn never(&self) -> bool {
        self.rules.is_empty() || !self.misnamed().is_empty() || !self.misnamed_plugins().is_empty()
    }

    /// What the refusal says about the target's rules and misnamed outside plugins, if they keep
    /// it from being served.
    fn why_held(&self) -> String {
        let mut out = String::new();
        let misnamed = self.misnamed();
        if self.rules.is_empty() {
            out.push_str(
                "; the target names no decode rule, and a target without one is not served",
            );
        } else if !misnamed.is_empty() {
            out.push_str(&format!(
                "; no decode rule of this repository has the id {}",
                misnamed.join(", ")
            ));
        }
        for plugin in self.misnamed_plugins() {
            out.push_str(&format!(
                "; outside {} {} ({}) has an invalid or reserved id",
                plugin.kind.label(),
                plugin.id,
                plugin.crate_name
            ));
        }
        out
    }

    /// Whether nothing is open that holds the target back, so that the build serves it without the
    /// flag. A target that is never served (`never`) is held back even when no premise is open,
    /// since nobody could say what it serves. An outside operator or law plugin without a matching
    /// build-time Verus stamp also holds the target back.
    pub fn is_empty(&self) -> bool {
        !self.never()
            && self.stand_ins.is_empty()
            && self.premises.test_build.is_empty()
            && !self.premises.open.iter().any(|premise| self.holds(premise))
            && self.unverified_plugins().is_empty()
    }

    /// The line for an open premise. If it does not hold the target back, the line says so.
    fn line(&self, premise: &OpenPremise<'_>) -> String {
        match premise.rule {
            Some(rule) if !self.holds(premise) => {
                format!(
                    "open proof, of {rule} alone, not served here: {}",
                    premise.name
                )
            }
            _ => format!("open proof: {}", premise.name),
        }
    }

    /// The startup notice for a stamped outside plugin: never silent, even when stamped.
    fn stamped_plugin_line(plugin: OutsidePlugin<'_>, stamp: PluginStamp<'_>) -> String {
        format!(
            "outside {} {} ({}): not of this repository; Verus stamp {} (sha256 {}) declared by the builder; not checked by this build",
            plugin.kind.label(),
            plugin.id,
            plugin.crate_name,
            stamp.verus_version,
            stamp.source_sha256,
        )
    }

    /// Why the build does not serve: the number of stand-ins, the number of open premises that hold
    /// the target back, any unverified outside plugins, and the cfgs of a test build. Then each
    /// stand-in and unverified outside plugin in its own words, so that an operator reads the
    /// reason and not only a number.
    pub fn refusal(&self) -> String {
        let held = self
            .premises
            .open
            .iter()
            .filter(|premise| self.holds(premise))
            .count();
        let unverified = self.unverified_plugins();
        let counts = [
            format!("{} stand-ins", self.stand_ins.len()),
            format!("{held} open proof items"),
        ];
        let plugin_count = (!unverified.is_empty())
            .then(|| format!("{} unverified outside plugins", unverified.len()));
        let cfgs = self
            .premises
            .test_build
            .iter()
            .map(|c| format!("built for tests with --cfg {c}"));
        let open: Vec<String> = counts.into_iter().chain(plugin_count).chain(cfgs).collect();
        // The flag does not help a target that is never served.
        let flag = self.premises.flag.filter(|_| !self.never());
        let flag = flag_hint(flag, "serves with it for tests and lists them");
        let stand_ins: String = self
            .stand_ins
            .iter()
            .map(|r| format!("; stand-in: {r}"))
            .collect();
        let unverified_lines: String = unverified
            .iter()
            .map(|p| {
                format!(
                    "; unverified outside {} {} ({}): no Verus build stamp",
                    p.kind.label(),
                    p.id,
                    p.crate_name
                )
            })
            .collect();
        format!(
            "this build is not verified ({}){stand_ins}{unverified_lines}{}{flag}",
            open.join(", "),
            self.why_held()
        )
    }

    /// The banner, printed before anything else.
    ///
    /// If something open holds the target back, or it is started `for_tests`: that nothing served
    /// is verified, then a line for each cfg of a test build, each stand-in, each outside plugin
    /// (unverified or stamped), and each open premise.
    ///
    /// Otherwise: one line that says where the limits of the claim are written and how many
    /// premises are trusted, since such a build still rests on assumptions. Then a line for each
    /// rule from outside this repository, a line for each stamped outside operator or law plugin
    /// (which never starts silently), and the open premises about rules that the target does not
    /// serve.
    pub fn banner(&self, for_tests: bool) -> Vec<String> {
        if self.is_empty() && !for_tests {
            let trusted = self.premises.trusted;
            let limits = format!(
                "what is proved, trusted and tested: coral/docs/guarantee/README.md; {trusted} trusted premises"
            );
            let outside = |rule| {
                format!("decode rule {rule}: not of this repository. What it promises a client is its own word, and no premise speaks of it")
            };
            let plugins = self.outside_plugins.iter().filter_map(|&p| {
                self.stamp_for(p)
                    .map(|stamp| Self::stamped_plugin_line(p, stamp))
            });
            return std::iter::once(limits)
                .chain(self.unknown().into_iter().map(outside))
                .chain(plugins)
                .chain(self.premises.open.iter().map(|r| self.line(r)))
                .collect();
        }
        let plugin_lines = self
            .outside_plugins
            .iter()
            .map(|&p| match self.stamp_for(p) {
                Some(stamp) => Self::stamped_plugin_line(p, stamp),
                None => format!(
                    "unverified outside {} {} ({}): no Verus build stamp",
                    p.kind.label(),
                    p.id,
                    p.crate_name
                ),
            });
        std::iter::once("UNVERIFIED TEST BUILD: nothing served is verified".to_string())
            .chain(
                self.premises
                    .test_build
                    .iter()
                    .map(|c| format!("a test build: --cfg {c}")),
            )
            .chain(self.stand_ins.iter().map(|r| format!("stand-in: {r}")))
            .chain(plugin_lines)
            .chain(self.premises.open.iter().map(|r| self.line(r)))
            .collect()
    }
}

/// Why a session's operator and law plugin ids `held` (from `policy.ops`, `policy.laws`, and
/// `policy.parts`) may not be served for a target that declares `declared`, given this
/// repository's built-in `known_ops` and `known_laws`.
///
/// Built-in ids in `known_ops`/`known_laws` are permitted without declaration. Only unknown
/// `coral/` ids (and empty ids) are refused unconditionally; reuse of an exact built-in id (for
/// example `coral/matmul`) is not detected. Any other id must appear in `declared`. Outside codecs
/// (`policy.codecs`) are not covered by this check.
pub fn check_outside_plugins(
    held: &[(PluginKind, &str)],
    declared: &[OutsidePlugin<'_>],
    known_ops: &[&str],
    known_laws: &[&str],
) -> Option<String> {
    let mut unknown_ours: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for &(kind, id) in held {
        let known = match kind {
            PluginKind::Operator => known_ops.contains(&id),
            PluginKind::Law => known_laws.contains(&id),
        };
        if known {
            continue;
        }
        if id.is_empty() || id.starts_with(OURS) {
            let entry = format!("{} {id}", kind.label());
            if !unknown_ours.contains(&entry) {
                unknown_ours.push(entry);
            }
        } else if !declared.iter().any(|p| p.kind == kind && p.id == id) {
            let entry = format!("{} {id}", kind.label());
            if !missing.contains(&entry) {
                missing.push(entry);
            }
        }
    }
    match (unknown_ours.is_empty(), missing.is_empty()) {
        (true, true) => None,
        (false, true) => Some(format!(
            "the opened session uses unknown coral/ plugin(s) not of this repository: {}",
            unknown_ours.join(", ")
        )),
        (true, false) => Some(format!(
            "the opened session uses undeclared outside plugin(s): {}",
            missing.join(", ")
        )),
        (false, false) => Some(format!(
            "the opened session uses unknown coral/ plugin(s) not of this repository: {}; and undeclared outside plugin(s): {}",
            unknown_ours.join(", "),
            missing.join(", ")
        )),
    }
}
