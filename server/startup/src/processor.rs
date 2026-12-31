//! Whether the processor of this machine can run the server: the sums of the checkpoint's files are
//! compiled for AVX2 in the server that is handed out. On a processor without it the first sum
//! would end the program without a word.

/// Refuses a machine whose processors lack AVX2, for a program whose sums need it.
pub(crate) fn runs_here(needs_avx2: bool) -> Result<(), String> {
    if !needs_avx2 {
        return Ok(());
    }
    let at = "/proc/cpuinfo";
    let text = std::fs::read_to_string(at).map_err(|e| format!("{at}: {e}"))?;
    has_avx2(&text)
}

/// What `/proc/cpuinfo` says in `text`: each processor's line of flags names AVX2.
fn has_avx2(text: &str) -> Result<(), String> {
    let mut flags = text
        .lines()
        .filter(|l| l.starts_with("flags"))
        .map(|l| l.split_whitespace().any(|w| w == "avx2"))
        .peekable();
    if flags.peek().is_some() && flags.all(|has| has) {
        return Ok(());
    }
    Err("this server was built for processors with AVX2, and this machine's do not have it: build the server for this machine (`cargo build --release -p coral-cli`)".to_string())
}

#[cfg(test)]
mod tests {
    use super::{has_avx2, runs_here};

    /// A processor without AVX2, one of two without it, a word that only begins like it, and a list
    /// without flags are refused by name; a program that needs none asks nothing.
    #[test]
    fn a_processor_without_avx2_is_refused_by_name() {
        let with = "processor\t: 0\nflags\t\t: fpu sse2 avx avx2 bmi2\n";
        let without = "processor\t: 1\nflags\t\t: fpu sse2 avx avx2x\n";
        assert_eq!(has_avx2(with), Ok(()));
        assert_eq!(has_avx2(&with.repeat(2)), Ok(()));
        for wrong in [
            without.to_string(),
            format!("{with}{without}"),
            String::new(),
        ] {
            let why = has_avx2(&wrong).expect_err("no AVX2");
            assert!(why.contains("AVX2"), "{why}");
        }
        assert_eq!(runs_here(false), Ok(()));
    }
}
