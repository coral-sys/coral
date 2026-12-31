//! A list of calls is read whole or refused, and a call's build is what its first kernel takes from
//! a plan.
use super::*;
use crate::code_object;

const LIST: &str = "# why\n\n\
    call ar_w2_h64_r3 2 64 1 3 one\n\
    call ar_w2_h64_r9 2 64 4 9 sum mark\n\
    call ar_w4_h64_r9 4 64 1 9 sum4 mark\n\
    given params.into[0]\ngiven params.rank\n";

#[test]
fn a_list_of_calls_reads_and_each_fault_in_it_is_named() {
    let CallList { calls, given } = listed(LIST).unwrap();
    assert_eq!(
        calls.iter().map(|c| (c.ranks, c.rows)).collect::<Vec<_>>(),
        [(2, (1, 3)), (2, (4, 9)), (4, (1, 9))]
    );
    assert_eq!(
        calls.iter().map(ListedCall::list).collect::<Vec<_>>(),
        ["ar_w2_h64", "ar_w2_h64", "ar_w4_h64"]
    );
    assert_eq!(
        (&calls[1].launches[..], &given[..]),
        (
            &["sum".into(), "mark".into()][..],
            &["params.into[0]".into(), "params.rank".into()][..]
        )
    );
    let kernels =
        "a call runs one kernel a rank, or that and another one behind the last call of a step";
    for (old, new, why) in [
        (
            "64 4 9",
            "64 5 9",
            "line 4: no call takes 4 to 4 rows on 2 ranks",
        ),
        (
            "64 4 9",
            "64 3 9",
            "line 4: ar_w2_h64_r9: the call before it takes 3 rows too",
        ),
        (
            "4 64 1 9",
            "4 64 2 9",
            "line 5: no call takes 1 to 1 rows on 4 ranks",
        ),
        (
            "r3 2 64 1 3",
            "r3 2 64 4 3",
            "line 3: it takes no row count: 4 to 3",
        ),
        (
            "ar_w4_h64_r9 4",
            "ar_w4_h64_r9 2",
            "line 5: its name does not end with `_w2_h64_r9`",
        ),
        ("1 3 one", "1 3", &format!("line 3: {kernels}")),
        ("4 9 sum mark", "4 9 sum sum", &format!("line 4: {kernels}")),
        (
            "4 9 sum mark",
            "4 9 sum mark one",
            &format!("line 4: {kernels}"),
        ),
        ("1 3 one", "1 x one", "line 3: `x` is no number from 1 on"),
        ("1 3 one", "0 3 one", "line 3: `0` is no number from 1 on"),
        (
            "call ar_w2_h64_r3 2 64 1 3 one",
            "ar_w2_h64_r3 2 64 1 3 one",
            "line 3: `ar_w2_h64_r3 2 64 1 3 one` is neither a call",
        ),
        (
            "call ar_w2_h64_r3 2 64 1 3 one",
            "call ar_w2_h64_r3",
            "line 3: a call has a name",
        ),
        (
            "given params.rank",
            "given params.into[0]",
            "line 7: `given params.into[0]` is neither",
        ),
        (
            "4 9 sum mark\n",
            "4 9 sum mark\ncall ar_w4_h64_r3 4 64 1 3 one\ncall ar_w2_h64_r12 2 64 10 12 one\n",
            "line 6: ar_w2_h64_r12: the calls of its list do not stand together",
        ),
        (LIST, "# nothing\n", "it lists no call"),
    ] {
        assert_eq!(LIST.matches(old).count(), 1, "{old}");
        let said = listed(&LIST.replacen(old, new, 1)).unwrap_err();
        assert!(said.starts_with(why), "{new:?}: {said}, not {why}");
    }
}

const MANIFEST: &str = "coral-code-object 1\nentry sum\nsymbol s\ntarget cuda:sm_90a:32\n\
    code-sha256 98b5e0c27f698efe89414e729fa4eb2ad72c78686db850a76e31854382b6f2db\nblock 128\nshared 0\n\
    param params b24 1\nabi 0 24\n";
const FIELDS: &str =
    "field params 0 ptr out 16 range32\nfield params 8 ptr into[0] 16 range32\nfield params 16 i32 rank\n\
    pad params 20 4\n";
const MARK: &str = "coral-code-object 1\nentry mark\nsymbol m\ntarget cuda:sm_90a:32\n\
    code-sha256 98b5e0c27f698efe89414e729fa4eb2ad72c78686db850a76e31854382b6f2db\nblock 1024\nshared 0\n\
    param size i64 1\nabi 0 8\n";

/// What the backend gives is no parameter, so no contract can say it; and nothing that the second
/// kernel takes is one.
#[test]
fn a_calls_build_is_what_its_first_kernel_takes_from_a_plan_and_each_misfit_is_refused() {
    let list = listed(LIST).unwrap();
    let (call, given) = (
        &list.calls[1],
        &list
            .given
            .iter()
            .map(|g| g.replace("[0]", ".0"))
            .collect::<Vec<_>>(),
    );
    let of = |m: &str, f: &str| code_object(m.as_bytes(), f).unwrap();
    let code = [of(MANIFEST, FIELDS), of(MARK, "")];
    let e = built(call, given, &code).unwrap();
    assert_eq!(
        e.params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        ["params.out"]
    );
    assert_eq!(e.structs[0].gaps, [(8, 8), (16, 4), (20, 4)]);
    let consts = [("ROWS_LO", 3), ("ROWS_HI", 9), ("WORLD", 2), ("HIDDEN", 64)];
    assert_eq!(e.consts, consts.map(|(n, v)| (n.to_string(), v)));
    assert_eq!((e.call, e.block), (FUSED, [1, 1, 1]));

    assert_eq!(
        built(call, given, &code[..1]).unwrap_err(),
        "ar_w2_h64_r9: no manifest is of mark"
    );
    let more = [
        of(&MANIFEST.replace("abi 0", "const LANES 2\nabi 0"), FIELDS),
        code[1].clone(),
    ];
    let why = "ar_w2_h64_r9: sum was built with LANES = 2, which the call does not say";
    assert_eq!(built(call, given, &more).unwrap_err(), why);
    let gone = built(call, &["params.turn".into()], &code).unwrap_err();
    assert_eq!(
        gone,
        "ar_w2_h64_r9: sum takes no `params.turn` that could be given"
    );
    let flat = [
        BuildEntry {
            entry: "sum".into(),
            ..code[1].clone()
        },
        code[1].clone(),
    ];
    assert_eq!(
        built(call, &["size".into()], &flat).unwrap_err(),
        "ar_w2_h64_r9: `size` is no field of a struct"
    );
}
