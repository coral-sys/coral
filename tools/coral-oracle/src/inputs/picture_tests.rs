use crate::inputs::shown::{all_shown, Made};
use crate::inputs::copies::lookup_or_auxiliary;
use crate::inputs::{plain, PortNumbers};
use crate::judge::stored::Elem;

/// The sizes of Gemma 3's vision tower, with fewer patches where the work goes by their number.
#[test]
fn each_mistake_of_a_pictures_operators_is_refused() {
    let unit = |id, words, ports| Made {
        id,
        words,
        ports,
        out: Elem::Bf16,
        largest: None,
    };
    all_shown(
        &unit(
            "coral/affine",
            vec![3 * 56 * 56, 2, 255, 255, 0],
            vec![(Elem::U8, None)],
        ),
        &[],
    );
    all_shown(
        &unit(
            "coral/gelu-tanh",
            vec![4 * 4304, 0],
            vec![(Elem::Bf16, None)],
        ),
        &[],
    );
    all_shown(
        &unit(
            "coral/mean-rows",
            vec![4, 16, 1152, 0],
            vec![(Elem::Bf16, None)],
        ),
        &[],
    );
    let row = |port| {
        Some(
            plain(9, port, 1152)
                .into_iter()
                .map(|x| x + 1.5)
                .collect::<Vec<f64>>(),
        )
    };
    let ports = vec![
        (Elem::Bf16, None),
        (Elem::Bf16, row(1)),
        (Elem::Bf16, row(2)),
    ];
    all_shown(
        &unit("coral/layer-norm", vec![8, 1152, 1, 1_000_000, 0], ports),
        &[],
    );
    // The text's first operator, over a table of few rows and a picture of 16 places.
    let ports = vec![
        (Elem::I32, None),
        (Elem::Bf16, Some(plain(9, 1, 64 * 5376))),
        (Elem::Bf16, None),
    ];
    all_shown(
        &unit(
            "coral/lookup-or-auxiliary",
            vec![64, 5376, 147, 2, 16, 0],
            ports,
        ),
        &[],
    );
    // The patches of 4 x 4 squares brought together.
    all_shown(
        &unit(
            "coral/swap-axes",
            vec![4, 4, 4, 4 * 72],
            vec![(Elem::Bf16, None)],
        ),
        &[],
    );
}

/// **The rows that read an auxiliary value have every pattern of 16 bits between them**, but the
/// 126 of a signalling NaN, which a number's way through the tables makes quiet.
#[test]
fn the_brought_rows_that_are_read_have_every_pattern() {
    let (rows, width) = (64, 5376);
    let words = [rows as u64, width as u64, 147, 2, 16, 0];
    let port = (Elem::Bf16, None);
    let unit = Made {
        id: "",
        words: vec![],
        ports: vec![port],
        out: Elem::Bf16,
        largest: None,
    };
    let mut had = vec![false; 1 << 16];
    for row in &lookup_or_auxiliary(&words, &unit).expect("rows")[0].cases {
        let [PortNumbers::Of(word), _, PortNumbers::Of(own)] = &row.items[0][..] else {
            continue;
        };
        let place = word[0] as usize - rows;
        for bytes in Elem::Bf16
            .stored(&own[place * width..(place + 1) * width])
            .chunks_exact(2)
        {
            had[usize::from(u16::from_le_bytes([bytes[0], bytes[1]]))] = true;
        }
    }
    let missed: Vec<usize> = (0..1 << 16).filter(|code| !had[*code]).collect();
    let signals = |code: &usize| code & 0x7f80 == 0x7f80 && code & 0x40 == 0 && code & 0x3f != 0;
    assert!(
        missed.len() == 126 && missed.iter().all(signals),
        "{} patterns are in no row",
        missed.len()
    );
}

/// **Where a request never brings a value, by the contract itself, no row holds one**: those of the
/// table alone are made, each with its mistakes, and nothing stays open for a row that fits
/// nowhere.
#[test]
fn without_a_value_there_are_the_tables_rows_alone() {
    struct Without(Made);
    impl crate::inputs::Unit for Without {
        fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
            self.0.weight(port, from, count)
        }
        fn largest(&self, port: usize) -> Option<u64> {
            self.0.largest(port)
        }
        fn items(&self) -> usize {
            self.0.items()
        }
        fn members(&self, port: usize, item: usize) -> usize {
            self.0.members(port, item)
        }
        fn request(&self, item: usize) -> usize {
            self.0.request(item)
        }
        fn absent(&self, port: usize) -> bool {
            port == 2
        }
    }
    let unit = || Made {
        id: "",
        words: vec![],
        ports: vec![(Elem::Bf16, None); 3],
        out: Elem::Bf16,
        largest: None,
    };
    let names = |unit: &dyn crate::inputs::Unit| -> Vec<String> {
        let sets = lookup_or_auxiliary(&[64, 5376, 147, 2, 16, 0], unit).expect("rows");
        sets[0].cases.iter().map(|r| r.name.clone()).collect()
    };
    assert_eq!(
        names(&Without(unit())),
        ["last-word", "a-word", "first-word"]
    );
    assert_eq!(names(&unit()).len(), 3 + 13 + 3);
}

/// The tower's attention with fewer places and heads, and one whose heads share keys.
#[test]
fn each_mistake_of_a_step_whose_places_see_each_other_is_refused() {
    let unit = |words| Made {
        id: "coral/attention",
        words,
        ports: vec![(Elem::Bf16, None); 3],
        out: Elem::Bf16,
        largest: None,
    };
    // One picture a step has no other item's key.
    let one = &["next-rows-key-seen"];
    all_shown(&unit(vec![1024, 4, 4, 72, 0, 0, 0, 0]), one);
    all_shown(&unit(vec![256, 4, 2, 32, 0, 0, 0, 0]), one);
}
