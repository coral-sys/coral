//! What is refused of a build, each by its own reason and beside the honest text one step away.
use super::*;
use coral_plan_schema::kernel::NO_BUILD;

/// A build of a list for more than `lo` and up to `hi` rows.
const fn list_of(consts: &'static [(&'static str, usize)]) -> BuildTable {
    BuildTable {
        consts,
        tune: &[("SPACE", 64)],
        texts: &[("act", "silu"), ("eps", "1e-06")],
        picks: &["LO", "HI"],
    }
}

const SMALL: BuildTable = list_of(&[("K", 8), ("LO", 0), ("HI", 4)]);
const LARGE: BuildTable = list_of(&[("K", 8), ("LO", 4), ("HI", 16)]);
const ONE: BuildTable = BuildTable {
    picks: &["HI"],
    ..SMALL
};

fn said() -> Vec<StatedWord> {
    vec![
        StatedWord::Number("K", 8),
        StatedWord::Text("act", "silu"),
        StatedWord::Text("eps", "1e-06"),
    ]
}

#[test]
fn a_list_gives_the_first_build_that_takes_the_rows() {
    let list = [SMALL, LARGE];
    let picked: Vec<_> = [1, 4, 5, 16].map(|rows| pick(&list, rows)).to_vec();
    assert_eq!(picked, [Ok(0), Ok(0), Ok(1), Ok(1)]);
    for rows in [0, 17] {
        assert_eq!(pick(&list, rows), Err(NO_BUILD));
    }
    assert_eq!(pick(&[ONE], 4), Ok(0));
    assert_eq!(pick(&[ONE], 3), Err(NO_BUILD));
}

#[test]
fn a_list_out_of_order_is_refused_whatever_the_rows() {
    let why = "the list is out of order: its builds stand in rising order of the most rows";
    for rows in [1, 16] {
        assert_eq!(pick(&[LARGE, SMALL], rows), Err(why));
        assert_eq!(pick(&[SMALL, SMALL], rows), Err(why));
    }
    let empty = list_of(&[("LO", 4), ("HI", 4)]);
    assert_eq!(pick(&[empty], 4), Err("a build of the list takes no size"));
    let silent = BuildTable {
        picks: &[],
        ..SMALL
    };
    assert_eq!(
        pick(&[silent], 4),
        Err("the table does not say which rows a build of the list takes")
    );
}

#[test]
fn lists_of_one_row_go_together_build_by_build() {
    assert_eq!(together(&[SMALL, LARGE], &[SMALL, LARGE]), Ok(()));
    assert_eq!(
        together(&[SMALL, LARGE], &[SMALL]),
        Err("the lists of a row go together, and one has more builds than the other")
    );
    assert_eq!(
        together(&[SMALL], &[LARGE]),
        Err("the lists of a row go together, and two builds at one place take other rows")
    );
}

#[test]
fn a_contract_says_the_numbers_and_words_of_its_build() {
    let none: Vec<&'static str> = vec![];
    assert_eq!(check_stated(&SMALL, &said(), &none, true), Ok(()));
    let with = |at: usize, one: StatedWord| {
        let mut all = said();
        all[at] = one;
        check_stated(&SMALL, &all, &none, true)
    };
    assert_eq!(
        with(0, StatedWord::Number("K", 9)),
        Err("the build was compiled with another number than the contract says")
    );
    assert_eq!(
        with(0, StatedWord::Number("N", 8)),
        Err("the build has no whole number of this name")
    );
    for wrong in [
        StatedWord::Text("act", "gelu"),
        StatedWord::Text("silu", "act"),
        StatedWord::Text("act", "1e-06"),
    ] {
        assert_eq!(
            with(1, wrong),
            Err("the build was not compiled with the word that the contract says")
        );
    }
}

#[test]
fn no_constant_of_a_build_goes_without_a_word() {
    let none: Vec<&'static str> = vec![];
    let without = |at: usize| {
        let mut all = said();
        all.remove(at);
        all
    };
    let number = Err("the contract says nothing of a number that its build was compiled with");
    assert_eq!(check_stated(&SMALL, &without(0), &none, true), number);
    // A number that the contract takes from the build has its word by that.
    assert_eq!(check_stated(&SMALL, &without(0), &vec!["K"], true), Ok(()));
    assert_eq!(
        check_stated(&SMALL, &without(0), &vec!["SPACE"], true),
        number
    );
    // Its rows are the list's word; a build that no list picked owes them.
    assert_eq!(check_stated(&SMALL, &said(), &none, false), number);
    assert_eq!(
        check_stated(&SMALL, &said(), &vec!["LO", "HI"], false),
        Ok(())
    );
    assert_eq!(
        check_stated(&SMALL, &without(1), &none, true),
        Err("the contract says nothing of a word that its build was compiled with")
    );
}

#[test]
fn a_tensor_map_is_the_one_that_the_build_was_made_for() {
    let fits = |elem, sizes: Vec<usize>| map_fits(MapElem::U8, &[8, 0], elem, &sizes);
    assert_eq!(fits(Some(MapElem::U8), vec![8, 0]), Ok(()));
    // A 0 is what the build does not fix, and no other side may say it for itself.
    let open =
        Err("the build does not fix this size of the tensor map, so nothing compares it: write 0");
    assert_eq!(fits(Some(MapElem::U8), vec![8, 5]), open);
    let fixed = Err("the build fixes a size of the tensor map at another number, say that one");
    assert_eq!(fits(Some(MapElem::U8), vec![0, 0]), fixed);
    let element = Err("the buffer's format is not the tensor map's element");
    assert_eq!(fits(Some(MapElem::F32), vec![8, 0]), element);
    assert_eq!(fits(None, vec![8, 0]), element);
    assert_eq!(
        map_fits(MapElem::Tf32, &[8, 0], Some(MapElem::F32), &vec![8, 0]),
        element
    );
    assert_eq!(
        fits(Some(MapElem::U8), vec![8]),
        Err("the tensor map has another number of sizes than the build's")
    );
    assert_eq!(fits(Some(MapElem::U8), vec![9, 0]), fixed);
}

/// The last dimension of a buffer is dense where its stride is 1, and only a stride of 1 needs no
/// word.
#[test]
fn a_stride_of_one_needs_no_word() {
    let of = |c| check_stated(&list_of(c), &said(), &vec![], true);
    let why = Err("the contract says nothing of a number that its build was compiled with");
    assert_eq!(of(&[("K", 8), ("stride_x_dim", 1)]), Ok(()));
    assert_eq!(of(&[("K", 8), ("stride_x_dim", 2)]), why);
    assert_eq!(of(&[("K", 8), ("strides", 1)]), why);
    assert_eq!(of(&[("K", 8), ("stride", 1)]), why);
    assert_eq!(of(&[("K", 8), ("x_stride_dim", 1)]), why);
}
