//! The language of a contract: each form of its text, and what it becomes. `rewrite.rs` says how a
//! row is read. A reader of an expansion needs these names: `b_` is the builder of the contract,
//! `box_` the coordinates of one fact or view, `at_` the launches of one clause, `counts_` the live
//! counts that a part was given, `k_` the crate of the builders. The macro's own names end in `_`,
//! so no name of an author can take their place.

#[rustfmt::skip]
pub const FORMS: &[(&str, &str, &str)] = &[
    // Resolve the same absolute path in generated modules and in function signatures.
    ("contract_root", "builders = :: $path ,", "::$1"),
    ("contract_root", "", "::coral_plan_contract_builders"),
    ("part_root", "builders = :: $path $comma", "::$1"),
    ("part_root", "", "::coral_plan_contract_builders"),
    // A contract: the lists that a catalog reads, and `say_`, which says one row of it to a
    // builder: its counts, the row's values, the text.
    ("contract", "{ $gpus { $value* } $row+ $comma } $doc+ pub fn $name < $count* > ( $io* ) { $step+ }",
        "$5 #[allow(non_snake_case, unused_variables, unused_assignments, unused_imports, unused_mut, missing_docs, clippy::all)] pub mod $6 {
            use super::*; use $root::{self as k_, *};
            #[derive(Clone, Copy)] pub struct Row { $fields(2) $fields(7) pub on: &'static str }
            pub type Variant = k_::Variant<Row>;
            #[derive(Clone, Copy)] struct Named_ { $kinds(2) }
            const NAMED_: &[Named_] = &[Named_ { $lists(2) }, $lists(3)];
            #[deny(unused_variables)] const fn launched_(row_: usize, at_: usize) -> (usize, &'static [&'static k_::Binary]) { let Named_ { $picks(2) } = NAMED_[row_]; let all_ = [$launched(9)]; (all_.len(), all_[at_]) }
            const TIMES_: usize = launched_(0, 0).0;
            pub const LAUNCHES: &[&[&k_::Binary]] = &{
                let (mut all_, mut at_) = ([&[] as &[&k_::Binary]; NAMED_.len() * TIMES_], 0);
                while at_ < all_.len() { all_[at_] = launched_(at_ / TIMES_, at_ % TIMES_).1; at_ += 1; } all_ };
            pub const BUILDS_: &[k_::NamedBuilds] = &[$builds(2) $builds(3)];
            pub const TEXT: k_::DeclaredText = k_::DeclaredText { name: $text(6), declared, builds: BUILDS_ };
            const SAID_: k_::Contract<Row> = k_::Contract { name: $text(6), sizes: &[$sizes(7)], numbers: &[$numbers(7)], say: say_, gpus: gpus_ };
            pub fn variant(variant_: usize, $asks(7)) -> Result<Variant, k_::WhyNot> { SAID_.variant(variant_, k_::AskedSizes::nothing() $asked(7)) }
            pub fn said(variant_: u64, args_: &[i64]) -> Result<k_::DeclaredWire, k_::WhyNot> { SAID_.said(variant_, args_) }
            pub fn declared(variant_: u64, args_: &[i64]) -> Option<k_::DeclaredWire> { said(variant_, args_).ok() }
            fn gpus_(row_: &Row) -> k_::Gpus { $1 }
            fn say_(b_: &mut k_::Builder, variant_: usize, much_: k_::Saying) -> Option<Row> {
                $7 let (mut left_, mut found_) = (variant_, None);
                if left_ == 0 { $2 found_ = Some(Row { $names(2) }); } left_ = left_.wrapping_sub(1); $3
                let row_: Row = found_?; let Row { $names(2) } = row_;
                if much_ == k_::Saying::RowAlone { $looked(7) return Some(row_); } $made(2) $made(7) $8 let only_a_contract_says_this_ = (); $9 Some(row_) } }"),
    ("gpus", "alike = $name ,", "k_::Gpus::Alike(row_.$1)"),
    ("gpus", "ranks = $name ,", "k_::Gpus::Together(row_.$1)"),
    ("gpus", "", "k_::Gpus::One"),
    // A part of facts, or of slots, is a function of its name: it can stand beside the module that
    // today's macro makes of the same text.
    ("part", "{ } $doc+ $function", "$1 $2"),
    ("function", "pub fn $name < $head* > ( $made* ) { $local+ facts ! [ $said* ] ; $keyed }",
        "#[allow(non_snake_case, unused_variables, unused_assignments, unused_imports, unused_mut, missing_docs, clippy::all)] pub fn $1($2 $types(3) b_: &mut $root::Builder) -> $root::Facts {
            let say_ = { use $root::{self as k_, *};
                |$2 $types(3) b_: &mut k_::Builder| { let mut counts_ = k_::PartCounts::none(); $sizes(2) $given(3) $4 $6 k_::facts(vec![$5]) } };
            say_($names(2) $names(3) b_) }"),
    ("keyed", "keyed ! [ $plain ] ;", "b_.keyed($1);"),
    ("keyed", "", ""),
    // Slots that several launches give alike, the buffers in them checked as a part of facts checks
    // its own.
    ("function", "pub fn $name < $head* > ( $made* ) -> SlotSet { SlotSet { $slots } }",
        "#[allow(non_snake_case, unused_variables, unused_assignments, unused_imports, unused_mut, missing_docs, clippy::all)] pub fn $1($2 $types(3) b_: &mut $root::Builder) -> Vec<$root::NamedSlot> {
            use $root::{self as k_, *}; let mut counts_ = k_::PartCounts::none(); $sizes(2) $given(3) $4 }"),
    ("function", "pub fn $name < $head* > ( ) -> BuildSet { BuildSet { $stated_all } }",
        "#[allow(non_snake_case, unused_variables, unused_assignments, unused_imports, unused_mut, missing_docs, clippy::all)] pub fn $1($2 b_: &mut $root::Builder) -> Vec<$root::StatedWord> {
            use $root::{self as k_, *}; $3 }"),
    // Any other part: its buffers, and what it says of the launches that it is given.
    ("part", "{ } $doc+ pub fn $name < $head* > ( $made* ) { $step+ }",
        "$1 #[allow(non_snake_case, unused_variables, unused_assignments, unused_imports, unused_mut, missing_docs, clippy::all)] pub mod $2 {
            use super::*; use $root::{self as k_, *};
            #[derive(Clone, Copy)] pub struct Buffers { $fields(3) $fields(4) }
            impl Buffers { pub fn new($3 b_: &mut k_::Builder) -> Self { let mut counts_ = k_::PartCounts::none(); $sizes(3) $4 Buffers { $names(3) $names(4) } } }
            pub fn apply($launches(4) io_: Buffers, b_: &mut k_::Builder) { let Buffers { $names(3) $names(4) } = io_; let mut counts_ = k_::PartCounts::none(); $sizes(3) $5 } }"),
    ("doc", "# [ doc = $literal ]", "#[doc = $1]"),

    // A row: builds in small letters, constants in capitals. Where it is served is a word of the
    // catalog and no value of Rust.
    ("row", ", { $value* }", "if left_ == 0 { $1 found_ = Some(Row { $names(1) }); } left_ = left_.wrapping_sub(1); @lists Named_ { $lists(1) }, @builds $builds(1)"),
    ("value", "on : $given", "let on = $text(1); @names on,"),
    ("value", "$small : each $path", "let $1 = k_::Builds::Each($2); @names $1, @fields pub $1: k_::Builds,
        @kinds $1: &'static [&'static k_::Binary], @picks $1, @lists $1: $2, @builds k_::NamedBuilds { said: $text(2), each: true, all: $2 },"),
    ("value", "$small : $path", "let $1 = k_::Builds::One(&$2); @names $1, @fields pub $1: k_::Builds, @made let $1 = k_::one(b_, $1);
        @kinds $1: &'static [&'static k_::Binary], @picks $1, @lists $1: &[&$2], @builds k_::NamedBuilds { said: $text(2), each: false, all: &[&$2] },"),
    ("value", "$name : $summed", "let $1 = b_.counted($2); @names $1,"),
    ("value", "$name : $given", "let $1 = $2; @names $1,"),

    // The header of a contract: constants come from the row, counts from the caller. `Also<N>` is a
    // second count of at most `N`, where a `Live<N>` stands above.
    ("count", "const $name : $path", "@fields pub $1: $2,"),
    ("count", "$name : Also < $name $least >", "let $1 = b_.live($text(1), $text(2), $3); @asks $1: k_::ParamIxWire, @asked .param($1) @numbers $text(1),"),
    ("count", "$name : Live < $name $least >", "let $1 = b_.live($text(1), $text(2), $3); let $2 = $1.size();
        @asks $1: k_::ParamIxWire, $2: usize, @asked .live($1, $2) @sizes $text(2), @numbers $text(1),"),
    ("count", "$name : Param", "let $1 = b_.param($text(1)); @asks $1: k_::ParamIxWire, @asked .param($1) @numbers $text(1),"),
    ("count", "$name : Size", "let $1 = b_.size($text(1)); @asks $1: usize, @asked .size($1) @sizes $text(1),"),
    ("count", "$name : Each < $name $comma $listed_number* >", "@made let $1 = k_::each(b_, $1, $2); let build_ = &$1; $4 @looked k_::looked_for(b_, $1, $2);"),
    ("listed_number", "$name", "let $1 = b_.constant(build_, $text(1));"),
    ("count", "$name : Of < $name , block >", "@made let $1 = b_.threads(&$2);"),
    ("count", "$name : Of < $name , $name >", "@made let $1 = b_.constant(&$2, $text(3));"),
    ("count", "$name : Of < $name >", "@made let $1 = b_.constant(&$2, $text(1));"),
    ("least", ", $literal", "$1"),
    ("least", "", "0"),
    ("io", "$name : $path < $argument* >", "let $1 = $2::new($3 b_);"),
    ("io", "$made", "$1"),

    // The header of a part: every name of it is an argument.
    ("head", "const $name : $path", "$1: $2, @fields pub $1: $2, @names $1,"),
    ("head", "$name : Format", "$1: $root::NumFormat, @fields pub $1: k_::NumFormat, @names $1,"),
    ("head", "$name : Live < $name $least >", "$1: $root::LiveCount, @fields pub $1: k_::LiveCount, @names $1, @sizes let $2 = counts_.live(b_, $text(2), $1, $3);"),
    ("head", "$name : Param", "$1: $root::LiveCount, @fields pub $1: k_::LiveCount, @names $1,"),

    // The buffers of a part: made by the contract that has it, or given to a part of facts, which
    // checks them. A launch, or a list, is the contract's.
    ("made", "$name : Launch", "@launches $1: k_::LaunchRef,"),
    ("made", "$name : Launches", "@launches $1: Vec<k_::LaunchRef>,"),
    ("made", "# [ when ( $name ) ] $name : Facts ! [ $path ; $side* ]",
        "let $2 = if $1 { k_::Buf::facts(b_, $text(2), $3, vec![$4]) } else { k_::Buf::none($3) }; @fields pub $2: k_::Buf, @names $2,"),
    ("made", "$name : Flag ! [ $path ]", "let $1 = k_::Buf::flag(b_, $text(1), $2); @fields pub $1: k_::Buf, @names $1,"),
    ("made", "$name : Pool ! [ $path ; $number ]", "let $1 = k_::Buf::pool(b_, $text(1), $2, $3); @fields pub $1: k_::Buf, @names $1,"),
    ("made", "$name : Table ! [ $path ; $sum of $sum <= $sum , $number ]", "let $1 = k_::Buf::table(b_, $text(1), $2, k_::rows_of($3, $4, $5), $6);
        @fields pub $1: k_::Buf, @names $1, @types $1: $root::Buf, @given let $1 = $1.is_table(b_, $2, k_::rows_of($3, $4, $5), $6);"),
    ("made", "$name : $apart ! [ $path ; $side* ; stride $plain ]", "let $1 = k_::Buf::$2(b_, $text(1), $3, vec![$4], $5); @fields pub $1: k_::Buf, @names $1,"),
    ("made", "$name : $use ! [ $path ; $side* ]", "let $1 = k_::Buf::$2(b_, $text(1), $3, vec![$4]);
        @fields pub $1: k_::Buf, @names $1, @types $1: $root::Buf, @given let $1 = $1.is(b_, $3, vec![$4]);"),
    ("apart", "In", "input_apart"),
    ("apart", "Out", "output_apart"),
    ("use", "In", "input"),
    ("use", "Out", "output"),
    ("use", "InOut", "inout"),
    ("use", "Facts", "facts"),
    ("use", "Scratch", "scratch"),
    ("use", "Unread", "unread"),
    ("use", "Store", "store"),
    ("use", "Index", "index"),
    ("side", "$number", "k_::dim($1),"),

    // Statements. What a text names and does not use is an error of rustc. A clause says its launch
    // or a list of them, `at l:`; a view with a name is said anew wherever the name stands.
    ("step", "$local", "$1"),
    ("step", "$launch $after+ ;", "{ let at_ = $1; $2 } @launched $launched(1)"),
    ("step", "requires ! [ at $given : $asked* ] ;", "{ let at_ = $1.clone(); $2 }"),
    ("step", "requires_for_value ! [ at $given : $asked* ] ;", "{ let () = only_a_contract_says_this_; let at_ = $1.clone(); $for_value(2) }"),
    ("step", "ensures ! [ at $given : $asked* ] ;", "{ let at_ = $1.clone(); $left(2) }"),
    ("step", "once ! [ at $given : $asked* ] ;", "{ let at_ = $1.clone(); $once(2) }"),
    ("step", "reads ! [ at $given : $read* ] ;", "{ let at_ = $1.clone(); $2 }"),
    ("step", "writes ! [ at $given : $read* ] ;", "{ let at_ = $1.clone(); $written(2) }"),
    ("step", "requires ! [ $asked* ] ;", "$alone(1)"),
    ("step", "in_ranges ! [ ] ;", "b_.in_ranges();"),
    ("step", "checks ! [ $check* ] ;", "$1"),
    // Only a contract knows its build, so the name that stands here is in reach of no part.
    ("step", "masked ! [ none ] ;", "{ let () = only_a_contract_says_this_; b_.masked_none(); }"),
    ("step", "masked ! [ $read* ] ;", "{ let () = only_a_contract_says_this_; $masked(1) }"),
    // A read of scratch that no launch before is stated to write, with the reason.
    ("step", "written_inside ! [ at $given : $read* ] ;", "{ let () = only_a_contract_says_this_; let at_ = $1.clone(); $written_inside(2) }"),
    ("step", "changes_nothing ! [ at $given : $read* ] ;", "{ let () = only_a_contract_says_this_; let at_ = $1.clone(); $changes_nothing(2) }"),
    ("step", "items ! [ $number ] ;", "b_.items($1);"),
    ("step", "built ( $name { $stated_all } ) ;", "{ let all_ = $2; b_.built(&$1, all_); }"),
    ("step", "let [ $coordinate* ] = ports ! [ $whole* ] ;", "#[deny(unused_variables)] let ($1) = ($2);"),
    ("step", "let $name = facts ! [ $path ; $side* ] ;", "#[deny(unused_variables)] let $1 = k_::Buf::facts(b_, $text(1), $2, vec![$3]);"),
    ("step", "let [ $coordinate* ] = pieces ! [ $plain : $piece* ] ;", "let mut pieces_ = k_::Pieces::of($2); #[deny(unused_variables)] let ($1) = ($3); b_.keep(pieces_.rest());"),
    ("step", "let $name = $said_value ;", "#[deny(unused_variables)] let $1 = $2; @launched $launched(2)"),
    ("step", "let $name : [ _ ; $number ] = op ( $literal , [ $word* ] , [ $argument* ] $comma ) ;", "#[deny(unused_variables)] let $1 = b_.op($3, vec![$4], vec![$5], $2);"),
    ("step", "let $name = over ( $literal , [ $word* ] , $repeated $plain , $number $comma ) ;", "#[deny(unused_variables)] let $1 = b_.op($2, k_::with_words(vec![$3], $4), $5, $6);"),
    ("step", "let $name = list ! [ $argument* ] ;", "#[deny(unused_variables)] let $1 = vec![$2];"),
    ("repeated", "[ $number ; $plain ] ,", "k_::times_word($1, $2)"),
    ("repeated", "", "vec![]"),
    ("step", "$target = store ( $literal , [ $word* ] , $plain $comma ) ;", "b_.store($1, $2, vec![$3], $4);"),
    ("step", "$target = store [ $plain ] ( $literal , [ $word* ] , $plain $comma ) ;", "b_.store_every($1, $2, $3, vec![$4], $5);"),
    ("step", "$target = op ( $literal , [ $word* ] , [ $argument* ] $comma ) ;", "b_.op_into($1, $2, vec![$3], vec![$4]);"),
    ("step", "$target = gather ( $literal , [ $word* ] , $plain $comma ) ;", "b_.gather_as($1, $2, vec![$3], $4);"),
    ("step", "$target = gather ( $plain ) ;", "b_.gather($1, $2);"),
    ("step", "$target = $plain ;", "b_.gives($1, $2);"),
    ("step", "covers ! [ gather ( $literal , [ $word* ] ) ] ;", "b_.covers_gather($1, vec![$2]);"),
    ("step", "places ! [ $placed* ] ;", "$1"),
    ("step", "mirror ! [ $view of $plain ] ;", "b_.mirror($1, $2);"),
    ("step", "idle ! [ $plain ] ;", "b_.idle($1);"),
    ("step", "for $name in $plain .. $plain { $step+ }", "for $1 in $2..$3 { $4 } @launched $launched(4)"),
    ("step", "if $plain { $step+ } $otherwise", "if $1 { $2 } $3 @launched $launched(2) $launched(3)"),
    ("step", "$path ( $argument* ) ;", "$1::apply($2 b_);"),
    ("otherwise", "else { $step+ }", "else { $1 } @launched $launched(1)"),
    ("otherwise", "", ""),
    ("local", "let $name = | $coordinate* | $number ;", "#[deny(unused_variables)] let $1 = |$2| $3;"),
    ("local", "let $name = view ! [ $view ] ;", "#[deny(unused_variables)] let $1 = || $2;"),
    ("coordinate", "$name", "$1,"),
    ("placed", "$plain", "b_.places($1);"),
    ("asked", "$fact", "let fact_ = $1; b_.requires_at(at_.clone(), fact_); @left let fact_ = $1; b_.ensures_at(at_.clone(), fact_);
        @once let fact_ = $1; b_.once(at_.clone(), fact_); @alone let fact_ = $1; b_.requires(fact_);
        @for_value let fact_ = $1; b_.requires_for_value_at(at_.clone(), fact_);"),
    ("read", "$view", "b_.reads_at(at_.clone(), $1); @written b_.writes_at(at_.clone(), $1); @masked b_.masked($1);
        @written_inside b_.written_inside_at(at_.clone(), $1); @changes_nothing b_.changes_nothing_at(at_.clone(), $1);"),
    ("check", "$number", "b_.checks($1);"),
    ("whole", "$name ( $listed* )", "b_.port(k_::$1($2)),"),
    ("whole", "$plain", "b_.port(k_::in_port($1)),"),
    ("piece", "$number", "pieces_.next(b_.counted($1)),"),
    ("said_value", "each ! [ $name < $plain : $said_value ]", "(0..$2).map(|$1| $3).collect::<Vec<_>>() @launched $launched(3)"),
    ("said_value", "port ! [ $view ]", "b_.port($1)"),
    ("said_value", "carry ( $plain , $number )", "b_.carry($1, $2)"),
    ("said_value", "$launch $after+", "{ let at_ = $1; $2 at_ } @launched $launched(1)"),
    ("said_value", "$number", "$1"),
    ("target", "output ! [ $view ]", "$1"),
    ("target", "$plain", "k_::live_rows($1)"),
    ("word", "any", "None,"),
    ("word", "$number", "k_::word($1),"),

    // A launch: its grid, its build and its slots by name. `&x` in a slot is the pointer, and that
    // the launch reads x whole; `&mut x` that it writes it.
    ("launch", "launch ( [ $grid* ] , $name { $slots } $comma )", "{ let (grid_, slots_) = (vec![$1], $3); b_.launch(grid_, &$2, slots_) } @launched $2,"),
    ("launch", "launch_on ( $plain , [ $grid* ] , $name { $slots } $comma )", "{ let (grid_, slots_) = (vec![$2], $4); b_.launch_on($1, grid_, &$3, slots_) } @launched $3,"),
    ("launch", "call ( $name { $slots } $comma )", "{ let slots_ = $2; b_.call(&$1, slots_) } @launched $1,"),
    ("launch", "call ( $name , each ! [ $name < $plain : { $slots } ] $comma )", "{ let slots_ = (0..$3).map(|$2| k_::SlotsOfGpu { slots: $4 }).collect(); b_.call_on_all(&$1, slots_) } @launched $1,"),
    ("after", ". after ( $given )", "let after_ = $1; b_.after(at_, after_);"),
    ("after", ". rows_by ( $plain , $argument* )", "b_.rows_by(at_, $1, vec![$2]);"),
    ("grid", "$number", "k_::num($1),"),
    // A size of a tensor map: 0, which only the launch knows, stands there as it is; what is worked
    // out is 1 or more.
    ("extent", "$literal", "k_::num($1),"),
    ("extent", "$number", "k_::map_size($1),"),
    ("slots", "$slot* $more", "vec![$1] $2"),
    ("stated_all", "$stated* $more", "vec![$1] $2"),
    ("more", ".. $path $turbofish ( $argument* ) $comma", "k_::with($0, $1($2 $3 b_))"),
    ("more", "", ""),
    ("turbofish", ":: < $argument* >", "$1"),
    ("turbofish", "", ""),
    ("slot", "$slot_name : $pointer", "k_::slot($text(1), $2),"),
    ("slot", "$name", "k_::slot($text(1), $1),"),
    ("stated", "$slot_name : $number", "k_::stated($text(1), $2),"),
    ("stated", "$name", "k_::stated($text(1), $1),"),
    ("slot_name", "$name", ""),
    ("slot_name", "$literal", ""),
    ("pointer", "& mut $shown $beyond", "k_::written($1) $2"),
    ("pointer", "& $shown $beyond", "k_::seen($1) $2"),
    ("pointer", "$small $dotted+ as $path", "k_::shown_as($1 $2, $3)"),
    ("pointer", "NULL", "k_::null()"),
    ("pointer", "$small $dotted $dotted+ + $sum", "k_::plus_bytes($1 $2 $3, $4)"),
    ("pointer", "reads ( $pointer , $view )", "k_::reads($1, $2)"),
    ("pointer", "tmap ( $pointer , [ $extent* ] $comma )", "k_::tmap($1, vec![$2])"),
    ("pointer", "fields { $slots }", "k_::fields($1)"),
    ("pointer", "$number", "$1"),
    ("shown", "$name ( $listed* )", "k_::$1($2)"),
    ("shown", "$plain", "$1"),
    ("beyond", "+ $sum", "k_::plus_bytes($0, $1)"),
    ("beyond", "as $path", "k_::shown_as($0, $1)"),
    ("beyond", "", ""),

    // Facts and views, each with a box of its own.
    ("fact", "forall | $bound* | $number", "{ let mut box_ = k_::bounds(); $1 box_.forall($2) }"),
    ("fact", "distinct | $bound* | $number", "{ let mut box_ = k_::bounds(); $1 box_.distinct($2) }"),
    ("fact", "apart ( $family* )", "k_::apart($1)"),
    ("fact", "$path :: < $argument* > ( $argument* )", "$1($2 $3 b_)"),
    ("fact", "$number", "$1"),
    ("said", "$fact", "k_::fact($1),"),
    ("family", "| $bound* | $number", "{ let mut box_ = k_::bounds(); $1 box_.term($2) },"),
    ("bound", "( $coordinate* ) = $name ( $listed* )", "#[allow(unused_variables)] let ($1) = box_.$2($3);"),
    ("bound", "$name = $name ( $listed* )", "#[allow(unused_variables)] let $1 = box_.$2($3);"),
    ("bound", "$name < $sum", "#[allow(unused_variables)] let $1 = box_.below($2);"),
    ("view", "$plain [ $number ] [ $number ] [ $bound* ] $mark+", "{ let mut box_ = k_::bounds(); $4 box_.view($1.element($2, $3)) $5 }"),
    ("view", "$plain [ $number ] [ $bound* ] $mark+", "{ let mut box_ = k_::bounds(); $3 box_.view($1.byte($2)) $4 }"),
    ("view", "$name ( $listed* ) $mark+", "k_::$1($2) $3"),
    ("view", "$name", "$1()"),
    ("mark", "live $number", ".live($1)"),
    ("mark", "pin $name ( $number )", ".pin($1, $2)"),
    ("mark", "when $number", ".when($1)"),
    ("mark", "where $number", ".only($1)"),
    ("mark", "members $number", ".members($1)"),
    ("mark", "scaled $plain [ $number ]", ".scaled($1.byte($2))"),
    ("mark", "holds $path", ".holds($1)"),
    ("mark", "key ( $name , $listed* )", ".key(k_::key::$1($2))"),

    // Conditions and numbers. What stands further down binds more tightly; signs of one row go from
    // the left, as in Rust.
    ("number", "$all $then", "$1 $2"),
    ("then", "==> $all", "k_::implies($0, $1)"),
    ("then", "", ""),
    ("all", "$test $also+", "$1 $2"),
    ("also", "&& $test", "k_::and($0, $1)"),
    ("test", "$sum $than", "$1 $2"),
    ("than", "<= $sum", "k_::le($0, $1)"),
    ("than", "== $sum", "k_::eq($0, $1)"),
    ("than", "< $sum", "k_::lt($0, $1)"),
    ("than", "", ""),
    ("sum", "$product $added+", "$1 $2"),
    ("added", "+ $product", "k_::add($0, $1)"),
    ("added", "- $product", "k_::sub($0, $1)"),
    ("product", "$one $times+", "$1 $2"),
    ("times", "* $one", "k_::mul($0, $1)"),
    ("times", "/ $one", "k_::div($0, $1)"),
    ("times", "% $one", "k_::rem($0, $1)"),
    ("one", "- $one", "k_::neg($1)"),
    ("one", "( $number )", "$1"),
    ("one", "{ $number }", "$1"),
    ("one", "$path ( $listed* )", "$1($2)"),
    ("one", "$plain [ $number ] [ $number ]", "$1.at_row($2, $3)"),
    ("one", "$plain [ $number ]", "$1.at($2)"),
    ("one", "$plain", "$1"),
    ("listed", "$number", "$1,"),

    // What stands as it is written: a constant, a field, a buffer, a word, a method of one of
    // these.
    ("plain", "{ $plain }", "$1"),
    ("plain", "$literal", "$1"),
    ("plain", "$path $dotted+", "$1 $2"),
    ("dotted", ". $name ( $argument* )", ".$1($2)"),
    ("dotted", ". $name", ".$1"),
    ("argument", "$given", "$1,"),
    ("given", "[ $argument* ]", "vec![$1]"),
    ("given", "{ $summed }", "b_.counted($1)"),
    ("given", "{ $path ( $listed* ) }", "b_.counted($1($2))"),
    ("given", "$path ( $argument* ) $dotted+", "$1($2) $3"),
    ("given", "& $plain", "&$1"),
    ("given", "$plain", "$1"),
    // A sum where a size is wanted: checked, and refused where it is none.
    ("summed", "$one $times $times+ $added+", "$1 $2 $3 $4"),
    ("summed", "$one $added $added+", "$1 $2 $3"),
    ("path", "$name :: $path", "$1::$2"),
    ("path", "$name", "$1"),
];
