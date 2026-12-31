//! **Whether what a process has loaded is what was pinned**, over texts and numbers that the driver
//! reads from the system: the names of the loaded objects and the files that they map
//! (`tree_settled`, `closure_settled`, `let_through`), the kernel's list of mappings ([`mappings`],
//! [`mapped_id`]), a path in a tree ([`tree_path_ok`]), and the variables that would make the
//! loader load something else ([`env_lines`], [`first_set`]).
//!
//! An object counts as a pinned file by the file that it maps, never by its name alone. A name only
//! ever refuses: another version of a pinned library, or a file in the tree's folder that the tree
//! does not have. A text is compared by its bytes.
use super::env::EnvVar;
use vstd::prelude::*;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// A file's (device, inode), as `st_dev` and `st_ino` write them.
pub type FileId = (u64, u64);

/// A loaded object: the path that it was loaded from, and the file that it maps, if that is known.
pub type LoadedObject = (String, Option<FileId>);

/// Why a list of loaded objects is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadedFault {
    /// The library with this number is not loaded.
    NotLoaded(usize),
    /// The object with this number is loaded from a library's path, and maps another file.
    OtherFile(usize),
    /// The object with this number is loaded from the tree's folder, and is no pinned file.
    InTheFolder(usize),
    /// The object with this number has the name of a library, or of another version of it, and is
    /// no pinned file.
    SecondCopy(usize),
}

// ---------------------------------------------------------------- names
/// The byte `/`.
pub const SLASH: u8 = 47;

/// The path that the object was loaded from.
pub closed spec fn path_of(o: LoadedObject) -> Seq<u8> {
    encode_utf8(o.0@)
}

/// `name` in the folder `dir`.
pub closed spec fn joined(dir: Seq<u8>, name: Seq<u8>) -> Seq<u8> {
    dir.push(SLASH) + name
}

/// The path lies in the folder `dir`. A folder whose name only begins the same is another.
pub closed spec fn lies_in(path: Seq<u8>, dir: Seq<u8>) -> bool {
    dir.push(SLASH).is_prefix_of(path)
}

/// Where the file name of a path begins: behind its last `/`.
pub closed spec fn base_start(path: Seq<u8>) -> int
    decreases path.len(),
{
    if path.len() == 0 {
        0
    } else if path.last() == SLASH {
        path.len() as int
    } else {
        base_start(path.drop_last())
    }
}

/// The file name of a path.
pub closed spec fn base(path: Seq<u8>) -> Seq<u8> {
    path.subrange(base_start(path), path.len() as int)
}

/// The first `e` bytes of the file name end with `.so`, and it ends there or goes on with a dot.
pub closed spec fn ends_with_so(name: Seq<u8>, e: int) -> bool {
    &&& 3 <= e <= name.len()
    &&& name[e - 3] == 46u8 && name[e - 2] == 115u8 && name[e - 1] == 111u8
    &&& e < name.len() ==> name[e] == 46u8
}

/// The last such place up to `e`; 0 for none.
pub closed spec fn stem_end(name: Seq<u8>, e: int) -> int
    decreases e,
{
    if e < 3 {
        0
    } else if ends_with_so(name, e) {
        e
    } else {
        stem_end(name, e - 1)
    }
}

/// **The stem of a path**: its file name up to its last `.so`, so without the version behind it
/// (`libx.so` of `libx.so.6`).
pub closed spec fn stem(path: Seq<u8>) -> Option<Seq<u8>> {
    let e = stem_end(base(path), base(path).len() as int);
    if e == 0 {
        None
    } else {
        Some(base(path).subrange(0, e))
    }
}

/// **Both paths are of one library**: their file names are the same, or their stems.
pub closed spec fn same_library(path: Seq<u8>, other: Seq<u8>) -> bool {
    base(path) == base(other) || (stem(path) is Some && stem(path) == stem(other))
}

fn within(low: u8, c: u8, high: u8) -> (r: bool)
    ensures
        r == (low <= c <= high),
{
    low <= c && c <= high
}

fn same(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

fn path(o: &LoadedObject) -> (r: &[u8])
    ensures
        r@ == path_of(*o),
{
    let name: &str = o.0.as_str();
    name.as_bytes()
}

fn in_folder(path: &[u8], dir: &[u8]) -> (r: bool)
    ensures
        r == lies_in(path@, dir@),
{
    let n = dir.len();
    if path.len() <= n {
        return false;
    }
    let r = same(slice_subrange(path, 0, n), dir) && path[n] == SLASH;
    proof {
        let whole = dir@.push(SLASH);
        if r {
            assert(path@.subrange(0, n + 1) =~= whole);
        }
        if lies_in(path@, dir@) {
            assert(path@.subrange(0, n + 1) == whole);
            assert(whole[n as int] == SLASH);
            assert(path@.subrange(0, n as int) =~= dir@) by {
                assert forall|k: int| 0 <= k < n implies path@[k] == dir@[k] by {
                    assert(whole[k] == path@.subrange(0, n + 1)[k]);
                }
            }
        }
    }
    r
}

fn is_joined(path: &[u8], dir: &[u8], name: &[u8]) -> (r: bool)
    ensures
        r == (path@ == joined(dir@, name@)),
{
    let n = dir.len();
    if !in_folder(path, dir) {
        proof {
            if path@ == joined(dir@, name@) {
                assert(path@.subrange(0, n + 1) =~= dir@.push(SLASH));
            }
        }
        return false;
    }
    let end = path.len();
    assert(end >= dir@.push(SLASH).len());
    let r = same(slice_subrange(path, n + 1, end), name);
    proof {
        assert(path@ =~= path@.subrange(0, n + 1) + path@.subrange(n + 1, path@.len() as int));
        if path@ == joined(dir@, name@) {
            assert(path@.subrange(n + 1, path@.len() as int) =~= name@);
        }
    }
    r
}

fn base_at(path: &[u8]) -> (r: usize)
    ensures
        r == base_start(path@) && r <= path.len(),
{
    let mut n: usize = path.len();
    proof {
        assert(path@.subrange(0, n as int) =~= path@);
    }
    while n > 0 && path[n - 1] != SLASH
        invariant
            n <= path.len(),
            base_start(path@) == base_start(path@.subrange(0, n as int)),
        decreases n,
    {
        assert(path@.subrange(0, n as int).drop_last() =~= path@.subrange(0, n - 1));
        n -= 1;
    }
    n
}

/// **Where the stem of a path stands in it**: from the first number up to the second.
pub fn stem_range(path: &[u8]) -> (r: Option<(usize, usize)>)
    ensures
        match r {
            Some((a, e)) => a <= e <= path.len() && stem(path@) == Some(
                path@.subrange(a as int, e as int),
            ),
            None => stem(path@) is None,
        },
{
    let a = base_at(path);
    let ghost name = base(path@);
    let mut e: usize = path.len();
    while e - a >= 3
        invariant
            a <= e <= path.len(),
            a == base_start(path@),
            name == path@.subrange(a as int, path@.len() as int),
            stem_end(name, name.len() as int) == stem_end(name, e - a),
        decreases e,
    {
        if path[e - 3] == 46 && path[e - 2] == 115 && path[e - 1] == 111 && (e == path.len()
            || path[e] == 46) {
            assert(ends_with_so(name, e - a));
            assert(name.subrange(0, e - a) =~= path@.subrange(a as int, e as int));
            return Some((a, e));
        }
        assert(!ends_with_so(name, e - a));
        e -= 1;
    }
    None
}

fn of_one_library(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == same_library(a@, b@),
{
    if same(slice_subrange(a, base_at(a), a.len()), slice_subrange(b, base_at(b), b.len())) {
        return true;
    }
    match (stem_range(a), stem_range(b)) {
        (Some((s, e)), Some((t, f))) => same(slice_subrange(a, s, e), slice_subrange(b, t, f)),
        (None, _) | (_, None) => false,
    }
}

// ---------------------------------------------------------------- loaded objects
/// The object maps one of these files.
pub closed spec fn maps_one_of(o: LoadedObject, ids: Seq<FileId>) -> bool {
    o.1 is Some && ids.contains(o.1->0)
}

/// The object is loaded from the library's path in the tree at `dir`.
pub closed spec fn at_its_path(o: LoadedObject, dir: Seq<u8>, lib: (&str, FileId)) -> bool {
    path_of(o) == joined(dir, lib.0.spec_bytes())
}

/// **The library is loaded from its path, and whatever is loaded from there maps its own file.**
pub closed spec fn loads_its_file(
    objects: Seq<LoadedObject>,
    dir: Seq<u8>,
    lib: (&str, FileId),
) -> bool {
    &&& exists|i: int| 0 <= i < objects.len() && at_its_path(#[trigger] objects[i], dir, lib)
    &&& forall|i: int|
        0 <= i < objects.len() && at_its_path(#[trigger] objects[i], dir, lib) ==> objects[i].1
            == Some(lib.1)
}

/// The object is of the same library as one of these.
pub closed spec fn has_name_of(o: LoadedObject, libs: Seq<(&str, FileId)>) -> bool {
    exists|k: int|
        0 <= k < libs.len() && same_library(path_of(o), (#[trigger] libs[k]).0.spec_bytes())
}

/// **What was loaded is the tree at `dir`**: each of its libraries is loaded from its path and maps
/// its own file, and any other object that maps no pinned file neither lies in the tree's folder
/// nor has the name of a library of the tree.
pub closed spec fn tree_settled(
    objects: Seq<LoadedObject>,
    dir: Seq<u8>,
    libs: Seq<(&str, FileId)>,
    pinned: Seq<FileId>,
) -> bool {
    &&& forall|k: int| 0 <= k < libs.len() ==> loads_its_file(objects, dir, #[trigger] libs[k])
    &&& forall|i: int|
        0 <= i < objects.len() ==> is_no_stranger(#[trigger] objects[i], dir, libs, pinned)
}

/// The object maps a pinned file, or is a library of the tree, or it neither lies in the tree's
/// folder nor has the name of a library of the tree.
pub closed spec fn is_no_stranger(
    o: LoadedObject,
    dir: Seq<u8>,
    libs: Seq<(&str, FileId)>,
    pinned: Seq<FileId>,
) -> bool {
    ||| maps_one_of(o, pinned)
    ||| is_of_the_tree(o, dir, libs)
    ||| !lies_in(path_of(o), dir) && !has_name_of(o, libs)
}

/// The object is loaded from the path of a library of the tree.
pub closed spec fn is_of_the_tree(
    o: LoadedObject,
    dir: Seq<u8>,
    libs: Seq<(&str, FileId)>,
) -> bool {
    exists|k: int| 0 <= k < libs.len() && at_its_path(o, dir, #[trigger] libs[k])
}

/// Some object maps the file of the library.
pub closed spec fn is_mapped(objects: Seq<LoadedObject>, lib: (&str, FileId)) -> bool {
    exists|i: int| 0 <= i < objects.len() && (#[trigger] objects[i]).1 == Some(lib.1)
}

/// **What was loaded is the closure**: some object maps the file of each of its libraries, and no
/// object that maps no pinned file has the name of one.
pub closed spec fn closure_settled(
    objects: Seq<LoadedObject>,
    libs: Seq<(&str, FileId)>,
    pinned: Seq<FileId>,
) -> bool {
    &&& forall|k: int| 0 <= k < libs.len() ==> is_mapped(objects, #[trigger] libs[k])
    &&& forall|i: int|
        0 <= i < objects.len() ==> maps_one_of(#[trigger] objects[i], pinned) || !has_name_of(
            objects[i],
            libs,
        )
}

fn same_file(a: &Option<FileId>, b: &Option<FileId>) -> (r: bool)
    ensures
        r == (*a == *b),
{
    match (a, b) {
        (Some(a), Some(b)) => a.0 == b.0 && a.1 == b.1,
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    }
}

fn is_one_of(o: &LoadedObject, ids: &[FileId]) -> (r: bool)
    ensures
        r == maps_one_of(*o, ids@),
{
    let Some(id) = o.1 else {
        return false;
    };
    let mut k: usize = 0;
    while k < ids.len()
        invariant
            k <= ids.len(),
            o.1 == Some(id),
            forall|h: int| 0 <= h < k ==> ids@[h] != id,
        decreases ids.len() - k,
    {
        if ids[k].0 == id.0 && ids[k].1 == id.1 {
            assert(ids@[k as int] == id);
            return true;
        }
        k += 1;
    }
    false
}

fn named_as_one(o: &LoadedObject, libs: &[(&str, FileId)]) -> (r: bool)
    ensures
        r == has_name_of(*o, libs@),
{
    let mut k: usize = 0;
    while k < libs.len()
        invariant
            k <= libs.len(),
            forall|h: int|
                0 <= h < k ==> !same_library(path_of(*o), (#[trigger] libs@[h]).0.spec_bytes()),
        decreases libs.len() - k,
    {
        if of_one_library(path(o), libs[k].0.as_bytes()) {
            assert(same_library(path_of(*o), libs@[k as int].0.spec_bytes()));
            return true;
        }
        k += 1;
    }
    false
}

/// The library is loaded as the tree has it.
fn loaded_whole(objects: &[LoadedObject], dir: &[u8], k: usize, lib: &(&str, FileId)) -> (r: Result<
    (),
    LoadedFault,
>)
    ensures
        r is Ok <==> loads_its_file(objects@, dir@, *lib),
        r matches Err(f) ==> f == LoadedFault::NotLoaded(k) || (f matches LoadedFault::OtherFile(i)
            && i < objects.len()),
{
    let mut there = false;
    let mut i: usize = 0;
    while i < objects.len()
        invariant
            i <= objects.len(),
            there == (exists|h: int| 0 <= h < i && at_its_path(#[trigger] objects@[h], dir@, *lib)),
            forall|h: int|
                0 <= h < i && at_its_path(#[trigger] objects@[h], dir@, *lib) ==> objects@[h].1
                    == Some(lib.1),
        decreases objects.len() - i,
    {
        if is_joined(path(&objects[i]), dir, lib.0.as_bytes()) {
            assert(at_its_path(objects@[i as int], dir@, *lib));
            if !same_file(&objects[i].1, &Some(lib.1)) {
                return Err(LoadedFault::OtherFile(i));
            }
            there = true;
        }
        i += 1;
    }
    if there {
        Ok(())
    } else {
        Err(LoadedFault::NotLoaded(k))
    }
}

fn of_the_tree(o: &LoadedObject, dir: &[u8], libs: &[(&str, FileId)]) -> (r: bool)
    ensures
        r == is_of_the_tree(*o, dir@, libs@),
{
    let mut k: usize = 0;
    while k < libs.len()
        invariant
            k <= libs.len(),
            forall|h: int| 0 <= h < k ==> !at_its_path(*o, dir@, #[trigger] libs@[h]),
        decreases libs.len() - k,
    {
        if is_joined(path(o), dir, libs[k].0.as_bytes()) {
            assert(at_its_path(*o, dir@, libs@[k as int]));
            return true;
        }
        k += 1;
    }
    false
}

/// **Refuses unless what was loaded is the tree at `dir`** (`tree_settled`): `libs` are its
/// libraries, each with its path in the tree and its sealed file, and `pinned` every sealed file of
/// the process.
pub fn check_tree(
    objects: &[LoadedObject],
    dir: &str,
    libs: &[(&str, FileId)],
    pinned: &[FileId],
) -> (r: Result<(), LoadedFault>)
    ensures
        r is Ok <==> tree_settled(objects@, dir.spec_bytes(), libs@, pinned@),
        r matches Err(f) ==> fault_fits(f, objects@, libs@),
{
    let folder = dir.as_bytes();
    all_loaded(objects, folder, libs)?;
    no_strangers(objects, folder, libs, pinned)
}

/// Each library is loaded as the tree has it.
fn all_loaded(objects: &[LoadedObject], dir: &[u8], libs: &[(&str, FileId)]) -> (r: Result<
    (),
    LoadedFault,
>)
    ensures
        r is Ok <==> forall|k: int|
            0 <= k < libs@.len() ==> loads_its_file(objects@, dir@, #[trigger] libs@[k]),
        r matches Err(f) ==> fault_fits(f, objects@, libs@),
{
    let mut k: usize = 0;
    while k < libs.len()
        invariant
            k <= libs.len(),
            forall|h: int| 0 <= h < k ==> loads_its_file(objects@, dir@, #[trigger] libs@[h]),
        decreases libs.len() - k,
    {
        if let Err(f) = loaded_whole(objects, dir, k, &libs[k]) {
            assert(!loads_its_file(objects@, dir@, libs@[k as int]));
            return Err(f);
        }
        k += 1;
    }
    Ok(())
}

/// No object is a stranger.
fn no_strangers(
    objects: &[LoadedObject],
    dir: &[u8],
    libs: &[(&str, FileId)],
    pinned: &[FileId],
) -> (r: Result<(), LoadedFault>)
    ensures
        r is Ok <==> forall|i: int|
            0 <= i < objects@.len() ==> is_no_stranger(
                #[trigger] objects@[i],
                dir@,
                libs@,
                pinned@,
            ),
        r matches Err(f) ==> fault_fits(f, objects@, libs@),
{
    let mut i: usize = 0;
    while i < objects.len()
        invariant
            i <= objects.len(),
            forall|h: int|
                0 <= h < i ==> is_no_stranger(#[trigger] objects@[h], dir@, libs@, pinned@),
        decreases objects.len() - i,
    {
        if let Err(f) = no_stranger(&objects[i], i, dir, libs, pinned) {
            assert(!is_no_stranger(objects@[i as int], dir@, libs@, pinned@));
            return Err(f);
        }
        i += 1;
    }
    Ok(())
}

/// The object with number `i` is no stranger.
fn no_stranger(
    o: &LoadedObject,
    i: usize,
    dir: &[u8],
    libs: &[(&str, FileId)],
    pinned: &[FileId],
) -> (r: Result<(), LoadedFault>)
    ensures
        r is Ok <==> is_no_stranger(*o, dir@, libs@, pinned@),
        r matches Err(f) ==> f == LoadedFault::InTheFolder(i) || f == LoadedFault::SecondCopy(i),
{
    if is_one_of(o, pinned) || of_the_tree(o, dir, libs) {
        Ok(())
    } else if in_folder(path(o), dir) {
        Err(LoadedFault::InTheFolder(i))
    } else if named_as_one(o, libs) {
        Err(LoadedFault::SecondCopy(i))
    } else {
        Ok(())
    }
}

/// The number in a refusal is one of the list that it speaks of.
pub closed spec fn fault_fits(
    f: LoadedFault,
    objects: Seq<LoadedObject>,
    libs: Seq<(&str, FileId)>,
) -> bool {
    match f {
        LoadedFault::NotLoaded(k) => k < libs.len(),
        LoadedFault::OtherFile(i) | LoadedFault::InTheFolder(i) | LoadedFault::SecondCopy(i) => i
            < objects.len(),
    }
}

fn mapped_by_one(objects: &[LoadedObject], lib: &(&str, FileId)) -> (r: bool)
    ensures
        r == is_mapped(objects@, *lib),
{
    let want = Some(lib.1);
    let mut i: usize = 0;
    while i < objects.len()
        invariant
            i <= objects.len(),
            want == Some(lib.1),
            forall|h: int| 0 <= h < i ==> (#[trigger] objects@[h]).1 != want,
        decreases objects.len() - i,
    {
        if same_file(&objects[i].1, &want) {
            assert(objects@[i as int].1 == Some(lib.1));
            return true;
        }
        i += 1;
    }
    false
}

/// **Refuses unless what was loaded is the closure** (`closure_settled`): `libs` are its libraries,
/// each with its name and its sealed file, and `pinned` every sealed file of the process.
pub fn check_closure(objects: &[LoadedObject], libs: &[(&str, FileId)], pinned: &[FileId]) -> (r:
    Result<(), LoadedFault>)
    ensures
        r is Ok <==> closure_settled(objects@, libs@, pinned@),
        r matches Err(f) ==> fault_fits(f, objects@, libs@),
{
    let mut k: usize = 0;
    while k < libs.len()
        invariant
            k <= libs.len(),
            forall|h: int| 0 <= h < k ==> is_mapped(objects@, #[trigger] libs@[h]),
        decreases libs.len() - k,
    {
        if !mapped_by_one(objects, &libs[k]) {
            assert(!is_mapped(objects@, libs@[k as int]));
            return Err(LoadedFault::NotLoaded(k));
        }
        k += 1;
    }
    let mut i: usize = 0;
    while i < objects.len()
        invariant
            i <= objects.len(),
            forall|h: int|
                0 <= h < i ==> maps_one_of(#[trigger] objects@[h], pinned@) || !has_name_of(
                    objects@[h],
                    libs@,
                ),
        decreases objects.len() - i,
    {
        let o = &objects[i];
        if !is_one_of(o, pinned) && named_as_one(o, libs) {
            assert(has_name_of(objects@[i as int], libs@));
            return Err(LoadedFault::SecondCopy(i));
        }
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- what was loaded later
/// What may be loaded while the pinned libraries are open.
pub struct MayLoad<'a> {
    /// What was loaded when they opened, each path with its file.
    pub at_open: &'a [LoadedObject],
    /// The files of the trees that are open, each with its path.
    pub trees: &'a [(String, FileId)],
    /// Every sealed file of the process.
    pub sealed: &'a [FileId],
    /// The folder in which an open file of the process has its number as its name.
    pub fds: &'a str,
    /// Paths of the system's own libraries that may come later.
    pub system: &'a [&'a str],
}

/// The object was there when the libraries opened, with the same file.
pub closed spec fn was_there(o: LoadedObject, at_open: Seq<LoadedObject>) -> bool {
    exists|k: int|
        0 <= k < at_open.len() && path_of(#[trigger] at_open[k]) == path_of(o) && at_open[k].1
            == o.1
}

/// The object is loaded from a tree's file, at its path.
pub closed spec fn is_in_a_tree(o: LoadedObject, trees: Seq<(String, FileId)>) -> bool {
    exists|k: int|
        0 <= k < trees.len() && encode_utf8((#[trigger] trees[k]).0@) == path_of(o) && o.1 == Some(
            trees[k].1,
        )
}

/// The object is one of the system's own that may come later.
pub closed spec fn is_of_the_system(o: LoadedObject, system: Seq<&str>) -> bool {
    exists|k: int| 0 <= k < system.len() && (#[trigger] system[k]).spec_bytes() == path_of(o)
}

/// **The object may be loaded**: it is the program itself, which has no path; it was there before;
/// it maps a sealed file and is loaded by that file's number or from its path in a tree; or it is
/// one of the system's own.
pub closed spec fn let_through(o: LoadedObject, may: MayLoad<'_>) -> bool {
    ||| path_of(o).len() == 0
    ||| was_there(o, may.at_open@)
    ||| maps_one_of(o, may.sealed@) && (lies_in(path_of(o), may.fds.spec_bytes()) || is_in_a_tree(
        o,
        may.trees@,
    ))
    ||| is_of_the_system(o, may.system@)
}

fn there_before(o: &LoadedObject, at_open: &[LoadedObject]) -> (r: bool)
    ensures
        r == was_there(*o, at_open@),
{
    let mut k: usize = 0;
    while k < at_open.len()
        invariant
            k <= at_open.len(),
            forall|h: int|
                0 <= h < k ==> !(path_of(#[trigger] at_open@[h]) == path_of(*o) && at_open@[h].1
                    == o.1),
        decreases at_open.len() - k,
    {
        if same(path(&at_open[k]), path(o)) && same_file(&at_open[k].1, &o.1) {
            assert(path_of(at_open@[k as int]) == path_of(*o));
            return true;
        }
        k += 1;
    }
    false
}

fn in_a_tree(o: &LoadedObject, trees: &[(String, FileId)]) -> (r: bool)
    ensures
        r == is_in_a_tree(*o, trees@),
{
    let mut k: usize = 0;
    while k < trees.len()
        invariant
            k <= trees.len(),
            forall|h: int|
                0 <= h < k ==> !(encode_utf8((#[trigger] trees@[h]).0@) == path_of(*o) && o.1
                    == Some(trees@[h].1)),
        decreases trees.len() - k,
    {
        let name: &str = trees[k].0.as_str();
        if same(name.as_bytes(), path(o)) && same_file(&o.1, &Some(trees[k].1)) {
            assert(encode_utf8(trees@[k as int].0@) == path_of(*o));
            return true;
        }
        k += 1;
    }
    false
}

fn of_the_system(o: &LoadedObject, system: &[&str]) -> (r: bool)
    ensures
        r == is_of_the_system(*o, system@),
{
    let mut k: usize = 0;
    while k < system.len()
        invariant
            k <= system.len(),
            forall|h: int| 0 <= h < k ==> (#[trigger] system@[h]).spec_bytes() != path_of(*o),
        decreases system.len() - k,
    {
        if same(system[k].as_bytes(), path(o)) {
            assert(system@[k as int].spec_bytes() == path_of(*o));
            return true;
        }
        k += 1;
    }
    false
}

/// **The first object that may not be loaded** (`let_through`), by its number.
pub fn first_outside(now: &[LoadedObject], may: &MayLoad<'_>) -> (r: Option<usize>)
    ensures
        match r {
            Some(i) => i < now.len() && !let_through(now@[i as int], *may),
            None => forall|i: int| 0 <= i < now.len() ==> let_through(#[trigger] now@[i], *may),
        },
{
    let mut i: usize = 0;
    while i < now.len()
        invariant
            i <= now.len(),
            forall|h: int| 0 <= h < i ==> let_through(#[trigger] now@[h], *may),
        decreases now.len() - i,
    {
        let o = &now[i];
        let n = path(o).len();
        let sealed = is_one_of(o, may.sealed) && (in_folder(path(o), may.fds.as_bytes())
            || in_a_tree(o, may.trees));
        if n != 0 && !there_before(o, may.at_open) && !sealed && !of_the_system(o, may.system) {
            return Some(i);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- the pieces of a text
/// From `a` up to `e` stands a piece of the text `t` between two bytes `sep`, or between one and an
/// end.
pub closed spec fn is_piece(t: Seq<u8>, sep: u8, a: int, e: int) -> bool {
    &&& 0 <= a <= e <= t.len()
    &&& a == 0 || t[a - 1] == sep
    &&& e == t.len() || t[e] == sep
    &&& forall|k: int| a <= k < e ==> #[trigger] t[k] != sep
}

fn piece_end(t: &[u8], sep: u8, a: usize) -> (e: usize)
    requires
        a <= t.len(),
        a == 0 || t@[a - 1] == sep,
    ensures
        is_piece(t@, sep, a as int, e as int),
{
    let mut e = a;
    while e < t.len() && t[e] != sep
        invariant
            a <= e <= t.len(),
            forall|k: int| a <= k < e ==> #[trigger] t@[k] != sep,
        decreases t.len() - e,
    {
        e += 1;
    }
    e
}

/// Of two pieces, the one that does not begin behind the first's end is the first.
proof fn lemma_next_piece(t: Seq<u8>, sep: u8, a: int, e: int, b: int, f: int)
    requires
        is_piece(t, sep, a, e) && is_piece(t, sep, b, f) && a <= b <= e,
    ensures
        b == a && f == e,
{
    if a < b {
        assert(t[b - 1] == sep);
    }
    if f < e {
        assert(t[f] != sep);
    }
    if e < f {
        assert(t[e] != sep);
    }
}

// ---------------------------------------------------------------- a path in a tree
/// A letter, a digit, or one of `.`, `_`, `+` and `-`.
pub closed spec fn is_plain(c: u8) -> bool {
    ||| 48 <= c <= 57 || 65 <= c <= 90 || 97 <= c <= 122
    ||| c == 46 || c == 95 || c == 43 || c == 45
}

/// The name of a file or a folder: of plain bytes, and neither `.` nor `..`.
pub closed spec fn is_plain_name(n: Seq<u8>) -> bool {
    &&& n.len() > 0
    &&& n != seq![46u8] && n != seq![46u8, 46u8]
    &&& forall|k: int| 0 <= k < n.len() ==> is_plain(#[trigger] n[k])
}

/// **A path that stays in its folder**: each piece between two slashes is a plain name.
pub closed spec fn stays_inside(p: Seq<u8>) -> bool {
    forall|a: int, e: int| #[trigger] is_piece(p, SLASH, a, e) ==> is_plain_name(p.subrange(a, e))
}

fn plain_name(p: &[u8], a: usize, e: usize) -> (r: bool)
    requires
        a <= e <= p.len(),
    ensures
        r == is_plain_name(p@.subrange(a as int, e as int)),
{
    let ghost n = p@.subrange(a as int, e as int);
    if e == a {
        return false;
    }
    if p[a] == 46 && (e - a == 1 || (e - a == 2 && p[a + 1] == 46)) {
        proof {
            if e - a == 1 {
                assert(n =~= seq![46u8]);
            } else {
                assert(n =~= seq![46u8, 46u8]);
            }
        }
        return false;
    }
    let mut i = a;
    while i < e
        invariant
            a <= i <= e <= p.len(),
            n == p@.subrange(a as int, e as int),
            forall|k: int| 0 <= k < i - a ==> is_plain(#[trigger] n[k]),
        decreases e - i,
    {
        let c = p[i];
        assert(c == n[i - a]);
        if !(within(48, c, 57) || within(65, c, 90) || within(97, c, 122) || c == 46 || c == 95 || c
            == 43 || c == 45) {
            assert(!is_plain(n[i - a]));
            return false;
        }
        i += 1;
    }
    proof {
        let (dot, dots) = (seq![46u8], seq![46u8, 46u8]);
        assert(n.len() == e - a && n[0] == p@[a as int]);
        assert(dot.len() == 1 && dot[0] == 46u8);
        assert(dots.len() == 2 && dots[0] == 46u8 && dots[1] == 46u8);
        if n == dot {
            assert(p@[a as int] == 46u8 && e - a == 1);
        }
        if n == dots {
            assert(n[1] == p@[a + 1]);
            assert(p@[a as int] == 46u8 && e - a == 2 && p@[a + 1] == 46u8);
        }
        assert forall|k: int| 0 <= k < n.len() implies is_plain(#[trigger] n[k]) by {
            assert(k < i - a);
        }
    }
    true
}

/// **Whether `rel` is a path that stays in its folder** (`stays_inside`).
pub fn tree_path_ok(rel: &str) -> (r: bool)
    ensures
        r == stays_inside(rel.spec_bytes()),
{
    let p = rel.as_bytes();
    let mut a: usize = 0;
    loop
        invariant
            p@ == rel.spec_bytes(),
            a <= p.len(),
            a == 0 || p@[a - 1] == SLASH,
            forall|b: int, f: int|
                b < a && #[trigger] is_piece(p@, SLASH, b, f) ==> is_plain_name(p@.subrange(b, f)),
        decreases p.len() - a,
    {
        let e = piece_end(p, SLASH, a);
        if !plain_name(p, a, e) {
            assert(is_piece(p@, SLASH, a as int, e as int));
            return false;
        }
        assert forall|b: int, f: int|
            b <= e && #[trigger] is_piece(p@, SLASH, b, f) implies is_plain_name(
            p@.subrange(b, f),
        ) by {
            if a <= b {
                lemma_next_piece(p@, SLASH, a as int, e as int, b, f);
            }
        }
        if e == p.len() {
            return true;
        }
        a = e + 1;
    }
}

// ---------------------------------------------------------------- the kernel's list of mappings
/// One mapping: its addresses, from `start` up to `end`, and its file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// Its first address.
    pub start: u64,
    /// The address behind its last.
    pub end: u64,
    /// The file.
    pub file: FileId,
}

/// The value of a digit; none for another byte. A hexadecimal one is written small.
pub closed spec fn digit(c: u8, radix: int) -> Option<int> {
    if 48 <= c <= 57 {
        Some(c - 48)
    } else if radix == 16 && 97 <= c <= 102 {
        Some(c - 87)
    } else {
        None
    }
}

/// The number that the digits from `a` up to `e` write.
pub closed spec fn value(t: Seq<u8>, a: int, e: int, radix: int) -> int
    decreases e - a,
{
    if e <= a {
        0
    } else {
        value(t, a, e - 1, radix) * radix + digit(t[e - 1], radix).unwrap_or(0)
    }
}

/// From `a` up to `e` stands the number `v`, and nothing but its digits.
#[verifier::opaque]
pub closed spec fn is_number(t: Seq<u8>, a: int, e: int, radix: int, v: int) -> bool {
    &&& 0 <= a < e <= t.len()
    &&& forall|k: int| a <= k < e ==> digit(#[trigger] t[k], radix) is Some
    &&& v == value(t, a, e, radix)
}

/// From `a` up to `e` stands a word without a space, and a space behind it.
#[verifier::opaque]
pub closed spec fn is_word(t: Seq<u8>, a: int, e: int) -> bool {
    0 <= a <= e < t.len() && t[e] == 32u8 && forall|k: int| a <= k < e ==> #[trigger] t[k] != 32u8
}

/// glibc's `makedev`: the number of the device `major:minor`, as `st_dev` has it.
pub closed spec fn device(major: u64, minor: u64) -> u64 {
    ((major & 0xffff_f000) << 32) | ((major & 0xfff) << 8) | ((minor & 0xffff_ff00) << 12) | (minor
        & 0xff)
}

/// The numbers of the device, and where the parts of a line end.
pub ghost struct LineParts {
    /// The device's first number.
    pub major: u64,
    /// Its second.
    pub minor: u64,
    /// Where the first address ends.
    pub a: int,
    /// Where the second does.
    pub b: int,
    /// Where the rights do.
    pub c: int,
    /// Where the offset does.
    pub d: int,
    /// Where the device's first number does.
    pub e: int,
    /// Where its second does.
    pub f: int,
    /// Where the inode does.
    pub g: int,
}

/// **The line `l` says the mapping `m`** (`proc(5)`): `start-end rights offset major:minor inode`,
/// and the path behind a space. The path is not read.
pub closed spec fn says_by(l: Seq<u8>, m: Mapping, p: LineParts) -> bool {
    let LineParts { a, b, c, d, e, f, g, .. } = p;
    &&& is_number(l, 0, a, 16, m.start as int) && a < l.len() && l[a] == 45u8
    &&& is_number(l, a + 1, b, 16, m.end as int) && b < l.len() && l[b] == 32u8
    &&& is_word(l, b + 1, c) && is_word(l, c + 1, d)
    &&& is_number(l, d + 1, e, 16, p.major as int) && e < l.len() && l[e] == 58u8
    &&& is_number(l, e + 1, f, 16, p.minor as int) && f < l.len() && l[f] == 32u8
    &&& is_number(l, f + 1, g, 10, m.file.1 as int) && (g < l.len() ==> l[g] == 32u8)
    &&& m.file.0 == device(p.major, p.minor)
}

/// Some parts of the line say the mapping.
#[verifier::opaque]
pub closed spec fn says(l: Seq<u8>, m: Mapping) -> bool {
    exists|p: LineParts| says_by(l, m, p)
}

/// A line of the list `t` says the mapping.
pub closed spec fn lists(t: Seq<u8>, m: Mapping) -> bool {
    exists|a: int, e: int| #[trigger] is_piece(t, 10u8, a, e) && says(t.subrange(a, e), m)
}

spec fn radix_of(hexadecimal: bool) -> int {
    if hexadecimal {
        16
    } else {
        10
    }
}

fn digit_of(c: u8, hexadecimal: bool) -> (r: Option<u64>)
    ensures
        match r {
            Some(d) => digit(c, radix_of(hexadecimal)) == Some(d as int) && d < 16 && (!hexadecimal
                ==> d < 10),
            None => digit(c, radix_of(hexadecimal)) is None,
        },
{
    if within(48, c, 57) {
        Some((c - 48) as u64)
    } else if hexadecimal && within(97, c, 102) {
        Some((c - 87) as u64)
    } else {
        None
    }
}

/// The number that begins at `a`, and where it ends; none where no digit stands, or for one past 64
/// bits.
fn number(t: &[u8], a: usize, hexadecimal: bool) -> (r: Option<(u64, usize)>)
    requires
        a <= t.len(),
    ensures
        r matches Some((v, e)) ==> e <= t.len() && is_number(
            t@,
            a as int,
            e as int,
            radix_of(hexadecimal),
            v as int,
        ),
{
    reveal(is_number);
    let mut v: u64 = 0;
    let mut i = a;
    while i < t.len()
        invariant
            a <= i <= t.len(),
            v == value(t@, a as int, i as int, radix_of(hexadecimal)),
            forall|k: int| a <= k < i ==> digit(#[trigger] t@[k], radix_of(hexadecimal)) is Some,
        decreases t.len() - i,
    {
        let Some(d) = digit_of(t[i], hexadecimal) else {
            break;
        };
        let most = if hexadecimal {
            0x0fff_ffff_ffff_ffffu64
        } else {
            1_844_674_407_370_955_161u64
        };
        if v > most || (v == most && !hexadecimal && d > 5) {
            return None;
        }
        v =
        if hexadecimal {
            v * 16 + d
        } else {
            v * 10 + d
        };
        i += 1;
    }
    if i == a {
        None
    } else {
        Some((v, i))
    }
}

fn word(t: &[u8], a: usize) -> (r: Option<usize>)
    requires
        a <= t.len(),
    ensures
        r matches Some(e) ==> e < t.len() && is_word(t@, a as int, e as int),
{
    let mut e = a;
    while e < t.len()
        invariant
            a <= e <= t.len(),
            forall|k: int| a <= k < e ==> #[trigger] t@[k] != 32u8,
        decreases t.len() - e,
    {
        if t[e] == 32 {
            reveal(is_word);
            return Some(e);
        }
        e += 1;
    }
    None
}

fn device_number(major: u64, minor: u64) -> (r: u64)
    ensures
        r == device(major, minor),
{
    ((major & 0xffff_f000) << 32) | ((major & 0xfff) << 8) | ((minor & 0xffff_ff00) << 12) | (minor
        & 0xff)
}

fn is_at(t: &[u8], i: usize, c: u8) -> (r: bool)
    ensures
        r == (i < t.len() && t@[i as int] == c),
{
    i < t.len() && t[i] == c
}

fn mapping(l: &[u8]) -> (r: Option<Mapping>)
    ensures
        r matches Some(m) ==> says(l@, m),
{
    let (start, a) = number(l, 0, true)?;
    if !is_at(l, a, 45) {
        return None;
    }
    let (end, b) = number(l, a + 1, true)?;
    if !is_at(l, b, 32) {
        return None;
    }
    let c = word(l, b + 1)?;
    let d = word(l, c + 1)?;
    let (major, e) = number(l, d + 1, true)?;
    if !is_at(l, e, 58) {
        return None;
    }
    let (minor, f) = number(l, e + 1, true)?;
    if !is_at(l, f, 32) {
        return None;
    }
    let (inode, g) = number(l, f + 1, false)?;
    if g < l.len() && l[g] != 32 {
        return None;
    }
    let m = Mapping { start, end, file: (device_number(major, minor), inode) };
    proof {
        let p = LineParts {
            major,
            minor,
            a: a as int,
            b: b as int,
            c: c as int,
            d: d as int,
            e: e as int,
            f: f as int,
            g: g as int,
        };
        assert(says_by(l@, m, p));
        reveal(says);
    }
    Some(m)
}

/// One of the mappings is what the line says.
pub closed spec fn is_read(l: Seq<u8>, all: Seq<Mapping>) -> bool {
    exists|j: int| 0 <= j < all.len() && says(l, #[trigger] all[j])
}

/// Each line of the list `t` that begins before `a`, and is not empty, is read.
#[verifier::opaque]
pub closed spec fn read_before(t: Seq<u8>, all: Seq<Mapping>, a: int) -> bool {
    forall|b: int, f: int|
        b < f && b < a && #[trigger] is_piece(t, 10u8, b, f) ==> is_read(t.subrange(b, f), all)
}

proof fn lemma_read_on(t: Seq<u8>, before: Seq<Mapping>, all: Seq<Mapping>, a: int, e: int)
    requires
        read_before(t, before, a),
        is_piece(t, 10u8, a, e),
        before.is_prefix_of(all),
        a < e ==> is_read(t.subrange(a, e), all),
    ensures
        read_before(t, all, e + 1),
{
    reveal(read_before);
    assert forall|b: int, f: int|
        b < f && b < e + 1 && #[trigger] is_piece(t, 10u8, b, f) implies is_read(
        t.subrange(b, f),
        all,
    ) by {
        if a <= b {
            lemma_next_piece(t, 10u8, a, e, b, f);
        } else {
            let j = choose|j: int|
                0 <= j < before.len() && says(t.subrange(b, f), #[trigger] before[j]);
            assert(all[j] == before[j]);
        }
    }
}

/// **Every mapping of the kernel's list `t`** (`/proc/self/maps`), or none if a line is not in the
/// kernel's form. An empty line says nothing.
pub fn mappings(t: &[u8]) -> (r: Option<Vec<Mapping>>)
    ensures
        r matches Some(all) ==> {
            &&& forall|j: int| 0 <= j < all@.len() ==> lists(t@, #[trigger] all@[j])
            &&& read_before(t@, all@, t.len() + 1)
        },
{
    let mut all: Vec<Mapping> = Vec::new();
    let mut a: usize = 0;
    assert(read_before(t@, all@, 0)) by {
        reveal(read_before);
    }
    loop
        invariant
            a <= t.len(),
            a == 0 || t@[a - 1] == 10u8,
            forall|j: int| 0 <= j < all@.len() ==> lists(t@, #[trigger] all@[j]),
            read_before(t@, all@, a as int),
        decreases t.len() - a,
    {
        let e = piece_end(t, 10, a);
        let ghost before = all@;
        if a < e {
            let m = mapping(slice_subrange(t, a, e))?;
            all.push(m);
            assert(is_piece(t@, 10u8, a as int, e as int));
            assert(lists(t@, m));
            assert(all@[before.len() as int] == m);
        }
        proof {
            lemma_read_on(t@, before, all@, a as int, e as int);
        }
        if e == t.len() {
            return Some(all);
        }
        a = e + 1;
    }
}

/// **The file mapped at `address`**, by the list `t`; none where no line has the address, or a line
/// is not in the kernel's form.
pub fn mapped_id(t: &[u8], address: u64) -> (r: Option<FileId>)
    ensures
        r matches Some(id) ==> exists|m: Mapping| #[trigger]
            lists(t@, m) && m.start <= address < m.end && m.file == id,
{
    let all = mappings(t)?;
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all.len(),
            forall|j: int| 0 <= j < all@.len() ==> lists(t@, #[trigger] all@[j]),
        decreases all.len() - i,
    {
        let m = all[i];
        if m.start <= address && address < m.end {
            assert(lists(t@, m));
            return Some(m.file);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- the loader's variables
/// **The entry `l` of the environment gives the variable `v`**: its name up to the first `=`, its
/// value behind it; without one, all is its name and it has no value.
pub closed spec fn gives(l: Seq<u8>, v: EnvVar) -> bool {
    ||| exists|c: int|
        {
            &&& 0 <= c < l.len() && #[trigger] l[c] == 61u8
            &&& forall|k: int| 0 <= k < c ==> #[trigger] l[k] != 61u8
            &&& v.name.0@ == l.subrange(0, c) && v.value.0@ == l.subrange(c + 1, l.len() as int)
        }
    ||| !l.contains(61u8) && v.name.0@ == l && v.value.0@.len() == 0
}

fn variable(l: &[u8]) -> (r: EnvVar)
    ensures
        gives(l@, r),
{
    let mut c: usize = 0;
    while c < l.len()
        invariant
            c <= l.len(),
            forall|k: int| 0 <= k < c ==> #[trigger] l@[k] != 61u8,
        decreases l.len() - c,
    {
        if l[c] == 61 {
            return EnvVar::of(slice_subrange(l, 0, c), slice_subrange(l, c + 1, l.len()));
        }
        c += 1;
    }
    EnvVar::of(l, slice_subrange(l, 0, 0))
}

/// One of the variables is what the entry gives.
pub closed spec fn is_given(l: Seq<u8>, all: Seq<EnvVar>) -> bool {
    exists|j: int| 0 <= j < all.len() && gives(l, #[trigger] all[j])
}

/// Each entry of `raw` that begins before `a`, and is not empty, gives one of the variables.
#[verifier::opaque]
pub closed spec fn given_before(raw: Seq<u8>, all: Seq<EnvVar>, a: int) -> bool {
    forall|b: int, f: int|
        b < f && b < a && #[trigger] is_piece(raw, 0u8, b, f) ==> is_given(raw.subrange(b, f), all)
}

proof fn lemma_given_on(raw: Seq<u8>, before: Seq<EnvVar>, all: Seq<EnvVar>, a: int, e: int)
    requires
        given_before(raw, before, a),
        is_piece(raw, 0u8, a, e),
        before.is_prefix_of(all),
        a < e ==> is_given(raw.subrange(a, e), all),
    ensures
        given_before(raw, all, e + 1),
{
    reveal(given_before);
    assert forall|b: int, f: int|
        b < f && b < e + 1 && #[trigger] is_piece(raw, 0u8, b, f) implies is_given(
        raw.subrange(b, f),
        all,
    ) by {
        if a <= b {
            lemma_next_piece(raw, 0u8, a, e, b, f);
        } else {
            let j = choose|j: int|
                0 <= j < before.len() && gives(raw.subrange(b, f), #[trigger] before[j]);
            assert(all[j] == before[j]);
        }
    }
}

/// **The variables of an environment as the kernel keeps it** (`/proc/self/environ`): one for each
/// entry that is not empty, between two zero bytes.
pub fn env_lines(raw: &[u8]) -> (r: Vec<EnvVar>)
    ensures
        given_before(raw@, r@, raw.len() + 1),
{
    let mut all: Vec<EnvVar> = Vec::new();
    let mut a: usize = 0;
    assert(given_before(raw@, all@, 0)) by {
        reveal(given_before);
    }
    loop
        invariant
            a <= raw.len(),
            a == 0 || raw@[a - 1] == 0u8,
            given_before(raw@, all@, a as int),
        decreases raw.len() - a,
    {
        let e = piece_end(raw, 0, a);
        let ghost before = all@;
        if a < e {
            all.push(variable(slice_subrange(raw, a, e)));
            assert(gives(raw@.subrange(a as int, e as int), all@[before.len() as int]));
        }
        proof {
            lemma_given_on(raw@, before, all@, a as int, e as int);
        }
        if e == raw.len() {
            return all;
        }
        a = e + 1;
    }
}

/// The variable `v` has this name, and a value.
pub closed spec fn sets(v: EnvVar, name: &str) -> bool {
    v.name.0@ == name.spec_bytes() && v.value.0@.len() > 0
}

/// **The first of `names` that one of `vars` sets**, by its number. An empty value sets nothing:
/// the loader does not read it.
pub fn first_set(vars: &[EnvVar], names: &[&str]) -> (r: Option<usize>)
    ensures
        match r {
            Some(k) => k < names.len() && exists|i: int|
                0 <= i < vars.len() && sets(#[trigger] vars@[i], names@[k as int]),
            None => forall|i: int, k: int|
                0 <= i < vars.len() && 0 <= k < names.len() ==> !sets(
                    #[trigger] vars@[i],
                    #[trigger] names@[k],
                ),
        },
{
    let mut k: usize = 0;
    while k < names.len()
        invariant
            k <= names.len(),
            forall|i: int, h: int|
                0 <= i < vars.len() && 0 <= h < k ==> !sets(
                    #[trigger] vars@[i],
                    #[trigger] names@[h],
                ),
        decreases names.len() - k,
    {
        let mut i: usize = 0;
        while i < vars.len()
            invariant
                i <= vars.len(),
                k < names.len(),
                forall|h: int| 0 <= h < i ==> !sets(#[trigger] vars@[h], names@[k as int]),
            decreases vars.len() - i,
        {
            if !vars[i].value.0.is_empty() && same(vars[i].name.0.as_slice(), names[k].as_bytes()) {
                assert(sets(vars@[i as int], names@[k as int]));
                return Some(k);
            }
            i += 1;
        }
        k += 1;
    }
    None
}

} // verus!
