# Releasing Coral

Two commands. The first stages a release on your machine and writes nowhere else. The second copies it to the public repository and uploads its crates, and does nothing without your go.
Both take only what one commit of main holds. In the public repository the same two commands make the next release; there is no copy to make there.

## 1. Stage

```
git worktree add --detach ../release <commit of main> && cd ../release/coral
python3 tools/release_prepare.py --commit <commit, 40 digits> --owner <crates.io login> --out <a new folder outside of any git repository>
```

It needs Python 3.11.4 or later, git, cargo and Verus. It ends with a digest, the SHA-256 of `manifest.json` in the new folder. Or it ends with a reason; then cure that and stage into another folder.
A staged folder is never written over, and a folder without a manifest is not a release.

Where some crates of this version are on crates.io already, uploaded by hand or by a release that was staged before, name them: `--published FILE`, with a line `<sha256> <name>-<version>.crate` for each.
Their published files are staged in place of new ones, if they hold what the commit holds. A crate that is there and not on the list stops the preparation.

It checks:

- the source is a commit of main, and the checkout stands at it without a change;
- the public tree is that commit's, but for the files that `release/not-public.toml` leaves out and the pages that carry a generated table. The manifest lists both;
- no private host name, path, address, link, mail address or key is in the tree, in an archive or in the commit's text. `search.tsv` says what was read, file by file;
- each crate has its licence, description and readme, one version, and no name or version that crates.io has from somebody else or with other bytes;
- each crate builds from its archive, and the outside crates of `tests/external` build, pass their tests and prove against the archives;
- each crate from outside is on the index with the bytes that were built against.

What the GPUs compared, and where that stands, is in the manifest under `gpu_evidence`. It is told and is no check.

Read before you go on: `changes.tsv` (what is added, changed and **deleted** in the public repository), and in `manifest.json` the commit's author and message.

## 2. Release

Print the steps. Nothing is done:

```
python3 tools/release_run.py <folder>/manifest.json --digest <digest>
```

Then, from the same checkout, stage by stage:

```
export RELEASE_BY=<your login>
python3 tools/release_run.py <folder>/manifest.json --digest <digest> --copy --live
python3 tools/release_run.py <folder>/manifest.json --digest <digest> --upload --live
```

Each live run asks you to type the go. Without a terminal, `--go FILE` names a file with the one line `release <version> <digest>`; only who may give the go writes it.

By hand, between the two: make the repository public. The uploads stop while a stranger cannot read it, for every crate's page links there.

What you need:

- for `--copy`, a git login that may push to the public repository;
- for `--upload`, a crates.io login that owns every crate that exists already, a confirmed mail address there, and its token in `CARGO_REGISTRY_TOKEN`. The token has to allow new crates and new versions. Take it back afterwards.

If somebody else uploads crates of the same version meanwhile, name their list here too: `--published FILE`. It is read anew at each crate, and one that came in between counts as done if it holds what the
staged archive holds.

Before each step the command holds the source, every staged byte, the public main and the registry against the manifest, and stops at a difference. The copy is a plain step forward, never forced. Each upload is
the staged file itself, and the next one waits until the index shows its checksum. First comes all that `coral-sdk` needs, then `coral-sdk`, then the same for `coral-std`, then the rest.

**It takes hours.** crates.io takes 5 new names at once and then one every 10 minutes, so 60 new names take about 9 hours. For new versions of known crates it is 30 at once, then one a minute. The command waits by
itself and prints when each group will be there. Until it ends, leave the checkout and the staged folder as they are. The public main may go on, but the
release's commit has to stay in its history.

## When it stops

Do what its last line says and start the same command again. What is there with the manifest's checksum is passed over; nothing is sent twice blindly. `release.log` in the staged folder says what was done.

| It says | Do |
|---|---|
| the destination moved on | the public main changed before the copy: stage anew |
| the release's commit is not in its history | the copy was not made, or the public main was put back or written anew; its owner decides |
| the registry refused | put right what it names, mostly the login or the owner; then the same command |
| the registry does not have it | look at the crate's page; if it is not there, the same command sends it once more |
| its index does not show it | wait, then the same command |
| other bytes | a version cannot be replaced: raise the version and stage anew |

## What cannot be undone

- **An uploaded version stays.** It can be yanked, so that nobody newly depends on it, but not deleted, changed or used again.
- **A new name is taken** by the login that uploads it.
- **What was public may have been read.** A later commit does not take it back.
