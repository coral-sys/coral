# hw: is a server right on the TPU chips?

These scripts start a server on eight TPU v5e chips, ask it over HTTP, stop it, and judge every word that it gave. Start with `serve/serve_words.sh` for a quick answer and `evidence/llama.sh` for all of it.
They are tests and prove nothing: they say what was seen in one run. They need the chips, `libtpu.so` 0.0.55 and a Python with the JAX that `../env/requirements.txt` pins.

    export L55=<path of libtpu.so> PY=<that python> TARGET=<the word for serve> PROGRAMS=<folder of the programs in BUILD>
    serve/serve_words.sh BUILD MODEL OUT                          # minutes: the reference's prompts, a long one, the stop while a request runs
    evidence/llama.sh --controls --env keep BUILD MODEL OUT       # a quarter of an hour: the table below

BUILD is the server's folder with `reference-llama31-8b.json` (made by `llama_step.py words --reference FILE`), MODEL the whole checkpoint, OUT a folder for the logs, a new one for `llama.sh`.

**How a word is judged.** A plain forward in JAX, without kept state, reads the same text. A word is right if it is the best one there or at most 0.5 behind it, which is about the 99 % point of how far two right runs move apart.
`evidence/verdict.py` says how many words may lie further, and prints each. A part that did not run is a failure, never silent; every line says N of M.

| File | What it shows | How it can fail |
| --- | --- | --- |
| `serve/serve_words.sh` | a server's words are right, and it stops with rc 0 while a request runs | `--plant` exchanges two layers' weights: the verdict has to be FAIL |
| `serve/ask.py`, `serve/own.py` | the reference's prompts one by one, at once, a long one, one that is too long | `serve/test_serve_scripts.py` plants a wrong word, a short answer, a dead server |
| `serve/speed.py`, `serve/load.py` | the time of a word, and words a second under a steady load; they judge no word | an answer that is not whole |
| `evidence/llama.sh` parts `server`, `together`, `many` | prompts, 32 requests at once, 25,000 words of real text | `--controls`: a server with two layers' weights exchanged |
| part `prefix` | kept pages are really used again, and the words are those of a fresh server | a counter that did not move, a word that is off |
| part `leave` | a client that hangs up changes nobody's words, and its pages come back | pages that stay held |
| part `put-off` | all pages in use: a request is put off or waits, and goes on with the right words | `--controls`: its words from there on, one position early |
| part `refusals`, by its name alone | a start with a foreign variable round `libtpu` ends before the library is opened | a start that goes on |
| part `bytes`, by its name alone | what the server's loader put on each chip, read back and held against the checkpoint | the next chip's slice in place of three weights |
| `llama_step.py` | the plain forward of Llama and its judge; `spread` measures the 0.5 | `judge --plant` changes one word |

`evidence/test_llama.sh` and `evidence/test_evidence.py` try all of this against a made-up server with planted faults, without a chip; `evidence/test_judge.py` tries the judge on eight simulated ones.
Not shown by any of it: a sampler with a temperature, and Llama's words against f32.
