### The target `h100-deepseek-v2-drafter`: DeepSeek-V2-Lite with a draft head from another checkpoint, on one H100

This is the model of [`h100-deepseek-v2`](05k-target-h100-deepseek-v2.md) on one H100, from the same weights, with a small network beside it that proposes tokens. What that page says of the weights, the experts, the kernels, the attention and
wrong numbers holds here too. This page says what differs.

**In short.** *Claimed and proved:* what holds of every served target. A draft token never becomes a token of an answer because it was proposed; the model itself gives each token that a client is told.
*Only tested:* that its kernels calculate right. Its tokens and its speed were measured in servers of commit `cc3945526054` (below), which was joined with a later `main` after it; the 294 contracts of the head's passes and the 84 kernel files are the same in both.
*Not done:* no captured graph of it was compared with its launches. The kernels of the head's passes were asked for their own memory with texts of up to 844 tokens and not with a long one, and no wrong address was planted there. Every server and check of that day copied a step's uploads by the driver's one call for many copies,
which gave wrong bytes elsewhere ([what is trusted](50-trust.md)). The server of this commit makes a call for each copy; no start of it was played on a card, and what that costs in time was not measured.
The model's own steps have since got three joins of small launches ([the plain target's page](05k-target-h100-deepseek-v2.md)), so their plans and kernel files are not those of `cc3945526054`. No server with the head was played with them on a card. The passes of the head are the same.

**What it does.** After each step the draft head proposes two draft tokens for every request that generates. The model's next step runs the request's last token and those draft tokens together, each in
a batch token of its own, and the model's own scores say which stand: those before the first that does not match are accepted, and the model's own token follows them. A rejected draft token costs time and no token.

- **Two sources of draft tokens.** Each request's own prompt and answer are searched first, and no other request's answer, which `h100-deepseek-v2` searches too. Behind a match of four tokens or more the request takes up to five draft tokens from there; behind a shorter one, or none, the
  draft head's two. Never both in one step. If every running request has its draft tokens from its text, the head proposes nothing and only keeps its cached positions.
- **The draft head is other people's work.** It is one layer of an EAGLE network of the first form, `EAGLE-DeepSeek-V2-Lite-Chat-v2` by Momorami on Hugging Face at `14ca7759e1ae4e7cd436e0b2f4ce36c0f7a5b8ca`, under Apache-2.0 by the tag of its page; the repository has no licence
  file. It is published without its code, which is EAGLE's (by SafeAILab on GitHub, at `cb7e0841`, Apache-2.0). It is not in this repository. `tools/drafters/make_drafter.py` makes `drafter.safetensors` from the published file. It leaves out the file's copy of the
  model's table of tokens, once each of its 209,715,200 numbers was held equal to the model's.
- **The served checkpoint** is the model's folder with that file in it, and with the head's settings under `drafter` in `config.json`. `coral pin` writes the digest of each file down, and a start checks them. Nobody checks that `drafter.safetensors`
  was made rightly: a wrong one costs draft tokens, and so time, and no token of an answer.
- **It attends to the last 512 tokens** of a request and no farther. Its authors' code attends to the whole text, but there it proposes worse than a search of the text alone. Counted with the exact model along 575 recorded answers of 88 coding sessions, up to five
  draft tokens a step beside that search: 2.81 tokens a step with 256, 2.82 with 512, with 1,024 and with 2,048, 2.47 with the whole text, and 2.22 without the head.
- **Two draft tokens and not three:** on the same answers one to five give 2.38, 2.65, 2.77, 2.82 and 2.85 tokens a step, and each costs a pass.
- **At a page's border it sees token 0,** as [Llama's draft head](05k-target-mi210-drafter.md) does. The kept row for the last token of a page of 16 is made with token 0 in the place of the next one, for a later request may use the page with another text behind it. The first draft token there comes from a pass
  that is given the real token. On 20 chats the kept row cost 1.4 % of the head's right draft tokens.
- **Step plans:** the step sizes of `h100-deepseek-v2`. Behind each of them stand two plans of the draft head: one that keeps its cached positions and makes two draft tokens, and one that only keeps them, for a step after which no request wants a draft token of it.
- **A small line of prompts waits a little** here too, by [the rule of `h100-deepseek-v2`](05k-target-h100-deepseek-v2.md): up to three steps of answers while 12 requests or more write. No server with the draft head was played with it on a card.
- **Its cached positions** take 8,192 bytes a token in the pages that requests share, beside the model's 31,104, so a card holds fewer pages than without it. They stay on the card when their page goes to host memory, and are not there when it comes back: behind such a page the head sees
  only the tokens that come after it. That costs right draft tokens, how many is not known, and no token of an answer.
- **What other requests change of an answer:** as on the other page. Whether a draft token was submitted also decides in which step a token is calculated, so the last digits of its scores can differ from the plain server's, and by them now and then a token.
- **Kernels beside the plain target's:** four small ones of this project (`draft_head_input_bf16`, `turn_rows_bf16`, `add_rows_bf16` and `first_largest_bf16`), and builds that other targets serve, among them vLLM's attention with a request's keys in parts, over the last 512.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | Its step plans and the head's may run as captured graphs, as the plain target's do. None of them was compared with its launches run one at a time. |
| `kernel-contracts` | On 29 December 2026 the four small kernels and the reader of the table of angles were right in every number at 1 to 16,384 rows on an H100. The launches of the passes stand under 294 contracts, and none of these is shared with the model's steps. That day each of them was asked of an H100 (driver 580.196.07, the kernel tester built at `cc3945526054`), behind a step in which it stands, whether its kernels write where they may not or read what nobody wrote: no fault. A launch left out and bytes changed on purpose were seen. *Not asked:* a wrong address, for none was planted; a long text, for the longest beside them had 844 tokens, where a request may have 163,840; what a kernel reads in a GPU's local memory before it wrote there; and the numbers and the captured graphs of the passes. Its launches of NVIDIA's matrix library are believed as on the plain target's page. |
| `device-runs` | Three starts on an H100 each of the program of `cc3945526054`, no test build, 29 December 2026. One answered 20 chats, one at a time: 3,769 draft passes. Two played recorded sessions with 24 and with 32 users, 575 questions each: 24,052 passes. None was refused, and no row had a number that is not finite. |
| `pdl-wait-first` | The attention of its passes (`fa3_fwd_hd128_bf16_paged_split_causal_m64`) and the join of a request's parts (`fa3_combine_bf16_k128_s32`) have the instruction, beside the kernels of the model that the plain target's page names. Read from the machine code of the 84 kernel files that the server opens: no other kernel of the passes has it. NVIDIA's matrix library brings its own for the 19 products of a pass, and nobody looked into those. Every start of the row above came to its end. |

**Its draft tokens are its authors'.** The program of `cc3945526054` answered 20 chats (7,172 tokens, made-up questions and public licence texts). The authors' code, run on the same answers and given what the server gives the head, token 0 at the pages' ends among it, has as many right draft tokens to within a hundredth: the server's are
0.994 times its at the 3,303 steps at which the head was asked in the middle of a page, where 0.97 was wanted before the run, and 1.009 times at the 232 steps where a page ends, where 0.90 was wanted.

**What was asked without a card.**
- On a pretend H100 the whole server answered with the model's own tokens in every chat, both with a head that is always right (3,060 of 3,060 draft tokens accepted) and with one that is always wrong (none). Three wrong wirings and four faults of a start were each seen.
- The head's graph against its authors' step: 30 of 30 draft tokens the same.
- The plan verifier takes every plan of it, as a start gives them, and each kernel is a declared one.

**The time that the head adds behind a step,** measured on one H100 with short texts: 0.680, 0.708, 0.712, 0.722 and 0.735 ms for 1, 8, 16, 24 and 32 requests, two draft tokens and the kept positions together.

**Its tokens,** in those two starts under load beside two of the plain target of the same commit, each against the exact model's scores, the same 60 questions of 24 and 32 users in all four: 39,745 tokens with the head and 41,936 without. More than 1 under the exact model's best stood 7 and 15, 0.18 and 0.36 in a thousand, a difference of 0.18 in the head's favour with an error of 0.11. More than 0.25 under it stood 4.14 and 4.72 in a thousand, a difference of 0.58 with an error of 0.52. No answer was harmed. In a load of the same questions with a build before it, `17c961f6`, both counts leaned the other way; the two loads together are level, 0.24 and 0.29 in a thousand and 4.69 and 4.66. Answers that go round in circles or were cut at the longest length were judged whole, 20 with the head and 17 without; none failed. Of all tokens 67 and 66 % were accepted draft tokens. Not judged: loads under 24 users, and prompts over 15,000 tokens but for the answers that go round.

**Its speed beside the plain target,** MEASURED on 29 December 2026, both of commit `cc3945526054`, one H100 each, recorded sessions, two rounds with the cards changed over, by a rule written before:

| Users | Questions | Whole answers, the seconds of all added up | Question by question | First token, mean |
| --- | --- | --- | --- | --- |
| 24 | 277 | 1.15 (1.14 and 1.17) | 1.10 (1.09 and 1.11) | 0.99 (1.00 and 0.99) |
| 32 | 298 | 1.12 (1.10 and 1.13) | 1.06 (1.06 and 1.06) | 0.98 (0.95 and 1.02) |

Over 1 the head is the quicker one. Against it: the first token came 1 and 2 % later on the mean, and 5 % later in one of the two rounds with 32 users. Answers were compared to the length of the shortest of the four. With the head a request took 2.69 and 2.67 tokens a step for 2.09 and 1.98. Fewer than 24 users were not measured. The card had 76,571 pages with the head and 97,329 without, and at the most 24,476 were held at once, so a load that fills the card was not measured. No page went to host memory or came back, so what such a page costs the head is not in it.

**This target was not compared with vLLM.**
