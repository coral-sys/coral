# Measured speed of Llama 3.1 8B on MI210s

The claim says nothing of speed. Over vLLM 0.34.0 everywhere, 1.00 is level, more is better. Gemma 3 27B's numbers are in `engines/gemma3/mi210/SPEED.md`.

## Two MI210s, recorded coding sessions, 29 December 2026

**On this load Coral's main (396f680f) is faster than vLLM 0.34.0 with 1, 3, 8, 12, 24 and 32 users.** Both servers speculate. vLLM's runs are saved ones on the same questions, of 29 December at 1 and 3 users, of 28 December from 8 on.

What is not won, or not known:

- **1 user is the smallest lead:** 1.145 times the tokens a second, at least 1.02. Pauses of the users fill over half of the time at 1 and 3 users, alike for both servers, and thin this lead.
- **1 and 3 users stand on one run a side on one machine.** Their ten sets are not wholly apart: 44 of their 80 code repositories stand in more than one.
- **At 3 users one of the ten sets holds an answer of vLLM's in a circle.** Without it it is 1.289 (1.205 to 1.374), at least 1.14.
- **Part of the slow first tokens come later than vLLM's:** nine of ten are there after 5.7 s at 24 users, vLLM's after 4.4, at 32 after 8.4 and 5.5. Further out Coral's are sooner: 95 of 100 after 12.4 and 16.4 s, 16.5 and 20.0. Most of Coral's over 5 s were asked in a run's first 30 s, when all come at once. Short questions waiting over 3 s: 4.2 a run for vLLM's 3.2 at 32 users, no more than vLLM's below.
- **vLLM had not its best settings:** some were found later. At 32 users they are worth 1.046 to it, which the doubt there holds; at 3 and 12 nothing; at 1, 8 and 24 nobody compared them. Beside them, on questions that Coral was tuned on, Coral had 1.290, 1.452 and 1.410 times the tokens a second at 3, 12 and 32 users; at 32 the first token was not shown to be earlier.
- **By each run's own p50 and p90, as the [bar](../../../docs/development.md#the-performance-bar) has it,** all six loads are over 1.00 too: first token 1.42 to 1.68, time per output token 1.34 to 1.83 and 1.45 to 1.93.
- **The questions are not new to Coral:** earlier builds played them. Nothing was tuned on them. Over the release candidate 487dcd66, judged on them the same morning, main has 1.00 to 1.03 times the tokens a second, and its first token comes no sooner (0.975 at 8 users).

Ten sets of questions at 1 and 3 users, one run a side on each; from 8 on four, two runs of Coral and one of vLLM on each. Geometric mean and bounds, 98 of 100 to each side:

| Users at once | Tokens a second | At least | Whole request | Time a token | First token, question by question | Mean first token, s, Coral and vLLM |
|---|---|---|---|---|---|---|
| 1 | 1.145 (1.085 to 1.177) | 1.02 | 1.489 (1.348 to 1.553) | 1.385 (1.230 to 1.453) | 1.521 (1.384 to 1.600) | 0.42, 0.70 |
| 3 | 1.290 (1.220 to 1.364) | 1.14 | 1.743 (1.677 to 1.811) | 1.786 (1.691 to 1.885) | 1.551 (1.497 to 1.607) | 0.54, 0.90 |
| 8 | 1.344 (1.275 to 1.394) | 1.23 | 1.605 (1.398 to 1.777) | 1.649 (1.388 to 1.873) | 1.413 (1.318 to 1.473) | 0.59, 0.86 |
| 12 | 1.407 (1.291 to 1.522) | 1.25 | 1.672 (1.587 to 1.733) | 1.713 (1.603 to 1.793) | 1.487 (1.355 to 1.611) | 1.12, 1.75 |
| 24 | 1.488 (1.435 to 1.542) | 1.39 | 1.621 (1.504 to 1.746) | 1.720 (1.629 to 1.815) | 1.417 (1.254 to 1.600) | 1.97, 2.68 |
| 32 | 1.485 (1.432 to 1.534) | 1.34 | 1.576 (1.529 to 1.608) | 1.707 (1.632 to 1.764) | 1.327 (1.212 to 1.443) | 2.60, 3.14 |

"At least" is the lower bound with a doubt taken off, for vLLM ran in another hour on other machines of the kind: 4 %, measured on one program hours apart, 8.6 % at 32 users; at 1 and 3 users 6.1 %, for a setting not compared and the other hour.

- **Tokens a second** is of the tokens that both servers said to the same question, over the time that they took while every user waits for an answer or reads one. It decides; a server is called faster if the lower bound is over 1.00 with the doubt taken off and no other column is behind.
- **The load:** runs of public software agents (nebius/SWE-rebench-openhands-trajectories, CC BY 4.0), chats that fit 32,768 tokens; lengths, pauses and shared beginnings of recorded coding sessions (TraceLab v0.0.1). 112 to 424 questions a pair at 8 users and more, 43 to 86 at 3, 18 to 57 at 1. Both servers get the recorded talk word for word and no answer's length; an answer ends by itself, or the client hangs up at 2,048 tokens or where it goes round in a circle.
- **vLLM's settings**, each tried on other sessions of the same kind: 2 draft tokens from the text (`suffix`), at 1 and 3 users 5 while one answer runs alone, steps of 8,192 tokens, recorded steps for 8, 16, 24 and 32 requests, 0.96 of the cards' memory, and a file of this project by which RCCL adds up between the cards. That made it 1.35 times as fast at 12 users as with nothing set.
- **Form:** from 8 users on, two runs of Coral beside each other on a node, each on two cards. At 1 and 3 one. Rule, questions, program and vLLM's saved runs were sealed before the first play, and a second reader found every number again from the raw records by a program of their own.
- **Answers:** 65 or 66 % of a load's are the same on both servers to the last token. Held against the exact model, 488 answers a side: none of 93,309 tokens of Coral's lies more than 1 under the best one, and none of vLLM's 89,957; all 193 answers that circled or were cut are the exact model's too. Both found again all that the chats had said before. Coral wrote 0.99 to 1.09 times as many tokens, within chance.
- **What ran:** main at 396f680fc0810bc973ee07bee8f3703ac156772a, program SHA-256 `363311352a3e861baad441d984319573547eed42009e3d5b15751b1a29afae53`.

## Two MI210s, a pool of 467 recorded requests, 30 December 2026

**The release R4, `840fe636`, passes [the bar](../../../docs/development.md#the-performance-bar) at all six levels, in 12 of 12 starts.** Nobody pauses: a user asks the next question as soon as the answer is there. Two starts a level over vLLM's two saved ones; the lower and the higher start:

| Users at once | Tokens a second | First token p50 | Time per output token p50 | p90 |
|---|---|---|---|---|
| 1 | 1.557, 1.597 | 1.803, 1.829 | 1.275, 1.284 | 1.380, 1.387 |
| 3 | 1.704, 1.708 | 1.621, 1.765 | 1.539, 1.575 | 1.611, 1.730 |
| 8 | 1.603, 1.611 | 1.606, 1.806 | 1.605, 1.676 | 1.527, 1.575 |
| 12 | 1.605, 1.634 | 1.649, 1.675 | 1.667, 1.680 | 1.554, 1.579 |
| 24 | 1.573, 1.613 | 1.874, 1.942 | 1.658, 1.669 | 1.668, 1.674 |
| 32 | 1.639, 1.717 | 1.218, 1.306 | 2.004, 2.097 | 1.838, 1.853 |

- **Against it:** beside the release R3 the middle first token with 8 users came 7 % later in eight pairs (0.935), and in eight further rounds, their rule fixed before, it did not (0.999, 0.960 to 1.038): not shown again. R3 beside itself parted by 4.8 %, so this number from two starts says little. With 32 users it is lower over vLLM than an earlier main's, 1.355 to 1.460; the two were never played side by side. vLLM's side is of 29 December, alone on a machine; its own two starts part by up to 10 % in the first token p50 at 24 users and 8 % at 32.
- **What the four numbers do not show:** the mean first token is 1.224 to 1.758 of vLLM's speed, that of questions with over 8,192 new tokens 1.644 to 1.726, the longest wait 1.703 to 1.986.
- **Answers:** 40 fixed requests a level, of the first start, scored against the exact model: of 21,991 tokens none lies more than 0.25 under the best, vLLM 1 of 15,599.

Coral with a draft head, over Coral without: `SPEED-DRAFT-HEAD.md`.

## One MI210

Nothing is judged on recorded sessions. On 26 December, on a made-up chat file of one repeated line, answers' lengths told, vLLM without speculation and with 0.90 of the memory; six pairs, tokens a second, mean and lower 95 % bound: 1.013 and 1.009 with 32 chats, where another start line gives vLLM 1.9 % more, so Coral is not shown ahead; 1.012 and 1.003 with 8, **not passed**, since the time a token scattered too much. Commit f60abc5d.

## How it was run

- **vLLM** in its official image for ROCm 10.0, with its Triton attention, prefix cache on, at most 32 requests a step.
- **ROCm of Coral:** its pinned files of 10.2.0, on two MI210s with RCCL of 7.2.0, so not vLLM's.
- **Machines:** a node with 128 cores on two sockets, both servers bound to the cards' socket; one MI210: 16 cores.
- **Before the count** each server was warmed up with other text.
