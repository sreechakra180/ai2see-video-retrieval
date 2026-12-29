# Held-out check, written before the run

Development data: the 28 calibration queries and the 20 assessment queries, both already seen.
Q04 is a genuine match that the strict question rejects, so a cut chosen now is no longer blind to the 20.

Held-out data: `experiments/heldout.json`, 12 present (P51-P62) and 12 absent (N51-N62), written from the
footage by the agent. Same four clips, new requests. No rule or cut is changed after seeing these scores.

"Scan" is the existing second-pass log-odds, "strict" the word-by-word question on one frame.

| Rule | Accept when | Errors on 28 calibration | Errors on 20 assessment |
|---|---|---|---|
| A | best scan >= 0 | 4 false matches | 0 |
| B | A, and strict >= 0 on any of the best three moments | 1 genuine lost | 1 genuine lost |
| C | A, and strict >= -0.4 on any of the best three moments | 1 genuine lost | 0 |

-0.4 is roughly halfway between the highest absent query (N01, -0.53) and the lowest present one that B wrongly
drops (Q04, -0.22). That margin is thin, which is why it needs this check.

Decision rule: ship the rule with the fewest held-out errors. On a tie, ship the simplest one (A, then B, then C).
