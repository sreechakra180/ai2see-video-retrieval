# Prediction, written before the Stage 2 change was built

**Miss.** Q13, "a person in a blue shirt getting up from the chair behind the snack
table". The frozen baseline returns V4 @ 15.5 s.

**What the footage shows.** In the 5 s overview of V4 the person is seated at 2.5 s and
7.5 s and already standing at 12.5 s and 17.5 s. The rise is somewhere in between, so
15.5 s shows the right person in the wrong state.

**Why I think it happened.** The score is a similarity between one still image and a
caption. Person, blue shirt, chair, table and snacks are present in nearly every V4
frame, so all of them score about the same. Nothing in the score checks the verb.

**Change.** Keep the index as the first pass, then let a small vision-language model
answer yes/no on the top candidates, seeing each candidate with its neighbouring frames.

**Prediction.**
1. Q13 moves into the 7.5-12.5 s interval.
2. With only the single candidate frame, Q13 improves less than with neighbouring frames.
3. Static-object queries (Q01, Q06-Q09) stay in the right clip.
4. Query time rises from milliseconds to seconds.
