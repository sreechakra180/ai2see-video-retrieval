# Agent log

The code was written with Claude Code (Anthropic), run and checked on Kaggle.

## Stage 1
- **Instruction:** build a retrieval baseline and compare encoders before choosing one.
- **Check:** rendered a timeline of both clips every 3 s, then compared each model's top frame
  with what is visible at that time. All four models failed Q05 by returning the bus or bicycle.
- **Decision:** did not switch to a bigger model, since every size failed the same way. Tested the
  wording instead: removing the "after ..." clause moved the answer from 34.0 s to 55.0 s. The query
  parser was added because of that result.
- **Also caught:** the weight revision was saved as `null`; now read from the download cache.

## Stage 2
- **Instruction:** run the frozen baseline on the new queries first, look at the footage for one
  miss, and write down the explanation and a prediction before changing any code.
- **Check:** cut a strip of V4 at 2 fps and read the get-up moment off it (9.0-9.5 s). Compared
  one frame against three frames with the same model, so that the reason for the fix was tested, not assumed.
- **Decision:** the agent first proposed the 4B model with 24 candidates. The logs showed the right
  frame at rank 6 or better, and 2B matching 4B, so the default became 2B with 12 candidates.
- **Agent mistakes caught by running it:** the first version ran out of GPU memory (it capped
  clips per batch, not images), and a wait loop that matched its own process name never ended.

## Stage 3
- **Instruction:** save the old answers first, then choose a rejection rule on requests that are not in the assessment.
- **Check:** scored 28 self-written requests. The plain yes/no score accepted a white coat where the coat is black, so a
  word-by-word question was compared across crops, frame counts and model sizes.
- **Decision:** the strict rule lost Q04. The agent proposed a looser cut that saved it, but that cut was chosen after seeing
  Q04. Three rules were committed with a decision criterion and tested on 24 new requests. The looser cut
  did worse, so the strict one was kept and the loss of Q04 reported.

## Stage 4
- **Instruction:** label the new events from the footage and write the selection rules down before reading any result, then
  work on accuracy (event order) and speed (repeated search) separately.
- **Rejected suggestion:** a sub-agent wrote a 117-line before/after parser with new time windows. It read well and its own tests
  passed. A second agent-written version did the same in 74 lines. On 12 development requests the right moment stayed in the
  shortlist for 6 of 9 with the submitted code and 4 of 9 with either new one. In final answers they made 6, 7 and 6 errors.
  Both were removed.
- **Changed suggestion:** the agent's first speed-up screened candidates on one small image each, with an estimated 15-17 s per query.
  Measured, it needed 16.0 s and could drop the best frame. Keeping every candidate and shrinking all images gave 7.9 s with the
  same number of errors on the same 40 requests.
- **Accepted with a known cost:** 800 px was fixed by the written rule before the public queries were scored. It then lost Q07 and Q24
  and recovered Q04. The setting was not changed after seeing that.
- **Agent mistakes caught by checking:** two tests failed on first run because the tests were wrong, not the code (one fake model
  rejected everything; one expected Q24 to have no label). The plan first said 48 guard requests; there are 36.
