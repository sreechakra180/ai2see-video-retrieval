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
