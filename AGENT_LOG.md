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
