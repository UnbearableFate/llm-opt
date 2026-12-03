# 021 Verdict command rejects a rationale supplied by file alone

Scientist-H1.7.2.1, 2026-12-02, T-0041 / H-0039 / D-0054. Smooth Research build 30623f5f7a920720-262d24ad.

The decision CLI advertises both --rationale and --rationale-file. For a verdict with a target, status, evidence, did and means, supplying an existing Markdown file via --rationale-file alone returned error[INVALID] and requested --rationale. No draft was recorded. Passing the same file contents as the value of --rationale created D-0054.
