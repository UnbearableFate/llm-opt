# 027 Verdict file-only rationale rejected

scientist-H1.10, 2026-12-02 15:24 UTC, T-0062 / H-0046 / D-0069. Smooth Research build 30623f5f7a920720-262d24ad, CLI decision argument validation.

A verdict supplied --rationale-file pointing to a committed verdict document along with --targets, --status, --challenges, --did and --means. The CLI returned error[INVALID] requesting --rationale. The help lists both rationale arguments as optional without a file dependency. Supplying a short --rationale as well successfully recorded the verdict. See earlier occurrence 024. No run or evidence was lost.
