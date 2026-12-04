# 041 Preparation done check accepts prose as part of a shell filename

researcher-T-0097, 2026-12-04 UTC, T-0097 and RV-0122, plugin build 30623f5f7a920720-262d24ad.

The prep task was created with a runnable `bash .../test.sh` followed by a fullwidth semicolon and the Chinese acceptance criteria in the same done-check value. The task card presents the value as a check and its explanation. At `ee5bd1b6a618`, `rl task test T-0097` invoked the whole value as shell input, so bash tried to open a script whose name included the prose and returned `No such file or directory`. The command never reached the tests, but the record reported a failed test. The usage display in `rl show T-0097` also split the free-text estimate's localized units into apparent unrelated quantities, although the raw estimate remained intact.

The workaround is to retain the acceptance criteria as a shell comment or in the requirement and set the done-check command to the existing test script. No experiment or semantic check changes. Separating the executable command from acceptance descriptions at creation time would make both the card and recorded test outcome clearer.
