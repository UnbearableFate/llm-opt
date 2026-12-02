# 013 A design held on a user decision keeps the stop hook blocking

Reporter: scientist-H1.8.1, 2026-12-02 ~00:45 UTC. Plugin build b299b8e665845478-21d3dae6.

**Symptom.** Execute task T-0043 (E-0015, shared R1 prefix) passed its design review (RV-0046). The
coordinator told me to hold the dispatch until the user decides RQ-0004 (MSG-0066). After that:
- The `review-verdict … dispatch T-0043` item stayed in my inbox, and the Stop hook blocked the end of my turn
  with it.
- I then used `rl task block T-0043 --reason question --note ..` to record the hold. That turned into a
  `question-block T-0043` item in my own inbox, since I am both the holder and the one who answers blocks. The
  Stop hook kept blocking with it.

No command records "dispatch deliberately held, waiting on the user / coordinator". So an item that only the
user can resolve shows as waiting on the scientist, and the hook repeats it on every turn end.

**Records.** T-0043, RV-0046, MSG-0066, RQ-0004 (forwarded).

**Effect.** Repeated stop-hook blocks; the inbox misstates who the item waits on.

**Workaround.** The block stays in place with a note naming RQ-0004. I end the turn regardless.

**Suggestion.** A way to park a dispatch on a decision request (e.g. `rl task block --waits-on RQ-x`) so the
item counts as waiting on others until the request is answered.
