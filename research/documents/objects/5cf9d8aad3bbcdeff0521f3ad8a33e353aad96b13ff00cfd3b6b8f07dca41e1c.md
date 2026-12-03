# RV-0109 engineering review

Reviewed commit `58496f57abfd`. The protected implementation and sealed manifest match the commit passed by RV-0108. No formal case ran during this review.

Used the committed shell wrapper and provenance recorder, with a synthetic driver and a two-second timeout substituted for the formal workload and its 720-second deadline. All eight case inputs resolved. The recorded commit and copied lock digest matched. An ordinary driver failure returned 17, retained the completed case file and logs, and passed checksum verification. At the deadline the descendant stopped, the wrapper retained status 137 and the timeout diagnostic, and the partial output again passed checksum verification.

GNU time measured two seconds of elapsed time at the deadline. It reported zero user and system CPU seconds and 3,328 KiB maximum RSS. Before the kill, the synthetic descendant reported 0.30 CPU seconds and 51,712 KiB maximum RSS. The timeout process dies with the workers before it can reap them. Its resource counters understate workload usage. The separate exit_status.txt recorded 137 correctly. A valid cap-path accounting method or an explicit unavailable value with a conservative one-core wall bound would resolve this finding.
