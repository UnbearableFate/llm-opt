"""Model recipes (H00 section 2.3): ``common_hypotheses`` and ``reference_reproduction``.

The two recipes are kept apart on purpose; ``README.md`` in this directory tabulates every difference.
They attach to the runtime only through ``runner.stats`` / ``runner.current_microbatch``, the
``ResearchModule`` protocol, ``ModelAdapter`` (``logits_module()``), ``find_unused_parameters`` and
``ParamGroupSpec`` / ``clip_policy``; nothing in ``physopt.runtime`` or ``physopt.optim`` is changed.
"""
