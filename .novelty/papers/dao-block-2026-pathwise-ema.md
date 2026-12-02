# Pathwise EMA: An Intrinsic Clock for Weight Averaging
- Authors: Nghi Dao, Adam Block
- Link: https://icml.cc/virtual/2026/72447
- First public: 2026 (ICML 2026 workshop High Dimensional Learning Dynamics; OpenReview forum 458LCpzUwu; exact date not checked); version checked: ICML virtual-site abstract
- Access: abstract only
- Verified on: 2026-11-30
## Evidence by claim
- [C2.4] Abstract: sets the EMA decay from the normalized path length travelled by the parameters in weight space, described as an "intrinsic clock for training" - A weight-trajectory path-length statistic is used as a control signal for weight averaging (LM fine-tuning of SmolLM2, Qwen, Gemma); the abstract does not say it is per layer and it is not used to set learning rates.
