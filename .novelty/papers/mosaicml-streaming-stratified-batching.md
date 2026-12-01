# MosaicML Streaming documentation: "Mixing Datasets" (batching_method = stratified)  [software documentation, not a paper]
- Authors: MosaicML / Databricks (mosaicml/streaming library)
- Link: https://docs.mosaicml.com/projects/streaming/en/stable/dataset_configuration/mixing_data_sources.html ; release note https://github.com/mosaicml/streaming/releases/tag/v0.6.0
- First public: stratified batching introduced in release v0.6.0 (date not recorded on the page; unverified); version checked: "stable" docs page as served on 2026-11-30
- Access: full text of the docs page
- Verified on: 2026-11-30
## Evidence by claim
- [C3.3] Docs, stratified: "Every global batch respects dataset mixing exactly." and "Can help mitigate loss spikes and divergence by making sure stream proportions hold for every batch." - practitioner-level statement that exact per-batch source stratification improves stability of (LLM) training on mixed streams.
- [C3.3] Docs, random: "Global batches respect dataset mixing in expectation." / "Stream proportions can vary somewhat between batches." - the contrast is batch-to-batch fluctuation of composition. No curvature / learning-rate measurement, no reference to a paper.
- [C3.1] Stratification is on source (stream) identity within each batch; nothing about correlation across consecutive batches.
