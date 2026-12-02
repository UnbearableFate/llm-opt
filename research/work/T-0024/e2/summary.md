# E-2 summary (M2 local acceptance)

pass: **True**

- C0_one_clean_commit: pass
- C1_contract_tests: pass
- C2_stock_equals_adapter: pass
- C3_unique_grouping: pass
- C4_recipes_apart: pass
- C5_owner_w2_equals_w1: pass
- C6_owner_resume_w2: pass
- C7_routing_counts: pass
- C8_clipping_rules: pass
- C9_l4_resume: pass
- C10_l4_runs: pass
- C11_expert_refresh_rule: pass

## L4 throughput / memory (report only)

Throughput and median step time over steps 21-200. Memory: process-lifetime CUDA high-water marks
(torch.cuda.max_memory_allocated / _reserved, never reset: warm-up included). Contention: nvidia-smi
sampled every 2 s over the whole run; None = unknown (a query failed).

| run | tok/s | median s/step | lifetime peak alloc GiB | lifetime peak reserved GiB | contended |
| --- | --- | --- | --- | --- | --- |
| dense110m_adamw_torch | 25647 | 0.639 | 5.60 | 5.84 | False |
| dense110m_muon_eo_stock | 24448 | 0.669 | 5.28 | 5.84 | False |
| dense110m_soap_eo_stock | 8776 | 1.866 | 7.35 | 7.97 | False |
| dense42m_adamw_torch | 51386 | 0.319 | 5.92 | 6.69 | False |
| dense42m_muon_eo_stock | 49275 | 0.333 | 5.83 | 6.65 | False |
| dense42m_soap_eo_stock | 21949 | 0.746 | 6.46 | 6.86 | False |
| m67_hash_adamw_torch | 48496 | 0.338 | 3.89 | 4.23 | False |
| m67_hash_muon_eo_stock | 45399 | 0.360 | 3.70 | 4.20 | False |
| m67_hash_soap_eo_stock | 14084 | 1.163 | 4.76 | 5.06 | False |
| m67_top2_adamw_torch | 47826 | 0.345 | 3.98 | 4.34 | False |
| m67_top2_muon_eo_stock | 44222 | 0.369 | 3.79 | 4.31 | False |
| m67_top2_soap_eo_stock | 14095 | 1.165 | 4.86 | 5.18 | False |
| ref_kaggle_t4_adamw | 44445 | 0.184 | 2.16 | 2.91 | False |
| ref_kaggle_t4_muon_eo_stock | 32219 | 0.253 | 1.95 | 2.64 | False |
