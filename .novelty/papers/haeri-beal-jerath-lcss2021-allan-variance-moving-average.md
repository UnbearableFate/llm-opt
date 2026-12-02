# Near-Optimal Moving Average Estimation at Characteristic Timescales: An Allan Variance Approach
- Authors: Hossein Haeri, Craig E. Beal, Kshitij Jerath
- Link: https://doi.org/10.1109/LCSYS.2020.3040111 (DOI per Semantic Scholar listing); https://ieeexplore.ieee.org/document/9268459 (author copy read: https://par.nsf.gov/servlets/purl/10298187)
- First public: manuscript states "Submitted on 11 Sep 2020"; IEEE Control Systems Letters 5(5), 2021 (venue/online date 2020-11-24 from search listing, not checked on publisher page); version checked: NSF-PAR author PDF
- Access: full text (PDF text extracted with mutool)
- Verified on: 2026-11-30
## Evidence by claim
- [C6.1] Abstract: "The Allan Variance approach is used to identify the timescale that minimizes bias, thus determining the timescale over which past information remains most relevant." - Allan variance is used to choose the averaging window of a moving-average estimator of a noisy time-varying signal.
- [C6.1] Sec. III: "The method of choice for selection of the characteristic timescale is through identifying the averaging time at which Allan Variance (evaluated based on (5)) is minimized." - The window is the AVAR minimum, found "on-the-fly" (Sec. I); the estimator is a simple (not exponential) moving average of a measured parameter (example: tire-road friction); stochastic gradients, optimizers and neural-network training do not appear.
