# NOTES (Project 2)

## Build
`pdflatex project2_tiling; bibtex project2_tiling; pdflatex x2` -> 3 pages (about 2.4 pages text + refs), no LaTeX/BibTeX warnings, no undefined refs, no overfull boxes; 6 harmless Underfull hbox messages. 14 bib entries, all cited.

## Files in "Tiling Matrix Multiply/" (identified)
- 27-2026-FGCS.pdf = Catalan et al., FGCS 180 (2026) 108393, published Elsevier version (12 pp, open access CC BY-NC; received 23 Jul 2025, accepted 17 Jan 2026).
- 2606.25426v1.pdf = Bhan, "Above the Inner Loop: Exceeding Accelerate at LLM Prefill GEMM on the M1 AMX", arXiv cs.PF, 24 Jun 2026 (11 pp). DIFFERENT paper, not a preprint of Catalan. It cites Catalan as ref [18]. No Catalan preprint was supplied.
- Not processed: figure contents (vector plots) of both papers were read only via captions/body text, no numbers extracted from plots.

## References (14)
- Verified by fetch (arXiv abs): Hello SME (Remke, Breuer; 2409.18779), MpGEMM/Deng et al. (2512.21473; Deng, Yang, Fang, Dong; no venue listed), Apple vs Oranges (Hubner et al., 2502.05317; no venue listed).
- Verified via Crossref fetch: Goto & van de Geijn TOMS 34(3) 2008; Low et al. TOMS 43(2) 2016 (online Aug 2016, issue dated 2017; page range 1-18, I cited 12:1-12:18 - article number prefix is from memory, check); Williams et al. CACM 52(4):65-76, 2009.
- Verified via web search snippets (dblp/bibtex/other): Lam, Rothberg, Wolf ASPLOS 1991 pp. 63-74 (sources disagree on DOI, so no DOI given); Coleman & McKinley PLDI 1995 pp. 279-290, DOI 10.1145/207110.207162; Frigo et al. FOCS 1999, DOI 10.1109/SFFCS.1999.814600 (page range conflicts 285-297 vs 285-298, omitted); BLIS TOMS 41(3), Art. 14, 2015, DOI 10.1145/2764454 (33 pages); Yotov, Roeder, Pingali, Gunnels, Gustavson SPAA 2007 pp. 93-104 (the brief's author list "Padua" was wrong; Gustavson is the fifth author); CS:APP 3e (Pearson, 2016 copyright; pub. date 2015).
- Verified from local PDFs: Catalan et al. (title page, DOI, volume, article no.) and Bhan (arXiv:2606.25426). The Catalan DOI page itself returned a redirect/403 to fetch; metadata taken from the PDF.
- ACM DL pages returned 403 and some Crossref calls 429; page ranges for Goto/Low/BLIS article numbers partly from search results. Recheck before submission.
- Dropped / not cited: Corrochano Lopez ANE paper (no way to verify it; not in the supplied files). Zhou MIT thesis, Kilictas & Alpay not cited.

## Placeholders / TODOs
- Mac chip model, team names/initials, timeline dates, role assignments (all `% TODO`).
- 128 B line / 16 KB page: stated as "to our knowledge / as we understand it", to be confirmed by sysctl. Not sourced from Catalan (their paper does not mention line size or page size).
- Abstract is one paragraph prefixed by bold "Project 2" label; merge with P1.

## Related-work positioning (Catalan FGCS 2026; Bhan 2026)
- Catalan: M1, M2, M2 Pro, M3, M3 Pro, M4 Pro; CPU (reference BLIS, P via INTERACTIVE QoS, E via BACKGROUND QoS), AMX (Accelerate and BLIS AMX fork), GPU (Metal.jl), ANE (CoreML, FP16). Energy: powermetrics at 50 Hz; PMU via Instruments/xctrace. n=20,000 (8,000 on M2). Key numbers: AMX 8-12x FP32 vs a P-core; GFLOPS/W FP32: E-core 24-55, P-core 13-28, AMX 116-317 (X2 on M4 Pro 422), GPU 134-263; ANE FP16 up to 704 GFLOPS/W batched; GPU peak ~5 TFLOPS on M4 Pro. They explicitly list memory-bound benchmarks and custom kernels with alternative blocking as future work; no cache tiling study of their own, no cache line/page discussion, no cache-oblivious, no NEON-only kernel.
- Bhan: M1 AMX only; Goto-BLIS 3-level blocking, sweep Nc in {64..512}, Kc in {256..2048}; Kc=2048 sized to 128 KB L1; OpenBLAS NEON 200-300 GFLOPS on an M1 P-core; no energy, no cache-oblivious, no analytic model.

## Overlap verdict per planned angle
1. Analytical tile model (NEON/plain C, 128 B line, 16 KB page, big L2): PARTIAL (Bhan sec. 3.3 footprint-sized Kc and an empirical Nc/Kc sweep, but for AMX only, not predictive, no line/page terms); NONE from Catalan (only a GPU-tiling hypothesis, sec. 5.2.1).
2. Energy/GFLOP across tile sizes: PARTIAL (Catalan sec. 5.3, Table 3 uses powermetrics GFLOPS/W per engine and core count, not per tile size); NONE from Bhan.
3. Cache-oblivious recursive vs tiled: NONE in both.
4. Loop-order + tiling sweep: NONE found, but known/textbook; baseline only.
5. perf miss counts on NOTS x86: NONE (Catalan uses Apple PMU via Instruments on Apple chips only).
No full overlap. Plan adjustment: keep O1 as lead, avoid "first" claims, add Instruments counters as a stretch goal.

## Open items
- Confirm chip and sysctl values (hw.cachelinesize, vm.pagesize, hw.l1dcachesize, hw.l2cachesize).
- Check powermetrics sudo availability and sampler flags.
- Page budget: 3 pages including refs; trim if the course wants exactly 2.
