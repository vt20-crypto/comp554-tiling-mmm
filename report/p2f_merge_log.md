# Merge log: teammate non-results drafts into p2f sections (2026-12-15)
Base: our sections. Drafts: Dhyanaa/p2_non_results/*.tex. Pages 11 -> 11. refs.bib untouched; no new keys, no new numbers.

## Merged
| Draft item | Target |
|---|---|
| background.tex, "Loop Ordering", para 2: "not universal miss counts"; 1/16 ideal stream excludes capacity/conflict, prefetching, operand interactions | sections/p2f_background.tex, subsection 1 (one sentence added) |
| related_work.tex, "Cache-Oblivious Alternatives": "no empirical claims about its performance on the M4 Pro" | sections/p2f_related.tex, last sentence of para 2 |
| limitations.tex, "Single-System Generalizability" | sections/p2f_discussion.tex, threats bullet "Single machine, single thread" |
| limitations.tex, "Compiler and Implementation Effects" (model ignores other compiler decisions) | p2f_discussion.tex, new bullet "Compiler effects" (scoped to NOVEC switch actually used) |
| limitations.tex, "Thermal and Frequency Variation" | p2f_discussion.tex, new bullet; wording checked against tiling/scripts/sweep.py (2 s cooldown, thermal check) and energy env.txt (pmset: no warning level) |

Verified not done (cuts stay): grep of tiling/ (excluding build dirs) found recursive/oblivious/xctrace/perf/slurm only in docs/TEAM_PLAN.md and the (now untracked) local draft notes, no src/scripts/results.

## Rejected
- introduction.tex entire: our intro already covers motivation, 128 B/16 KB/128 KB facts, corrected tiled kernel, contributions; draft lists "two-level L1/L2 tiling, register blocking" as separate components (known error 1) and Accelerate "solely as upper bound" (error 5). Also slide-PDF-text vs rendered-slide remark not added (not in our report, unverified here).
- background.tex: footprint/bounds, multilevel section (claims separate two-level tiling and register blocking: error 1); duplicates our model section.
- related_work.tex: Catalan paragraph ("preliminary project review identifies", error 4); Bhan "comparisons with Accelerate" (unverified); "Accelerate solely as a reference" (error 5); other subsections duplicate ours.
- limitations.tex: "E-core runs optional if time permits" (error 2; E-core runs were done), "Repetition ... can reduce variability" and energy-uncertainty subsection (could imply repeats, error 3; ours already states single runs); Accelerate subsection (error 5, and cites Catalan/Bhan for AMX/SME dispatch, unverified); model-assumption and frozen-prediction subsections (duplicate ours); "two-level tiling, register blocking, NEON" maturity confound (error 1); core placement (ours covers it).
- verification_notes.md: URL table not merged (no new citations); notes about outdated p2_body not applicable.

## Literature recheck narrowing (2026-12-15, recheck verified independently)
- p2f_related.tex: Catalán sentence corrected (CPU BLIS n=20,000; n=8,000 on 8 GB M2; custom blocking mentioned only as a possible direction). Gap sentence narrowed to "to our reading, we found no M4 Pro study that compares bounds frozen before the sweep ... and also reports energy across the same tiles; search not exhaustive". New paragraph "Analytical tile models and energy" citing Fraguela, Shirako, Wu (autoGEMM), Deng (page/TLB constraint Eq. 2), Sylvester (non-peer-reviewed), Lang (energy vs ATLAS block size, Intel RAPL).
- p2f_intro.tex: closest-prior-work sentence extended with Fraguela, Shirako, Deng.
- refs.bib: added p2_wu2024autogemm, p2_lang2015atlas, p2_shirako2012bounds, p2_fraguela2005tile (venue unconfirmed, noted), p2_avemur2026sylvester; updated p2_deng2025mpgemm (IPDPS 2026), p2_hubner2025 (IPDPSW 2025), p2_remke2024sme (SC24-W) to published venues via Crossref DOI records. Non-p2_ entries untouched.
- Not adopted: the recheck's claims on Hübner tiled-OpenMP GEMM and 16 KB (unverified); Deng 16 KB (paper gives no numeric page size).
- Build: 11 pages, no BibTeX/LaTeX warnings, no undefined cites, no overfull boxes.

## Unverified-claims list check (2026-12-15)
- Bhan checked against local PDF: M1 AMX, Goto-BLIS blocking, empirical Nc/Kc sweep, no energy: OK. Related work now says "no analytical model that we found". Bhan's Kc is motivated by Z-accumulator reload, not L1 sizing; report does not claim otherwise.
- Accelerate AMX/SME dispatch: no repo evidence (env files have no hw.optional/SME entries). Abstract, results, energy now say "reported to use" (Catalan, Bhan), dispatch path not verified.
- Pointer-chase anomaly: reworded to "cannot explain"; value/address prediction untested, uncited.
- Controls evidenced: warm-up/reps/--min-ms/randomized seed 554/cool-down/AC+thermal check in tiling/scripts/sweep.py and energy_run.py; caffeinate in sweep LAUNCH.txt; NOVEC in tiling/Makefile; asm check tiling/results/raw/vec_check_20261210/asm_vector_check.txt; memlat AC check scripts/run_memlat.sh. Removed unevidenced "other applications are closed" (energy).
- Energy repeats: limitation (iii) now says P-core once (3 inner repeats), E-core 3 runs.
- QoS: already "steers, not pins"; unchanged.
- Build: 11 pages, 0 warnings, 0 undefined cites, 0 overfull. refs.bib untouched.

## NEON code review (2026-12-15)
- B1 (signed overflow in roundup, neon.c:97,171-172) and B2 (unchecked size_t arithmetic, neon.c:82,174-175): real in code, unreachable for all values used (max recorded mc/kc/nc over results/raw neon CSVs: 512/512/4096). Documented, not fixed (neon.c frozen so binaries match data).
- Metadata: CSV mc/kc/nc are requested values (after defaults), not effective. Differences only from clamping to n (defaults at n<=2048 etc.) and Nc=4096 at n=2048 (effective 2048). Best (Mc,Kc) rows (double 64/128, float 128/128, Nc=2048, n=2048) are identical requested vs effective. Report text now says "requested".
- Asm (tiling/build/asm/neon_default.s, clang 21.0.0): k loops have 16 fmla/iteration, 0 stack accesses (double 22 insns, 3 ldp q; float 20 insns, 2 ldp q). 16 `str q,[sp]` per dtype are the partial-tile write to tmp after the k loop, not spills.
- NOVEC: platform text said "unaffected by NOVEC"; reworded (micro-kernel stays vectorized, surrounding C affected; NOVEC -S output differs from default).
- 16 edge-case tests added to tests/run_tests.sh (610 -> 626). Not covered: nonzero C, NaN/Inf, guards, sanitizers, buffer reuse, INT_MAX parameters.
- p2f_platform.tex: "Default requested" + NOVEC wording only. Supported-input contract sentence did not fit (pushed to 12 pages), so SKIPPED in report; documented in tiling/README.md. Build: 11 pages, 0 warnings.
