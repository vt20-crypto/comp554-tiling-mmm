# NOTES (Project 2: tiling MMM report bibliography and open items)

## Hardware facts used (sysctl, 2026-11-09, M4 Pro)
Line 128 B, page 16 KB; P-core L1D 128 KB, L2 16 MB/cluster (2 clusters x 5); E-core L1D 64 KB, L2 4 MB (4 cores); 24 GB. Arithmetic: 3T^2*8 <= 131072 -> T^2<=5461.3 -> T<=73 (floats: 10922 -> 104); L2 16 MiB: T^2<=699050 -> T<=836; E L1 64 KiB: T^2<=2730 -> T<=52. Instruments/xctrace counters kept as stretch goal.

## Open TODOs for team
- Expand "Shashank T N" if desired; assign team roles; align timelines with course dates.
- P2: powermetrics sudo/sampler flags; page budget; recheck literature before claiming gap; verify whether Instruments counters are usable.

## References with partial verification (recheck)
Low et al. TOMS page prefix "12:" from memory; Goto, BLIS article/page numbers partly from search results; Lam ASPLOS pp. from snippets (no DOI); Frigo FOCS no pages (sources conflict); Catalan FGCS metadata from PDF (DOI page 403); Bhan arXiv:2606.25426 from local PDF; ACM DL returned 403 earlier.

2026-12-15: refs.bib p2_ entries corrected per COMP554-p2-audit.md (venue/author names, DOIs, Frigo pages): p2_lam1991, p2_frigo1999, p2_goto2008, p2_low2016, p2_vanzee2015, p2_coleman1995, p2_yotov2007, p2_williams2009. Backup: report/refs.bib.bak_20261215.
