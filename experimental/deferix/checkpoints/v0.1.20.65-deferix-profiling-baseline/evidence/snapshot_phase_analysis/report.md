# Prepare-only snapshot phase measurement

Diagnostic timings only. Qwen3.5-35B-A3B, TP4, 132 requests, rate8; shared State/Factor 272 State-equivalents, Factor handle limit 34816 tokens, KV524288, local State cap4. Four rank memory start/stop receipts checked. No speedup or performance optimization claim.

Only captures inside business Factor prepare and its same-rid value_refresh enter the phase tables. Root inclusive contains all child phases; root exclusive is self_remainder. Only exclusive columns add to capture duration. Each rank is reported independently; TP rank sums are not elapsed latency.

## Rank0 main table

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/identity_hash | 132 | 95.705679 | 95.705679 | 23.680 | 95.634672 | 95.634672 |
| capture/records | 120 | 85.262195 | 85.262195 | 21.096 | 85.195118 | 85.195118 |
| capture/tree_facts | 120 | 66.417688 | 66.417688 | 16.433 | 66.335998 | 66.335998 |
| capture/self_remainder | 120 | 404.160673 | 37.723852 | 9.334 | 403.907166 | 39.273642 |
| capture/group_rows | 839 | 34.942658 | 34.942658 | 8.646 | 34.599455 | 34.599455 |
| capture/coverage_query | 216 | 23.242737 | 23.242737 | 5.751 | 23.138573 | 23.138573 |
| capture/READY | 120 | 14.510196 | 14.510196 | 3.590 | 14.456360 | 14.456360 |
| capture/demand | 120 | 13.730735 | 13.730735 | 3.397 | 13.668980 | 13.668980 |
| capture/identity_lookup | 173 | 9.834698 | 9.834698 | 2.433 | 9.752584 | 9.752584 |
| capture/local.build | 244 | 8.454810 | 8.454810 | 2.092 | 8.336001 | 8.336001 |
| capture/local.prepare | 120 | 7.330297 | 7.330297 | 1.814 | 7.273480 | 7.273480 |
| capture/calibration | 120 | 3.487460 | 3.487460 | 0.863 | 3.440241 | 3.440241 |
| capture/local.summary | 839 | 1.437045 | 1.437045 | 0.356 | 1.142789 | 1.142789 |
| capture/local.get | 839 | 1.343212 | 1.343212 | 0.332 | 1.017706 | 1.017706 |
| capture/retain_groups | 120 | 0.484725 | 0.484725 | 0.120 | 0.439817 | 0.439817 |
| capture/release_contexts | 120 | 0.252686 | 0.252686 | 0.063 | 0.201750 | 0.201750 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |

Rank0: 120 prepare captures, inner wall 404.160673 ms, threadCPU 403.907166 ms; self remainder 37.723852 ms (9.334%).

## Native counter reconciliation

Native snapshot counters include probe stats reads/row assembly outside the inner clocks. Differences below are signed measurements, not forced equalities and not a complete estimate of instrumentation overhead.

| Rank | Prepare captures | Inner wall ms | Native prepare snapshot ms | Prepare native minus inner ms | Native all-scope captures | Native all-scope snapshot ms | All-scope captures minus prepare | Measured outside-probe wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 404.160673 | 416.427223 | 12.266550 | 170 | 625.180808 | 50 | 11.522887 |
| 1 | 120 | 518.991112 | 535.641623 | 16.650511 | 170 | 808.493736 | 50 | 15.664861 |
| 2 | 120 | 469.744002 | 484.067643 | 14.323641 | 170 | 739.950113 | 50 | 13.474562 |
| 3 | 120 | 520.028507 | 536.673642 | 16.645135 | 170 | 810.535921 | 50 | 15.676747 |

Rank0 prepare native snapshot_delta: 120 captures / 416.427223 ms. Native minus inner: 12.266550 ms; measured probe outside capture: 11.522887 ms; remaining signed difference: 0.743663 ms.

Excluded rank0 refreshes outside business prepare: 100 events, 50 captures / 208.753586 ms. These durations never enter the prepare phase percentages.

## Rank0 batches

A capture belongs to the complete same-rid batch; batch totals are not duplicated per request. Focus req4-7 and req8-9 selects overlapping actual batches, retaining their full membership.

| Request indices | Prepare ID | Captures | Native snapshot ms | Inner wall ms | Native minus inner ms | Self remainder % |
|---|---:|---:|---:|---:|---:|---:|
| 0 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 1 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 2 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 3 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 3,4 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 4,5,6,7 | 6 | 2 | 8.902045 | 8.704885 | 0.197160 | 2.983 |
| 8,9 | 7 | 3 | 8.320072 | 8.058858 | 0.261214 | 5.325 |
| 10,11 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 12 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 13 | 10 | 1 | 6.405153 | 6.306840 | 0.098313 | 11.366 |
| 14 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 15 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 16 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 17 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 18,19 | 15 | 12 | 13.996173 | 12.998442 | 0.997731 | 10.194 |
| 20 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 21 | 17 | 4 | 22.168318 | 21.617730 | 0.550588 | 5.926 |
| 22 | 18 | 1 | 6.146036 | 6.043529 | 0.102507 | 5.981 |
| 23 | 19 | 2 | 3.665007 | 3.476247 | 0.188760 | 11.316 |
| 24 | 20 | 2 | 7.961882 | 7.740706 | 0.221176 | 7.177 |
| 25 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 26 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 27 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 28 | 24 | 1 | 8.654718 | 8.490620 | 0.164098 | 10.720 |
| 29 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 30 | 26 | 3 | 3.226413 | 2.900014 | 0.326399 | 19.772 |
| 31 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 32 | 28 | 1 | 14.976287 | 14.798420 | 0.177867 | 5.086 |
| 33 | 29 | 1 | 4.875664 | 4.738238 | 0.137426 | 9.737 |
| 34 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 35 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 36 | 32 | 1 | 11.141771 | 11.023041 | 0.118730 | 5.251 |
| 37,38,39 | 33 | 12 | 14.737294 | 13.685404 | 1.051890 | 13.787 |
| 40 | 34 | 4 | 11.084467 | 10.645595 | 0.438872 | 8.659 |
| 41 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 42 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 43,44,45 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 46 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 47 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 48 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 49,50,51 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 52,53 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 54 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 55 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 56 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 57 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 58 | 47 | 14 | 41.628825 | 40.107083 | 1.521742 | 8.216 |
| 59 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 60 | 49 | 1 | 27.787781 | 27.656827 | 0.130954 | 3.967 |
| 61 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 62 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 63 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 64,65 | 53 | 1 | 7.236288 | 7.120906 | 0.115382 | 7.846 |
| 66,67,68,69 | 54 | 7 | 10.873755 | 10.227353 | 0.646402 | 19.634 |
| 70 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 71 | 56 | 1 | 2.527994 | 2.389884 | 0.138110 | 24.420 |
| 72,73,74 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 75 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 76 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 77 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 78 | 61 | 2 | 16.773877 | 16.526143 | 0.247734 | 7.821 |
| 79 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 80 | 63 | 1 | 9.378715 | 9.211570 | 0.167145 | 10.905 |
| 81 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 82 | 65 | 1 | 7.194485 | 7.069170 | 0.125315 | 10.435 |
| 83 | 66 | 1 | 5.396799 | 5.292388 | 0.104411 | 11.938 |
| 84 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 85 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 86 | 69 | 11 | 17.486375 | 16.476710 | 1.009665 | 14.424 |
| 87 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 88 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 89 | 72 | 1 | 11.461440 | 11.337735 | 0.123705 | 8.391 |
| 90 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 91 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 92 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 93 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 94 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 95 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 96 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 97 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 98 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 99 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 100 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 101,102 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 103 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 104,105 | 86 | 6 | 16.431767 | 15.847393 | 0.584374 | 14.206 |
| 106,107 | 87 | 3 | 11.349271 | 11.043723 | 0.305548 | 12.150 |
| 108,109 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 110,111 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 112 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 113 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 114 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 115 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 116 | 94 | 10 | 45.345573 | 44.396008 | 0.949565 | 8.045 |
| 117 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 118 | 96 | 3 | 9.948784 | 9.625867 | 0.322917 | 12.813 |
| 119 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 120 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 121 | 99 | 2 | 9.447458 | 9.208306 | 0.239152 | 12.424 |
| 122,123 | 100 | 1 | 8.303105 | 8.186444 | 0.116661 | 9.842 |
| 124 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 125 | 102 | 4 | 11.593630 | 11.208594 | 0.385036 | 12.774 |
| 126 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 127 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 128 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 129 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 130 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |
| 131 | None | 0 | 0.000000 | 0.000000 | 0.000000 | n/a |

### req4-7

Actual batch [3, 4], prepare_id=None, captures=0.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/self_remainder | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/READY | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/calibration | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/coverage_query | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/demand | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/group_rows | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/identity_hash | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/identity_lookup | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/local.build | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/local.get | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/local.prepare | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/local.summary | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/records | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/release_contexts | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/retain_groups | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |
| capture/tree_facts | 0 | 0.000000 | 0.000000 | n/a | 0.000000 | 0.000000 |

Actual batch [4, 5, 6, 7], prepare_id=6, captures=2.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/calibration | 2 | 3.328211 | 3.328211 | 38.234 | 3.326651 | 3.326651 |
| capture/records | 2 | 2.701433 | 2.701433 | 31.034 | 2.700176 | 2.700176 |
| capture/identity_hash | 2 | 0.964912 | 0.964912 | 11.085 | 0.964135 | 0.964135 |
| capture/identity_lookup | 3 | 0.402235 | 0.402235 | 4.621 | 0.400929 | 0.400929 |
| capture/tree_facts | 2 | 0.383047 | 0.383047 | 4.400 | 0.381805 | 0.381805 |
| capture/self_remainder | 2 | 8.704885 | 0.259683 | 2.983 | 8.703657 | 0.280368 |
| capture/group_rows | 8 | 0.230393 | 0.230393 | 2.647 | 0.227365 | 0.227365 |
| capture/demand | 2 | 0.141879 | 0.141879 | 1.630 | 0.140887 | 0.140887 |
| capture/coverage_query | 4 | 0.106959 | 0.106959 | 1.229 | 0.105416 | 0.105416 |
| capture/local.prepare | 2 | 0.057283 | 0.057283 | 0.658 | 0.056485 | 0.056485 |
| capture/READY | 2 | 0.053767 | 0.053767 | 0.618 | 0.052956 | 0.052956 |
| capture/local.build | 4 | 0.038142 | 0.038142 | 0.438 | 0.036602 | 0.036602 |
| capture/local.summary | 8 | 0.014923 | 0.014923 | 0.171 | 0.012269 | 0.012269 |
| capture/local.get | 8 | 0.011770 | 0.011770 | 0.135 | 0.008953 | 0.008953 |
| capture/retain_groups | 2 | 0.006162 | 0.006162 | 0.071 | 0.005484 | 0.005484 |
| capture/release_contexts | 2 | 0.004086 | 0.004086 | 0.047 | 0.003176 | 0.003176 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |


### req8-9

Actual batch [8, 9], prepare_id=7, captures=3.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/identity_hash | 5 | 2.826001 | 2.826001 | 35.067 | 2.823836 | 2.823836 |
| capture/records | 3 | 2.653800 | 2.653800 | 32.930 | 2.652554 | 2.652554 |
| capture/identity_lookup | 8 | 0.750089 | 0.750089 | 9.308 | 0.746704 | 0.746704 |
| capture/tree_facts | 3 | 0.519644 | 0.519644 | 6.448 | 0.517738 | 0.517738 |
| capture/self_remainder | 3 | 8.058858 | 0.429133 | 5.325 | 8.057458 | 0.464005 |
| capture/group_rows | 15 | 0.299529 | 0.299529 | 3.717 | 0.294004 | 0.294004 |
| capture/demand | 3 | 0.250787 | 0.250787 | 3.112 | 0.249288 | 0.249288 |
| capture/local.prepare | 3 | 0.090531 | 0.090531 | 1.123 | 0.089188 | 0.089188 |
| capture/READY | 3 | 0.089122 | 0.089122 | 1.106 | 0.087935 | 0.087935 |
| capture/local.build | 5 | 0.048498 | 0.048498 | 0.602 | 0.046649 | 0.046649 |
| capture/coverage_query | 5 | 0.036348 | 0.036348 | 0.451 | 0.034523 | 0.034523 |
| capture/local.summary | 15 | 0.023777 | 0.023777 | 0.295 | 0.018813 | 0.018813 |
| capture/local.get | 15 | 0.022020 | 0.022020 | 0.273 | 0.016696 | 0.016696 |
| capture/retain_groups | 3 | 0.009484 | 0.009484 | 0.118 | 0.008479 | 0.008479 |
| capture/release_contexts | 3 | 0.006419 | 0.006419 | 0.080 | 0.004385 | 0.004385 |
| capture/calibration | 3 | 0.003676 | 0.003676 | 0.046 | 0.002661 | 0.002661 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |


## Rank1 phase ranking

Same-rid prepare/refresh intervals and native capture counts verified against rank1's own payload; native all-scope count/time counters reconcile with its memory stop-start receipt. Excluded outside-prepare captures: 50.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/identity_hash | 132 | 120.353137 | 120.353137 | 23.190 | 120.268204 | 120.268204 |
| capture/records | 120 | 113.101398 | 113.101398 | 21.793 | 113.021126 | 113.021126 |
| capture/tree_facts | 120 | 84.032815 | 84.032815 | 16.192 | 83.925701 | 83.925701 |
| capture/self_remainder | 120 | 518.991112 | 47.865197 | 9.223 | 518.908625 | 50.170106 |
| capture/group_rows | 839 | 45.969673 | 45.969673 | 8.858 | 45.506714 | 45.506714 |
| capture/coverage_query | 216 | 30.399966 | 30.399966 | 5.858 | 30.264687 | 30.264687 |
| capture/READY | 120 | 19.117555 | 19.117555 | 3.684 | 19.047068 | 19.047068 |
| capture/demand | 120 | 15.882975 | 15.882975 | 3.060 | 15.803200 | 15.803200 |
| capture/identity_lookup | 173 | 12.303996 | 12.303996 | 2.371 | 12.204268 | 12.204268 |
| capture/local.build | 244 | 10.797718 | 10.797718 | 2.081 | 10.642699 | 10.642699 |
| capture/local.prepare | 120 | 9.819599 | 9.819599 | 1.892 | 9.738728 | 9.738728 |
| capture/calibration | 120 | 4.734163 | 4.734163 | 0.912 | 4.672247 | 4.672247 |
| capture/local.summary | 839 | 1.881306 | 1.881306 | 0.362 | 1.482191 | 1.482191 |
| capture/local.get | 839 | 1.785811 | 1.785811 | 0.344 | 1.343982 | 1.343982 |
| capture/retain_groups | 120 | 0.608396 | 0.608396 | 0.117 | 0.546592 | 0.546592 |
| capture/release_contexts | 120 | 0.337407 | 0.337407 | 0.065 | 0.271112 | 0.271112 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |

## Rank2 phase ranking

Same-rid prepare/refresh intervals and native capture counts verified against rank2's own payload; native all-scope count/time counters reconcile with its memory stop-start receipt. Excluded outside-prepare captures: 50.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/identity_hash | 132 | 109.176034 | 109.176034 | 23.242 | 109.092008 | 109.092008 |
| capture/records | 120 | 100.770132 | 100.770132 | 21.452 | 100.700712 | 100.700712 |
| capture/tree_facts | 120 | 77.500305 | 77.500305 | 16.498 | 77.361053 | 77.361053 |
| capture/self_remainder | 120 | 469.744002 | 43.373581 | 9.233 | 469.563131 | 45.381548 |
| capture/group_rows | 839 | 42.098846 | 42.098846 | 8.962 | 41.668655 | 41.668655 |
| capture/coverage_query | 216 | 27.670647 | 27.670647 | 5.891 | 27.546589 | 27.546589 |
| capture/READY | 120 | 17.238407 | 17.238407 | 3.670 | 17.177477 | 17.177477 |
| capture/demand | 120 | 14.460700 | 14.460700 | 3.078 | 14.393247 | 14.393247 |
| capture/identity_lookup | 173 | 11.052486 | 11.052486 | 2.353 | 10.956609 | 10.956609 |
| capture/local.build | 244 | 10.210252 | 10.210252 | 2.174 | 10.068878 | 10.068878 |
| capture/local.prepare | 120 | 8.648311 | 8.648311 | 1.841 | 8.582150 | 8.582150 |
| capture/calibration | 120 | 3.457248 | 3.457248 | 0.736 | 3.403911 | 3.403911 |
| capture/local.summary | 839 | 1.666324 | 1.666324 | 0.355 | 1.314974 | 1.314974 |
| capture/local.get | 839 | 1.585473 | 1.585473 | 0.338 | 1.190425 | 1.190425 |
| capture/retain_groups | 120 | 0.548425 | 0.548425 | 0.117 | 0.495860 | 0.495860 |
| capture/release_contexts | 120 | 0.286831 | 0.286831 | 0.061 | 0.229035 | 0.229035 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |

## Rank3 phase ranking

Same-rid prepare/refresh intervals and native capture counts verified against rank3's own payload; native all-scope count/time counters reconcile with its memory stop-start receipt. Excluded outside-prepare captures: 50.

| Phase | Calls | Inclusive wall ms | Exclusive wall ms | Exclusive wall % | Inclusive threadCPU ms | Exclusive threadCPU ms |
|---|---:|---:|---:|---:|---:|---:|
| capture/identity_hash | 132 | 119.705134 | 119.705134 | 23.019 | 119.611536 | 119.611536 |
| capture/records | 120 | 112.384317 | 112.384317 | 21.611 | 112.307865 | 112.307865 |
| capture/tree_facts | 120 | 85.001334 | 85.001334 | 16.346 | 84.893237 | 84.893237 |
| capture/self_remainder | 120 | 520.028507 | 47.746943 | 9.182 | 519.937167 | 50.063388 |
| capture/group_rows | 839 | 46.110638 | 46.110638 | 8.867 | 45.642366 | 45.642366 |
| capture/coverage_query | 216 | 30.524493 | 30.524493 | 5.870 | 30.386831 | 30.386831 |
| capture/READY | 120 | 19.372619 | 19.372619 | 3.725 | 19.301351 | 19.301351 |
| capture/demand | 120 | 16.420228 | 16.420228 | 3.158 | 16.340898 | 16.340898 |
| capture/identity_lookup | 173 | 12.467701 | 12.467701 | 2.398 | 12.366209 | 12.366209 |
| capture/local.build | 244 | 10.990206 | 10.990206 | 2.113 | 10.832201 | 10.832201 |
| capture/local.prepare | 120 | 9.908923 | 9.908923 | 1.905 | 9.832249 | 9.832249 |
| capture/calibration | 120 | 4.724113 | 4.724113 | 0.908 | 4.662811 | 4.662811 |
| capture/local.summary | 839 | 1.912412 | 1.912412 | 0.368 | 1.510155 | 1.510155 |
| capture/local.get | 839 | 1.807645 | 1.807645 | 0.348 | 1.361860 | 1.361860 |
| capture/retain_groups | 120 | 0.618695 | 0.618695 | 0.119 | 0.557441 | 0.557441 |
| capture/release_contexts | 120 | 0.333106 | 0.333106 | 0.064 | 0.266769 | 0.266769 |
| capture/local.ordered_matches | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |
| capture/service_fallback | 0 | 0.000000 | 0.000000 | 0.000 | 0.000000 | 0.000000 |

## Native cache/fallback counters

Prepare-capture integer deltas and all-scope memory stop-start counters have separate scopes. Stats namespaces are retained dynamically and never summed together. Missing keys remain absent; row-level snapshot_captures need not increment until the enclosing refresh returns. tree_facts records active transaction counters; tree_facts_aggregated records store.reclaim_fact_stats and may remain zero until scope exit. tree_stats records store.tree_stats; adapter and static_facts retain their native counters. Use stop-memory counters for global validation. A valid native cold_receipt_mismatch fallback is recorded without failing the audit.

Rank0 prepare capture stats:

```json
{
  "adapter": {
    "coverage_summary_builds": 837,
    "coverage_summary_record_scans_avoided": 680761,
    "coverage_summary_rows": 7541,
    "demand_captures": 22,
    "identity_hashes": 132,
    "known_losses": 0,
    "loss_calls": 0,
    "reclaim_local_builds": 244,
    "reclaim_local_deletion_updates": 595,
    "reclaim_local_deletions": 85,
    "reclaim_local_fallbacks": 0,
    "reclaim_local_geometry_record_scans": 19203,
    "reclaim_local_geometry_record_scans_avoided": 45860,
    "reclaim_local_hits": 595,
    "reclaim_local_matches_materializations": 0,
    "reclaim_local_matches_record_scans": 0,
    "reclaim_local_record_checks": 0,
    "reclaim_local_summary_record_scans": 19203,
    "reclaim_local_summary_record_scans_avoided": 45860,
    "reclaim_record_snapshot_builds": 201,
    "reclaim_record_snapshot_reuses": 8627,
    "reclaim_reuse_group_hits": 546,
    "reclaim_reuse_group_misses": 293,
    "reclaim_reuse_groups_rebuilt": 293,
    "reclaim_reuse_service_hits": 947,
    "reclaim_reuse_service_misses": 4461,
    "reclaim_reuse_service_queries": 5408,
    "reclaim_reuse_service_scans": 35,
    "reclaim_shared_cold_fallback_receipt_mismatch": 0,
    "reclaim_shared_cold_record_checks_avoided": 0,
    "reclaim_shared_cold_reuses": 0,
    "reclaim_shared_local_partition_edges_reused": 6707,
    "reclaim_shared_local_partition_reuses": 85,
    "reclaim_shared_local_record_checks_avoided": 8828,
    "reclaim_shared_local_reuses": 120,
    "reclaim_shared_local_stability_record_checks": 6230,
    "reclaim_shared_local_topology_node_visits_avoided": 6707,
    "reclaim_shared_producer_captures": 120,
    "reclaim_shared_producer_record_checks": 8828,
    "refresh_checks": 0,
    "snapshot_captures": 0,
    "tree_fact_geometry_cache_hits": 17391,
    "tree_fact_geometry_rows": 1812,
    "tree_fact_identities": 41,
    "tree_fact_identity_cache_hits": 10021,
    "tree_fact_identity_fallbacks": 132,
    "tree_fact_snapshots": 120,
    "tree_fact_validations": 8828,
    "tree_static_cache_hits": 0,
    "tree_static_cache_misses": 0,
    "tree_static_cache_peak_tokens": 0
  },
  "static_facts": {
    "drop_clear": 0,
    "drops": 0,
    "freshness_boundaries": 0,
    "hits": 0,
    "scopes": 0,
    "seeded_records": 0,
    "seeded_scopes": 0,
    "seeds": 0,
    "topology_misses": 0
  },
  "tree_facts": {
    "reclaim_tree_captures": 120,
    "reclaim_tree_fallback_record_set_changed": 30,
    "reclaim_tree_fallbacks": 30,
    "reclaim_tree_full_builds": 31,
    "reclaim_tree_rebuilt_edges": 2333,
    "reclaim_tree_rebuilt_facts": 2302,
    "reclaim_tree_reuse_captures": 89,
    "reclaim_tree_reused_edges": 6615,
    "reclaim_tree_reused_facts": 6526,
    "reclaim_tree_skipped_edges": 411,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_facts_aggregated": {
    "reclaim_tree_captures": 0,
    "reclaim_tree_fallback_record_set_changed": 0,
    "reclaim_tree_fallbacks": 0,
    "reclaim_tree_full_builds": 0,
    "reclaim_tree_rebuilt_edges": 0,
    "reclaim_tree_rebuilt_facts": 0,
    "reclaim_tree_reuse_captures": 0,
    "reclaim_tree_reused_edges": 0,
    "reclaim_tree_reused_facts": 0,
    "reclaim_tree_skipped_edges": 0,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_stats": {
    "candidate_maintenance_ms": 0,
    "candidate_updates": 0,
    "capture_refs_retired": 0,
    "composed_views": 0,
    "installed_intervals": 0,
    "owned_pages_freed": 0,
    "publication_duplicate_tokens": 0,
    "reclaim_candidate_dependency_checks": 0,
    "reclaim_candidate_dependency_cold_entries_checked": 0,
    "reclaim_candidate_dependency_rows_checked": 0,
    "reclaim_candidate_frontier_build_record_checks": 0,
    "reclaim_candidate_frontier_builds": 0,
    "reclaim_candidate_frontier_event_new_interval": 0,
    "reclaim_candidate_frontier_event_settled": 0,
    "reclaim_candidate_frontier_event_split": 0,
    "reclaim_candidate_frontier_event_withdraw": 0,
    "reclaim_candidate_frontier_events": 0,
    "reclaim_candidate_frontier_records_visited": 0,
    "reclaim_candidate_frontier_reuses": 0,
    "reclaim_candidate_full_fallback": 0,
    "reclaim_candidate_full_fallback_initial": 0,
    "reclaim_candidate_physical_cache_can_retire_calls": 0,
    "reclaim_candidate_physical_cache_events": 0,
    "reclaim_candidate_physical_cache_fallbacks": 0,
    "reclaim_candidate_physical_cache_hits": 0,
    "reclaim_candidate_physical_cache_invalidated": 0,
    "reclaim_candidate_physical_cache_invalidations_all": 0,
    "reclaim_candidate_physical_cache_misses": 0,
    "reclaim_candidate_physical_cache_page_visits": 0,
    "reclaim_candidate_physical_cache_removed": 0,
    "reclaim_candidate_physical_cache_scans": 0,
    "reclaim_candidate_physical_cache_subscriptions": 0,
    "reclaim_candidate_physical_cache_unsubscriptions": 0,
    "reclaim_candidate_physical_checked": 0,
    "reclaim_candidate_physical_skipped": 0,
    "reclaim_candidate_proof_full_record_checks": 0,
    "reclaim_candidate_proof_mutable_checks": 0,
    "reclaim_candidate_proof_record_reuses": 0,
    "reclaim_candidate_proof_signatures_built": 0,
    "reclaim_candidate_rebased": 0,
    "reclaim_candidate_replaced": 0,
    "reclaim_candidate_rescored": 0,
    "reclaim_candidate_retained": 0,
    "reclaim_candidate_score_dependencies_built": 0,
    "reclaim_candidate_score_dependencies_skipped": 0,
    "reclaim_candidate_selected_rescored": 0,
    "reclaim_candidate_structure_checks": 0,
    "released_views": 0,
    "retired_intervals": 0,
    "split_intervals": 0,
    "zero_yield_fallbacks": 0
  }
}
```

Rank0 all-scope native counters:

```json
{
  "coverage_summary_record_scans_avoided": 987445,
  "demand_captures": 35,
  "fallback_losses": 0,
  "identity_hashes": 226,
  "reclaim_local_fallbacks": 0,
  "reclaim_local_geometry_record_scans": 30895,
  "reclaim_local_geometry_record_scans_avoided": 64078,
  "reclaim_local_matches_record_scans": 30895,
  "reclaim_local_record_checks": 0,
  "reclaim_local_summary_record_scans": 30895,
  "reclaim_local_summary_record_scans_avoided": 64078,
  "reclaim_record_snapshot_reuses": 12559,
  "reclaim_reuse_group_hits": 755,
  "reclaim_reuse_group_misses": 444,
  "reclaim_reuse_groups_rebuilt": 444,
  "reclaim_reuse_service_hits": 1087,
  "reclaim_reuse_service_misses": 7091,
  "reclaim_reuse_service_queries": 8178,
  "reclaim_reuse_service_scans": 55,
  "reclaim_shared_cold_fallback_receipt_mismatch": 55,
  "reclaim_shared_cold_record_checks_avoided": 8694,
  "reclaim_shared_cold_reuses": 115,
  "reclaim_shared_local_partition_edges_reused": 9269,
  "reclaim_shared_local_partition_reuses": 115,
  "reclaim_shared_local_record_checks_avoided": 12849,
  "reclaim_shared_local_reuses": 170,
  "reclaim_shared_local_stability_record_checks": 8694,
  "reclaim_shared_producer_captures": 170,
  "reclaim_shared_producer_record_checks": 12849,
  "refresh_checks": 340,
  "refresh_ms": 667.6917499862611,
  "snapshot_captures": 170,
  "snapshot_ms": 625.1808083616197,
  "tree_fact_geometry_cache_hits": 28074,
  "tree_fact_geometry_fallbacks": 0,
  "tree_fact_identity_cache_hits": 14505,
  "tree_fact_identity_fallbacks": 226,
  "tree_fact_validation_fallbacks": 0,
  "tree_static_cache_hits": 0,
  "tree_static_cache_misses": 0,
  "unavailable_observations": 0
}
```

Rank0 native unknown/fallback reasons (memory stop minus start):

```json
{}
```

Rank1 prepare capture stats:

```json
{
  "adapter": {
    "coverage_summary_builds": 837,
    "coverage_summary_record_scans_avoided": 680761,
    "coverage_summary_rows": 7541,
    "demand_captures": 22,
    "identity_hashes": 132,
    "known_losses": 0,
    "loss_calls": 0,
    "reclaim_local_builds": 244,
    "reclaim_local_deletion_updates": 595,
    "reclaim_local_deletions": 85,
    "reclaim_local_fallbacks": 0,
    "reclaim_local_geometry_record_scans": 19203,
    "reclaim_local_geometry_record_scans_avoided": 45860,
    "reclaim_local_hits": 595,
    "reclaim_local_matches_materializations": 0,
    "reclaim_local_matches_record_scans": 0,
    "reclaim_local_record_checks": 0,
    "reclaim_local_summary_record_scans": 19203,
    "reclaim_local_summary_record_scans_avoided": 45860,
    "reclaim_record_snapshot_builds": 201,
    "reclaim_record_snapshot_reuses": 8627,
    "reclaim_reuse_group_hits": 546,
    "reclaim_reuse_group_misses": 293,
    "reclaim_reuse_groups_rebuilt": 293,
    "reclaim_reuse_service_hits": 947,
    "reclaim_reuse_service_misses": 4461,
    "reclaim_reuse_service_queries": 5408,
    "reclaim_reuse_service_scans": 35,
    "reclaim_shared_cold_fallback_receipt_mismatch": 0,
    "reclaim_shared_cold_record_checks_avoided": 0,
    "reclaim_shared_cold_reuses": 0,
    "reclaim_shared_local_partition_edges_reused": 6707,
    "reclaim_shared_local_partition_reuses": 85,
    "reclaim_shared_local_record_checks_avoided": 8828,
    "reclaim_shared_local_reuses": 120,
    "reclaim_shared_local_stability_record_checks": 6230,
    "reclaim_shared_local_topology_node_visits_avoided": 6707,
    "reclaim_shared_producer_captures": 120,
    "reclaim_shared_producer_record_checks": 8828,
    "refresh_checks": 0,
    "snapshot_captures": 0,
    "tree_fact_geometry_cache_hits": 17391,
    "tree_fact_geometry_rows": 1812,
    "tree_fact_identities": 41,
    "tree_fact_identity_cache_hits": 10021,
    "tree_fact_identity_fallbacks": 132,
    "tree_fact_snapshots": 120,
    "tree_fact_validations": 8828,
    "tree_static_cache_hits": 0,
    "tree_static_cache_misses": 0,
    "tree_static_cache_peak_tokens": 0
  },
  "static_facts": {
    "drop_clear": 0,
    "drops": 0,
    "freshness_boundaries": 0,
    "hits": 0,
    "scopes": 0,
    "seeded_records": 0,
    "seeded_scopes": 0,
    "seeds": 0,
    "topology_misses": 0
  },
  "tree_facts": {
    "reclaim_tree_captures": 120,
    "reclaim_tree_fallback_record_set_changed": 30,
    "reclaim_tree_fallbacks": 30,
    "reclaim_tree_full_builds": 31,
    "reclaim_tree_rebuilt_edges": 2333,
    "reclaim_tree_rebuilt_facts": 2302,
    "reclaim_tree_reuse_captures": 89,
    "reclaim_tree_reused_edges": 6615,
    "reclaim_tree_reused_facts": 6526,
    "reclaim_tree_skipped_edges": 411,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_facts_aggregated": {
    "reclaim_tree_captures": 0,
    "reclaim_tree_fallback_record_set_changed": 0,
    "reclaim_tree_fallbacks": 0,
    "reclaim_tree_full_builds": 0,
    "reclaim_tree_rebuilt_edges": 0,
    "reclaim_tree_rebuilt_facts": 0,
    "reclaim_tree_reuse_captures": 0,
    "reclaim_tree_reused_edges": 0,
    "reclaim_tree_reused_facts": 0,
    "reclaim_tree_skipped_edges": 0,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_stats": {
    "candidate_maintenance_ms": 0,
    "candidate_updates": 0,
    "capture_refs_retired": 0,
    "composed_views": 0,
    "installed_intervals": 0,
    "owned_pages_freed": 0,
    "publication_duplicate_tokens": 0,
    "reclaim_candidate_dependency_checks": 0,
    "reclaim_candidate_dependency_cold_entries_checked": 0,
    "reclaim_candidate_dependency_rows_checked": 0,
    "reclaim_candidate_frontier_build_record_checks": 0,
    "reclaim_candidate_frontier_builds": 0,
    "reclaim_candidate_frontier_event_new_interval": 0,
    "reclaim_candidate_frontier_event_settled": 0,
    "reclaim_candidate_frontier_event_split": 0,
    "reclaim_candidate_frontier_event_withdraw": 0,
    "reclaim_candidate_frontier_events": 0,
    "reclaim_candidate_frontier_records_visited": 0,
    "reclaim_candidate_frontier_reuses": 0,
    "reclaim_candidate_full_fallback": 0,
    "reclaim_candidate_full_fallback_initial": 0,
    "reclaim_candidate_physical_cache_can_retire_calls": 0,
    "reclaim_candidate_physical_cache_events": 0,
    "reclaim_candidate_physical_cache_fallbacks": 0,
    "reclaim_candidate_physical_cache_hits": 0,
    "reclaim_candidate_physical_cache_invalidated": 0,
    "reclaim_candidate_physical_cache_invalidations_all": 0,
    "reclaim_candidate_physical_cache_misses": 0,
    "reclaim_candidate_physical_cache_page_visits": 0,
    "reclaim_candidate_physical_cache_removed": 0,
    "reclaim_candidate_physical_cache_scans": 0,
    "reclaim_candidate_physical_cache_subscriptions": 0,
    "reclaim_candidate_physical_cache_unsubscriptions": 0,
    "reclaim_candidate_physical_checked": 0,
    "reclaim_candidate_physical_skipped": 0,
    "reclaim_candidate_proof_full_record_checks": 0,
    "reclaim_candidate_proof_mutable_checks": 0,
    "reclaim_candidate_proof_record_reuses": 0,
    "reclaim_candidate_proof_signatures_built": 0,
    "reclaim_candidate_rebased": 0,
    "reclaim_candidate_replaced": 0,
    "reclaim_candidate_rescored": 0,
    "reclaim_candidate_retained": 0,
    "reclaim_candidate_score_dependencies_built": 0,
    "reclaim_candidate_score_dependencies_skipped": 0,
    "reclaim_candidate_selected_rescored": 0,
    "reclaim_candidate_structure_checks": 0,
    "released_views": 0,
    "retired_intervals": 0,
    "split_intervals": 0,
    "zero_yield_fallbacks": 0
  }
}
```

Rank1 all-scope native counters:

```json
{
  "coverage_summary_record_scans_avoided": 987445,
  "demand_captures": 35,
  "fallback_losses": 0,
  "identity_hashes": 226,
  "reclaim_local_fallbacks": 0,
  "reclaim_local_geometry_record_scans": 30895,
  "reclaim_local_geometry_record_scans_avoided": 64078,
  "reclaim_local_matches_record_scans": 30895,
  "reclaim_local_record_checks": 0,
  "reclaim_local_summary_record_scans": 30895,
  "reclaim_local_summary_record_scans_avoided": 64078,
  "reclaim_record_snapshot_reuses": 12559,
  "reclaim_reuse_group_hits": 755,
  "reclaim_reuse_group_misses": 444,
  "reclaim_reuse_groups_rebuilt": 444,
  "reclaim_reuse_service_hits": 1087,
  "reclaim_reuse_service_misses": 7091,
  "reclaim_reuse_service_queries": 8178,
  "reclaim_reuse_service_scans": 55,
  "reclaim_shared_cold_fallback_receipt_mismatch": 55,
  "reclaim_shared_cold_record_checks_avoided": 8694,
  "reclaim_shared_cold_reuses": 115,
  "reclaim_shared_local_partition_edges_reused": 9269,
  "reclaim_shared_local_partition_reuses": 115,
  "reclaim_shared_local_record_checks_avoided": 12849,
  "reclaim_shared_local_reuses": 170,
  "reclaim_shared_local_stability_record_checks": 8694,
  "reclaim_shared_producer_captures": 170,
  "reclaim_shared_producer_record_checks": 12849,
  "refresh_checks": 340,
  "refresh_ms": 862.6701682806015,
  "snapshot_captures": 170,
  "snapshot_ms": 808.4937362000346,
  "tree_fact_geometry_cache_hits": 28074,
  "tree_fact_geometry_fallbacks": 0,
  "tree_fact_identity_cache_hits": 14505,
  "tree_fact_identity_fallbacks": 226,
  "tree_fact_validation_fallbacks": 0,
  "tree_static_cache_hits": 0,
  "tree_static_cache_misses": 0,
  "unavailable_observations": 0
}
```

Rank1 native unknown/fallback reasons (memory stop minus start):

```json
{}
```

Rank2 prepare capture stats:

```json
{
  "adapter": {
    "coverage_summary_builds": 837,
    "coverage_summary_record_scans_avoided": 680761,
    "coverage_summary_rows": 7541,
    "demand_captures": 22,
    "identity_hashes": 132,
    "known_losses": 0,
    "loss_calls": 0,
    "reclaim_local_builds": 244,
    "reclaim_local_deletion_updates": 595,
    "reclaim_local_deletions": 85,
    "reclaim_local_fallbacks": 0,
    "reclaim_local_geometry_record_scans": 19203,
    "reclaim_local_geometry_record_scans_avoided": 45860,
    "reclaim_local_hits": 595,
    "reclaim_local_matches_materializations": 0,
    "reclaim_local_matches_record_scans": 0,
    "reclaim_local_record_checks": 0,
    "reclaim_local_summary_record_scans": 19203,
    "reclaim_local_summary_record_scans_avoided": 45860,
    "reclaim_record_snapshot_builds": 201,
    "reclaim_record_snapshot_reuses": 8627,
    "reclaim_reuse_group_hits": 546,
    "reclaim_reuse_group_misses": 293,
    "reclaim_reuse_groups_rebuilt": 293,
    "reclaim_reuse_service_hits": 947,
    "reclaim_reuse_service_misses": 4461,
    "reclaim_reuse_service_queries": 5408,
    "reclaim_reuse_service_scans": 35,
    "reclaim_shared_cold_fallback_receipt_mismatch": 0,
    "reclaim_shared_cold_record_checks_avoided": 0,
    "reclaim_shared_cold_reuses": 0,
    "reclaim_shared_local_partition_edges_reused": 6707,
    "reclaim_shared_local_partition_reuses": 85,
    "reclaim_shared_local_record_checks_avoided": 8828,
    "reclaim_shared_local_reuses": 120,
    "reclaim_shared_local_stability_record_checks": 6230,
    "reclaim_shared_local_topology_node_visits_avoided": 6707,
    "reclaim_shared_producer_captures": 120,
    "reclaim_shared_producer_record_checks": 8828,
    "refresh_checks": 0,
    "snapshot_captures": 0,
    "tree_fact_geometry_cache_hits": 17391,
    "tree_fact_geometry_rows": 1812,
    "tree_fact_identities": 41,
    "tree_fact_identity_cache_hits": 10021,
    "tree_fact_identity_fallbacks": 132,
    "tree_fact_snapshots": 120,
    "tree_fact_validations": 8828,
    "tree_static_cache_hits": 0,
    "tree_static_cache_misses": 0,
    "tree_static_cache_peak_tokens": 0
  },
  "static_facts": {
    "drop_clear": 0,
    "drops": 0,
    "freshness_boundaries": 0,
    "hits": 0,
    "scopes": 0,
    "seeded_records": 0,
    "seeded_scopes": 0,
    "seeds": 0,
    "topology_misses": 0
  },
  "tree_facts": {
    "reclaim_tree_captures": 120,
    "reclaim_tree_fallback_record_set_changed": 30,
    "reclaim_tree_fallbacks": 30,
    "reclaim_tree_full_builds": 31,
    "reclaim_tree_rebuilt_edges": 2333,
    "reclaim_tree_rebuilt_facts": 2302,
    "reclaim_tree_reuse_captures": 89,
    "reclaim_tree_reused_edges": 6615,
    "reclaim_tree_reused_facts": 6526,
    "reclaim_tree_skipped_edges": 411,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_facts_aggregated": {
    "reclaim_tree_captures": 0,
    "reclaim_tree_fallback_record_set_changed": 0,
    "reclaim_tree_fallbacks": 0,
    "reclaim_tree_full_builds": 0,
    "reclaim_tree_rebuilt_edges": 0,
    "reclaim_tree_rebuilt_facts": 0,
    "reclaim_tree_reuse_captures": 0,
    "reclaim_tree_reused_edges": 0,
    "reclaim_tree_reused_facts": 0,
    "reclaim_tree_skipped_edges": 0,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_stats": {
    "candidate_maintenance_ms": 0,
    "candidate_updates": 0,
    "capture_refs_retired": 0,
    "composed_views": 0,
    "installed_intervals": 0,
    "owned_pages_freed": 0,
    "publication_duplicate_tokens": 0,
    "reclaim_candidate_dependency_checks": 0,
    "reclaim_candidate_dependency_cold_entries_checked": 0,
    "reclaim_candidate_dependency_rows_checked": 0,
    "reclaim_candidate_frontier_build_record_checks": 0,
    "reclaim_candidate_frontier_builds": 0,
    "reclaim_candidate_frontier_event_new_interval": 0,
    "reclaim_candidate_frontier_event_settled": 0,
    "reclaim_candidate_frontier_event_split": 0,
    "reclaim_candidate_frontier_event_withdraw": 0,
    "reclaim_candidate_frontier_events": 0,
    "reclaim_candidate_frontier_records_visited": 0,
    "reclaim_candidate_frontier_reuses": 0,
    "reclaim_candidate_full_fallback": 0,
    "reclaim_candidate_full_fallback_initial": 0,
    "reclaim_candidate_physical_cache_can_retire_calls": 0,
    "reclaim_candidate_physical_cache_events": 0,
    "reclaim_candidate_physical_cache_fallbacks": 0,
    "reclaim_candidate_physical_cache_hits": 0,
    "reclaim_candidate_physical_cache_invalidated": 0,
    "reclaim_candidate_physical_cache_invalidations_all": 0,
    "reclaim_candidate_physical_cache_misses": 0,
    "reclaim_candidate_physical_cache_page_visits": 0,
    "reclaim_candidate_physical_cache_removed": 0,
    "reclaim_candidate_physical_cache_scans": 0,
    "reclaim_candidate_physical_cache_subscriptions": 0,
    "reclaim_candidate_physical_cache_unsubscriptions": 0,
    "reclaim_candidate_physical_checked": 0,
    "reclaim_candidate_physical_skipped": 0,
    "reclaim_candidate_proof_full_record_checks": 0,
    "reclaim_candidate_proof_mutable_checks": 0,
    "reclaim_candidate_proof_record_reuses": 0,
    "reclaim_candidate_proof_signatures_built": 0,
    "reclaim_candidate_rebased": 0,
    "reclaim_candidate_replaced": 0,
    "reclaim_candidate_rescored": 0,
    "reclaim_candidate_retained": 0,
    "reclaim_candidate_score_dependencies_built": 0,
    "reclaim_candidate_score_dependencies_skipped": 0,
    "reclaim_candidate_selected_rescored": 0,
    "reclaim_candidate_structure_checks": 0,
    "released_views": 0,
    "retired_intervals": 0,
    "split_intervals": 0,
    "zero_yield_fallbacks": 0
  }
}
```

Rank2 all-scope native counters:

```json
{
  "coverage_summary_record_scans_avoided": 987445,
  "demand_captures": 35,
  "fallback_losses": 0,
  "identity_hashes": 226,
  "reclaim_local_fallbacks": 0,
  "reclaim_local_geometry_record_scans": 30895,
  "reclaim_local_geometry_record_scans_avoided": 64078,
  "reclaim_local_matches_record_scans": 30895,
  "reclaim_local_record_checks": 0,
  "reclaim_local_summary_record_scans": 30895,
  "reclaim_local_summary_record_scans_avoided": 64078,
  "reclaim_record_snapshot_reuses": 12559,
  "reclaim_reuse_group_hits": 755,
  "reclaim_reuse_group_misses": 444,
  "reclaim_reuse_groups_rebuilt": 444,
  "reclaim_reuse_service_hits": 1087,
  "reclaim_reuse_service_misses": 7091,
  "reclaim_reuse_service_queries": 8178,
  "reclaim_reuse_service_scans": 55,
  "reclaim_shared_cold_fallback_receipt_mismatch": 55,
  "reclaim_shared_cold_record_checks_avoided": 8694,
  "reclaim_shared_cold_reuses": 115,
  "reclaim_shared_local_partition_edges_reused": 9269,
  "reclaim_shared_local_partition_reuses": 115,
  "reclaim_shared_local_record_checks_avoided": 12849,
  "reclaim_shared_local_reuses": 170,
  "reclaim_shared_local_stability_record_checks": 8694,
  "reclaim_shared_producer_captures": 170,
  "reclaim_shared_producer_record_checks": 12849,
  "refresh_checks": 340,
  "refresh_ms": 789.3847930245101,
  "snapshot_captures": 170,
  "snapshot_ms": 739.9501125328243,
  "tree_fact_geometry_cache_hits": 28074,
  "tree_fact_geometry_fallbacks": 0,
  "tree_fact_identity_cache_hits": 14505,
  "tree_fact_identity_fallbacks": 226,
  "tree_fact_validation_fallbacks": 0,
  "tree_static_cache_hits": 0,
  "tree_static_cache_misses": 0,
  "unavailable_observations": 0
}
```

Rank2 native unknown/fallback reasons (memory stop minus start):

```json
{}
```

Rank3 prepare capture stats:

```json
{
  "adapter": {
    "coverage_summary_builds": 837,
    "coverage_summary_record_scans_avoided": 680761,
    "coverage_summary_rows": 7541,
    "demand_captures": 22,
    "identity_hashes": 132,
    "known_losses": 0,
    "loss_calls": 0,
    "reclaim_local_builds": 244,
    "reclaim_local_deletion_updates": 595,
    "reclaim_local_deletions": 85,
    "reclaim_local_fallbacks": 0,
    "reclaim_local_geometry_record_scans": 19203,
    "reclaim_local_geometry_record_scans_avoided": 45860,
    "reclaim_local_hits": 595,
    "reclaim_local_matches_materializations": 0,
    "reclaim_local_matches_record_scans": 0,
    "reclaim_local_record_checks": 0,
    "reclaim_local_summary_record_scans": 19203,
    "reclaim_local_summary_record_scans_avoided": 45860,
    "reclaim_record_snapshot_builds": 201,
    "reclaim_record_snapshot_reuses": 8627,
    "reclaim_reuse_group_hits": 546,
    "reclaim_reuse_group_misses": 293,
    "reclaim_reuse_groups_rebuilt": 293,
    "reclaim_reuse_service_hits": 947,
    "reclaim_reuse_service_misses": 4461,
    "reclaim_reuse_service_queries": 5408,
    "reclaim_reuse_service_scans": 35,
    "reclaim_shared_cold_fallback_receipt_mismatch": 0,
    "reclaim_shared_cold_record_checks_avoided": 0,
    "reclaim_shared_cold_reuses": 0,
    "reclaim_shared_local_partition_edges_reused": 6707,
    "reclaim_shared_local_partition_reuses": 85,
    "reclaim_shared_local_record_checks_avoided": 8828,
    "reclaim_shared_local_reuses": 120,
    "reclaim_shared_local_stability_record_checks": 6230,
    "reclaim_shared_local_topology_node_visits_avoided": 6707,
    "reclaim_shared_producer_captures": 120,
    "reclaim_shared_producer_record_checks": 8828,
    "refresh_checks": 0,
    "snapshot_captures": 0,
    "tree_fact_geometry_cache_hits": 17391,
    "tree_fact_geometry_rows": 1812,
    "tree_fact_identities": 41,
    "tree_fact_identity_cache_hits": 10021,
    "tree_fact_identity_fallbacks": 132,
    "tree_fact_snapshots": 120,
    "tree_fact_validations": 8828,
    "tree_static_cache_hits": 0,
    "tree_static_cache_misses": 0,
    "tree_static_cache_peak_tokens": 0
  },
  "static_facts": {
    "drop_clear": 0,
    "drops": 0,
    "freshness_boundaries": 0,
    "hits": 0,
    "scopes": 0,
    "seeded_records": 0,
    "seeded_scopes": 0,
    "seeds": 0,
    "topology_misses": 0
  },
  "tree_facts": {
    "reclaim_tree_captures": 120,
    "reclaim_tree_fallback_record_set_changed": 30,
    "reclaim_tree_fallbacks": 30,
    "reclaim_tree_full_builds": 31,
    "reclaim_tree_rebuilt_edges": 2333,
    "reclaim_tree_rebuilt_facts": 2302,
    "reclaim_tree_reuse_captures": 89,
    "reclaim_tree_reused_edges": 6615,
    "reclaim_tree_reused_facts": 6526,
    "reclaim_tree_skipped_edges": 411,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_facts_aggregated": {
    "reclaim_tree_captures": 0,
    "reclaim_tree_fallback_record_set_changed": 0,
    "reclaim_tree_fallbacks": 0,
    "reclaim_tree_full_builds": 0,
    "reclaim_tree_rebuilt_edges": 0,
    "reclaim_tree_rebuilt_facts": 0,
    "reclaim_tree_reuse_captures": 0,
    "reclaim_tree_reused_edges": 0,
    "reclaim_tree_reused_facts": 0,
    "reclaim_tree_skipped_edges": 0,
    "reclaim_tree_unsupported_captures": 0
  },
  "tree_stats": {
    "candidate_maintenance_ms": 0,
    "candidate_updates": 0,
    "capture_refs_retired": 0,
    "composed_views": 0,
    "installed_intervals": 0,
    "owned_pages_freed": 0,
    "publication_duplicate_tokens": 0,
    "reclaim_candidate_dependency_checks": 0,
    "reclaim_candidate_dependency_cold_entries_checked": 0,
    "reclaim_candidate_dependency_rows_checked": 0,
    "reclaim_candidate_frontier_build_record_checks": 0,
    "reclaim_candidate_frontier_builds": 0,
    "reclaim_candidate_frontier_event_new_interval": 0,
    "reclaim_candidate_frontier_event_settled": 0,
    "reclaim_candidate_frontier_event_split": 0,
    "reclaim_candidate_frontier_event_withdraw": 0,
    "reclaim_candidate_frontier_events": 0,
    "reclaim_candidate_frontier_records_visited": 0,
    "reclaim_candidate_frontier_reuses": 0,
    "reclaim_candidate_full_fallback": 0,
    "reclaim_candidate_full_fallback_initial": 0,
    "reclaim_candidate_physical_cache_can_retire_calls": 0,
    "reclaim_candidate_physical_cache_events": 0,
    "reclaim_candidate_physical_cache_fallbacks": 0,
    "reclaim_candidate_physical_cache_hits": 0,
    "reclaim_candidate_physical_cache_invalidated": 0,
    "reclaim_candidate_physical_cache_invalidations_all": 0,
    "reclaim_candidate_physical_cache_misses": 0,
    "reclaim_candidate_physical_cache_page_visits": 0,
    "reclaim_candidate_physical_cache_removed": 0,
    "reclaim_candidate_physical_cache_scans": 0,
    "reclaim_candidate_physical_cache_subscriptions": 0,
    "reclaim_candidate_physical_cache_unsubscriptions": 0,
    "reclaim_candidate_physical_checked": 0,
    "reclaim_candidate_physical_skipped": 0,
    "reclaim_candidate_proof_full_record_checks": 0,
    "reclaim_candidate_proof_mutable_checks": 0,
    "reclaim_candidate_proof_record_reuses": 0,
    "reclaim_candidate_proof_signatures_built": 0,
    "reclaim_candidate_rebased": 0,
    "reclaim_candidate_replaced": 0,
    "reclaim_candidate_rescored": 0,
    "reclaim_candidate_retained": 0,
    "reclaim_candidate_score_dependencies_built": 0,
    "reclaim_candidate_score_dependencies_skipped": 0,
    "reclaim_candidate_selected_rescored": 0,
    "reclaim_candidate_structure_checks": 0,
    "released_views": 0,
    "retired_intervals": 0,
    "split_intervals": 0,
    "zero_yield_fallbacks": 0
  }
}
```

Rank3 all-scope native counters:

```json
{
  "coverage_summary_record_scans_avoided": 987445,
  "demand_captures": 35,
  "fallback_losses": 0,
  "identity_hashes": 226,
  "reclaim_local_fallbacks": 0,
  "reclaim_local_geometry_record_scans": 30895,
  "reclaim_local_geometry_record_scans_avoided": 64078,
  "reclaim_local_matches_record_scans": 30895,
  "reclaim_local_record_checks": 0,
  "reclaim_local_summary_record_scans": 30895,
  "reclaim_local_summary_record_scans_avoided": 64078,
  "reclaim_record_snapshot_reuses": 12559,
  "reclaim_reuse_group_hits": 755,
  "reclaim_reuse_group_misses": 444,
  "reclaim_reuse_groups_rebuilt": 444,
  "reclaim_reuse_service_hits": 1087,
  "reclaim_reuse_service_misses": 7091,
  "reclaim_reuse_service_queries": 8178,
  "reclaim_reuse_service_scans": 55,
  "reclaim_shared_cold_fallback_receipt_mismatch": 55,
  "reclaim_shared_cold_record_checks_avoided": 8694,
  "reclaim_shared_cold_reuses": 115,
  "reclaim_shared_local_partition_edges_reused": 9269,
  "reclaim_shared_local_partition_reuses": 115,
  "reclaim_shared_local_record_checks_avoided": 12849,
  "reclaim_shared_local_reuses": 170,
  "reclaim_shared_local_stability_record_checks": 8694,
  "reclaim_shared_producer_captures": 170,
  "reclaim_shared_producer_record_checks": 12849,
  "refresh_checks": 340,
  "refresh_ms": 865.5592259019613,
  "snapshot_captures": 170,
  "snapshot_ms": 810.5359207838774,
  "tree_fact_geometry_cache_hits": 28074,
  "tree_fact_geometry_fallbacks": 0,
  "tree_fact_identity_cache_hits": 14505,
  "tree_fact_identity_fallbacks": 226,
  "tree_fact_validation_fallbacks": 0,
  "tree_static_cache_hits": 0,
  "tree_static_cache_misses": 0,
  "unavailable_observations": 0
}
```

Rank3 native unknown/fallback reasons (memory stop minus start):

```json
{}
```

## Cached/output behavior versus previous diagnostic

Reference: /home/wuhang/wuhang/cachem_wh/codex_coding/results/v0.1.20.62/deferix_timing_measure_20261019. Cached tokens changed for 2/132 requests; output token IDs changed for 0/132 requests. Total cached tokens: 713636 -> 714250. Detailed rids, token IDs and cached deltas are in summary.json. These are descriptive run differences; no causal or performance improvement claim.

## Limits

- Inner timers include their own call/clock overhead; self_remainder includes untimed business work and probe boundaries.
- Measured outside-capture probe duration excludes internal instrumentation; signed native-minus-inner differences are not a complete overhead estimate.
- Cross-rank batches/capture counts may differ; no rank sum is used as elapsed latency.
- Stats namespaces can overlap and have different refresh boundaries. Zero deferred tree_facts_aggregated summaries do not prove zero cache misses/fallbacks; active tree_facts and full native stop-memory counters are reported separately.
- Historical cached/output changes are descriptive. Matched SPC performance baseline is not part of this phase diagnostic; no performance comparison is made.

## Reproduce

```sh
python -B codex_coding/src/v0.1.20.62/analyze_snapshot_phase_measurement.py --run-root codex_coding/results/v0.1.20.62/snapshot_phase_measure_20261019 --reference-root /home/wuhang/wuhang/cachem_wh/codex_coding/results/v0.1.20.62/deferix_timing_measure_20261019 --output-dir codex_coding/results/v0.1.20.62/snapshot_phase_measure_20261019_analysis
```
