# Suffix Compatibility Probe: gemma-3-4b-pt

- Examples: `500` | Window: `W=8` | `tau_abs=0.05`, `tau_rel=0.25`, `k_max=8`
- Scorer: `packed_tree` | Branches: `102,814` | Parity `max_abs_diff=0.18767` | `q0` recon diff=`0.06193`

## Variant Comparison (`fs_blind`, EOS forced singleton)

| Variant | Sing % | Mean |S| | GoldDom (ty=0) | GoldDom (ty=.05) | Num NS % | Num->Num % | Op NS % | Disc NS % | Prose NS % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefix_base` | 71.00% | 1.525 | 58.92% | 47.49% | 11.65% | 13.53% | 17.48% | 49.99% | 46.96% |
| `bayes_w4` | 93.70% | 1.077 | 59.75% | 49.68% | 4.04% | 6.17% | 2.65% | 9.90% | 14.38% |
| `bayes_w8` | 94.38% | 1.068 | 60.08% | 49.82% | 3.42% | 5.28% | 2.04% | 9.32% | 12.99% |
| `filter_w8_g010` | 93.45% | 1.086 | 53.43% | 42.04% | 3.82% | 6.57% | 2.42% | 11.00% | 14.96% |
| `filter_w8_g025` | 94.34% | 1.073 | 53.10% | 42.04% | 3.31% | 5.73% | 2.08% | 9.53% | 12.98% |

### Top-15 Substitutions: `prefix_base`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'\n'` (whitespace_punct) | `'\n\n'` (whitespace_punct) | 800 | 0.78% |
| 2 | `'\n\n'` (whitespace_punct) | `'\n'` (whitespace_punct) | 703 | 0.68% |
| 3 | `' $'` (latex_delim) | `' the'` (discourse_func) | 379 | 0.37% |
| 4 | `' the'` (discourse_func) | `' $'` (latex_delim) | 346 | 0.34% |
| 5 | `'.'` (whitespace_punct) | `','` (whitespace_punct) | 325 | 0.32% |
| 6 | `','` (whitespace_punct) | `'.'` (whitespace_punct) | 271 | 0.26% |
| 7 | `' '` (whitespace_punct) | `' \\'` (latex_delim) | 257 | 0.25% |
| 8 | `'2'` (number) | `'1'` (number) | 248 | 0.24% |
| 9 | `' \\'` (latex_delim) | `' '` (whitespace_punct) | 236 | 0.23% |
| 10 | `'1'` (number) | `'2'` (number) | 234 | 0.23% |
| 11 | `' \\('` (latex_delim) | `' the'` (discourse_func) | 233 | 0.23% |
| 12 | `' the'` (discourse_func) | `' \\('` (latex_delim) | 232 | 0.23% |
| 13 | `' the'` (discourse_func) | `' a'` (discourse_func) | 228 | 0.22% |
| 14 | `':'` (whitespace_punct) | `','` (whitespace_punct) | 224 | 0.22% |
| 15 | `' we'` (discourse_func) | `' the'` (discourse_func) | 210 | 0.20% |

### Top-15 Substitutions: `bayes_w4`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'\n'` (whitespace_punct) | `'\n\n'` (whitespace_punct) | 411 | 2.73% |
| 2 | `'\n\n'` (whitespace_punct) | `'\n'` (whitespace_punct) | 337 | 2.24% |
| 3 | `'2'` (number) | `'1'` (number) | 121 | 0.80% |
| 4 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 106 | 0.70% |
| 5 | `'1'` (number) | `'2'` (number) | 97 | 0.64% |
| 6 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 96 | 0.64% |
| 7 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 83 | 0.55% |
| 8 | `'3'` (number) | `'2'` (number) | 76 | 0.50% |
| 9 | `' the'` (discourse_func) | `' a'` (discourse_func) | 72 | 0.48% |
| 10 | `' a'` (discourse_func) | `' the'` (discourse_func) | 67 | 0.45% |
| 11 | `'2'` (number) | `'3'` (number) | 64 | 0.43% |
| 12 | `'1'` (number) | `'0'` (number) | 59 | 0.39% |
| 13 | `'1'` (number) | `'3'` (number) | 58 | 0.39% |
| 14 | `'**:'` (other) | `':**'` (other) | 55 | 0.37% |
| 15 | `' this'` (discourse_func) | `' the'` (discourse_func) | 55 | 0.37% |

### Top-15 Substitutions: `bayes_w8`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'\n'` (whitespace_punct) | `'\n\n'` (whitespace_punct) | 406 | 3.05% |
| 2 | `'\n\n'` (whitespace_punct) | `'\n'` (whitespace_punct) | 336 | 2.52% |
| 3 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 103 | 0.77% |
| 4 | `'2'` (number) | `'1'` (number) | 97 | 0.73% |
| 5 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 85 | 0.64% |
| 6 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 83 | 0.62% |
| 7 | `'1'` (number) | `'2'` (number) | 81 | 0.61% |
| 8 | `' the'` (discourse_func) | `' a'` (discourse_func) | 67 | 0.50% |
| 9 | `' a'` (discourse_func) | `' the'` (discourse_func) | 62 | 0.47% |
| 10 | `'3'` (number) | `'2'` (number) | 58 | 0.44% |
| 11 | `' this'` (discourse_func) | `' the'` (discourse_func) | 55 | 0.41% |
| 12 | `'**:'` (other) | `':**'` (other) | 55 | 0.41% |
| 13 | `' get'` (discourse_func) | `' have'` (discourse_func) | 53 | 0.40% |
| 14 | `':**'` (other) | `'**:'` (other) | 53 | 0.40% |
| 15 | `'2'` (number) | `'3'` (number) | 52 | 0.39% |

### Top-15 Substitutions: `filter_w8_g010`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'\n'` (whitespace_punct) | `'\n\n'` (whitespace_punct) | 499 | 2.96% |
| 2 | `'\n\n'` (whitespace_punct) | `'\n'` (whitespace_punct) | 421 | 2.50% |
| 3 | `'2'` (number) | `'1'` (number) | 115 | 0.68% |
| 4 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 108 | 0.64% |
| 5 | `'1'` (number) | `'2'` (number) | 107 | 0.63% |
| 6 | `' the'` (discourse_func) | `' a'` (discourse_func) | 87 | 0.52% |
| 7 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 85 | 0.50% |
| 8 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 84 | 0.50% |
| 9 | `' a'` (discourse_func) | `' the'` (discourse_func) | 73 | 0.43% |
| 10 | `'$,'` (latex_delim) | `'$'` (latex_delim) | 69 | 0.41% |
| 11 | `'3'` (number) | `'2'` (number) | 66 | 0.39% |
| 12 | `' this'` (discourse_func) | `' the'` (discourse_func) | 64 | 0.38% |
| 13 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 63 | 0.37% |
| 14 | `'2'` (number) | `'3'` (number) | 61 | 0.36% |
| 15 | `':'` (whitespace_punct) | `'.'` (whitespace_punct) | 61 | 0.36% |

### Top-15 Substitutions: `filter_w8_g025`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'\n'` (whitespace_punct) | `'\n\n'` (whitespace_punct) | 431 | 3.01% |
| 2 | `'\n\n'` (whitespace_punct) | `'\n'` (whitespace_punct) | 372 | 2.60% |
| 3 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 108 | 0.75% |
| 4 | `'2'` (number) | `'1'` (number) | 94 | 0.66% |
| 5 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 85 | 0.59% |
| 6 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 84 | 0.59% |
| 7 | `'1'` (number) | `'2'` (number) | 83 | 0.58% |
| 8 | `' the'` (discourse_func) | `' a'` (discourse_func) | 74 | 0.52% |
| 9 | `'$,'` (latex_delim) | `'$'` (latex_delim) | 60 | 0.42% |
| 10 | `'**:'` (other) | `':**'` (other) | 58 | 0.41% |
| 11 | `'2'` (number) | `'3'` (number) | 57 | 0.40% |
| 12 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 57 | 0.40% |
| 13 | `'3'` (number) | `'2'` (number) | 56 | 0.39% |
| 14 | `' get'` (discourse_func) | `' have'` (discourse_func) | 56 | 0.39% |
| 15 | `':**'` (other) | `'**:'` (other) | 55 | 0.38% |
