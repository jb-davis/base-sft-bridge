# Suffix Compatibility Probe: Qwen3-4B-Base

- Examples: `500` | Window: `W=8` | `tau_abs=0.05`, `tau_rel=0.25`, `k_max=8`
- Scorer: `packed_tree` | Branches: `79,899` | Parity `max_abs_diff=0.20064` | `q0` recon diff=`0.06192`

## Variant Comparison (`fs_blind`, EOS forced singleton)

| Variant | Sing % | Mean |S| | GoldDom (ty=0) | GoldDom (ty=.05) | Num NS % | Num->Num % | Op NS % | Disc NS % | Prose NS % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefix_base` | 76.17% | 1.407 | 55.19% | 45.29% | 7.10% | 6.89% | 12.42% | 42.76% | 36.29% |
| `bayes_w4` | 95.38% | 1.055 | 57.81% | 49.08% | 1.99% | 2.75% | 1.52% | 8.57% | 9.76% |
| `bayes_w8` | 95.88% | 1.049 | 58.60% | 49.88% | 1.56% | 2.21% | 1.15% | 8.10% | 8.86% |
| `filter_w8_g010` | 95.26% | 1.060 | 51.14% | 41.05% | 1.73% | 2.73% | 1.31% | 9.36% | 10.31% |
| `filter_w8_g025` | 95.82% | 1.052 | 50.85% | 41.07% | 1.52% | 2.36% | 1.10% | 8.36% | 9.00% |

### Top-15 Substitutions: `prefix_base`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `' $'` (latex_delim) | `' the'` (discourse_func) | 311 | 0.39% |
| 2 | `' the'` (discourse_func) | `' $'` (latex_delim) | 294 | 0.37% |
| 3 | `'.'` (whitespace_punct) | `'.\n\n'` (whitespace_punct) | 234 | 0.29% |
| 4 | `'$,'` (latex_delim) | `'$'` (latex_delim) | 232 | 0.29% |
| 5 | `']\n'` (latex_delim) | `']\n\n'` (latex_delim) | 230 | 0.29% |
| 6 | `'$.'` (latex_delim) | `'$'` (latex_delim) | 217 | 0.27% |
| 7 | `'.\n\n'` (whitespace_punct) | `'.'` (whitespace_punct) | 213 | 0.27% |
| 8 | `' the'` (discourse_func) | `' \\('` (latex_delim) | 210 | 0.26% |
| 9 | `' \\'` (latex_delim) | `' '` (whitespace_punct) | 199 | 0.25% |
| 10 | `'$'` (latex_delim) | `'$.'` (latex_delim) | 197 | 0.25% |
| 11 | `' \\('` (latex_delim) | `' the'` (discourse_func) | 194 | 0.24% |
| 12 | `' '` (whitespace_punct) | `' \\'` (latex_delim) | 191 | 0.24% |
| 13 | `'}'` (latex_delim) | `'}$'` (latex_delim) | 191 | 0.24% |
| 14 | `'$'` (latex_delim) | `'$,'` (latex_delim) | 190 | 0.24% |
| 15 | `']\n\n'` (latex_delim) | `']\n'` (latex_delim) | 175 | 0.22% |

### Top-15 Substitutions: `bayes_w4`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 91 | 0.85% |
| 2 | `':\n\n'` (whitespace_punct) | `':\n'` (whitespace_punct) | 80 | 0.74% |
| 3 | `']\n'` (latex_delim) | `']\n\n'` (latex_delim) | 78 | 0.73% |
| 4 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 71 | 0.66% |
| 5 | `' Therefore'` (discourse_func) | `' Thus'` (discourse_func) | 64 | 0.60% |
| 6 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 64 | 0.60% |
| 7 | `'2'` (number) | `'1'` (number) | 62 | 0.58% |
| 8 | `'\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 60 | 0.56% |
| 9 | `' Thus'` (discourse_func) | `' Therefore'` (discourse_func) | 59 | 0.55% |
| 10 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 58 | 0.54% |
| 11 | `'.\n'` (whitespace_punct) | `'.\n\n'` (whitespace_punct) | 57 | 0.53% |
| 12 | `' $\\'` (latex_delim) | `' \\'` (latex_delim) | 56 | 0.52% |
| 13 | `' a'` (discourse_func) | `' the'` (discourse_func) | 54 | 0.50% |
| 14 | `'1'` (number) | `'2'` (number) | 53 | 0.49% |
| 15 | `']\n\n'` (latex_delim) | `']\n'` (latex_delim) | 51 | 0.47% |

### Top-15 Substitutions: `bayes_w8`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 90 | 0.94% |
| 2 | `':\n\n'` (whitespace_punct) | `':\n'` (whitespace_punct) | 78 | 0.82% |
| 3 | `']\n'` (latex_delim) | `']\n\n'` (latex_delim) | 77 | 0.81% |
| 4 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 70 | 0.73% |
| 5 | `' Therefore'` (discourse_func) | `' Thus'` (discourse_func) | 63 | 0.66% |
| 6 | `'\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 59 | 0.62% |
| 7 | `' Thus'` (discourse_func) | `' Therefore'` (discourse_func) | 58 | 0.61% |
| 8 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 58 | 0.61% |
| 9 | `'.\n'` (whitespace_punct) | `'.\n\n'` (whitespace_punct) | 56 | 0.59% |
| 10 | `' a'` (discourse_func) | `' the'` (discourse_func) | 53 | 0.56% |
| 11 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 53 | 0.56% |
| 12 | `']\n\n'` (latex_delim) | `']\n'` (latex_delim) | 49 | 0.51% |
| 13 | `'2'` (number) | `'1'` (number) | 48 | 0.50% |
| 14 | `' this'` (discourse_func) | `' the'` (discourse_func) | 46 | 0.48% |
| 15 | `'.\n\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 46 | 0.48% |

### Top-15 Substitutions: `filter_w8_g010`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 96 | 0.81% |
| 2 | `']\n'` (latex_delim) | `']\n\n'` (latex_delim) | 95 | 0.80% |
| 3 | `':\n\n'` (whitespace_punct) | `':\n'` (whitespace_punct) | 92 | 0.78% |
| 4 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 76 | 0.64% |
| 5 | `' Therefore'` (discourse_func) | `' Thus'` (discourse_func) | 66 | 0.56% |
| 6 | `'.\n'` (whitespace_punct) | `'.\n\n'` (whitespace_punct) | 65 | 0.55% |
| 7 | `' this'` (discourse_func) | `' the'` (discourse_func) | 63 | 0.53% |
| 8 | `' a'` (discourse_func) | `' the'` (discourse_func) | 63 | 0.53% |
| 9 | `'\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 62 | 0.52% |
| 10 | `']\n\n'` (latex_delim) | `']\n'` (latex_delim) | 61 | 0.52% |
| 11 | `' Thus'` (discourse_func) | `' Therefore'` (discourse_func) | 61 | 0.52% |
| 12 | `' the'` (discourse_func) | `' a'` (discourse_func) | 61 | 0.52% |
| 13 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 59 | 0.50% |
| 14 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 59 | 0.50% |
| 15 | `'.\n\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 58 | 0.49% |

### Top-15 Substitutions: `filter_w8_g025`

| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |
| ---: | --- | --- | ---: | ---: |
| 1 | `'Therefore'` (discourse_func) | `'Thus'` (discourse_func) | 96 | 0.94% |
| 2 | `':\n\n'` (whitespace_punct) | `':\n'` (whitespace_punct) | 75 | 0.73% |
| 3 | `']\n'` (latex_delim) | `']\n\n'` (latex_delim) | 74 | 0.72% |
| 4 | `'Thus'` (discourse_func) | `'Therefore'` (discourse_func) | 73 | 0.72% |
| 5 | `' Therefore'` (discourse_func) | `' Thus'` (discourse_func) | 66 | 0.65% |
| 6 | `'.\n'` (whitespace_punct) | `'.\n\n'` (whitespace_punct) | 62 | 0.61% |
| 7 | `' Thus'` (discourse_func) | `' Therefore'` (discourse_func) | 61 | 0.60% |
| 8 | `'\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 61 | 0.60% |
| 9 | `'times'` (latex_delim) | `'cdot'` (latex_delim) | 59 | 0.58% |
| 10 | `'\\'` (latex_delim) | `' \\'` (latex_delim) | 55 | 0.54% |
| 11 | `'.\n\n'` (whitespace_punct) | `'.\n'` (whitespace_punct) | 52 | 0.51% |
| 12 | `' the'` (discourse_func) | `' a'` (discourse_func) | 52 | 0.51% |
| 13 | `' this'` (discourse_func) | `' the'` (discourse_func) | 52 | 0.51% |
| 14 | `']\n\n'` (latex_delim) | `']\n'` (latex_delim) | 51 | 0.50% |
| 15 | `' a'` (discourse_func) | `' the'` (discourse_func) | 50 | 0.49% |
