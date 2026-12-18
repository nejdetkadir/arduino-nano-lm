# Results

All board numbers come from `tools/bench.py` and are stored in `results/bench_places.json` and `results/bench_names.json`. Training and sweep numbers are in `results/*_c*.json`. Loss is cross-entropy in nats per character on the held-out (validation) split, end token included.

## Datasets

| | Source | Names | Split |
|---|---|---|---|
| `places` | GeoNames, populated places in Turkey | 26,325, in `data/places_*.txt` | 90 / 10, seed 1 |
| `names` | TurkishNameBase first names, frequency ≥ 20 | 13,516, not redistributed (GPL-3.0) | 90 / 10, seed 1 |

The first-names data and checkpoint are not in this repository, so the first-names columns below cannot be rerun from it.

Names are lowercased with Turkish casing rules (İ → i, I → ı). A name is kept only if it is 2 to 15 letters long and every letter is one of the 29 letters of the Turkish alphabet, so multi-word names are dropped. Duplicates are removed.

## Bit-exactness

The board and `tools/export.py` run the same integer arithmetic. "Same" means identical integers, not "close".

| Check | Places | First names |
|---|---|---|
| Edge settings: temperature 0.01 to 3, seeds 0 and 2³²−1, prefixes of every non-ASCII letter, 19- and 20-letter prefixes | 24 / 24 identical | 24 / 24 identical |
| 500 samples at temperature 1, 10 seeds | 10 / 10 commands identical | 10 / 10 commands identical |
| Board probabilities (`l`) on 400 random validation names | 0 of 3,663 windows differ | 0 of 2,810 windows differ |
| Board loss on those 400 names | 1.9354 = reference 1.9354 | 1.9583 = reference 1.9583 |
| Letters given probability 0 | 0 | 0 |

The board matches the reference in every window tested. So the reference's loss on the full validation set is also the board's loss: 1.914 for places and 1.960 for first names. The 400-name figures differ from these only because they cover a subset.

## Resources

| | Places | First names |
|---|---|---|
| Time per letter | 52.2 ms | 52.2 ms |
| Time per name | 479 ms | 371 ms |
| Lowest free RAM while running | 644 B | 644 B |
| Flash | about 20.7 / 30 KB | about 20.7 / 30 KB |

Malformed input gets an error line back and the board keeps running: an unknown letter (`err prefix`, `err name`), a prefix over 20 letters, a line over 63 bytes (`err line too long`) or an unknown command (the usage line).

## Loss

| Model | Places | First names |
|---|---|---|
| Bigram, add-alpha | 2.540 | 2.457 |
| Trigram, add-alpha | 2.177 | 2.186 |
| 4-gram, add-alpha | 1.982 | 2.116 |
| 5-gram, add-alpha | 2.053 | 2.259 |
| Kneser-Ney 3-gram | 2.171 | 2.176 |
| Kneser-Ney 4-gram | 1.927 | 2.029 |
| Kneser-Ney 5-gram | 1.840 | 1.976 |
| Kneser-Ney 6-gram | 1.821 | 1.978 |
| Kneser-Ney, count-pruned to at most 13.6 KB | 2.240 (12.6 KB) | 2.202 (11.7 KB) |
| Transformer, float | 1.907 | 1.953 |
| Transformer, integer (board), 13.6 KB | 1.914 | 1.960 |

The Kneser-Ney models interpolate every order from 1 to n, with continuation counts below the top order. The discount, and for the add-alpha models alpha, is chosen on the validation set. Sizes count 3 bytes per stored n-gram, a lower bound that ignores the lookup structure; the full 5-gram stores 98,476 n-grams for places and 51,090 for first names. The pruned row is the best of orders 3 to 5 with every n-gram seen fewer than k times dropped, for any k that fits the budget. Smarter pruning would do better, so it is an upper bound for an n-gram of that size.

On places, a full Kneser-Ney 5- or 6-gram beats the transformer by 0.07 to 0.09 nats/char but needs 20 to 40 times the memory. On first names the transformer is slightly better than any n-gram tried (1.960 against 1.976). At equal size the transformer is ahead by 0.33 (places) and 0.24 (first names) nats/char. The integer loss is in `results/export_places_c8_a_tied.json` (`val_board`).

## Samples

500 names from the board at temperature 1, compared with the same number of real validation names and n-gram samples. Every sample is in `results/bench_<dataset>.json`.

| Places | in training set | only in validation | new | unique | mean length | vowel harmony | one letter from a training name |
|---|---|---|---|---|---|---|---|
| Real validation | – | – | – | 100% | 8.10 | 61.6% | 39.5% |
| Transformer | 8.4% | 0.4% | 91.2% | 99.4% | 8.17 | 61.6% | 27.7% |
| Kneser-Ney 6-gram | 32.2% | 1.0% | 66.8% | 98.8% | 8.34 | 62.0% | 35.7% |
| Kneser-Ney, pruned | 7.0% | 0.8% | 92.2% | 93.4% | 7.50 | 63.2% | 45.2% |
| Unigram | 0% | 0% | 100% | 82.0% | 7.12 | 55.8% | – |

| First names | in training set | only in validation | new | unique | mean length | vowel harmony | one letter from a training name |
|---|---|---|---|---|---|---|---|
| Real validation | – | – | – | 100% | 6.05 | 44.0% | 88.2% |
| Transformer | 18.8% | 1.4% | 79.8% | 99.4% | 6.11 | 42.6% | 58.1% |
| Kneser-Ney 5-gram | 28.2% | 2.6% | 69.2% | 98.8% | 6.16 | 48.0% | 61.3% |
| Kneser-Ney, pruned | 9.2% | 1.0% | 89.8% | 92.6% | 6.06 | 57.6% | 50.4% |
| Unigram | 1.0% | 0% | 99.0% | 79.0% | 5.74 | 61.4% | 14.8% |

The vowel-harmony column needs care. A name passes if its vowels are all front (e, i, ö, ü) or all back (a, ı, o, u), and a name with one vowel always passes. Short random strings therefore score high: the unigram beats the real first names. The meaningful comparison is distance from the real rate. With 500 samples the standard error is about 2 points. On places no model can be told apart from the real rate. On first names the transformer (42.6) is within noise of the real 44.0; the full 5-gram (48.0) is two standard errors away and the pruned one (57.6) clearly off.

"New" means not an exact match with any training or validation name. The last column counts names outside the training set that are one insertion, deletion or substitution away from a training name. Real names are often that close to each other, so the column is a reference point, not a copying score. The full n-grams copy more training names than the transformer; the pruned one copies fewer but repeats itself more (lower "unique"). The transformer also produces real names it never saw in training (the "only in validation" column).

## Size and quantization sweep

Configs:
- **a:** 1 layer, d=32, 4 heads. This is the one on the board.
- **b:** 2 layers, d=32, multi-query attention.
- **c:** 2 layers, d=48, multi-query attention.

All three use MLP 128. Columns give the validation loss of each weight format. Every run uses a single seed, so differences under about 0.01 are noise: for example, QAT int4 beating float on names c. The board's integer arithmetic adds a further 0.005 on top of int8 weights (1.909 → 1.914 for places a), from 16-bit activations and the exp table.

| Data | ctx | cfg | params | float | int8 weights, float activations | QAT int4 |
|---|---|---|---|---|---|---|
| places | 8 | a | 13,600 | 1.907 | 1.909 | 1.960 |
| places | 8 | b | 22,880 | 1.846 | 1.850 | 1.894 |
| places | 8 | c | 38,160 | 1.835 | 1.837 | 1.864 |
| places | 12 | a | 13,728 | 1.903 | 1.905 | 1.955 |
| places | 12 | b | 23,008 | 1.861 | 1.863 | 1.906 |
| places | 12 | c | 38,352 | 1.827 | 1.830 | 1.868 |
| names | 8 | a | 13,600 | 1.953 | 1.955 | 1.975 |
| names | 8 | b | 22,880 | 1.953 | 1.952 | 1.976 |
| names | 8 | c | 38,160 | 1.955 | 1.954 | 1.943 |

Findings:
- Int8 with power-of-two scales costs about 0.002 nats, so quantization-aware training is not needed at 8 bits.
- On places, larger models help. On first names they do not: config a already gets everything this data offers.
- A second layer is the natural next step, but these figures are estimates, not measurements. The current firmware is about 7 KB of code plus 13.6 KB of weights. That puts config b at about 30 KB, just under the 30,720-byte limit. Its second K/V cache would take 512 of the 644 free bytes of RAM. Config c fits only with 4-bit weights.

`tools/report.py` prints the full table, with per-row int8 and untied embeddings.
