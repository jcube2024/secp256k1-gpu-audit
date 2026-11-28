# C-Divisor Toolkit («Комбайн») для secp256k1 и ECDSA

Набор инструментов, реализующий проверенные криптоаналитические гипотезы (`H1–H160`) для делителей $C \mid (a N + b)$ и $C \mid (n \pm 1)$:

## Модули

1. **`core.py`** — единое ядро арифметики secp256k1 + реестр кривых (`CURVE_REGISTRY`: `secp256k1`, `P-256`, `bn254`), модули `KNOWN_MODULES` (`5n-21_smooth`, `5n+7_smooth`, `n+2_smooth`, `6n+1_smooth`, `n+1_smooth`, `n-1_p5`, `n-1_631` и др.), аналитическая инверсия $C^{-1} \equiv \text{round\_div}(a N / C) \pmod N$ (`analytic_c_inv`), 2D-редукция Гаусса (`gauss_2d_reduce`), GLV-ускоренная C-редукция (`glv_c_reduce_point`), константантная редукция (`reduce_point_mod_c`), чисто X-координатная рекурсия Виета/Монтгомери по $S_3$ (`s3_next_x_only`, `montgomery_s3_ladder`) и LLL-редукция высокой точности.
2. **`ecdsa_no_lll_attacks.py`** — мгновенные алгебраические O(1)/O(256) атаки без LLL + сверхбыстрая 4×4 атака:
   - `solve_nonce_reuse`: повтор $k$ (включая смену знака $N - k$ и `BIP-62 LOW_S`);
   - `solve_glv_related_nonces` (`H89`): детект $\beta r_1 \equiv r_2 \pmod P$ при $k_2 = \pm \lambda k_1, \pm \lambda^2 k_1$;
   - `solve_known_ratio_nonces` (`H74`): малое отношение $k_2 = \pm c k_1$ на кривой;
   - `solve_single_bit_flip_rowhammer` (`H79`): однобитовый сдвиг $k_2 = k_1 \pm 2^b$ через 256 удвоений;
   - `solve_repeated_128b_half` (`H103`): повтор 128-битной половины с $C \mid w_i$ (всего 2 подписи, 4×4 LLL);
   - `verify_scalar_inverse_relation` (`H123`): проверка $[q]R^{-1} = [C^{-1}]G$.
3. **`ecdsa_c_diff_solver.py`** — C-редукционный LLL-решатель ECDSA HNP и многопоточный C++/GMP-движок (`c_diff_lll_engine.cpp`, `--fast`):
   - базовые/C++ режимы: `solve_diff_c_hnp` (`H4`, `H1`), `solve_direct_c_hnp`, смешанный BIP-62 `LOW_S` (`H141`, `--mode lows`), повтор 128b-половины (`H103`, `--mode h103`), слепой детектор утечки (`H149`, `--mode blind`), разностно-делимые пары (`H45`, `--mode diff_pairs`), джиттер остатка (`H135`, `--mode jitter`), слабый ключ `d < 2^B` (`H108`, `--mode weak_d --d-bits`);
   - расширенные решатели и гибриды: `solve_near_c_divisor_hnp` (`H41` + `H72` + `H141` `LOW_S`), `solve_multi_congruence_c_hnp` (`H16`), `solve_constrained_d_c_hnp` (`H29` + `H47` + `H64` + `H108`), `solve_msb_lsb_c_hnp` (`H138` + `H77`), `solve_shared_prefix_c_hnp` (`H81`), `solve_quadratic_counter_c_hnp` (`H78`), `solve_shared_lcg_multi_key_c_hnp` (`H137`), `solve_coupled_keys_c_hnp` (`H104` + `H109`), `solve_split_group_c_hnp` (`H80`), `solve_bip32_tweaks_c_hnp` (`H102`, `H134`), `solve_multiplicative_rotation_c_hnp` (`H155`), `solve_linear_schnorr_c_hnp` (`H132`, `H136`), `solve_lcg_drift_c_hnp` (`H59`, `H75`), `solve_unknown_hash_c_hnp` (`H110`).
4. **`protocol_attacks.py`** — протокольные, пороговые, кольцевые и твист-атаки:
   - `extract_sextic_twist_e6_remainders` (`H28`) и `extract_invalid_curve_remainders` (`H64`) для извлечения `d mod D_tw`;
   - `solve_adaptor_ptlc_c_hnp` (`H40`, `H140`), единый кросс-протокольный комбайнер `solve_mixed_protocol_c_hnp` (`H43` + Taproot + MuSig2 + Adaptor + твисты), `deanonymize_blind_schnorr_c` (`H73`), `deanonymize_aos_ring_c` (`H105`), `solve_shamir_threshold_c_hnp` (`H106`), `solve_asymmetric_2of2_threshold_c_hnp` (`H139`), `verify_ecdh_c_inheritance` (`H126`).
5. **`forensic_auditor.py`** — единый триаж-конвейер аудита CSV (`--csv`, `--pubkey`, `--d-bits`, `--noise-bits`, `--json`):
   - Этап 1: `Zero-LLL` (`nonce reuse`, `H89 GLV`, `H79 Rowhammer`, `H74 Ratio`);
   - Этап 2: `Semayev S_3` (`H3`);
   - Этап 3: Pareto C-Divisor (`H103`, `H149`, `direct`, `H141 LOW_S`, `H135` джиттер, `H29/H47/H64/H108`, `H41+H141 Near-C`, `H81` префикс, `H45` diff-пары, `H4/H1` `diff`).
6. **`batch_s3_scanner.py`** — батчевый X-only движок Семаева $S_3$ + 2D C-BSGS, `multi_target_c_bsgs` (`H144`) и `xonly_c_birthday_solve` (`H154`).
7. **`glv_cdivisor_lattice.py`** — 5×5 GLV + $C$-делитель решётка поиска ключей в окне `[0, K_max)`.
8. **`interval_solver/` (`c_reducer.py`, `solver_pipeline.py`)** — обобщённый интервальный GLV+C-редуктор `CReducer(C, a, b)` (вкл. `target_stream_jacobi` без делений `H67`) и каскадный редуктор `CReducerCascade` с Kangaroo-движком.

## Запуск тестов и аудит

```bash
# Полный прогон всех self-test модулей «комбайна»
python3 c_divisor_toolkit/run_all_tests.py

# Единый триаж-аудит CSV с подписями
python3 c_divisor_toolkit/forensic_auditor.py --csv path/to/sigs.csv --pubkey 02...

# Слепой детектор утечки C без знания ключа d
python3 c_divisor_toolkit/ecdsa_c_diff_solver.py --csv path/to/sigs.csv --mode blind --modules 5n-21_smooth n+1_smooth

# Многопоточный C++/GMP LLL-поиск по директории CSV
python3 c_divisor_toolkit/ecdsa_c_diff_solver.py --dir path/to/csvs --fast --mode both --threads 8
```
