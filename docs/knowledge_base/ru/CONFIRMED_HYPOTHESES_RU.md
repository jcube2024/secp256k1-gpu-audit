# Сводный каталог подтверждённых гипотез (`H1`–`H160`)

Документ объединяет все **160 экспериментально подтверждённых гипотез** исследования обобщённой `(a, b, C)`-редукции, алгебраической структуры `secp256k1` (и сравнения с NIST P-256, Stark curve, BLS12-381 `Fr`, Ed25519), эндоморфизма `LAMBDA`, секстических твистов, 3-изогений Велу, спариваний Тейта/Вейля, полиномов Семаева `S_3/S_4`, сертификатов простоты и рекурсий Люка, а также криптоаналитических атак (ECDSA, Schnorr, MuSig2, RFC 6979, BIP-32, Taproot BIP-341, Blind Schnorr, AOS-кольца, разделение секрета Шамира, Rowhammer, Adaptor/Threshold, BIP-62 `LOW_S` инвариантность) и ускоренного поиска (`C`-Reducer, DP-Kangaroo, Multi-Target/X-only BSGS).

Верифицирующие скрипты:
- `verify_deep_hypotheses.py` — гипотезы `H1`–`H6` и Теорема 7
- `explore_more_hypotheses.py` — гипотезы `H7`–`H11`
- `verify_20_hypotheses.py` — гипотезы `H12`–`H31`
- `verify_30_hypotheses.py` — гипотезы `H32`–`H61`
- `verify_60_hypotheses.py` — гипотезы `H62`–`H121` (`60/60 PASS` за `141.74s`)
- `verify_39_hypotheses.py` — гипотезы `H122`–`H160` (`39/39 PASS` за `131.16s`)

---

## Серия I (`H1`–`H6`): Базовая `(a, b, C)`-теория, `S_3`, 2D-разложение и C-HNP

| ID | Гипотеза и ключевой результат | Источник |
|---|---|---|
| **H1** | **Обобщённая `(a, b, C)`-редукция:** для любого делителя `C \| (a*N + b)` имеет место `m = (-r * N^-1) mod C = (r * a * b^-1) mod C`, а попарно взаимно простые ветки `(N-1) x (N+1) x (6N+1)` объединяются в составной модуль `D`. | `verify_deep_hypotheses.py`, [`core.py`](../../../c_divisor_toolkit/core.py) (`ab_sector_shift`), `c_reducer.py` (`CReducer`) |
| **H2** | **2D GLV + `C`-divisor решётка `L_D`:** для известного `r_D = k mod D` короткие векторы решётки `{x + y*LAMBDA ≡ 0 (mod D)}` сжимают 2D-шаг в GLV-квадрате `[-2^128, 2^128]^2` до `~sqrt(D)`, оставляя `~2^(256 - log2(D))` кандидатов. | `verify_deep_hypotheses.py`, [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) (`reduce_glv_modulus_lattice`, `solve_glv_c_lattice_3d`, `solve_glv_2d_bsgs`) |
| **H3** | **Semaev `S_3` Виета X-only переход и 2D-поиск Теоремы 7:** X-only шаг по формуле Виета (`x_r + x_{r-2}`) без вычисления `Y` совпадает с аффинным `P + H` (4 `F_p`-умножения + 1 инверсия, либо с батч-инверсией Монтгомери); на 35-битной toy-кривой подтверждено разложение `Q0_D == [q_D]G - r1*H1_tilde + t*H2_plus` и Multi-Key 2D C-BSGS. | `verify_deep_hypotheses.py`, [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) (`run_window_solve`), [`batch_s3_engine.cpp`](../../../c_divisor_toolkit/batch_s3_engine.cpp) |
| **H4** | **Разностная C-редукция в ECDSA HNP (общий неизвестный остаток `r_common mod C`):** при одинаковом неизвестном `k_i mod C_2` (`C_2 = 2*13*83*45751*509879`, `45.52b`) без MSB-утечки дифференциальный LLL по 7 подписям (`6 * 45.5 = 273b > 256b`) восстанавливает `d_priv` (контрольный тест с разными `mod C_2` даёт `False`). | `verify_deep_hypotheses.py`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) (`solve_diff_c_hnp`), [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) |
| **H5** | **Квадратичный закон степеней `S_3` (эффект Лорана/Сомоса):** после взаимного сокращения НОД приведенная степень по `x_1` в цепочке `S_3`-шагов на шаге `r` строго равна `(r // 2)^2 + ((r + 1) // 2)^2` (`[0, 1, 2, 5, 8, 13, 18, 25, 32]`). | `verify_deep_hypotheses.py`, [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) (`s3_poly_chain_mitm`) |
| **H6** | **Батч-инверсия Монтгомери для `Batch-S_3`:** на 200 параллельных цепочках `S_3` стоимость 1 перехода амортизируется за счёт 1 батч-инверсии на 200 точек на шаг. | `verify_deep_hypotheses.py`, [`core.py`](../../../c_divisor_toolkit/core.py) (`s3_step_batch`), `kangaroo_engine.py` (`batch_to_affine_x`), [`batch_s3_engine.cpp`](../../../c_divisor_toolkit/batch_s3_engine.cpp) |

---

## Серия II (`H7`–`H11`): Секстические твисты, Эйзенштейн `Z[omega]`, гетерогенные атаки

| ID | Гипотеза и ключевой результат | Источник |
|---|---|---|
| **H7** | **6 секстических твистов `secp256k1`, `eps_N` и `Phi_3/Phi_6(N)`:** все 6 порядков `P + 1 - tr` для `tr in {±t_H, ±(t_H ± 3y_H)/2}` образуют полный спектр твистов `y^2 = x^3 + b' mod P`; разложены малые факторы `eps_N = 2^256 - N`, `Phi_3(N)`, `Phi_6(N)` и `N^2 + 1`. | `explore_more_hypotheses.py`, [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) (`get_secp256k1_twist_orders`) |
| **H8** | **Пересечения `(N ± 1, P ± 1)`, `(N ± 1, LAMBDA ± 1)` и гладкие комбинации `u*N + v*LAMBDA + c`:** найдены точные малые НОД и сверхгладкие линейные комбинации в кольце `Z[lambda]`. | `explore_more_hypotheses.py` |
| **H9** | **Независимость GLV-сопряжённых (`C \| k` не влечёт `C \| (LAMBDA*k mod N)`) и антиподальное тождество `y`-знака:** для `C \| k` всегда `(N - k) ≡ +1 (mod C)` при `C \| (N - 1)` и `(N - k) ≡ -1 (mod C)` при `C \| (N + 1)`. | `explore_more_hypotheses.py`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) (`solve_diff_lows_c_hnp`, учтено в LLL) |
| **H10** | **Гетерогенная мульти-ветвевая атака + гибрид `MSB + mod C`:** смесь 3 веток (`5n-21_smooth`, `n+2_smooth`, `6n+1_smooth`) ломает `d` в единой `5x5` LLL-решётке по 3 подписям; комбинация `10b MSB + 45.5b mod C_n1` восстанавливает `d` за 5 подписей. | `explore_more_hypotheses.py`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) (`solve_heterogeneous_c_hnp`), [`solve_partial_msb_c_hnp`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) |
| **H11** | **Секторный спектр переносов `mod C` и индексы подгрупп в `F_N^*`:** измерены точные вычеты `P mod C_1`, `P mod C_2` и индексы мультипликативных подгрупп элементов `Gx, Gy, P, BETA, LAMBDA` относительно полного разложения `N - 1`. | `explore_more_hypotheses.py` |

---

## Серия III (`H12`–`H31`): Верифицировано в `verify_20_hypotheses.py` (`20/20 PASS`, `43.64s`)

- **H12:** Точная замкнутая CM-формула `LAMBDA` из `(t_H, y_H)` (`sign = -1`, побитное совпадение = `True`).
- **H13:** Расщепление малых простых в `Z[omega]`: 5 расщепляются (`q ≡ 1 mod 3`), 5 инертны (`q ≡ 2 mod 3`); подтверждены нормы Эйзенштейна (`631 = 29^2 - 29*14 + 14^2`, `7 = 3^2 - 3*1 + 1^2`, `13 = 4^2 - 4*1 + 1^2`, `45751 = 221^2 - 221*15 + 15^2`).
- **H14:** Точное разложение `#E(F_{p^6}) ==` произведению всех 6 секстических твистов (`log2 = 1536b`) и `#E(F_{p^2}) = N * E_quad`; каждый фактор любого из 6 твистов делит `#E(F_{p^6})`.
- **H15:** В `F_N^*` из `2..19` квадратичными вычетами являются `[2, 3, 11, 13]`, кубическими `[5]`; `ord_631(2) = 45` (делит `630/14`), `ord_149(2) = 148`, `ord_45751(2) = 4575`.
- **H16:** Двойной `C`-делитель на соседних nonce (`C1 | k`, `C2 | k+1 => D = C1*C2 = 100.04b`): ключ `d` восстановлен по **3** подписям. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_multi_congruence_c_hnp`)*
- **H17:** Гетерогенная diff-LLL атака по 3 парам из 3 разных веток с 3 **неизвестными** остатками `r_A, r_B, r_C` восстановила `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_split_group_c_hnp`, [`solve_heterogeneous_c_hnp`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py))*
- **H18:** C-divisor разностная LLL-атака для Schnorr (BIP-340, `s = k + e*d mod N`): `d` восстановлен по **7** подписям. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_linear_schnorr_c_hnp`)*
- **H19:** Кросс-ветвевой `C`-Reducer (`D = C1*C2*C3 = 124.14b`): точное совпадение на кривой и формула `m = (-r * N^-1) mod D`. *(реализация: `c_reducer.py` `CReducerCascade`, [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `crt_merge`)*
- **H20:** `S_3` X-only шаг и 4-точечный инвариант `S_4(Q_0, Q_3, Q_1, Q_2) = 0` подтверждены для обобщённого `H_D` в `5N - 21`. *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `solve_s3_collinearity`)*
- **H21:** Точное совпадение последовательности приведенных степеней `S_3`: `[0, 1, 2, 5, 8, 13, 18, 25, 32] == [(r//2)^2 + ((r+1)//2)^2]`.
- **H22:** Пограничный тест (`C = 25170344585191 | N+1`, `m = 6 direct`, `267.7b`): стандарт = `8/8`, центрированный (`d - N/2`, `d_scale = 2`) = `8/8`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_direct_c_hnp`)*
- **H23:** BIP-32 Related-Key C-HNP: мастер-ключ `d_0` восстановлен по **6** подписям с **6 разных** дочерних адресов. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_bip32_tweaks_c_hnp`)*
- **H24:** Фазовый переход LLL (`c_diff_lll_engine`, C++) для `C = 509879` (`19.96b/sig`): `m=13 -> 0/8`, `m=14 -> 8/8`, `m=15 -> 8/8`. *(реализация: [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp), [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `run_batch_cpp`)*
- **H25:** Ортогональность GLV+C базиса `L_D` (предел Минковского `<= 1.075`, дефект `~ 1`): `C1(N-1)=18051648` (`0.441`, `defect=1.002`), `C2(N+1)=50340689170382` (`0.819`, `defect=1.035`), `D=C1*C2` `69.6b` (`0.999`, `defect=1.005`), `D_{5n21}` `145.9b` (`0.666`, `defect=1.004`). *(реализация: [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `reduce_glv_modulus_lattice`)*
- **H26:** Гибрид LCG-дрейфа (`|delta_i| < 2^120`) + C-divisor (`C | k_0`): `d` восстановлен по **3** подписям без знания `delta_i`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_lcg_drift_c_hnp`)*
- **H27:** Структура поля `secp256k1`: `P - 1` (`sm<=35b = 19.11b`: `2 * 3 * 7 * 13441 * ...`), `P + 1` (`sm<=35b = 26.80b`: `2^4 * 7322137 * 45422601869677 * ...`).
- **H28:** Построена секстическая кривая-твист `E_6+` (`y^2 = x^3 + 6 mod P`) порядка `N_6p`; Pohlig–Hellman + BSGS извлёк `d mod 807576465794` (`39.55b`) со 100% точностью. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `extract_sextic_twist_e6_remainders`, [`extract_full_twist_and_velu_remainders`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H29:** Гибрид `E_6+` твиста (`39.55b` от `d`) + ECDSA C-divisor снизил порог с 6 до **5** подписей и восстановил `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_constrained_d_c_hnp`, [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_ecdh_c_twist_hybrid`)*
- **H30:** Среди `|a|,|b|,|c| <= 4` рекордсмен гладкости `|1*N + 1*P + 4|` (`257b`) имеет `sm<=35b = 78.47b`; полная факторизация `y_H` (`128b`): `3 * 79 * 349 * 2698097 * 1359580455984873519493666411` (`cof=1b`).
- **H31:** Универсальность на независимой случайной CM-кривой `p' = 661888433082979` (`50b`), `n' = 50b`, `C | (n'+1)` (`31b`): LLL восстановил `d'` за **5** подписей. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_generic_order_c_hnp`)*

---

## Серия IV (`H32`–`H61`): Верифицировано в `verify_30_hypotheses.py` (`30/30 PASS`, `120.27s`)

- **H32:** Орбита 6 следов секстических твистов `t_0..t_5`: `sum(t_k) == 0`, обе кубические под-орбиты дают сумму `0`, и точно `sum(t_k^2) == 12 * P`; для каждого `k` остаток `(4P - t_k^2)/3` является точным квадратом.
- **H33:** GLV-свёртывание точки `H_C`: при `LAMBDA = q_L * C + r_L` точно `phi(H_C) == [r_L]*H_C - [q_L]*G` (для `C | N - 1`) и `[r_L]*H_C + [q_L]*G` (для `C | N + 1`). *(реализация: [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `glv_fold_hc`)*
- **H34:** Индуцированный остаток `k mod C` через 2D GLV-разложение Бабаи: из `k = k_1 + LAMBDA*k_2 + (c_1*m_1 + c_2*m_2)*N` следует `(k_1 + LAMBDA*k_2 ± (c_1*m_1 + c_2*m_2)) ≡ k (mod C)` (`50/50`). *(реализация: [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `glv_induced_mod_c`)*
- **H35:** Все 4 пересечения `(N ± 1, P ± 1)` управляются только следом `t_H`: `gcd(N-1, P-1) = gcd(P-1, t_H-1) = 6`, `gcd(N+1, P+1) = gcd(P+1, t_H-1) = 2`, `gcd(N-1, P+1) = gcd(P+1, t_H+1) = 16`, `gcd(N+1, P-1) = gcd(P-1, t_H-3) = 2`.
- **H36:** Рекурсия X-only делительных полиномов `psi_m(x)` над `F_P`: координата `x([m]G)` через `x - (psi_{m-1}*psi_{m+1})/psi_m^2` точно совпала с `ec_mul(m, G)` для `m = 2..12`. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `division_poly_x_eval`)*
- **H37:** Характеристическое уравнение Фробениуса `pi^2 - [t]*pi + [p] == O` для `pi(x, y) = (x^p, y^p)` проверено напрямую на нерациональной точке `E(F_{p^2}) \ E(F_p)` CM-кривой.
- **H38:** Явная рациональная 3-изогения Велю `E -> E'(y^2 = x^3 - 189) -> E` над `F_P` (коэффициенты `28, 56 in F_P`) сохраняет порядок `N` и гомоморфизм `phi(2G) == 2*phi(G)`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `velu_3_isogeny_eval`, `velu_3_isomorphism_back_secp`)*
- **H39:** Компрометация MuSig2 по 6 частичным подписям: участник 1 с `C | k_1` полностью раскрывает `d_1` даже при криптостойком случайном 256-битном `k_2` у честного участника 2. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_mixed_protocol_c_hnp`)*
- **H40:** Атака на Adaptor Signatures (PTLC): неизвестный 256-битный адаптер `t_sec` сокращается в разностях; 7 пред-подписей восстанавливают `d` и класс `t_sec mod C` (с точностью до `+1` переноса через `N`). *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_adaptor_ptlc_c_hnp`)*
- **H41:** Обобщённая приближённая делимость (`Near-C-Divisor`): при `k_i = q_i * D + eps_i` (`D = 69.63b`, шум `|eps_i| < 2^20`) 16-мерная 2-блоковая решётка восстановила `d` по **7** подписям. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_near_c_divisor_hnp`, [`solve_repeated_128b_half_extended`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py))*
- **H42:** Multi-target LLL: из одной `8x8` матрицы одновременно восстановлены `d` и все 6 точных частных `q_0..q_5` (`qs_rec == qs_true`). *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `_solve_ab_hnp`)*
- **H43:** Cross-Protocol C-HNP: **3 ECDSA + 3 Schnorr** подписи от одного ключа `d` (недостаточные порознь) в общей `8x8` решётке восстановили `d`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_mixed_protocol_c_hnp`, [`solve_ring_blind_cross_protocol_c_hnp`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H44:** 4-ветвевая неоднородная атака (`5N-21` + `6N+1` + `N+1` + `N-1` = `269.99b`): `d` восстановлен всего за **4** подписи. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_heterogeneous_c_hnp`)*
- **H45:** Разностно-делимые пары при полностью случайных 256-битных nonce (`D | (k_b - k_a)`, `D = 123.14b`): `d` найден по **3** парам. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_diff_divisible_pairs_c_hnp`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode diff_pairs`)*
- **H46:** Signed BIP-62 `low-S` C-HNP: восстановление `d` при активной нормализации `s <= N/2` перебором знаков относительно 0-й подписи (`<= 32` проверок LLL). *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `_solve_ab_hnp`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode lows`)*
- **H47:** При известных 128 младших битах `d` всего **3** подписи с `C_N1P` восстанавливают старшие 128 бит ключа `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_constrained_d_c_hnp`)*
- **H48:** Подтверждены 2-адические валентности `v_2(N-1, N+1, P-1, P+1) = (6, 1, 1, 4)`; комбинированный модуль `2^8 * C_{N+1,odd}` (`52.52b`) восстановил `d` за **5** подписей. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_repeated_128b_half_extended`)*
- **H49:** Эмпирический замер гауссова порога Эрмита в `C-HNP`: `log2(|v_0| / det^(1/dim))` (`-2.138, -6.958, -10.813` для `dim = 8, 9, 10`) строго ниже гауссовой границы (`-0.547, -0.462, -0.386`).
- **H50:** Граничные случаи `CReducer` в `N - 1` и `N + 1` (`k in {C, C+1, 2C-1, N-1}`): 100% совпадение редукции с `[(k - r)//C]G`.
- **H51:** Композиционная коммутативность `C`-Reducer: 2-шаговый каскад (`N-1 -> N+1`) даёт побитно ту же точку, что 1-шаговый спуск по `D = C_1 * C_2`. *(реализация: `c_reducer.py` `CReducerCascade`)*
- **H52:** Тождества Виета из `S_3(x_1, x_2, X) = 0`: формулы суммы `X(P+Q) + X(P-Q)` и произведения `X(P+Q) * X(P-Q)` без `Y`-координат точны (`20/20`). *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `_s3_coeffs`, [`core.py`](../../../c_divisor_toolkit/core.py) `s3_next_x_only`)*
- **H53:** Чистый X-only Монтгомери-леддер на Виета-формуле `S_3` (0 операций с `Y` в цикле) побитно совпал с `ec_mul(k, G)[0]` для случайных 256-битных `k` (`10/10`). *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `montgomery_s3_ladder`)*
- **H54:** Информационный барьер одной точки (`n = 400`, `C | k`): `QR(x/P) = 202/400`, `x mod 16 min/max = 16/36` — одиночная точка неотличима от случайной без алгебраического связывания.
- **H55:** Алгебра `2^256`-сдвигов: `eps_P = 2^32 + 977 = 3^3 * 23 * 79 * 87547`, и точно `eps_N - eps_P == P - N == t_H - 1`.
- **H56:** Циклотомические факторы до `200_000`: для `Phi_3(N)` найден `[3]` (`3 | Phi_3` т.к. `N ≡ 1 mod 3`, все прочие `≡ 1 mod 3`); для `Phi_6(N)` найдены `[7, 19, 139, 1213]` (все `≡ 1 mod 6`).
- **H57:** Квадратичная взаимность Гаусса `(q/N)*(N/q) == (-1)^((q-1)(N-1)/4)` выполнена на `16/16` нечётных факторах (`QR=9, NQR=7`).
- **H58:** `C`-ускоренный интервальный BSGS в 30-битном окне (`C = 564114`, `19.1b`): вместо `sqrt(2^30) = 32768` выполнено `44` baby + `28` giant шагов (ускорение `> 300x`). *(реализация: [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) `_xonly_bsgs_single_base`, [`run_window_solve`](../../../c_divisor_toolkit/batch_s3_scanner.py))*
- **H59:** Атака на линейный счётчик `k_i = k_0 + i*c` с `C | k_0` и неизвестным 150-битным шагом `c`: **3** подписи одновременно восстановили `(d, k_0, c)`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_linear_counter_c_hnp`)*
- **H60:** Алгоритм Миллера и нетривиальное спаривание Вейля `e_7` на `Z/7 x Z/7` твиста `E_6+(F_P)`: подтверждены `e_7^7 == 1`, `e_7 != 1`, билинейность `e_7([3]T_1, [5]T_2) == e_7(T_1, T_2)^15` и кососимметричность. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `weil_pairing`)*
- **H61:** GLV-орбита `(Q, phi(Q), phi^2(Q))`: `sum(X) == 0`, `prod(X) == Y^2 - 7`, и полином Семаева `S_3(x, beta*x, beta^2*x) ≡ 0 (mod P)` тождественно.



---

## Серия V (`H62`–`H121`): Автоморфизмы, твисты, сертификаты Поклингтона/Моррисона, LLL-атаки, другие кривые и E2E (`verify_60_hypotheses.py`)

### Блок A (`H62`–`H71`): Автоморфизмы, твисты, Якоби-редукция, `S_4`, `L_C` и рекурсия Люка

- **H62:** Группа автоморфизмов порядка 6 на `secp256k1`: 6 скаляров `{±1, ±LAMBDA, ±LAMBDA^2}` дают ровно 1 значение `x^3 mod P` и 1 значение `|y|`.
- **H63:** Квадратичный твист `E_quad (y^2 = x^3 - 7)`: `N_quad * Q == O`; биекция `x` vs `-x` выполнена на `200/200` случайных `x` (`E = 102`, `E_quad = 98`). *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `extract_full_twist_and_velu_remainders`)*
- **H64:** Invalid-Curve атака через `b' in 1..19`: по 9 малым простым факторам CRT извлёк `86.26` бит секретного ключа `d`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `extract_invalid_curve_remainders`, [`extract_full_twist_and_velu_remainders`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H65:** Половинная точка `H = [(N+1)/2]Q`: `-7` не является кубом mod `P` (2-кручение вне `F_P`), `x(H)` точно зануляет квартику удвоения (`10/10`).
- **H66:** Спектр `b' in 1..24` покрывает ровно все 6 классов секстических твистов над `F_P` по парам `(квадратичный, кубический)` характеров. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `extract_full_twist_and_velu_remainders`)*
- **H67:** Якоби-инкремент `C`-Reducer (`+H_C`) без единого модульного деления совпал с аффинной цепочкой (`25/25`). *(реализация: `c_reducer.py` `CReducer.target_stream_jacobi`, `kangaroo_engine.py` `CKangarooSolver`)*
- **H68:** Декомпозиция `S_4(x_1, x_2, x_3, x_4) = 0` через общий корень `x_M` двух полиномов `S_3(x_1, x_2, x_M) = 0` и `S_3(x_3, x_4, x_M) = 0` (`15/15`). *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `_s4_resultant_zero`, [`solve_s3_collinearity`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H69:** Базис `L_C` для `N + 1` (`45.52b`): 105-битные координаты `(m_1, m_2)` точно порождают 128-битный GLV-вектор с `C | (k_1 + LAMBDA*k_2)`. *(реализация: [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `reduce_glv_modulus_lattice`)*
- **H70:** Рекурсия следа Люка `t_{r+1} = t_H * t_r - P * t_{r-1}`: подтверждено `N | #E(F_{p^3})` и `#E(F_{p^6}) == product(6 твистов)`.
- **H71:** Универсальная формула `C^-1 ≡ b^-1 * ((a*N + b)//C) (mod N)` подтверждена на всех 5 ветках (`N-1, N+1, 6N+1, 5N-21, 5N+7`). *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `analytic_c_inv`)*

### Блок B (`H72`–`H81`): Атаки на nonce (`Near-C`, Blind Schnorr, Ratio, LCG, Hybrid, Rowhammer, Split-LLL, Prefix)

- **H72:** `Near-C` с известным остатком ± 12b шума (`D = 69.63b`): восстановление `d` за **6** подписей. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_near_c_divisor_hnp`)*
- **H73:** Деанонимизация Blind Schnorr (`C | alpha`): `100% (60/60)` точных связок с **0** ложными срабатываниями. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `deanonymize_blind_schnorr_c`)*
- **H74:** Known-Ratio Nonce (`k_2 = 313*k_1`): поиск `c` на кривой + 1 линейное уравнение восстановили `d` без LLL. *(реализация: [`ecdsa_no_lll_attacks.py`](../../../c_divisor_toolkit/ecdsa_no_lll_attacks.py) `solve_known_ratio_nonces`, [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H75:** LCG-множитель + неизвестный 100b-джиттер (`C | k_0`): **3** подписи восстановили `(d, k_0, d_1, d_2)`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_lcg_drift_c_hnp`)*
- **H76:** Рекорд минимума (`C_5N21 = 145.85b`): direct-атака за **2** подписи и diff-атака (неизвестный `r`) за **3** подписи. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_direct_c_hnp`, [`solve_diff_c_hnp`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py))*
- **H77:** Гибрид 48b LSB-маски (**5** подписей = `240b`) + **1** подпись с `C_N1P` (`45.5b`) восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_msb_lsb_c_hnp`)*
- **H78:** Квадратичный счётчик `k_i = k_0 + i*c_1 + i^2*c_2` (`C | k_0`, 128b `c_1`, 96b `c_2`): **4** подписи восстановили `(d, k_0, c_1, c_2)`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_quadratic_counter_c_hnp`)*
- **H79:** Single-Bit Flip (Rowhammer) на nonce (`bit = 173`): **1** пара подписей восстановила `d` без LLL (`<= 512` инверсий). *(реализация: [`ecdsa_no_lll_attacks.py`](../../../c_divisor_toolkit/ecdsa_no_lll_attacks.py) `solve_single_bit_flip_rowhammer`, [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H80:** Двухгрупповой diff-LLL (4 подписи mod `C_N1P` + 4 mod `C_6N1`, оба остатка `r` неизвестны): `d` найден в `8x8` решётке. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_split_group_c_hnp`)*
- **H81:** Неизвестный 128b префикс `K_hi` + `C_N1P | lo_i`: всего **3** подписи (`4x4` LLL) восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_shared_prefix_c_hnp`)*

### Блок C (`H82`–`H91`): Цепные дроби, сертификаты простоты, вычеты, орбиты, сдвиги и CRT-точки

- **H82:** Цепные дроби: `CF(P/N)[:4] = [1, 2^128b, 1, 1]`, `CF(N/LAMBDA)[:6] = [3, 14, 3, 2, 1, 7]`.
- **H83:** Сертификат простоты Поклингтона для `N`: гладкая часть `F = 147.92b > 128b` и свидетель `a = 7` строго доказывают простоту `N` без факторизации `p_7`.
- **H84:** Тест Моррисона `(N + 1)` в последовательности Люка `V_{N+1}(P=3, 1) ≡ 2 (mod N)` подтверждён для делителей `N + 1`.
- **H85:** Вычеты в `F_P^*` (`BETA^3 == 1`): из `{2, 3, 7, 13441}` `7 -> [7]` (не куб mod `P`!), `2 -> [2, 7]`, `G_x -> [2, 7]`, `G_y -> [2, 3, 7]`.
- **H86:** Тождество `[C]*H_{a,b,C} == [b]*G` и замкнутая сумма орбиты доказаны для `['N-1', 'N+1', '6N+1', '5N-21', '5N+7']`.
- **H87:** Рекордсмен гладкости (`<= 100k`) среди сдвигов `N ± 2^k` (`k <= 64`): `N + 2^5 -> 36.65b` (`sm = 108177497673`).
- **H88:** Рейтинг гладкости (`<= 200k`) 6 твистов `secp256k1`: `[(36.73, 'E_quad'), (23.43, 'E_3-'), (21.03, 'E_6+'), (16.75, 'E_6-'), (3.58, 'E_3+'), (0.0, 'E')]`.
- **H89:** GLV-корреляция nonce (`k_2 = LAMBDA*k_1`): детекция `r_2 ≡ BETA*r_1 (mod P)` + мгновенный взлом `d` за 1 шаг. *(реализация: [`ecdsa_no_lll_attacks.py`](../../../c_divisor_toolkit/ecdsa_no_lll_attacks.py) `solve_glv_related_nonces`, [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H90:** Плотность Дирихле (`8x16` сетка `a, b`): среднее `= 15.43b` (теория `= 14.78b`), топ `(5N+7) -> 56.21b`.
- **H91:** CRT-композиция точек на кривой: редукция `Q_A + Q_B` по `D = lcm(C_N1, C_N1P)` (`68.62b`) точно совпадает с КТО-остатком. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `crt_merge_congruences`, `c_reducer.py` `CReducerCascade`)*

### Блок D (`H92`–`H101`): Kangaroo+C, X-only BSGS, GLV норма, статистика, сектора и `S_3/S_4`

- **H92:** Pollard's Kangaroo + `C_N1`-Reducer в 32b-окне: сведение до `q < 239` решено за `128 + < 489` шагов. *(реализация: `kangaroo_engine.py` `CKangarooSolver`)*
- **H93:** X-only BSGS с `C`-Reducer: хранение только X-координат (+ проверка знака при коллизии) дало 100% точность. *(реализация: [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) `_xonly_bsgs_single_base`, [`multi_target_c_bsgs`](../../../c_divisor_toolkit/batch_s3_scanner.py))*
- **H94:** Эмпирическая граница GLV Бабаи-разложения (`300` случайных скаляров): `max(|k_1|, |k_2|)/sqrt(N) = 0.6209 < 1.0`. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `glv_decompose`)*
- **H95:** Статистика орбиты `<H_C>` (`n = 200`): чётных `Y = 93/200`, `QR(X/P) = 87/200` (идеальный баланс без смещения).
- **H96:** Вырожденный 4-точечный инвариант `S_4(x_1, x_1, x_3, x_4) = 0`: `X(2*P_1)` точно зануляет `S_3(x_3, x_4, X)`. *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `_s4_resultant_zero`, [`solve_s3_collinearity`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H97:** Детерминированная фильтрация на фазовой границе (`m = 6`, `C_N1P`): `10/10` полных восстановлений с **0** ложных срабатываний.
- **H98:** Разложение `[D^-1]Q` в сумму `[m_1/C_1]Q + [m_2/C_2]Q + [m_3/C_3]Q` без умножения на полный `D^-1`. *(реализация: `c_reducer.py` `CReducerCascade.parallel_reduce_zero_r`, `kangaroo_engine.py` `CKangarooSolver`)*
- **H99:** Точный закон мощностей секторов: `N mod C_N1 = 1` (избыток в `r=0`), `N mod C_N1P = C - 1` (дефицит только в последнем секторе `r = C - 1`).
- **H100:** Тест хи-квадрат `X([k]G) mod 13` при `13 | k` (`n = 650`): `chi^2 = 11.56 < 35` — полная статистическая независимость `X` от `mod C`.
- **H101:** Апериодичность `S_3`-цепочки по `H_C`: **1002** последовательных X-координат попарно различны.

### Блок E (`H102`–`H111`): Taproot, Повтор половин, Cross-Chain, AOS, Шамир, Row/Weak-key, Unknown-Hash, Фазовый барьер

- **H102:** Taproot BIP-341: **6** подписей с разных Taproot-скрипт-веток восстановили исходный внутренний ключ `d_int`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_mixed_protocol_c_hnp`, [`solve_ring_blind_cross_protocol_c_hnp`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H103:** Повтор 128b-половины `k_i = w_i*(1 + 2^128)` при `C_N1P | w_i`: всего **2** подписи (`4x4` LLL) восстановили `d`. *(реализация: [`ecdsa_no_lll_attacks.py`](../../../c_divisor_toolkit/ecdsa_no_lll_attacks.py) `solve_repeated_128b_half`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_repeated_128b_half_extended`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode h103`)*
- **H104:** Cross-Chain Replay (`k_B = k_A + q*C_5N21`): **2** пары подписей (`4x4` LLL) восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_diff_divisible_pairs_c_hnp`)*
- **H105:** Деанонимизация 5-членного AOS-кольца (**6** подписей, `C | k`): однозначно найден реальный подписант `j = 2` и его ключ `d`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `deanonymize_aos_ring_c`, [`solve_ring_blind_cross_protocol_c_hnp`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H106:** Совместный взлом схемы Шамира `(2, 3)` с `C_5N7` (`106.5b`): по **2** подписи с каждой доли (не решаемых порознь!) в `9x9` LLL восстановили `d_0` и `a_1`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_shamir_threshold_c_hnp`)*
- **H107:** Статус Монтгомери/4-кручения на 6 твистах `secp256k1`: `N_j mod 4 = {'E': 1, 'E_quad': 3, 'E_3+': 0, 'E_3-': 1, 'E_6+': 0, 'E_6-': 3}` (базовая `E` нечётна — форма Монтгомери невозможна над `F_P`). *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `extract_full_twist_and_velu_remainders`)*
- **H108:** Слабый 128b ключ `d < 2^128` + `C_N1P`: всего **3** подписи восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_constrained_d_c_hnp`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode weak_d`)*
- **H109:** Cross-Key Coupled C-HNP (`C_5N21 | (k_B - k_A)`): **4** пары (`7x7` LLL) одновременно восстановили оба ключа `d_A` и `d_B`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_coupled_keys_c_hnp`)*
- **H110:** Unknown-Hash ECDSA (неизвестные 64b `z_i` + `C_5N21 | k_i`): **4** подписи `(r, s)` без хэшей восстановили `d` и все 4 скрытых `z_i`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_unknown_hash_c_hnp`)*
- **H111:** Резкий фазовый барьер `C_N1P` (`45.52b`): при `m = 5` успех `0/5` (`227.6b < 256b`), при `m = 6` успех `5/5` (`273.1b > 256b`).

### Блок F (`H112`–`H121`): Межкривые стандарты, Матрицы `Z[omega]`, Деревья, Тождества, Мульти-сдвиги и E2E

- **H112:** NIST P-256: `sm<=200k(N-1) = 68.36b`, `sm(N+1) = 14.20b` (`C_best = 378059953041213003408`); LLL-верификация пройдена. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `CURVE_PROFILES`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_generic_order_c_hnp`)*
- **H113:** Stark curve: `sm<=200k(N-1) = 2.58b`, `sm(N+1) = 27.09b` (`C_best = 143295376`, `m_need = 11`). *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_generic_order_c_hnp`)*
- **H114:** BLS12-381 `Fr` (`2^32 | r-1`): `sm<=200k(r-1) = 71.54b`, `sm(r+1) = 12.25b`; LLL восстановил `d` за **5** подписей. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_generic_order_c_hnp`)*
- **H115:** Сравнительный индекс гладкости `N±1` (`<= 200k`): `BLS12_381_r (71.54b) > NIST_P256 (68.36b) > StarkCurve (27.09b) > secp256k1 (26.56b)`.
- **H116:** Целочисленная `2x2` матрица эндоморфизма в `ker(Z[omega])`: `det(B) == N`, `M^2 + M + I == 0`, вектор `(-b_1, a_1 - b_1)` в ядре. *(реализация: [`glv_cdivisor_lattice.py`](../../../c_divisor_toolkit/glv_cdivisor_lattice.py) `glv_kernel_matrix_2x2`)*
- **H117:** 3-уровневое дерево `C`-Reducer (`C_1 * C_2 * C_3 = 123.14b`): сжатие `k -> q_3` (`133b`) и обратимая сборка точны. *(реализация: `c_reducer.py` `CReducerCascade`)*
- **H118:** Алгебраическая разность произведений пар твистов: `4*(N_{3+}*N_{6+} - N*N_q) == 3*t_H^2 - 6*t_H*y_H - 9*y_H^2` (точно).
- **H119:** Инвариантность C-HNP LLL к перестановкам и обратному порядку подписей: `3/3` перестановок восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_diff_c_hnp`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp))*
- **H120:** Скан взаимной простоты (`a <= 12`, `|b| <= 12`): все `gcd(aN + b, N) == 1`; топ-3: `(56.21b, 5*N+7, 83614612769922828)`, `(52.06b, 11*N+4, 4706645753016693)`, `(50.18b, 5*N+1, 1273250974855842)`. *(константы в [`core.py`](../../../c_divisor_toolkit/core.py) `KNOWN_MODULES`)*
- **H121:** Полный сквозной E2E-конвейер (`S_3`-цепочка точек -> `C-HNP` LLL -> извлечение `q_i` -> `C`-Reducer -> ECDSA-верификация): 100% успех. *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `audit_signatures`, [`run_all_tests.py`](../../../c_divisor_toolkit/run_all_tests.py))*


---

## Серия VI (`H122`–`H160`): Изогении Велу, спаривание Тейта, MuSig2/BIP-32/`LOW_S`, слепой детектор, Ed25519 и Golden Suite (`verify_39_hypotheses.py`)

### Блок G (`H122`–`H131`): Эндоморфизм `E_quad`, `k^-1`, `Z[omega]`, 3-изогения Велу, наследование в ECDH, Корначчия и Тейт

- **H122:** GLV-эндоморфизм `(BETA*x, y)` действует на квадратичном твисте `E_quad` с простым фактором `q = 13` и собственными значениями `x^2 + x + 1 ≡ 0 (mod 13)` -> `[3, 9]`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `twist_glv_eigen_decompose`)*
- **H123:** Инверсная связка `k = q*C`: для точки `R_inv = [k^-1 mod N]G` строго выполняется `[q]R_inv == [C^-1 mod N]G` (`10/10`). *(реализация: [`ecdsa_no_lll_attacks.py`](../../../c_divisor_toolkit/ecdsa_no_lll_attacks.py) `verify_scalar_inverse_relation`, [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) `solve_inverse_point_c_bsgs`)*
- **H124:** Расщепление малых простых факторов `N±1` в кольце Эйзенштейна `Z[omega]` (`u^2 - u*v + v^2 = p`): `{7: (1, 3), 13: (1, 4), 19: (2, 5), 43: (1, 7)}`.
- **H125:** 3-изогения Велу на твисте `E_quad`: ядро `{O, T, -T}` с `x_T = 0` переводит кривую `y^2 = x^3 - 7` в `y'^2 = x'^3 - 27*b_q (mod P)` с точным гомоморфизмом `phi(7*Q) == 7*phi(Q)`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `velu_3_isogeny_eval`)*
- **H126:** Наследование `C`-делимости в ECDH: при `C_N1P | a` и произвольном случайном 256b `b`, общий секрет `S = [b]([a]G)` удовлетворяет `[C^-1]S == [(a//C)*b]G` (`50/50`). *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `verify_ecdh_c_inheritance`, [`solve_ecdh_c_twist_hybrid`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H127:** Мультипликативные орбиты подгрупп `U_f` в `F_N^*` (`f = [6, 3, 149]`): сумма всех точек орбиты на кривой точно равна `O`.
- **H128:** Точное разложение Корначчии `P = a^2 + a*b + b^2` (`a` — `126b`, `b` — `128b`) и след Фробениуса `N = P + 1 - (2a + b)`.
- **H129:** Полное нецикличное 3-кручение `E_quad[3] ≅ Z/3 x Z/3`: доказано `9 | N_quad`, `[N_quad//3]P == O` для всех точек кривой, `28` — куб mod `P`, и `psi_3(x_T) == 0 (mod P)`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `_pohlig_hellman_prime_power`, [`extract_full_twist_and_velu_remainders`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H130:** Приведённое спаривание Тейта порядка `r = 7` на твисте `E_6+` над `F_{p^2}`: подтверждены `e^7 == 1`, `e != 1` и билинейность `e(2P, Q) == e(P, Q)^2`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `tate_pairing_fp2`)*
- **H131:** Сравнительная `500k`-гладкость орбит `secp256k1`: `{'N-1': 24.11, 'N+1': 26.56, 'P-1': 19.11, 'P+1': 4.0, 'N_quad-1': 21.09, 'N_quad+1': 13.28}`.

### Блок H (`H132`–`H141`): MuSig2, RFC 6979, BIP-32, джиттер, Schnorr, LCG-Batch, MSB-гибрид, Threshold, Adaptor и `LOW_S`

- **H132:** MuSig2 (`KeyAgg a_A` + случайный `k_B` Боба, `C_5N21 | k_A`): частичная подпись Алисы `s_A` раскрывает долю `d_A` соподписанту за **2** раунда. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_mixed_protocol_c_hnp`, [`solve_ring_blind_cross_protocol_c_hnp`](../../../c_divisor_toolkit/protocol_attacks.py))*
- **H133:** Faulty RFC 6979 (выравнивание `k` по границе `C_N1P`): статический ключ `d` восстановлен за **6** подписей `SHA-256`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_direct_c_hnp`)*
- **H134:** BIP-32 Non-Hardened атака: **6** одноразовых подписей разных дочерних ключей `d_i = d_master + tweak_i` в единой LLL-решётке взломали `d_master`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_bip32_tweaks_c_hnp`, [`solve_unknown_hash_c_hnp`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py))*
- **H135:** Битовый джиттер `k_i ≡ {0, 1} (mod C_5N21)`: **2** подписи и `<= 4` вызова LLL восстановили `d` при неизвестном шуме. *(реализация: [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `_solve_residue_jitter_2sigs`, [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_repeated_128b_half_extended`, [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode jitter`)*
- **H136:** Линейный Schnorr (`s = k + e*d`) без модульных инверсий `s_i^-1`: **6** подписей с `C_N1P` восстановили `d` в LLL. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_linear_schnorr_c_hnp`)*
- **H137:** Batch-LLL общего LCG-PRNG (`C_5N21 | k_0` + 50b джиттер на шагах): все **3** разных ключа `(d_1, d_2, d_3)` взломаны совместно из **6** суммарных подписей. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_shared_lcg_multi_key_c_hnp`)*
- **H138:** Гибрид `32b-MSB + C_N1P` (`q_i < 2^178.5`): **4** подписи (`6x6` LLL вместо `8x8`) восстановили `d`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_partial_msb_c_hnp`)*
- **H139:** Разнородный Threshold `2-из-2` (`C_5N21 | k_1` + короткий `64b`-нонс `k_2`): **4** подписи (`10x10` LLL) восстановили `d`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_asymmetric_2of2_threshold_c_hnp`)*
- **H140:** Adaptor пре-подписи (скрытые `140b` адаптор `t` и ключ `d` при `C_5N21 | k_i`): разностный LLL восстановил `d` и раскрыл точный адаптор `t`. *(реализация: [`protocol_attacks.py`](../../../c_divisor_toolkit/protocol_attacks.py) `solve_adaptor_ptlc_c_hnp`)*
- **H141:** Знаковая инвариантность BIP-62 `LOW_S` (`min(s_i, N - s_i)`) в `C-HNP`: т.к. `(-k)*C^-1 ≡ -q (mod N)` сохраняет малость `|q|`, `8/8` комбинаций знаков (и прямой `pub_sigs` без перебора!) взламывают `d` с **1** вызова LLL. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_direct_c_hnp`, [`solve_diff_lows_c_hnp`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py), [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `_solve_mixed_low_s_direct`)*

### Блок I (`H142`–`H150`): DP-Kangaroo, Порог `C_52b`, Multi-Target, GLV `C^-1`, Branchless, Парето, X-рекурсия и Слепой детектор

- **H142:** Distinguished-Point (DP) Kangaroo + `CReducer` в 38b-окне (`q < 15228`, `X & 7 == 0`): коллизия найдена за `61` шаг при хранении лишь `9` DP-точек в RAM. *(реализация: `kangaroo_engine.py` `CKangarooSolver`, `KangarooSolver`)*
- **H143:** Точный фазовый порог для `C_52b` (`52.52b`): при `m = 4` успех `0/5`, при `m = 5` успех `5/5` (`100%` на 5 подписях).
- **H144:** Multi-Target `C`-BSGS (`34b` окно, `16` случайных целей): одна 32-элементная Baby-таблица решила все `16/16` целей. *(реализация: [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) `multi_target_c_bsgs`)*
- **H145:** GLV-ускорение `[C_N1P^-1]P`: обратный скаляр `(N+1)//C` длиной `211b` разложен в GLV-пару `(125b, 127b)`. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `glv_c_reduce_point`, `c_reducer.py` `_j_glv_mul`)*
- **H146:** Branchless `C`-редукция без ветвления на `r == 0` через сдвиг `+[C - r]G` и `-G`: `50/50` побитовых совпадений. *(реализация: `c_reducer.py` `CReducer.reduce_known_r_branchless`, `kangaroo_engine.py` `CKangarooSolver`)*
- **H147:** Кривая Парето по всем 5 ветвям `(name, bits, min_sigs, LLL ms)`: `[('N-1', 24.11, 11, 28079.7), ('N+1', 45.52, 6, 2053.57), ('6N+1', 54.52, 6, 1942.74), ('5N+7', 129.53, 3, 163.95), ('5N-21', 145.85, 2, 41.32)]`. *(порядок `PARETO_MODULE_ORDER` в [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py))*
- **H148:** Чисто X-координатная рекурсия `S_3` Виета: зная лишь `x(P)` и `x(2P)`, точно вычислены `x(3P)..x(12P)` (`10/10`) без единой `Y`-координаты. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `s3_next_x_only`, [`montgomery_s3_ladder`](../../../c_divisor_toolkit/core.py), [`forensic_auditor.py`](../../../c_divisor_toolkit/forensic_auditor.py) `solve_s3_collinearity`)*
- **H149:** Слепой детектор `C_N1P`-утечки без знания `d` (по мин. норме LLL с `rw[m+1] != 0`): `max(C|k) = 256.44b < min(rand) = 263.42b` (`AUC = 1.00`). *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `blind_detect_c_leak`, [`blind_detect_diff_c_leak`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py), [`c_diff_lll_engine.cpp`](../../../c_divisor_toolkit/c_diff_lll_engine.cpp) `--mode blind`)*
- **H150:** Вырожденные крайние случаи `C`-редукции (`O`, `[C]G`, `[C-1]G -> O`, `N-C`, `CReducer.target_stream`): `5/5` без ошибок. *(реализация: `c_reducer.py` `CReducer`, `kangaroo_engine.py` `CKangarooSolver`)*

### Блок J (`H151`–`H160`): Ed25519, Гомогенизация `S_3`, CM-кофакторы, Birthday, Ротация ключей, Тождества, Гаусс `L_C` и Golden Suite

- **H151:** Кривая Ed25519 (`L` — `253b`): `L - 1 = 7.04b`, `L + 1 = 12.82b`, рекордный сдвиг `1*L - 9 = 61.44b`; `C-HNP` LLL над `L` восстановил `d` за **6** подписей. *(реализация LLL: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_generic_order_c_hnp`; план переноса ядер: `TASK_PLAN_ED25519.md`)*
- **H152:** Проективно гомогенизированный `S_3(X_i : Z_i)` при `Z_1 = 0` (`P_1 = O`): точно редуцируется в `(Z_2*X_3 - X_2*Z_3)^2` (`20/20`). *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `s3_poly_homog`)*
- **H153:** Расщепление 4 CM-кофакторов (`K_L, K_L2, K_B, K_B2 <= 50k`): `{'K_L': [], 'K_L2': [3], 'K_B': [7], 'K_B2': [3, 139, 277, 463, 3109]}` — все простые факторы `> 3` сравнимы с `1 (mod 3)`.
- **H154:** X-only Birthday-поиск в `57.5b`-окне (`q < 4096`, `<= 180+180` точек): `5/5` успехов при теоретической границе `sqrt(4096) = 64`. *(реализация: [`batch_s3_scanner.py`](../../../c_divisor_toolkit/batch_s3_scanner.py) `xonly_c_birthday_solve`)*
- **H155:** Мультипликативная ротация ключей `d_i = u_i*d_master` при `C_N1P | k_i`: **6** подписей разных ключей взломали `d_master`. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `solve_multiplicative_rotation_c_hnp`)*
- **H156:** Верхняя граница переполнения `k` вблизи `N` (`q = q_top - 1..6`): `C`-редукция и центрированный LLL на 100% устойчивы. *(реализация: [`ecdsa_c_diff_solver.py`](../../../c_divisor_toolkit/ecdsa_c_diff_solver.py) `_solve_ab_hnp`)*
- **H157:** Тождества следов Фробениуса на 6 твистах `secp256k1`: точно `sum_{j=1}^6 t_j == 0` и `sum_{j=1}^6 t_j^2 == 12*P`.
- **H158:** Топ-5 сдвигов `a*N + b` в окне `a <= 5, |b| <= 50` (`<= 200k`): `(73.45b, 5*N+7)`, `(70.51b, 5*N-21)`, `(55.05b, 1*N+31)`, `(54.63b, 2*N+41)`, `(51.4b, 2*N-31)`.
- **H159:** Редукция Гаусса 2D базиса `(m_1, m_2)` для `L(mod)`: граница Минковского `< sqrt(2*mod)` достигнута для `[('N', 127.87b), ('C_N1P', 22.47b), ('C_5N7', 58.95b)]`. *(реализация: [`core.py`](../../../c_divisor_toolkit/core.py) `gauss_2d_reduce`)*
- **H160:** **Golden Suite 160**: полная перекрёстная согласованность всех 5 эталонных `(a, b, C)`-ветвей (`N-1`, `N+1`, `6N+1`, `5N-21`, `5N+7`) — делимость, аналитическая `C^-1`, `C`-редукция/`CReducer` и `C-HNP` LLL — 100% успех. *(регрессия: [`run_all_tests.py`](../../../c_divisor_toolkit/run_all_tests.py))*
