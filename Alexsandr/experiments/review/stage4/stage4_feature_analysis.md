# Stage 4 — анализ признаков

Последовательное добавление групп использует одну базовую конфигурацию. Абляции E24 используют выбранные в апреле параметры E24 и тот же протокол.

| Модель | Контроль | Δ nDCG | 95% ниж. | 95% верх. |
| --- | --- | --- | --- | --- |
| E21 | E20 | 0.000682 | -0.001297 | 0.002675 |
| E22 | E21 | 0.000466 | -0.000390 | 0.001363 |
| E23 | E22 | 0.000331 | -0.000955 | 0.001616 |
| E24 | E23 | -0.000071 | -0.001543 | 0.001380 |
| E20 | E06a | -0.000619 | -0.002935 | 0.001755 |
| E24-coarse-0-refit | E06a | 0.000649 | -0.002008 | 0.003276 |
| E24-coarse-0-refit | EASE Personalized Fallback | -0.000041 | -0.002711 | 0.002659 |
| E24-without-cf | E24-coarse-0 | -0.001457 | -0.003170 | 0.000192 |
| E24-without-context | E24-coarse-0 | 0.000955 | -0.000565 | 0.002540 |
| E24-without-content | E24-coarse-0 | -0.000087 | -0.001787 | 0.001625 |
| E24-without-financial | E24-coarse-0 | -0.000777 | -0.002377 | 0.000826 |
| E24-without-recency | E24-coarse-0 | 0.000535 | -0.000977 | 0.002087 |

## E24-coarse-0-refit

| Группа | Сумма средних |SHAP| |
| --- | --- |
| cf | 1.705485 |
| behavior | 1.266902 |
| content | 0.485409 |
| financial | 0.234350 |
| context | 0.015525 |

| Признак | Средний |SHAP| |
| --- | --- |
| cf__E12_time_normalized | 0.267218 |
| cf__E12_time_rank | 0.254321 |
| cf__top10 | 0.245962 |
| behavior__seen | 0.206493 |
| behavior__recent_buy_count_7d | 0.129856 |
| cf__E09_rank | 0.128127 |
| behavior__buy_decay_tau_14 | 0.115552 |
| cf__rank_min | 0.112610 |
| content__tfidf_last5 | 0.104230 |
| content__tfidf_max | 0.096551 |
| behavior__decayed_popularity | 0.096540 |
| financial__relative_vol_90 | 0.093281 |
| behavior__buy_decay_tau_90 | 0.090462 |
| behavior__unique_buyers_180d | 0.087315 |
| cf__E13_normalized | 0.085510 |
| behavior__buy_decay_tau_180 | 0.082640 |
| content__onehot_mean | 0.078377 |
| content__onehot_weighted | 0.075082 |
| content__onehot_profile | 0.072580 |
| cf__E07_raw | 0.070028 |
| cf__confidence_max | 0.067123 |
| behavior__last_interaction_rank | 0.063412 |
| cf__confidence_mean | 0.054818 |
| cf__rank_mean | 0.053205 |
| behavior__unique_buyers_90d | 0.051364 |
| cf__E11_rank | 0.048954 |
| behavior__unique_buyers_14d | 0.045095 |
| cf__E13_raw | 0.042289 |
| financial__vol_180 | 0.041727 |
| cf__E12_time_self | 0.041479 |

## E24-coarse-0

| Группа | Сумма средних |SHAP| |
| --- | --- |
| cf | 1.551423 |
| behavior | 1.392836 |
| content | 0.453318 |
| financial | 0.219030 |
| context | 0.081009 |

| Признак | Средний |SHAP| |
| --- | --- |
| cf__E12_time_normalized | 0.300766 |
| cf__E12_time_rank | 0.238280 |
| behavior__seen | 0.201652 |
| cf__confidence_mean | 0.186783 |
| behavior__recent_buy_count_180d | 0.148869 |
| content__onehot_profile | 0.119354 |
| behavior__unique_buyers_7d | 0.115199 |
| behavior__buy_decay_tau_90 | 0.113083 |
| cf__E13_rank | 0.110537 |
| behavior__recent_buy_count_14d | 0.096850 |
| cf__rank_mean | 0.096044 |
| behavior__recent_buy_count_90d | 0.093408 |
| behavior__buy_decay_tau_14 | 0.088093 |
| content__tfidf_last5 | 0.078335 |
| cf__confidence_max | 0.076039 |
| content__tfidf_profile | 0.070870 |
| cf__E13_normalized | 0.070558 |
| behavior__unique_buyers_14d | 0.066169 |
| cf__top10 | 0.065142 |
| cf__E08_raw | 0.064418 |
| behavior__share_of_buys | 0.059830 |
| behavior__buy_decay_tau_180 | 0.053094 |
| financial__vol_180 | 0.050225 |
| behavior__unique_buyers_180d | 0.048767 |
| behavior__unique_buyers_90d | 0.046628 |
| content__tfidf_max | 0.045314 |
| context__user_active_days | 0.041420 |
| behavior__last_buy_rank | 0.039869 |
| cf__E08_item_norm | 0.037735 |
| cf__E13_raw | 0.037129 |

SHAP и абляции описывают поведение модели на этом протоколе. Вклад отдельного признака зависит от других признаков.
