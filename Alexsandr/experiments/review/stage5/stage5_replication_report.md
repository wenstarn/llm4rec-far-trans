# Воспроизведение коллег

| method | protocol | candidates | reported | reproduced | delta |
| --- | --- | --- | --- | --- | --- |
| Vladislav llmrec_encoder | dev_vladislav_2000 | full catalog | 0.0470 | 0.0470 | 0.0000 |
| Vladislav original_text_cbf | dev_vladislav_2000 | full catalog | 0.0464 | 0.0464 | -0.0000 |
| Vladislav One-hot | dev_vladislav_2000 | full catalog | 0.0387 | 0.0387 | 0.0000 |
| Vladislav Qwen | dev_vladislav_2000 | full catalog | 0.0366 | 0.0352 | -0.0014 |
| Ivan MeanSim | dev_ivan_500 | CBF Top-50 | 0.0344 | 0.0344 | -0.0000 |
| Ivan MaxSim | dev_ivan_500 | CBF Top-50 | 0.0341 | 0.0341 | -0.0000 |
| Ivan MeanSim full catalog | dev_ivan_500 | full catalog | — | 0.0431 | — |
| Ivan MaxSim full catalog | dev_ivan_500 | full catalog | — | 0.0464 | — |

Иван: 500 пользователей и исходный порядок CBF Top-50 из Stage 0. До пяти последних уникальных
Buy ISIN. MeanSim коллеги использует нормализованный centroid. При равенстве округлённых оценок
сохраняется порядок CBF. Full catalog использует то же семантическое представление.

Владислав: исходные четыре поля для One-hot и Qwen. Для оригинального LLM-Rec используется
prompt из преподавательского кода, исходная Qwen3-1.7B, два TF-IDF представления и 160 токенов.
Числа коллег в таблице округлены до опубликованной точности. Код коллег использовал Apple MPS.
Здесь совпадают протоколы и ревизии, возможны вычислительные расхождения между платформами.
