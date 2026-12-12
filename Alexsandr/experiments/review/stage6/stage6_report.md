# FAR-Trans · Stage 6

Вмешательство — zero-shot переупорядочение фиксированного пула до 100 активов. Основное сравнение — выбранная в апреле E34 и исходный S2 на июньских 2000 пользователях. Целевая метрика — nDCG@10 по всей когорте.

## Покрытие кандидатов и oracle

| cutoff | method | k | recall | oracle_ndcg | original_ndcg | oracle_headroom |
| --- | --- | --- | --- | --- | --- | --- |
| 2021-04-30 | S2 | 10 | 0.1289 | 0.1338 | 0.1028 | 0.0310 |
| 2021-04-30 | S2 | 20 | 0.1446 | 0.1477 | 0.1028 | 0.0449 |
| 2021-04-30 | S2 | 50 | 0.1645 | 0.1655 | 0.1028 | 0.0627 |
| 2021-04-30 | S2 | 100 | 0.1712 | 0.1715 | 0.1028 | 0.0687 |
| 2021-04-30 | S1 | 10 | 0.1238 | 0.1289 | 0.0953 | 0.0336 |
| 2021-04-30 | S1 | 20 | 0.1436 | 0.1470 | 0.0953 | 0.0518 |
| 2021-04-30 | S1 | 50 | 0.1584 | 0.1594 | 0.0953 | 0.0642 |
| 2021-04-30 | S1 | 100 | 0.1704 | 0.1709 | 0.0953 | 0.0756 |
| 2021-06-01 | S2 | 10 | 0.0787 | 0.0829 | 0.0593 | 0.0236 |
| 2021-06-01 | S2 | 20 | 0.0922 | 0.0953 | 0.0593 | 0.0360 |
| 2021-06-01 | S2 | 50 | 0.1044 | 0.1065 | 0.0593 | 0.0472 |
| 2021-06-01 | S2 | 100 | 0.1123 | 0.1131 | 0.0593 | 0.0538 |
| 2021-06-01 | S1 | 10 | 0.0775 | 0.0814 | 0.0582 | 0.0232 |
| 2021-06-01 | S1 | 20 | 0.0889 | 0.0920 | 0.0582 | 0.0338 |
| 2021-06-01 | S1 | 50 | 0.1045 | 0.1065 | 0.0582 | 0.0483 |
| 2021-06-01 | S1 | 100 | 0.1141 | 0.1148 | 0.0582 | 0.0566 |
| 2021-06-01 | S3 | 10 | 0.0789 | 0.0830 | 0.0589 | 0.0241 |
| 2021-06-01 | S3 | 20 | 0.0889 | 0.0920 | 0.0589 | 0.0330 |
| 2021-06-01 | S3 | 50 | 0.1029 | 0.1050 | 0.0589 | 0.0460 |
| 2021-06-01 | S3 | 100 | 0.1106 | 0.1117 | 0.0589 | 0.0528 |
| 2021-06-01 | S4 | 10 | 0.0800 | 0.0840 | 0.0603 | 0.0237 |
| 2021-06-01 | S4 | 20 | 0.0927 | 0.0958 | 0.0603 | 0.0355 |
| 2021-06-01 | S4 | 50 | 0.1033 | 0.1053 | 0.0603 | 0.0450 |
| 2021-06-01 | S4 | 100 | 0.1115 | 0.1122 | 0.0603 | 0.0519 |
| 2021-06-01 | S5 | 10 | 0.0797 | 0.0838 | 0.0602 | 0.0236 |
| 2021-06-01 | S5 | 20 | 0.0930 | 0.0961 | 0.0602 | 0.0359 |
| 2021-06-01 | S5 | 50 | 0.1040 | 0.1061 | 0.0602 | 0.0459 |
| 2021-06-01 | S5 | 100 | 0.1136 | 0.1141 | 0.0602 | 0.0540 |
| 2021-06-01 | S6 | 10 | 0.0782 | 0.0823 | 0.0589 | 0.0234 |
| 2021-06-01 | S6 | 20 | 0.0921 | 0.0953 | 0.0589 | 0.0364 |
| 2021-06-01 | S6 | 50 | 0.1035 | 0.1056 | 0.0589 | 0.0467 |
| 2021-06-01 | S6 | 100 | 0.1129 | 0.1135 | 0.0589 | 0.0546 |

Oracle использует полную релевантную выдачу для IDCG. Он задаёт верхнюю границу качества внутри заданного пула.

## Конфигурация, зафиксированная до июньского LLM inference

```json
{
  "models": {
    "E31": {
      "repo": "Qwen/Qwen3-4B",
      "revision": "350135a4de9a3407be836fa238cccc1d61503a85",
      "size_gb": 8.1
    },
    "E33": {
      "repo": "Qwen/Qwen3-Reranker-0.6B",
      "revision": "fd9fb1d26c07223ced488065909faf522e29cc7d",
      "size_gb": 1.21
    }
  },
  "source": "S2",
  "validation_cutoff": "2021-04-30",
  "validation_users": 500,
  "validation_users_hash": "7cc3602c01a1586328fc94501ea9ced0b43d417239d3dd1818e7a4c94700a6dc",
  "pilot_users": 100,
  "seed": 42,
  "validation_candidate_hashes": {
    "S2-100": "bf9878bfab119bcc6862d536df0d7d4fa45d39c6533bac35d9e07fd5be06b7b9",
    "S2-50": "cbfbad3fc3f39ce3f068940cd24640a37434bcbe922a5da0222a1f6597b18144",
    "S2-20": "9ebcca0d4f6f0b56044f4ed7adee65727579f3cd4ad69d0d945d770e67a41376",
    "S2-10": "aebed87eabd4df2cc711ca2b9e9b3a5e611627d1cd5ca4f7a248a7ab85880665",
    "S1-100": "8943d126188b4fa51429e8e853d9b0a8eb663abda37a20182e905503089774f3",
    "S1-50": "dc9acd1aa0ed823e5fa3919039c24fe5f402d51e278c5b70d9786d7237ee7d13",
    "S1-20": "63ddb6c554307e65dc0c34eb92fdb12374fd9d6f4059ccec194ee8273ade028c",
    "S1-10": "c8d49f3fc8852a2134f06206ee2fcd8a00c06b0ffc9793c7a10fadc6b7c906b3"
  },
  "inputs": {
    "stage4_selected": "E24-coarse-0",
    "stage51": "eccb030fb4bcad5676c58725d3404e501906738a2d336ba012ab06449e3799e9"
  },
  "point_budget": 20,
  "list_budget": 20,
  "fusion_budget": 20,
  "alpha": 0.025,
  "fusion_method": "minmax",
  "point_history": "H2",
  "list_history": "H2",
  "point_instruction": "Predict purchases within 30 days using only the supplied historical data. Repeat purchases are eligible. Sales are historical observations. Ignore external market knowledge, investment returns, risk and diversification.",
  "list_prompt": "Predict purchases within 30 days using only the supplied historical data. Repeat purchases are eligible. Sales are historical observations. Ignore external market knowledge, investment returns, risk and diversification. Return only a JSON object {\"ranking\": [...]} containing {count} distinct candidate IDs in descending purchase relevance.",
  "prompt_hash": "c68c0bbe44257f4e0f9b4d1a772ed10ca62791d36c3f2018edc20e17f8ee0f58",
  "information": "I2",
  "max_retries": 1,
  "compact_plan": true,
  "fallback": "original order for invalid listwise response or any missing point score",
  "criterion": "April nDCG@10 All; ties prefer smaller alpha and K in fusion",
  "listwise_secondary_fusion": {
    "k": 20,
    "fusion_method": "rrf-5",
    "alpha": 0.5,
    "label": "list/rrf-5/0.5",
    "ndcg_at_10": 0.1032872540797136
  }
}
```

## Результаты

| method | ndcg_at_10 | ndcg_at_10_nonempty | new_recall_at_10 | repeat_recall_at_10 |
| --- | --- | --- | --- | --- |
| Popularity | 0.0299 | 0.2555 | — | — |
| CBF | 0.0330 | 0.2819 | — | — |
| Latest Buy | 0.0567 | 0.4845 | — | — |
| Latest Buy or Sell | 0.0552 | 0.4717 | — | — |
| EASE Personalized Fallback | 0.0589 | 0.5037 | 0.0106 | 0.0796 |
| E06a | 0.0582 | 0.4978 | 0.0096 | 0.0796 |
| E24-coarse-0 | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| E25 | 0.0588 | 0.5025 | 0.0117 | 0.0778 |
| E30 | 0.0592 | 0.5057 | 0.0123 | 0.0780 |
| E29-generated-tfidf | 0.0603 | 0.5155 | 0.0134 | 0.0781 |
| E30-fixed-no-content | 0.0602 | 0.5142 | 0.0141 | 0.0775 |
| E31 | 0.0581 | 0.4969 | 0.0126 | 0.0775 |
| E33 | 0.0568 | 0.4853 | 0.0120 | 0.0767 |
| E34 | 0.0596 | 0.5095 | 0.0129 | 0.0779 |
| E33-matched-fusion-pool | 0.0568 | 0.4853 | 0.0120 | 0.0767 |
| E34-listwise | 0.0595 | 0.5088 | 0.0130 | 0.0787 |
| R00-list | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R01-list | 0.0592 | 0.5061 | 0.0120 | 0.0793 |
| R02-list | 0.0595 | 0.5088 | 0.0110 | 0.0788 |
| R03-list | 0.0273 | 0.2334 | 0.0106 | 0.0441 |
| R04-list | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R05-list | 0.0953 | 0.8147 | 0.0254 | 0.0833 |
| R00-point | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R01-point | 0.0592 | 0.5061 | 0.0120 | 0.0793 |
| R02-point | 0.0595 | 0.5088 | 0.0110 | 0.0788 |
| R03-point | 0.0273 | 0.2334 | 0.0106 | 0.0441 |
| R04-point | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R05-point | 0.0953 | 0.8147 | 0.0254 | 0.0833 |
| R00-fusion | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R01-fusion | 0.0592 | 0.5061 | 0.0120 | 0.0793 |
| R02-fusion | 0.0595 | 0.5088 | 0.0110 | 0.0788 |
| R03-fusion | 0.0273 | 0.2334 | 0.0106 | 0.0441 |
| R04-fusion | 0.0593 | 0.5069 | 0.0129 | 0.0772 |
| R05-fusion | 0.0953 | 0.8147 | 0.0254 | 0.0833 |
| encoder-fixed | 0.0589 | 0.5031 | 0.0125 | 0.0772 |
| encoder-plus-ranker-fixed | 0.0588 | 0.5027 | 0.0120 | 0.0772 |
| encoder-native | 0.0589 | 0.5031 | 0.0125 | 0.0772 |
| classical-native | 0.0593 | 0.5069 | 0.0129 | 0.0772 |

## Парные сравнения

| control | treatment | matched_candidates | metric | delta | relative_delta | low | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R00-fusion | E34 | True | ndcg_at_10 | 0.0003 | 0.0050 | 0.0000 | 0.0007 |
| R00-fusion | E34 | True | new_recall_at_10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| R00-fusion | E34 | True | repeat_recall_at_10 | 0.0008 | 0.0097 | 0.0000 | 0.0020 |
| R00-list | E31 | True | ndcg_at_10 | -0.0012 | -0.0197 | -0.0037 | 0.0014 |
| R00-list | E31 | True | new_recall_at_10 | -0.0003 | -0.0258 | -0.0023 | 0.0015 |
| R00-list | E31 | True | repeat_recall_at_10 | 0.0003 | 0.0044 | -0.0021 | 0.0031 |
| R00-point | E33 | True | ndcg_at_10 | -0.0025 | -0.0427 | -0.0054 | 0.0004 |
| R00-point | E33 | True | new_recall_at_10 | -0.0009 | -0.0694 | -0.0047 | 0.0028 |
| R00-point | E33 | True | repeat_recall_at_10 | -0.0005 | -0.0068 | -0.0033 | 0.0023 |
| R02-list | E31 | True | ndcg_at_10 | -0.0014 | -0.0233 | -0.0039 | 0.0011 |
| R02-list | E31 | True | new_recall_at_10 | 0.0015 | 0.1400 | -0.0018 | 0.0049 |
| R02-list | E31 | True | repeat_recall_at_10 | -0.0012 | -0.0157 | -0.0033 | 0.0008 |
| R02-point | E33 | True | ndcg_at_10 | -0.0028 | -0.0462 | -0.0051 | -0.0005 |
| R02-point | E33 | True | new_recall_at_10 | 0.0010 | 0.0890 | -0.0018 | 0.0039 |
| R02-point | E33 | True | repeat_recall_at_10 | -0.0021 | -0.0267 | -0.0042 | -0.0004 |
| R02-fusion | E34 | True | ndcg_at_10 | 0.0001 | 0.0013 | -0.0021 | 0.0022 |
| R02-fusion | E34 | True | new_recall_at_10 | 0.0019 | 0.1702 | -0.0008 | 0.0047 |
| R02-fusion | E34 | True | repeat_recall_at_10 | -0.0008 | -0.0105 | -0.0033 | 0.0013 |
| E33-matched-fusion-pool | E34 | True | ndcg_at_10 | 0.0028 | 0.0498 | -0.0001 | 0.0056 |
| E33-matched-fusion-pool | E34 | True | new_recall_at_10 | 0.0009 | 0.0745 | -0.0028 | 0.0047 |
| E33-matched-fusion-pool | E34 | True | repeat_recall_at_10 | 0.0013 | 0.0167 | -0.0013 | 0.0038 |
| E31 | E34-listwise | True | ndcg_at_10 | 0.0014 | 0.0238 | -0.0005 | 0.0034 |
| E31 | E34-listwise | True | new_recall_at_10 | 0.0004 | 0.0331 | -0.0013 | 0.0023 |
| E31 | E34-listwise | True | repeat_recall_at_10 | 0.0011 | 0.0147 | -0.0000 | 0.0024 |
| R00-list | E34-listwise | True | ndcg_at_10 | 0.0002 | 0.0036 | -0.0009 | 0.0014 |
| R00-list | E34-listwise | True | new_recall_at_10 | 0.0001 | 0.0064 | -0.0005 | 0.0008 |
| R00-list | E34-listwise | True | repeat_recall_at_10 | 0.0015 | 0.0192 | -0.0007 | 0.0040 |
| E31 | E34 | True | ndcg_at_10 | 0.0015 | 0.0252 | -0.0010 | 0.0040 |
| E31 | E34 | True | new_recall_at_10 | 0.0003 | 0.0265 | -0.0015 | 0.0023 |
| E31 | E34 | True | repeat_recall_at_10 | 0.0004 | 0.0053 | -0.0021 | 0.0026 |
| encoder-fixed | encoder-plus-ranker-fixed | True | ndcg_at_10 | -0.0000 | -0.0006 | -0.0004 | 0.0002 |
| encoder-fixed | encoder-plus-ranker-fixed | True | new_recall_at_10 | -0.0005 | -0.0399 | -0.0015 | 0.0000 |
| encoder-fixed | encoder-plus-ranker-fixed | True | repeat_recall_at_10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Доля реализованного oracle headroom

| method | delta | fraction |
| --- | --- | --- |
| E31 | -0.0012 | -0.0325 |
| E33 | -0.0025 | -0.0704 |
| E34 | 0.0003 | 0.0082 |

## Входной порядок и персонализация

| experiment | kendall | spearman | top10_overlap | mean_displacement | input_output_spearman | identity | fallback | base_fallback | ndcg_at_10 | new_recall | repeat_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 123 | 0.8728 | 0.8872 | 0.9220 | 0.9920 | -0.0085 | 0.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| 42 | 0.8728 | 0.8872 | 0.9220 | 0.9920 | 0.0740 | 0.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| I1 | 0.8728 | 0.8872 | 0.9220 | 0.9920 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| I3 | 0.8728 | 0.8872 | 0.9220 | 0.9920 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| correct | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.8872 | 0.5200 | 0.0000 | 0.0000 | 0.1313 | 0.0600 | 0.1500 |
| no-history | 0.8728 | 0.8872 | 0.9220 | 0.9920 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| reverse | 0.8728 | 0.8872 | 0.9220 | 0.9920 | -1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |
| swapped | 0.8728 | 0.8872 | 0.9220 | 0.9920 | 1.0000 | 1.0000 | 0.9200 | 0.0000 | 0.1372 | 0.0400 | 0.1500 |

Перестановки сохраняют ID и набор кандидатов. Для истории другого клиента пересчитаны персональные признаки внутри того же пула. В контроле без истории пул остаётся персонализированным за счёт retrieval.

## Encoder + Ranker

| phase | method | ndcg_at_10 | ndcg_at_10_nonempty | new_recall_at_10 | repeat_recall_at_10 |
| --- | --- | --- | --- | --- | --- |
| transfer | encoder-native | 0.0607 | 0.4337 | 0.0400 | 0.0733 |
| transfer | encoder-native-plus-ranker | 0.0549 | 0.3924 | 0.0200 | 0.0733 |
| development | encoder-fixed | 0.0589 | 0.5031 | 0.0125 | 0.0772 |
| development | encoder-plus-ranker-fixed | 0.0588 | 0.5027 | 0.0120 | 0.0772 |
| development | encoder-native | 0.0589 | 0.5031 | 0.0125 | 0.0772 |
| development | classical-native | 0.0593 | 0.5069 | 0.0129 | 0.0772 |

## Затраты inference

| method | ndcg_at_10 | inference_seconds | input_tokens | generated_tokens | fallback_rate |
| --- | --- | --- | --- | --- | --- |
| E31 | 0.0581 | 20201.2617 | 3556789 | 268425 | 0.0275 |
| E33 | 0.0568 | 1108.0186 | 17112844 | 0 | 0.0000 |

## Технические артефакты

[Апрельская сетка fusion](fusion_validation.csv) · [Ресурсы и замеры](runtime.json) · Пример ручной проверки (локальный архив) · Перестановки и персонализация (локальный архив) · [Репликация](stage6_replication_report.md) · [Подгруппы](subgroups.csv)

## Ограничения

Июньская выборка уже использовалась для разработки и содержит 234 активных пользователя. Сравнения множественные. На выводы влияют отсечение кандидатов, качество датированных метаданных, возможное попадание более поздних сведений в pretraining, входной порядок, доступная VRAM, fallback и ограниченный перебор prompts. Метрики описывают ранжирование будущих покупок.

## Вывод

Изменение E34 к исходному S2 составило +0.00029 (95% ДИ [+0.00002, +0.00068]). Решение о fine-tuning зависит от доступного oracle headroom, устойчивости результатов и затрат на inference.
