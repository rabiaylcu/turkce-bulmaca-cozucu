# Tablo 5: Sistem çiftleri için kesin McNemar testi (ilk-1)

| kume     | kosul   | A                   | B                     |   ilk1_A |   ilk1_B |   yalniz_A_dogru |   yalniz_B_dogru |        p |   p_holm |
|:---------|:--------|:--------------------|:----------------------|---------:|---------:|-----------------:|-----------------:|---------:|---------:|
| test_llm | K1      | cozucu_iki_asama    | llm_chatgpt           |    68.33 |    52    |               78 |               29 | 2.4e-06  | 1.6e-05  |
| test_llm | K1      | cozucu_iki_asama    | llm_gemini            |    68.33 |    37.67 |              109 |               17 | 1.3e-17  | 2.2e-16  |
| test_llm | K1      | cozucu_iki_asama    | llm_claude            |    68.33 |    33.67 |              120 |               16 | 6.9e-21  | 1.5e-19  |
| test_llm | K1      | llm_chatgpt         | llm_gemini            |    52    |    37.67 |               57 |               14 | 2.7e-07  | 2.7e-06  |
| test_llm | K1      | llm_chatgpt         | llm_claude            |    52    |    33.67 |               67 |               12 | 2e-10    | 3.1e-09  |
| test_llm | K1      | llm_gemini          | llm_claude            |    37.67 |    33.67 |               36 |               24 | 0.16     | 0.31     |
| test     | K1      | cozucu_iki_asama    | cozucu_ince_tum_hgb   |    75.23 |    66.8  |              346 |              101 | 1.9e-32  | 4.3e-31  |
| test     | K1      | cozucu_ters_hgb     | cozucu_ince_tum_hgb   |    69.18 |    66.8  |              185 |              116 | 8.3e-05  | 0.0005   |
| test     | K1      | cozucu_iki_asama    | cozucu_ters_hgb       |    75.23 |    69.18 |              288 |              112 | 5.7e-19  | 1e-17    |
| test     | K1      | cozucu_ince_tum_hgb | cozucu_hazir_tum_hgb  |    66.8  |    60.2  |              290 |               98 | 3.8e-23  | 8.3e-22  |
| test     | K1      | cozucu_ince_tum_hgb | cozucu_ince_tum       |    66.8  |    63.5  |              214 |              118 | 1.5e-07  | 1.7e-06  |
| test     | K1      | cozucu_ince_tum     | cozucu_ince_tum_temel |    63.5  |    60.61 |              159 |               75 | 4.2e-08  | 5.4e-07  |
| test     | K1      | cozucu_iki_asama    | cozucu_ince_tfidf     |    75.23 |    50.33 |              794 |               70 | 3e-156   | 7.9e-155 |
| test     | K1      | cozucu_iki_asama    | ezber                 |    75.23 |    24.87 |             1491 |               27 | 0        | 0        |
| test_llm | K2      | cozucu_iki_asama    | llm_chatgpt           |    94.67 |    80.67 |               52 |               10 | 5.7e-08  | 6.9e-07  |
| test_llm | K2      | cozucu_iki_asama    | llm_gemini            |    94.67 |    66.33 |               91 |                6 | 1.3e-20  | 2.7e-19  |
| test_llm | K2      | cozucu_iki_asama    | llm_claude            |    94.67 |    52.33 |              132 |                5 | 4.5e-33  | 1.1e-31  |
| test_llm | K2      | llm_chatgpt         | llm_gemini            |    80.67 |    66.33 |               53 |               10 | 3.4e-08  | 4.7e-07  |
| test_llm | K2      | llm_chatgpt         | llm_claude            |    80.67 |    52.33 |               91 |                6 | 1.3e-20  | 2.7e-19  |
| test_llm | K2      | llm_gemini          | llm_claude            |    66.33 |    52.33 |               55 |               13 | 2.7e-07  | 2.7e-06  |
| test     | K2      | cozucu_iki_asama    | cozucu_ince_tum_hgb   |    94.26 |    92.71 |               62 |               17 | 3.6e-07  | 2.9e-06  |
| test     | K2      | cozucu_ters_hgb     | cozucu_ince_tum_hgb   |    93.36 |    92.71 |               39 |               20 | 0.018    | 0.073    |
| test     | K2      | cozucu_iki_asama    | cozucu_ters_hgb       |    94.26 |    93.36 |               44 |               18 | 0.0013   | 0.0065   |
| test     | K2      | cozucu_ince_tum_hgb | cozucu_hazir_tum_hgb  |    92.71 |    90.23 |               95 |               23 | 1.4e-11  | 2.2e-10  |
| test     | K2      | cozucu_ince_tum_hgb | cozucu_ince_tum       |    92.71 |    92.16 |               40 |               24 | 0.06     | 0.18     |
| test     | K2      | cozucu_ince_tum     | cozucu_ince_tum_temel |    92.16 |    92.09 |               25 |               23 | 0.89     | 0.89     |
| test     | K2      | cozucu_iki_asama    | cozucu_ince_tfidf     |    94.26 |    74.92 |              576 |               14 | 3.1e-150 | 7.7e-149 |
| test     | K2      | cozucu_iki_asama    | ezber                 |    94.26 |    25.11 |             2011 |                1 | 0        | 0        |

yalniz_A_dogru / yalniz_B_dogru: yalnız bir sistemin doğru bildiği ipucu sayısı. p_holm: Holm düzeltmeli.
