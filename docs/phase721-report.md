# Phase 7.21 局所特徴型ネットワークの独立性能評価

基準 `64a389bf33f12be399122fbab1fbd6c461e9a36e`。登録済み14条件×共通200 seed、2,800評価を完了。追加学習0。

固定2手、局所epsilon=0、更新なし、上限12,000手。全ゲームの初期盤面一致と操作・出現・最終状態を照合した。
第一世代は固定5モデルの同一seed比較であり、学習・推論CPU予算を揃えた比較ではない。

| 条件 | 平均/中央値/最高得点 | 最大タイル | 512/1024/2048/4096/8192 件/分母（率） | 平均手数 | 自然/打切り | 推論平均/P95 ms | 節点数 |
|---|---:|---:|---|---:|---|---:|---:|
| phase720-local-a-games-1000 | 11172.74/11950.00/31624 | 2048 | 190/200 (95.0%)・129/200 (64.5%)・4/200 (2.0%)・0/200 (0.0%)・0/200 (0.0%) | 676.67 | 200/0 | 0.2409/0.4141 | 5126873 |
| phase720-local-a-games-2000 | 10300.84/11422.00/25704 | 2048 | 189/200 (94.5%)・109/200 (54.5%)・2/200 (1.0%)・0/200 (0.0%)・0/200 (0.0%) | 633.23 | 200/0 | 0.2099/0.4039 | 4074452 |
| phase720-local-a-games-3000 | 10778.28/11968.00/27144 | 2048 | 175/200 (87.5%)・124/200 (62.0%)・2/200 (1.0%)・0/200 (0.0%)・0/200 (0.0%) | 659.84 | 200/0 | 0.2257/0.4268 | 4604783 |
| phase720-local-b-games-1000 | 10935.60/12114.00/27172 | 2048 | 190/200 (95.0%)・121/200 (60.5%)・3/200 (1.5%)・0/200 (0.0%)・0/200 (0.0%) | 670.06 | 200/0 | 0.2419/0.4075 | 5089112 |
| phase720-local-b-games-2000 | 12215.56/12256.00/34488 | 2048 | 188/200 (94.0%)・137/200 (68.5%)・8/200 (4.0%)・0/200 (0.0%)・0/200 (0.0%) | 731.50 | 200/0 | 0.2091/0.3937 | 4700122 |
| phase720-local-b-games-3000 | 12156.40/12102.00/32368 | 2048 | 181/200 (90.5%)・123/200 (61.5%)・18/200 (9.0%)・0/200 (0.0%)・0/200 (0.0%) | 725.55 | 200/0 | 0.2050/0.3840 | 4486958 |
| phase720-local-c-games-1000 | 10021.56/9442.00/22316 | 2048 | 184/200 (92.0%)・100/200 (50.0%)・1/200 (0.5%)・0/200 (0.0%)・0/200 (0.0%) | 622.61 | 200/0 | 0.2315/0.3899 | 4528211 |
| phase720-local-c-games-2000 | 10559.44/11560.00/22036 | 2048 | 189/200 (94.5%)・118/200 (59.0%)・1/200 (0.5%)・0/200 (0.0%)・0/200 (0.0%) | 646.63 | 200/0 | 0.2408/0.4532 | 4591268 |
| phase720-local-c-games-3000 | 9335.36/7958.00/25864 | 2048 | 175/200 (87.5%)・96/200 (48.0%)・1/200 (0.5%)・0/200 (0.0%)・0/200 (0.0%) | 583.44 | 200/0 | 0.2149/0.4266 | 3616506 |
| legacy-0 | 47292.48/38616.00/100744 | 8192 | 200/200 (100.0%)・197/200 (98.5%)・184/200 (92.0%)・91/200 (45.5%)・1/200 (0.5%) | 2295.18 | 200/0 | 0.0693/0.1143 | 16482459 |
| legacy-1 | 52735.28/52794.00/124588 | 8192 | 200/200 (100.0%)・198/200 (99.0%)・193/200 (96.5%)・112/200 (56.0%)・1/200 (0.5%) | 2521.92 | 200/0 | 0.0698/0.1169 | 18668546 |
| legacy-2 | 47584.34/40346.00/82076 | 4096 | 200/200 (100.0%)・195/200 (97.5%)・189/200 (94.5%)・90/200 (45.0%)・0/200 (0.0%) | 2312.95 | 200/0 | 0.0679/0.1116 | 17053760 |
| legacy-3 | 50542.76/45914.00/128664 | 8192 | 200/200 (100.0%)・199/200 (99.5%)・190/200 (95.0%)・97/200 (48.5%)・3/200 (1.5%) | 2430.61 | 200/0 | 0.0665/0.1087 | 17921803 |
| legacy-4 | 54128.12/56896.00/133056 | 8192 | 200/200 (100.0%)・198/200 (99.0%)・192/200 (96.0%)・111/200 (55.5%)・5/200 (2.5%) | 2577.51 | 200/0 | 0.0675/0.1064 | 19592482 |

到達割合は各件数÷200。全条件の割合・分布・生データはresults.jsonに保存した。

## 学習時点の対応比較と不確実性

到達率差のJSONは0〜1単位であり、0.01は1パーセントポイントに相当する。
主要比較は3,000−1,000。共通seedを3系統同時に20,000回bootstrapした百分位95%区間と、3独立系統単位の自由度2のt参考区間を区別する。600ゲームを600独立学習実験として扱わない。

| 系統 | 1,000平均 | 2,000平均 | 3,000平均 | 主比較 3,000−1,000 | seed bootstrap 95% |
|---|---:|---:|---:|---:|---|
| A | 11172.74 | 10300.84 | 10778.28 | -394.46 | [-1230.9019999999998, 448.62199999999984] |
| B | 10935.60 | 12215.56 | 12156.40 | 1220.80 | [262.0795, 2195.3869999999997] |
| C | 10021.56 | 10559.44 | 9335.36 | -686.20 | [-1566.3229999999999, 197.96649999999943] |

主比較の3系統平均は+46.71点、共通seed 95%区間は[-502.92, 601.94]点。独立3系統単位の参考t区間は[-2504.99, 2598.42]点であり、一貫した平均得点改善は確認できない。
Aは1,000→2,000で低下後に一部回復、Bは2,000まで改善して以降ほぼ横ばい、Cは2,000まで上昇後に低下した。2,000→3,000の3系統平均は-268.60点（seed 95%区間[-801.87, 260.58]）。Cの同区間は[-1980.93, -457.15]点。
2048到達は局所型で1,000時点8/600、2,000時点11/600、3,000時点21/600。主にBの3/200→18/200が寄与する。3系統を600独立学習実験として解釈しない。局所型の4096・8192は全時点0件。両時点0件によるbootstrap区間[0,0]は、真の率や率差が0であることの証明ではない。

### 1000-2000

```json
{
  "scores": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": -871.9,
        "interval_95": [
          -1716.7405,
          -32.2
        ],
        "positive": 88,
        "ties": 0,
        "negative": 112
      },
      "b": {
        "pairs": 200,
        "mean_difference": 1279.96,
        "interval_95": [
          402.21750000000003,
          2163.332499999999
        ],
        "positive": 119,
        "ties": 0,
        "negative": 81
      },
      "c": {
        "pairs": 200,
        "mean_difference": 537.88,
        "interval_95": [
          -279.92400000000004,
          1327.8659999999993
        ],
        "positive": 114,
        "ties": 1,
        "negative": 85
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 315.3133333333332,
      "interval_95": [
        -174.92749999999995,
        803.6358333333332
      ],
      "positive": 112,
      "ties": 0,
      "negative": 88
    },
    "independent_three_lineage_reference_t95": [
      -2399.9949865068656,
      3030.6216531735326
    ]
  },
  "2048": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": -0.01,
        "interval_95": [
          -0.035,
          0.015
        ],
        "positive": 2,
        "ties": 194,
        "negative": 4
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.025,
        "interval_95": [
          -0.005,
          0.06
        ],
        "positive": 8,
        "ties": 189,
        "negative": 3
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          -0.015,
          0.015
        ],
        "positive": 1,
        "ties": 198,
        "negative": 1
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.004999999999999999,
      "interval_95": [
        -0.008333333333333333,
        0.018333333333333333
      ],
      "positive": 10,
      "ties": 183,
      "negative": 7
    },
    "independent_three_lineage_reference_t95": [
      -0.03978342947671484,
      0.04978342947671484
    ]
  },
  "4096": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.0,
      "interval_95": [
        0.0,
        0.0
      ],
      "positive": 0,
      "ties": 200,
      "negative": 0
    },
    "independent_three_lineage_reference_t95": [
      0.0,
      0.0
    ]
  }
}
```

### 2000-3000

```json
{
  "scores": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": 477.44,
        "interval_95": [
          -360.20099999999996,
          1318.2814999999998
        ],
        "positive": 105,
        "ties": 0,
        "negative": 95
      },
      "b": {
        "pairs": 200,
        "mean_difference": -59.16,
        "interval_95": [
          -1152.1895,
          1038.3029999999997
        ],
        "positive": 96,
        "ties": 0,
        "negative": 104
      },
      "c": {
        "pairs": 200,
        "mean_difference": -1224.08,
        "interval_95": [
          -1980.929,
          -457.1535000000006
        ],
        "positive": 79,
        "ties": 1,
        "negative": 120
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": -268.6,
      "interval_95": [
        -801.8676666666667,
        260.5818333333332
      ],
      "positive": 86,
      "ties": 0,
      "negative": 114
    },
    "independent_three_lineage_reference_t95": [
      -2429.5019960608424,
      1892.3019960608426
    ]
  },
  "2048": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          -0.02,
          0.02
        ],
        "positive": 2,
        "ties": 196,
        "negative": 2
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.05,
        "interval_95": [
          0.0,
          0.1
        ],
        "positive": 18,
        "ties": 174,
        "negative": 8
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          -0.015,
          0.015
        ],
        "positive": 1,
        "ties": 198,
        "negative": 1
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.016666666666666666,
      "interval_95": [
        -0.0016666666666666663,
        0.035
      ],
      "positive": 19,
      "ties": 171,
      "negative": 10
    },
    "independent_three_lineage_reference_t95": [
      -0.05504421216500002,
      0.08837754549833335
    ]
  },
  "4096": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.0,
      "interval_95": [
        0.0,
        0.0
      ],
      "positive": 0,
      "ties": 200,
      "negative": 0
    },
    "independent_three_lineage_reference_t95": [
      0.0,
      0.0
    ]
  }
}
```

### 1000-3000

```json
{
  "scores": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": -394.46,
        "interval_95": [
          -1230.9019999999998,
          448.62199999999984
        ],
        "positive": 93,
        "ties": 0,
        "negative": 107
      },
      "b": {
        "pairs": 200,
        "mean_difference": 1220.8,
        "interval_95": [
          262.0795,
          2195.3869999999997
        ],
        "positive": 111,
        "ties": 0,
        "negative": 89
      },
      "c": {
        "pairs": 200,
        "mean_difference": -686.2,
        "interval_95": [
          -1566.3229999999999,
          197.96649999999943
        ],
        "positive": 89,
        "ties": 1,
        "negative": 110
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 46.713333333333246,
      "interval_95": [
        -502.92083333333335,
        601.943833333333
      ],
      "positive": 102,
      "ties": 0,
      "negative": 98
    },
    "independent_three_lineage_reference_t95": [
      -2504.9903155007696,
      2598.416982167436
    ]
  },
  "2048": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": -0.01,
        "interval_95": [
          -0.035,
          0.015
        ],
        "positive": 2,
        "ties": 194,
        "negative": 4
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.075,
        "interval_95": [
          0.035,
          0.12
        ],
        "positive": 17,
        "ties": 181,
        "negative": 2
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          -0.015,
          0.015
        ],
        "positive": 1,
        "ties": 198,
        "negative": 1
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.021666666666666664,
      "interval_95": [
        0.004999999999999999,
        0.039999999999999994
      ],
      "positive": 19,
      "ties": 174,
      "negative": 7
    },
    "independent_three_lineage_reference_t95": [
      -0.09374107081170974,
      0.13707440414504307
    ]
  },
  "4096": {
    "by_lineage": {
      "a": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "b": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      },
      "c": {
        "pairs": 200,
        "mean_difference": 0.0,
        "interval_95": [
          0.0,
          0.0
        ],
        "positive": 0,
        "ties": 200,
        "negative": 0
      }
    },
    "shared_seed": {
      "pairs": 200,
      "mean_difference": 0.0,
      "interval_95": [
        0.0,
        0.0
      ],
      "positive": 0,
      "ties": 200,
      "negative": 0
    },
    "independent_three_lineage_reference_t95": [
      0.0,
      0.0
    ]
  }
}
```

## 第一世代5モデルとの比較

5モデルの平均得点一覧（最高モデルに置換しない）：[47292.48, 52735.28, 47584.34, 50542.76, 54128.12]
{"mean": 50456.596000000005, "sd_across_fixed_five_models": 2718.1389986650797, "range": [47292.48, 54128.12]}
対応得点差・到達差・推論比を示す。推論比は各モデル平均/P95の群内算術平均の比である。

```json
{
  "1000": {
    "score_ratio": 0.21226098301729798,
    "paired_score_difference": {
      "pairs": 200,
      "mean_difference": -39746.62933333334,
      "interval_95": [
        -40982.053166666665,
        -38533.35863333334
      ],
      "positive": 0,
      "ties": 0,
      "negative": 200
    },
    "mean_inference_ratio": 3.4903471954693166,
    "p95_inference_ratio": 3.61922686263966,
    "arrival_differences": {
      "2048": {
        "pairs": 200,
        "mean_difference": -0.9346666666666666,
        "interval_95": [
          -0.9503333333333334,
          -0.9180000000000001
        ],
        "positive": 0,
        "ties": 0,
        "negative": 200
      },
      "4096": {
        "pairs": 200,
        "mean_difference": -0.5009999999999999,
        "interval_95": [
          -0.531,
          -0.4709999999999999
        ],
        "positive": 0,
        "ties": 6,
        "negative": 194
      },
      "8192": {
        "pairs": 200,
        "mean_difference": -0.01,
        "interval_95": [
          -0.017,
          -0.004
        ],
        "positive": 0,
        "ties": 191,
        "negative": 9
      }
    }
  },
  "2000": {
    "score_ratio": 0.2185101824942769,
    "paired_score_difference": {
      "pairs": 200,
      "mean_difference": -39431.316,
      "interval_95": [
        -40640.051933333336,
        -38220.81666666667
      ],
      "positive": 0,
      "ties": 0,
      "negative": 200
    },
    "mean_inference_ratio": 3.224163805943542,
    "p95_inference_ratio": 3.736631415426898,
    "arrival_differences": {
      "2048": {
        "pairs": 200,
        "mean_difference": -0.9296666666666666,
        "interval_95": [
          -0.9463333333333334,
          -0.9119999999999999
        ],
        "positive": 0,
        "ties": 0,
        "negative": 200
      },
      "4096": {
        "pairs": 200,
        "mean_difference": -0.5009999999999999,
        "interval_95": [
          -0.531,
          -0.4709999999999999
        ],
        "positive": 0,
        "ties": 6,
        "negative": 194
      },
      "8192": {
        "pairs": 200,
        "mean_difference": -0.01,
        "interval_95": [
          -0.017,
          -0.004
        ],
        "positive": 0,
        "ties": 191,
        "negative": 9
      }
    }
  },
  "3000": {
    "score_ratio": 0.2131867952408046,
    "paired_score_difference": {
      "pairs": 200,
      "mean_difference": -39699.916,
      "interval_95": [
        -40938.50636666667,
        -38464.92246666666
      ],
      "positive": 0,
      "ties": 0,
      "negative": 200
    },
    "mean_inference_ratio": 3.154485283740196,
    "p95_inference_ratio": 3.696465913843576,
    "arrival_differences": {
      "2048": {
        "pairs": 200,
        "mean_difference": -0.9130000000000001,
        "interval_95": [
          -0.9326666666666668,
          -0.8923333333333333
        ],
        "positive": 0,
        "ties": 0,
        "negative": 200
      },
      "4096": {
        "pairs": 200,
        "mean_difference": -0.5009999999999999,
        "interval_95": [
          -0.531,
          -0.4709999999999999
        ],
        "positive": 0,
        "ties": 6,
        "negative": 194
      },
      "8192": {
        "pairs": 200,
        "mean_difference": -0.01,
        "interval_95": [
          -0.017,
          -0.004
        ],
        "positive": 0,
        "ties": 191,
        "negative": 9
      }
    }
  }
}
```

## 高タイル・観戦

2048以上の到達記録はhigh-tiles.jsonにモデル・系統・学習量・seed・初到達手・直前/到達盤面・最終得点・生存手数を保存した。0件は不可能を意味しない。希少事象の区間は件数不足の不確実性が大きい。
起動：`.\.venv\Scripts\python.exe -m scripts.phase721_view --port 18781`
1・4・8面の共通seed比較、高タイル直前シークは保存記録だけを使用する。新規観戦ゲーム0。

![学習時点別の独立得点](../artifacts/phase721/performance.png)

## 費用と監査

```json
{
  "baseline": "64a389bf33f12be399122fbab1fbd6c461e9a36e",
  "evaluation_games": 2800,
  "replays_verified": 2800,
  "training_games": 0,
  "research_seconds": 564.0160000000033,
  "phase_seconds": 4111.025801897049,
  "artifact_bytes": 80621764,
  "max_rss_bytes": 695971840,
  "combined_research_seconds": 1247.3920000000016,
  "combined_phase_seconds": 8216.10188627243,
  "combined_artifact_bytes": 545758738,
  "training_cpu_seconds": 589.96875,
  "phase720_training_games": 9000,
  "phase720_gradient_updates": 143660,
  "phase720_training_wall_seconds": 635.9471552,
  "phase720_research_seconds": 683.3759999999984,
  "phase720_phase_seconds": 4105.058084726334,
  "phase720_artifact_bytes": 465136974,
  "evaluation_cpu_seconds": 439.515625,
  "evaluation_wall_seconds": 541.65974,
  "evaluation_peak_rss_bytes": 314241024,
  "protected_files": 627527,
  "tests": 666,
  "next_phase_started": false,
  "push_performed": false
}
```

Phase 7.20は9,000学習・143,660更新。育成と評価の費用は上記で分離した。pytest666件、lint、変更Python書式、wheel成功。旧資産は全件SHA-256一致。
事前監査の初回起動は補助コマンドの構文エラーで終了し、修正後の全照合が成功した。失敗した起動の時間・ログも保存し、累積予算をリセットしていない。

## 残課題と次の候補

A：3,000−1,000の改善と2,000−3,000の傾向が一貫するなら、完全checkpointから5,000までの追加育成を新規評価seedと別予算で設計する。
B：改善が小さい・系統で逆転するなら、保存経験と価値推定の診断を先行し、表現・学習方式の研究を検討する。
C：得点改善と引換えに推論費用が増えるなら、等推論CPU比較を別途登録する。今回の結果だけで学習限界は断定しない。
3系統と希少高タイルの不確実性を踏まえ、主要比較の区間が0を含む場合はBを優先する。同条件の無条件反復・微調整は優先しない。
今回の推奨はB。主比較の平均得点差が小さく、2,000以降の持続的な改善もないため、保存済み経験・価値推定・TD誤差と高タイル手前の判断を診断する研究計画を先に作る。Aの5,000ゲームまでの一律延長は、この診断で追加育成の根拠を得てから、新規独立評価seed・追加6,000学習ゲーム・評価と監査を含む別予算で再登録する。
Cは後続候補。3,000時点は第一世代平均の21.32%の得点で、推論平均3.15倍・P95 3.70倍。得点改善と費用増の両立は今回確認できないため、まずB、等推論CPU比較は別設計とする。第一世代の2048/4096/8192到達は948/1000・501/1000・10/1000。高タイルは系統差と件数不足が大きく、今回の結果だけで学習限界を断定しない。
提案のみ。追加学習・選抜・追加評価・Phase 7.22は開始せず停止した。pushなし。
