# 保存盤面の比較例

方向indexは上0・右1・下2・左3。値の単位が異なるため順位だけを横断比較する。
## 学習由来

sample=8, model=phase720-local-c, seed=170141183460469231731687303716606106945, step=283 (0-based)

```text
[0, 4, 16, 0]
[0, 32, 2, 2]
[2, 16, 32, 4]
[8, 2, 512, 4]
```

| モデル | 1手順位 | 2手順位 | 2手最良と次点差（モデル固有単位） |
|---|---|---|---:|
| phase720-local-a-games-3000 | [1, 2, 0, 3] | [2, 1, 0, 3] | 0.023800760507583618 |
| phase720-local-b-games-3000 | [1, 2, 0, 3] | [1, 3, 2, 0] | 0.022387117147445235 |
| phase720-local-c-games-3000 | [0, 3, 2, 1] | [1, 0, 2, 3] | 0.027005326747894465 |
| runs/phase63-main/model-0/A/checkpoint-1000000.npz | [1, 0, 3, 2] | [1, 3, 0, 2] | 2234.361188907178 |
| runs/phase63-main/model-1/A/checkpoint-1000000.npz | [1, 0, 2, 3] | [1, 2, 3, 0] | 2661.778315541147 |
| runs/phase63-main/model-2/A/checkpoint-1000000.npz | [3, 0, 2, 1] | [3, 0, 2, 1] | 531.9027991848088 |
| runs/phase63-main/model-3/A/checkpoint-1000000.npz | [0, 1, 3, 2] | [1, 3, 0, 2] | 2501.984459766745 |
| runs/phase63-main/model-4/A/checkpoint-1000000.npz | [1, 3, 2, 0] | [1, 2, 3, 0] | 3354.8328547716155 |
## 局所型評価由来

sample=62, model=phase720-local-b-games-2000, seed=170141183460469231731687303716608105805, step=1389 (0-based)

```text
[4, 2, 256, 8]
[32, 512, 32, 2]
[8, 2048, 16, 4]
[2, 4, 128, 4]
```

| モデル | 1手順位 | 2手順位 | 2手最良と次点差（モデル固有単位） |
|---|---|---|---:|
| phase720-local-a-games-3000 | [0, 2] | [0, 2] | 0.0 |
| phase720-local-b-games-3000 | [0, 2] | [0, 2] | 0.0 |
| phase720-local-c-games-3000 | [2, 0] | [0, 2] | 0.0 |
| runs/phase63-main/model-0/A/checkpoint-1000000.npz | [0, 2] | [0, 2] | 0.0 |
| runs/phase63-main/model-1/A/checkpoint-1000000.npz | [0, 2] | [0, 2] | 0.0 |
| runs/phase63-main/model-2/A/checkpoint-1000000.npz | [2, 0] | [0, 2] | 0.0 |
| runs/phase63-main/model-3/A/checkpoint-1000000.npz | [0, 2] | [0, 2] | 0.0 |
| runs/phase63-main/model-4/A/checkpoint-1000000.npz | [2, 0] | [0, 2] | 0.0 |
## 第一世代評価由来

sample=12, model=legacy-3, seed=170141183460469231731687303716608105778, step=4874 (0-based)

```text
[2, 16, 8192, 8]
[4, 128, 2048, 64]
[32, 256, 32, 8]
[4, 4, 2, 4]
```

| モデル | 1手順位 | 2手順位 | 2手最良と次点差（モデル固有単位） |
|---|---|---|---:|
| phase720-local-a-games-3000 | [1, 3] | [3, 1] | 0.2537222146987915 |
| phase720-local-b-games-3000 | [3, 1] | [1, 3] | 0.04393147826194763 |
| phase720-local-c-games-3000 | [1, 3] | [1, 3] | 0.08622045516967775 |
| runs/phase63-main/model-0/A/checkpoint-1000000.npz | [3, 1] | [3, 1] | 12.617893123626708 |
| runs/phase63-main/model-1/A/checkpoint-1000000.npz | [1, 3] | [3, 1] | 178.04278090000153 |
| runs/phase63-main/model-2/A/checkpoint-1000000.npz | [1, 3] | [3, 1] | 53.22875609397889 |
| runs/phase63-main/model-3/A/checkpoint-1000000.npz | [3, 1] | [1, 3] | 41.14091005325318 |
| runs/phase63-main/model-4/A/checkpoint-1000000.npz | [1, 3] | [3, 1] | 64.35332555770874 |
