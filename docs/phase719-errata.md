# Phase 7.19 参照許容差の記載訂正

事前登録原本 `c236130` の数学参照欄では、NumPyの `allclose` と
`testing.assert_allclose` の既定値を取り違え、rtol=1e-5と記載した。
実際にPhase 7.16のテストで使用する `np.testing.assert_allclose` の既定値は
rtol=1e-7で、明示されたatol=2e-6と組み合わされる。

原本と登録JSONは履歴として変更せず、この訂正を追加する。
Phase 7.19の旧版対高速版の判定は、登録時から一貫して許容差0のビット一致である。
登録JSONの数学参照rtol欄を使った合否判定は実装していない。
既存の数学参照テストも変更せず、元のrtol=1e-7のまま全pytest 661件が成功した。
今回の訂正による候補の再選択、許容差の緩和、ゲート判定の変更はない。

確認したインストール済みNumPyの関数シグネチャは
`artifacts/phase719/numpy-reference-audit.json` に保存する。
