# eranshahr

紀元前から現代までを扱うジオポリティクスシミュレータの基盤。
史実データを既定値として参照しつつ、気候・地理・社会モデルなどあらゆる前提を Python コードで上書きできることを目指す。

- 要件定義: [docs/requirements.md](docs/requirements.md)
- 実装計画: [docs/plan.md](docs/plan.md)

## 開発

```sh
uv sync                    # 依存の導入（本体と plugins/ を含む workspace）
make check                 # lint + 型検査 + テスト
uv run pre-commit install  # コミット時フックの有効化
```

## ライセンス

- 本体 (`src/eranshahr`): MIT — [LICENSE](LICENSE)
- `plugins/eranshahr-gmsh`: GPL-3.0-or-later — [plugins/eranshahr-gmsh/LICENSE](plugins/eranshahr-gmsh/LICENSE)

プラグインは別パッケージとして配布され、本体はそれらに依存しない。
