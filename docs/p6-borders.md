# P6 動的な境界：設計（実装前に記す）

戦争と拡張による境界の移動、面の分割と併合、政体の生成と消滅、および市域の当てはめ直し（選択肢）の設計。
実装はまだ無い。この文書は、P2 の契約（`docs/p2-contracts.md`）、P4 のエンジンと系（`docs/p4-engine.md`）、
P5 の分析（`docs/p5-analysis.md`）、計画（`docs/plan.md` の P6 と全球化の決定）を前提にする。
検証の例はサーサーン朝の地域（38–62°E、25–40°N、200–700 年、`scenarios/sasanian.py`）。

- 所有者の決定（2026-12-14、`docs/plan.md` P6）：P6 → 全球化 → P7 の順。P6 のスプライン操作は**局所の平面（chart）上の
  操作**として書く。全球化では chart を LAEA から立方体球の心射図法のタイルに替えるだけで済むようにする（§2）。
- 守ること：位相は常に有効（隙間も重なりもなく、共有辺は両側の面で一緒に動く）。すべてシナリオで上書きできる。
  出所（HISTORICAL・MODEL・INTERVENTION）を記録する。乱数は鍵つきのストリームで決定的にする。因果ログに「なぜ」を残す。
  地域ごとにデータへ合わせ込まない（P4.4 の方針）。
- 凡例：**推奨**＝この文書の提案（所有者の判断を待つものは §11）。**要確認**＝確かめられなかった事実。**実測**＝
  この文書のために 2026-12-14 に測った値（スクラッチのスクリプト。コードは変えていない）。

## 0. 要約

| 問い | 推奨 |
|---|---|
| 境界の時間変化の表し方（§3） | **操作の列（イベントソーシング）＋実体化した版**。連続な制御点の軌跡は採らない。境界は**2 層**：ほとんど動かない**行政単位の分割**（州・サトラピー・地区、`PartitionLayer` の面）と、単位ごとの**帰属**（主権者と実効支配者。状態）。割譲は帰属の付け替えだけで幾何を変えない。制御点の自由な移動は前線の漂い（drift）にだけ使う |
| 史実の既定値（§3.4） | **Cliopatria**（Seshat、CC BY 4.0、13,246 行、3400 BCE–2024 CE）を既定の出典にし、単位ごとの帰属の年表に変換する。サーサーン朝・ローマ東方を含む（実測、§3.4）。日付の粗さと既知のずれ（363 年の割譲が 367 年の区切りに出る、サーサーン朝の最後の行が 643 年）は、出典つきの**手で選んだ出来事**で上書きする |
| 史実とモデルの分岐（§3.5） | 系の組み合わせで選ぶ：`HistoricalBorders`（史実の操作をその時刻に適用、出所 HISTORICAL）、`BorderModel`（出所 MODEL）、`HistoricalBorders(until=t)` + `BorderModel(start=t)`（分岐）。反実仮想の介入は `BorderIntervention`（出所 INTERVENTION） |
| 動かすもの（§4） | **支配のポテンシャル** `Φ_p(x) = ln S_p − c_p(x)/λ_L`（兵力 `S_p`、経路グラフ上の補給の費用 `c_p`、損耗の長さ `λ_L`。Boulding の「力の距離による減衰」）。川と山は経路の費用（渡河費用・地形の費用）を通して**すでに**効くので重ねて数えない。要塞（城壁の地物、要塞の都市）は守り手の倍率。戦争の年ごとに、前線の単位を確率的に占領し（Tullock の競争関数、鍵つきの乱数）、講和で占領を保持年数に応じて割譲にする。平時の漂いは既定で切る |
| 政体の生成と消滅（§5） | 消滅：単位を 1 つも持たなくなったら（領域の外にしか残らないときを含む）。分裂：単位ごとの支配度 `C_u` が低い連結な単位群が離反する危険率（既定は切る）。併合：征服（全単位の喪失）と合意（シナリオの出来事）。ID は安定（作者の ID か `derived_id`）。名前は基盤の外 |
| 既存の系との結合（§6） | 単位の切断積分は**開始時に 1 回**。政体の所属は `帰属行列 (P×U) @ 単位の割合 (U×N)`（疎行列の積、ミリ秒）。漂いの後は**差分の帯だけを切る**増分更新。境界を世界（`World.features`）ではなく**状態**に置き、経路グラフを作り直さない（作用は `feature_inputs` を宣言したときだけ作り直す） |
| 市域の当てはめ直し（§7） | いまのメッシュ（5–25 km）は市域（半径 0.5–2.5 km）を解像しないので、等値線は意味を持たない。P6 では**人口から半径を決め直す規則**（P4 の市域の規則を、モデルの都市人口で周期的に）を選択肢にし、等値線はメッシュが市域を解像する場合の選択肢として契約だけ置く |
| 検証（§8） | 史実モードの再現（単位の解像度による表現誤差の床、IoU）、史実の戦争の日付でのモデルモード、反実仮想 2 つ（363 年にユリアヌスが勝つ、アラブの征服がない）をアンサンブルの対で比べる。指標は政体ごとの面積・人口・IoU・出来事の時刻の差。**合わせ込みはしない** |
| 実装（§10） | P6a（chart と操作）→ P6b（単位と帰属、所属の増分、エンジン）→ P6c（史実の年表）→ P6d（境界のモデル）→ P6e（生成と消滅）→ P6f（反実仮想のデモ）→ P6g（市域、任意）。合計 約 30–40 人日 |

## 1. 現状（コードから）と、そこから来る制約

### 1.1 いまの政体

- 政体は `PartitionLayer`（地物名 `polities`）の**面そのもの**（`scenarios/sasanian.py` の `polities`：ローマ、サーサーン朝、
  帰属しない砂漠の 3 面）。性質（`state.polity.POLITY_DEFAULTS`）は面の `properties`。
- `Membership(layer, mesh)`：面ごとのノードの割合 `shares[f, i] = ∫_f φ_i / ∫ φ_i`（`cut_matrix`、厳密）。`main`（最大の割合の面）、
  `totals`、`nodes_of`、`node_property`。系は `systems.common.membership(ctx)` で引き、レイヤ自身に
  `cached(feature, ("membership",), ..., deps=(mesh,))` で結ぶ（物の同一性、P4.5）。
- 読む系：政体（税・兵）、戦争（`frontier_distance` → `war_pressure`）、生産（`tech` をノードへ）、人口動態（疫病の政体、
  地域の表）、移住（政体ごとの事象）、交易（`primary_face` で都市の政体、`cached(cities, ..., deps=(layer,))`）。
- 戦争は**仮定**（`War(name, start, end, sides, intensity, width)`、`WARS` の 6 つ）。結果（勝敗・割譲）は無い。

### 1.2 エンジン

- `World` は不変で、`world.features` の同一性が変わると `_environment` が作用を適用し直し、**経路グラフを捨てて作り直す**
  （`engine/simulation.py`。理由 `"world"`）。境界を毎年 `World.features` で差し替えると、毎年グラフ（河川の作用を含む）を
  作り直すことになる。→ §6.1 で境界を状態に置く。
- 系は状態変数を書き（`StateVar` と `NodalProvenance`）、系ごとに 1 本の乱数（`ctx.rng`）を持つ。

### 1.3 分割の編集 API（`features.partition`）

`move_control_point`・`insert_control_point`・`remove_control_point`・`move_vertex`・`split_face`・`cut_face`・
`merge_faces`・`snap_edge`・`with_properties`。編集は新しいレイヤを返すか `TopologyError`（元は不変）、変わった辺と面だけを
再検査する。履歴は `features.base.FeatureHistory`（時刻つきの版と `Change`）。出所の種類 `SourceKind.MODEL` の docstring は
すでに「戦争のモデルが動かした境界」を例に挙げている。

### 1.4 実測（サーサーン朝のメッシュ、キャッシュから）

| 量 | 値 |
|---|---|
| メッシュ | 17,886 ノード、35,181 三角形 |
| `Membership(polities).weights`（3 面の切断積分） | 0.096 s |
| `move_control_point`（前線の辺、制御点 6 個、20 km 動かす。検証込み） | 1.3 ms（20 回で 21 ms） |
| その移動で動いた帯（旧と新の面の対称差） | 1,593 km²、触れる三角形 61 個 |
| 割合が相対 1e-6 を超えて変わったノード | 57 |

1 回の全面の切断積分は軽いが、500 年 × 毎年では 50 s（基準の実行 1 回とほぼ同じ）になる。変わるのは帯の 61 三角形だけなので、
増分にすれば 1 ms 程度になる見込み（§6.2）。

## 2. 局所の平面（chart）

### 2.1 目的

全球化（`docs/plan.md`）では内部座標が球面の 3 次元単位ベクトルになり、shapely と切断積分は立方体球の心射図法のタイル上で行う。
P6 の境界の操作（制御点の移動、面の分割と併合、制御点の挿入と削除、前線の法線、距離、吸着）を**「chart に写して平面で計算し、
戻す」**形で書けば、全球化で替えるのは chart の実装と座標の型だけになる。P6 の時点では chart は恒等写像（LAEA の平面がそのまま
大域の座標）で、振る舞いは今と**ビット単位で同じ**。

### 2.2 契約（`eranshahr.space.chart`、新規。`space.projection` と同じ層）

```python
type GlobalPoints = Points
"""大域の座標。P6 では投影平面の (n, 2) メートル（いまの Points と同じ）。全球化で (n, 3) の単位ベクトルになる。
P6 の境界のコードはこの別名だけを使い、(n, 2) を前提にしない。"""


class Chart(Protocol):
    @property
    def key(self) -> str:
        """chart を識別する安定な文字列（辺の home chart の記録、キャッシュの鍵）。例 "identity:<crs>"、"gnomonic:face3:i2j5"。"""

    def to_plane(self, pts: GlobalPoints) -> Points:
        """大域 → chart の平面（メートル）。chart の外の点は ValueError（黙って写さない）。"""

    def from_plane(self, xy: Points) -> GlobalPoints: ...

    def covers(self, pts: GlobalPoints) -> NDArray[np.bool_]:
        """chart が有効に写せる点（心射図法なら中心から 60° 以内など）。"""

    def scale(self, xy: Points) -> NDArray[np.float64]:
        """各点の平面の長さ / 真の長さの (最小, 最大) の (n, 2)。tol と距離の換算に使う。恒等写像では 1。"""

    def area_density(self, xy: Points) -> NDArray[np.float64]:
        """真の面積 / 平面の面積。恒等写像では 1。心射図法（R = 1、中心が原点）では (1 + x² + y²)^(-3/2)。"""


@dataclass(frozen=True)
class IdentityChart:
    crs: str  # Mesh.crs。key は f"identity:{crs}"


class ChartAtlas(Protocol):
    def chart_for(self, pts: GlobalPoints) -> Chart:
        """pts を全て覆う chart（決定的：同じ点なら同じ chart）。地域の実行は常に IdentityChart。"""
```

`World` に `atlas: ChartAtlas`（既定は `IdentityAtlas(mesh.crs)`）を足す。

### 2.3 境界の操作は chart の上で書く（`eranshahr.features.border_ops`、新規）

```python
def frontier_normals(layer: PartitionLayer, edge_id: int, chart: Chart) -> Points
    """辺の内部制御点での単位法線（chart の平面、辺の左の面から右の面へ）。"""

def displaced(layer: PartitionLayer, edge_id: int, offsets: ArrayLike, chart: Chart) -> PartitionLayer
    """内部制御点を chart の平面で法線方向に offsets（真のメートル。scale で換算）動かした新しいレイヤ。
    位相を壊せば TopologyError（元は不変）。"""

def resample_edge(layer, edge_id, *, max_spacing: float, min_spacing: float, chart: Chart) -> PartitionLayer
    """制御点の間隔を保つ：max_spacing を超えれば曲線上の点を挿入、min_spacing 未満は削除。"""

def distance_to_edges(layer, edge_ids, pts: GlobalPoints, chart: Chart) -> NDArray[np.float64]
    """点から辺の集合までの真の距離（いまの frontier_distance を一般化）。"""
```

- 操作の記録（§3.3）は**大域の座標**で持つ（どの chart で計算したかに依らず再生できる）。
- いまの `PartitionLayer` の編集メソッドは、恒等 chart では上の関数の中からそのまま呼ぶ。P6 のモデルのコード（§4）は
  座標の配列を直接いじらず、この関数群だけを使う。

### 2.4 全球化のときの注意（P6 では実装しない。契約に余地を残すだけ）

- **辺の home chart**：Catmull–Rom の形は、どの平面で補間するかで変わる。同じ辺を操作ごとに別の chart で補間すると、両側の面の
  共有が保てても形が揺れる。推奨：`PartitionEdge` に `chart: str | None`（home chart の `key`、P6 では `None` = 恒等）を
  足す余地を残し、全球化では辺の生成時に決めて固定する。制御点が home chart の外へ出る編集は chart を替え（形が少し変わる）、
  `Change.detail` に記録する。
- **心射図法の利点**：大円が直線に写るので、`tol` の折れ線の各線分が測地線の弧になる。切断積分は平面の面積に `area_density`
  を掛ける（P1 の重みの厳密さは心射図法の歪みで失われうる：全球化で確かめる、要確認）。
- `tol` は真のメートルで持ち、chart では `tol × scale_min` で折れ線化する（平面で細かめ＝真の誤差は `tol` 以下）。

## 3. 時間とともに変わる境界の表し方（問い 1）

### 3.1 案の比較

| 案 | 利点 | 欠点 |
|---|---|---|
| A. 変化の出来事ごとの版（スナップショット） | 史料（年ごとの地図）と同じ形。位相は各版で検査済み。いまの `FeatureHistory` で書ける | 版だけでは「なぜ」が残らない。モデルの小さな動きで版が増える |
| B. 連続な制御点の軌跡 `x_k(t)` | 滑らか。補間で任意の時刻 | 鍵の時刻の間で位相の有効性が保証できない（2 つの有効な版の線形補間は交差しうる）。切断積分のキャッシュが毎時刻無効になる。史料は軌跡でなく年代つきの多角形。面の数が変わる変化（分割・併合）を表せない |
| **C. 操作の列＋実体化した版（推奨）** | 各操作が出所と原因を持つ（「なぜ」）。再生で決定的に版を作れる。版は A と同じく位相検査済み。史実とモデルと介入を同じ列に並べ、分岐は列の継ぎ目になる | 操作の種類の契約が要る |

推奨は C。A は C の実体化（キャッシュ）として持つ。B は採らない。前線の滑らかな動きが要るなら、小さな操作を毎年（閾値を超えたときだけ）
積む（§4.5）。

### 3.2 2 層：行政単位と帰属（推奨）

政体の面を直接動かす（いまの「面＝政体」）と、割譲のたびに `split_face`・`merge_faces` で幾何を作り直し、ID が派生 ID に
変わり、切断積分も全面でやり直しになる。史実の割譲はほぼ常に**単位ごと**（「ニシビスと 5 つのティグリス以東の地方」「アルメニアの
5 分の 4」）なので、次の 2 層に分ける：

1. **行政単位の分割**（`units`：`PartitionLayer`、面＝単位、例えば 100–300 面）。州・サトラピー・地区、海や湖、砂漠。
   幾何は**ほとんど動かない**（動くのは前線の漂いと、まれな単位の分割・併合だけ）。
2. **帰属**（状態）：単位 → 主権者（`owner`）と実効支配者（`controller`。平時は同じ。戦時の占領で違う）。割譲・征服・離反は
   帰属の付け替えだけで、**幾何は変わらない**。

政体の境界は「異なる政体に属する 2 単位の共有辺」から派生する（§6.1 の `frontier_edges`）。飛び地は単位の帰属で自然に表せる
（いまは「同じラベルの複数の面」）。後方互換：単位の層だけが与えられ帰属が無ければ「単位＝政体」（いまのシナリオのまま）。

### 3.3 データ構造（`eranshahr.state.borders`、新規）

```python
@dataclass(frozen=True)
class PolityRecord:
    id: FeatureId
    properties: Properties              # いまの POLITY_DEFAULTS の性質 + capital（都市 ID の添字ではなく下の capital）
    capital: FeatureId | None = None    # 首都の都市（cities の ID）。補給の起点（§4.2）
    founded: float | None = None
    ended: float | None = None          # 消滅した時刻（ID は再利用しない）
    parents: tuple[FeatureId, ...] = () # 分裂・併合の元
    external: bool = False              # 領域の外に本体がある（ローマ、ラーシドゥーン朝）。§4.2 の外部の兵力

@dataclass(frozen=True)
class Relation:
    kind: Literal["client", "alliance"]   # 従属（ラフム朝 → サーサーン朝）、同盟
    a: FeatureId; b: FeatureId; start: float; end: float | None

@dataclass(frozen=True, eq=False)
class PolityState:
    units: PartitionLayer
    owner: Mapping[FeatureId, FeatureId]        # 単位 → 主権者（帰属しない単位は政体 "polity:none"）
    controller: Mapping[FeatureId, FeatureId]   # 単位 → 実効支配者
    polities: Mapping[FeatureId, PolityRecord]
    relations: tuple[Relation, ...] = ()
    occupied_since: Mapping[FeatureId, float] = {}   # controller != owner になった時刻
    version: int = 0                             # 適用した変更の数（キャッシュの鍵の補助。同一性で比べる）

# 操作（大域の座標で持つ。すべて frozen、純粋）
MovePoints(edge: int, indices: tuple[int, ...], xy: GlobalPoints)
InsertPoint(edge: int, index: int, xy) / RemovePoint(edge: int, index: int) / MoveVertex(vertex: int, xy)
SnapEdge(edge: int, tag: str)
SplitUnit(unit: FeatureId, path: GlobalPoints, ids: tuple[FeatureId, FeatureId] | None)
MergeUnits(a: FeatureId, b: FeatureId, new_id: FeatureId | None)
Transfer(units: tuple[FeatureId, ...], to: FeatureId, kind: Literal["cession", "conquest", "secession", "union"])
Occupy(units, by: FeatureId) / Release(units)            # controller だけを変える
FoundPolity(record: PolityRecord, units: tuple[FeatureId, ...])
EndPolity(id: FeatureId, reason: str)
SetPolityProperties(id: FeatureId, properties: Properties)

@dataclass(frozen=True)
class BorderChange:
    t: float
    ops: tuple[BorderOp, ...]           # 一度に適用（途中で失敗すれば全体を取り消す）
    source: Source                      # HISTORICAL / MODEL / INTERVENTION / OVERRIDE
    operation: str                      # "treaty"、"campaign"、"drift"、"secession"、...
    detail: str = ""
    causes: tuple[Cause, ...] = ()      # 因果ログの原因（兵力、補給の費用、戦争の名前）

def apply_change(state: PolityState, change: BorderChange, *, atlas: ChartAtlas) -> PolityState
    """純粋。位相・参照の誤りは TopologyError / KeyError / ValueError で、state は変わらない。
    不変条件：owner と controller は全単位を覆う。終わった政体は単位を持たない（持たせる操作は ValueError）。
    単位を全て失った政体は自動では終わらせない（EndPolity は系が出す：§5）。"""

@dataclass(frozen=True)
class BorderHistory:
    times: tuple[float, ...]; states: tuple[PolityState, ...]; changes: tuple[BorderChange | None, ...]
    def at(self, t) -> PolityState; def changes_of(self, unit_or_polity) -> tuple[BorderChange, ...]
    def replay(initial: PolityState, changes) -> BorderHistory   # 決定的
```

単位の幾何の変化は内部で `FeatureHistory[PartitionLayer]` にも記録し、P2 の `Change`（`added`・`removed`・`modified` は
副作用で変わった単位を含む）を保つ。

### 3.4 史実の年表をデータとして持つ

**Cliopatria**（Seshat Global History Databank、`github.com/Seshat-Global-History-Databank/cliopatria`）を確かめた
（2026-12-14 の main の `cliopatria.geojson.zip`、47,151,553 バイト。スクラッチに取得して読んだだけで、リポジトリには入れていない）：

| 項目 | 内容 |
|---|---|
| ライセンス | **CC BY 4.0**（`LICENSE.md`）。帰属の表示と変更の明示が要る。本体の MIT と両立（データとして取得・キャッシュし、出所に `licence CC-BY-4.0 (attribution)` を記録） |
| 引用 | Cioni, Reddish, Zsambok, Levine, Cook, Francois, Hoyer, Turchin (2025) *Scientific Data* 12, 247, doi:10.1038/s41597-025-04516-9。版は Zenodo 13363121 にも |
| 形式 | GeoJSON 1 ファイル、EPSG:4326、13,246 行。列：`Name`、`FromYear`・`ToYear`（両端を含む整数の年、負は BCE）、`Type`（`POLITY` / `RELATION`）、`Area`（km²、EPSG:6933）、`Wikipedia`、`Wikidata`、`SeshatID`、`Components`・`MemberOf`（同盟や従属の関係） |
| 作り方 | 前の時代の図を写して、記録された変化を手で直す（論文の要旨による。出典の地図帳の一覧は論文の本文、未読で**要確認**） |
| 時間の解像度 | 一定の刻みではなく、変化のたびに行が切れる（サーサーン朝は 215–643 年に 39 行、区切りの間隔は 1–40 年） |
| 空間の解像度 | 粗い：サーサーン朝の 592 年の外周の線分長は中央値 34 km、90% 分位 82 km（研究領域内、LAEA で実測）。メッシュ（5–25 km）より粗い |
| 研究領域（150–750 年）の政体 | パルティア（–237）、サーサーン朝（215–643）、ローマ帝国（–394）→ 東ローマ帝国（395–632）→ ビザンツ帝国（633–）、ラーシドゥーン朝（633–665）、ウマイヤ朝（656–）、ラフム朝、ガッサーン朝、アルメニア王国（途切れあり）、カフカス・アルバニア、アディアベネ（–370）、エフタル、バラサガン、ダーブーイ朝など |
| 重なりと隙間 | 調べた年（300、362、364、386、388、591、592、640、645、652）の `POLITY` の行どうしに 100 km² を超える重なりはない。隙間はある（海、砂漠、記録のない所）。従属国（ラフム朝）は宗主と別の多角形 |
| 確かめたい区切り | 363 年（ヨウィアヌスの和約）は区切りにならず、ローマの研究領域内の面積は 358–366 → 367–370 の区切りで減る（割譲が 367 年に出る。意図かは**要確認**）。387 年（アルメニアの分割）は区切りがある（アルメニア王国 218,319 → 143,646 km²）。591 年（マウリキウスの和約）は 587–591 → 592–601 で東ローマの領域内の面積 161,844 → 226,211 km²。629 年（ヘラクレイオスの回復）にも区切り。サーサーン朝の最後の行は 641–643 で、ふつうの終わり（651 年、ヤズデギルド 3 世の死）より早い |

他の候補：CShapes は 1886 年以降で使えない。Euratlas は世紀ごとの商用データ（ライセンス**要確認**）。historical-basemaps
（aourednik）は GPL-3.0 と見られ（**要確認**）、本体に入れるならプラグインに隔離が要る。Barrington Atlas（地図 67、89–91）、
Dodgeon & Lieu (1991)、Greatrex & Lieu (2002) は手で選ぶ出来事の出典として使う（データとしては取り込まない）。サーサーン朝の
州（クスト、シャフル）の開いた幾何のデータは見つけていない（Gyselen の印章に基づく行政地理が文献の基準、**要確認**）。

**変換（推奨）**：多角形を位相つきの分割に直接当てはめない（重なり・隙間・粗さを直すのは合わせ込みになる）。代わりに、
各区切りの年に**単位ごとの帰属を多数決で決める**：

```python
# eranshahr.data.sources.cliopatria（DataSource、群 eranshahr.datasources。版は Zenodo のレコードと sha256 で固定）
class Cliopatria(DataSource): ...   # 変数 "polities"：bbox と年の範囲で切り出した行（WKB と列）

# eranshahr.data.borders
@dataclass(frozen=True)
class OwnershipRow:
    unit: FeatureId; polity: FeatureId; start: float; end: float; source: Source; share: float

def ownership_timeline(units: PartitionLayer, mesh: Mesh, rows, crosswalk: Mapping[str, FeatureId], *,
                       weight: NDArray | None = None, min_share: float = 0.5,
                       unclaimed: FeatureId) -> tuple[OwnershipRow, ...]
    """各区切りの年に、単位の重み（既定はノードの集中質量 × 陸の割合）の min_share 以上を覆う政体を帰属にする。
    なければ unclaimed。同率は ID の昇順。行の Name / Wikidata → 政体 ID は crosswalk（シナリオのデータ）。"""

def timeline_changes(timeline, *, curated: Sequence[BorderChange] = ()) -> tuple[BorderChange, ...]
    """隣り合う区切りの帰属の差を Transfer の BorderChange（出所 HISTORICAL:cliopatria）にし、手で選んだ出来事で
    同じ単位・同じ期間の変化を置き換える（出所 HISTORICAL:<出典>）。"""
```

- **crosswalk**（シナリオのデータ）：`"Roman Empire"`（Q2277）・`"Eastern Roman Empire"`・`"Byzantine Empire"`（Q12544）→
  `polity:rome`。名前が変わっても ID は 1 つ。`"Rashidun Caliphate"` → `polity:rashidun`、`"Umayyad Caliphate"` →
  `polity:umayyad`（別の政体にするか、継承とするかはシナリオが決める）。従属国（ラフム朝、アルメニア王国）は別の政体にし、
  `RELATION` の行と `MemberOf` から `Relation(kind="client")` を作る（宗主に数えるかはシナリオの選択、§11）。
- **手で選んだ出来事**（`scenarios/sasanian_borders.py`、出典つき）：363 年（ニシビス、シンガラ、ティグリス以東の 5 地方の割譲：
  Ammianus 25.7.9）、387 年ごろ（アルメニアの分割、年代は 384–387 で諸説、**要確認**）、591 年（マウリキウスの和約）、
  628–630 年（591 年の境界の回復）、633–651 年（アラブの征服の段階、日付は**要確認**）、651 年（サーサーン朝の消滅）。
  Cliopatria の日付の粗さ（367 年）はこれで直す。直したことは出所に残る（`because_of("jovian_treaty")` で引ける）。
- **表現の誤差の床**：単位の解像度で多数決をとるので、史実モードでも Cliopatria の多角形とは一致しない。その差（§8 の IoU）は
  モデルの誤差ではなく表現の誤差として報告する。

### 3.5 モードと分岐

| モード | 系 | 出所 |
|---|---|---|
| 史実 | `HistoricalBorders(changes)`：変更をその時刻に適用 | HISTORICAL |
| モデル | `BorderModel(params)`（§4、§5） | MODEL |
| 分岐 | `HistoricalBorders(changes, until=t_d)` + `BorderModel(params, start=t_d)` | t_d より前は HISTORICAL、後は MODEL |
| 史実の出来事・モデルの幾何 | `HistoricalBorders(outcomes_only=True)`：戦争の勝敗と講和の日付だけを史実にし、割譲する単位はモデルが選ぶ | 勝敗は HISTORICAL、単位の選択は MODEL |
| 介入 | `BorderIntervention(t, change)`（`engine.interventions` に足す）。`HistoricalBorders` の変更を名前で消す `suppress(names)` も | INTERVENTION |

どのモードでも状態は同じ `PolityState` で、他の系はモードを知らない。

## 4. 境界の動きのモデル（問い 2）

### 4.1 何が動かすか

| 要因 | 扱い | 理由 |
|---|---|---|
| 兵力 | `military_strength`（政体の系、兵 × 質）＋ 外部の兵力（`external_strength`、§4.2） | P4 で既にある |
| 補給と距離 | 経路グラフの費用 `c_p(x)`（首都・自領の都市から）と損耗の長さ `λ_L` | Boulding (1962) の「力の距離による減衰」。経路グラフは道路・川の船・渡河・地形をすでに含む |
| 川と山 | **重ねて数えない**：攻め手の `c_p` に渡河費用と地形の費用が入っているので、川の向こう・山の向こうでは攻め手のポテンシャルが自然に落ちる | 二重計算を避ける |
| 要塞・城壁 | 守り手の倍率 `D_u = 1 + δ_f F_u`（`F_u`：単位内の要塞の都市（都市の性質 `fortified`）、城壁の地物との交わり） | ニシビス、ダラ、アミダは攻囲に何年も耐えた |
| 住民の支配度 | 単位の状態 `C_u ∈ [0, 1]`（§5.2）。税の効率と離反の危険率に効く。前線の動きには既定では効かせない | 支配度のモデルは不確か。最初は切って足す |
| 戦争の開始 | **仮定（いまの `War`）のまま**。戦争の内生的な開始は P6 の範囲外（§11） | 開始のモデルは結果より不確か |

### 4.2 支配のポテンシャル

政体 `p` の点 `x` での

    S_p(x) = (S_p + E_p) · exp(−c_p(x) / λ_L),    Φ_p(x) = ln S_p(x)

- `S_p`：前年の `military_strength`（遅れの読み）。`E_p`：外部の兵力（政体の性質 `external_strength`、既定 0。研究領域の外に
  本体があるローマやラーシドゥーン朝のための仮定。出所 OVERRIDE）。
- `c_p(x)`：経路グラフ上の最安の費用（m 相当）。起点は `p` が支配する単位の都市（首都は費用 0、他の都市は `c_garrison`
  の割増）。外部の兵力は `p` が領域の境界に接する単位の境界ノードから入る（外部の政体は領域の端から来る）。
  多始点の Dijkstra 1 回（政体ごと。§6 の費用）。
- `λ_L`（損耗の長さ）：既定 500 km 相当（**要確認**：前近代の軍の作戦半径の目安。地域で合わせない。不確実なパラメータとして
  `LogNormal` で引ける）。

### 4.3 戦争の年ごとの進行（戦役）と講和

戦争 `w = (A, B)` が続く年ごとに、**前線の単位**（相手が支配する単位と辺を共有する、自分が支配する単位）について、
相手が奪う確率

    π_{A→u} = q_u · S_A(x_u)^γ / ( S_A(x_u)^γ + (D_u · S_B(x_u))^γ ),    q_u = 1 / (1 + F_u (T_siege − 1))

（Tullock の競争関数、指数 `γ`。`x_u` は単位の代表点（最大の都市、なければ重心）。`q_u` は 1 年で落ちる割合：要塞なら平均
`T_siege` 年）。奪えば `Occupy(u, by=A)`（出所 MODEL、原因に両者の `S(x_u)`・`c`・`D_u`）。1 年に 1 側が奪える単位は
`n_max`（既定 2）まで、`π` の大きい順。乱数は**出来事ごとの鍵つきストリーム**
`streams.stream("system", "borders", "campaign", w.name, f"{t:g}", u)`（§6.6）で引くので、政体や戦争を足しても他の
引きがずれない。

**講和**（戦争の終わりの年、`War.end`）：`T_hold` 年（既定 2）以上占領した単位は `Transfer(kind="cession")`、それ未満は
`Release`（返還）。史実モードで勝敗だけを史実にするとき（§3.5）は、`War.outcome`（新しい任意の欄：`"a"`・`"b"`・
`"status_quo"`）が講和の規則を上書きする（勝者の占領は全て割譲、敗者の占領は返還）。事象 `treaty`（割譲した単位、人口、
面積、原因に戦争・占領の事象を `caused_by`）。

### 4.4 結果から幾何へ

- **割譲・征服・占領は単位ごと**（§3.2）：幾何は変わらない。前線は単位の境界に沿う。
- **前線の漂い**（選択肢、既定は切る：`drift_speed = 0`）：平時に、所有者の違う 2 単位の共有辺（吸着していない辺）の内部
  制御点 `x_k` を、法線 `n_k`（A 側から B 側へ）の向きに

      Δ_k = v_d · dt · tanh( (Φ_A(x_k) − Φ_B(x_k)) / s_d )

  だけ動かす（`|Δ_k|` はさらに隣の辺までの距離の 1/4 で頭打ち）。動きは単位ごとに溜め、`|Σ Δ| ≥ d_min`（既定 2 km）で
  1 つの `MovePoints` を出す（毎年の小さな変化でキャッシュを壊さない）。`TopologyError` なら 1 回だけ半分にして試し、
  だめなら捨てる（決定的）。3 単位以上が会う頂点は動かさない（単位が他の単位を食わない）。制御点の間隔は `resample_edge`
  （§2.3）で保つ。
- **自然境界への吸着**：吸着した辺（`snapped`）は動かない。漂う辺がタグ（`"river"`、山稜）の鎖に長さの 8 割以上で
  `d_snap` 以内に来たら `SnapEdge`（出所 MODEL、detail `"river frontier"`）。ユーフラテスやティグリスが前線になる過程を
  表す（史実の 299–363 年のティグリス以東は川を越えた例：吸着は既定で切る選択肢にもする）。
- **単位の分割**（`SplitUnit`）は、講和が単位の一部だけを渡す史実の出来事（手で選んだ出来事）のためだけに使う。
  モデルは単位を分割しない（単位の解像度がモデルの解像度）。

### 4.5 時間の刻み

| 過程 | 刻み | 理由 |
|---|---|---|
| 戦役（占領） | 1 年（戦争の続く年） | 戦役の季節 |
| 講和（割譲・返還） | 戦争の終わりの年 | 史実の和約の時点 |
| 漂い | 1 年、閾値 `d_min` を超えたら適用 | キャッシュの無効化を減らす |
| 支配度・離反（§5） | 1 年 | |
| 帰属の表（出力） | 1 年（変化が無ければ同じ行） | P5 のアンサンブルで集計できるように |

境界の系は年の**最初**に走る（前年の兵力を遅れで読み、その年の変更を適用する。他の系はその年の境界を見る）。
`before=("production", "polity", "war", "demography", "migration", "trade")`。

### 4.6 パラメータ（既定値は目安。地域で合わせない）

| 名前 | 既定 | 意味 | 出典・注 |
|---|---|---|---|
| `lambda_logistics` | 5e5 | 損耗の長さ（経路の費用、m 相当） | 目安、**要確認** |
| `gamma` | 1.0 | 競争関数の指数（1 で兵力の比に比例する勝率） | Tullock (1980)。1 は中立の選択 |
| `siege_years` | 3.0 | 要塞の単位が落ちるまでの平均の年数 | ニシビスの 3 度の攻囲（338、346、350）から目安、**要確認** |
| `fort_defence` | 1.0 | 要塞の守りの倍率の増分 `δ_f` | 目安 |
| `max_occupations` | 2 | 1 側が 1 年に奪う単位の数の上限 | 目安 |
| `hold_years` | 2.0 | 講和で割譲になる占領の年数 | 目安 |
| `garrison_cost` | 0 | 首都以外の都市から出る補給の割増 | |
| `drift_speed` | 0 | 漂いの速さ（m/年。0 で切る） | |
| `drift_scale` | 1.0 | `s_d` | |
| `drift_min_step` | 2,000 | 適用する最小の動き（m） | |

すべて `Param`（`Uncertain` 可）で、ストリーム `("param", "borders.<欄>")` から引く（P4 の仕組み）。

### 4.7 因果ログ

事象 `occupation`・`treaty`・`cession`・`border_drift`・`snap`・`polity_founded`・`polity_ended`・`secession`。原因は
両側の兵力・外部の兵力（出所つき）、`c_p(x_u)`、`D_u`、引いた乱数の値（再現の確認用）、戦争の仮定（`War` の出所 OVERRIDE、
史実の結果なら HISTORICAL）。`caused_by` は占領 → 講和 → 割譲 → その年の移住・飢饉、とつながる。

## 5. 政体の生成と消滅（問い 3）

### 5.1 ID と名前

- 政体の ID は安定：作者の ID（`polity:sasanian`）か、モデルが作る政体は `derived_id((親,), "secede", salt=単位の ID の
  並びの ID)`（`features.ids` の規則。名前空間 `polity`）。消滅した ID は再利用しない（`PolityRecord.ended`）。
- 名前は基盤の外（ラベル表）。Cliopatria の名前の変化（ローマ → 東ローマ → ビザンツ）は crosswalk で 1 つの ID にまとめる。
- 領域の外にだけいる政体（633 年より前のラーシドゥーン朝）は単位を持たない `PolityRecord(external=True)` として、
  史実の変更か外部の兵力で領域に入る。

### 5.2 規則

| 出来事 | 条件（モデル） | 操作 |
|---|---|---|
| 消滅 | 単位を 1 つも支配せず、占領もしていない（領域の外にしか残らない場合を含む） | `EndPolity(reason="no units")`、事象 `polity_ended` |
| 征服による併合 | 上の消滅の原因が占領・割譲の連鎖（最後の単位を奪った政体を `caused_by` に） | `Transfer(kind="conquest")` と `EndPolity` |
| 合意による併合 | シナリオの出来事だけ（婚姻・継承の合同） | `Transfer(kind="union")` と `EndPolity` |
| 分裂（離反） | 支配度 `C_u` が `C_crit` 未満の、連結な単位群（主権者の首都を含まない）について、年の危険率 `h = h_0 · exp(β (C_crit − C̄))`。**既定は切る**（`h_0 = 0`） | `FoundPolity`（性質は親を写す）＋ `Transfer(kind="secession")` |
| 継承の分裂 | シナリオの出来事だけ（例：590 年のバフラーム・チョービーン） | 同上、出所 HISTORICAL か OVERRIDE |

支配度（P6e、選択肢）：`dC_u/dt = (C*_u − C_u)/τ_C`、
`C*_u = σ( Φ_owner(x_u) − max_{q≠owner} Φ_q(x_u) − k_f f_u − k_w w_u )`（`f_u`：飢饉の不足、`w_u`：戦争の圧力、`σ`：ロジスティック）。
税の効率 `e_i` に `C_u` を掛ける（P4 の `collection_slope` と並べる。P4.2 で P6 に回した「遠さ」と「支配の度合い」の項）。

### 5.3 サーサーン朝の消滅の検査

史実モードでは 651 年の手で選んだ出来事（`EndPolity`、出所 HISTORICAL）。Cliopatria だけなら 643 年の後に単位が無くなり、
規則で 644 年に終わる（差を表に出す）。メルヴは研究領域の外なので、「領域内の最後の単位を失った」と「国家の終わり」は
別の日付になりうる（§11）。

## 6. 既存の系との結合（問い 4）

### 6.1 境界は状態に置く（エンジンの変更）

- 状態変数 `POLITY_STATE = "polity_state"`（`PolityState`、書き手は境界の系）。初期値はシナリオの `features`（単位の層）と
  新しいフック `Scenario.polities(units, p) -> PolityState`。`World.features["polities"]` は初期の単位として残す。
- `systems.common.membership(ctx)` は `POLITY_STATE` があればそこから政体の所属を、無ければいまの面＝政体を返す（後方互換）。
  返す型は今の `Membership` と同じ口（`ids`・`shares`・`main`・`totals`・`nodes_of`・`node_property`）の Protocol にする。
- 作用：`Effect.feature_inputs: tuple[str, ...] | None`（既定 `None`＝全ての地物を読む＝いまの保守的な振る舞い）。
  `roads`・`rivers`・`irrigation` は `()` を宣言する（政体を読まない）。エンジンは、境界の状態が変わったとき、
  `"polities"` を宣言した作用があるときだけ作用を適用し直す。いまの作用はどれも政体を読まないので、**境界が動いても経路グラフは
  作り直さない**。
- 出力：表 `borders`（`t`、`unit`、`owner`、`controller`。`TableSpec(("t", "unit"))`）を毎年、変化の版は `borders.parquet`
  （時刻、単位、WKB、出所）に。P5 のアンサンブルで単位ごとの帰属の確率（`P(owner(u) = p, t)`）を集計できる。

### 6.2 所属の計算と費用

    U = UnitShares(units, mesh)            # (U, N)：単位ごとのノードの割合。切断積分、開始時に 1 回
    O = ownership_matrix(state)            # (P, U)：0/1（controller。主権者の集計も別に）
    shares_polity = O @ U                  # (P, N)

| 変化 | 計算 | 見積もり |
|---|---|---|
| 開始 | `cut_matrix(mesh, 単位)` | 0.1–0.5 s（3 面で 0.096 s 実測。単位 100–300 面は**要測定**。P2 の目安は 5 万三角形・50 面で 0.16 s） |
| 割譲・占領（帰属だけ） | `O @ U`（疎） | ミリ秒（要測定） |
| 漂い（幾何） | 変わった 2 単位の行を差分で：`w_u' = w_u + cut(新 \ 旧) − cut(旧 \ 新)`（帯は共有辺の旧と新の折れ線の間の多角形） | 帯の三角形だけ（20 km の動きで 61 三角形、57 ノード：実測）。1 ms 程度 |
| 丸めの累積 | 増分 `K` 回（既定 64）ごとか、列和と集中質量の差が相対 1e-10 を超えたら全面を切り直す | |

`UnitShares.updated(new_units, changed: Mapping[FeatureId, (old_poly, new_poly)]) -> UnitShares`。`main` は密な行列を作らず
（単位 300 × 17,886 = 43 MB になる）、疎行列の列ごとの argmax で求める。

### 6.3 キャッシュの無効化（`systems.common.cached` は物の同一性に結ぶ）

| キャッシュ | いまの鍵・依存 | P6 |
|---|---|---|
| 所属 | `cached(layer, ("membership",), deps=(mesh,))` | `cached(state, ("membership",), deps=(mesh,))`。前の版の `UnitShares` から増分で作る（`PolityState` に前の版への弱参照ではなく、境界の系が `UnitShares` を持ち回る） |
| 都市の政体（交易） | `cached(cities, ("primary_face",), deps=(layer,))` | 単位に対して `primary_face` を 1 回（単位の幾何が変わったときだけ）、政体は `owner[unit]` で引く |
| 戦争の圧力 | `cached(layer, ("war", sides, width), deps=(mesh,))` | `cached(state, ("war", sides, width), deps=(mesh,))`。前線の辺 `frontier_edges(state, a, b)` から `distance_to_edges`（17,886 点、ミリ秒〜数十ミリ秒、要測定） |
| 生産の土地の潜在生産（`tech`） | 入力の SHA-1 にノードの `tech` を含む | `tech` が政体で違うときだけ、境界の変化で作り直しになる。サーサーン朝・ローマは同じ `tech = 1`、砂漠は 0.8 なので、砂漠の単位の帰属が変わると作り直し（費用は**要測定**）。推奨：`tech` は政体の性質のまま、作り直しは変化のあった年だけ（毎年の漂いでは `tech` の差が無い限り起きない） |
| 補給の費用 `c_p` | 新規 | `cached(graph, ("supply", p), deps=(state,))`：政体ごとの多始点 Dijkstra。経路グラフ 1 つと政体の版ごと。打ち切り（`3 λ_L`）。移住の LRU と同じ大きさの見積もりで、政体 5 つなら 1 回 0.1–1 s（**要測定**）。版が変わったときだけ |

### 6.4 税と兵

- 政体の系は `O @ U` の所属で集計する（式は P4 のまま）。占領された単位の余剰は `controller` へ、効率 `e_occ`（既定 0.5）で。
- 外部の兵力 `E_p` は戦役の計算にだけ使い、表 `polity` には別の列（`external_strength`）で出す。

### 6.5 戦争・移住・交易

- **戦争の系**：`War` は仮定のまま。`war_pressure` は政体の前線（`frontier_edges`）から。占領された単位は戦争の間は前線が
  動くので、圧力も年ごとに動く。
- **移住**：戦争の圧力による避難は既にある。割譲のときの退去は選択肢 `cession_flight`（既定 0：割譲された単位の人口の割合を、
  元の主権者の単位へ、移住の行き先の重みで動かす。保存則つき）。史実の例（363 年のニシビスの住民のアミダへの移住、
  Ammianus 25.9、**要確認**）は手で選んだ `StateIntervention` として書く。
- **交易**：境界の摩擦は経路グラフに入れず、交易の系で経路ごとに足す：`c'_ab = c_ab + n_ab · c_border`（`n_ab`：最安経路の
  弧のうち、両端の主たる支配者が違う弧の数。`c_border` 既定 0 = 切る、目安 1e5 m 相当で**要確認**）、交戦中の 2 政体の間は
  `× (1 − closure)`。経路は経路グラフごとにキャッシュ済みなので、境界の変化では `n_ab` を数え直すだけ。関税の収入は
  いまの `trade_tax_rate` のまま。

### 6.6 乱数

境界の系は、出来事ごとに `RngStreams` から鍵つきのストリームを作る（§4.3）。いまの `SystemContext` は系の 1 本の生成器
（`ctx.rng`）しか渡さないので、`ctx.substream(*key) -> Generator`（`RngStreams(seed).stream("system", name, *key)`）を足す。
こうすると、戦争・政体・単位を足しても他の引きがずれず、P5 の共通乱数の対で反実仮想の差がきれいに出る。

## 7. 市域を人口密度の等値線から当てはめ直す（問い 5、選択肢）

- **いまのメッシュでは意味がない**：サーサーン朝のメッシュは 5–25 km、市域は `r = sqrt(P/(π ρ))`（`ρ = 15,000 人/km²`）で
  首都 30 万人でも 2.5 km。都市の人は市域の 1–2 ノードに住む（P4.2）ので、P1 の密度の等値線は市域ではなくメッシュの形を描く。
- **P6 の推奨（P6g）**：人口から半径を決め直す規則（P4 の市域の規則を、交易の都市の質量 `M_c` かノードの都市人口で）を
  `every` 年ごと（既定 25）に、変化が 20% を超えた都市だけに適用する。重なれば P4 と同じく最も近い都市までの距離の 0.45 倍に
  縮める。`AreaLayer.replace` で、出所 MODEL、事象 `city_extent`。キャッシュ（`city_extents`、`supply`）は都市の層の
  同一性で無効になる。
- **等値線の方法（契約だけ、メッシュが市域を解像するときの選択肢）**：密度 `ρ = P/m` の P1 場で、閾値
  `ρ_c = max(ρ_abs, f · ρ_peak)` の等値線を三角形ごとに厳密に切り（P1 は三角形の中で線形）、都市の代表点を含む連結成分の
  外周を等弧長の K 点にとって閉じた Catmull–Rom にする（制御点を通るので等値線上に乗る）。重なり・最小面積は上と同じ。
  P2c の書きにくさ 8（「場から領域を作る補助」）をこの機会にコアの `mesh.fields.isoline_region(field, level, seed_point)` に
  する。
- 境界（§3–§6）とは独立なので、P6 の最後か、全球化の後に回してよい。

## 8. 検証の計画（問い 6）

### 8.1 指標（すべてメッシュのノードの質量で重みづけ、研究領域の中で）

- 政体ごとの面積 `A_p(t)` と人口 `P_p(t)`（所属 × 人口）。
- 史実との一致：`IoU_p(t) = Σ_i m_i min(s_pi, h_pi) / Σ_i m_i max(s_pi, h_pi)`（`s`：モデルの所属、`h`：史実の多角形の
  切断積分の割合）。全政体の面積加重平均も。
- 出来事の時刻の差：名前つきの単位群（「ティグリス以東」「ペルサルメニア」「ダラ」）の帰属が変わった年の、史実との差。
- 消滅の時刻（サーサーン朝）。

### 8.2 段階

1. **史実モードの再現**（P6c の完了条件）：`HistoricalBorders` の再生で、各区切りの年の単位の帰属が年表と一致する（厳密）。
   Cliopatria の多角形との IoU は**表現の誤差の床**として記録する（目安：主要な政体で 0.9 以上を期待するが、目標にして単位を
   調整はしない）。決定性：同じ入力で同じ版の列。
2. **モデルモード（史実の戦争の日付）**：300 年から、戦争は `WARS`（＋アラブの征服を外部の政体の戦争として）、結果はモデル。
   16 メンバーのアンサンブルで指標の分位点を出し、史実の線を重ねる。合わせ込みはしない（§4.6 の既定値のまま）。
3. **勝敗だけ史実**：割譲する単位の選び方（§4.3）だけを試す。363 年・591 年の割譲の単位が史実とどれだけ重なるか。
4. **反実仮想**（P5 の対の比較、共通乱数）：
   - 「ユリアヌスが 363 年に勝つ」：`War("Shapur II's war", outcome="a")`（ローマの勝ち）を介入にし、363 年の手で選んだ
     割譲を `suppress`。ティグリス以東とニシビスがローマに残り、その後の前線・戦争の圧力・税と兵・移住が分かれる。
   - 「アラブの征服がない」：633 年以降のラーシドゥーン朝の変更を `suppress` し、外部の兵力を 0 にする。サーサーン朝が 700 年まで
     残り、人口・交易・飢饉が分かれる。
   - どちらも、分かれた後の政体ごとの面積・人口の差の分位点と `P(<0)`、単位ごとの帰属の確率の地図、`attribution` で
     割譲・征服の事象の因果の連鎖に介入が含まれる割合。

### 8.3 見せるもの

`scripts/p6_run.py`：史実モード・モデルモード・反実仮想 2 つ。図は政体ごとの面積と人口の時系列（史実の線と扇形）、
年ごとの帰属の地図（300、363、387、591、640、651、700）、単位ごとの帰属の確率の地図、IoU の時系列。

## 9. テストの計画

| 確かめること | テスト |
|---|---|
| chart：恒等 chart は今の編集とビット単位で同じ | `tests/space/test_chart.py`：hypothesis で `displaced` の結果と `move_control_point` の結果の制御点が一致、往復 `from_plane(to_plane(x)) == x`。合成の chart（回転と平行移動の chart）で操作しても、戻した結果が恒等 chart の結果と丸め誤差で一致（chart に依らない） |
| 操作と再生 | `tests/state/test_borders.py`：`apply_change` は純粋（元は不変）、失敗は全体を取り消す、`replay` は決定的で版の列が一致、`changes_of` |
| 位相 | 漂いの hypothesis：ランダムな動きで常に有効か `TopologyError`、成功時は全単位の面積の和と全積分が不変（P2 の性質を単位の層で） |
| 所属の増分 | 増分の `UnitShares` と全面の切断積分が相対 1e-12 で一致（漂い 100 回）、列和 = 1、`K` 回ごとの切り直し |
| 帰属の付け替え | 割譲は幾何を変えず、政体の人口の和は不変、割譲された単位の人口が移る |
| 境界の系 | 兵力の比と補給の費用に単調（強い側・近い側が奪いやすい）、要塞が占領を遅らせる（期待値 `T_siege` 年）、`hold_years` の規則、講和の事象と原因、川を越えると攻め手のポテンシャルが落ちる（渡河費用を通して） |
| 生成と消滅 | 最後の単位を失うと `polity_ended`（`caused_by` に占領）、ID は再利用しない、離反の ID は単位の並びに依らない、危険率 0 なら離反しない |
| 乱数 | 政体・戦争を足しても他の出来事の引きが変わらない（`substream`）、同じシードで同じ結果 |
| キャッシュ | 境界の版が変わると所属・戦争の圧力・都市の政体が作り直され、変わらなければ再利用（`test_cache_identity` の形）。境界の変化で経路グラフを作り直さない（`graph_builds` が増えない）。`feature_inputs=("polities",)` の作用があれば作り直す |
| 後方互換 | `POLITY_STATE` の無いシナリオ（P4・P5 の全テスト）の出力がバイト単位で変わらない |
| 史実の年表 | 合成の GeoJSON（重なり・隙間・名前の変化を含む）で `ownership_timeline` の多数決・同率・`unclaimed`・crosswalk、手で選んだ出来事の置き換え。Cliopatria の取得は `-m data` |
| 交易・移住 | 境界の摩擦で流れが減る（`c_border` に単調）、`cession_flight` の保存則 |
| 実データ（`-m data`） | 史実モードで 363・387・591・651 年の帰属、200–700 年が走る、境界の系の追加の時間が基準の実行の 10% 以内（目安） |

## 10. 段階的な実装計画

| 段階 | 内容 | 完了条件 | 見積もり |
|---|---|---|---|
| **P6a** chart と操作 | `space.chart`（`Chart`、`IdentityChart`、`ChartAtlas`）、`features.border_ops`、`state.borders`（`PolityState`、操作、`BorderChange`、`apply_change`、`BorderHistory`） | §9 の chart・操作・再生・位相のテスト | 4–5 人日 |
| **P6b** 単位と帰属、エンジン | 単位の生成（下記）、`UnitShares`（増分つき）、所属の Protocol と `membership` の切り替え、`POLITY_STATE`、`Effect.feature_inputs`、`ctx.substream`、表 `borders`、各系のキャッシュの付け替え | 後方互換、所属の増分、キャッシュ、経路グラフを作り直さない | 6–8 人日 |
| **P6c** 史実の年表 | `data.sources.cliopatria`（版と sha256 の固定、ライセンスの記録）、`data.borders`、crosswalk と手で選んだ出来事（`scenarios/sasanian_borders.py`）、`HistoricalBorders`、`BorderIntervention`、IoU などの指標 | 史実モードの再現（§8.2-1） | 5–6 人日 |
| **P6d** 境界のモデル | 支配のポテンシャル、戦役と講和、漂い（選択肢）、吸着、外部の兵力、事象と因果ログ | §9 の境界の系のテスト、モデルモードのアンサンブル（§8.2-2、3） | 7–9 人日 |
| **P6e** 生成と消滅 | 消滅・征服・合意の併合、支配度と離反（既定は切る）、関係（従属） | §9 の生成と消滅のテスト、サーサーン朝の消滅 | 4–5 人日 |
| **P6f** 反実仮想のデモ | 2 つの反実仮想、`scripts/p6_run.py`、図、`docs/p6-borders.md` を結果で更新、`plan.md` | §8.2-4 | 3–4 人日 |
| **P6g**（任意）市域 | 人口から半径の規則、等値線の領域の補助（契約とテスト） | §7 | 2–3 人日 |

合計 約 31–40 人日（P6g を除けば 29–37）。

**単位の生成（P6b）**：推奨の既定は**地域に依らない生成器**：集落（都市の一覧と Pleiades の集落、間隔 `≥ d_seed`）を種にした
経路グラフ上の費用のボロノイ（多始点 Dijkstra の最寄りの種）。境界は異なる種のノードを結ぶメッシュの辺の双対（三角形の
中点を結ぶ折れ線）を Douglas–Peucker で間引いて Catmull–Rom にする（位相が壊れれば `Polyline`）。渡河費用と山の費用があるので、
境界は大河と稜線に寄る（自然な前線）。海と大きな湖は陸の割合 < 0.5 の連結成分ごとに 1 単位。シナリオは手で選んだ州の分割で
差し替えられる（ローマのオスロエネ・メソポタミア州、サーサーン朝のクスト、アルメニアの地方など。出典つき）。

## 11. 所有者の決定（2026-12-14）

§11 の 12 点はすべて推奨どおりとする（所有者の承認）。以下は承認時点の論点の一覧（記録として残す）。


1. **2 層（単位と帰属）にするか**（§3.2）。推奨は 2 層。面＝政体のまま幾何を動かす案は、割譲ごとに分割・併合と全面の切断積分が要る。
2. **単位の既定の出どころ**（§10）：地域に依らない費用のボロノイ（推奨）か、手で選んだ歴史的な州か。粒度（100–300 単位、
   `d_seed` 50–100 km）も。
3. **史実の既定の出典を Cliopatria にするか**（§3.4）：CC BY 4.0 の帰属表示を受け入れるか。日付の手直し（363 年、651 年）を
   手で選んだ出来事で上書きする方針でよいか。従属国（ラフム朝、アルメニア王国）を別の政体にするか、宗主に数えるか。
4. **外部の兵力**（§4.2）：研究領域の外に本体がある政体（ローマ、ラーシドゥーン朝）の兵力を外生の仮定（性質 `external_strength`、
   出所 OVERRIDE）で与えるか、領域の中の余剰だけで数えるか（後者ではローマがいつも弱すぎる見込み）。全球化までのつなぎ。
5. **前線の漂いを既定で切るか**（§4.4）：前近代の前線は帯で、和約の間の動きは小さいので、既定は切る（割譲は単位ごと）を推奨。
6. **戦争の開始をモデルにするか**：推奨は P6 では仮定（`War`）のまま、結果だけモデル。
7. **支配度と離反**（§5.2）：P6e に入れて既定で切るか、P6 から外すか。
8. **境界を状態に置き、`Effect.feature_inputs` を足すエンジンの変更**（§6.1）でよいか（`World` は静的なまま）。
9. **国家の終わりの定義**（§5.3）：領域内の最後の単位を失った時か、史実の終わり（651 年、領域外のメルヴ）か。
10. **市域**（§7）：P6 では人口から半径の規則だけにし、等値線は細かいメッシュか全球化の後に回すか。
11. **辺の home chart**（§2.4）：全球化で辺ごとに chart を固定する案でよいか（P6 では余地を残すだけ）。
12. **`ctx.substream`**（§6.6）：系の乱数を出来事ごとの鍵つきストリームに広げるエンジンの変更でよいか。

## 12. P6a・P6b・P6c・P6d の実装（2026-12-14）

### 12.1 作ったもの

| モジュール | 内容 |
|---|---|
| `space.chart`（新規） | `GlobalPoints`、`Chart`（`runtime_checkable` の Protocol：`key`・`to_plane`・`from_plane`・`covers`・`scale`・`area_density`）、`ChartAtlas`、`IdentityChart(crs)`、`IdentityAtlas(crs)`、`is_identity` |
| `features.partition`（追加） | `move_control_points(edge, indices, xy)`（複数の内部制御点を 1 回の検査で。1 点なら `move_control_point` と同じ結果）、`replace_edge_points(edge, points)`（端点は元の頂点と厳密に一致しなければ `ValueError`） |
| `features.cut`（追加） | `cut_matrix_on(mesh, polygons, triangles)`：指定した三角形だけの寄与。全三角形を挙げたノードの値は `cut_matrix` と和の順序の丸めまで一致。`cut_matrix` は計算を `_assemble` に括り出しただけ（結果はビット単位で同じ） |
| `features.border_ops`（新規） | `frontier_normals`、`displaced`、`resample_edge`、`distance_to_edges`。すべて chart を引数に取り、恒等 chart では今の平面のコードとビット単位で同じ（`distance_to_edges` は `frontier_distance` と同じ式） |
| `features.units`（新規） | `thin_seeds(points, min_spacing, *, priority=None)`、`units_from_seeds(mesh, graph, seeds, *, tol, ids=None, simplify=None, water=None, namespace="unit")` |
| `state.polity`（追加） | `PolityMembership`（Protocol）、`UnitShares`（`of`・`shares`・`updated`）、`Membership.property`、`REFRESH_EVERY = 64`、`REFRESH_TOL = 1e-10` |
| `state.borders`（新規） | `POLITY_STATE`、`PolityRecord`、`Relation`、`PolityState`（`from_faces`・`active`・`units_of`・`property`）、`frontier_edges`、`ownership_matrix`、操作 11 種と `BorderOp`、`BorderChange`、`apply_change`、`state_diff`、`BorderHistory`（`start`・`record`・`apply`・`latest`・`at`・`changes_between`・`changes_of`・`units_history`）、`replay`、`GroupedMembership` |
| `systems.borders`（新規、プラグイン `borders`） | `BorderSystem(BorderParams(layer="polities", changes=(), table=True))`。表 `borders` と `border_versions` |
| `systems.common` | `polity_state(ctx)`、`unit_shares(units, mesh)`、`seed_unit_shares(shares)`。`membership(ctx)` は `POLITY_STATE` があれば `GroupedMembership`（状態の物に `cached`）、無ければ今の `Membership` |
| エンジン | `SystemContext.substream(*key)`、`Effect.feature_inputs`、`EffectContext.polity_state`、`World.atlas`（既定 `IdentityAtlas(mesh.crs)`）と `World.charts`、`Scenario.polities(units, p)` のフック（`build.simulation` が `initial[POLITY_STATE]` に置く。出所 OVERRIDE）、境界の状態の同一性を見て作用を適用し直す（経路グラフを作り直した理由は `"polities"`） |
| 各系 | 政体・戦争・生産・人口・移住が `POLITY_STATE` を `optional` に宣言。政体の系は `m.property` と単位経由の都市の政体、戦争の圧力は `frontier_edges` と `distance_to_edges` で状態に `cached`、人口の疫病のマスクは状態を依存に持つ |

### 12.2 単位の生成器

- 標識：多始点 Dijkstra（`min_only=True`）を経路グラフの**メッシュの辺の弧だけ**で（並行する弧は最も安いもの。長い弧と道路の
  節点は使わないので、単位はメッシュの辺で連結）。`water`（ノードごとの真偽。例：陸の割合 < 0.5）の連結成分は 1 つずつ単位
  （`unit:water<k>`、性質 `water = 1`）。陸で種から届かないノード（島）は直線で最寄りの種へ。
- 幾何：単位はノードの**中線の双対セル**（三角形を辺の中点と重心を結ぶ線で切ったもの）の和。境界は異なる単位のノードを結ぶ
  辺の中点と三角形の重心を結ぶ鎖、領域境界はメッシュの境界（`Polyline`、`snapped="boundary"`、単位が変わる所は境界辺の中点）。
  次数 3 以上の点（と、単位が変わらない閉じた境界ごとに 1 点）を頂点に、鎖を辺に、面は単位を左に見る鎖をたどる。
- `simplify`（m）を与えると内部の鎖を Douglas–Peucker で間引いた Catmull–Rom にし、`tol` で交差・自己交差すれば間引いた
  `Polyline`、それでもだめなら厳密な鎖に戻す（厳密な鎖は交わらない）。
- 1 つの単位のノードが離れた塊に分かれる（島）と、種を含む塊が ID を持ち、他は `<key>.1`、`<key>.2`…。
- 決定的：ID は種の順、頂点・辺の番号はメッシュのノード・辺・三角形の番号の順。

### 12.3 実測（サーサーン朝のメッシュ、17,886 ノード・35,181 三角形）

| 測ったもの | 結果 |
|---|---|
| 100 年の基準の実行（200–300 年、seed 1）：変更の前と後 | 全表（cities・demography・local_exchange・migration・polity・production・provisioning・routes・trade）、イベント、スナップショット、`run.json`（時間を除く）が**一致**（`production.capacity` の NaN は NaN として一致） |
| 同じ実行に `BorderSystem`（面＝政体、変更なし）を足す | 上の全表とスナップショットが**一致**。違いは `run.json` の系の一覧と、表 `borders` が増えたことだけ。`borders` の系の時間 2 ms / 100 年 |
| 単位の生成（Pleiades の 200–300 年に存在した精確な集落 1,523、`thin_seeds` 25 km で 471 種、陸の割合 < 0.5 を水） | 485 面・1,429 辺。厳密な鎖 0.37 s、`simplify=2000` で 1.70 s（Catmull–Rom 1,363、`Polyline` 66）。2 回の実行で同一。面積の和 / メッシュの面積 = 1（丸めまで） |
| `UnitShares.of`（全面の切断積分） | 3 面 64 ms、485 面 677 ms |
| `UnitShares.updated`（3 面、1 点 20 km） | 18 ms（全面 66 ms）。辺全体 5 km・30 km：36 ms・34 ms（全面 64–75 ms）。全面との差 最大 3e-16（相対） |
| `UnitShares.updated`（485 面、辺全体を 3 km、19 例） | 中央値 18 ms、最大 35 ms（全面 677 ms、約 38 倍）。全面との差 最大 1.6e-16（相対） |

3 面のときの増分の時間は、大きな多角形（数百頂点）と三角形の木の問い合わせ・切断が支配的で、§6.2 の見積もり（1 ms）より大きい。
`cut_matrix_on` は多角形を `shapely.prepare` する（その場で。厳密な述語は変わらない）ことで 30 ms → 18 ms にした。
単位が数百あれば、変わる 2 単位は小さいので増分の利点が大きい。

### 12.4 テスト

| §9 の項目 | テスト |
|---|---|
| chart（恒等はビット単位で同じ、回転の chart は丸めまで同じ） | `tests/features/test_border_geometry.py` |
| `move_control_points`・`replace_edge_points`・法線・再配置 | 同上 |
| 操作と再生（純粋、全体の取り消し、決定的、`at`・`changes_between`・`changes_of`・`units_history`） | `tests/state/test_borders.py` |
| 位相と漂い（hypothesis：成功すれば面積の和が不変、増分の所属で人口の和が不変、最後に全面と一致） | 同上 |
| 所属の増分（全面と相対 1e-12、変わらない面の行はそのまま、64 回で切り直し、分割の新しい面） | 同上 |
| 帰属の付け替え（幾何は不変、政体の人口の和は不変、割譲された単位の人口が移る） | 同上と `tests/systems/test_border_system.py` |
| `GroupedMembership`（面＝政体）が `Membership` とビット単位で同じ | `tests/state/test_borders.py` |
| 単位の生成器（領域を覆う、決定的、重みの和 = 質量、費用で決まる、水と島、誤った種） | `tests/features/test_units.py` |
| 境界の系（P4 の実行と同じ、予定の割譲・占領、表 `borders`・`border_versions`、事象と出所、シナリオのフック） | `tests/systems/test_border_system.py` |
| キャッシュ（変化が無ければ所属を再利用、幾何の変化で増分の `UnitShares`、帰属だけの変化は単位の切断を再利用） | 同上 |
| 経路グラフ（道路の作用だけなら作り直さない、`feature_inputs=None` の作用があれば `"polities"` で作り直す） | 同上 |
| `substream`（同じ鍵は同じ数、他の引きに依らない、鍵・時刻・シードで変わる） | 同上 |
| 後方互換 | 既存の全テスト（`make check`、`pytest -m data`）と §12.3 の 100 年の比較 |

### 12.5 設計からの逸脱

1. `apply_change(state, change, *, mesh=None)`：§3.3 の `atlas` ではなく `mesh`（`SnapEdge` だけが使う）。操作は大域の座標を
   持つので、適用に chart は要らない（chart は操作を**作る**側、`border_ops` が使う）。
2. `replay(initial, changes, *, t0, mesh=None)` はモジュールの関数（§3.3 では `BorderHistory` のメソッド）。同じ時刻の変更は
   与えた順（安定な整列）。`t0` より前の変更は `ValueError`。
3. `BorderChange` に `name` を足した（事象の要約と `changes_of` の表示用）。
4. `UnitShares.updated(new_units)`：§6.2 の `changed` 引数は取らない。面の多角形が同じ物（`is`）かで変わった面を見分ける
   （`PartitionLayer` は変わらない面の多角形を再利用する）。差分は `w + cut(新 \ 旧) − cut(旧 \ 新)` ではなく、旧と新の
   対称差（と境界の対称差）に触れる三角形のノードについて、それらのノードの全三角形を新しい多角形で切り直して置き換える
   （同じノードの値は全面の切断と和の順序の丸めまで一致。差分の式は打ち消しの誤差が残る）。
5. 作用の `feature_inputs`：道路・川・灌漑（と例の壁・ダム・運河）は §6.1 の `()` ではなく自分の層の名前 `(layer,)` を宣言した。
   エンジンが見るのは `"polities"` を含むか `None` かだけなので振る舞いは同じで、読む層の記録として正確。
6. 表 `border_versions`（`t`・`version`・`unit`・`wkb`・`operation`・`name`・`source`）：§6.1 の「変化の版は `borders.parquet`」を、
   表 `borders`（帰属、毎年）とは別の表にした（同じ鍵で幾何と帰属を混ぜないため）。最初の段で全単位、以後は幾何を変えた変更
   ごとに変わった単位（消えた単位は空の `wkb`）。
7. 単位の生成器は水の判定をしない（`water` をノードの真偽で受ける。陸の割合の閾値はシナリオが決める）。種の選び方
   （都市の一覧と Pleiades、`d_seed`）もシナリオの仕事で、生成器は点と `thin_seeds` だけを持つ（地域に依らない）。
   境界は §10 の「三角形の中点を結ぶ折れ線」を正確に言うと中線の双対（辺の中点と三角形の重心を結ぶ鎖）。
8. `GroupedMembership.main` は政体の数 × ノードの密な配列で argmax する（政体は数個なので小さい。§6.2 の 43 MB は単位 × ノードの
   ときの話で、`UnitShares` は `main` を作らない）。
9. `Chart` は `runtime_checkable` にした。`World.atlas` は `None` を受けて構築時に `IdentityAtlas(mesh.crs)` にする（`World.charts`
   は `None` でない型で返す）。
10. P6b に入れなかったもの（§6 にあるが境界のモデル・史実の年表と一緒に作るもの）：占領された単位の余剰の効率 `e_occ`（§6.4。
    いまは controller が全額を集める）、外部の兵力の列、交易の境界の摩擦 `c_border` と `closure`、割譲のときの退去
    `cession_flight`（§6.5）、補給の費用のキャッシュ（§6.3）。いずれも既定では効かない（0 か切る）ので、後方互換には関わらない。
11. 交易の系は所属を使わない（都市の政体は政体の系が引く）ので、`POLITY_STATE` を宣言していない。

### 12.6 レビューを受けた修正（2026-12-14）

1. `SplitUnit` で元の ID を新しい面の片方に使えるようにした（元の単位を先に消し、分割で生じた ID すべてに帰属を移す）。
2. 境界の系の時刻：開始より前の変更と、`changes_due` が時刻より早く渡した変更は、変更の名前つきの `ValueError`。
   1 つの段で適用する変更は名目の時刻の順（同時刻は渡された順）。歴史には**適用した段の時刻**を記録し（`BorderHistory.times`）、
   変更は名目の時刻を保つ。`history.at(t)` は実行が使った状態を返す。
3. メモリ：`BorderHistory` は変更の記録と、最初・`CHECKPOINT_EVERY`（16）ごと・最新の状態だけを持ち、他は `apply_change` の
   再生で作り直す（同じ値の新しい物）。`systems.common.cached` は、クラスが `CACHE_ON_SELF = True` を持つ物（`PolityState`、
   `PartitionLayer`）では項目を物自身に置く（大域の弱参照辞書では、所有者を参照し返す値＝所属・単位の割合が所有者を
   生かし続けていた）。pickle では落とす。80 年毎年の変更で、生きている `PolityState`・`GroupedMembership`・`UnitShares` は
   9 個以下（修正前は 81 個）。
4. `UNOWNED`（`polity:none`）は政体ではない予約 ID：記録を持たず、`active`・税・兵・前線（`frontier_edges` は `()`）に入らない。
   所属は `GroupedMembership.unowned`（ノードごとの割合）と `unowned_nodes()`（政体より多く持つノード）で、報告の地域
   （`regions`）では最後の `"polity:none"` として別に出す。`Transfer` で `UNOWNED` へ移せる（放棄）が、占領はできない。
   その単位の都市の交易は課税しない。
5. `membership(ctx, layer)` は境界の状態があるとき `layer` が `PolityState.layer`（置き換えた層の名前、既定 `"polities"`）と
   違えば `ValueError`。戦争の片方が政体でなくなった（`EndPolity`、`UNOWNED`）ら、その戦争は止まり、最初の 1 回だけ
   事象 `war_stopped` を出す。

### 12.7 P6c（史実の年表）の実装（2026-12-14）

**作ったもの**

- `data.sources.cliopatria`（データ源 `cliopatria`、群 `eranshahr.datasources`）：Cliopatria v0.2.2（コミット
  `04b4e06`、47,151,553 バイト、sha256 `20d8e38b…2f003` を固定。GitHub の raw から取得、`data/raw/cliopatria/`）。
  ライセンスは既存の `Licence`（CC-BY-4.0、帰属、Cioni et al. 2025 の引用、「changed」の明示）。変数 `polities`：bbox に
  かかり年の範囲に重なる行を bbox で切って `make_valid`（数値の列 `from_year`・`to_year`・`area_km2`・`relation`、行ごとの
  JSON に名前・種類・Wikidata・`Components`・`MemberOf`）。キャッシュは新しい鍵 `data/cache/cliopatria/` だけ
  （`hyde35`・`PROCESSING_VERSION` には触れない）。`cliopatria_rows` で `CliopatriaRow` に読み戻す。
- `data.borders`：`timeline_rows`（crosswalk で名前 → 政体 ID、`None` は捨てる、**crosswalk に無い名前は `KeyError`**、
  平面へ投影）、`ownership_timeline`（区切りの年ごとに単位の重みの `min_share`（0.5）以上を覆う政体、無ければ
  `UNOWNED`、同率は ID の小さい方。覆いはノードの点の包含 × `UnitShares` の重みで測る。**水の単位（`water` 属性）は常に
  `UNOWNED`**）、`CuratedEvent` と `apply_curated`（出典つきの出来事が `[t, until)` の間その単位の帰属を置き換える。
  `from_`：`t` での元の帰属で単位を選ぶ、`after`：データが `after` に `to` へ移す単位だけ（遅すぎる日付を早める）、
  `to=None`：`t` の直前の帰属を保つ（襲撃を征服と描いた多角形、早すぎる日付）。後の出来事が勝つ。水の単位は動かさない）、
  `timeline_changes`（区切りごと・出所ごとの `Transfer` の `BorderChange`。初めて単位を持つ政体は同じ変更の先頭で
  `FoundPolity`、最後の単位を失い二度と持たない政体は最後で `EndPolity`、関係は両方が存在するとき `AddRelation`）、
  `timeline_relations`（`RELATION` の行の「Alliance between A and B」→ 同盟、「A (nominally) subject to B」→ 従属）、
  `initial_state`。`Timeline.rows()` が設計の `OwnershipRow`（単位・政体・期間・出所・覆いの割合）を返す。
- `state.borders.AddRelation`（関係を足す操作、両方の政体が存在し終わっていないこと）と `Relation.active(t)`。
- `systems.borders`：`BorderParams.until`（分岐点：それ以降の変更を捨てる）と `suppress`（名前で捨てる）。
  `HistoricalBorders(changes, *, until, suppress)`：年表の再生。**年表の途中から始める実行は追いつく**（開始より前の変更を
  初期状態に適用し、出所 `HISTORICAL:borders (n changes before t0 applied at the start)` で状態を置き換える）。
  `suppressed(*names)`（知らない名前は `ValueError`）。`accept_border_intervention`。
- `engine.interventions.BorderIntervention(t, name, change, suppress, detail)`（`docs/p4-engine.md` §2.4）。
- `systems.polity`：境界の状態に `external` の政体があるときだけ、表 `polity` に列 `external_strength`（その政体の
  性質、他は 0）。`military_strength` には足さない（P6d の戦役が使う）。外部の政体が無ければ表は前と同じ。
- `analysis.borders`：`ownership_iou`・`iou_series`（政体ごとの単位の面と、Cliopatria の多角形を研究領域で切った面の IoU）、
  `area_by_polity`・`series_by_polity`（表 `borders` と `polity` から面積と人口の時系列）、`first_holding_time`・
  `first_losing_time`・`event_timing_errors`（単位群が政体に移った／離れた年と参照の年の差）。
- `scenarios/sasanian_borders.py`：crosswalk（ローマ・東ローマ・ビザンツ → `polity:rome`、ウマイヤ朝は別の政体、従属国は別の
  政体）、手で選んだ出来事 9 つ（下表）、従属の関係 4 つ（アルメニア → ローマ 299–363、ペルサルメニア → サーサーン朝
  387–428、ラフム朝 → サーサーン朝 270–602、ガッサーン朝 → ローマ 529–584。年代の一部は**要確認**）、外部の兵力の仮定
  （`rome_external_strength`・`rashidun_external_strength`、いずれも `Uniform(10,000, 40,000)`、根拠は**要確認**）、
  単位の生成（`units`：都市の一覧（優先）と Pleiades の 200–700 年に存在する精確な集落・砦・駅を種に、`D_SEED` = 50 km で
  間引き、開始時の経路グラフの費用のボロノイ、陸の割合 < 0.5 は水）、`history_data`（単位・行・生の年表・直した年表・関係、
  メッシュごとにキャッシュ）、シナリオ `Historical`（P4 の基準に `HistoricalBorders` と初期の境界、`"polities"` は単位）。
- `scripts/p6c_run.py`：年表の要約、出来事の時刻の差、IoU、200–700 年の実行、図 `data/cache/figures/p6c_ownership.png`
  （年ごとの帰属）・`p6c_series.png`（政体ごとの面積と人口）・`p6c_iou.png`（IoU の時系列）。

**手で選んだ出来事**（`CURATED`。地域は粗い経緯度の多角形で、単位は `from_`・`after` で選ぶ）

| 出来事 | 期間 | 内容と出典 |
|---|---|---|
| ニシビスはローマ領 | 299–371 | 299 年の和約から 363 年までニシビスはローマ（Petrus Patricius fr. 14、Dodgeon & Lieu 1991、**要確認**）。Cliopatria はその単位を 370 年までアディアベネとする（データの癖）。期間をデータ自身の割譲の 371 年までとし、後の出来事であるヨウィアヌスの和約が 363 年に勝つ |
| ヨウィアヌスの和約 | 363–371 | ニシビス・シンガラ・ティグリス以東の 5 地方をローマからサーサーン朝へ（Ammianus 25.7.9–11）。Cliopatria は 367–371 年。アミダとマルテュロポリスはローマに残す |
| 395 年のフンの襲撃は征服でない | 396–402 | Cliopatria が 396–401 年にフンの政体をアルメニア・東アナトリア・メソポタミアに描くのを、395 年の帰属に戻す（Greatrex & Lieu 2002、**要確認**） |
| アルメニア王政の廃止 | 428–439 | バハラーム 5 世がアルタシェス 4 世を廃し、マルズバーンの州に（Garsoïan 1997、**要確認**）。Cliopatria は 438 年まで王国 |
| 591 年の和約 | 591–592 | ダラ・マルテュロポリス・ペルサルメニアの大半とイベリアをローマへ（Theophylact 4.13–5.15、Whitby 1988、**要確認**）。Cliopatria は 592 年 |
| 602 年の後にラフム朝はない | 629–634 | 602 年の後、ヒーラはイヤース・イブン・カビーサとペルシアの総督が治め、633 年にハーリド・イブン・ワリードが取る（Donner 1981、Bosworth「Lakhmids」EI2、**要確認**）。Cliopatria は 629–633 年にラフム朝を再び描く |
| 629 年の撤退までのペルシアの占領 | 626–629 | アラビッソスの合意（629 年 7 月）までペルシアの守備隊が残る（Howard-Johnston 1999、**要確認**）。Cliopatria は 626–628 年に返す |
| クテシフォンの陥落 | 637–638 | アル・カーディシーヤの後（636 か 637、**要確認**）、637 年（タバリー、ヒジュラ暦 16 年）。Cliopatria は 638 年 |
| ニハーヴァンド | 642–644 | ジバールとハマダーンが 642–643 年に落ちる（**要確認**）。Cliopatria は 644 年 |
| 東方の保持 | 644–650 | ファールス・ケルマーン・スィースターン・ホラーサーンは 649–650 年のイブン・アーミルの遠征までヤズデギルド 3 世のもの（Kennedy 2007、Pourshariati 2008、**要確認**）。Cliopatria は 643 年で帝国を終える |
| 最後の避難所 | 650–651 | ホラーサーンとメルヴは 651 年（651/652、**要確認**）の王の死まで。研究領域の最後の単位を失ってサーサーン朝が終わる |

387 年のアルメニアの分割（西はローマ、ペルサルメニアはサーサーン朝の従属国）と 602 年のラフム朝の併合は Cliopatria の
日付が文献と合うので、そのまま使う（629–633 年のラフム朝の行は上の出来事で直す）。

**実測**（サーサーン朝のメッシュ、`scripts/p6c_run.py`、シード 1）

- 単位 221 個（水の単位を含む。面積の中央値 7,230 km²）。生成は開始時の経路グラフのための試しの実行を含めて約 20 秒
  （プロセス内でメッシュごとにキャッシュ）。Cliopatria の切り出し（bbox 38–62°E・25–40°N、150–750 年）は 3.3 秒・267 行、
  うち crosswalk で政体になる行 193。年表の構築は約 4 秒。
- 区切り：生の年表 81、直した年表 88。変更 51（関係 `AddRelation` を含む）。関係 7（Cliopatria の同盟 2 とキダーラの名目上の
  従属 1、手で選んだ従属 4）。関係は両方の政体が単位を持って存在するときだけ状態に入る（キダーラは研究領域に単位が無い）。
- **再現（§8.2-1 の完了条件）**：200–700 年の実行（86.6 秒、P4 の基準と同じ系＋`HistoricalBorders`）の帰属は、直した年表の
  88 の区切りすべてで一致（不一致 0）。単体の再生（`replay`）でも同じ。サーサーン朝の `EndPolity` は 651 年（メルヴを含む
  ホラーサーンの単位を失った時）。生のデータでは最後の単位を 644 年に失う。
- **出来事の時刻の差**（生の Cliopatria − 手で選んだ日付、年）：ヨウィアヌス +8、アルメニア王政の廃止 +11、591 年の和約 +1、
  クテシフォン +1、ニハーヴァンド +2、東方の保持の終わり −6、サーサーン朝の終わり −7。
- **表現の誤差の床**（生の年表の単位の面と Cliopatria の多角形の IoU、研究領域の中）：サーサーン朝 0.90–0.96、ローマ 0.77–0.89
  （研究領域の端の細い帯で単位の粗さが効く）、ラーシドゥーン朝 0.95（640 年）、ウマイヤ朝 0.96（680 年）。640 年のローマは
  0.00（単位は 0、多角形は領域の北西の隅にだけ残る）。調整はしていない。
- 政体ごとの面積（1000 km²）／人口（百万）：300 年 サーサーン朝 2,121／6.14、ローマ 172／1.43、アルメニア 153／0.77、ラフム朝
  188／0.18。600 年 サーサーン朝 2,255／6.42、ローマ 216／1.02。700 年 ウマイヤ朝 3,096／8.05、ダーブーイ朝 57／0.42、
  ローマ 58／0.38。
- 境界の変化が無い実行（P4 の基準 200–300 年）は P6c の後もビット単位で同じ（全表・スナップショット・`run.json`）。

**テスト**

- `tests/data/test_cliopatria.py`：固定した版と sha256、ライセンス、合成の zip からの切り出し（bbox・年・切り取り・関係の行・
  キャッシュ）。
- `tests/data/test_border_timeline.py`：多数決、少数は `UNOWNED`、同率、重み、水の単位、crosswalk（捨てる・知らない名前の
  `KeyError`）、関係の行、手で選んだ出来事（`after`、`to=None`、誤りの検査）、**再生の厳密な一致**、`FoundPolity`・
  `EndPolity`（戻ってくる政体は終わらない）、`AddRelation`、IoU・時刻の差・面積と人口の時系列。
- `tests/systems/test_historical_borders.py`：時刻どおりの再生、`until`（分岐点）、`suppress`/`suppressed`、年表の途中からの
  追いつき（素の `BorderSystem` は拒む）、`BorderIntervention`（変更と抑止、ログ、境界の系が無ければ `ValueError`）、
  `external_strength` の列（外部の政体があるときだけ、兵力は変えない）。
- `tests/scenarios/test_sasanian_borders.py`（`-m data`）：実データの年表の再生の一致とサーサーン朝の終わり（651 年）、すべての抑止の再生（§12.8）、アラブの征服が無い実行、
  200–700 年の実行（`scripts/p6c_run.py` の `main`、図 3 枚、書き出した表 `borders` が全区切りで年表と一致）。

**設計からの逸脱**

1. 手で選んだ出来事は `BorderChange` の差し替えではなく、**帰属の年表の上で**（`CuratedEvent`、地域と `from_`・`after`・
   `to=None`）置き換え、その後で変更を作る（`apply_curated` → `timeline_changes`）。こうすると再生の一致が構成から保証され、
   出来事の出所は変更の出所（`HISTORICAL:<出典>`）と事象の名前に残る。`ownership_timeline` は `OwnershipRow` の tuple ではなく
   `Timeline` を返す（`rows()` で `OwnershipRow`）。crosswalk は名前で引く（Wikidata ではない）。
2. 出来事は設計の 363・387・591・628–630・633–651 に加え、生のデータの癖を直すもの（395 年のフンの襲撃、428 年のアルメニア
   王政の廃止）を足した。387 年と 602 年はデータの日付が文献と合うので直さない。アラブの征服は 637・642・644–650・650–651 の
   4 段（日付は**要確認**）。
3. 水の単位（海・大きな湖）は政体のものにしない（多角形が海を含むと、水の単位の帰属が海岸の数ノードで決まり、面積が膨らむ）。
4. `HistoricalBorders` は年表の途中から始める実行で追いつく（素の `BorderSystem` は開始前の変更を拒むまま）。
   `outcomes_only`（勝敗だけ史実）は P6d に回す。
5. IoU は単位と多角形の幾何の面積で測る（§8.1 のノードの質量で重みづけた式ではない。同じ量の離散化の違い）。
6. 外部の兵力は記録するだけ（`external_strength`）。どの系もまだ使わない（P6d）。値の幅は仮定で**要確認**。
7. すべての政体に P4 のサーサーン朝の性質（`POLITY_PROPERTIES` にあるものはそれ）を与える。`UNOWNED` の単位は既定の性質
   （P4 の「未帰属」の政体の技術 0.8 ではなく 1.0）。史実モードの人口は P4 とは比べられない（境界が違う）。
8. 単位の生成は開始時の経路グラフを得るために短い試しの実行をする（約 20 秒、ディスクにはキャッシュしない）。

### 12.8 P6c のレビューを受けた修正（2026-12-14）

1. **反実仮想は年表の上で行う**。以前は抑止のない年表から作った変更を名前で落としていたので、依存する変更
   （`FoundPolity`・`EndPolity`・後の移転）が壊れた（実データの 18 の抑止が失敗）。いまは `apply_curated(..., suppress=)`
   （`data.borders.HistoricalPlan.timeline(suppress)`）が反実仮想の帰属の年表を作り、変更はそこから導く：
   - 単位を動かさず帰属を保つだけの出来事（`to=None`、または `to` がすでに持ち主）＝**補正**は、抑止するとその時から
     外す（データが再び見える）。
   - 単位を動かす出来事、データの区切り（`"cliopatria v0.2.2 <年>"`、`dataset_change_name`）、行為者の抑止
     （`state.borders.Suppression`、`suppress_actor(polity, from_t, successors=...)`）にかかる変化は起こらず、単位は
     抑止されない次の変化が届くまで前の持ち主に残る。
   - 名前の無い・知らない抑止は `ValueError`。どの抑止も `start` から効く。
   実データで、手で選んだ出来事 11 とデータの区切りの計 98 の名前のどれを 1 つ抑止しても再生が反実仮想の年表と全区切りで
   一致する（帰属と、その時に存在する政体どうしの有効な関係）。所要約 21 秒。
2. **行為者の抑止**：`NO_ARAB_CONQUEST = suppress_actor(polity:rashidun, 633, successors=(polity:umayyad,))`。
   633 年からラーシドゥーン朝とウマイヤ朝へのすべての移転が無く、単位は前の持ち主に残る（サーサーン朝は 700 年に 99 単位）。
   分岐点の後は P6d の境界のモデルが引き継ぐ前提（それまでは前線が凍る）。`Historical(suppress=(NO_ARAB_CONQUEST,))` の
   630–660 年の実データの実行がテスト（`-m data`）にある。
3. 出来事の `from_` は `[t, until)` のどこかの区切りでの持ち主で照合する（`t` だけでなく）。「629 年の撤退までのペルシアの
   占領」は 20 → 36 単位（627–628 年にデータが返す西の単位も 629 年まで保つ）。出来事は時刻の順に、前の出来事で直した年表に
   適用する（後が勝つ）。
4. 抑止の名前の検査：`HistoricalBorders(suppress=)`（計画が無ければ変更の名前、行為者・時刻つきは計画が要る）、
   `Historical(suppress=)`、`BorderIntervention.suppress`（境界の系が受け取った時に検査。計画があれば介入の時刻から
   計画をやり直し、それより前の変更は変えない）。すべての出来事は自分の名前で抑止できる。
5. `EndPolity` は政体の関係を終える：終わりが後なら終わりをその時刻に、まだ始まっていない関係は落とす。
6. Cliopatria の 629–633 年のラフム朝の行を出典つきの出来事「602 年の後にラフム朝はない」で直す。また、ニシビスを
   アディアベネとするデータの癖を「ニシビスはローマ領 299–371」で直し、ヨウィアヌスの和約はローマからだけ取る（5 単位）。
   ヨウィアヌスの和約を抑止すると、その 5 単位は 600 年でもローマに残る。
7. モジュールの説明のテストのファイル名を直し、再生のテストで関係も比べる。

修正後の実測：区切り 88、変更 51、200–700 年の実行（71.7 秒）は全区切りで年表と一致。出来事の時刻の差に「602 年の後に
ラフム朝はない」の −5 を足す。IoU・面積・人口は §12.7 と同じ（300 年のローマ 174／1.47、アディアベネ 6／0.09 だけ変わる）。
P4 の基準はビット単位で同じ。

### 12.9 P6d（境界のモデル）の実装（2026-12-14）

**作ったもの**

- `systems.border_model`（新規、プラグイン `border_model`）：`BorderModelParams(BorderParams)`（§4.6 の欄すべて、
  `wars`・`start`・`outcomes`・`fortresses`・`cities`・`external`・`entries`・`clients_fight`）と `BorderModel(HistoricalBorders)`。
  変更・計画の再生（`until` の前）に、`start`（既定 `until`、無ければ実行の開始）からモデルの変更を足す。年ごとの順序：
  その年の史実の変更 → 外部の政体の成立 → 講和 → 最後の単位を失った政体の終わり → 戦役 → 漂い。
  - **支配のポテンシャル**：`S_p(x) = S_p e^{−c_p(x)/λ} + E_p e^{−e_p(x)/λ}`。`S_p` は前年の `military_strength`（`optional`
    の遅れの読み）、`c_p` は `p` が支配する単位の都市（首都 0、他は `garrison_cost`。都市が無ければ単位の代表点）からの
    経路グラフの費用、`e_p` は外部の兵力の入口（`p` の単位と `entries` の単位が領域の境界に接するノード。無ければ入口の
    単位の代表点）からの費用。多始点の Dijkstra（`supply_costs`）を政体・状態ごとに 1 回。渡河・地形は経路グラフの費用に
    入っているので重ねない。
  - **戦役**：前線の単位ごとに `π = q_u S_A^g / (S_A^g + (D_u S_B)^g)`（`capture_probability`）、`π` の大きい順に
    `max_occupations` まで、引きは `ctx.substream("campaign", 戦争, 年, 単位)`。奪えば `Occupy`、自分の側の持ち物なら
    `Release`（奪回）。事象 `occupation`（原因：両側の兵力と外部の兵力（出所 OVERRIDE）、`c_A(x_u)`、`λ`、`D_u`、`π`、
    引いた値、戦争の仮定）。
  - **講和**（`War.end` 以降の最初の年）：その戦争でモデルが占領し、まだ占領者が持つ単位を、`hold_years` 以上なら
    `Transfer(cession)`、未満なら `Release`。`outcomes=True` で `War.outcome` があれば、勝者の占領はすべて割譲、敗者の占領は
    すべて返還（`status_quo` は全返還）。事象 `treaty`（`caused_by` に占領の事象、原因の戦争の出所は勝敗が史実なら
    HISTORICAL）。講和で単位を失い、単位を 1 つも持たなくなった外部でない政体は `EndPolity`（事象 `polity_ended`、
    `caused_by` に講和）。
  - **外部の政体**：`external` の記録で、戦争の側でまだ実行に居ないものは戦争の最初の年に単位なしで `FoundPolity`
    （事象 `polity_founded`）。`entries` の単位から攻める。
  - **従属国**：`clients_fight=True`（既定）で、戦争の側にその側の有効な従属国（`Relation` の `client`）を含める（単位は
    奪われうる、兵力は守りに足す）。占領するのは戦争の政体だけ。
  - **前線の漂い**（既定は切る：`drift_speed=0`）：§4.4 の式。和平中の所有者の違う 2 単位の共有辺（吸着していない辺）の
    内部制御点を、強い側から弱い側へ動かし、2 単位の他の辺までの距離の 1/4 で頭打ち。辺ごとに溜めて `drift_min_step`
    を超えたら `MovePoints`（失敗は半分で 1 回、だめなら捨てる）。頂点は動かさない。事象 `border_drift`。
  - モデルの変更の出所は `MODEL:borders.model`、名前は空（抑止の対象でない）。パラメータは `Param`（`("param",
    "borders.<欄>")` から引く）。
- `state.polity.War.outcome`（`"a"`・`"b"`・`"status_quo"`・`None`）。戦争の系は使わない。
- `systems.polity`：`PolityParams.occupation_efficiency`（`e_occ`、既定 0.5）。占領された単位（支配者 ≠ 所有者）の余剰
  （`Σ_i s_ui surplus_i`）の `1 − e_occ` を占領者の課税対象から引く。占領が無ければ何も変わらない。
- `systems.trade`：`TradeParams.border_cost`（既定 0）・`war_closure`（既定 0）・`wars`。最安経路の弧のうち、両端が違う
  政体（支配者）の単位にある弧の数 `n_ab` で `c'_ab = c_ab + n_ab · border_cost`（どの政体でもない単位の端は数えない。
  経路そのものは変えない）。交戦中の 2 政体の都市の間の流れに `1 − war_closure`。`graph_node_polities`（経路グラフの
  ノード → 支配者。グラフと単位の層ごとにキャッシュ）。両方 0 なら `POLITY_STATE` を読まず、結果は前と同じ。
- `systems.movement`：`MigrationParams.cession_flight`（既定 0）。単位の所有者が政体 `p` から変わったら、その単位の人口の
  割合 `f` が `p` の（所有者で数えた主たる）ノードへ、移住の重み `A_j e^{−c_j/λ}` で、単位の最も出る者の多いノードから
  `cutoff · λ` の内に移る。届く先が無ければ誰も出ない。保存則つき。事象 `cession_flight`（`caused_by` にその年の境界の
  変化）。
- `scenarios/sasanian_borders.py`：`FORTRESSES`（ニシビス・ダラ・アミダ・マルテュロポリス・シンガラ・エデッサ・
  レサイナ・カッリニクム・キルケシウム。攻囲の記録から、**要確認**）、`ARAB_CONQUEST`（`War("Arab conquest", 633, 652,
  (rashidun, sasanian), outcome="a")`）、`WAR_OUTCOMES`（各戦争の勝敗、**要確認**）、`model_wars()`、`entry_units(timeline,
  polity)`（年表が初めてその政体に与える単位：ラーシドゥーン朝の入口）、シナリオ `Modelled`（300 年まで年表、その後
  モデル。戦争の系にもアラブの征服の戦争を足す）と `ModelledOutcomes`（勝敗だけ史実）。モデルのパラメータは既定のまま。
- `scripts/p6d_run.py`：3 つのアンサンブル（`Historical`・`Modelled`・`ModelledOutcomes`、同じシード）と指標、図。

**検証（§8.2-2・3、`scripts/p6d_run.py`、8 メンバー、シード 0–7 を 3 つのアンサンブルで共有、200–700 年、調整なし）**

史実のメンバーは 10 の年すべてで年表と一致（不一致 0）。モデルは 300 年まで年表と同じ（IoU 1.00）。

- **IoU**（単位の面積で重みづけ、年表に対して。中央値 [5–95 %]）：

  | | 365 | 400 | 500 | 600 | 640 | 660 | 700 |
  |---|---|---|---|---|---|---|---|
  | サーサーン朝・モデル | 0.90 | 0.92 | 0.79 | 0.93 | 0.89 | 0.00 | 0.00 |
  | サーサーン朝・勝敗は史実 | 0.94 | 0.96 | 0.83 | 0.97 | 0.86 | 0.00 | 0.00 |
  | ローマ・モデル | 0.33 | 0.32 | 0.32 | 0.31 | 0.00 | 0.00 | 0.09 |
  | ローマ・勝敗は史実 | 0.86 | 0.81 | 0.81 | 0.67 | 0.00 | 0.00 | 0.21 |
  | アラブ（ラーシドゥーン＋ウマイヤ） | – | – | – | – | 0.00 | 0.01 | 0.01 |

  メンバー間の幅は小さい（例：ローマ・モデル 0.30–0.33）。
- **面積**（1000 km²、年表 | モデル | 勝敗は史実）：ローマは 400 年 171 | 459 [448–490] | 174、600 年 216 | 455 | 180。
  サーサーン朝は 600 年 2,255 | 2,132 | 2,220、660 年 0 | 2,115 | 2,199。アラブは 660 年 3,155 | 23 [12–69] | 23。
  アルメニアは 365 年に 153 → 49（ローマの従属国として戦争の側に入り、サーサーン朝に奪われる）。ラフム朝はモデルでは 364 年に
  ローマに単位をすべて取られて終わる（史実は 602 年まで）。勝敗は史実のモードでは残る。
- **人口**（百万、モデル − 史実、同じシードの対）：サーサーン朝 400 年 −0.83 [−0.93, −0.67]（勝敗は史実 −0.27）、600 年 −1.20
  （−0.26）、660 年 +5.57（+6.34）。ローマ 400 年 +0.87（+0.13）。アラブ 660 年 −8.14。どれも `P(<0)` は 0 か 1（8 対すべてが
  同じ向き）。
- **出来事の時刻**：363 年の割譲（5 単位）、591 年の割譲（9 単位）、クテシフォンの陥落、サーサーン朝の終わりは、どのメンバー
  でも起きない（8/8 で無し）。**割譲の単位の重なり**（勝敗は史実、§8.2-3）：Jaccard は 363 年 0.00 [0.00–0.05]（モデルは
  17 単位を割譲させるが、史実の 5 単位を含まない）、591 年 0.00（1 単位）。

**読み方**（正直な評価）

1. 既定のパラメータでは、ローマとサーサーン朝の前線は**拮抗する**：ローマの外部の兵力（`Uniform(10,000, 40,000)`）と
   領内の兵力の和が、サーサーン朝の前線での兵力とほぼ等しく、前線の単位の `π` は 0.4–0.6。各側が年に 2 単位ずつ奪い合うので
   前線は往復し、講和の時に `hold_years` 以上持った単位だけが残る。どこを占領していたかは偶然で、史実の割譲（要塞の
   ニシビス・シンガラ、`q_u` = 1/3）とは重ならない。ニシビスの単位はモデルでも 349–361 年にサーサーン朝が取るが、363 年までに
   ローマが取り返す。
2. ローマが 364 年に面積を 2.6 倍にするのは、ローマの従属国アルメニアと、ペルシアの従属国ラフム朝が戦争の側に入る
   （`clients_fight`）ため：北西のアルメニアとコーカサスの単位がローマに渡り、ラフム朝は消える。史実の勝敗を与えると
   （勝者の占領だけ割譲）ローマの面積は年表に近い（IoU 0.81）。
3. **アラブの征服は起きない**：ラーシドゥーン朝の外部の兵力（約 15,000）はサーサーン朝の前線の兵力（約 39,000、
   領内の兵力 52,000 から距離で減衰）より小さく、`π` ≈ 0.25、サーサーン朝が `π` ≈ 0.75 で取り返す。634–651 年の
   18 年で 23 回の占領、講和で数単位が残るだけ。史実の征服は、602–628 年の戦争の消耗、内戦（628–632）、軍の組織の崩壊
   （Pourshariati 2008）によるが、モデルにはどれも無い（兵力は人口と余剰だけから決まり、戦争の消耗や正統性の危機の項が
   無い）。これは結果として受け止め、パラメータで合わせない。
4. 史実のモードより後のモデルの人口の差は、ほぼ境界の違い（誰がどの単位を持つか）による。660 年以降のサーサーン朝の +5.6 百万
   はアラブの −8.1 百万の裏返し。
5. 費用：同じ並列度で、モデルのメンバーは史実のメンバーより 3–5 % 長い（167–174 秒 vs 161–165 秒、5 並列）。§9 の目安
   （10 % 以内）に入る。

**テスト**

- `tests/systems/test_border_model.py`（15）：Tullock の式と単調性、要塞の上限 `1/T_siege` と倍率、`supply_costs`（距離と
  渡河の費用に単調、割増）、強い側の占領・割譲・`polity_ended` と事象の因果（`caused_by`、原因の名前、出所 MODEL）、
  `hold_years` の規則、史実の勝敗が規則を上書き（原因の出所 HISTORICAL）、奪回、要塞の平均の攻囲年数（60 シードで 2.3–3.7 年、
  開けた単位は 1 年）、外部の政体の成立と入口、鍵つきの引き（同じシードで同じ、別の戦争を足しても同じ事象の引きは同じ）、
  戦争が無ければ `BorderSystem` と表が同じ、分岐点での引き継ぎ、漂い（既定で無し、強い側へ、面積の和は不変、幾何は有効、
  交戦中は無し）、`e_occ`（占領者の税、1 で割譲と同じ）、交易の通行料に単調・交戦中の閉鎖、退去の保存則と事象。
- `tests/scenarios/test_sasanian_borders.py`（`-m data`）：`Modelled` の 290–366 年で 300 年以降の変更はすべて MODEL、
  占領は 337–363 年、364 年の講和（hold rule）、同じシードで同じ占領、`ModelledOutcomes` の講和は史実の勝敗 `'b'`、
  すべての占領が講和で片づく。
- P4 の基準（200–300 年）はビット単位で同じ（全表・スナップショット・`run.json`）。`make check` 888、`-m data` は下記。

**設計からの逸脱**

1. 支配のポテンシャルは領内の兵力と外部の兵力で起点を分ける（`(S_p + E_p) e^{−c_p/λ}` ではなく
   `S_p e^{−c_p/λ} + E_p e^{−e_p/λ}`）。外部の兵力は領域の端から来るので、都市からの費用で減衰させるのは不自然。
2. 要塞は単位ごとの 0/1（`F_u`）で、`BorderModelParams.fortresses`（シナリオの一覧）か都市の性質 `fortified` から。P4 の都市の
   層に性質を足すと P4 の識別子が変わるので、一覧をシナリオに置いた。城壁の地物との交わりは数えない。
3. 従属国は既定で宗主の側で戦う（`clients_fight`。設計に無い選択）。占領するのは戦争の政体だけ。
4. 外部の政体（ラーシドゥーン朝）は戦争の最初の年に単位なしで成立し、入口の単位（年表が初めて与える単位）から攻める。
   政体の終わりは、講和で単位を失って何も持たなくなった外部でない政体だけ（一般化は P6e）。
5. 漂いは川への吸着（`SnapEdge`）と制御点の間隔の保ち直し（`resample_edge`）をしない。頭打ちは 2 単位の他の辺までの距離の 1/4。
6. 交易の摩擦は、両端の単位の支配者が違う弧を数える（どの政体でもない単位の端は数えない。砂漠を挟む 2 政体の間の経路は
   0 になりうる）。閉鎖は流れに掛ける（設計の `× (1 − closure)` を費用でなく流れに）。
7. 退去は所有者の変化すべて（史実の移転も含む）で起こる。既定 0。
8. `e_occ` は占領された単位の余剰を占領者の課税対象から差し引く（ノードごとの係数ではない。境界のノードで他の政体の分を
   減らさないため）。
9. モデルの変更は名前を持たず、抑止できない（介入の変更は足せる）。`BorderModel` の `suppressed` はモデルを保つ。
10. §8.2-2 は 16 メンバーの予定を、依頼どおり 8 メンバーにした。§8.2-4（反実仮想 2 つと `attribution`）、`scripts/p6_run.py`
    の図のまとめは P6f に回す。

### 12.10 P6d のレビューを受けた修正（2026-12-14）

1. **重なる戦争**：ある戦争の前線の単位は、その戦争の両側のどちらかが所有する単位だけにする（他の戦争で占領した第三の政体の
   単位は、別の戦争の相手には奪えない。所有者が攻め手の側なら奪回で `Release`）。講和は相手側（その政体と従属国）が所有する
   単位だけを割譲させ、他は所有者に返す。以前は、W が E から占領した単位を、W とだけ戦う R が奪い、R と W の講和で E の単位が
   R に移った（E は R と戦っていない）。
2. **介入とモデルの順序**：境界の系は、その年の予定の変更と介入を時刻の順に適用してから、モデルの変更
   （`BorderSystem.model_changes`、新しいフック）を**適用後の状態から**計算する。`BorderModel` は `changes_due` ではなく
   `model_changes` を上書きする。
3. **記録の無い占領**（分岐点で既に占領されている単位など）は、両側の戦争の講和で所有者に返す。
4. **漂いの頭打ち**は溜めた移動量に掛ける（1 年ごとの量ではなく）。
5. **出所**：`polity_ended` の `caused_by` はその年のすべての講和、勝敗が史実の講和の原因に `hold_years` を入れない。
   `e_occ` で取れない穀物は輸出に数えず、表 `polity` の列 `grain_occupation_loss`（占領地に残る別の行き先）にする：
   `military_grain + grain_exported + grain_occupation_loss = surplus`。列は境界の状態が政体ごとに 1 単位でない実行（P6 の実行）
   では最初から、そうでなければ最初の占領から書く（P4 の面＝単位の実行は P4 と同じ表のまま）。

テスト 6 つを `tests/systems/test_border_model.py` に足した（重なる戦争、介入を見たモデル、記録の無い占領の返還、溜めた
移動の頭打ち、講和の因果と史実の勝敗の原因、穀物の収支）。§12.9 の検証の数値は修正の前のもの（前線の規則が変わったので、
P6d.2 の最初の検証で取り直す）。

## 13. P6d.2：戦争の終わり方の一般的な仕組み（設計の追補、2026-12-14）

P6d の検証（§12.9）では、史実の 4 つの出来事（363 年・591 年の割譲、クテシフォンの陥落、サーサーン朝の終わり）が
どれも起きなかった。所有者の判断（2026-12-14）：地域に合わせるのではなく、**文献に根拠のある一般的な仕組み**を 4 つ足し、
それぞれの後に同じ検証（8 メンバーの対のアンサンブル `Historical`・`Modelled`・`ModelledOutcomes`、分岐点 300）を
取り直して正直に報告する。パラメータは仕組みの文献の目安で決め、地域の結果で選ばない。順序は (1) → (3) → (2) → (4)。
どれも `BorderModel` の中（またはその状態）にあり、境界のモデルを使わない実行（P4・P5・P6c）は変わらない。

### 13.1 戦争の疲弊（war exhaustion、(1)）

**根拠**：戦争への支持は累積の死傷とともに落ちる（Mueller 1973、*War, Presidents and Public Opinion*）。終戦の確率は
戦争の費用と戦況で上がり、長さそのものでは上がらない（Bennett & Stam 1996、APSR 90 の要旨：「戦争は期間依存でない」。
2026-12-15 の訂正：前の版は「長さとともに上がる」と誤って引いていた。`docs/war-weariness-survey.md` §3.2、§5.1）。前近代の軍は戦闘よりも病気と脱走で毎年かなりの割合を
失う（Landers 2003、*The Field and the Forge*、ch. 13。**要確認**）。財政の負担が講和を促す（Goemans 2000、*War and
Punishment*）。

**状態**：政体ごとの疲れ `W_p ≥ 0`（無次元）、疲弊 `X_p = 1 − e^{−W_p} ∈ [0, 1)`。

**増え方**（戦争中の年、`p` がその年に有効な戦争の当事者のとき）：

    ΔW_p = dt · ( w_dur + w_cas · L_p / n_p + w_fis · B_p + w_occ · O_p )

- `w_dur`：戦争の 1 年ごとの疲れ（長さの効果）。
- `L_p / n_p`：その年の死傷の割合。`n_p = S_p / quality_p`（兵の数）、`L_p = a · n_p · Σ_w σ_{w,p}`、`a`
  （`campaign_attrition`）は戦役の年の損耗率、`σ_{w,p} = S̄_opp / (S̄_own + S̄_opp)` は戦争 `w` の前線での相手の兵力の
  割合（前線の単位での平均。Lanchester の線形の法則の比：損失は相手の兵力に比例）。
- `B_p`：財政の**戦時の追加の**負担 `= max(0, b_p(t) − b_p^peace)`。`b_p = 兵の穀物 / 国家の余剰`
  （`S_p / quality · soldier_cost / surplus_p`、余剰は前年の `surplus` の支配下のノードの和）、`b_p^peace` は最後の平時の
  年の `b_p`（実行の中で平時が無ければ最初の戦時の年の値）。平時の軍も平時に給与を受けるので、`b_p` そのものは水準であって
  疲れではない（2026-12-14 の修正）。P6b の政体の系は戦時に兵を増やさないので、この項は戦争で余剰が減ったときだけ正になる。
- `O_p`：自分が所有し相手が占領している単位の人口の割合。

**回復**：その年に戦争をしていなければ `W_p ← W_p e^{−dt / τ}`（`τ` = `recovery_years`）。

**効果**：
1. 実効の兵力：支配のポテンシャルの `S_p` と `E_p` に `(1 − X_p)` を掛ける（疲れた軍は前線に出せる兵が減る）。
2. 講和への意思：戦争 `w = (A, B)` は、`War.end` より前でも、毎年 `h = h_peace · X_A · X_B` の確率（鍵つきの引き
   `("peace", w, t)`）で講和する（両方が疲れたとき）。どちらかの `X ≥ x_collapse` なら
   その年に必ず講和する（その側の崩壊）。講和の規則は §4.3（`hold_years`、(3) の後は交渉）。勝敗だけ史実のモードでは
   講和の日付も史実のまま（早い講和をしない）。早く終わった戦争は戦争の系の圧力も交易の閉鎖も止まる（状態 `wars_ended`）。

**パラメータ**（既定）：`w_dur` 0.05/年、`campaign_attrition` 0.1/年（**要確認**、Landers 2003）、`w_cas` 1、`w_fis` 1、
`w_occ` 1、`recovery_years` 10（**要確認**）、`h_peace` 1、`x_collapse` 0.9。死傷は人口から引かない（人口の死は既に戦争の
圧力の死亡率で数える。二重に数えない）。表 `war_exhaustion`（`t`・`polity`：`exhaustion`・`weariness`・`casualties`・
`burden`（戦時の追加の負担）・`occupied_share`・`at_war`）。

**既定値の導出**（2026-12-14 の見直し。各項は出典の意味のまま、累積の費用を「耐えられる量の一単位」で割った無次元の量で、
`W` = 1（`X` = 0.63）がその一単位に当たる。四つの項は同じ単位で足し合わせる）：

| 項 | 出典の意味 | 一単位（`W` = 1） | 係数 |
|---|---|---|---|
| 死傷 | 支持は累積の死傷とともに落ちる（Mueller 1973） | 動員した軍と同じ数の累積の死傷（軍を一度入れ替える） | `w_cas` = 1（累積の死傷 / 兵） |
| 財政 | 費用が講和を促す（Goemans 2000） | 平時の軍を超える一年分の国家の余剰の戦費 | `w_fis` = 1（累積の追加の負担） |
| 占領 | 自分の地と人を失う費用 | 全人口の一年分の占領（人口 × 年） | `w_occ` = 1 |
| 期間 | 費用を除いても長さが終戦の確率を上げる（**誤った引用**、2026-12-15 に訂正：Bennett & Stam 1996 は期間依存なしと書く。文献の数値は無い。§13.19） | 一世代（約 20 年）の戦争 | `w_dur` = 1/20 = 0.05/年（P6d.2 のモード。§13.19 の分けた疲弊では 0） |

対等な二者の、占領も追加の戦費も無い戦争では、年の疲れは `0.05 + a/2 = 0.1/年`（`a` = 0.1）、`W` = 1 は約 10 年、早い講和の
危険率 `X_A X_B` はそのとき約 0.4/年。前の既定（`w_fis` = 0.1 × 水準の負担 約 0.45）は、平時から続く水準を疲れとして数えて
年に約 0.045 を足し、合計を約 0.2/年にしていた（§13.6）。

**勝敗だけ史実のモード**（2026-12-14 の決定）：講和の日付は史実の終わりのまま（早い講和をしない）、`W` は記録として溜まり
続けるが、兵力への効果は `1 − min(X, x_collapse)` で頭打ちにする。モデルのモードでは `x_collapse` に達した側はその年に講和
するので、この上限はモデルのモードでは効かない（同じ式で両方のモードを表す）。上限が無いと史実の日付まで続く戦争で `X` →
1 となり、その側の兵力が 0 になって前線が人工的に崩れるか凍る。

### 13.2 講和の交渉（(3)）

**根拠**：戦争は情報と約束の問題の下での交渉で、戦場の結果が相手の強さの見積もりを変え、講和は両方にとって戦い続けるより
よくなったときに結ばれる（Fearon 1995、IO 49；Wagner 2000、AJPS 44；Slantchev 2003、APSR 97）。割譲の大きさは戦況
（war score）に比例し、勝者は価値の高い前線の地方を取る（Goertz & Diehl 1992、*Territorial Changes and International
Conflict*）。

**前線と価値**：側 `L` の前線の単位は、`L` 側が所有し、どちらかの側が支配し、相手側が支配しているか相手側の支配する単位に
隣接する（または相手の入口かその隣の）単位。単位の価値（相手にとっての）は
`v_u = κ_p 人口_u / 人口の平均 + κ_s 余剰_u / 余剰の平均 + κ_f 要塞_u + κ_c e^{−c_win(x_u)/λ}`（平均はその側の前線の単位の
平均、`c_win` は相手の都市（外部の政体は入口）からの経路の費用）。重みは既定ですべて 1（`value_weights`。四つの項がどれも
1 程度の無次元量になるように正規化した上で等しく置く。調整しない）。

**戦況**：`s_{w,A} = ½ (o + X_B − X_A) ∈ [−1, 1]`。`o` は A が支配する B の前線の価値 − B が支配する A の前線の価値を、
両側の前線の価値の和で割ったもの。

**講和の時**：(1) の早い講和の危険率の疲弊を「講和への意思」に置き換える：`u_A = 1 − (1 − X_A)(1 − max(0, −s_A))`
（疲れているか、負けているほど講和を望む。勝っている側は自分の疲弊だけ）、`h = h_peace u_A u_B`。負けている側だけが望んでも、
勝っている側が疲れていなければ講和しない（Wagner 2000：勝っている側は戦い続けて得るものがある間は応じない）。崩壊（`X ≥
x_collapse`）はその年に講和。新しいパラメータは無い。

**割譲**：勝者（`s` の符号。勝敗だけ史実のモードでは史実の勝者。`status_quo` は割譲なし）は、敗者の前線の単位から、価値の
高い順に、累積の価値が `|s|` × 敗者の前線の価値の合計に（単位の価値の半分の丸めで）達するまで取る。今占領しているかは問わない
（占領している単位は占領者に、そうでない単位は勝者に移る）。他の戦争の占領の記録がある単位は取らない。取らない占領はすべて
持ち主に返す。**敗者の崩壊**：敗者が `x_collapse` 以上に疲れているか、前線の単位を一つも支配していなければ、交渉はできず、
勝者は占領しているものをすべて取る（加えて価値の分）。勝敗だけ史実のモードでは割譲の大きさ `|s|` と単位はモデルのもの、
向きだけ史実。

### 13.3 結束と継承の危機（(2)、P6e の支配度と離反を前倒し）

**根拠**：前近代の国家の崩壊は、外の敵だけでなく、敗戦と飢饉の後の内戦・継承の争いから起こる（Pourshariati 2008、
*Decline and Fall of the Sasanian Empire*：628–632 年の内戦と貴族の家門の離反；Turchin & Nefedov 2009、*Secular Cycles*；
Goldstone 1991）。継承の危機の確率は正統性と結束の低さとともに上がる（Kokkonen & Sundell 2014、APSR 108：前近代
ヨーロッパの君主の継承）。

**状態**：政体ごとの圧力 `S_p ≥ 0` と結束 `K_p = e^{−S_p} ∈ (0, 1]`（外部の政体には無い）。

**圧力**：`S ← S e^{−dt/τ_K} + w_L L + w_X X dt`。`L` はその年の、政体が所有する単位の人口の相対的な減少（`max(0, (P_前年 −
P_今年)/P_前年)`、前年は前年の単位の集合で）。飢饉・疫病・戦争の死・割譲のどれもこの一つの信号に入る（人口の死の記録は系の
間で共有されないので、最も一般的な信号を使う）。`X` は (1) の疲弊。既定：`w_L` 5（人口の 5 分の 1 を失うと圧力 1）、
`w_X` 0.1/年、`τ_K` 10 年（どれも**要確認**の置き方）。

**継承の危機**：危機でない政体に毎年 `h = h_0 e^{β(1 − K)}`（鍵つきの引き `("succession", p, t)`）。`h_0` 0.02/年
（Kokkonen & Sundell 2014 の前近代の君主の継承の争いの頻度の目安、**要確認**）、`β` = ln 10（結束が 0 で 10 倍）。期間は同じ
引きの指数分布（平均 `T_c` 3 年）。危機の間：兵力に `(1 − φ_c)`（`φ_c` 0.5）、講和への意思に `u ← 1 − (1 − u)(1 − φ_c)`
（628 年のカワード 2 世のように、内乱の側は講和を求める）。事象 `succession_crisis`（原因：結束、圧力、危険率、引き）と
`crisis_end`。

**離反**：危機の年に、政体が所有し支配する単位ごとに `q = q_0 (1 − K)(1 − e^{−c/λ})`（`c` は首都（無ければ最も人口の多い
単位）からの経路の費用、鍵つきの引き `("secession", p, t, u)`、`q_0` 0.2/年、**要確認**）。その年に離反した単位の連結した
まとまりごとに新しい政体（`FoundPolity`、`parents` = 親、性質は親のもの（外部の兵力を除く）、ID は親・年・まとまりの最初の
単位から決まり、単位の並びに依らない）。離反した政体は親と**内戦**を戦う（モデル自身の戦争：親が a、離反者が b、危機の終わり
まで）。内戦にも (1)(3) がそのまま効く。最初の年の兵力は親の兵力の人口の割合を親から移したもの、疲れは親のものを引き継ぐ
（同じ疲れた国の人と穀物だから。引き継がないと新しい政体は疲弊の差で必ず勝つ）。**離反は勝ったときだけ残る**：内戦の講和で
離反者が勝たなければ、その単位はすべて親に戻り、離反者は終わる（反乱の多くは鎮圧された。勝てば独立と交渉の割譲）。内戦は
戦争の系（戦争の圧力の死亡）と交易の閉鎖には入らない（偏差）。

628–632 年のような内戦は、602–628 年の戦争と疫病の後に**強制せずに**起こるかを確かめる。基準のシナリオにはユスティニアヌスの
疫病（541–545 年）しか無いので、確認には `ModelledSheroe`（シールーエの疫病 627–628 年、サーサーン朝の地で年 10 %、
**要確認**の仮定）を使う。基準（P4・P5）は変えない。

### 13.4 野戦軍・会戦・攻囲（(4)）

**根拠**：前近代の作戦は補給線に縛られ（van Creveld 1977、*Supplying War*；Engels 1978、*Alexander the Great and the
Logistics of the Macedonian Army*：軍は 1 日の行程と補給の距離で動ける範囲が決まる）、会戦の損失は Lanchester の法則で
表せる（Lanchester 1916；前近代の会戦への適用は Hughes 1995 など、**要確認**）。要塞は攻囲の時間で守り手を利する。

**エージェント**（`armies`、既定 True）：戦争ごとに両側の主な政体が一つずつ野戦軍を持つ（内戦も）。状態は位置（単位）と状態
`c ∈ [0, 1]`（損失の後 `army_recovery_years` 2 年で線形に 1 に戻る）。最初の位置は首都の単位（外部の政体は入口、無ければ最も
人口の多い単位）。単位 `u` での軍の強さは `c · f · S_side(x_u)`（§4.2 の支配のポテンシャル：補給の費用が作戦の範囲を限る。
`f = 1/k`：同時に `k` の戦争を戦う政体は兵力を軍の間で分ける）。会戦の損失は政体の兵のうちのその割合 `f` として数える。

**移動**：単位の隣接のグラフ（重みは単位の代表ノードの間の経路の費用。全単位の間の費用の行列をグラフと単位の層ごとに一度計算）
の上を、年に `march_range`（1.5e6 m 相当：1 日約 20 km × 75 日、Engels 1978、**要確認**）まで。通れるのは両側が支配する
単位だけ（第三者の単位は閉じる）。目標：自分の側の地にいる敵軍（迎撃）、到達できて勝ち目のある（そこでの強さが相手以上）敵軍、
それ以外は価値（§13.2）× `e^{−距離/march_range}` が最大の敵の支配する単位。両側の動く順は鍵つきの引きで毎年決める。

**会戦**：軍が敵軍の単位に入ると会戦。`π = capture_probability(c_x S_x, c_y S_y)`（Tullock、鍵つきの引き
`("battle", war, t, u)`）。敗者は軍の `battle_loss_loser`（0.3）、勝者は `battle_loss_winner`（0.1）を失う（**要確認**の
置き方）。損失は (1) の死傷の項に入る（軍の 3 割を失う敗戦は疲れ約 0.3）。敗者は本拠に最も近い自分の側の隣の単位に退く。

**占領と攻囲**：敵の支配する単位に入ると `capture_probability(c_x S_x, S_y の半分（敵軍がいればすべて）, 要塞, ...)` で取る
（鍵つきの引き）。要塞では軍が止まり、毎年 `q π`（`q = 1/siege_years`）で落ちる（平均で `siege_years`）。取れなかった年も
そこで止まる。軍のいない単位は奪われない（単位ごとの独立の争いを置き換える）。(1) の損耗（前線の相手の兵力の割合）はそのまま。
性能の予算：モデルのメンバーは史実のメンバーより時間が 25 % 以内。

### 13.5 検証の手順

各仕組みの後に `scripts/p6d_run.py` を同じシード（0–7）で走らせ、§12.9 の指標（IoU、面積、対の人口の差、4 つの出来事の時刻、
割譲の単位の重なり）を、仕組みを足す前のモデル（同じコードで仕組みを切った版）と並べて報告する。パラメータは調整しない。

### 13.6 (1) 戦争の疲弊の実装と検証（2026-12-14）

**実装**：`BorderModelParams.exhaustion`（既定 True）と §13.1 のパラメータ。`BorderModel.exhaustion(p)`・`fitness(p)`、表
`war_exhaustion`、状態 `wars_ended`（`systems.common.WARS_ENDED`。戦争の系と交易は終わった戦争を無視する）。戦役の各戦争で
前線の平均ポテンシャルから相手の兵力の割合を取り、損耗に使う。講和の事象の原因に `early peace`／`collapse` と両方の疲弊、
占領の事象の原因に `exhaustion p`。境界のモデルを使わない実行は変わらない（P4 のベースラインはビット単位で同じ）。
比較の基準として `ModelledP6d`（P6d.2 の仕組みなし）と `ModelledExhaustion`（(1) だけ）を加えた。

**最初の検証（`--tag p6d2`、p6d2b）からの修正**：(a) 財政の項は水準（約 0.45）を数えていた → 平時を超える分だけ。
(b) 各戦争の相手の割合を攻める向きごとに二度数えていた（対等で約 1、正しくは約 0.5。損耗の項が二倍）→ 戦争ごとに平均。
(c) 年ごとに `max(0, ·)` を取ると、小さく揺れる余剰（地域内のローマ）の揺れが疲れになった → 戦争の累積の追加の負担を
クリップ。(d) 勝敗だけ史実のモードの兵力の効果の上限。p6d2・p6d2b の数字は (b)(c) の前のもので、使わない。

**検証**（8 メンバー、分岐点 300、`scripts/p6d_run.py --tag p6d3`。`ModelledExhaustion` が (1) だけ）：

- 講和：すべての戦争が早く終わる。シャープール 2 世の戦争は中央値 342 年（史実 363）、ユスティニアヌスの頃の戦争 544、
  572–591 年の戦争 578.5、602–628 年の戦争 607.5、アラブの征服 636。開始から 3–7 年。修正の後も期間はほとんど変わらない：
  対等な戦争の疲れは約 0.1/年（§13.1 の導出のとおり）で、`h = X_A X_B` は 5 年で約 0.15/年になり、中央値は 5 年前後になる。
  残る自由な尺度は `h_peace` = 1（「`X_A = X_B = 1` で年に一度」の置き方で、文献の値ではない）。史実の 20 年を超える戦争
  （休戦を挟む）は、この形の危険率では出ない。
- IoU：ローマ 0.65（365–500 年。P6d 0.32）、サーサーン朝 0.92–0.96（P6d 0.88–0.94）。対の人口の差（サーサーン朝、400 年）
  −0.54 M（P6d −1.27 M）。
- 4 つの出来事：どれも起きない（363 年の割譲の単位が 1/8 のメンバーで 247 年遅れて偶然に）。
- 時間：メンバーあたり 123 s（史実 125 s、P6d 138 s）。

### 13.7 (3) 講和の交渉の実装と検証（2026-12-14）

**実装**：`BorderModelParams.bargaining`（既定 True）、`value_weights`（既定 (1, 1, 1, 1)）。§13.2 のとおり：前線と価値、
戦況、講和への意思 `u`、価値の順の割譲（占領していない単位も）、敗者の崩壊、勝敗だけ史実のモード（向きは史実、大きさと単位は
モデル）。講和の事象の原因に `war score`・`value target`・`value ceded`（崩壊のときは `collapse of the loser`）。新しい
パラメータは重みだけで、四つの項を 1 程度に正規化して等しく置いた（調整しない）。

**レビュー前に見つけて直した誤り**：交渉の枝は講和のときに両側の間の占領だけを返していたので、持ち主がその後どちらの側でも
なくなった（従属の関係が終わった）単位の占領が残り続けた（`-m data` のテストが検出）。この戦争の占領の記録はすべて、割譲
しなければ返す（回帰のテストつき）。

**検証**（`--tag p6d3`、`Modelled` = (1) + (3)）：

- 講和の時期は (1) とほぼ同じ（342、506.5、531、544、577、606.5、636）。負けている側の意思は加わるが、勝っている側が
  疲れていなければ講和しないため。
- 戦況の中央値（第一の側、ローマ・ペルシアの戦争ではローマ、アラブの征服ではラーシドゥーンから見て）：ローマ・ペルシアの戦争で −0.2 〜 −0.3、割譲は 1 講和あたり 1–4 単位（P6d の保持の
  規則では 4–15）。前線は動くようになった：ローマの面積は 174（365 年）→ 91 千 km²（640 年）と減り続け、IoU は 0.80
  （365–500 年、(1) だけで 0.65）から 0.48（600 年）へ。史実（591 年にローマが得る）とは逆向き。
- サーサーン朝の IoU 0.93–0.99（365–450 年）、0.82（640 年）。対の人口の差は 600 年で 0.04 M（ほぼ史実のメンバーと同じ）。
- 4 つの出来事：どれも起きない。「363 年の割譲」は 7/8 のメンバーで見つかるが、その単位が 172–246 年遅れて（6 世紀の講和で）
  ペルシアのものになるだけで、363 年の講和ではない（シャープール 2 世の戦争の戦況は −0.05、割譲 1 単位）。割譲の単位の重なり
  （Jaccard）は 0（勝敗だけ史実のモードの 363 年で 0.20）。アラブの征服は 636 年に早く終わり（戦況 +0.06）、サーサーン朝は
  700 年まで残る。
- 勝敗だけ史実のモード：アラブの征服の講和で 16 単位が割譲される（戦況 0.23、崩壊なし）。アラブの面積は 660 年に 169
  千 km²（史実 3155）、IoU 0.05。(1) だけの保持の規則（占領をすべて取る）の 876 より小さい：交渉は戦況に比例してしか
  取らないため。
- 時間：メンバーあたり 125 s（史実 125 s）。予算内。

**読み**：交渉で前線は戦況に比例して動くようになったが、戦争が短いので戦況はいつも小さく（|s| ≲ 0.3）、割譲は 1 回に数単位。
史実の大きな出来事（363 年の 5 単位、591 年の 9 単位、征服）は、戦争が長く続いて一方が大きく優る（または崩れる）ときに
起こる。(2) の結束と継承の危機（相手の内戦が戦況を一方に傾ける：591 年はホスロー 2 世の内戦への介入の結果）と、(4) の
野戦軍（会戦の決着で戦況が大きく動く）が、残る差の候補。

### 13.9 (2) 結束と継承の危機の実装と検証（2026-12-14）

**実装**：`BorderModelParams.cohesion`（既定 True）と §13.3 のパラメータ、`BorderModel.cohesion(p)`・`in_crisis(p, t)`、表
`cohesion`（`t`・`polity`：`cohesion`・`stress`・`loss`・`crisis`・`crisis_started`）、事象 `succession_crisis`・
`crisis_end`・`secession`、内戦（モデルの戦争、`civil war <rebels>`）。早い講和の危険率を `PEACE_HAZARDS` の差し替え可能な
関数にした（§13.8）。シナリオ：`ModelledBargaining`（(1)+(3)）、`ModelledSheroe`（`Modelled` + シールーエの疫病）。

**実装中に直したこと**：(a) 最初の形では離反は内戦の講和で戦況が 0 に近いと独立のまま残り、400 年で数十の一単位の政体が
残った → 離反は内戦に勝ったときだけ残る。(b) 新しい離反者は疲れが 0 で、疲れた親に疲弊の差で勝った → 親の疲れを引き継ぐ。

**検証**（8 メンバー、`--tag p6d4`。`Modelled` = (1)+(2)+(3)、`ModelledBargaining` = (1)+(3)）：

- 危機：1 メンバーあたり中央値 47（うちサーサーン朝 10、約 40 年に一度）。離反 143 [65–398]、ほとんどは内戦で親に戻る。
  サーサーン朝の結束は 540 年 0.73、550 年 0.44（ユスティニアヌスの疫病）、600 年 0.74、628 年 0.84。
- **628–632 年の確認**：`Modelled` では 602–628 年の戦争そのものが 605.5 年（中央値）に早い講和で終わるので、628 年には
  20 年あまり平和が続いている：626–634 年にサーサーン朝の危機が始まったのは 1/8。シールーエの疫病を加えると
  （`ModelledSheroe`）結束は 628 年 0.51、632 年 0.44 に下がり、危機は 3/8。勝敗だけ史実のモード（戦争は 628 年まで続き、
  疲れが飽和して結束は 600–632 年に約 0.37）では 4/8（疫病なし）。結束 0.85 での 8 年の偶然の確率は約 0.2（8 中 1.6）、
  0.5 では約 0.4（8 中 3.4）なので、628–632 年のような危機は「強制せずに起こりやすくなる」が、確実には起こらない。
  史実の危機は戦争の終わりの直後の内乱で、モデルではその戦争が早く終わることが最大の違い。
- IoU：ローマ 0.60（550 年）・0.44（600 年）（(1)+(3) 0.68・0.48）、サーサーン朝 0.79–0.99（(1)+(3) とほぼ同じ）。
  対の人口の差（サーサーン朝）：600 年 −0.07 M、640 年 +1.75 M（シールーエの疫病で +0.64 M）。
- 4 つの出来事：どれも起きない。危機は兵力を下げ講和を早めるが、外の戦争の戦況を大きく動かすほど長く重なる例は少ない。
- 時間：メンバーあたり 127 s（史実 123 s、+3 %）、勝敗だけ史実のモード 140 s。

**読み**：危機と離反は一般的な形で起こり、疫病と戦争の疲れで起こりやすくなる。外の戦争との結びつき（相手の危機が戦況を
傾ける：591 年）は、戦争が短く、危機の時期と重ならないので弱い。(4) の野戦軍と、§13.8 の講和の危険率の形（休戦と再開）が
残る候補。

### 13.10 (4) 野戦軍・会戦・攻囲の実装と検証（2026-12-14）

**実装**：`BorderModelParams.armies`（既定 True）、`march_range`・`battle_loss_loser`・`battle_loss_winner`・
`army_recovery_years`。§13.4 のとおり。事象 `battle`（原因：両軍の強さ、`π`、引き、損失の割合）、軍による占領の事象（要約に
`army`、要塞では原因に `siege`）。シナリオ：`ModelledCohesion`（(1)–(3)、軍なし。前の `Modelled`）。`ModelledP6d`・
`ModelledExhaustion`・`ModelledBargaining` も軍なし。

**実装中に直したこと**：各戦争の軍が政体の全兵力で戦っていたので、同時に多くの内戦を戦う親は全兵力の軍をいくつも持ち、会戦
ごとの損失を全軍のものとして払った（疲れが急に増え、離反者が勝ちやすくなった：600 年に離反者の単位 8–35）→ 同時に `k` の
戦争を戦う政体は兵力を `1/k` ずつ分け、損失もその割合で数える（回帰のテストつき）。この前の検証（`--tag p6d5`）は使わない。

**検証**（8 メンバー、`--tag p6d6`。`Modelled` = (1)–(4)、`ModelledCohesion` = (1)–(3)）：

- 戦争の長さ（中央値、年）：(1)–(3) で 3–5、(1)–(4) で 1–3.5（シャープール 2 世の戦争 2、572–591 年 1.5、602–628 年 1.5、
  アラブの征服 3）。会戦の敗北は軍の 3 割の損失として疲れを一度に 0.3 ほど上げ、講和の危険率 `u_A u_B` が早く上がるので、
  戦争はさらに短くなる。外の戦争の会戦は 1 メンバーあたり 11–35。
- **戦争と危機の重なり（591 年の型）**：外の戦争の講和 56 のうち、戦争中に一方が危機にあったのは 8（(1)–(3) で 10）。危機の
  側の戦況の中央値は −0.17 [−0.40, 0.11]（(1)–(3) で −0.03）：軍があると、危機の側が負ける（兵力が半分の軍が会戦で負ける）
  という型ははっきりするが、戦争が短いので重なる例は少ない。勝敗だけ史実のモード（戦争は史実の長さ）では 41/56 が重なり、
  危機の側の戦況は −0.06。
- 628–632 年の確認：`Modelled` 1/8、`ModelledSheroe` 2/8（(2) だけで 3/8）、勝敗だけ史実のモード 5/8。
- IoU（600 年）：サーサーン朝 0.88（(1)–(3) 0.92）、ローマ 0.65（0.44）。離反者の単位（600 年）4–21（(1)–(3) 0–14）。
  対の人口の差（サーサーン朝）：600 年 −1.08 M（(1)–(3) −0.07 M）。
- 4 つの出来事：**勝敗だけ史実のモードで 363 年の割譲が 3/8 のメンバーで 364 年に起こる**（割譲の単位の重なり Jaccard 中央値
  0.17、最大 0.8）。軍が前線の要塞を攻囲して取り、戦争が史実の長さ続くと、講和で史実に近い地が割譲される。モデルのモードでは
  どれも起きない。591 年の割譲、クテシフォンの陥落、サーサーン朝の終わりはどのモードでも起きない。
- 時間：メンバーあたり 128 s（史実 125 s、+2 %）、勝敗だけ史実のモード 137 s（+10 %）。予算（+25 %）内。

**読み**：野戦軍で占領は軍の動きに従い、会戦と攻囲が戦況を作る。戦争の長さが史実に近ければ（勝敗だけ史実のモード）、363 年の
割譲のような出来事が出始める。モデルのモードでの最大の差は戦争の短さで、これは講和の危険率の形（§13.8）の問題として残る。

### 13.11 (1)–(4) のレビューを受けた修正と、情報の収束の実装・検証（2026-12-14）

**修正**（cbb44fb..c3f1ca6 のレビュー、それぞれ回帰のテストつき）：

1. 同じ会戦が一年に二度（同じ引きで）戦われた：退く単位のない敗者がその場に残り、相手の行軍がまたそこへ来た → 一つの戦争の
   会戦は一年に一度。二度目に出会えば両軍はにらみ合って止まる。会戦の勝者はその単位を取ろうとしてよい（敗軍が最後の単位に
   残っても、勝者が取れないことはない）。
2. 戦争に加わらない第三の政体の単位を軍が取った（支配者だけ見ていた）→ 単位の所有者がその戦争の側にあることを求め、そうで
   ない単位は軍に閉じる（`_front` と同じ）。
3. 「離反者の再統合」が終わった親へ単位を移した（ValueError）→ 親がもういなければ離反は成り立つ。割譲の受け手が終わった政体
   なら割譲しない（交渉と保持の規則の両方）。
4. 交渉なしでは内戦の離反者が戻らなかった → §13.3 の規則（親が勝つか引き分けなら離反者の単位は親へ）を交渉と独立にした：
   保持の規則では戦況 `s` の符号で勝者を決める。
5. 両軍の強さが 0 の会戦はいつも一方の負けだった → 会戦なし。
6. 敗者の退却先は年の始めの支配者で選んでいた → その年の占領を含めた今の支配者で。
7. 損耗（attrition）は前線ごとに全軍で数えていた → 会戦の損失と同じく軍の割合 `1/k` で数える（強さも割合で比べる）。
8. 疲弊が off のとき `_enemy_share`・`_battle_loss` が溜まり続けた → 毎年捨てる。
9. `p6d_run.py` が内戦をみな「civil war polity」にまとめていた（戦争名のコロンで切っていた）→ 「civil wars of <親>」として
   親ごとに数える。

**情報の収束**（§13.8 の決定）：`information_hazard`、`BorderModelParams.belief_bias`・`belief_noise`・`belief_weight`・
`siege_signal`、表 `war_beliefs`（戦争・年ごとの両側の期待、費用、信号の数、範囲 `(E_b + c_b) − (E_a − c_a)`）。シナリオ
`ModelledInformation`・`ModelledInformationOutcomes`。

**検証**（8 メンバー、`--tag p6d7`、分岐 300 年。`Modelled` = 修正後の (1)–(4)、`"product"`）：

| | Modelled（product） | ModelledInformation | 勝敗だけ史実（product / information） |
|---|---|---|---|
| 戦争の長さ（中央値、年） | 1–4（Shapur 4、572–591 2、602–628 3、アラブ 3） | **すべて 1**（アラブ 2） | 史実の長さ |
| 講和までの信号（会戦・陥落） | – | 中央値 1（アラブ 0） | 5–27 |
| 講和の年の範囲 | – | 0.39–0.49（アラブ 0.06） | – |
| 危機と重なる講和、危機の側の戦況 | 10/56、−0.13 | 1/56、−0.48 | 40/56、−0.07 / 40/56、0.01 |
| 363 年の割譲 | なし | 5/8 で「起きる」が +140 年前後（同じ単位が別の時に動いただけ） | 3/8・364 年（Jaccard 0.15 / 0.17） |
| 591 年・クテシフォン・終わり | なし | なし | なし |
| IoU 600 年（サーサーン / ローマ） | 0.91 / 0.63 | 0.92 / 0.47 | 0.90 / 0.65、0.93 / 0.68 |
| サーサーン朝の人口の差 600 年 | −0.93 M | +0.06 M | −0.72 M |
| 時間（史実 127 s） | 129 s | 125 s | 138 s / 135 s |

P4 の基準（200–300 年）はビット同一。`ModelledP6d` は 142 s。

**読み（情報の収束）**：戦争は最初の会戦の翌年に終わる。原因は費用の大きさ：一年の戦争で各側の疲弊 `X` は 0.15–0.3
（会戦の負けだけで 0.3 ほど）になり、`c_a + c_b` が事前の食い違い `|E_a − E_b|`（`belief_bias` 0.5 で約 0.24、誤差込みで
0.1–0.4）を一年で超える。講和の年の範囲は 0.4–0.5 開いていて、範囲を開いたのは信念の収束ではなく費用（信号は 1）。疲弊を
「賭け金の単位の費用」としてそのまま数えると、どの戦争もほとんど情報なしに終わる。したがって **既定は `"product"` のまま**
（情報の形は検証を通らなかった）。合意の中点で割譲が大きくなる（戦況の中央値 −0.4〜−0.7、3–4 単位）のも、悲観的な側と疲れた
側が多く譲るため。

これは調整では直さない（地域に合わせない）。決めるべきは費用の意味：(a) 沈んだ費用ではなく先の費用（次の一年の疲れの増え
`ΔW`、あるいは戦争の残りの見込み）を数える（Fearon の `c` は戦い抜く費用）；(b) 賭け金の大きさ（前線の価値）と政体の全体の
疲れを同じ単位にする換算（前線の価値 ÷ 政体の価値）；(c) 事前の食い違いの大きさの文献値（楽観の大きさ）。どれも所有者の判断。

**サーサーン朝の人口の差（600 年、(1)–(4) で −1.08 M → 修正後 −0.93 M）の説明**：人口が減ったのではない。全体の人口はモデル
の方が多い（+0.39 M、戦争が短く戦死が 0.58 M 少ない）。差は所有の付け替え：アルメニアが +0.72 M（全メンバー、どのモデルの
モードでも：史実の 387 年の分割と 428 年の併合はフックにないので、ペルサルメニアがアルメニアのまま）、ローマが +0.33 M（軍で
前線を取る）、サーサーン朝の離反者が +0.14 M。軍なしの (1)–(3) では −0.07 M だったのは、サーサーン朝がローマから取って
アルメニアの分を埋めていたため。情報の形（+0.06 M）でも同じ構図で、ローマから取った分（ローマ −0.37 M）が埋めている。

### 13.12 情報の形の費用：先の費用と払った費用（2026-12-14 の所有者の決定、実装と検証）

**決定**：(a) 交渉の範囲に入るのは **先の費用**（Fearon 1995；Slantchev 2003；Powell 2004：沈んだ費用は範囲に入らない）。
**追補**：払った費用は無視せず、譲歩を **難しく** する（Goemans 2000、*War and Punishment*；Iklé 1971、*Every War Must
End*；観衆費用 Fearon 1994；関与の深まり Staw 1976、Taylor & Leventhal）。新しい支配者はそれに縛られない（Goemans 2000；
Croco 2011：628 年のカワード 2 世はすぐ講和を求めた）。

**導き**（`BorderModel._war_costs`、どちらも賭け金の単位）：

- 賭け金は流れ：両側の前線の単位（§13.2 の `_pool`）の年の余剰 `v`。続く講和の価値は `v / r`（`r` = `discount_rate`
  0.06：ユスティニアヌス法典 C. 4.32.26（528 年）の普通の法定利率。サーサーン朝には 要確認）。
- **経路 1（先の費用）**：もう一年戦う見込みの費用 = 次の年の疲れの増え `ΔW`（前の戦争の年の増え、最初は `w_dur`）。`W` = 1
  は側の余剰 `Y` の一年分（§13.6 の定義）なので、余剰の単位で `ΔW Y`。残りの力が少ないほど同じ戦いが高くつく（`fitness`
  で割る：疲弊と危機）。`c = r ΔW Y / (fitness · v)`。積もった `X` は直接は入らず、`fitness` を通して先の費用を上げる
  （と、強さの割引と崩壊）。
- **経路 2（払った費用）**：この戦争で払った費用 `σ = r (W − W_0) Y / v`（`W_0`：戦争の始め、または側の最後の継承の危機）が
  要求を `d = κ (1 − e^{−σ})` 上げる（`κ` = `sunk_commitment` 0.25、飽和、要確認）。側 a は `E_a − c_a + d_a` 以上、側 b は
  `E_b + c_b − d_b` まで。継承の危機（新しい支配者）で `W_0` をその年の `W` に戻す（全部のリセット、要確認）。崩壊
  （`X ≥ x_collapse`、前線を全く持たない）はそのまま優先する。
- 外の政体（地域に余剰がない）は賭け金を自分の資源とする（`Y = v`、要確認）。争う価値がない（`v` = 0）なら講和。

**検証**（8 メンバー、`--tag p6d8`。`ModelledInformation` = 経路 1+2、`ModelledInformationFuture` = 経路 1 だけ）：

| | Modelled（product） | 情報 1+2 | 情報 1 だけ | 勝敗だけ史実（product / 情報 1+2） |
|---|---|---|---|---|
| 戦争の長さ（中央値） | 1–4 年 | **みな 1 年** | みな 1 年 | 史実 |
| 講和の年の範囲 / 払った費用 `d_a + d_b` | – | 0.10–0.28 / 0.05–0.11 | 0.12–0.34 / 0 | – |
| 危機と重なる講和、危機の側の戦況 | 10/56、−0.13 | 2/56、−0.81 | 2/56、+0.05 | 40/56 −0.07 / 39/56 −1.00 |
| 363 年の割譲 | なし | 3/8「起きる」が −24 年など（別の時に同じ単位が動いた） | 4/8、同様 | 3/8・364 年 J 0.15 / 4/8・364 年 J 0.37 |
| 591・クテシフォン・終わり | なし | なし | なし | なし |
| IoU 600（サーサーン / ローマ） | 0.91 / 0.63 | 0.92 / 0.60 | 0.92 / 0.56 | 0.90 / 0.65、**0.09** / 0.69 |
| サーサーン朝の人口の差 600 | −0.93 M | −0.87 M | −0.59 M | −0.72 M / **−5.57 M** |
| 内戦の講和（8 メンバー） | 2069 | 508 | 350 | 3540 / 1085 |
| 時間（史実 123 s） | 130 s | 132 s | 130 s | 139 s / 142 s |

**読み**：

- 戦争はまだ最初の会戦の翌年に終わる。先の費用でも、帝国の全体の余剰が前線の余剰の 10–20 倍あるので、`r ΔW Y / v` は
  最初の年（会戦の損失で `ΔW` ≈ 0.3）に 0.1–0.3 になり、信念の食い違い（約 0.15）を超える。文献の論理どおり、
  小さな辺境を争う大国には戦争が高すぎる。払った費用（経路 2）は講和の年に要求を 0.05–0.1 上げるだけで、範囲を閉じない。
  長い戦争は情報でも費用でも出てこない。残る文献の答えは、賭け金がもっと大きいと見られていること（威信・評判・関与の
  問題：Fearon 1995 の第 3 の説明、Powell 2006）か、支配者の私的な費用（Goemans）。
- **勝敗だけ史実 + 情報の形でサーサーン朝が内から崩れる**（600 年 IoU 0.09）：内戦は史実の勝敗がないので情報の形で
  終わる。内戦の賭け金（離反した数単位）は親の全体に比べて小さく、疲れ切った親（`X` ≈ 0.9–1、`fitness` が小さい）の
  先の費用が巨大になり、合意の中点が離反者に全部を与える。外の戦争と同じ式が、分離に対しては「戦うより手放す」を出す。
  文献は逆を言う（Walter 2006、*Reputation and Civil War*：政府は他の離反を抑えるために小さな分離とも戦う）。内戦の
  賭け金に評判（他の単位の価値）を入れるかは所有者の判断。
- したがって **既定は `"product"` のまま**。情報の形（両経路）は `ModelledInformation`・`ModelledInformationFuture`・
  `ModelledInformationOutcomes` で使える。

### 13.13 賭け金に評判を加える（2026-12-14 の所有者の決定、実装と検証）

**決定**：側ごとの賭け金 `V = v + ρ R`（`v`：両側の前線の年の余剰、§13.12）。`ρ` = `reputation_weight`（1、前線と同じ重さ、
要確認）を内戦にも国家間の戦争にも使う。境界の状態から計算し、政体を名指ししない（`BorderModel._stakes`）。

- **内戦**（Walter 2006、*Reputation and Civil War*；Walter 2009）：親の `R` = 前線の外にある親の単位の余剰を、その単位
  自身の離反しやすさ `1 − e^{−c/λ}`（`c`：首都からの経路の費用、§13.3 の離反の危険率と同じ）で重みづけた和。離反しそうな
  州を多く持つ親ほど強く戦う。離反者の賭け金は自分の政体の全部（`v` + 前線の外の離反者の単位の余剰、評判なし）。
- **国家間の戦争**（Fearon 1995；Powell 2006；Weisiger & Yarhi-Milo 2015）：側の `R` = その側の単位のうち、この前線の外で
  どちらの側でもない政体の単位に接するもの（他の辺境）の余剰の和。辺境の多い大国は安く譲らない。
- 費用と払った費用は側の賭け金で割る：`c_i = r ΔW_i Y_i / (fitness_i V_i)`、`σ_i = r (W_i − W_{0,i}) Y_i / V_i`。
  取り分 `E` は前線の取り分のまま。

**検証**（8 メンバー、`--tag p6d9`。`ModelledInformation` = `ρ` 1、`…NoReputation` = 0、`…Reputation2` = 2）：

| | product | 情報 ρ=0 | 情報 ρ=1 | 情報 ρ=2 | 勝敗だけ史実 + 情報 ρ=1（ρ=0：§13.12） |
|---|---|---|---|---|---|
| ローマ–ペルシアの戦争の長さ（中央値） | 1–4 年 | 1 | 1–1.5 | 1–2 | 史実 |
| アラブの征服 | 3 年 | 1 | **18 年**（会戦なし） | 19 年 | 史実 |
| 危機と重なる講和、危機の側の戦況 | 10/56、−0.13 | 2/56、−0.81 | 11/56、−0.06 | 13/56、+0.09 | 40/56、−0.17 |
| 4 つの出来事 | なし | なし | なし（363 年の「当たり」は別の時の同じ単位） | なし | 363 年 4/8・364 年（J 0.24） |
| IoU 600（サーサーン / ローマ） | 0.91 / 0.63 | 0.92 / 0.60 | 0.93 / 0.58 | 0.91 / 0.54 | **0.79** / 0.67（ρ=0：0.09） |
| サーサーン朝の人口の差 600 | −0.93 M | −0.87 M | −0.65 M | −0.84 M | −1.68 M（ρ=0：−5.57 M） |
| 内戦の講和（8 メンバー） | 2069 | 508 | 1213 | 1599 | 3203（ρ=0：1085） |

時間：この実行は前の中断した実行の働き手と重なって全体が遅かった（史実 305 s）。同じ実行の中の比で、情報 ρ=1 は product の
0.87 倍、勝敗だけ史実 + 情報は 1.04 倍（p6d8 では史実 123 s に対し 132 s・142 s）。予算内。P4 はビット同一。

**読み**：

- 勝敗だけ史実 + 情報の形の **サーサーン朝の崩壊はほぼ消えた**：600 年の IoU はメンバーごとに 0.76、0.92、0.83、0.93、
  0.82、0.47、0.73、0.55（ρ=0 では 0.09 の中央値）。2 メンバーは 340 年代（シャープールの戦争中の危機）に半分ほどが離反
  したまま（離反者 0.90 M の中央値）。親は内戦で前ほど譲らないが、離反の数は product の勝敗だけ史実（3540）と同じほど多い。
- モデルのモードでは、ローマ–ペルシアの戦争はまだ 1–2 年：賭け金が大きくなると費用は下がるが、範囲が開くのは相変わらず
  最初の会戦の後（講和の年の範囲 0.04–0.12、食い違い 0.10–0.16）。評判が効くのは辺境の多い側だけで、相手（ローマの東方
  の単位は他の辺境が少ない）の費用は変わらないため。アラブの征服はラシドゥーンの軍が会戦に至らず（信号 0）、ペルシアの
  評判が範囲を閉じるので、フックの終わり（651–652）まで続く：史実の長さに近いが、情報の収束ではなく「休み」が続いた結果。
- `ρ` の感度：0 → 1 → 2 で戦争の長さは 1 → 1–1.5 → 1–2 年、内戦の講和は 508 → 1213 → 1599（親が離反と長く戦い、危機と
  離反が増える）、危機と重なる講和は 2 → 11 → 13（591 年の型が戻る）。
- 判断：情報の形（ρ=1）は product に比べ、戦争の長さ（ローマ–ペルシア）で良くならず、出来事も増えない。アラブの征服の長さ
  と勝敗だけ史実の崩壊の解消は改善だが、**既定にすることは提案しない**（`"product"` のまま）。

### 13.14 A：会戦を選ぶこと、損失の分け方（2026-12-14 の所有者の決定、実装と検証）

**根本の原因**：毎年決定的な会戦があり、敗者が 3 割を失うので、戦争の一年が重すぎた（§13.11–13.13 の 1 年の戦争）。

**実装**（`BorderModelParams`）：

- **会戦は選ばれたときだけ**：軍は勝つ見込み `π ≥ seek_battle`（0.6、要確認）のときだけ会戦を求める（Vegetius III.9・
  III.26；マウリキオスの *Strategikon* VIII；ファビウスの戦略）。見込みのない側は向かっていかず、両軍はにらみ合う。求められた
  弱い側は、できれば避ける：その単位に要塞があれば閉じこもる（攻囲になる）、なければ自分の側が持つ隣の単位（故郷に近い方）
  へ退く。避けられないのは、退く先がないとき（捕まる）と自分の首都の単位にいるとき（捨てられない）。事象
  `battle_declined`。一つの戦争の接触は年に一度（作戦の季節）。接触のない年は「休み」で、損耗（`campaign_attrition`）と
  攻囲の病だけ。
- **損失の分け方**：敗者の戦死・捕虜 `battle_loss_loser` 0.15、勝者の戦死 `battle_loss_winner` 0.05（Sabin 2000、
  "The Face of Roman Battle"：勝者約 5 %、敗者 10–20 %；Bodart 1916；Clodfelter 2017；要確認）。敗走で散った者
  `battle_dispersal` 0.15 はその年だけ欠け、次の作戦までに戻る（Delbrück；要確認）。散った者は死傷ではない（疲れに入れない）。
- **攻囲の病**：攻囲の一年ごとに攻める軍の `siege_loss` 0.05 を失う（陣営の病；Landers 2003；要確認）。死傷として疲れに入る。

**検証**（8 メンバー、`--tag p6d10`。product と情報 ρ=1、モデルと勝敗だけ史実のモード）：

| | product（前 → A） | 情報 ρ=1（前 → A） | 勝敗だけ史実 product / 情報 |
|---|---|---|---|
| ローマ–ペルシアの戦争の長さ（中央値） | 1–4 → **3.5–5.5 年** | 1–1.5 → **4.5–7 年** | 史実 |
| アラブの征服 | 3 → 3 年 | 18 → 17 年 | 史実 |
| 会戦／戦争の年（中央値） | 約 1 → 0–0.06 | 約 1 → 0–0.12 | 0–0.24 |
| 避けた会戦（戦争ごと） | – | – | 3.5–13 / 2.5–11.5 |
| 危機と重なる講和、危機の側の戦況 | 10/56、−0.02 | 17/56、−0.10 | 38/56、−0.13 / 38/56、−0.69 |
| 363 年の割譲 | なし（「当たり」は 180–240 年後の同じ単位） | なし（同様） | 3/8・364 年 J 0.20 / 4/8・364 年 J 0.32 |
| 591・クテシフォン・終わり | なし | なし | なし |
| IoU 600（サーサーン / ローマ） | 0.89 / 0.65 | 0.91 / 0.47 | 0.88 / 0.67、0.93 / 0.66 |
| サーサーン朝の人口の差 600 | −1.13 M | −0.19 M | −1.07 M / −0.59 M |
| 内戦の講和（8 メンバー） | 1618 | 2085 | 3357 / 3226 |

**時間**：この実行の間、同じ計算機で別の重い処理が走っていて、メンバーの時間は全体に膨らんだ（史実 178 s、product 251 s、
情報 178 s、勝敗だけ史実 380 s・221 s）。一つのメンバーを単独で測ると（`-m data` と並行）、史実 106 s、勝敗だけ史実（product）
114 s（境界のモデル 20 s）、Modelled（product）99 s（境界のモデル 16 s）。予算内（+8 %）。

**読み**：会戦は 10 年に 1 回以下になり、戦争は攻囲とにらみ合いの年が続く形になった。戦争の長さは product で 3.5–5.5 年、
情報の形で 4.5–7 年と、どちらも 2–4 倍に伸びた（史実の長い戦争の 20–27 年にはまだ届かない）。情報の形では会戦が少ないので
信念が収束しにくく、戦争が長くなる（Smith & Stam の予想どおり）。勝敗だけ史実のモードでは避けた会戦が一戦争に 10 前後あり、
弱い側が要塞に籠もる。出来事は動かない（363 年は勝敗だけ史実で 364 年に 3–4/8 のまま）。

### 13.15 B：休戦と再開（2026-12-14 の所有者の決定、実装と検証）

**考え方**：講和は争点を残したままの休戦でありうる（Werner 1999；Fortna 2003・2004 *Peace Time*；Werner & Yuen 2005）。
講和のあと、二国の間には再開の危険率がある。講和から力の釣り合いが変わるほど（強くなった側は条件を改めたい）、講和が争点を
残すほど（決着のつかない結果、釣り合いとずれた条件）高く、時がたつほど、また再開の費用を上げる取り決めがあるほど低い。

**実装**（`BorderModelParams`、`renewal = True`）：

- **休戦**：モデルの始まり（分岐点）以後の、国と国の講和（内戦の講和は除く）は休戦の記録を残す：講和の年、そのときの力の
  釣り合い `π_s`（両側の出せる力：属国と外の力を含み、疲れと危機を掛ける。信念の事前分布と同じ量）、講和の戦況 `s`、争点の
  残り `U = min(1, 1 − |s| + |q − π_s|)`（`q = (1 + s)/2` が条件：決着がつかないほど、条件が釣り合いとずれるほど大きい）。
  二国の組ごとに最新の休戦一つ。
- **再開の危険率**：`h = h_r exp(β_Δ |Δ| + β_U U − τ_s / τ) · fit_rev`。`Δ` は講和からの釣り合いの対数オッズの変化、改めたい
  側 `rev` はそれが有利になった側（変化がなければ条件で損をした側）、`fit_rev` はその側の出せる割合（疲れと危機は再開の費用を
  上げる）、`τ_s` は講和からの年数。`h_r` 0.03/年、`β_Δ` 1、`β_U` 1、`τ` 10 年（要確認）。決着のつかない講和（`U ≈ 1`）では
  20 年のうちに約半分が破れる：1946–98 年の停戦の約半分が破れた（Fortna 2004）に合わせた目安。Fortna の「取り決めの強さ」
  （非武装地帯、監視）にあたるものはモデルにない（`fit_rev` の費用だけ）。
- **再開された戦争**はモデルの戦争（出典 `MODEL`、事象 `war`、原因：危険率、釣り合いの変化、争点の残り、講和からの年数、
  引き（キー付きの流れ `("renewal", 元の戦争, a, b, 年)`）；講和の事象が原因）。同じ二国、同じ側の順、元の戦争の強さと幅、
  その年から `renewal_max_years`（30 年、要確認）を上限に。講和はほかの戦争と同じ危険率（product／情報）で来る。勝敗だけ史実の
  モードでも再開された戦争には史実の勝敗がない（モデルの講和）。戦争の系（`WarSystem`）は状態 `model_wars` から再開された
  戦争の圧力を受ける（人口の死と流出、交易の閉鎖、`at_war`）：フックと同じ扱い。内戦と同じく、フックの `war` 事象は戦争の系、
  再開の `war` 事象は境界のモデル。
- **フックとの関係**：シナリオの戦争フックはそのままで、二国の最初の戦争（とそれぞれの戦争の始まり）を与える。休戦中に
  フックが始まれば休戦は終わる（フックの戦争）。再開された戦争の最中に同じ二国のフックが始まれば、フックがそれを引き継ぐ：
  再開された戦争は講和なしに終わり（`wars_ended`）、その占領・軍・信念はフックの戦争に移る（事象 `war_merged`）。
  フックの講和はまた休戦を残す。
- 減らした版（`ModelledP6d`・`ModelledExhaustion`・`ModelledBargaining`・`ModelledCohesion`）とテストの P6d の補助は
  `renewal=False`。

**検証**（8 メンバー、分岐 300、`--tag p6d11`；A は §13.14 の `p6d10`、同じ種。最初の再開までは同じ引き）：

| | product（A → B） | 情報 ρ=1（A → B） | 勝敗だけ史実 product / 情報（A → B） |
|---|---|---|---|
| ローマ–ペルシアの戦争の年 300–630（史実のフック 107） | 24.5 → **36** | 35 → **38.5** | 107 → 111 / 107 → 110.5 |
| ローマ–ペルシアの戦争の数 300–630（フック 6） | 6 → **10.5** | 6 → **9** | 6 → 8 / 6 → 7.5 |
| 再開（メンバーごと；うちローマ–ペルシア） | 6（5） | 5（4） | 4.5（3） / 2.5（2） |
| 再開までの休戦 | 7.5 [1–38] 年 | 9 [1–41] 年 | 7 [1–34] / 10 [2–36] 年 |
| 再開された戦争の長さ（ローマ–ペルシア） | 3 [1–7] 年 | 2 [1–6] 年 | 1 [1–5] / 1 [1–6] 年 |
| フックに引き継がれた再開 | 0 [0–1] | 0 [0–1] | 0 [0–1] |
| 337–363 に二つ以上の戦争（休戦をはさむ） | **2/8**（337–420 では 4/8） | 1/8（337–420 では 3/8） | 0/8（フックが 337–364）；337–420 では 4/8 / 3/8 |
| フックの戦争の長さ（シャープール、アナスタシウス、イベリア、ラジカ、572、602） | 5, 5, 1.5, 3, 2.5, 3.5（A 5, 5, 3.5, 4, 5.5, 3.5） | 7, 5, 4.5, 5, 5.5, 4（A 7, 5, 4.5, 5, 6, 7） | 史実 |
| アラブの征服 | 3 年（のち再開 12 回／8） | 17.5 年（再開 5／8） | 史実（再開 11 / 5） |
| 会戦／戦争の年 | 0–0.1 | 0–0.5 | 0–0.24 |
| 危機と重なる講和、危機の側の戦況 | 9/56、−0.01 | 15/56、+0.06 | 39/56、−0.13 / 38/56、−0.67 |
| 363 年の割譲 | なし（3/8 の「当たり」は 147–237 年後） | 4/8 が −24〜+198 年（多くは見かけ） | 4/8・364 年 J 0.20 / 5/8・364 年 J 0.32（A 3/8・4/8） |
| 591・クテシフォン・終わり | なし | なし | なし |
| IoU 600（サーサーン / ローマ） | 0.89 / 0.58（A 0.89 / 0.65） | 0.90 / 0.28（A 0.91 / 0.47） | 0.87 / 0.62、0.93 / 0.66（A 0.88 / 0.67、0.93 / 0.66） |
| サーサーン朝の人口の差 600 | −0.67 M（A −1.13） | −0.93 M（A −0.19） | −1.49 M / −0.60 M（A −1.07 / −0.59） |
| 内戦の講和（8 メンバーの合計） | 1695 → 1893 | 2156 → 2274 | 3443 → 3583 / 3297 → 3458 |

**時間**：一つのメンバーを単独で（同じ計算機の負荷は高め）：史実 96 s、Modelled（product、B）104 s（+8 %）。アンサンブルの中でも
同じ並列度で史実 151–157 s に対し Modelled 164–174 s（+7–10 %）。予算内。

**読み**：

- 休戦はたいてい破れる（ローマ–ペルシアで 8 メンバー平均 4–5 回）。講和から数年（中央値 7–10 年）で、力の戻った側（多くは
  疲れの取れた側）が再開する。戦争の年は product で 24.5 → 36、情報で 35 → 38.5 と増えたが、史実の 107 年にはまだ遠い：再開
  された戦争も 1–3 年で講和になる（講和の危険率は §13.14 のまま）。
- 337–363 型の「戦いと休戦の繰り返し」は一部のメンバーで現れる（product で 337–363 に 2/8、337–420 に 4/8：例えば 337–342、
  346–352、362–365）。多くのメンバーでは再開がフックの期間のあと（363–385）に来る。
- フックとの合流はまれ（中央値 0）：再開された戦争は短く、次のフックまでに終わっている。
- 出来事は動かない。勝敗だけ史実のモードでは 363 年の割譲が 1 メンバーずつ増えた（再開で戦争の状態が変わるため；誤差の範囲）。
- 情報の形では、再開と講和の割譲が積み重なり、ローマが大きく取るメンバーがある（600 年のローマの面積 [24–791] 千 km²、
  IoU 0.47 → 0.28）。サーサーン朝の人口の差は product で縮み（−1.13 → −0.67 M）、情報で広がった（−0.19 → −0.93 M）。
- 内戦の講和は 4–12 % 増えた（再開の戦争の疲れと危機が重なる）。既知の離反の繰り返しはそのまま。

**全球への持ち越し**（P6 のあとの全球の移行で変わらないもの／変えるもの）：

- 休戦の記録は戦った二国の組だけ（講和ごとに一つ、組ごとに最新のみ）：国の数の二乗にはならない。毎年の再開の判定は
  休戦の数 × `_members`（属国を探すのに状態の全国を見る）で、国が数千になれば属国の索引が要る。
- 二国の**最初の**戦争はシナリオのフックが与える：全球ではフックがないので、隣り合う二国の戦争の始まり（onset）のモデルが
  別に要る。再開は繰り返しだけを扱う。
- 戦争の一覧（`_wars()`：フック、内戦、再開）と `model_wars` の状態は終わった戦争も持ち続け、毎年すべてを走査する
  （`_treaties`、`_active_wars`、戦争の系、交易の閉鎖）。長い全球の実行では終わった戦争を落とす（あるいは活動中の索引）。
- 戦争の圧力は戦争ごとに二国の前線からの距離を計算し、境界の状態ごとにキャッシュする：再開の数だけ増える（フックと同じ）。
- 力の釣り合いは研究域の外の力（`external_strength`、ローマとアラブ）を使う：全球ではそれぞれの国が全部入るので、この
  プロパティは要らなくなる（再開の仕組みそのものは変わらない）。
- 内戦の講和は休戦を残さない（離反の繰り返しを増やさないため）：独立を勝ち取った反乱国を親が取り戻しに行く再開はない。
  全球で分裂した国の再統合を扱うには P6e で考える。
- 戦争の名前（`"<元の戦争> renewal <年>"`）は組と年で一意。キー付きの引き `("renewal", 元の戦争, a, b, 年)` も同じ。

### 13.16 戦争の始まり（onset）の実装と一つずつ外す比較（2026-12-14 の所有者の決定、実装と検証）

**決定**（`docs/war-onset-survey.md` §8 の推奨をすべて採用）：減らした形の危険率（§6.2；交渉の形は後の選択肢で実装しない）、
再開と競合するリスクとして足す（休戦の記録のある組では `Δ` 項を切り、`R` と `C` は残す）、始める側は方向つきの危険率の比で
引く、`α_L = 1`、`h_0 = 0.01`/年で固定（あとで全球の目標で一度だけ合わせる。地域では合わせない）、草原は境の項 `β_N` だけ
（襲撃なし）、食料は方向つきでは始める側の不足 `F_i`、対称の `h_ij` では `max(F_i, F_j)`。

**実装**（`BorderModelParams`、`onset = False` が既定。既存のモードはビット同一：P4 の基準 ALL SAME、p6d11 の `Modelled`・
`ModelledInformation` の種 0 は境界・政体・戦争の表と事象の全体が同じ）：

- 毎年、再開の判定のあとで、境を接する国の組（支配者で見る。属国はその宗主の組に入る；「無主」は除く）ごとに
  `h_ij = h_0 (L/L_0)^{α_L} e^{−β_P|2π−1|} e^{β_Δ|Δ|} e^{β_R R + β_C max(C_i,C_j)} e^{β_O(w_i+w_j)} e^{β_F max(F_i,F_j) + β_N N} max(fit_i, fit_j)`。
  引きはキー付きの流れ `("onset", a, b, 年)`（`a < b` は ID の順）、確率 `1 − e^{−h dt}`。始まれば同じ流れの二つ目の引きで、
  方向つきの危険率 `h_{a→b}`（`Δ` は `a` に有利な向きだけ、`C_a`、相手の `w_b`、`F_a`、`fit_a`）の比で始める側を決める。
- 係数はすべて上書きできるパラメータ（`onset_hazard` 0.01、`onset_length` 1000 km、`onset_length_exponent` 1、
  `onset_parity` 0.6、`onset_shift` 1・`onset_shift_years` 20、`onset_rivalry`（修正後 2.93）・`_years` 50、`onset_length_cap` 3（修正で追加）、`onset_claims` 1・
  `_years` 100、`onset_weakness` ln 2、`onset_food` ln 1.14・`onset_food_scale` 0.05・`onset_food_years` 3、
  `onset_steppe` ln 2・`onset_steppe_rain` 350 mm・`onset_steppe_irrigated` 0.01、`onset_max_years` 30）。項の切り替えは
  `onset_terms`（`ONSET_TERMS` = length、parity、shift、rivalry、claims、weakness、food、steppe、fitness；外した項は因子 1、
  length は `L/L_0 = 1`）。
- **境の長さ** `L`：隣り合う単位の共有の辺の長さ（単位の層ごとにキャッシュ）を支配者の組で足す。研究域の外の「入口」の国
  （`gateways`：国と入る年）は単位を持たない間、入口の単位（`entries`）の辺のうち、その持ち主の他の単位と接しない分で組になる。
- **記憶**：`π̄` は組ごとの対数オッズの指数移動平均（`τ_Δ`、組が接している年だけ更新）。`R` は組の講和（と
  `onset_history`：分岐の前の戦争）ごとに `e^{−(t−t_end)/τ_R}` を足して上限 `R_max`（修正前。修正後は戦争の年の割合、下の「修正」）。`C_i` は `i` が講和で `j` に割譲し、いまも
  `j` が持つ単位の価値（§13.2 の `value_weights`、`i` に対して）を `i` の前線の価値で割り、`τ_C` で減衰、上限 1。
- **`w`**：`1 − fit` と、ほかの戦争 `k` 個の `1 − 1/(k+1)` の和（上限 1）。`fit` は疲れと危機の出せる割合（§13.1、§13.3）。
- **`F`（食料）**：`demography` の飢饉の不足 `d = max(0, 1 − φ/φ_f)` は状態として出ていない。しかし `φ`（`food_ratio`）は
  生産の系の状態なので、境界のモデルが（`onset` のときだけ任意の入力として）同じ式で国ごとの人口加重の `d` を計算し、
  3 年で平均して `σ_F` で割る。`demography` は変えていない（P4 のビット同一のため）。`σ_F` = 0.05 は置き方（要確認：全球の
  実行で分布が出たら標準偏差に置き換える）。
- **`N`（草原）**：`|p_i − p_j|`、`p` は国の人口のうち牧畜のノード（降水量 `precipitation` < 350 mm かつ灌漑率 < 0.01）の割合。
  降水量はスタディエリアの層（CHELSA-TraCE21k `bio12`、キャッシュにある）から開始時に一度。**層がなければ `N = 0`**
  （`war_onset` の `steppe_data = False` で明示）。サーサーン朝の実行では層があり、`N` は実際に計算されている（ローマ–
  サーサーン朝で 0.2–0.3）。
- **onset の戦争**はモデルの戦争（出典 `MODEL`、事象 `war`（境界のモデル）、原因に各項と引き；休戦中なら講和の事象が原因）。
  強さ 1、既定の幅、`onset_max_years` で上限。再開と同じく `model_wars` の状態に出て、戦争の系の圧力・交易の閉鎖・
  疲れ・講和・野戦軍・休戦をすべて通る。名前は `"<始める側>-<相手> war of <年>"`。
- **表** `war_onset`（`t, a, b`）：毎年の各組の `hazard`、`hazard_ab`、`hazard_ba`、`renewal_hazard`（同じ年の再開の危険率）、
  `length_km`、`balance`、`shift`、`truce`、`rivalry`、`claims_a/b`、`weakness_a/b`、`food_a/b`、`steppe`、`steppe_data`、
  `fitness_a/b`、`draw`、`started`、`initiator`。
- **シナリオ**（`scenarios/sasanian_borders.py`）：`ModelledOnset`（分岐 300；ローマ–ペルシアのフックを外し、戦争の系の
  フックもアラブの征服だけ。ローマは分岐の年から入口（分岐の年にローマが持つ単位が入口）、ラーシドゥーンは 633 年から。
  アラブの征服はフックのまま：外の過程で、onset の検証の対象外）。`onset_history` は分岐の前のローマ–ペルシアの 5 つの戦争
  （230–232、241–244、252–260、282–283、296–298；Dodgeon & Lieu 1991、数え方は要確認）で、`R` だけに入る。
  一つずつ外す比較は `ModelledOnsetNo{Length,Parity,Shift,Rivalry,Claims,Weakness,Food,Steppe,Fitness}`。
- スクリプト `scripts/p6d_onset.py`（`--tag p6d_onset`、8 メンバー、同じ種）。

**検証**（8 メンバー、200–700、分岐 300；中央値 [5–95 %]；平和の長さはメンバーをまとめた中央値 [四分位]；史実は調査の §7.2）：

| | R–P の戦争 300–630（史実 ~9） | R–P の戦争の年（~110–130） | R–P の平和の長さ（~15 年） | 政体・世紀あたりの onset | サーサーン朝の onset/世紀 | 相手の危機の年の onset（偶然） | サーサーン IoU 400 / 500 / 600 |
|---|---|---|---|---|---|---|---|
| ModelledOnset | **38.5** [25–70] | 70 [46–108] | **2** [0–5] | 5.5 [3.5–6.6] | 21.6 | 0.27（0.12） | 0.89 / 0.34 / **0.04** |
| No Length | 34 | 72 | 4 [1–9] | 6.8 | 19.4 | 0.30（0.14） | 0.89 / 0.71 / 0.50 |
| No Parity | 51 | 74 | 1 [0–4] | 10.2 | 26.4 | 0.30（0.17） | 0.68 / 0.02 / 0.01 |
| No Shift | 51 | 83 | 2 [0–5] | 4.7 | 17.0 | 0.27（0.13） | 0.90 / 0.32 / 0.04 |
| No Rivalry | **8.5** [2–21] | **28** [5–61] | **8** [4–20] | **1.3** | 4.4 | 0.21（0.10） | **0.97 / 0.78 / 0.88** |
| No Claims | 38.5 | 70 | 3 [1–7] | 4.6 | 16.0 | 0.28（0.13） | 0.94 / 0.75 / 0.03 |
| No Weakness | 22 | 52 | 4 [2–9] | 2.7 | 10.0 | 0.21（0.10） | 0.95 / 0.74 / 0.48 |
| No Food | 38.5 | 70 | 2 [0–5] | 5.6 | 20.8 | 0.27（0.12） | 0.89 / 0.33 / 0.04 |
| No Steppe | 39 | 68 | 2 [0–4] | 3.4 | 14.6 | 0.31（0.11） | 0.93 / 0.59 / 0.04 |
| No Fitness | 79 | 90 | 0 [0–1] | 33.0 | 64.6 | 0.24（0.19） | 0.73 / 0.07 / 0.19 |

各指標を最も動かす項：R–P の戦争の数と政体あたりの onset は fitness（外すと +40.5、+27.5）、戦争の年・平和の長さ・IoU 500/600
は rivalry（外すと −42 年、+6 年、+0.44/+0.84）、危機の年の onset の割合は weakness（−0.06）、IoU 400 は parity（−0.21）。
サーサーン朝は 400・500・600 年にすべてのメンバー・すべての版で単位を持つ（「生存」は効かない指標：IoU が 0.01 でも 1 単位は残る）。

**時間**：単独のメンバー（200–700）116 s（B の Modelled 104 s、+11 %）。8 並列で 255–294 s／メンバー、10 の版で 97 分。

**読み**：

- **戦争が多すぎ、短すぎる**：ローマ–ペルシアで 38.5 回（史実 ~9）、戦争の年は 70（史実の 110–130 より少ない）、平和は
  中央値 2 年。戦争は 1 年で講和になり（§13.14–13.15 と同じ講和の危険率）、講和のたびに `R` が 1 増える：組の `R` は
  すぐ上限 3 に張り付き（×8.2）、分岐の時点で前の 5 戦争から既に 2.76（×6.9）。短い戦争と `R` の正の帰還が主因で、
  `R` を外すと戦争の数は 8.5（史実の範囲）、平和は 8 年、IoU 600 は 0.88 に戻る。`R` の定義（戦争の数を数える）は
  史実の長い戦争を前提にした置き方で、1 年の戦争と講和を繰り返すモデルでは「戦争の数」が膨らむ（要確認：戦争の年で
  数える、または講和から次までの間隔が短い戦争を一つに数える）。合わせ込みはしていない。
- **境の長さが分断で膨らむ**：講和の割譲は散らばった単位なので、ローマ–サーサーン朝の境は 300 年の 880 km から 20 年で
  6,000–10,000 km になる（入り組んだ境）。`L` を外すと IoU 500/600 が上がる（0.34→0.71、0.04→0.50）一方、小さな反乱国の組が
  1000 km の境として扱われて onset が増える。
- **疲れた側の相手が攻める**：`weakness`（相手の弱み）と `fitness`（自分の出せる割合）は逆向きに効く。`fitness` を外すと
  疲れても攻めるので戦争は倍（79）、`weakness` を外すと半分（22）。相手の危機の年の onset は偶然の 2 倍強（0.27 対 0.12）で、
  調査の §7.2 の「偶然より多い」は満たす。
- 食料の項はほぼ効かない（不足は小さく、`F` は多くて 0.2 σ_F）。草原の項はサーサーン朝の onset を 21.6 → 14.6 に下げる程度。
- 力の変化 `Δ`：外すと戦争が増える（38.5 → 51、IoU は変わらない）。項を足すほど危険率は上がるはずなので直感と逆向き。onset の戦争の多くは休戦中の組（`Δ` は切られる）で起き、引きの経路が変わった差（8 メンバーの幅 25–70 の中）と見るが、原因は確かめていない（要確認）。
- 平和の長さと戦争の数は史実から遠いが、政体・世紀あたりの onset（5.5）は全球の目標の 3–8 に入る。サーサーン朝の地域は
  検証であり、`h_0` もほかの係数も変えていない。

**修正（2026-12-15 の所有者の決定）：`R` を戦争の年の割合に、境の長さの因子に上限**（上の表と読みは修正前の `p6d_onset`）：

- **`R` = 減衰つきの戦争の年の割合**：`R(t) = ∫ at_war(s) e^{−(t−s)/τ_R} ds / ∫ e^{−(t−s)/τ_R} ds`（分母は過去の全体、
  記録の前は平和として数える）、`τ_R` = 50 年、`R ∈ [0, 1]`。毎年 `R ← R e^{−dt/τ_R} + (1 − e^{−dt/τ_R})·[組が戦争中]`（属国は
  宗主の組；その年の状態でその年を数える）。分岐の前の戦争（`onset_history`）は年として入る：
  `Σ (e^{−(t_0−end)/τ_R} − e^{−(t_0−start)/τ_R})`（ローマ–ペルシアの 5 戦争で 300 年に `R` ≈ 0.20）。`R_max` は不要になり
  削除（`R ≤ 1` が定義から）。
- **`β_R` の導き**：調査（§6.2）の意図は「史実の強さの競合で約 ×3」（戦争の数で `R` ≈ 1.5 に `β_R` 0.7：e^{1.05} ≈ 2.9）。
  史実の強さの競合＝ローマ–ペルシアの戦争の年の割合 35–40 %（230–628 年、調査の §7.2）。中央 0.375 で `β_R = ln 3 / 0.375`
  ≈ **2.93**（0.35 なら 3.14、0.40 なら 2.75）。モデルのこの地域の結果には合わせていない。上限は `R = 1`（いつも戦争）で
  e^{2.93} ≈ ×19（戦争中の組は引かないので、長い戦争の直後の上限）。
- **境の長さの因子の上限**：`min(L/L_0, L_cap)^{α_L}`、`L_cap` = 3（`onset_length_cap`）。**一時しのぎ**：根本は講和の割譲が
  散らばった単位で、二国の境が 6,000–10,000 km に入り組むこと。割譲の連続性（つながった単位を割譲する）は未解決の課題として
  残す（ここでは直さない）。
- 既存のモードはビット同一のまま（P4：データの表とスナップショットはすべて同じ、`run.json` の指紋だけが G1 のマージで
  変わった `scenarios/sasanian.py` のため異なる；p6d11 の `Modelled`・`ModelledInformation` 種 0 は表と事象が同じ）。

**検証（修正後、`--tag p6d_onset2`、8 メンバー、同じ種；括弧は修正前からの差）**：

| | R–P の戦争 300–630（~9） | 戦争の年（~110–130） | 平和（~15 年） | 政体・世紀あたりの onset | サーサーン朝の onset/世紀 | 相手の危機の年（偶然） | サーサーン IoU 400 / 500 / 600 |
|---|---|---|---|---|---|---|---|
| ModelledOnset | **17**（−21.5）[4.5–29] | 40（−30） | 7（+5）[3–13] | 1.9（−3.6） | 7.2（−14.4） | 0.24（0.10） | 0.97 / 0.77 / **0.86**（+0.82） |
| No Length | 11.5（−22.5） | 34（−38） | 9（+5） | 2.4（−4.4） | 6.0 | 0.24（0.10） | 0.97 / 0.79 / 0.90 |
| No Parity | 19（−32） | 48（−26） | 6（+5） | 3.1（−7.2） | 10.0 | 0.20（0.11） | 0.97 / 0.80 / 0.62 |
| No Shift | 15（−36） | 41（−42） | 8（+6） | 1.4（−3.3） | 5.1 | 0.16（0.10） | 0.97 / 0.76 / 0.85 |
| No Rivalry | 8.5（±0） | 28（±0） | 9.5（+1.5） | 1.3（±0） | 4.4 | 0.21（0.10） | 0.97 / 0.78 / 0.88 |
| No Claims | 16（−22.5） | 40（−30） | 7（+4） | 1.5（−3.1） | 5.5 | 0.20（0.10） | 0.97 / 0.77 / 0.86 |
| No Weakness | 12（−10） | 39（−13） | 9（+5） | 1.1（−1.6） | 3.4 | 0.12（0.10） | 0.97 / 0.77 / 0.87 |
| No Food | 17（−21.5） | 40（−30） | 7（+5） | 1.9（−3.7） | 7.1 | 0.24（0.10） | 0.97 / 0.77 / 0.86 |
| No Steppe | 16.5（−22.5） | 39（−29） | 7（+5） | 1.6（−1.8） | 5.9 | 0.20（0.10） | 0.97 / 0.77 / 0.85 |
| No Fitness | 22.5（−56.5） | 58（−32） | 4（+4） | 3.5（−29.5） | 12.4 | 0.17（0.11） | 0.96 / 0.77 / 0.83 |

各指標を最も動かす項（修正後）：戦争の数は rivalry（外すと −8.5）、戦争の年・平和・政体あたりの onset は fitness（+18 年、
−3 年、+1.6）、危機の年の onset は weakness（0.24 → 0.12：偶然 0.10 まで下がる。「相手の危機に攻める」は weakness の項が
担っている）、IoU 600 は parity（−0.24）。No Rivalry は修正の影響を受けない（`R` を使わない；境の上限の差だけ）。

**修正後の読み**：

- ローマ–ペルシアの戦争は 38.5 → 17（史実 ~9、目安の範囲 5–15 の少し上）、平和は 2 → 7 年（史実 ~15）。戦争の年は
  70 → 40 で、史実の 110–130 より少ない：戦争は依然として短い（講和の危険率、§13.14–13.15）。サーサーン朝の IoU 600 は
  0.04 → 0.86（No Rivalry の 0.88 と同じ水準）：暴走が止まった。
- 政体・世紀あたりの onset は 5.5 → 1.9 で、全球の目標 3–8 を下回る。`h_0` は 0.01 のまま（全球の目標で一度だけ合わせる）。
- 食料の項は効かない（F が小さい）。草原の項はサーサーン朝の onset を 7.2 → 5.9 にする程度。
- **Shift の異常の検証**（各メンバーを対にして比べた）：修正前は No Shift で 51 対 38.5。対で見ると 5 メンバーで増え 3 メンバー
  で減り（−10〜+23）、ローマ–ペルシアの組の `|Δ|` は中央値 0.00–0.04（因子 1.00–1.04）、行の 63–100 % が休戦中（`Δ` は切）。
  3 メンバーでは組の `Δ` が常に 0 なのに結果が分かれる：ほかの組（反乱国など）のわずかな差で引きの経路が分かれ、`R` の
  正の帰還（戦争ごとに +1）が差を増幅した、と確かめた。修正後は対で 5 メンバーが同数、3 メンバーで No Shift が少ない
  （−1、−4、−4）：向きは期待どおりで効きは小さい（17 対 15）。

**全球への持ち越し**：

- 組の記憶（`π̄`、`R`、`C` の割譲の記録）は消さない。調査の §6.4 の「長く接していない組を落とす」は未実装。
- 境の長さは単位の層ごとに一度（辺の交わり）。毎年の組の列挙は単位の数に比例。国が数千でも組は隣接の数だけ。
- `C` は前線の価値を計算する（`_values`：経路の費用を含む）：組が多いと重い。キャッシュか、割譲の記録のある組だけ。
- 入口の国（`gateways`）は全球では要らない（すべての国が中に入る）。
- 食料の `σ_F` と牧畜の閾値は全球の分布で置き直す。降水量の層がないとき `N = 0`（表で分かる）。
- 講和の危険率（戦争が 1–3 年）は全球の頻度の目標（`h_0` の合わせ）より先に決まるべき問題。割譲の連続性（境の長さの上限は一時しのぎ）も。

### 13.17 onset の戦争が短い理由：投射と戦争ごとの疲弊（2026-12-15 の所有者の決定、診断・実装・検証）

**問い**：661b4ca（§13.16 の修正後）でローマ–ペルシアの戦争は 1–3 年で終わり、戦争の年は 40（史実 110–130）。所有者の仮説は
「能力の投入量がおかしい」。枠組み（所有者）：古代・中世の戦争が長いのは、戦闘能力を続けて、また全力で投射できなかった
から。数年で終わる短期決戦が普通になったのは常備軍と財政が整った近代から。縛るのは投射の能力（兵站、距離、季節、ほかの
前線）で、常備軍か徴集兵かだけではない（ローマは常備軍で長い戦争をした）。

**診断**（`p6d_onset2` の 8 メンバー、300–630 のローマ–ペルシアの戦争 136；比較は p6d11 の `Modelled` のフック 79）：

| | onset（661b4ca） | フック（p6d11 Modelled） |
|---|---|---|
| 戦争の長さ 中央値 [四分位] | 2 [1–3] 年、59 % が 2 年以内 | 4 [1.5–5] 年、34 % |
| 講和の型 | 早い講和 110、崩壊 26 | 早い講和 68、フックの終わり 7、崩壊 4 |
| 講和のときの X（ローマ / サーサーン）、\|戦況\| | 0.57 / 0.63、0.10 | 0.62 / 0.55、0.11 |
| **戦争の直前の X**（ローマ / サーサーン） | **0.31 / 0.44** | 0.24 / 0.33 |
| 戦争の年あたりの重みの増え `dW`（サーサーン） | 0.125 = 戦争の年 0.05 + 死傷 0.050 + 占領 0.015 + 財政 0.011 | 0.124 |
| 死傷 / 兵（年、サーサーン・ローマ） | 4.4 %・4.5 %（ローマは外の兵を含む） | 4.2 %・6.2 % |
| 戦争の年の割合（どの戦争でも）、平均 X | サーサーン 0.27・0.35、ローマ 0.18・0.28 | 0.16・0.21、0.11・0.19 |

野戦軍（`ModelledOnset` の 4 メンバーを `army_table` で）：戦争の年あたり占領 1.2、会戦 0.27、会戦の回避 0.37。軍は毎年、出せる
兵の全部（一つの戦争なら 1/k = 1）で、状態 1.0 のまま出る。**軍の年の 51 % は前の年の終わりの敵地から始まる**（冬を敵地で
越し、次の季節をそこから続ける）。攻囲は軍の年の 9 %。

**読み**：

- 投入量の仮説は**半分正しい**。モデルは毎年、全軍を休みなく投射する（全力、冬営なし）。しかし死傷は年 4–5 % で、X の増えの
  4 割にすぎない。
- 戦争を短くしているのは**戦争の前からの疲弊**。講和のときの X の 55–75 % は戦争の前にあった（0.31/0.44 に対して
  0.57/0.63）。講和の危険率 `h = u_a u_b ≈ X_a X_b` は初年から 0.15–0.25/年。この X は国の疲弊で、ほかの戦争（反乱国、
  アルメニア、ほかの前線）から来て 10 年で減衰する。onset の `weakness`・`fitness` の項は疲れた相手への開戦を選ぶ。
- 戦況はほとんど効かない（講和のとき \|s\| ≈ 0.1）。講和の意思は X が決める。情報の収束は既定の product の形では働かない。

**実装**（すべて既定は切。既存のモードはビット同一：P4 は ALL SAME、p6d11 の `Modelled`・`ModelledInformation` 種 0 も同じ）：

1. **`field_share`（`c`、投射の割合）**：国が一つの敵に一つの季節で出せる兵の割合。前線の軍は兵の `min(c, 1/k)`（ほかの前線と
   守備隊が残りを持つ）。損失（消耗、会戦、攻囲）はその軍の割合。争いは両側の出した力の比で、単位の守りも守る側の `c` を
   掛けるので、`c` が等しければ変わるのは戦争の年の費用だけ。国のプロパティ `field_share` で上書きできる（時代や国の能力。
   全球では時代ごとの既定に）。前近代の既定 **0.2**（`PRE_MODERN_FIELD_SHARE`）：ユスティニアヌスの軍は約 150,000
   （Agathias, *Histories* 5.13.7–8）、ペルシアに向けた野戦軍は 20,000–30,000（Procopius, *Wars* 1.13.23 ダラ 530 年
   25,000；1.18 カリニクム 531 年 20,000）で 0.13–0.2。残りはほかの前線と守備隊（Lee 1993 *Information and Frontiers*；
   Haldon 1999 *Warfare, State and Society in the Byzantine World*；要確認：サーサーン朝の全体の数）。
2. **`winter_quarters`（季節の遠征）**：自分の土地の外で遠征を終えた軍は、自分の持つ最も近い単位で冬を越し、次の年はそこから
   出る。占領した単位は守備隊が持ち続ける。前近代の軍は季節のあいだ野にとどまらなかった（Lee 1993；Greatrex & Lieu
   2002：ペルシア軍は秋に退くのが常。Engels 1978 の補給）。
3. **`war_weariness`（戦争ごとの疲弊）**：講和の意思（講和の危険率の `X`）は**この戦争の**疲弊だけで数える。その年数、
   その死傷（消耗と会戦・攻囲の損失）、その敵が占領した民、余分の支出の等分（Mueller 1973；
   Goemans 2000：目の前の戦争の費用）。すべての戦争からの国の疲弊（平時に減衰）は、出せる力（fitness）、崩壊、結束の
   ままに残す。ほかの戦争からの持ち越しが講和の意思に入る根拠は弱い（Levy & Morgan 1986 は大国の戦争の疲れの持ち越しに
   支持を見いださなかった；要確認）。
4. `ModelledOnset`（と一つずつ外す版）は `ONSET_PARAMS` で三つとも入：`field_share` 0.2、`winter_quarters`、`war_weariness`。

季節の確率（年によって遠征しない）は入れなかった。ローマ–ペルシアの戦争ではほとんどの年に遠征があった（Greatrex & Lieu
2002 の年表：502–506、527–531、540–544 の毎年、572–591 もほぼ毎年）。低い強度は「遠征しない年」ではなく「小さな軍が季節だけ
出る」ことにある。75 日の行軍（`march_range`）が季節にあたる。

**検証**（8 メンバー、同じ種；中央値 [5–95 %]；段階ごと）：

| ModelledOnset | 長さ（R–P、中央値 [四分位]） | 崩壊の講和 | R–P の戦争（~9） | 戦争の年（~110–130） | 平和（~15） | onset/政体/世紀 | 危機の年（偶然） | IoU 500 / 600 |
|---|---|---|---|---|---|---|---|---|
| 661b4ca（`p6d_onset2`） | 2 [1–3] | 26/136 | 17 | 40 | 7 | 1.9 | 0.24（0.10） | 0.77 / 0.86 |
| + 投射（1+2、`p6d_onset3`） | 2 [1–4] | 14/115 | 14.5 | 45 | 6 | 1.6 | 0.23（0.11） | 0.76 / 0.79 |
| + 戦争ごとの疲弊（1+2+3、`p6d_onset4`） | **3 [1–6]** | **60/100** | 13 | **55** | 6.5 | 1.45 | 0.29（0.11） | 0.51 / **0.29** |

投射だけで死傷による疲弊は 4 分の 1（サーサーン 0.050 → 0.014/年）、`dW` は 0.125 → 0.089。しかし戦争の直前の X は
0.44 のまま（戦争の年の割合が 0.27 → 0.31 に上がり、onset が疲れた相手を選ぶ）。長さはほとんど変わらなかった。

戦争ごとの疲弊を入れると、講和の意思は戦争の中だけで上がる（講和のときの戦争の X、ローマ / サーサーン 0.45 / 0.38）。
戦争は長くなり、戦争の年は 55。しかし講和の 6 割が**崩壊**になる：サーサーン朝の国の X が戦争の初年で 0.75（戦争の年の
割合 0.38）で、0.9 に達して全部を割譲する。IoU 600 は 0.86 → 0.29 に下がる。

一つずつ外す比較（`p6d_onset4`）：

| | R–P の戦争 | 戦争の年 | 平和 | onset/政体/世紀 | サーサーン onset/世紀 | 危機の年 | IoU 500 / 600 |
|---|---|---|---|---|---|---|---|
| 全体 | 13 | 55 | 6.5 | 1.45 | 8.2 | 0.29 | 0.51 / 0.29 |
| No Length | 12 | 38 | 10 | 4.9 | 13.9 | 0.27 | 0.39 / 0.02 |
| No Parity | 18.5 | 58 | 7 | 2.4 | 11.0 | 0.27 | 0.13 / 0.01 |
| No Shift | 9 | 50 | 7 | 1.0 | 6.0 | 0.19 | 0.67 / 0.68 |
| No Rivalry | 8 | 38 | 9 | 1.5 | 7.2 | 0.27 | 0.45 / 0.41 |
| No Claims | 12 | 52 | 6 | 1.2 | 6.8 | 0.25 | 0.51 / 0.29 |
| No Weakness | 6.5 | 46 | 10 | 0.9 | 5.0 | 0.17 | 0.68 / **0.76** |
| No Food | 13 | 55 | 6.5 | 1.45 | 8.2 | 0.29 | 0.51 / 0.29 |
| No Steppe | 11.5 | 45 | 6 | 1.2 | 6.6 | 0.28 | 0.51 / 0.02 |
| No Fitness | 21 | 54 | 4 | 2.6 | 13.1 | 0.26 | 0.16 / 0.02 |

**残る課題**（合わせ込みはしていない）：

- **崩壊が講和を決める**：国の疲弊（すべての戦争の和、τ 10 年）が戦争の初めから高い。onset の `weakness` は疲れた相手への
  開戦を上げる（外すと IoU 600 0.76、R–P 6.5 回）。崩壊は全部を割譲する。いずれかを決めるべき：国の X の増え方を多くの
  前線でどう数えるか（いまは前線ごとの死傷の和と、国に一つの年の項）、崩壊の割譲、`weakness` の向き（機会か、それとも
  疲れた国は守りを固めるか）。
- 国の疲弊の回復 τ 10 年（要確認）と、戦争の年の項 0.05/年（`c` によらない）は §13.1 の置き方のまま。
- フックのモード（`Modelled*`）は三つとも切。全球では時代の `field_share` と一緒に入れる。

### 13.18 離反の繰り返し、崩壊の割譲、弱みの項、置き方（2026-12-15 の所有者の決定、診断・実装・検証）

**1. 離反の繰り返し（根本の原因）**

診断（p6d11 の `Modelled`・`ModelledInformation`、`p6d_onset4` の `ModelledOnset`；8 メンバー）：

| | Modelled | ModelledInformation | ModelledOnset |
|---|---|---|---|
| 離反の事象（メンバーごと、中央値） | 205.5 | 290.5 | 341 |
| うちサーサーン朝 / その危機 | 193 / 12.5 | 278.5 / 15.5 | 280 / 22 |
| 離反の大きさ | 中央値 1 単位（平均 1.2） | 同じ | 1 単位（1.1） |
| 危機の一年に生まれる反乱国 | 中央値 5、最大 13 | — | 中央値 2、最大 13 |
| 内戦の講和、反乱国が残ったもの | 1893 のうち 83 | 2274 のうち 5 | 2756 のうち 541 |
| 内戦の長さ | 1 [1–3] 年 | 1 [1–2] 年 | 2 [1–4] 年 |
| 最初の単位が前にも離反していた（同じ危機 / 前の危機） | 14 % / 43 % | — | 10 % / 52 % |
| 危機の終わりから次の危機まで | 中央値 19 年（10 % 点 2 年） | — | 12 年（1 年） |
| サーサーン朝が同時に戦う内戦 | 中央値 10、最大 21 | 8、16 | 9、32 |
| 内戦だけの年の疲弊の割合（サーサーン朝） | 24 % | 15 % | 14 % |

- **原因**：離反は単位ごと、危機の年ごとの独立の引き `q = q_0 (1 − K)(1 − e^{−c/λ})` だった。危機の一年に、離れた単位が
  連結の塊ごとに新しい反乱国になる。結果は一つの危機に十いくつの一単位の反乱で、ほぼすべてが一年で鎮圧される。
- 危機が講和の直後にまた起きるのではない（危機の間は中央値 12–19 年）。
- 鎮圧された単位が同じ危機の中で立ち直す（再び離反する）のは 10–14 %。
- 疲弊のうち内戦だけの年から来るのは 14–24 %。
- 史実の継承の危機は、地方に地盤を持つ少数の僭称者の争い（バフラーム・チョービン 590–591、ヴィスタム 590 年代、628–632 の
  争い）で、一つの危機に一単位の反乱が十いくつではない。

**修正**：`one_revolt_per_crisis`（既定 **入**、既存のモードも変わる：設計の誤りとして）。

- 一つの危機は一つの反乱を起こす。危機の最初の離反が反乱国を作る（離れた単位すべて、連結でなくてもよい）。同じ危機の
  あいだに後から離れる単位はその反乱国に加わる（`Transfer(kind="secession")`、事象 `secession` "… join …"）。
- その反乱国が鎮圧されるか講和すれば、その危機はもう反乱を起こさない。
- 継承の争いは僭称者の争い（Kokkonen & Sundell 2014, *APSR* 108(2)：継承の争いが主な内乱の型；要確認：頁）。新しい係数は
  ない。`False` で P6d.2 の規則。
- テストの一つ（`test_a_parent_with_restless_provinces_fights_a_secession_harder`）は複数の反乱国が要るので `False`。

結果（8 メンバー、`Modelled`・`ModelledInformation` は `--tag p6d12`、`ModelledOnset` は `p6d_onset5`）：

| | Modelled（p6d11 → p6d12） | ModelledInformation（p6d11 → p6d12） | ModelledOnset（onset4 → onset5） |
|---|---|---|---|
| 離反の事象 | 205.5 → **26.5** | 290.5 → **27.5** | 341 → **126.5** |
| 内戦の講和 | 205.5 → 15 | 290.5 → 16.5 | 340.5 → 63 |
| サーサーン朝の離反（加わるものを含む） | 193 → 12.5 | 278.5 → 13 | 280 → 20 |
| 同時の内戦（サーサーン朝） | 10 → 1 | 8 → 1 | 9 → 1 |
| 内戦だけの年の疲弊 | 24 % → 9 % | 15 % → 8 % | 14 % → 10 % |
| R–P の戦争の年 300–630（史実 107） | 36 → 35.5 | 38.5 → 39 | 55 → **78** |
| R–P の戦争の長さ | 4 [1.5–5] → 3 [1–5] | 5 [2–6] → 5 [2–7] | 3 [1–6] → **5 [3–7]** |
| R–P の講和の崩壊 | 4/79 → 3/84 | 7/71 → 8/71 | 60/100 → **39/111** |
| R–P の再開（メンバーごと） | 5 → 6.5 | 4 → 3.5 | — |
| IoU 600（サーサーン / ローマ） | 0.89 / 0.58 → 0.91 / 0.60 | 0.90 / 0.28 → 0.85 / 0.50 | サーサーン 0.29 → **0.71** |
| サーサーン朝の人口の差 600 | −0.67 → −0.66 M | −0.93 → −1.06 M | — |

勝敗だけ史実のモード（`ModelledOutcomes`、`ModelledInformationOutcomes`）も変わる（`p6d12`：R–P の戦争の年 111・110、
IoU 600 サーサーン 0.93・0.93）。ローマの IoU 600 は 0.66・0.64。P4 はビット同一（境界のモデルを使わない）。

`ModelledOnset` の一つずつ外す比較（`p6d_onset5`）：

| | R–P の戦争（~9） | 戦争の年（~110–130） | 平和（~15） | onset/政体/世紀 | サーサーン onset/世紀 | 危機の年 | IoU 500 / 600 |
|---|---|---|---|---|---|---|---|
| 全体 | 14.5 | **78** | 7 | 2.7 | 6.9 | 0.27 | 0.75 / 0.71 |
| No Length | 11.5 | 63 | 8 | 4.3 | 8.6 | 0.29 | 0.71 / 0.84 |
| No Parity | 15 | 68 | 7 | 5.0 | 9.0 | 0.31 | 0.68 / 0.13 |
| No Shift | 15 | 74 | 6 | 2.2 | 4.5 | 0.20 | 0.76 / 0.76 |
| No Rivalry | 8 | 46 | 9 | 2.7 | 7.5 | 0.27 | 0.77 / 0.79 |
| No Claims | 11.5 | 69 | 9 | 2.5 | 6.6 | 0.21 | 0.71 / 0.68 |
| No Weakness | 11.5 | 66 | 9 | 2.0 | 4.8 | 0.21 | 0.77 / 0.65 |
| No Food | 14.5 | 74 | 6 | 2.7 | 6.5 | 0.25 | 0.75 / 0.73 |
| No Steppe | 13 | 74 | 7 | 2.7 | 6.0 | 0.24 | 0.77 / 0.75 |
| No Fitness | 23 | 88 | 3 | 6.9 | 17.1 | 0.26 | 0.75 / 0.38 |

**2. 崩壊の割譲（変えていない：前提が違った）**

- 崩壊が「全部」を割譲するのではなかった。いまの規則（§13.2、`_bargain`）では、崩壊した負けた側は、勝った側が**占領して
  いる前線の単位**をすべて手放し、その上に `|s|`（戦況）× 前線の価値までの前線の単位を手放す。前線（`_pool`）は負けた側の
  単位のうち、勝った側が持つか、勝った側の持つ単位に隣るものだけ。
- 実測（`p6d_onset4`、サーサーン朝の国と国の講和）：崩壊の講和 421 で割譲は平均 1.3 単位、中央値 1（サーサーン朝の持つ単位の
  1.1 %）。崩壊でない講和 101 で 0.9 単位。`p6d_onset5` でも崩壊 172、平均 2.2 単位（1.7 %）。
- IoU の低下は一回の崩壊の大きな割譲ではなく、多くの講和（多くは崩壊）がそれぞれ一つ二つの単位を手放した積み重ねだった。
  その数は 1. の修正で減った（崩壊の講和 421 → 172、IoU 600 0.29 → 0.71）。
- 求められた「占領した単位と前線の単位」の規則は、いまの規則より多く（前線の全部を）割譲する。628 年のカワード 2 世の講和
  （征服地を返して国は残る）は、いまの規則で崩壊した側が占領されていない前線をほとんど手放さないことに合う。それで規則は
  変えず、パラメータも足さなかった（所有者に確認：前線の全部を割譲する規則がほしいなら足す）。

**3. 弱みの項（変えない）**：`weakness`（相手の疲弊・危機・ほかの戦争）は機会として開戦を上げるままにする。根拠：
Most & Starr 1989（機会と意思）；Van Evera 1999 *Causes of War*（機会の窓）；Kokkonen & Sundell 2020（継承の危機は
外からの攻撃を招く；調査 §6.2 の引用、要確認）。比較では外すと onset/世紀 2.7 → 2.0、危機の年の onset 0.27 → 0.21（偶然
0.11）、IoU 600 0.71 → 0.65。

**4. 置き方（変えない）の読み**（`p6d_onset5`、サーサーン朝；合わせ込みなし）：

- 戦争の年あたりの重みの増え 0.091 のうち、戦争の年の項 0.05 が 55 %（死傷 0.012、占領 0.015、財政 0.014）。投射（§13.17）の
  あとでは、戦争の中の疲弊はほぼ年数の項が決める。`c` によらない 0.05/年は、前近代の小さな遠征には大きいかもしれない。
  この値の根拠（Bennett & Stam 1996 の期間の効き）を確かめるのが先。→ 確かめた結果、その引用は誤りだった（§13.1 の訂正、§13.19）。
- 戦争の直前の国の X は 0.55（戦争の年の割合 0.37）。回復の τ 10 年では、7 年の平和（中央値）で W は半分にしか戻らない。
  崩壊の講和（R–P の 35 %）は、この持ち越しが戦争の中の年の項に足されて 0.9 に届くもの。τ の根拠（要確認）を探す価値がある。
- 平和の長さ（7 年、史実 ~15）と戦争の数（14.5、~9）は `rivalry` と `fitness` が最も動かす（外すと 8 回・9 年、23 回・3 年）。

### 13.19 物の疲弊と政治の疲弊、戦争の年の項 0（2026-12-15 の所有者の決定、`docs/war-weariness-survey.md` の推奨のとおり）

**1. 引用の訂正**：§13.1 は `w_dur` の根拠を「費用を除いても長さが終戦の確率を上げる（Bennett & Stam 1996）」としていた。
Bennett & Stam (1996) の要旨は逆で、「戦争は期間依存でない」。生の危険率は下がる（Slantchev 2004：対数ロジスティック、
γ = 0.756）。§13.1、§13.8、§13.17、§13.18 の引用と、`war_year_weariness`・`war_weariness` の docstring を直した。
`w_dur` = 0.05 には文献の数値が無い（P6d.2 のモードでは値を残す。ビット同一のため）。

**2. 疲弊を二つに分ける**（`material_exhaustion`、既定 切。新しい係数なし）：

| | 物の疲弊 `M`（国の `W`） | 政治の疲弊（戦争ごとの `W`、§13.17） |
|---|---|---|
| 増え方 | 死傷 + 追加の財政 + 占領。**戦争の年の項なし** | 同じ費用の、その戦争の分 + `w_dur` |
| 減り方 | 平時に `τ` = `recovery_years` = **7 年**（範囲 5–10；Organski & Kugler 1977；Davis & Weinstein 2002 の 15–20 年を指数に換算） | その戦争の講和で消える。次の戦争（休戦の後の再開を含む：名前が別）には持ち越さない（Levy & Morgan 1986；Garnham 1986；Pickering 2002） |
| 効くところ | 出せる力（fitness）、崩壊（`x_collapse`）、結束、情報の形の費用（`c`、払った費用 `d`） | 講和の危険率の `X`（product の形） |

- `material_exhaustion` は `war_weariness` を要る（無ければ `ValueError`）。
- 情報の形の一年目の期待の費用（前年の増えが無いとき）も物の疲弊の年の項、すなわち 0。
- テスト `test_material_exhaustion_has_no_war_year_term_and_the_war_takes_it`。

**3. 戦争の年の項は 0**：`ONSET_PARAMS` に `material_exhaustion` 入、`war_year_weariness` 0、`recovery_years` 7
（`MATERIAL_RECOVERY_YEARS`）。戦争ごとの `w_dur` は param のまま（調査の範囲 0–0.01）。`ModelledOnset` と一つずつ外す 9 つの版が
変わる。新しく `ModelledOnsetInformation`（同じ、講和は情報の形）。P6d.2 のモード（`Modelled`、`ModelledInformation` ほか）は
ビット同一（`p6d12` の seed 0 を再実行して borders・polity・war・事象が同じ）。P4 は境界のモデルを使わない。

**4. 結果**（8 メンバーの対、`p6d_onset5`（§13.18 の後）→ `p6d_onset6`。講和の型：崩壊、早い講和は `u` の項 `−ln(1 − ·)` を
二つの側で足して最大のもの（疲弊・戦況・危機）、情報の形では費用なしで信念が合うもの（情報）か費用で範囲が開くもの（費用）、
終わり＝ `onset_max_years` 30 年。`scripts/p6d_onset.py` に加えた）：

| | 史実 | onset5（product、`w_dur` 0.05、τ 10） | onset6 product | onset6 information |
|---|---|---|---|---|
| R–P の戦争 300–630 | ~9 | 14.5 [4.2–21.6] | 16 [7.8–19] | **10.5** [5.4–19.9] |
| R–P の戦争の年 | ~110–130 | 78 [24–114] | 125 [67–161] | **138** [58–196] |
| 戦争の長さ（中央値 [四分位]） | — | 5 [3–7] | 7 [3–11] | 10 [3–18] |
| 平和の長さ | ~15 | 7 [3–12.5] | 4 [2–10.5] | 6 [3–12] |
| 崩壊の割合 | — | 0.35 | **0.50** | 0.37 |
| 早い講和の型 | — | 疲弊 0.59、危機 0.06、戦況 0 | 疲弊 0.41、戦況 0.03、危機 0.05、終わり 0.01 | 情報 0.10、費用 0.46、終わり 0.08 |
| onset/政体/世紀 | — | 2.74 | 3.21 | 2.11 |
| Sasanian IoU 500 / 600 | — | 0.75 / 0.71 [0.03–0.92] | 0.77 / **0.21** [0.00–0.93] | 0.80 / **0.90** [0.82–0.93] |

一つずつ外す比較（onset6、product）：

| | R–P の戦争 | 戦争の年 | 長さ | 平和 | onset/政体/世紀 | 崩壊 | IoU 500 / 600 |
|---|---|---|---|---|---|---|---|
| 全体 | 16 | 125 | 7 | 4 | 3.2 | 0.50 | 0.77 / 0.21 |
| No Length | 12 | 108 | 8 | 6 | 3.5 | 0.40 | 0.75 / 0.86 |
| No Parity | 15.5 | 104 | 5 | 3 | 3.5 | 0.63 | 0.78 / 0.24 |
| No Shift | 12 | 93 | 8 | 4 | 2.4 | 0.45 | 0.79 / 0.14 |
| No Rivalry | 6.5 | 63 | 10 | 6.5 | 1.9 | 0.28 | 0.75 / 0.83 |
| No Claims | 11 | 86 | 8 | 6 | 2.4 | 0.43 | 0.76 / 0.75 |
| No Weakness | 9.5 | 104 | 9 | 7 | 1.2 | 0.34 | 0.78 / 0.92 |
| No Food | 16 | 125 | 7 | 5 | 3.2 | 0.47 | 0.77 / 0.21 |
| No Steppe | 16 | 98 | 8 | 6 | 2.1 | 0.43 | 0.77 / 0.87 |
| No Fitness | 24 | 135 | 4 | 1 | 4.7 | 0.74 | 0.71 / 0.70 |

**5. 診断**（調査は product の形で戦争が終わらなくなる危険を予想した。終わらなくはならなかった：30 年の上限に届いたのは 1 %）：

- **product の形は、戦争を講和でなく崩壊で終わらせる**。崩壊が 35 % → 50 %、戦況の早い講和は 3 %。早い講和の時の中央値：
  戦況 `|s|` 0.18、負けた側の戦争の X 0.44、**勝った側の戦争の X 0.15**（onset5 では 0.36）、`u` は 0.58 と 0.15、`h` 0.12/年。
  `h = h_peace u_A u_B` で戦況は負けた側の `u` にしか入らない。勝った側は自分の（この戦争の）疲れだけで講和に応じるので、
  `w_dur` が無くなると、勝っている側の講和の意思はほぼ死傷だけになり、戦況が決まっても危険率は低いまま（交渉の理論では、
  勝った側は戦場の結果に見合う条件を受け入れる：Wagner 2000、Slantchev 2003、Weisiger 2016）。戦争は長くなり、物の疲弊が
  `x_collapse` 0.9 に届いて終わる。
- **崩壊するのは主にローマ**（崩壊の 45/64、onset5 では 17/43）：崩壊の前の 30 年のうち 23 年が戦争、`W` ≈ 2.4。onset6 の
  ローマの戦争の年あたりの増えの平均 0.08（占領 0.047、死傷 0.018、財政 0.014）。物の疲弊は `w_dur` が無くても、平和 4 年
  （中央値）の続く戦争で積もる（τ 7 年の回復は 4 年で 0.44 しか戻さない）。崩壊の Sasanian IoU 600 への効きは §13.18 と同じ
  （崩壊の講和が多いほど小さな割譲が積もる）。
- **情報の形は数を合わせるが、戦争を終えるのは主に費用**：情報だけで範囲が開くのは早い講和の 10 %、費用で開くのが 46 %、
  8 % は 30 年の上限、崩壊 37 %。数は史実に近い（戦争 10.5、戦争の年 138、IoU 600 0.90 [0.82–0.93]）が、平和は 6 年、
  onset の危機の年の割合は 0.10（偶然 0.11 と同じ）。

**6. 提案（構造の変更、所有者に確認：実装していない）**：

1. **勝った側も戦況で講和に応じる**（product の形）：`u_w = 1 − (1 − X_w)(1 − max(0, s_w))`。勝った側は割譲（`|s|` × 前線の
   価値）を得るので、戦況の大きさだけ講和の意思が上がる（Wagner 2000、Slantchev 2003、Weisiger 2016：講和は戦場の結果で
   来る）。新しい係数なし。早い講和の時の値で粗く見ると `h` の中央値 0.12 → 0.19（その時点の分布で、実行していない）。
2. **onset のモードの講和の形を情報にする**：文献の主の形（Slantchev 2003 の収束、Powell 2004）で、数は近い。残る問題は、
   情報（戦場の結果）より費用で範囲が開くこと、平和の短さ、30 年の上限に届く 8 %。
3. **崩壊を戦況と結ぶ**（任意）：物の疲弊が `x_collapse` に届いても、負けていない側は崩壊しない（590 年・628 年は敗北が引き
   金：調査 §4.3）。いまは疲弊だけで崩壊する。

**7. 先送り**（所有者の決定）：
- **前線の荒廃**：占領されていない前線の単位の税（余剰）の損失（Joshua the Stylite の免除の記録、調査 §4.3、§5.1 の 3.）。
  大きさと前線の幅は要確認。
- **民主国の時間の効果**（約 18 か月を過ぎると降りやすい、Bennett & Stam 1998）：全球の近代で、体制に応じた項として。前近代では
  要らない。

### 13.20 情報の形を主に、勝った側の戦況、負けている側だけの崩壊（2026-12-16 の所有者の決定、§13.19 の 6. の提案）

**実装**（どれも param、既定 切。P6d.2 のモードはビット同一：`p6d12` の seed 0 を再実行し `Modelled`・`ModelledInformation` の
borders・polity・war・事象が同じ。`h_0` は 0.01 のまま）：

1. **onset のモードの講和は情報の形**：`ONSET_PARAMS` に `peace_hazard_form="information"`。product の形は一つずつ外す版
   `ModelledOnsetProduct`（§13.19 の `ModelledOnsetInformation` はいまの `ModelledOnset` と同じなので置き換えた）。
2. **`winner_score`**（product の形）：両側の講和の意思が `u = 1 − (1 − X)(1 − |s|)`。負けた側は譲る、勝った側は戦況が決める
   割譲を受け取る（Wagner 2000、Slantchev 2003、Weisiger 2016）。`bargaining` が要る。
3. **`collapse_when_losing`**：`x_collapse` に届いた側は、その戦況 `s` が負（負けている）のときだけその年に講和する。負けて
   いない側は上限の力 `1 − x_collapse` で戦い続ける（590 年、628 年の崩壊は敗北の後：調査 §4.3）。`bargaining` が要る。
- テスト：`test_only_a_losing_side_collapses`、`test_the_winner_takes_the_war_score_too`。

**結果**（8 メンバーの対。講和の型は §13.19 の 4. と同じ数え方。「上限」は `onset_max_years` 30 年で終わった戦争の講和の割合）：

| | 史実 | onset5 | onset6 product | onset6 information | **onset7**（information、両方の規則） | onset7 product（`winner_score`） |
|---|---|---|---|---|---|---|
| R–P の戦争 300–630 | ~9 | 14.5 | 16 | 10.5 | **10.5** [5.4–19.9] | 15.5 [4.2–24.2] |
| R–P の戦争の年 | ~110–130 | 78 | 125 | 138 | **138** [58–196] | 96 [21–150] |
| 戦争の長さ（中央値 [四分位]） | — | 5 [3–7] | 7 [3–11] | 10 [3–18] | **10** [3–18] | 5 [2–9] |
| 平和の長さ | ~15 | 7 | 4 | 6 | **6** [3–12] | 4 [2–8] |
| 崩壊の割合 | — | 0.35 | 0.50 | 0.37 | **0.37** | 0.23 |
| 費用 / 情報で開いた講和 | — | — | — | 0.46 / 0.10 | **0.46 / 0.10** | 疲弊 0.60、戦況 0.09、危機 0.07 |
| 上限（30 年）に届いた | — | 0 | 0.01 | 0.08 | **0.08** | 0.01 |
| Sasanian IoU 600 | — | 0.71 [0.03–0.92] | 0.21 [0.00–0.93] | 0.90 [0.82–0.93] | **0.90** [0.82–0.93] | 0.77 [0.00–0.94] |

一つずつ外す比較（onset7、情報の形）：

| | R–P の戦争 | 戦争の年 | 長さ | 平和 | onset/政体/世紀 | 崩壊 | 費用 / 情報 | 上限 | IoU 600 |
|---|---|---|---|---|---|---|---|---|---|
| 全体 | 10.5 | 138 | 10 | 6 | 2.1 | 0.37 | 0.46 / 0.10 | 0.08 | 0.90 |
| No Length | 10.5 | 138 | 10 | 8 | 2.7 | 0.45 | 0.36 / 0.10 | 0.09 | 0.91 |
| No Parity | 12.5 | 160 | 7 | 5 | 2.9 | 0.33 | 0.48 / 0.07 | 0.12 | 0.89 |
| No Shift | 10 | 138 | 10 | 7 | 1.9 | 0.40 | 0.34 / 0.16 | 0.10 | 0.90 |
| No Rivalry | 6.5 | 76 | 13 | 11 | 1.2 | 0.34 | 0.48 / 0.10 | 0.08 | 0.91 |
| No Claims | 8.5 | 106 | 10.5 | 8 | 1.9 | 0.34 | 0.42 / 0.12 | 0.12 | 0.90 |
| No Weakness | 8.5 | 115 | 13 | 9 | 1.6 | 0.40 | 0.40 / 0.08 | 0.12 | 0.91 |
| No Food | 10.5 | 138 | 10 | 6 | 2.1 | 0.37 | 0.46 / 0.10 | 0.08 | 0.90 |
| No Steppe | 8 | 102 | 10 | 5 | 1.7 | 0.42 | 0.37 / 0.12 | 0.09 | 0.91 |
| No Fitness | 18 | 178 | 5 | 2 | 3.6 | 0.41 | 0.43 / 0.09 | 0.06 | 0.84 |

**読み**：

- **`collapse_when_losing` はほとんど効かない**：onset7 の `ModelledOnset` は onset6 の情報の形と、8 メンバーのうち 7 で borders
  まで同じ。崩壊した側の戦況はすべて負（中央値 −0.26、最大 −0.03）。戦況 `s` は前線の価値の差の半分に、疲弊の差 `X_b − X_a`
  の半分を足す（§13.2）ので、物の疲弊が 0.9 の側は疲れていない相手に対して式の上でほぼ必ず負けている。この規則が効くのは
  両側とも疲れたときだけ。
- **`winner_score` は product の形の崩壊を半分にする**（0.50 → 0.23）。戦況が講和を決めた割合 0.03 → 0.09、IoU 600 0.21 → 0.77。
  しかし戦争は多く（15.5）、平和は短い（4 年）。
- **情報の形の講和は主に費用で開く**（0.46、情報だけで開くのは 0.10）、8 % は 30 年の上限。
- 代表のメンバー（seed 7、図）では、ローマの単位は 550 年までにすべてサーサーン朝のものになり、650 年にサーサーン朝は残る
  （Arab の征服は hook、ラシドゥーンは単位を持たない gateway：§13.16）。

**残る問題**（合わせ込みはしない）：

1. **平和が短い**：6 年 [3–12]（史実 ~15）。`rivalry` を外すと 11 年、`weakness` を外すと 9 年。再開（§13.15）と onset の
   危険率は講和の直後から高い。
2. **費用が講和を決め、戦場の情報が決めない**：情報だけで範囲が開くのは 1 割。信念の収束が遅いか、費用の項が大きい。
3. **30 年の上限が 8 %**：範囲が開かない戦争が残る（約束の問題か、信念が離れたまま）。
4. **崩壊が 37 %**：`collapse_when_losing` は、戦況が疲弊の差を含むので効かない。戦況の前線の部分だけで「負けている」を判定
   する案は所有者に確認（構造の変更）。
5. onset の危機の年の割合 0.11（偶然 0.11–0.15）：継承の危機を狙う開戦は再現されない。

**図**（`scripts/p6d_onset_figs.py`、Mercator：`eranshahr.viz` に `projection="mercator"`・`mercator`・`plane_to_mercator` を
足した。既定の投影は変えない）：`data/cache/figures/p6d_onset7_maps.png`（250・350・450・550・650 年、代表のメンバーと
年表、戦争の前線）、`p6d_onset7_maps.mp4`（一年一コマ）、`p6d_onset7_timeline.png`（ローマ–ペルシアの戦争と平和、全メンバーと
史実、ほかの組）、`p6d_onset7_metrics.png`（onset5・onset6 の二つの形・onset7・onset7 product のメンバーごとの値）。

### 13.21 記述の穴の修正：講和の条件に戦争の疲れ、効かない設定は誤り、内戦の死、交易の摩擦、首都（2026-12-16 の所有者の決定）

`docs/model-description.md`（989c18e の記述）が見つけた四つの穴（同 §17 の 2・4・5・6・9）を直した。どれも
`BorderModelParams`・`TradeParams`・`WarParams` の param で、既定は切。onset の系（`ModelledOnset` と一つずつ外す版）だけが入れる。
**所有者の決定（2026-12-16、検証の後）**：(2) の条件の項（`war_weariness_terms`）は `ModelledOnset` で**切**（param と
コードは残し、Python から入れられる：`ModelledOnsetWearyTerms`）。(4)・(5)・(6) は入。重み `θ` は足さない（戦争の長さに
合わせて `θ` を選ぶのは史実への合わせ込み）。疲れがなぜ速く積もるかの診断は §13.22。
決定の後の確認（seed 0、200–700）：いまの `ModelledOnset`（の traced 版）は `p6d_fix1_noweary` の seed 0 と状態の表がすべて同じ。
(4)・(5)・(6) を切ると `p6d_dist`（989c18e）の seed 0 と状態の表（境界、人口、生産、交易、事象の数）がすべて同じで、違うのは
診断だけ（`war_trace` の `political_*` と講和の詳細の `X=`：戦争ごとの疲れを計算しなくなった）と、onset の前線の長さ・危険率の
最後の桁（相対 1e-15 以下）。後者は `_edges` が `frozenset` の隣接を回る順（文字列のハッシュの種で変わる）で足す順が変わる
ためで、989c18e からある（直していない）。
**旧いモードはビット同一**：`p6d12` の seed 0 を再実行し、`Historical`・`Modelled`・`ModelledInformation`・`ModelledOutcomes`・
`ModelledInformationOutcomes` の全表と `events.json` が同じ（NaN を同じとみなす比較）。P4 の `Baseline`（seed 1、200–700）は
90f274a のコードと全表が同じ（保存した `runs/p4/baseline` は古いコードのもので、90f274a とも違う）。`h_0` は 0.01 のまま。

**(2) 効かない設定**

1. **`war_weariness_terms`（情報の形で戦争の疲れが条件を動かす）**：各側の自分の要求（a は `lo = E_a − c_a + d_a`、b は
   `1 − hi`）を、正のとき `(1 − X_w)` 倍に縮める（`weary_limits`）。`X_w` はこの戦争の政治の疲れ（§13.17、§13.19：この
   戦争の死傷・占領・余分の支出、時間の項なし、講和で消える）。範囲の開きと中点（合意、割譲）の両方が動く。
   根拠：調査 §5.3 は政治の疲れの効く所を講和とした。費用が積もると受け入れる条件が下がる（Filson & Werner 2002；
   Slantchev 2003）。支持は累積の死傷で凹に落ちる（Mueller 1971、1973）。講和は累積の費用と戦況の悪化で来る
   （Weisiger 2016）。`X = 0` なら限界はそのまま（ビット同一）。条約の原因に `weariness of the war`、詳細に `weary X_a, X_b`。
   **既定は切**（上の決定）：情報の形では条件の項なしの `war_weariness` は効かない（誤り）ので、`ONSET_PARAMS` は
   `war_weariness` も切（政治の疲れは product の形 `ModelledOnsetProduct` だけが使う）。
2. **`winner_score`**：情報の形では割譲を合意の中点が決め、戦場の結果は信号として信念に入る。「勝った側も戦況で講和を望む」
   という product の形の意思 `u` を読む所がない。**情報の形で置くと誤り**にし、`ONSET_PARAMS` から外した
   （`ModelledOnsetProduct` だけ True）。
3. **一般の規則**（`BorderModelParams.inert`）：既定から変えた値が、いまの組み合わせで効かなければ `ValueError`。
   群：情報の形だけ（信念・割引・払った費用・評判・攻囲の信号・`war_weariness_terms`）、product の形だけ（`winner_score`）、
   情報の形で `war_weariness_terms` なしの `war_weariness`、onset・renewal・armies・cohesion・exhaustion・bargaining・capital
   だけの値、軍なしだけの `max_occupations`。`material_exhaustion` が `war_weariness` を要るのは product の形だけにした（情報の形で
   条件を動かさない政治の疲れは要らない）。交易の摩擦を境界の状態なしで置くのも誤り。テストのうち二つが効かない値を置いて
   いた（軍のモードの `max_occupations=1`、`renewal=False` の `renewal_hazard=5`）ので外した（結果は同じ）。

**(4) 交易が戦争と境に反応しない**：`TradeParams.border_cost`・`war_closure`（§6.5）は仕組みとして正しい（通行税は最安路の
境の越え数 × 税を費用に足し、閉鎖は戦争中の二国の都市の流れを `1 − war_closure` 倍）。欠陥は一つ：`war_closure` は
フック `wars` が空なら状態を読まなかった。いまは `model_wars`（再開・onset・内戦）も読む。onset の系の値：

- `border_cost` = **2.4e5**（m 相当、`TRADE_BORDER_COST`、【導出・仮置】）：税 `τ` は重力の流れを `(1 + τ)^ε` 倍にし、モデルの
  流れは `exp(−c/λ)` で落ちるので、税は `λ|ε| ln(1 + τ)`。ε = −5.03（Head & Mayer 2014、構造推定の中央値）、τ = 12.5 %
  （後期ローマの国境税 *octava*：De Laet 1949、要確認。サーサーン朝の側は分からず同じと置く）、λ = 400 km：237 km。近代の
  弾力性を古代に当てている（要確認）。ローマとペルシアは交易を数か所に限った（ニシビス・カリニクム・アルタクサタ、
  *Codex Justinianus* 4.63.4、408/409 年、要確認）が、その迂回は入れていない。
- `war_closure` = **0.8**（`TRADE_WAR_CLOSURE`、【文献・近代の値】）：戦争は交戦国どうしの交易を 80 % 余り減らす（Glick & Taylor
  2010、1870–1997 の重力推定、係数 −1.78、`1 − e^{−1.78} = 0.83`、「約 80–90 %」）。
- **結果にどこまで届くか**：交易の流れは穀物を動かさない。摩擦が変えるのは `trade`・`cities`・`routes` の表と、政体の
  `trade`・`tax_trade`（コイン、兵を買わない）だけで、人口・兵力・境界には帰らない（`urban_pull` は都市の質量で、流れに
  依らない）。交易を戦争と境に反応させても、いまの結合ではほかの結果は変わらない（所有者に確認：交易税が兵を買うか、
  流れが都市の引力に入るか）。

**(5) 内戦の人口の損失**：**原因**は、戦争の系（`WarSystem`）が圧力を作る戦争が、フックと状態 `model_wars` だけで、境界の
モデルが `model_wars` に書くのは再開と onset の戦争（`_renewed`、`_onsets`）だけだったこと。内戦（`_civil`）は境界のモデルの
中では戦われる（軍、占領、講和）が、戦争の系に届かなかった。反乱国は政体として状態にあり、所属（membership）も境（frontier）も
正しく、欠けていたのは登録だけ。`civil_war_pressure=True` で内戦も `model_wars` に出し、ほかの戦争と同じ圧力
（`exp(−d/150 km)`、死 0.01·w/年、流出 0.05·w/年）を生む。分けて扱う原理上の理由は見つからなかった（前近代の内戦も
野戦軍の戦争で、590–591 年のバハラーム・チョービーンの反乱のように前線を荒らした）。診断の表 `war_losses`
（`WarParams.loss_table`、戦争ごとの `exposure = Σ P·w`、人口動態の戦争の死 ≈ 0.01 × exposure）。

**(6) 首都**（`capital`、`capitals`、`capital_loss_stress`）：

- **台本**（`CAPITALS`、300 年に有効なもの）：サーサーン朝 クテシフォン（226–637 の王都）、アルメニア アルタクサタ（330 年代
  からのドヴィンは都市の一覧にない、要確認）、ラフム朝 ヒーラ、アディアベネ アルベラ。**ローマ**：コンスタンティノープルも
  東方軍の本拠アンティオキア（東経 36.2°）も領域（38–62°E）の外なので、領域の中の拠点をエデッサとした（オスロエネの
  州都、国営の武器工場 *Notitia Dignitatum* Or. XI、502–506 年の戦争の補給の基地 Joshua the Stylite、要確認）。
  アディアベネは 300 年にアルベラの単位を持たず、毎回 `capital_skipped` で最も人口の多い単位になる。
- **新しい政体**（反乱国、初めて単位を得たラーシドゥーン）は、所有し支配する最も人口の多い単位。
- **失ったとき**（占領・割譲・離反で首都の単位を持たない）：残りの最も人口の多い単位へ移す（`capital` の事象）。
  首都を失った衝撃（結束のストレス `capital_loss_stress`）は**既定 0**：前近代の国の値は文献に見つからない。
- **使う所**：外部でない政体の軍は首都の単位で作られる。外部の政体（ローマ、ラーシドゥーン）の軍は入口のまま（本隊は外から
  来る）。どの軍も首都の単位からは退かない（`_refuge`）。離反の費用と内戦の評判の賭け金は首都から測る。`garrison_cost` が 0
  なので、補給の費用（`c_m`）は変わらない。
- 64 メンバーで首都が移ったのは、ローマ 212 回（47 メンバー）、アルメニア 194（64）、サーサーン朝 90（28）、ラフム朝 47（41）。

**検証（64 メンバー、989c18e の `p6d_dist` と同じ解析 `scripts/p6d_dist_analysis.py`）**：`p6d_fix1_dist`（すべての修正）、
`p6d_fix1_noweary`（(2) の条件の項だけ切、ほかの修正は入：**決定の後の `ModelledOnset`**）。`p6d_fix1_dist` は決定の前の
既定で、いまの `ModelledOnsetWearyTerms`。300–630 年。図は
`data/cache/figures/p6d_fix1_dist_*.png`、`p6d_fix1_noweary_*.png`。

| 64 メンバー、300–630 | 史実 | `p6d_dist`（989c18e） | `p6d_fix1_dist`（条件の項あり＝`WearyTerms`） | **`p6d_fix1_noweary`（いまの `ModelledOnset`）** |
|---|---|---|---|---|
| R–P の戦争（メンバーの中央値 [10–90 %]） | ~9 | 9.5 [3.3–18.7] | **9.5** [2.3–20.7] | 9 [4.3–17] |
| R–P の戦争の年 | ~110–130 | 98 [42–183] | **37.5** [8.6–72] | 90 [49–194] |
| 戦争の長さ（プール、10/25/50/75/90 %） | — | 1/2/8/17/28 | **1/2/3/5/8** | 1/2/9/18/26 |
| 10・20 年を越えて続く戦争 | — | 0.45・0.19 | **0.05・0.00** | 0.46・0.22 |
| 平和の長さ（プール、10/25/50/75/90 %） | ~15 | 1/2/6/14/37 | 1/2/7/17/54 | 1/2/5/14/35 |
| R–P の講和：情報 / 費用 / 崩壊 / 疲れ / 上限 | — | 0.09 / 0.40 / 0.43 / — / 0.08 | **0.09 / 0.06 / 0.01 / 0.83 / 0** | 0.08 / 0.37 / 0.48 / 0 / 0.07 |
| ほかの国の組：情報 / 費用 / 崩壊 / 疲れ | — | 0.13 / 0.66 / 0.20 / — | 0.10 / 0.43 / 0.03 / 0.43 | 0.10 / 0.65 / 0.25 / 0 |
| 崩壊の割合（メンバーの中央値） | — | 0.42 | **0** | 0.50 |
| Sasanian IoU 600（中央値 [10–90 %]） | — | 0.91 [0.01–0.94] | 0.91 [0.79–0.96] | 0.91 [0.01–0.93] |
| ローマが 5 単位以下：500 / 600 / 630 | — | 0.38 / 0.58 / 0.61 | 0.30 / 0.42 / **0.44** | 0.34 / 0.56 / 0.58 |
| ローマが 630 年に単位なし | — | 0.48 | **0.13** | 0.42 |
| 内戦（離反の国、メンバーの中央値） | — | 15 | 9 | 14.5 |
| 内戦の死（全期間、中央値 [10–90 %]） | — | **0**（仕組みなし） | 250,000 [80,000–480,000] | 980,000 [210,000–2,280,000] |
| 戦争の死 300–630（全戦争、中央値） | — | 1.04 M | 0.73 M | 1.90 M |

一つずつ外す比較（8 メンバー、`p6d_fix1`、`scripts/p6d_onset.py`；`p6d_onset7` と同じ種；**決定の前の既定、条件の項あり**で
走らせたもの。項を切った一つずつ外す版は走らせていない）：

| 8 メンバー | R–P 戦争 | 戦争の年 | 長さ | 平和 | 崩壊 | 疲れで開いた講和 | IoU 600 | 内戦の死 |
|---|---|---|---|---|---|---|---|---|
| 全体（onset7 → fix1） | 10.5 → 11.5 | 138 → 52 | 10 → 3 | 6 → 4 | 0.37 → 0 | 0.86 | 0.90 → 0.91 | 0 → 263,000 |
| No Length | 10.5 → 10 | 138 → 35 | 10 → 3 | 8 → 8 | 0.45 → 0.01 | 0.85 | 0.91 → 0.92 | 242,000 |
| No Parity | 12.5 → 11.5 | 160 → 51 | 7 → 3 | 5 → 5 | 0.33 → 0 | 0.87 | 0.89 → 0.91 | 243,000 |
| No Shift | 10 → 11 | 138 → 52 | 10 → 3 | 7 → 4 | 0.40 → 0 | 0.85 | 0.90 → 0.91 | 203,000 |
| No Rivalry | 6.5 → 8 | 77 → 32 | 13 → 3 | 11 → 8 | 0.34 → 0 | 0.91 | 0.91 → 0.92 | 172,000 |
| No Claims | 8.5 → 9 | 106 → 40 | 10.5 → 3 | 8 → 5 | 0.34 → 0 | 0.88 | 0.90 → 0.91 | 208,000 |
| No Weakness | 8.5 → 10.5 | 115 → 49 | 13 → 3 | 9 → 6 | 0.40 → 0 | 0.90 | 0.91 → 0.91 | 210,000 |
| No Food | 10.5 → 11.5 | 138 → 52 | 10 → 3 | 6 → 4 | 0.37 → 0 | 0.86 | 0.90 → 0.91 | 255,000 |
| No Steppe | 8 → 10.5 | 102 → 45 | 10 → 3 | 5 → 5 | 0.42 → 0 | 0.87 | 0.91 → 0.92 | 179,000 |
| No Fitness | 18 → 11.5 | 178 → 48 | 5 → 3 | 2 → 5 | 0.41 → 0 | 0.84 | 0.84 → 0.91 | 213,000 |
| Product（`winner_score`、条件の項なし） | 15.5 → 18 | 97 → 134 | 5 → 6 | 4 → 4 | 0.23 → 0.17 | （product の疲れ 0.67） | 0.77 → 0.89 | 636,000 |

8 メンバーの中央値は戦争の数で約 21 %、戦争の年で約 29 % 動く（`p6-distributions.md`）。一つずつ外す差の多くはこの幅の中。

**読み**：

- **(2) の条件の項が結果のほとんどを決める**。入れると R–P の講和の 83 % が「疲れだけで範囲が開いた」になり、戦争は中央値
  3 年（90 % 点 8 年）、戦争の年は 98 → 38、崩壊はほぼ消える。項を切った `p6d_fix1_noweary` は 989c18e とほぼ同じ分布
  （戦争の年 90、長さ 8.25、崩壊 0.50；8 メンバーの揺れの中）。少しの疲れで範囲が開く理由：要求を `(1 − X)` 倍にするので、
  ずれは要求の大きさに比例する。信念の差が 0.1 程度なら、両側の `X_w` が 0.06・0.2 で閉じる（seed 0、330 年の例：
  `lo` 0.73 → 0.69、`hi` 0.61 → 0.69）。
- これは**地域に合わせない**：形は文献の向き（疲れは条件を下げる）だけを決め、強さ（要求をどれだけ縮めるか）には文献の
  数値がない。いまの形（要求の `X_w` の割合を手放す）は一つの置き方で、戦争を史実（110–130 年）より短くする。
  **所有者の決定**：既定は切（`p6d_fix1_noweary` が参照）。重み `θ`（要求 × `(1 − θ X_w)`）は足さない：戦争の長さを見て
  `θ` を選ぶのは合わせ込み。疲れを費用 `c` の側に入れる案も採らない。`X_w` がなぜ 2–5 年で 0.1–0.5 に届くか（項の形の前に、
  `X_w` の積もり方の問題）は §13.22 で診断する。
- （条件の項あり）**崩壊が消えた**のは、物の疲弊が 0.9 に届く前に政治の疲れで講和するから。ローマが地図から消える割合も 0.48 → 0.13 に
  下がる（崩壊の割譲がローマの単位を大きく動かしていた、`p6-distributions.md` §5.3）。
- **(5) 内戦の死**：条件の項なしでは内戦の死が全期間で約 100 万（中央値）、すべての戦争の死（300–630）は 1.04 → 1.90 M。
  条件の項ありでは内戦も短く（中央値 9 回、死 25 万）。989c18e の 0 は仕組みの欠落であった。
- **(4) 交易**と **(6) 首都**は戦争の分布をほとんど動かさない（`noweary` と 989c18e の差は 8 メンバーの揺れの中）。交易は
  構造上ほかへ帰らない。首都で変わるのは軍の出発点（サーサーン朝の最も人口の多い単位は多くの場合クテシフォンの単位）と
  離反の費用の起点。
- 残る問題（合わせ込みはしない）：平和は短いまま（中央値 5–7 年、史実 ~15）。

### 13.22 戦争の疲れ `X_w` はなぜ速く積もるか（診断、モデルは変えない；2026-12-16）

§13.21 の条件の項（`war_weariness_terms`、いまは既定で切）を入れると、R–P の戦争が中央値 3 年で終わった。その理由の
診断。データは `p6d_fix1_dist`（64 メンバー、項あり＝いまの `ModelledOnsetWearyTerms`）の `war_trace`・`war_beliefs`・
`war_exhaustion`。`scripts/p6d_weary.py`、図は `data/cache/figures/p6d_weary_growth.png`（`X_w` の軌跡と `W` の増えの内訳）、
`p6d_weary_scale.png`（範囲の隔たりと、費用の側での `W` の換算）。

**`X_w` の軌跡**（R–P、その年の講和の判定の時の値、中央値 [25–75 %]）：

| 戦争の年 | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| 疲れの大きい側 | 0.05 [0.04–0.10] | 0.11 [0.07–0.18] | 0.15 [0.10–0.22] | 0.18 | 0.21 | 0.26 [0.19–0.38] |
| 小さい側 | 0.02 | 0.04 | 0.05 | 0.06 | 0.07 | 0.10 |

増え自体は速くない（年に `ΔW` ≈ 0.03–0.07）。**閉じるのに要る `X` が小さい**ことが主な理由である。

**何が `W` を増やすか**（戦争の年の平均の `ΔW` と内訳；重みは 1、`w_dur` = 0）：

| | 平均 `ΔW`/年 | 死傷 | 占領 | 財政 |
|---|---|---|---|---|
| ローマ | 0.073 | 0.24 | 0.41 | 0.35 |
| サーサーン朝 | 0.028 | 0.36 | 0.22 | 0.42 |
| ほかの国 | 0.163 | 0.26 | 0.54 | 0.20 |

- **死傷**は投入した兵力に比例する：消耗 `campaign_attrition`（0.1）× 敵の取り分（`army_share` = `min(field_share, 1/k)` = 0.2
  を掛けた値）＋会戦・攻囲の損失（これも `army_share` を掛ける）。分母は全兵力（ローマは外部の兵を含む）なので、一年の値は
  0.02 前後で頭打ち（ローマの中央値 0.014）。§5.1 の調査の意図（前近代の一年の費用は投入に比例）と合う。
- **占領**は投入に比例しない：自分の人口のうち敵が支配する割合。分母は地図の中で所有する人口なので、**ローマ**（地図の中の
  単位が少ない）は一単位を失うだけで割合が大きい。ローマの `ΔW` がサーサーン朝の 2.6 倍なのは主にこれと財政による。
- **財政**も投入に比例しない：全兵力の費用 ÷ 余り、の平時からの増えの累積の正の部分。年ごとの和は `max(0, Σ burden)` に
  なる。占領のない年でも同じ大きさ（ローマ 0.030、サーサーン朝 0.012）で、`burden` は年ごとに大きく揺れる
  （ローマの 10–90 %：−0.18–0.08）。収穫による余りの揺れが、ランダム・ウォークの正の部分として積もっている面がある。
- **持ち越しはない**：戦争ごとの `W_w` は 0 から始まる（`w_dur` も 0）。前の戦争の疲弊を持ち越すのは物の `W_p`
  （τ = 7 年）だけで、`W_p − W_w` は R–P の中央値 0.08。

**閉じるのに要る `X`**：疲れなしの範囲の隔たり `lo − hi`（R–P、最初の年）は中央値 0.17 [10–90 %：0.06–0.34]、最初から
開いているのは 2 %。各側の要求（`lo`、`1 − hi`）は中央値 0.62。要求を `(1 − X)` 倍にするので、両側が同じ `X` なら
`(1 − X)(1 + gap) ≤ 1`、つまり `X ≥ gap/(1 + gap)` で開く：中央値 0.14 [0.09–0.20]。疲れの大きい側は 3 年目にここへ届く。
要求の大きさ（≈ 0.6）に比例して縮むので、隔たりの数倍の取り分を動かせる。

**単位の食い違い（根本の原因）**：`W` の単位は「その国の余りの一年分」（§13.6）。交渉の費用の側では、同じ `W` を賭け金の
単位に換える：`c = r ΔW Y/(fitness V)`、払った費用 `σ = r W Y/V`。実際の換算 `c/ΔW` は R–P の中央値 **0.21**
[10–90 %：0.04–0.53]（賭け金 `V/r` が余りの約 5 年分）。条件の項は `X_w = 1 − e^{−W}` をそのまま要求の割合に使うので、
換算は約 **1**：同じ費用を、費用の側の約 5 倍（2–25 倍）に数えている。しかも同じ払った費用が、`d = κ(1 − e^{−σ})`
では要求を**上げ**（払った費用への固執、κ = 0.25）、`X_w` では要求を**下げる**。二つの解釈が別々の単位で同時に入っている。

**調査（`war-weariness-survey.md` §5.3）の意図との比較**：

| | 調査の意図（政治の疲弊） | 実装 `W_{p,w}` |
|---|---|---|
| 増え方 | 戦争ごとの累積の費用。凹（Mueller）。戦況の悪化が強める（Weisiger 2016；Goemans 2000） | 物の `W_p` と同じ増え（死傷・占領・財政、重み 1）を戦争に分けたもの。凹は `1 − e^{−W}` だけ。戦況は入らない |
| 大きさ | 文献に一期の大きさの数値はない（§3.3）。どの単位で講和に効くかは決めていない | `W` = 1 は余りの一年分（物の疲弊の単位：`fitness`・崩壊のため）。それを要求の割合に直接使う |
| 効く所 | 講和の危険率（product の形では `u = X`） | 情報の形の要求 `(1 − X_w)` 倍（§13.21） |

調査は政治の疲弊を product の形の意思 `u` として書いた。そこでは `X` は確率に掛かる無次元の数で、単位の問題は起きない。
情報の形へ移したとき、`X` を賭け金のどれだけを手放すかに読み替え、余りの単位からの換算を入れなかった。

**構造の直し方の候補**（どれも実装しない。所有者が選ぶ）：

1. **換算をそろえる**：政治の疲れも賭け金の単位で数える：要求 × `(1 − (1 − e^{−σ_w}))`、`σ_w = r W_w Y/V`（費用 `c`・`d` と
   同じ換算。新しい係数なし）。いまの値では効きは約 1/5 になる。
2. **一つの解釈にする**：払った費用を要求を上げる固執（`d`）と下げる疲れ（`X_w`）の両方に入れない。どちらか一つか、
   差し引き（例えば `d` の κ を疲れで減らす）を文献から決める。
3. **財政の項の雑音**：`burden` を平滑にした余り（期待の余り）で測るか、野戦軍の追加の費用（投入に比例）で数える。収穫の
   揺れが疲弊として積もらないようにする。
4. **ローマの分母**：占領と財政の割合を、地図の中の部分ではなく国の全体（外部の兵力に応じた外の資源）で測る。境界の入力の
   扱い（§14 の「ローマは地図の外の入口から」）と合わせる。
5. **戦況を入れる**（Weisiger 2016）：負けている側の疲れを強める。調査の意図にあり、実装にない。

どれも戦争の長さを見て強さを選ぶことはしない（`θ` を足さないのと同じ方針）。

### 13.23 疲れの直し：賭け金の単位、払った費用は一度、国の全体の割合（2026-12-17 の所有者の決定、実装と検証）

§13.22 の候補のうち 1・2・4 を入れた。どれも `BorderModelParams` の param で既定は切。新しいシナリオ
`ModelledOnsetWearyStake`（`ModelledOnsetWearyTerms` に三つを足したもの）だけが入れる。`ModelledOnset` は疲れの項を切のまま。

1. **賭け金の単位**（`weariness_stake`）：条件の `X_w` を `1 − e^{−σ_w}`、`σ_w = r W_w Y / V` にする（`_terms_weariness`）。
   換算 `r Y / V` は払った費用 `σ` のもの（§13.12、`_war_costs`）で、新しい係数はない（`θ` も置かない）。
2. **払った費用は一度**（`sunk_commitment` = 0、`weariness_stake` と組でなければ誤り）：払った費用を、要求を下げる疲れ
   として数え、要求を上げる固執（`d = κ(1 − e^{−σ})`、§13.12 の追補）としては数えない。根拠：
   - 調査 §5.3：政治の疲弊は「戦争ごとの累積の費用」で、講和に効く。§3.1：講和は累積の戦闘が多いほど来る（Weisiger 2016、
     COW の全国家間戦争）；支持は累積の死傷で落ちる（Mueller 1971、1973）。払った費用の**正味の向き**を測った実証はこちら。
   - 固執の根拠（Goemans 2000、Iklé 1971、Staw 1976）は、負けつつある混合体制の指導者（調査 §2.4）や実験の心理で、
     向きが条件つき。合理的な交渉（Fearon 1995；Slantchev 2003；Powell 2004）では払った費用は範囲に入らない。
   - 負けている王が降りにくい効果（Goemans）は、戦況に依る疲れ（§13.22 の候補 5、入れていない）の側で扱うのが一貫する。
3. **国の全体の割合**（`whole_polity_shares`）：地域の外に兵を持つ政体（`external_strength` `E`：ローマ、ラーシドゥーン。
   ほかに外部の兵力を持つ政体はない）は、地域の中の割合 `f = S/(S + E)`（`S`：地域の中の兵）を持つ。占領の割合と余分の
   負担を `f` 倍にし（物の `W_p` と戦争ごとの `W_w` の両方）、費用と払った費用の換算の余り `Y` を `Y/f` にする（国の全体の
   余りを、地域の中の兵と余りの比で見積もる）。死傷はもとから全兵力 `S + E` で割る。**境界の入力**：外の資源は外部の兵力から
   だけ見積もる（§14 の地図の外の勢力）。

**ビット同一**（seed 0、200–700）：`Historical`・`Modelled`・`ModelledInformation`・`ModelledOutcomes`・
`ModelledInformationOutcomes` は `p6d12` と全表が同じ。`ModelledOnset` は決定の後の run（d633487）と、
`ModelledOnsetWearyTerms` は `p6d_fix1_dist` と、状態の表がすべて同じ（違いは §13.21 に書いた onset の前線の長さの最後の桁と、
traced の版の名前の文字列だけ）。

**検証**：`p6d_weary2_dist`（`ModelledOnsetWearyStake` の traced、64 メンバー、`scripts/p6d_dist.py --scenario
ModelledOnsetWearyStakeTraced`、図 `p6d_weary2_dist_*.png`）。`scripts/p6d_weary.py p6d_weary2_dist p6d_weary2`（増えの内訳、
図 `p6d_weary2_growth.png`・`p6d_weary2_scale.png`）、`scripts/p6d_weary2.py`（条件の中の `X_w` と隔たり、図
`p6d_weary2_terms.png`）。300–630 年。

| 64 メンバー | `p6d_fix1_noweary`（項なし、いまの `ModelledOnset`） | `p6d_fix1_dist`（§13.21 の項） | **`p6d_weary2_dist`（§13.23）** |
|---|---|---|---|
| R–P の戦争（中央値 [10–90 %]） | 9 [4.3–17] | 9.5 [2.3–20.7] | **9** [4–18.7] |
| R–P の戦争の年 | 90 [49–194] | 37.5 [8.6–72] | **73** [26–154] |
| 戦争の長さ（プール、10/25/50/75/90 %） | 1/2/9/18/26 | 1/2/3/5/8 | **1/1/5/12/20** |
| 10・20 年を越えて続く戦争 | 0.46・0.22 | 0.05・0.00 | **0.30・0.10** |
| 平和の長さ（プール） | 1/2/5/14/35 | 1/2/7/17/54 | 0/1/4/10/43 |
| R–P の講和：情報 / 費用 / 崩壊 / 疲れ / 上限 | 0.08 / 0.37 / 0.48 / 0 / 0.07 | 0.09 / 0.06 / 0.01 / 0.83 / 0 | **0.11 / 0.22 / 0.15 / 0.50 / 0.03** |
| ほかの国の組：情報 / 費用 / 崩壊 / 疲れ | 0.10 / 0.65 / 0.25 / 0 | 0.10 / 0.43 / 0.03 / 0.43 | 0.12 / 0.58 / 0.15 / 0.15 |
| ローマが 5 単位以下：500 / 600 / 630 | 0.34 / 0.56 / 0.58 | 0.30 / 0.42 / 0.44 | **0.16 / 0.20 / 0.25** |
| ローマが 630 年に単位なし | 0.42 | 0.13 | 0.13 |
| サーサーン朝が 15 単位以下：600 / 630 | 0.17 / 0.17 | 0.06 / 0.08 | **0.38 / 0.42** |
| R–P の講和で単位を得た側：ローマ / サーサーン朝（2026-12-17 の数え直しで同じ、§13.25 の 3） | 143 / 366 | 160 / 441 | **311 / 291** |
| Sasanian IoU 600（中央値 [10–90 %]） | 0.91 [0.01–0.93] | 0.91 [0.79–0.96] | 0.89 [0.01–0.95] |
| 内戦の死（中央値） | 980,000 | 250,000 | 480,000 |
| 戦争の死 300–630（中央値） | 1.90 M | 0.73 M | 1.50 M |

**条件の中の `X_w` と隔たり**（R–P、疲れの大きい側の中央値、年の終わり；`p6d_weary2_terms.png`）：

| 戦争の年 | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| §13.21（`1 − e^{−W_w}`） | 0.11 | 0.18 | 0.25 | 0.28 |
| §13.23（`1 − e^{−σ_w}`） | 0.016 | 0.029 | 0.044 | 0.081 |
| 閉じるのに要る同じ `X`（§13.23、まだ戦っている戦争） | 0.12 | 0.11 | 0.11 | 0.14 |

賭け金の単位の `X_w` は §13.21 の約 1/7。換算 `c/ΔW` は中央値 0.40（§13.22 の 0.21 より大きい：ローマの `Y/f`）。要る `X`
には 10 年でも届かない戦争が多い。それでも講和の半分が「疲れだけで開いた」になるのは、隔たりがもともと小さい戦争（最初の年の
10 % 点 0.02、`d` = 0 で隔たりも少し縮む：中央値 0.17 → 0.14）を、小さな `X` が最後に開くから。
（`r Y / V` は記録していないので、同じ行の `c` から `c·fitness/ΔW` で組み直した。記録の `range` を 81 % の行で 1e-6 まで再現する。
残りは危機の年の `fitness` と従属国の余りで、量の読みには影響しない。）

**一つずつ外す**（8 メンバー、seed 0–7、`runs/p6d_weary2_abl`；8 メンバーの揺れは大きい）：

| 8 メンバー | 戦争の年 | 長さの中央値 | 疲れ / 崩壊の講和 | サーサーン朝 ≤ 15 単位（630） |
|---|---|---|---|---|
| §13.21 の項（`p6d_fix1_dist`） | 52 | 3 | 0.86 / 0 | 0 |
| ＋国の全体の割合だけ | 63 | 5 | 0.87 / 0 | 0.13 |
| ＋賭け金の単位・一度だけ（国の全体なし） | 90 | 6.5 | 0.53 / 0.20 | 0 |
| ＋三つとも（`p6d_weary2_dist` の 0–7） | 94 | 7.5 | 0.63 / 0.11 | 0.38 |

**読み**：

- **戦争の長さ**は賭け金の単位（1・2）がほぼ決める：戦争の年 38 → 73（64 メンバー）、項なし（90）と §13.21（38）の間。
  20 年を越える戦争は 0.10（項なし 0.22）。崩壊の講和が戻る（0.15）。どれも長さを見て選んだ値ではない（換算は §13.12 のもの）。
- **国の全体の割合**（4）は**ローマとサーサーン朝の釣り合い**を動かす。ローマの物の疲弊（`W_p`）が小さくなり（ローマの年の
  `ΔW` 0.073 → 0.032、占領と財政が `f` 倍）、`fitness` が下がらないので、ローマの軍は前より強く戦い続ける。R–P の講和で単位を
  得た側がローマ 311・サーサーン朝 291 に（前は 160 / 441）、ローマが 5 単位以下になるのは 630 年に 0.25（前は 0.44–0.58）、
  **サーサーン朝が 15 単位以下になる** のは 0.42（前は 0.08–0.17；8 メンバーの一つずつ外すでもこの項に伴う）。
  ローマの疲弊が地域の中の部分で測られていたことは、ローマを弱くする向きの偏りであった。いまの外部の兵力（U(10,000,
  40,000)、§15）と `field_share`（0.2）のもとで、全体のローマはサーサーン朝を地図から押し出しうる。これは境界の入力
  （外部の兵力）の大きさに強く依る結果で、合わせ込みはしない（所有者に報告）。
- **候補 3（財政の雑音）はまだ要りそう**：サーサーン朝の `ΔW` の 1/3 が財政で、占領のない年でも同じ大きさ（0.018/年）。
  ローマは `f` 倍で小さくなった（0.17）。賭け金の単位で効きは小さくなったが、物の疲弊（`fitness`・崩壊）には全量で入る。
- **候補 5（負けている側ほど疲れる）**：調査 §5.3 の意図のうち、まだ入っていない唯一の部分。いまは戦況は崩壊
  （`collapse_when_losing`）と信念の更新を通してだけ講和に入る。戦争の長さを直す目的では要らないが、上の §13.23 の 2 で
  Goemans の「負けている王は降りにくい」を外したので、戦況の向きを一つの形で入れるかは所有者の判断。

### 13.24 財政の疲れは野戦軍の費用、負けている側ほど疲れる（2026-12-17 の所有者の決定、実装と検証）

§13.22・§13.23 の候補 3・5 を入れた。どちらも `BorderModelParams` の param で既定は切。新しいシナリオ
`ModelledOnsetWearyFull`（`ModelledOnsetWearyStake` に二つを足したもの）だけが入れる。`ModelledOnset` は変えない。

1. **財政の疲れ**（`fiscal_field`、軍のモードだけ）：二つの案（平滑にした余りで測る／野戦軍の追加の費用だけを数える）から
   **野戦軍の追加の費用**を選んだ。理由：
   - モデルの兵（`min(穀物/費用, 0.01 × 人口)`、`polity.py`）は戦争で変わらない。前の項「兵の給与 ÷ 余り の平時からの変化」は、
     戦争の負担ではなく、収穫の揺れと、占領や戦争の圧力で失った余り（占領の項と重なる）だけを測っていた。余りを平滑にしても、
     残るのはこの重なった部分で、戦争の費用は現れない。
   - 調査 §4.2・§4.3：前近代の一年の戦争の財政の費用は、動員と補給（エデッサの軍のパン、Joshua ch. LXXVII）で、
     **投入した兵力に比例する**。
   - 形：戦争の年ごとに `w_fis · field_cost · a · L`（`a`：その年の野戦の割合 `army_share`、`L`：兵の給与 ÷ 余り）。
     （2026-12-17 の所有者の決定で、二つ以上の戦争では各戦争の分を足す：§13.25 の 6。）
     積もった差の正の部分ではなく、毎年の費用（負にならない）。比 `L` は地域の中の兵と余りの比で、国の全体でも同じ
     （§13.23 の `f` は掛けない）。`field_cost` = 1 は**仮置**（遠征は野戦の兵の一年の費用を倍にする：数百 km の陸の補給。
     文献の数値は見つからない、要確認）。
2. **負けている側ほど疲れる**（`losing_weariness` `β`、`war_weariness` が要る）：戦争ごとの疲れのその年の増え（財政の分を
   除く）を `1 + β max(0, −s)` 倍にする（`s`：その側の戦況、その年の疲れを足す前に全戦争で測る）。根拠：講和は戦況の悪化で
   来る（Weisiger 2016）、敗北の後のエリートの離反（590 年、628 年：調査 §4.3）。`β` = 1 は**仮置**（すべてを失った側は倍の
   速さで疲れる）、文献の数値はない。
   - **Goemans 2000 について**：「負けている指導者は降りにくい」は、この項（Weisiger の向き）とは**逆の向き**で、同じ一つの
     項では戻せない。調査 §4.3 の読み（590 年・628 年）は、二つを「王は持ちこたえ、敗北が離反と継承の危機を呼び、新しい王が
     講和する」とつなぐ。モデルでは、敗北で失った人口がストレスを上げ（`loss_stress`）、危機の年は `fitness` が半分になり、
     先の費用 `c`（`fitness` で割る）が倍になって範囲が開く。この経路はもとからある。§13.23 の 2 で外したのは払った費用への
     固執 `d` で、ここでは戻していない。

**ビット同一**（seed 0、200–700）：旧いモード 5 つは `p6d12` と全表が同じ。`ModelledOnset` と `ModelledOnsetWearyStake` は
それぞれ前の run（d633487、`p6d_weary2_dist`）と状態の表がすべて同じ（違いは onset の前線の長さの最後の桁だけ、§13.21）。

**検証**：`p6d_weary3_dist`（`ModelledOnsetWearyFull` の traced、64 メンバー、図 `p6d_weary3_dist_*.png`）。
`scripts/p6d_weary.py p6d_weary3_dist p6d_weary3`（内訳、`p6d_weary3_growth.png`）、`scripts/p6d_weary2.py p6d_weary3_terms
p6d_fix1_dist p6d_weary2_dist:stake p6d_weary3_dist:stake`（条件の中の `X_w`、`p6d_weary3_terms.png`）。300–630 年。

| 64 メンバー | `p6d_fix1_noweary`（いまの `ModelledOnset`） | `p6d_weary2_dist`（§13.23） | **`p6d_weary3_dist`（§13.24）** |
|---|---|---|---|
| R–P の戦争（中央値 [10–90 %]） | 9 [4.3–17] | 9 [4–18.7] | **11** [2–22] |
| R–P の戦争の年 | 90 [49–194] | 73 [26–154] | **33** [4–72] |
| 戦争の長さ（プール、10/25/50/75/90 %） | 1/2/9/18/26 | 1/1/5/12/20 | **1/1/3/5/7** |
| 10・20 年を越えて続く戦争 | 0.46・0.22 | 0.30・0.10 | **0.01・0** |
| 平和の長さ（プール） | 1/2/5/14/35 | 0/1/4/10/43 | 1/2/7/16/46 |
| R–P の講和：情報 / 費用 / 崩壊 / 疲れ / 上限 | 0.08 / 0.37 / 0.48 / 0 / 0.07 | 0.11 / 0.22 / 0.15 / 0.50 / 0.03 | **0.11 / 0.24 / 0.03 / 0.62 / 0** |
| ローマが 5 単位以下：500 / 600 / 630 | 0.34 / 0.56 / 0.58 | 0.16 / 0.20 / 0.25 | **0.11 / 0.13 / 0.14** |
| ローマが 630 年に単位なし | 0.42 | 0.13 | **0.02** |
| サーサーン朝が 15 単位以下：600 / 630 | 0.17 / 0.17 | 0.38 / 0.42 | **0.19 / 0.19** |
| R–P の講和で単位を得た側：ローマ / サーサーン朝（2026-12-17 の数え直しで同じ、§13.25 の 3） | 143 / 366 | 311 / 291 | 323 / 366 |
| Sasanian IoU 600（中央値 [10–90 %]） | 0.91 [0.01–0.93] | 0.89 [0.01–0.95] | 0.91 [0.02–0.97] |
| 内戦の死（中央値） | 980,000 | 480,000 | 400,000 |
| 戦争の死 300–630（中央値） | 1.90 M | 1.50 M | 1.04 M |

**疲れの増え**（戦争の年の平均 `ΔW`、内訳 死傷 / 占領 / 財政）：ローマ 0.111（0.12 / 0.10 / **0.78**）、サーサーン朝 0.119
（0.11 / 0.13 / **0.76**）。§13.23 ではローマ 0.032、サーサーン朝 0.044 で、財政の多くは雑音だった。野戦軍の費用は年に余りの
約 9 %（`a` 0.2 × `L` ≈ 0.45）で、どの戦争の年にも確実に入る。条件の中の `X_w`（賭け金の単位、疲れの大きい側の中央値）は
1・3・5 年目に 0.055・0.099・0.125（§13.23：0.016・0.029・0.044）。閉じるのに要る `X` は 0.11–0.14 で、3–5 年で届く。

**一つずつ外す**（8 メンバー、seed 0–7、`runs/p6d_weary2_abl`）：

| 8 メンバー | 戦争の年 | 長さの中央値 | 疲れ / 崩壊の講和 | ローマ ≤ 5・サーサーン朝 ≤ 15（630） |
|---|---|---|---|---|
| §13.23（`WearyStake`） | 94 | 7.5 | 0.63 / 0.11 | 0.50・0.38 |
| ＋負けの疲れだけ（野戦軍の費用なし） | 80 | 7 | 0.63 / 0.13 | 0.38・0.50 |
| ＋野戦軍の費用だけ（負けの疲れなし） | 32 | 2.5 | 0.65 / 0.02 | 0・0.13 |
| ＋両方（`WearyFull`、`p6d_weary3_dist` の 0–7） | 32 | 3 | 0.66 / 0 | 0.13・0.13 |

**読み**：

- **戦争を短くするのは野戦軍の費用**（候補 3）。負けの疲れ（候補 5）は長さをほとんど変えない（8 メンバーの揺れの中）。
  雑音を除いた財政の項は、§13.23 の財政（雑音）より 6–16 倍大きい：戦争の本当の年の費用が、前は測られていなかった。
- その大きさは `field_cost` = 1（仮置）に比例する。`L` と `a` はモデルの値。
- **二者の釣り合い**は §13.23 より戻った（ローマが 630 年に単位なし 0.02、ローマ ≤ 5 は 0.14、サーサーン朝 ≤ 15 は 0.19）。
  両側が早く講和するので、どちらも相手を地図から押し出さない。この割合も外部の兵力の事前に依る（model-description §15.3）。
- **残る構造の問い**：最初の年の隔たりは中央値 0.13（各側の要求 ≈ 0.6）。余りの一割ほどの正直な年の費用でも、賭け金の単位で
  3–5 年で閉じる。戦争の長さ（史実の 110–130 戦争年）を決めているのは、疲れの大きさより、信念と費用が作る隔たりの小ささ
  （情報の形の構造）である。疲れの係数を動かして長さを合わせることはしない。

**推奨**：`ModelledOnset` は `ModelledOnsetWearyFull` に切り替え**ない**（いまの、項なしのまま）。理由：戦争の長さが
§13.21 の項と同じ短さに戻り（33 戦争年、20 年を越える戦争なし）、その大きさが仮置の `field_cost` に乗る。三つの
修正（§13.23・§13.24）は param として残し、`ModelledOnsetWearyStake`・`ModelledOnsetWearyFull` で使える。疲れを講和の条件に
入れるかは、情報の形の隔たり（信念の偏りと雑音、費用の換算）を見直すときに一緒に決めるのがよい（G4 の後）。

### 13.25 実装レビューを受けた修正（2026-12-17）

外部の実装レビュー（`p2-space` 8b19f19）が見つけた誤りの修正。仕様は変えず、仕様と実装の食い違いを直す。以前の節の数値は
書き換えず、直した数値は各節に「（2026-12-17 訂正）」として並べる。

#### 1. 同じ年の講和が同じ単位を二度割譲しない

- **誤り**：`_treaties` は同じ年の講和をすべて同じ状態から計算し、`model_changes` が一つずつ適用していた。二つの講和が同じ
  単位を割譲すると後の講和が先の割譲を上書きし、持ち主が戦争の並びで変わった（E が一単位で W と R の両方と同じ年に講和：
  並びを逆にするとその単位は R から W に）。もう一つの並びの依存：各講和はその戦争の占領を消してから次の戦争の交渉に
  進んだので、後の戦争は先に講和した戦争の占領を「ほかの戦争の占領」とみなさず割譲できた。
- **規則**（`BorderModelParams.cession_priority`、`CESSION_PRIORITIES`）：
  1. 同じ年の講和はすべて、どの講和よりも前の状態と占領から条件を計算する（同時の講和）。各講和はほかの戦争の占領を
     割譲しない（その講和が決める）。
  2. 二つ以上の講和（または受け手）が同じ単位を割譲するなら、一つに決める。既定 `"possession"`：講和の時にその単位を
     **支配している受け手**、次に**先に始まった戦争**、戦争の名、受け手の id の順。`"older_war"`：支配を見ずに、始まりの順、
     名、id。どちらも戦争の並びに依らない。
  3. 落とした講和はその単位を割譲せず、原因 `ceded in another peace`（単位の数）を記す。割譲された単位はほかの講和の
     返還（`Release`）からも外す。
  4. 講和の事象（割譲の数）、請求 `C`、政体の消滅、表 `cessions` は、この確定した割譲から作る。各単位は一年に一度だけ割譲。
- **確定した移転の表** `cessions`（`TableSpec(("t", "war", "unit"))`、`table=True` のとき）：時、戦争、単位、`owner_before`、
  `owner_after`、条約の事象の id。持ち主が実際に変わる割譲だけを記す。
- **影響**：border model を使うモード（`Modelled*`）の結果が変わりうる（同じ年に二つの講和があるとき、ほかの戦争の占領が
  あるとき）。史実のモード（P6c、`HistoricalBorders`）は border model を使わず変わらない。`ModelledOnset` の seed 0（200–700）
  は 563 年まで 8b19f19 と同じで、564 年に分かれる：反乱国（561 年の離反）の 19 単位を、内戦の講和（サーサーン朝へ戻す）と
  反乱国–ローマの講和（ローマへ）の両方が割譲し、前は後の講和のローマが取っていた。いまは既定の規則で内戦の講和だけが割譲する。
  保存済みの `Modelled*` のアンサンブルは、いまのコードでは再現しない（数え方の訂正は 3）。

#### 2. 開始の年の境界の介入（§12.8、`docs/p4-engine.md` §2.4）

- **誤り**：エンジンは開始の時刻の介入を系の初期化の前に渡し、境界の系の初期化（`BorderSystem._initialize`）が受け取った
  変更と抑止を消していた。開始の年に指定した移転と抑止は、適用の記録だけ残って効かなかった。
- **修正**：開始の時刻の境界の介入は初期化の後、最初の系の実行の前に渡す（層と状態の介入はこれまでどおり初期化の前）。
  途中の年から始まる `HistoricalBorders` では、開始前の変更の追いつきの後に介入が効く。計画つきなら開始の時刻から計画を
  やり直す。同じ時刻の介入は渡した順。
- **影響**：境界の介入を使うシナリオもスクリプトもない。保存済みの結果は変わらない。

#### 3. 講和の割譲の数と移転した人口の集計

- **誤り**（`scripts/p6d_dist_analysis.py`）：各講和の単位を `border_change` の事象の地域欄から取っていたが、地域欄は触れた
  id の先頭 20 件（政体が先に並ぶ）だけで、それを全件とみなしていた。Arab の征服の hook には戦争だけを足し、移転を入れて
  いなかった（`post630` にも入る）。例：`p6d_weary3_dist` の seed 48 は 599 年にローマへ 30 単位（数えたのは 20）、633 年に
  ラシドゥーンへ 5 単位（0）。
- **修正**：border model が確定した移転を表 `cessions` にすべて残す（1 を見よ）。解析はこの表を読む。表のない保存済みの実行は、
  年ごとの持ち主の表と事象から移転を復元する（`reconstruct_cessions`）：その年に持ち主の変わった単位を、それを列挙する変更
  （講和か離反）か、地域欄が切り詰められた変更に配る。候補が二つ以上なら受け手（離反は反乱国・合流先、講和は両側）で絞る。
  それでも決まらない単位は「あいまい」として数える（`dist.json` の `cessions`）。`p6d_dist.py --numbers` で別名に書くので、
  元の `dist.json` と図は残る。
- **再実行は要らない**：復元はあいまいな単位を除いて正確で、あいまいな単位は下の表のとおり少ない（ラシドゥーンの戦争には 0）。
  年ごとの持ち主の表で決まらないのは、同じ年に同じ単位を説明できる変更が二つあるときだけである。

**数え直し（2026-12-17、保存済みの 64 メンバー、`<runs>/<tag>/dist-20261217-cessions.json`、図 `<tag>_20261217_*.png`）**：

| 64 メンバー | `p6d_dist` | `p6d_fix1_dist` | `p6d_fix1_noweary` | `p6d_weary2_dist` | `p6d_weary3_dist` |
|---|---|---|---|---|---|
| 630 年以降の講和で動いた単位：前 → 訂正 | 164 → **236** | 46 → **99** | 139 → **255** | 85 → **329** | 155 → **287** |
| そのうちラシドゥーンへ：前 → 訂正 | 142 → **214** | 41 → **94** | 118 → **234** | 83 → **327** | 125 → **257** |
| R–P の講和で単位を得た側：ローマ / サーサーン朝 / どちらでもない | 125 / 365 / 153（同じ） | 160 / 441 / 56（同じ） | 143 / 366 / 119（同じ） | 311 / 291 / 57（同じ） | 323 / 366 / 33（同じ） |
| R–P の講和の単位（300–630、10/25/50/75/90 %）：前 → 訂正 | 0/1/4/8/14（同じ） | 1/1/3/6/9（同じ） | 0/1/5/9/15（同じ） | 1/2/5/11/19 → 1/2/5/11/**20** | 1/1/3/6/13（同じ） |
| 何も動かない R–P の講和：前 → 訂正 | 0.229（同じ） | 0.084（同じ） | 0.169 → 0.172 | 0.083 → 0.086 | 0.046（同じ） |
| あいまいな単位（全期間、メンバー） / そのうち R–P の戦争（300–630） | 120（22）/ 42 | 26（3）/ 24 | 300（23）/ 134 | 171（20）/ 144 | 76（8）/ 48 |

- §13.21・§13.23・§13.24 の表の「R–P の講和で単位を得た側」は、数え直しでも変わらない。
- 630 年以降の数が大きく変わったのは、ほとんど Arab の征服の講和の移転を数えていなかったため。`p6-distributions.md` §9 も直した。
- これらは修正の前のモデル（同じ年の二重の割譲がありうる）の記述である。

#### 4. 単位の編集と首都（§13.21）

- **誤り**：首都の単位を併合（`MergeUnits`）・分割・付け替えで消すと、首都が消えた単位を指したままになり、
  `_update_capitals` が `KeyError` で止まった（首都なしでは成功）。
- **修正**：首都を決めた時にその単位の中の一点（`representative_point`）を覚え、年のモデルの変更の前に、消えた単位を指す
  首都（と失った首都 `_seat_was`）を、その点を含むいまの単位に付け替える（無ければ首都なし、次に最も人口の多い単位）。
- **影響**：border model の中で単位を編集するのは介入だけで、どのシナリオも使わない。保存済みの結果は変わらない。

#### 5. 分岐の年（`ModelledOnset(branch=...)`）

- **誤り**：`ModelledOnset.border_params` はローマの入口の単位と gateway の年をクラスの分岐（300 年）から取っていた。
  600 年に分岐しても、ローマは 300 年の 37 単位から 300 年に入った（600 年の年表では 45 単位）。
- **修正**：インスタンスの分岐（`until`）を使う。既定の 300 年では同じ値なので、保存済みの結果は変わらない。
- **残る点**（変えていない）：`ROME_PERSIA_BEFORE`（onset の対抗 `R` の初期値）は 300 年より前の戦争だけで、分岐を遅らせても
  300–分岐の戦争を足さない。遅い分岐を使うときのシナリオのデータの問題。

#### 6. 野戦軍の費用は投入した兵力の総量に比例（2026-12-17 の所有者の決定、§13.24 の 1 の解釈）

- **食い違い**：§13.24 は「投入した兵力に比例する費用」としたが、実装は国の全体に一戦線分（`army_share`、一つの戦線の割合）
  だけを計上し、それを戦争の数で分けて各戦争の疲れに入れていた。二つの戦線では、`field_share` = 0.2 で投入の合計が 0.2 から
  0.4 になっても負担は同じ、`field_share` = 1 では合計が 1 のままでも負担が半分になった。
- **決定**：投入した兵力の総量に比例させる。
  - 各戦争の費用は、その戦争の軍（`army_share`）から一度だけ：`field_cost · a_w · L`。
  - 国の負担（表 `war_exhaustion` の `burden`、国の疲れ `W`）は、両側が生きている戦争についての和。
  - 各戦争の疲れ `W_w` には、その戦争の費用をそのまま一度だけ足す（ほかの戦争と分けない）。
- **影響**：`fiscal_field=True` のシナリオ（`ModelledOnsetWearyFull`）で二つ以上の戦争を同時に戦う年だけ。`ModelledOnset`
  （`fiscal_field` 切）は計算の順まで同じ。

#### 7. ビット同一の確認（2026-12-17）

8b19f19 と修正後のコードで同じ実行を走らせ、表・事象・スナップショットを比べた（`run.json` は新しい項目 `inputs`・`code`・
`settings`・`files`・`mesh.fingerprint` と計測時間だけが違う）：

- **史実（P6c）**、seed 1、200–700：全表と事象がバイト単位で同じ。保存済みの `runs/p6c/historical` とも同じ。
- **P4** `Baseline`・`Drought`、seed 1、200–700：全表・事象・スナップショット・グラフの作り直し（`graph_builds`）が同じ。
- **`ModelledOnset`**、seed 0：1 のとおり 564 年から違う（6 の財政の変更は `fiscal_field` 切では計算の順まで同じ）。

#### 8. `ModelledOnsetWearyFull` の再実行（`p6d_weary4_dist`、2026-12-17）

1（同じ年の二重の割譲）と 6（野戦軍の費用は投入の総量）の後の `ModelledOnsetWearyFull`（traced）、64 メンバー、新しい
ディレクトリ `runs/p6d_weary4_dist`（`scripts/p6d_dist.py --tag p6d_weary4_dist --scenario ModelledOnsetWearyFullTraced`、
図 `p6d_weary4_dist_*.png`）。8 workers で 2527 秒（別の作業のアンサンブルと機械を分け合った。単独では約 33 分）。移転は表
`cessions` から数える（あいまい 0）。300–630 年。`p6d_weary3_dist` の列は 3 の数え直しの値。

| 64 メンバー | `p6d_weary3_dist`（§13.24、修正の前） | **`p6d_weary4_dist`（1・6 の後）** |
|---|---|---|
| R–P の戦争（中央値 [10–90 %]） | 11 [2–22] | 11 [2–21] |
| R–P の戦争の年 | 33 [4.3–72] | 32 [4–69] |
| 戦争の長さの中央値（メンバーの中央値） | 3 | 2.5 |
| R–P の講和：情報 / 費用 / 崩壊 / 疲れ | 0.11 / 0.24 / 0.03 / 0.62 | 0.09 / 0.29 / 0.02 / 0.59 |
| ローマが 5 単位以下：500 / 600 / 630 | 0.11 / 0.13 / 0.14 | 0.06 / 0.09 / 0.11 |
| サーサーン朝が 15 単位以下：600 / 630 | 0.19 / 0.19 | 0.14 / 0.22 |
| R–P の講和で単位を得た側：ローマ / サーサーン朝 / どちらでもない | 323 / 366 / 33 | 337 / 352 / 42 |
| R–P の講和の単位（10/25/50/75/90 %） | 1/1/3/6/13 | 1/1/3/6/11 |
| 630 年以降の講和で動いた単位（ラシドゥーンへ） | 287（257） | 369（353） |
| Sasanian IoU 600（中央値） | 0.91 | 0.92 |

- 二つの講和が同じ単位を割譲しようとした講和は 14 メンバーで 22、落とした単位は 77（原因 `ceded in another peace`）。
- 分布の形は §13.24 と同じ幅の中（8 メンバーの中央値の揺れは戦争の数で約 21 %、`p6-distributions.md` §7）。二つ以上の戦争を
  同時に戦う年の財政の疲れは増えたが、戦争の長さはほとんど変わらない。`ModelledOnset`（既定）は 1 だけが効く。その 64 メンバーは
  再実行していない。

### 13.26 二度目の実装レビューを受けた修正（2026-12-17）

外部の実装レビュー（`p2-space` d4e73fb）が見つけた誤りのうち、境界のモデルの三つ（1–3）。仕様は変えず、仕様と実装の
食い違いを直す（新しい param は作らず、既定で直す）。以前の節の数値は書き換えない。残りの二つ（全球の入力のキャッシュ、
G6 の診断の集計）と、直した後の距離の直しの読み直しは `docs/g6-expansion-diagnosis.md` §13。回帰テストは
`tests/systems/test_border_model.py` の末尾（レビューの再現 5 件を移したもの）と `tests/scenarios/test_world_inputs.py`。

#### 1. 当事国が消えた戦争は境界のモデルでも止まる

- **食い違い**：§12.6 の 5（と `docs/war-onset-survey.md` §6.2）は、戦争の片方が政体でなくなったらその戦争は止まるとする。
  戦争の系（`WarSystem._stop_if_side_gone`）は止めて `war_stopped` を出し被害を止めたが、境界のモデルは名目上の終期まで
  その戦争を有効とみなしていた：onset の弱さ（二つ目の前線、`1 − 1/(1 + n)`）と対の「戦争中」に数え、消滅の後は早い講和を
  判定しないので、名目上の終期に講和（と休戦）が生じた。レビューの 3 政体の例で停止の翌年の弱さは 0.0442 のはずが 0.5442
  （上限にかからなければ開戦の危険率が √2 倍）。
- **修正**（`BorderModel._stop_wars`、`_losses`）：境界のモデルが、各年の変更（外部政体の登場の後、講和・遠征・離反と
  それによる消滅の後）ごとに、有効な戦争で片方が政体でないものを**その年に止める**。止めた戦争は戦争の索引から外れ
  （講和・休戦・開戦の弱さ・対の「戦争中」のどれにも数えない）、終わりの時刻を `wars_ended` に入れる：戦争の系と交易は
  同じ年に止める（終わりの時刻を共有）。事象 `war_stopped` は境界の系が出す（要約は戦争の系と同じ形、原因に消えた側と
  「`… ended in <年>`」、名目上の終期）。その戦争の占領が残っていれば持ち主に戻す（`Release`、操作 `stop`）。
  境界のモデルがない史実のモードは、これまでどおり戦争の系が止める。
- **分析**：`scripts/g6_run.py`・`scripts/g6_diag.py` は戦争の終わりを停止の時刻にする（終わり方 `stopped`、停止の理由を
  `Spell.stop`・`War.stopped` に）。修正の前の保存済みの実行も、停止の後の講和を数えない。

#### 2. 支配を変えた年から保持の年数を数える（`supply_integration`）

- **食い違い**：`docs/g6-expansion-diagnosis.md` §11.3 は、新たに得た単位の容量を保持の年数 `a` で `κ = 1 − e^{−a/τ_I}` と
  する。実装は支配の開始年を年の初め（予約済みの変更の後、モデルの変更の前）に一度だけ記録したので、モデル自身の講和・
  遠征・離反で得た単位は**翌年**に記録され、翌年も `κ = 0` だった（1 年遅れ）。レビューの例で 1 年に割譲した単位の 2 年の
  補給の費用は 51,180（期待 32,388 は 3 年）。既存のテスト（§11 の）は年の初めに処理する予約済みの移転を使い、検出しなかった。
- **修正**：モデルの変更（外部政体、講和、消滅、停止の返還、遠征、離反）を適用するたびに、その年を支配の開始として記録する。
  支配者が変わらない変更（占領から同じ支配者への正式の割譲）は経過年数をそのまま保つ（これまでどおり）。分岐の年に持つ
  単位は統合済み（所有者の決定 A）のまま。同じ年に失って取り戻した単位は 0 から数え直す（§11.3 の規則どおり）。
- **影響**：`supply_integration` は `WorldModelled` だけで入（地域は切）なので、地域のモードは変わらない。

#### 3. 最後の占領地を返した政体も消える

- **食い違い**：§5.2 は単位を一つも支配せず占領もしていない政体を消すとする。実装（`_ended`）は**その年の講和で割譲した
  旧所有者**だけを候補にした。領土を失っても他国の土地を占領中なら残り、その後に占領地を返しても（講和の返還、モデル内の
  奪還）候補に上がらなかった。保存済みの `g6-dist-ab` で 2 政体、延べ 313 政体年が領土・占領地ゼロのまま残り、継承の危機が
  起き続けた。
- **修正**：変更（講和、遠征、離反、停止の返還）の前に持ち主か支配者として単位を持ち、後に何も持たない政体（外部の政体を
  除く）を消す（`EndPolity`、`polity_ended`。講和のときは原因にその年の講和）。旧所有者の規則はこの特別の場合。消えた
  政体の戦争は 1 で止まる。

#### 4. 影響とビット同一の確認（2026-12-17）

`scripts/g4_identity.py`、新しいディレクトリ `runs/g6v-rev`（P4 `Baseline` seed 1、p6d12 `Modelled` seed 0、P6c `Historical`
seed 1）、`runs/g6v-rev-h0`（`ModelledOnset` seed 0、両側 `PYTHONHASHSEED=0`）、`runs/g6v-rev-g5`（G5）：

- **P4、P6c、p6d12 `Modelled`**：`runs/g6v-dist` と**同じ**（全ての表・事象・スナップショット・`run.json`）。`Modelled` の
  seed 0 には停止した戦争も、占領だけで残る政体もない。
- **G5 `WorldHistorical`** seed 0（0–200）：d4e73fb の `git archive` の写しと新しいコードで**同じ**（`runs/g6v-rev-g5/old`・`new`）。
- **`ModelledOnset`（地域）は変わる**：seed 0 で、374 年に反乱国（369 年の離反）が消え、その対ローマの戦争（370 年開始、
  名目上の終期 400 年）が止まる。前は 400 年まで続くとみなし、ローマの開戦の弱さに二つ目の前線として数え（380 年から
  危険率が違う：例 ローマ–サーサーン朝 0.150 → 0.140、弱さ 1.0 → 0.9）、400 年に講和の事象があった。鍵つきの乱数は同じで、
  始まるかどうかが初めて変わるのは 555 年のローマ–サーサーン朝の開戦、持ち主は 556 年から分かれる。`war_stopped` の事象は
  境界の系から出るようになった（374・547 年、新たに 639 年の内戦）。64 メンバーの地域のアンサンブル（`p6d_dist2` など）は
  再実行していない（所有者の判断）。保存済みのものはいまのコードでは再現しない。
- **`WorldModelled`（G6）**：1–3 のすべてが効く。直した後の 16 メンバーは `docs/g6-expansion-diagnosis.md` §13。

### 13.27 再開にも陸の接触が要る（2026-12-18 の所有者の決定、仕様の穴の修正）

`docs/evaluation-criteria.md` の Z-2（軍事的な到達可能性。今は属国を含む陣営どうしの陸の接触で近似）と §6 の 3 の決定。
開戦（§13.16）は接する「頭」の組だけを候補にするが、再開（§13.15）は対がまだ接するかを見なかった（2026-12-18 のレビューの 1、
`docs/evaluation-results.md` §4：保存済みの全球の実行で再開の 1〜2 割、地域で 17〜21 件）。仕様の穴として、全モード（地域・
全球）で既定で直す（新しい param は作らない）。以前の節の数値は書き換えない。

#### 1. 直し（`BorderModel._renewals`、`_contacts`、`_contact`）

- 休戦の判定の年に、二つの側の陣営（`_heads`：従属国の頭は宗主。開戦と同じ）が陸で接するかを見る。接するとは、開戦の候補と
  同じ `_frontiers` で二つの頭の境の長さが正であること（入口の政体が単位を持たない間は、入口の単位の境。外部の政体と入口の扱い
  は変えない）。
- **接しない年は引かない**。休戦は残り、記録（講和の年、力の比、未決の割合）と時間の減衰 `exp(−年/τ)` はそのまま進む。後に
  接すれば、その年に引く。二つの側が同じ頭（例：一方が他方の従属国になった）のときも引かない。
- 引きの鍵（`"renewal", root, a, b, 年`）は変えないので、接する年の引きは直しの前と同じ数。年の頭と境は一度だけ計算し、
  再開と開戦で共有する（`_contacts`。開戦の計算は同じ）。
- **判定の時点の接触の記録**：`land`（二つの側の単位が直に接する。入口の政体は、その入口の単位を相手が持つ）、`vassal`（従属国を
  通じてだけ接する）、`none`、`same camp`。開戦と再開の出来事の原因 `contact`、表 `war_onset` の列 `contact`、新しい表
  `war_renewal`（休戦の判定ごとに 1 行：側、元の戦争、講和の年、接触、危険率、引き、始まったか。接触が無ければ危険率と引きは
  NaN）。評価の Z-2 はこの記録を読む（`scripts/criteria.py` の `no_contact`。記録の無い古い実行は前年末の地図からの再構成）。
- 試験：`tests/systems/test_border_model.py`（接しなくなった休戦は引かれず残る、接する年の引きは鍵つきの数と同じ、陣営の接触の
  4 種、開戦の行の接触）、`tests/scenarios/test_criteria.py`（Z-2 が記録を優先する）。

#### 2. 影響とビット同一の確認（2026-12-18）

`scripts/g4_identity.py`、新しいディレクトリ `runs/g6v-ren`（P4 `Baseline` seed 1、p6d12 `Modelled` seed 0、P6c `Historical`
seed 1）、`runs/g6v-ren-h0`（`ModelledOnset` seed 0、両側 `PYTHONHASHSEED=0`）、`runs/g5v-ren-new`・`g5v-ren-old`（G5）：

- **P4、P6c**：`runs/g6v-herd2` と**同じ**（全ての表・事象・`run.json`）。境界のモデルを使わない。
- **G5 `WorldHistorical`** seed 0（0–200）：194e792 の `git archive` の写し（`runs/g5v-ren-old`）と新しいコード（`runs/g5v-ren-new`）
  で**同じ**。`runs/g5v-herd2-new` とも同じ。
- **`ModelledOnset`** seed 0：**動きは同じ**（全ての表の値。持ち主・支配者・政体・人口・戦争・講和）。違うのは記録だけ：出来事の
  原因 `contact`、`war_onset` の列 `contact`（756 行すべて `land`）、新しい表 `war_renewal`（446 行：`land` 336、`none` 110。
  始まった再開 2 件はどちらも `land`）。この seed では、接触の無い年の引きが当たったことが一度も無い。接触の無い判定は 640 年
  以降のラーシドゥーン–サーサーン朝（サーサーン朝は 2 単位だけで接しない）と、652–700 年のローマ–サーサーン朝で、どれも 630 年の後。
- **p6d12 `Modelled`** seed 0：**640 年から分かれる**。直しの前は、ラーシドゥーンとサーサーン朝の「Arab conquest」の休戦
  （636 年の講和）が 640 年に再開した。両陣営は 637 年から接していない（記録は `none`）ので、直した後はこの再開が無い。最初に
  違うのは 640 年の出来事・`war_exhaustion`・`cohesion`、642 年の割譲、652 年の持ち主・政体・人口、660 年から都市と交易。
  300–630 年（地域の評価の期間）は同じ。
- **`WorldModelled`（G6）**：16 メンバー（`runs/g6-ren-ab`・`g6-ren-herd`）を直しの前（`g6-rev-ab`・`g6-herd`）と同じ seed で
  比べると、持ち主の地図が 200 年まで同じメンバーは 12/16（どちらも）、戦争と講和の並びが同じのは 4 と 6。地図が最初に分かれるのは
  12〜148 年。休戦の判定の 16 %（ab）が接触なしで見送られ、再開は 195 → 163（ab）、189 → 158（herd）。
- **地域の 64 メンバー**（`runs/p6d_dist4` 対 `p6d_dist3`）：戦争と講和の並びが分かれるのは 14/64 メンバー（最初の違いはどれも
  dist3 の接触の無い再開）、持ち主の地図は 9（8 つは 630 年まで）。再開 294 → 261。L-1〜L-5 の値と判定は変わらない。
- 評価（Z-2 は全部の新しい実行で合）と細かい数は `docs/evaluation-results.md` §9〜§13。

### 13.8 早い講和の危険率の形（差し替え可能、2026-12-14 の決定）

`BorderModelParams.peace_hazard_form` は `PEACE_HAZARDS`（名前 → `PeaceTerms` の関数）の名前。今は `"product"`
（`h = h_peace u_A u_B`）だけ。(2)・(4) が戦況と疲弊の変わり方を変えるので、形は (4) の後に決める。文献の候補：

- **期間に依る危険率**：戦争の長さの生存分析：Bennett & Stam 1996 は共変量を入れると期間依存なし、
  Slantchev 2004（"How Initiators End Their Wars"）は生の危険率が下がる（対数ロジスティック、γ = 0.756）とした（2026-12-15 に訂正）。`h = h_peace (k/θ)(t/θ)^{k−1} · g(u_A, u_B)`
  （`k` < 1 なら初めに終わりやすく、長引いた戦争は長く続く）。
- **休戦と再開**：争点を残した講和（状況維持・小さな割譲）は再戦の危険を残す（Werner 1999、AJPS 43；Fortna 2004、
  *Peace Time*）。講和の後、`|s|` が小さく両者の要求の差が残るとき、一定の期間に同じ二者の戦争を再開する危険率を置く。
  史実の 337–363 年や 540–562 年の戦争の「休戦を挟む長い戦争」はこの形に近い。
- **情報の更新**：戦場の結果で相手の強さの見積もりが収束するまで講和しない（Slantchev 2003）。戦況の変化が小さくなったら
  危険率が上がる形。

**所有者の決定（2026-12-14）：情報の収束**（Slantchev 2003；Filson & Werner 2002；Smith & Stam 2004；Wagner 2000）。
`peace_hazard_form = "information"`（`information_hazard`）。`"product"` は残す。

- **信念**：戦争ごとに、両側が「側 a が一つの戦い（会戦・攻囲）に勝つ確率」についての信念を Beta 分布で持つ。戦争の最初の年
  （両側がそろった年）に、両側の全兵力（疲れと危機を掛けた `military_strength` と `external_strength`、従属国を含む）の
  競争関数 `π_0` の対数オッズを、各側が自分の側へ `belief_bias`（0.5、楽観：Blainey 1973、Johnson 2004、要確認）ずらし、
  標準偏差 `belief_noise`（0.5、要確認）の誤差を加える（鍵つきの引き `("belief", 戦争, 側)`）。重みは `belief_weight`
  （`n_0` = 2 戦ぶん、要確認）。
- **信号**：会戦（重み 1）と要塞の陥落（`siege_signal` = 1、要確認）。両側が同じ結果を見て、勝った側の数を足す（Beta の更新）。
  両側の期待 `E_a`・`E_b`（ともに「a の勝つ確率」）の差は `|α_a − α_b| / (n_0 + n)` で、信号ごとに必ず縮む。軍が接しない年
  （休み、lull）には何も学ばない：休戦は講和なしの「休み」として表れる。軍なしのモードでは信号は要塞の陥落だけ。
- **交渉の範囲**（§13.12 で改めた）：側 a は `E_a − c_a + d_a` 以上の取り分なら受け、側 b は `E_b + c_b − d_b` まで与える
  （Fearon 1995）。`c` はもう一年戦う見込みの費用、`d` は払った費用が要求を上げる分で、どちらも賭け金の単位（§13.12）。
  範囲があればその年に `h_peace`（1）の危険率で講和、そうでなければ 0。`x_collapse` の崩壊はそのまま優先する。
  （最初の版は `c` を積もった疲弊 `X` としたが、検証を通らなかった：§13.11。）
  賭け金には評判を加える（側ごとの `V`、§13.13）。
- **合意**：範囲の中点 `x* = ½[(E_a − c_a + d_a) + (E_b + c_b − d_b)]`（[0, 1] に切る）を側 a の取り分とし、戦況
  `s = 2x* − 1` が §13.2 の割譲を決める（0.5 = 現状維持）。フックの終わりで範囲が空でも同じ中点。勝敗だけ史実のモードでは
  勝者は史実、割譲の大きさが `|s|`。条約の原因に `settlement`・両側の信念・費用・払った費用・信号の数。表 `war_beliefs`。
- P6d の型（疲弊も結束もない）では早い講和がないので、この形は何もしない（P6d はビット同一）。
