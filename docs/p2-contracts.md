# P2 契約（インターフェース仕様）

P2（有限要素メッシュ上の場、スプライン地物レイヤ、作用、経路）の実装者向けの仕様書。
コードの docstring と合わせて、実装者が受け取る唯一の説明書になる。docstring と食い違う場合は
docstring を正とし、このファイルを直す。要件は `docs/requirements.md`、計画は `docs/plan.md`。

- 状態の凡例：**実装済**＝契約担当が実装とテストまで終えた（変更しない）。**実装済・<担当>**＝骨格を担当者が
  埋め、統合で確認した（P2 の時点で骨格は残っていない）。**骨格**＝シグネチャと docstring だけがあり、本体は
  `raise NotImplementedError`。担当者が本体を埋める。
- 骨格のシグネチャ・型・例外・意味論は契約である。変えたいときは担当者だけで決めず、
  このファイルを直してから変える（他の担当者がそれに依存しているため）。
  非公開のヘルパー（`_` で始まる関数や属性）は自由に足してよい。

## 1. 共通の約束

### 座標と単位
- 空間計算はすべて**平面投影座標・メートル**（x が東、y が北）。点の配列は `(n, 2)` の
  `float64`（`eranshahr.layers.base.Points`）。経緯度は投影の入口と出口（`space.projection`）でしか扱わない。
- 面積は m²、長さは m。場の積分の単位は「場の単位 × m²」、勾配は「場の単位 / m」。
- 許容誤差 `tol` はメートル。意味は「真の曲線と、その代わりに使う折れ線との最大距離」。
  地物レイヤは構築時に `tol` を必須引数で受け取り（既定値なし）、**すべての問い合わせ（幾何・面積・
  点の所属・積分）をその `tol` で折れ線化して行う**。位相の不変条件（交差なし・重なりなし・面が領域を
  敷き詰める）はその `tol` でだけ検証されているため、別の `tol` を指定する口は設けない。
  `Region.polygon(tol=None)` の `tol` は、検証済みの `tol` を持たない曲線領域向けのヒントで、
  `None` なら領域が決める（多角形の領域と地物の領域は無視する）。
  `mesh.fields.default_tol(mesh)`（辺長の中央値 × 0.01）は地物レイヤの `tol` を選ぶときの目安。
- 曲線の折れ線化には浮動小数点の下限がある：`tol < 64 × eps × max|座標|`（1.2e6 m で約 2e-8 m）は
  `ValueError`。頂点数が `MAX_POLYLINE_VERTICES`（2²²）を超える場合も `ValueError`。
- 時刻は天文年の `float`（P1 の `core.time`）。

### 不変性・決定性・例外
- データ型は不変（frozen dataclass、配列は `setflags(write=False)`）。編集は新しい値を返す。
  配列を持つ型は `eq=False`（同一性で比較・ハッシュ）なので、`Mesh` などをキャッシュのキーにできる。
- 乱数・時計・`uuid4`・集合の反復順・辞書の挿入順に依存した結果を作らない。
  ID と出力順は入力だけで決まる（並べ替えるときは ID や添字の昇順）。
- 位相を壊す編集は `features.topology.TopologyError` を送出し、元のレイヤは変わらない。
  入力値の誤りは `ValueError`、未知の ID は `KeyError`。

### import の層（循環を避けるため、下から上へだけ import する）
```
core, layers（layers.names を含む）
  └ features.spline, features.ids, plugins, space.projection
      └ mesh.spec
          └ features.base（mesh/routing は TYPE_CHECKING でのみ参照）
              └ features.cut, features.topology
                  └ mesh.fields（Region は TYPE_CHECKING）
                      └ mesh.backend, mesh.builtin, mesh.io, mesh.assembly, mesh.project
                      └ space.routing（NetworkLayer は TYPE_CHECKING）
                          └ features.partition, features.area, features.network
                              └ features.river（NetworkLayer を包む）
                                  └ features.irrigation、space.cost（P4）
                                      └ state（world, variables, polity）
                                          └ engine（events, system, scheduler, interventions, output, simulation, build）
                                              └ systems、analysis（P4）
```
`data` は `features`・`space` の上にあり、`data.cities`（P4）は `features.area` を使う。`scenario.dsl` は engine の型を
TYPE_CHECKING でだけ参照する。
例外：`layers.base.Layer.integrate` は関数の中で `mesh.fields` を遅延 import する。
`features.base` の組み込みの種類のファクトリ（`partition_kind` など）も各モジュールを関数の中で import する。
`mesh/__init__.py` と `features/__init__.py` は依存の少ない型だけを再公開する。
`__init__.py` は契約担当の持ち物なので、実装者は編集しない。

### 型検査
`mypy --strict`。shapely / scipy / skfem / meshio / gmsh は型情報がないため
`pyproject.toml` で `ignore_missing_imports` にしてある（値は `Any` になる）。
shapely の幾何を返す関数の注釈は `Any` とし、docstring に具体的な型（`Polygon` など）を書く。

## 2. モジュール別の仕様

### `eranshahr.plugins`（実装済）
entry points によるプラグインの発見と、プロセス内での登録。グループは 5 つ：

| 定数 | グループ名 | ファクトリが返すもの |
|---|---|---|
| `MESH_BACKENDS` | `eranshahr.mesh_backends` | `MeshBackend` |
| `EFFECTS` | `eranshahr.effects` | `Effect` |
| `FEATURES` | `eranshahr.features` | `FeatureKind`（種類名とレイヤのクラス。`features.base`） |
| `DATASOURCES` | `eranshahr.datasources` | `DataSource`（`eranshahr.data.source`。P3 で定めた。`docs/p3-data.md`） |
| `SYSTEMS` | `eranshahr.systems` | `System`（`eranshahr.engine.system`。P4 で定めた。`docs/p4-engine.md`） |

- プラグインは「名前 → 引数なしのファクトリ（関数かクラス）」。entry point の値はファクトリを指す。
- 解決の順：プロセス内登録（`register`）→ インストール済みの配布物の entry point → 本体の組み込み
  （`_BUILTINS`：`builtin` メッシュ backend、`roads`/`rivers` 作用、`partition`/`area`/`network`/`river` の地物の種類。
  モジュールは遅延 import）。
- 型の確認はグループごとの入口が行う：`mesh.backend.get_backend`、`features.base.load_effects`、
  `features.base.feature_kind`（期待した型でなければ `TypeError`）。
- 同じ名前を複数の配布物が（または配布物と組み込みが）提供すると、引いた時点で `PluginError`（曖昧）。
  プロセス内登録で既存の名前を覆うには `replace=True` が要る。
- API：`names(group)`、`describe(group) -> PluginInfo`（出所の診断）、`factory(group, name)`、
  `create(group, name)`（毎回ファクトリを呼ぶ。キャッシュしない）、`register`、`unregister`、
  `registered(...)`（with 文の間だけ登録するコンテキストマネージャ。テスト用）。

### `eranshahr.space.projection`（実装済）
- `Projection`（Protocol）：`crs: str`（PROJ 定義）、`forward(lonlat) -> (n,2) m`、`inverse(xy) -> (n,2) 度`。
  経緯度は常に (lon, lat) の順、WGS 84。
- `ProjProjection(definition)`：投影座標系でメートル単位の任意の PROJ 定義から作る（そうでなければ `ValueError`）。
- `laea(lon_0, lat_0)`：WGS 84 楕円体上の LAEA。中心が (0, 0)。面積は厳密（テストで測地線面積と 1e-6 で一致）。
- `sasanian_laea()`：`SASANIAN_CENTER = (50, 33)` 中心の LAEA（キャッシュ済みの単一インスタンス）。
  検証地域は `SASANIAN_LONLAT_BOUNDS = (38, 25, 62, 40)`。
- `lonlat_box(projection, bounds, points_per_side=64)`：経緯度の矩形を投影した CCW のリング
  （辺を細分してある）。`MeshSpec` の領域にそのまま使える。

### `eranshahr.layers.names`（P2d で追加）
標準の層名と単位。作用・系・データの読み込みは `LayerSet` の層を名前で引くので、同じ量は同じ名前・同じ単位で置く
（P2c の書きにくさ 2 への対応）。`LayerName(name, unit, description)`（frozen。`str()` は名前）、定数、`STANDARD_LAYERS`
（名前 → `LayerName`、名前順）、`standard_layer(name)`（無ければ既知の名前を添えた `KeyError`）。`eranshahr.layers` から
`LayerName` と `standard_layer` を再公開する。単位は SI の単位文字列（UDUNITS 風）。年あたりの量は秒ではなく `yr`（ユリウス年）で、
水の `kg m-2 yr-1` は mm/yr と同じ数値。密度は m² あたりなので、領域で積分すると総量になる。

| 定数 | 名前 | 単位 | 意味 |
|---|---|---|---|
| `ELEVATION` | `elevation` | `m` | 平均海面からの地表の高さ |
| `PRECIPITATION` | `precipitation` | `kg m-2 yr-1` | 年降水量（= mm/yr） |
| `TEMPERATURE` | `temperature` | `degC` | 年平均の地上気温。古気候データと作物の閾値が °C で与えられるためケルビンにしない |
| `LAND_FRACTION` | `land_fraction` | `1` | 陸の割合（1 陸、0 開水面） |
| `WATER_DEPTH` | `water_depth` | `m` | 開水面（海・湖）の水の部分の平均水深＝水面高 − 底の標高。水のない所は 0（P4.1） |
| `SEA_LEVEL` | `sea_level` | `m` | 標高の基準（現代の平均海面）からの海面の高さ。今日は 0（P4.1。P7 の海面変動も同じ層） |
| `WATER_AVAILABILITY` | `water_availability` | `kg m-2 yr-1` | 面積・年あたりの利用可能な更新性の水（天水と河川・灌漑の供給）を水深で（= mm/yr）。ダムの例が書き換える |
| `SOIL_FERTILITY` | `soil_fertility` | `1` | 相対的な土壌の肥沃度（基準の土壌が 1、不毛が 0） |
| `MOVEMENT_COST` | `movement_cost` | `cost m-1` | 地形を 1 m 進む費用。経路の費用の単位（時間・日数・価格などシナリオが決める）による。`RoutingGraph.from_mesh` の費用場、道路の `cost_factor`、河川の渡河費用は同じ単位 |
| `POPULATION_DENSITY` | `population_density` | `m-2` | 1 m² あたりの人数（積分すると人数） |
| `CROP_YIELD` | `crop_yield` | `kg m-2 yr-1` | 面積・年あたりの主穀の収穫量（穀物換算。積分すると kg/yr）。水路の例が書き換える |

コアと例は該当する量にこの定数を使う（ダムの例の既定は `ELEVATION`・`WATER_AVAILABILITY`、水路の例は `CROP_YIELD`）。
表にない層は自由な名前でよい（湖の水位は `lake_level.<湖の名前>`、m）。

**派生層（P4.1、`eranshahr.layers.derived.DerivedLayer`）**：同じ `LayerSet` の他の層（`inputs`、名前）から計算する層。
`LayerSet` は作られるたびに自分の持つ派生層を自分に**束縛**するので、派生層は常に自分の集合の入力を読む：
`layers.override("sea_level", ...)` が返す集合では、海面から作った `land_fraction` は上書きされた海面を見る。束縛は写しを返し元を変えない。
集合にない派生層の `sample` は `ValueError`、入力がなければ `KeyError`。派生層そのものを上書きした層（`OverriddenLayer`）は
取り出した時の集合に束縛されたままの普通の層で、再束縛されない（入力を上書きするか、派生層を最後に上書きする）。
派生層の出所は点ごとに入力の出所を受け継ぐ：水域の `land_fraction`・`water_depth` は、水のある点ではその水域の水位の層の
履歴（上書き・介入を含む）の後にモデルの出所、乾いた陸の点ではモデルの出所だけ（`Sample` の点ごとの添字）。

### `eranshahr.mesh.spec`（実装済）
backend との境界になるデータ型。**メッシュは海も含む**。海陸は場であってメッシュの性質ではない。

`ConstraintCurve(tag, points, closed=False)`：メッシュの辺として埋め込む曲線（海岸、河川、山稜）。
自己交差は不可。タグ `"boundary"` は予約。

`MeshSpec(outer, holes=(), constraints=(), size=1.0, min_size=None, max_size=None, crs=None)`
- `outer` は CCW に、`holes` は CW に正規化して保持する。閉じる点は省いてよく、連続する重複頂点は除く。
  領域は有効な多角形で、リングどうし（外周と穴、穴と穴）は接してもいけない。
- 最小の特徴：`feature_tol = FEATURE_REL_TOL(1e-3) × min_size`。リングと制約曲線の頂点は、自分が端点でない
  どの線分からも `feature_tol` 以上離れ、どの線分も `feature_tol` 以上の長さを持つこと（頂点を厳密に共有するのは可）。
  境界のすぐ脇で終わる川、ほぼ重なる曲線、わずかに外れた T 字、デジタイズの雑音は `ValueError`（P3 のデータ読み込みで
  吸着・単純化してから渡す）。
- 制約曲線どうしは**共有頂点でのみ**接してよい（交差・重なりは `ValueError`）。制約曲線が領域境界に
  触れる点は、領域リングの頂点かつ曲線の頂点でなければならない。境界に沿って走ってはいけない。
- `size` は定数か `h(points) -> (n,)` の関数（メートル）。`size_at(points)` は `[min_size, max_size]` に
  切り詰めた値を返す。関数のときは `min_size`/`max_size` が必須。定数のときの既定値は定数そのもの。
- 補助：`polygon`（shapely）、`is_uniform`、`constraint_tags`、`without_constraints()`、`with_uniform_size(h)`。

`Mesh(nodes, triangles, tags=None, crs=None)`
- `nodes (N,2) float64`、`triangles (M,3)` の節点番号（CCW）、`tags: {名前: (k,2) 節点対}`、`crs`。
- 不変条件（構築時に検査）：添字が範囲内で全節点が使われる／全三角形が CCW で非退化
  （`2*面積/最長辺² > MIN_SHAPE=1e-8`。退化の排除だけで、要素の品質は backend の性質として backend の
  テストで検査する）／有向辺はたかだか 1 回（＝辺は 1 つか 2 つの三角形に共有され、向きが揃う）／
  内部節点の角度和が 2π で、境界辺どうしが交差も重複もしない（＝ぶら下がり節点も重なりもない）／
  三角形が辺でつながった 1 つの塊で、境界がくびれない（境界節点はちょうど 2 本の境界辺に属する。
  よって境界は外周 1 本と互いに離れた穴）／タグの辺はすべてメッシュの辺。
- タグの節点対は `i < j` に正規化し、重複を除いて辞書順に並べる。`"boundary"` は予約で、三角形から導出する。
- 導出配列（遅延計算・キャッシュ）：`edges (E,2)`（一意、`i<j`、昇順）、`triangle_edges (M,3)`
  （局所辺 k は頂点 k→k+1）、`edge_triangles (E,2)`（辺 i→j の左と右の三角形、無ければ -1）、
  `boundary_edges`、`boundary_nodes`、`boundary_loops`（領域を左に見る向き：外周 CCW がちょうど 1 本、穴 CW）、
  `triangle_areas`、`area`、`centroids`、`edge_lengths`、`median_edge_length`、`bounds`。
- タグ：`tag_names`、`tag_edges(tag)`、`tag_edge_ids(tag)`（`edges` への添字）、`with_tags(...)`。
- 点の検索：`locate(points) -> (n,)`（外は -1）、`barycentric(points) -> (tri, (n,3))`。
  共有辺上の点は番号が最小の三角形へ（決定的）。STRtree で候補を絞りベクトル化した重心座標で判定する。
  許容はメートルで `locate_tol = LOCATE_REL_TOL(1e-9) × 外接矩形の長辺`：三角形からこの距離以内の点は
  その三角形に入る（浮動小数点で計算した境界上の点を失わない。重心座標はわずかに負になりうる）。
  5 万三角形・10 万点で木の構築込み約 0.15 秒（テストの上限は 1 秒）。
  `triangle_tree`（shapely STRtree、i 番目の要素が三角形 i）は切断積分でも使う。`nearest_node(points)`。
- `check_conforms(mesh, spec, *, constraints=True, atol=None, rtol=1e-9)`：メッシュが仕様に従うか検査し、
  違反は `NonConformingMeshError`。境界：領域リングの全頂点が節点、境界辺が領域境界上、面積が一致。
  制約：曲線の全頂点が節点、タグ付きの辺が同じタグの曲線上にあり、総延長が一致。
- `rectangle_mesh(bounds, nx, ny, *, diagonal="alternate", crs=None)`：構造格子の矩形メッシュ。
  節点 (i, j) の番号は `j*(nx+1)+i`。テストで広く使う。

### `eranshahr.mesh.backend`（実装済。担当 impl-mesh が拡張してよい）
- `MeshBackend`（Protocol、runtime_checkable）：`name`、`capabilities: BackendCapabilities`、`generate(spec) -> Mesh`。
  `generate` は決定的で、`check_conforms` を通り、`mesh.crs == spec.crs` を満たす。
  辺長は `spec.size_at` のおよそ 1.5 倍以内を目標とする。品質：最小角 10° 以上（backend のテスト群で検査）。
- `BackendCapabilities(interior_constraints, size_field, holes)`。
- `UnsupportedSpec(ValueError)`：能力を超える仕様を渡されたとき。`check_supported(backend, spec)` が
  何が足りないか（制約のタグ名、サイズ関数、穴）を書いたメッセージで送出する。
- `available_backends()`、`get_backend(name="builtin")`（`MeshBackend` でなければ `TypeError`）、
  `generate_mesh(spec, backend="builtin")`：能力の確認 → 生成 → crs と `check_conforms` の検査。

### `eranshahr.mesh.builtin`（実装済・impl-mesh）
`BuiltinBackend`（`name="builtin"`、能力：制約なし、サイズ関数なし、穴あり）。正三角形に近い格子を
領域に合わせ、**境界は厳密に**合わせる（領域リングの頂点が節点、境界辺がリングの辺を細分する）。
gmsh・triangle を import しない（`tests/test_license_boundary.py` が検査する）。アルゴリズムは docstring
（h は定数サイズを `[min_size, max_size]` に切り詰めた値＝`spec.size_at`。リングを h で標本化 → 境界から 0.55h 以上離れた三角格子点 → Delaunay と境界辺の中点挿入による回復 →
最小角を悪化させない範囲で内部節点を Laplace 平滑化）。節点は境界の標本点（外周、穴の順）が先頭。
最小角はおおむね 20〜35°。領域の角とリングの h より十分短い辺が下限を決める（一様メッシュは細かくできないため）。

### `eranshahr_gmsh`（プラグイン、GPL。実装済・impl-mesh）
entry point `gmsh = "eranshahr_gmsh:GmshBackend"`（クラス自体が引数なしのファクトリ）。
能力はすべて真。制約曲線を `embed` で埋め込み、その上の辺にタグを付ける。サイズ場は `spec.size_at` から作る
（一様なら `Mesh.MeshSizeMin = Max = spec.size_at`（定数を `[min_size, max_size]` に切り詰めた値）、関数なら `setSizeCallback`。点・曲率・境界からのサイズは切る）。
決定性のためにスレッド数 1 と乱数シードを固定（built-in の geo カーネル、Frontal-Delaunay）。`import gmsh` は `generate` の中で行い、
呼び出しごとに initialize/finalize して大域状態を残さない（例外時も finalize する。呼び出しはロックで直列化）。
- 失敗の扱い：gmsh 自身の失敗は gmsh のログ末尾を添えた `RuntimeError`。サイズ関数が投げた例外はそのまま再送出。
  gmsh がすでに他のコードで初期化されているときは、その状態を壊さないよう `RuntimeError` で拒む。
- 出力：節点は gmsh の節点番号順（領域・制約の頂点は spec の座標そのものに置き直す）、三角形は gmsh の要素順で CCW にそろえる。

### `eranshahr.mesh.io`（実装済・impl-mesh）
`to_meshio`、`from_meshio`、`write_mesh(mesh, path)`、`read_mesh(path)`。`.msh` は **gmsh 2.2**
（`file_format="gmsh22"`、meshio 自身の書き出し）で、節点座標のビット単位一致・三角形の順序・タグ・crs が往復すること。
meshio の gmsh 4.1 書き出しは三角形と線分の混在を `gmsh:dim_tags` なしでは拒み、付けると読み込みで物理タグを失うため使わない。
符号化は docstring 参照（タグは `"line"` セル＋整数セルデータ `"gmsh:physical"`（と同値の `"gmsh:geometrical"`）＋
`field_data`）。
- crs の保存：`field_data` に名前 `CRS_PREFIX`（`"eranshahr:crs="`）＋パーセント符号化した crs、値 `[0, 2]`
  （次元 2・番号 0＝三角形の物理群の名前）を 1 つ足す。`.msh` では `$PhysicalNames` の 1 行になる。無ければ `crs is None`。
- 対応形式は `.msh`（バイナリの gmsh 2.2。倍精度をそのまま書くのでビット単位で往復する）だけ（`SUPPORTED_SUFFIXES`）。
  他の拡張子は `ValueError`。タグ名に `"`・`\`・改行を含むもの、`CRS_PREFIX` で始まるものは gmsh 2.2 の物理名にできないため `ValueError`。
- 読み込みは gmsh の出力によくある差に寛容（`"vertex"` セル、物理番号 0 の線分、次元 1 以外の物理名は無視）。
  名前のない物理番号の線分、1 つの番号に 2 つの名前、crs が 2 つ、他のセル型、z ≠ 0、三角形なしは `ValueError`。

### `eranshahr.mesh.fields`（`MeshField` の型・検証・コンストラクタは実装済。残りは実装済・impl-fields）
- `MeshField(mesh, values)`：節点値 `(N,)`、有限。`from_function(mesh, fn)`、`from_layer(layer, mesh, t)`
  （任意の Layer を節点で補間。上書き済みの層を積分したいときに使う）、`with_values(values)`。
- `evaluate(points, *, outside=nan)`（三角形内の重心座標補間）、
  `integrate(region=None, *, tol=None)`（全体は Σ 面積×節点平均で厳密。領域は `region.polygon(tol)` を
  `features.cut` で厳密に。`tol` はそのまま渡す）、`gradient() -> (M,2)`（三角形ごとに一定）。
- `MeshFieldLayer(name, mesh, times, snapshots, *, kind, source, detail, extrapolate="error", outside=nan)`：
  `Layer` の実装。時刻方向は隣り合うスナップショットの線形補間（古気候の 100 年刻み向け）。
  範囲外は `"clamp"` なら端の値、`"error"` なら `ValueError`。`constant(name, field)`、`field_at(t)`、
  `sample`、`integrate(t, region=None, *, tol=None)`。
  補足（impl-fields が追加した読み取り専用の公開属性）：`times`、`snapshots`（`MeshField` の組）、`extrapolate`、
  `outside`、`provenance`。スナップショットの時刻ちょうどでは補間せずその場をそのまま返す。時刻が NaN なら `ValueError`。
- `default_tol(mesh)` は実装済（地物レイヤの `tol` の目安）。
- `Layer.mesh`（`layers/base.py`、実装済）：その層が載るメッシュ。既定は `None`。`OverriddenLayer` は
  土台の `mesh` を返し、`MeshFieldLayer` は自分のメッシュを返す。
- `Layer.integrate(t, region=None, *, tol=None)`（実装済）：`mesh` があれば `MeshField.from_layer` で節点に
  落として P1 として積分する（層が P1 なら厳密、上書きを重ねた層では P1 近似）。`mesh` がなければ
  `NotImplementedError`。`MeshFieldLayer` は自分の場で厳密に積分するよう上書きする。
  これで作用が上書きした層（例：ダムの後の水）も `integrate` で読める（F3）。

### `eranshahr.mesh.assembly`（実装済・impl-fields）
scikit-fem（`MeshTri` と `ElementTriP1`、DOF i ＝ 節点 i）で組み立てる。行列は `(N,N)` の CSR、対称。
- `to_skfem(mesh)`、`mass_matrix(mesh, *, lumped=False)`（`M.sum() == mesh.area`。集中化は行和を対角に）、
  `stiffness_matrix(mesh, diffusivity=1.0)`（行和 0。拡散係数は定数か節点場）。
  補足（impl-fields が追加）：`lumped_mass_vector(mesh)`（`∫φ_i` ＝ 節点に接する三角形の面積/3 の和。集中質量の対角と同一で、
  全体の `MeshField.integrate()` と `lumped_mass_vector(mesh) @ values` が丸め誤差で一致する）。剛性行列は対称化した上で
  対角を非対角の和の符号反転に置き直し、行和 0 を丸め誤差で保つ。行列はメッシュごとに `WeakKeyDictionary` でキャッシュし、呼び出しごとに複製を返す。
- `diffusion_step(field, dt, diffusivity, *, lumped=True)`：後退オイラー `(M + dt K) u1 = M u0` を
  **直接法**（`splu`/`spsolve`）で解く。境界は流束ゼロ。総量 `1ᵀ M u` を保存する（`1ᵀK = 0`）。
  非負性は**一般には保証しない**：集中質量で `M + dt K` が M 行列（`K` の非対角がすべて ≤ 0。内部辺の対角 2 つの和 ≤ π、
  境界辺の対角 ≤ π/2。`rectangle_mesh` は満たす）のときだけ成り立つ。制約付き・段階的なメッシュでは小さな負値が出うる。

### `eranshahr.mesh.project`（`Raster`・`GaussianKernel` は実装済。射影は実装済・impl-fields）
- `Raster(origin, spacing, values)`：`values[j, i]` はセル `[x0+i dx, x0+(i+1)dx] × [y0+j dy, …]` の平均値。
  **行 j は北向きに増える**（北が上の画像は反転してから渡す）。`sample` は区分定数、外は NaN。
- `GaussianKernel(center, mass, sigma)`：等方ガウス核（`mass` は総量、`sigma` はメートル）。`density(points)`。
- `project_raster(mesh, raster, *, lumped=False, fill=None)`：L2 射影。荷重ベクトルは厳密に
  `b = Σ_セル r_c · cut_weights(mesh, セル c)`（`features.cut`）で作る（総量を厳密に保存）。
  ラスタが覆わない所・NaN の所は `fill` があればその値、なければ `ValueError`（海を含むメッシュに陸だけのラスタなら `fill=0.0`）。
  整合質量（既定）は O(h²) だが不連続で振動し負にもなりうる。集中質量は非負（密度向き）だが非構造メッシュでは O(h)。
- `project_kernels(mesh, kernels, *, background=0.0)`：値は `>= background >= 0`、積分は
  `background*面積 + Σ mass_k × inside_k`。`h_k` を核の中心を含む（外なら最寄りの）三角形の平均辺長として、核は次のどれか 1 つ：
  1. 細い（`sigma < h_k/2`）：点質量。中心がメッシュ上なら `inside_k = 1`（その三角形の重心座標で配る）、外なら 0（捨てる）。
  2. 内部（細くなく、半径 `6 sigma` の円がメッシュ領域内）：`inside_k = 1`。核の荷重ベクトルを和が `mass_k` になるよう正規化し、相対 1e-12 で一致。
  3. 境界（それ以外）：`inside_k` は領域内の質量の割合。荷重ベクトルは `1e-4 × mass_k` 以内で一致（必要なら核の近くを細分して求積）。
  方法は集中化 L2 射影 `u_i = background + b_i / ∫φ_i`（非負、`Σ b` を厳密に保存）。
  求積（実装）：中心から `8 sigma` 以内の三角形を一辺 `sigma` 以下に一様細分し、正の重みと内点だけの Radon 7 点 5 次公式で積分する
  （荷重は非負。`8 sigma` より外の質量 `exp(-32)` は無視。erf との差は 1e-8 程度）。
- `to_raster(field, origin, spacing, shape)`：セル中心で評価（メッシュ外は NaN）。

### `eranshahr.features.spline`（実装済）
- `Curve`（Protocol）：`closed`、`control_points`、`polyline(tol)`、`length()`、`moved(i, xy)`、`reversed()`。
- `CatmullRom(points, closed=False, alpha=0.5)`：centripetal Catmull–Rom。
  - パラメータ：制御点 n 個で区間 S 個（開：n−1、閉：n）。全 API は大域パラメータ u ∈ [0, S] を使い、
    区間 i が [i, i+1]、制御点 P_i が u = i にある。区間内は Barry–Goldman 形（節点間隔 |ΔP|^α）を
    3 次多項式に直して評価する（参照実装と 2e-15 で一致）。u は弧長ではない。
  - 開いた曲線の端は仮想点（phantom）で決める。既定は外挿 `P_-1 = 2P_0 − P_1`、`P_n = 2P_{n-1} − P_{n-2}`
    （2 点なら線分）。`start_phantom`/`end_phantom` で明示もでき、編集では保たれ（`reversed` で入れ替わる）、端点と一致してはならない。
  - 連続な制御点の重複は不可（閉曲線は末尾と先頭も）。重複していない限り同じ座標が再び現れるのは可。
  - 節点パラメータについて C¹（u についての微分は長さが跳ぶことがあるが、接線の向きは連続）。
  - `evaluate(u)`、`derivative(u)`（dP/du）、`polyline(tol)`、`polyline_with_params(tol)`、
    `segment_lengths()`、`length()`（区間ごとに 8 分割 × 8 点のガウス–ルジャンドル）。
  - `polyline(tol)`：区間あたり 1 本から始めて適応的に二分する。区間上の曲線は 3 次式なので弦からの
    横方向のずれ `s(1−s)(as+b)` を s=1/4, 3/4 で当てはめて最大値を厳密に求め、弦方向のはみ出しは
    1/4, 1/2, 3/4 で調べる。**全制御点をビット単位でそのまま含む**。閉曲線は先頭点を末尾で繰り返さない。
    `tol` の下限（§1）、パラメータ幅 2⁻³⁰ 未満は分割しない、頂点数の上限 `MAX_POLYLINE_VERTICES`。
  - 編集：`moved`、`inserted(i, xy)`（i の前に挿入）、`removed`、`reversed`（閉曲線は P_0 を先頭に保つ）、
    `split(i)`（開曲線を内部制御点で 2 本に。**形は厳密に不変**：隣の制御点を仮想点にする）、
    `opened(i)`（閉曲線を P_i で開く。**厳密に不変**：P_{i−1}, P_{i+1} を仮想点にする）。
  - `tangents`（`(S,2,2)`、各区間の始点・終点での dP/du）、`to_hermite()`、
    `split_at(u)`（開曲線を任意の 0<u<S で 2 本の `HermiteCurve` に。形は丸め誤差の範囲で不変）。
- `HermiteCurve(points, tangents, closed=False)`：区間ごとに端の接線を明示した区分 3 次エルミート曲線。
  `CatmullRom.split_at` の結果で、さらにどこでも切れる。`moved`（接線は保つので隣接 2 区間だけ曲がる）、`reversed`、
  `split(i)`、`split_at(u)`。尖点なしの保証は Catmull–Rom だけのもの（編集後は地物レイヤが単純性を再検査する）。
- `Polyline(points, closed=False)`：同じインターフェースの固定折れ線（メッシュに吸着した辺、領域境界）。
  `polyline(tol)` は頂点をそのまま返す。

### `eranshahr.features.ids`（実装済）
- `FeatureId`（`NewType` の `str`）：`"<namespace>:<key>"`。namespace は `[a-z][a-z0-9_]*`。
- `feature_id(namespace, key)`：作者が決める ID（`polity:sasanian`、`city:7`）。key は `[A-Za-z0-9_.-]+`。
  名前ではなく識別子。表示名は基盤の外のラベル表（ID がキー）に置く。
- `derived_id(parents, operation, index=0, *, namespace=None, salt="")`：操作から派生する ID
  `"<ns>:~<16 桁の16進>"`（BLAKE2b の先頭 64 bit）。親は重複除去して並べ替えるので順序に依らない。
  名前空間の既定は親の共通名前空間。**派生の式を変えると保存済みのラベル表が壊れる**ため、テストで値を固定している。
- `geometry_salt(points)`：座標（little-endian float64、`-0.0` は `0.0`）の BLAKE2b 64 bit を 16 桁の 16 進で。
  同じ親への同じ操作が別の幾何を生みうるとき（別の経路での面の分割）`derived_id(..., salt=...)` に渡す。値はテストで固定。
- `next_id(namespace, taken)`：使われていない最小の整数キー。`parse_id`、`namespace_of`、`key_of`、`is_derived`。

### `eranshahr.features.base`（プロトコル・履歴・読み込みは実装済。作用の適用は実装済・impl-areanet）
- 種類の定数 `PARTITION="partition"`、`AREA="area"`、`NETWORK="network"`、`RIVER="river"`。`Properties = Mapping[str, float]`、
  `freeze_properties(props)`（読み取り専用・キー順・有限の float に揃える）。
- `Region`（Protocol）：`polygon(tol=None) -> Polygon | MultiPolygon`。`PolygonRegion(geometry)`（`from_ring`）、
  `FeatureRegion(layer, fid)`（面状の地物を領域として使う。常にレイヤ自身の `tol` の多角形）。
  `region_mask(region, tol=None) -> MaskFn`：`Override.where` 用。境界を含む内側で真（`shapely.intersects_xy`）。
- `FeatureLayer`（Protocol）：`kind`、`ids`（昇順）、`geometry(fid)`（レイヤ自身の `tol` で。面は Polygon/MultiPolygon、
  線は LineString/MultiLineString、点は Point/MultiPoint）、`properties(fid)`。具体的なレイヤは不変の値で、
  編集は新しいレイヤを返すか `TopologyError`。
- `FeatureKind(kind, layer_type, description="")`：`eranshahr.features` プラグインのファクトリが返すもの。
  `feature_kind(name)` が型と `kind == name` を確かめて返す。組み込みは `partition`/`area`/`network`/`river`。
  地物レイヤは `tol`（分割は領域も）が要るので「空のレイヤ」は作らない。
- `Change(t, source, operation, added=(), removed=(), modified=(), detail="")`：なぜ・どう変わったか。
  `source` は P1 の `Source`。系（モデル）による変更のために `SourceKind.MODEL` を追加した。
  ID の一覧は**副作用で変わった地物も含む**（頂点を動かした隣の面、交差で分割された道路片など）。
  道路網では ID は辺の片で、ラベル表は元の ID がキーなので、元の ID の説明は `pieces(origin)` を介して引く。
- `diff_layers(old, new) -> (added, removed, modified)`：ID の集合の差と、幾何（`shapely.normalize` 後に厳密比較）
  か属性が変わった共通 ID。幾何とスカラーの属性のほかに地物ごとのデータを持つレイヤは、任意のメソッド
  `feature_data(fid)`（`==` で比べる値を返す）を定義でき、両方の版にあればその違いも `modified` に数える
  （`RiverLayer` は幅・流量のプロファイルを返す。P2d）。
- `FeatureHistory[L](times, versions, changes)`：時刻付きの版と変更記録。`start(t, layer, source)`、
  `record(layer, change)`（時刻は減らない。同時刻は後勝ち。`added`/`removed` が ID の増減と食い違えば `ValueError`）、
  `record_edit(layer, t, source, operation, *, detail="")`（`diff_layers` で一覧を埋めて記録）、`at(t)`、`latest`、
  `changes_between(t0, t1)`、`changes_of(fid)`（その地物が今の形になった理由の一覧）。
- `EffectContext(t, mesh, features, layers=LayerSet(), rng=None)`：作用が見てよいもの。`features` は名前 → 地物レイヤ、
  `layers` は**作用を適用する前の**場の層（標高・水など。ダムや水路が地形を見るため）、`rng` は乱数
  （`rng.stream("effect", name, ...)` で引く）。適用中、各作用のフック（`overrides` と `routing`）には、`layers` を
  「適用前の層＋順序グラフでのその作用の**祖先**の上書き」に差し替えた複製が渡る（P2d）。
- `Effect`（基底クラス）：`name` を設定し、必要なフックだけ上書きする。
  `overrides(ctx) -> {層名: [Override, ...]}`、`routing(graph, ctx) -> RoutingGraph`（足す弧には作用の名前のラベルを付ける。
  両向きは `with_edges`、一方向は `with_arcs`）。既定は何もしない。
  **順序は作用が宣言する**（P2d）。3 種類の制約（いずれも作用名の tuple、既定 `()`、クラス属性か `__init__` で設定）：
  - `depends_on`（必須）：その作用の後に適用し、その作用が適用集合に**なければ** `EffectOrderError`。無いと困るものだけを宣言する。
  - `after`（任意）：その作用が**あれば**その後に適用。無ければ無視。
  - `before`（任意）：その作用が**あれば**その前に適用。
  3 種類から一つの順序グラフを作り、位相順（同順位は名前順）に適用する。制約のない作用どうしは名前順で並ぶので、
  他の作用の弧に作用する（切る・費用を課す）作用はそれを `after`/`before`/`depends_on` で宣言しなければならない
  （名前順に頼らない）。例：城壁は `after=("canals", "rivers", "roads")`、水路は `before=("rivers",)`、河川は `after=("roads",)`。
- P6 で追加（`docs/p6-borders.md` §6.1、§12）：`Effect.feature_inputs: tuple[str, ...] | None`（フックが `ctx.features` から読む
  地物レイヤの名前。既定 `None`＝どれでも読みうる）と `EffectContext.polity_state`（実行中の境界の状態 `PolityState`、無ければ
  `None`）。シミュレーションは境界の状態が変わると、`feature_inputs` が `None` か `"polities"` を含む作用があるときだけ作用を
  適用し直し、経路グラフを作り直す。組み込みの道路・川・灌漑と例の壁・ダム・運河は自分の層の名前 `(layer,)` を宣言する。
  エンジン側の追加：`SystemContext.substream(*key)`（`RngStreams(seed).stream("system", 系の名前, *map(str, key))`。
  出来事ごとの鍵つきの生成器。他の引きに依らない）、`World.atlas`（局所の平面の `ChartAtlas`、既定 `IdentityAtlas(mesh.crs)`）。
- `load_effects(effects)`：`Effect` はそのまま、文字列は `eranshahr.effects` プラグイン名として作る
  （`Effect` でなければ `TypeError`、未知の名前は `PluginError`）。
- `effect_order_graph(effects) -> EffectOrder`（P2d）：解決済みの順序グラフ。`EffectOrder(names, edges)` の `names` は適用順、
  `edges` は適用集合内の制約すべて（不在の作用を指す任意制約は辺にならない）で、各辺 `OrderEdge(first, then, kind, declared_by)`
  は「`declared_by` が `kind`（`"depends_on"`/`"after"`/`"before"`）で宣言したので `first` を `then` より先に適用する」を表す
  （同じ前後関係の宣言が 2 つあれば辺も 2 つ）。`ancestors(name)`：任意の辺の連鎖で `name` より前に来る作用（適用順）、
  `reasons(first, then)`：その 2 作用間の直接の辺。順は位相順（Kahn 法）、同時に出せるものは `name` の昇順（ヒープ）。
  **入力の並びに依らない**。空の `name` は（全作用について先に検査して）`ValueError`。同名の作用が 2 つ、
  集合にない作用への `depends_on`、自分自身を名指す制約、名前の tuple でない制約、巡回は `EffectOrderError`
  （`ValueError` の子）。巡回のメッセージは巡回路（例 `canals -> walls -> rivers -> canals`、名前の最小の作用から）と、
  各辺がどの宣言（種類と宣言した作用）から来たか（例 `walls -> rivers (after, declared by 'rivers')`）、および順序付けられずに
  残った作用の一覧を含む。
- `order_effects(effects) -> tuple[Effect, ...]`（P2d）：`effect_order_graph` の順の作用（誤りも同じ）。
- `apply_effects(effects, ctx) -> LayerSet`：`ctx.layers` に、`order_effects` の順、各作用の層名の昇順で上書きを重ねる。
  各作用の `overrides` が見る層は、適用前の層に、その作用の祖先（`EffectOrder.ancestors`：`depends_on`/`after`/`before`
  のどの辺でもよい連鎖で前に来る作用）の（付け替え済みの）上書きだけを適用順に重ねたもの。祖先でない作用の上書きは、
  先に適用されていても見えない（無関係な作用を足しても他の作用の計算は変わらない）。
  各 Override は `name=f"{effect.name}.{override.name}"` に付け替える（kind が OVERRIDE 以外なら `ValueError`）ので、
  出所の連鎖は作用を適用順に並べる。存在しない層は `KeyError`。順序の誤りはフックを呼ぶ前に送出する。
  結果は `ctx.t` の世界（上書きはその時刻の地物の幾何を取り込んでよい）。時刻や地物が変われば適用し直す。
- `apply_routing_effects(effects, graph, ctx)`：`order_effects` の順に `routing` を逐次通す。
  - **弧**：各フックは前の作用すべてが変えたグラフを受け取る。関係のない作用の弧も見え、関係のない作用どうしの順は
    名前順で決まる。他の作用の弧に作用するなら `after`/`before`/`depends_on` を宣言すること。
  - **層**：フックの `ctx.layers` は `apply_effects` と同じく「適用前の層＋祖先の上書き」（そのために祖先の `overrides` を呼ぶ）。
    `ctx.layers` にない層への祖先の上書きは、重ねる先がないので見せる層から除く（経路だけの文脈に場の層は要らない。
    `apply_effects` ではこれは `KeyError`）。
- 実装での決定：`apply_effects` は作用がなくても新しい `LayerSet` を返す。

### `eranshahr.features.topology`（`TopologyError` は実装済。残りは実装済・impl-partition）
`is_simple(points, *, closed)`（分割のループ辺は末尾の重複点を除き `closed=True` で調べる）、
`crossings(polylines, *, endpoints=None, candidates=None)`
（共有端点以外の交点を決定的な順で列挙。キーは分割の辺番号 `int` か道路の `FeatureId`）、
`check_noncrossing(polylines, *, endpoints=None, closed=None)`（`closed` の折れ線は末尾に先頭点を繰り返しても
繰り返さなくてもよい）。修復はせず、報告か送出だけ。分割が使う（領域と道路網は `TopologyError` だけを使い、同じ検査を shapely で自前で行う）。

### `eranshahr.features.cut`（実装済・impl-partition）
P1 場の多角形上の積分を**重み**に還元する：`∫_{R∩mesh} f = w @ values`。
- `cut_weights(mesh, polygon) -> (N,)`、`cut_matrix(mesh, polygons) -> csr (R, N)`、`integrate_p1(mesh, values, polygon)`。
- 厳密さ：完全に内側の三角形は各節点に面積/3、境界をまたぐ三角形は shapely で切り、各片が
  `面積(片) × λ_k(片の重心)` を節点 k に加える（線形関数に対して厳密）。メッシュ外の部分は寄与しない。
- 帰結：分割の全面の重みの和は集中質量ベクトルに一致し、面ごとの積分の和は全体の積分に丸め誤差（~1e-12）で一致する。
- 実装：`mesh.triangle_tree` で候補を絞り、shapely 2 の配列関数で内外判定・切断・面積・重心をまとめて計算する。
  三角形についての Python ループは書かない。目安：5 万三角形・50 面で 1 秒以内（実測 約 0.16 秒）。
  多角形でない入力は `TypeError`、無効な多角形は `ValueError`。
- P6 で追加：`cut_matrix_on(mesh, polygons, triangles) -> csr (R, N)`：指定した三角形だけの寄与（増分の所属
  `state.polity.UnitShares` 用）。あるノードの全三角形を挙げれば、その値は `cut_matrix` と和の順序の丸めまで一致する。
  多角形をその場で `shapely.prepare` する（述語は厳密なまま）。

### `eranshahr.features.partition`（実装済・impl-partition）
平面グラフ：頂点 `int ≥ 0 → (x, y)`、辺 `int ≥ 1 → PartitionEdge(curve, start, end, snapped=None)`、
面 `FeatureId → Face(rings)`（符号付き辺番号の環。+e は start→end、−e は逆向き。環 0 が外周 CCW、残りは穴 CW）。
面は 1 つの多角形（穴あり）。飛び地や島を持つ政体は、同じラベル（基盤の外のラベル表）か属性を持つ複数の面で表す。
- 不変条件（構築時と毎編集後に検査）：領域境界上の辺はちょうど 1 つの面が 1 回使い、内部の辺は異なる 2 面が
  逆向きに 1 回ずつ使う／環は閉じた鎖／`tol` で折れ線化した辺は単純で、共有端点以外で交わらない／
  面の多角形は有効。新しい頂点・辺の番号は `max+1`。
- 辺は 1 回だけ折れ線化し、両側の面で（逆順にして）同じ折れ線を使う。だから隣り合う面の多角形は頂点を厳密に共有し、隙間も重なりもない。
- 領域境界は固定。`from_mesh(mesh, face_id, *, tol)` はメッシュの境界ループを `Polyline` のループ辺
  （`snapped="boundary"`）にする。ループは向きで分類する（CCW の 1 本が環 0、CW が穴）。
  これにより「全面の積分の和＝メッシュ全体の積分」が成り立つ。
  `from_ring(ring, face_id, *, tol)` はメッシュなしのテスト用。
- 問い合わせ：`ids`、`geometry`、`properties`、`vertices`、`edges`、`faces`、`edge_faces`、`boundary_edges`、
  `adjacency()`（辺を共有する面。頂点だけの接触は数えない）、`shared_edges`、`area`、`perimeter`、`domain`、
  `locate(points)`（`ids` への添字、外は −1）、`integrate(field)`（`cut_matrix` を使う）。いずれも `tol` 引数を持たず `self.tol` で。
- 編集：`move_control_point`（内部制御点のみ。吸着済みの辺は不可）、`insert_control_point`、
  `remove_control_point`、`move_vertex`（境界上の頂点は境界に沿ってだけ動かせ、境界の折れ線の**最寄りの頂点**
  （`from_mesh` ならメッシュの境界節点）に置いて境界辺を切り直す。領域は丸め誤差も含めて不変）、
  `split_face(fid, path, *, ids=None, properties=None)`（端点は既存の頂点、スプライン辺の内部制御点、
  または `Polyline` 辺上の任意の点。辺の分割は形を変えない（`CatmullRom.split` は厳密）ので隣の面の形も面積も不変。
  新しい面は `derived_id(fid, "split", 0|1, salt=geometry_salt(path))`、0 が経路の左）、
  `cut_face(fid, paths, *, ids=None, properties=None)`（複数の経路で一度に切る。外周から穴への経路は 1 本では環をつなぐだけだが、
  2 本あれば穴（メッシュから抜いた湖など）を囲む環状の面を、どちらも穴と外周に接する 2 面に分けられる。端点の対応付けは
  `split_face` と同じ。面は面の環と新しい辺からたどり直し、ちょうど 2 つでなければ `TopologyError`。
  既定 id は `derived_id(fid, "cut", 0|1, salt=…)`（salt は各経路の `geometry_salt` を `"|"` で連結）、0 が最初の経路の左）、
  `merge_faces(a, b, *, new_id=None)`（既定 `derived_id((a, b), "merge")`、a の属性を引き継ぐ。統合した境界が 1 頂点を
  2 度通る（外周と穴が 1 点で接する）ときはその頂点で外周と穴に分ける）、
  `snap_edge(edge_id, mesh, tag)`（端点を最寄りのタグ上の節点へ動かし、タグ付き辺の最短の鎖に沿う `Polyline` にする）、
  `with_properties`。
- 実装での決定（docstring が正）：
  - 境界の規則を厳しくした：1 つの面だけが使う辺は `snapped == "boundary"` でなければならず、逆も同じ（面の隙間を検出するため）。
    手で層を組むときは境界辺に印を付ける（`from_mesh`・`from_ring` は付ける）。面の内部どうしの重なり、どの辺の端でもない頂点、
    座標が同じ 2 頂点も拒む。
  - 例外：入力値の誤りは `ValueError`、未知の面・辺・頂点は `KeyError`。吸着済みの辺の編集、連続する制御点を一致させる編集は `TopologyError`。
  - 番号：`from_mesh` はループ i を頂点 i・辺 i+1 にする。
  - `split_face` の端点の対応付けは docstring の順（`tol` 以内の頂点 → スプライン辺の内部制御点 → `Polyline` 辺上の点）。
    面の異なる環を結ぶ経路、両端が同じ頂点の経路は `TopologyError`（環をまたいで切るには `cut_face` に 2 本以上の経路を渡す）。境界辺に挿入する点は射影した点なので、
    領域が丸め誤差だけ動きうる（`move_vertex` で滑らせるのは厳密）。
  - ループ辺の `snap_edge` はタグ付き辺の最短の閉路に沿い、ループの向きを保つ。
  - 追加の公開 API：`PartitionLayer.edge_polyline(edge_id)`（両側の面と検査が使う `tol` での折れ線）、定数 `BOUNDARY`（境界辺の `snapped`）。
  - 編集後は変わった辺と面だけを検査し直す。変わらない折れ線・多角形は再利用する。
- P6 で追加（`docs/p6-borders.md` §12）：`move_control_points(edge_id, indices, xy)`（同じ辺の複数の内部制御点を動かし、
  検査は結果に 1 回。1 点なら `move_control_point` と同じ結果）、`replace_edge_points(edge_id, points)`（辺の制御点を
  置き換える。曲線の種類は保つ。端点は元の頂点と厳密に一致しなければ `ValueError`）。

### `eranshahr.features.area`（実装済・impl-areanet）
`AreaLayer(areas=None, *, tol, properties=None)`：閉曲線（閉じた `CatmullRom` か `Polyline`）の集合。
互いに重ならない（`tol` で折れ線化した多角形の内部どうしが交わらない。DE-9IM `T********`。接するのは可）。
分割の面はまたいでよい。`add`、`remove`、`replace`（変形）、`move_control_point`、`with_properties`、
`area`、`overlap_fractions(partition)`（市域ごとに面ごとの面積割合。和は 1 以下。`partition` は互いに重ならない
面状の地物を持つ任意の `FeatureLayer`。プラグインの行政区画などにも使える）、
`primary_face(fid, partition)`（最大割合の面＝その都市の属する政体。同率は ID が小さい方。外なら None）、
`locate`、`integrate(field)`。問い合わせはすべて `self.tol` で。
- 実装での決定：`overlap_fractions` は全市域をキーに持つ（外なら空の対応表。内側の対応表は面 ID の昇順）。丸め誤差で和が 1 を
  超えたら和 1 に縮める。`locate` は境界を含み、接する 2 市域の境界上の点は添字の小さい方。`integrate` は `cut_matrix` で一括。
  `properties` に未知の ID、未知の ID の編集・問い合わせは `KeyError`。外形が `CatmullRom`/`Polyline` でなければ `TypeError`。

### `eranshahr.features.network`（実装済・impl-areanet）
`NetworkLayer(nodes=None, edges=None, *, tol, properties=None, origins=None)`：節点 `FeatureId → (x, y)`、
辺 `FeatureId → NetworkEdge(curve, start, end)`。地物は辺（`ids` は辺の ID）。
- 平面性：`add_edge` は既存の辺との交点（および `tol` 以内を通る既存の節点）で両方の辺を分割する。
  交点の節点は `derived_id((新しい辺, 既存の辺), "cross", k, namespace=<始点の名前空間>)`、
  分割片は `derived_id(e, "split", i)`。片は元の辺の属性を継ぐ。`origin(fid)` と `pieces(origin)` で
  `add_edge` に渡した元の ID と行き来できる（ラベル表は元の ID をキーにする）。
  分割は**形を変えない**：各辺を交点の自分の曲線パラメータで `split_at` し（片は `HermiteCurve`）、パラメータは
  折れ線の交点から求めて 2 本の 3 次区間上で精密化（ニュートン法など）、交点の節点はその点、片の端点はそこへ `moved`
  （丸め誤差程度、`tol` 以下）。だから分割が新しい交差を生まない。辺の曲線は `CatmullRom | HermiteCurve | Polyline`。
  それ以外の編集（節点・制御点の移動）で交差が生じたら分割せず `TopologyError`。
- 属性 `cost_factor`（定数 `COST_FACTOR`）：その辺に沿って 1 m 進むコスト。単位は経路のコスト場と同じ。
- 属性 `one_way`（定数 `ONE_WAY`、P2d）：0 でなければ、経路ではその辺を `start` から `end` へだけ進める。分割片も継ぐ（向きも保つ）。
- `RoadEffect(layer="roads", *, access_spacing=None)`：組み込みの作用 `"roads"`。
  `routing` は `graph.with_network(..., label="roads")` を返す（区間ごとに両向きの 2 弧、`one_way` の辺は 1 弧、両向きのアクセス弧
  `"roads.access"`）。`access_spacing` の既定はメッシュの辺長中央値。どの作用にも依存しない。
- 実装での決定：不変条件（構築時と毎編集後に検査）は、辺の両端が節点で曲線の端がその座標に厳密に一致／折れ線が単純／
  2 辺は共有する節点でだけ接する（交差・重なりなし）／節点どうし、および節点と自分が端でない辺は `tol` より離れる。
  `add_edge` の新しい辺は `CatmullRom([始点, *via, 終点])`。交点の `k` は、この呼び出しで**新たに作る**交点の節点を
  新しい辺に沿って数えた順（`tol` 以内を通るだけの既存の節点は再利用し、数えない）。既存の辺と区間で重なると `TopologyError`。
  `add_node` は `tol` 以内の辺をすべて、その点に最も近い曲線上の点で分割する。`pieces(origin)` は片を端点でつないだ順で、
  削除で鎖が切れたら断片を先頭の片の ID 順に並べる。現在の片がない `origin` は `KeyError`。
  `move_control_point` は内部の制御点のみ（それ以外の添字は `IndexError`）。

### `eranshahr.features.river`（P2d で追加）
`RiverLayer(nodes=None, edges=None, *, tol, widths, discharges=None, properties=None, origins=None, depths=None, velocities=None)`（種類 `"river"`）：
河川の中心線の有向ネットワーク。辺はすべて**下流向き**（`start` が上流、`end` が下流）。合流（1 節点に入る辺が複数）・分流（出る辺が複数）・
分かれて再び合う流路を許すので、全体は木ではなく**有向非巡回グラフ**。巡回は構築時もどの編集でも `TopologyError`（元のレイヤは不変）。
- 平面性・交点・ID・分割片・`origin`/`pieces`・`tol` は `NetworkLayer` の仕組みをそのまま使う（`RiverLayer` は `NetworkLayer` を包み、
  `network` で取り出せる。`RiverLayer.of(network, widths, discharges=None)` でも作れる）。分割片は下流向きを保つ。
- **プロファイル**（`RiverProfile(width, discharge=None, depth=None, velocity=None)`）：辺の制御点ごとの値を、制御点の間は
  **弧長について線形に**補間する。`width`（m、正）は渡河費用に使う。`discharge`（m³/s、0 以上）は任意で、モデル用に持ち運ぶ。
  `depth`（平均水深 m、0 以上）と `velocity`（断面平均流速 m/s、0 以上）は任意で、船（航行の可否と速さ、P4.1）が使う。
  ない辺では幅から水理幾何（`HydraulicGeometry`、既定 `HYDRAULICS`）で導く（幅だけで作った層でも航行できる）。
  `widths`/`discharges`/`depths`/`velocities` は辺ごとにスカラー（全制御点に複製）か制御点ごとの配列。幅のない辺、未知の辺、長さの違う配列は `ValueError`/`KeyError`。
  辺が分割されると、各片のプロファイルは親のプロファイルを片の範囲に制限したもの（切り口の値は弧長で補間）になり、幅は切り口で連続する。
  制御点・節点の移動はプロファイルの値を保つ。プロファイルはスカラーの属性ではないので、`feature_data(fid)` で `diff_layers` に見せる
  （幅だけを変えた編集も `record_edit` の `modified` に載る）。
- 問い合わせ：`ids`、`geometry(fid)`（中心線の `LineString`、上流から）、`properties`、`tol`、`nodes`、`edges`、`length`、`origin`、`pieces`、
  `inflows(node)`/`outflows(node)`、`downstream_order()`（どの辺も上流の辺より後。同順位は ID 順）、`profile(fid)`、`stations(fid)`
  （制御点の弧長）、`width(fid, s)`/`discharge(fid, s)`/`depth(fid, s)`/`velocity(fid, s)`（上流端からの弧長 `s`。範囲外は `ValueError`）、`centreline(fid)`
  （`tol` の折れ線と各頂点の弧長）、`nearest(points) -> RiverPositions`（最寄りの中心線上の位置：辺の添字、弧長、距離、点、下流向きの単位接線）、
  `width_at(points)`（最寄りの位置での幅）、`band(fid=None)`。
- 弧長：制御点では曲線の弧長（区間ごとのガウス–ルジャンドル）、その間は `tol` の折れ線の弦長を区間の弧長に合わせて伸縮したもの。
- **帯** `band(fid=None)`：中心線を局所の幅の半分で膨らませた面（可変幅のバッファ）。折れ線の区間ごとに両端の半幅で法線方向に
  ずらした台形、内部頂点の丸い継ぎ目（2 区間の法線の間の扇形。まっすぐなら面積 0）、レイヤ全体では 2 本以上の辺が会う節点の円
  （半径はそこでの最大の半幅）の和。源流と河口は平らに切るので、一定幅 w・長さ L の直線は面積 w·L、線形に細る直線は L·(w0+w1)/2。
  氾濫原や灌漑帯の積分（`PolygonRegion(layer.band())`）に使う。
- **水理幾何**（P4.1）：`HydraulicGeometry(a=7.2, b=0.5, c=0.27, f=0.39)` は平均流量 Q（m³/s）に対し `w = a Q^b`、`d = c Q^f`、
  `v = k Q^m`（連続式 `w d v = Q` から `k = 1/(a c)`、`m = 1 − b − f`。Moody & Troutman 2002 の全球の当てはめ。`v = 0.514 Q^0.11`）。
  `split(w, Q)` は実測の幅 w に対し連続式を保って `Q/w` を指数の比 `f : m` で水深と流速に分ける（`d = c (a Q/w)^{f/(f+m)}`、
  `v = Q/(w d)`。w が水理幾何の幅なら上の式に一致）。`from_width(w)` は幅だけのとき（Q を幅から逆算）。
  プロファイルに水深・流速がない辺の `depth`/`velocity` は、流量があれば `split(幅, 流量)`、なければ `from_width(幅)`
  （P4.1 の見直しで修正：以前は流量を無視して幅だけから求め、幅 400 m・Q 100 m³/s の辺が水深 6.2 m になっていた）。
- 編集：`add_node`、`add_edge(eid, start, end, via=(), *, width, discharge=None, properties=None, depth=None, velocity=None)`（`CatmullRom([start, *via, end])`）、
  `remove_edge`、`remove_node`、`move_node`、`move_control_point`、`with_properties`、`with_profile(fid, width, discharge=None, depth=None, velocity=None)`。
  流路の変遷（ユーフラテスの流路変更など）は旧流路の `remove_edge` と新流路の `add_edge` を同じ時刻に `FeatureHistory` へ記録する。
- **河川は線であり、2 次元の岸は持たない。** メッシュの解像度より広い水域（シャット・アル＝アラブの河口部、湿地、湖）は
  `AreaLayer` の水域（と海陸の場）で表し、`RiverLayer` には含めない。

**組み込みの作用 `"rivers"`**：`RiverEffect(layer="rivers", *, roads="roads", access_spacing=None, boats=None)`（`boats`：`Boats`、P4.1）。メッシュは 5〜10 km、川幅は数十〜数百 m
なので幅はメッシュより細かい量である。**決定：安定した本流だけをメッシュに埋め込み（制約曲線、タグ `RIVER_TAG = "river"`）、
流路が動く区間は地物だけにする。** 渡河の費用は両者を区別しない**一つの規則**で決める（区別は船の置き方にだけ効く）。
費用のモデル（定数はモジュールの定数。作用ごとの設定は意図して保留、§6）：

- 渡河：幅 w の流れを渡る費用は、地形を `crossing_distance(w) = CROSSING_BASE_DISTANCE (1000 m) + CROSSING_DISTANCE_PER_WIDTH (20) × w`
  メートル歩くのと同じ（浅瀬や渡し船を探す、荷を降ろす、家畜を泳がせる）。費用はその距離 × 地形の 1 m あたりの費用 c（`node_costs`）。
  300 m の川で 7 km、1 km のティグリスで 21 km 相当。
- 水の中：`eps = EMBED_DISTANCE_REL (0.01) × メッシュ辺長の中央値 + tol`。**全ての**中心線（埋め込み・地物だけ、全辺まとめて）から
  `eps` 以内の点を「水の中」とする。判定は距離だけで行い、厳密な幾何述語は使わない（弧の両向きが同じ扱いになる）。
  そこでの幅は `eps` 以内にある中心線の区間の幅の**最大**（合流点は支流ではなく本流の幅）。
- 課金する弧：作用が走る時点にある**全ての弧**（地形、道路、道路の乗り場、水路やプラグインの弧）。ただし自分が足す弧（船と乗り場）は除く。
  弧に課金させたい作用は `before=("rivers",)` を宣言する（水路の例はそうしている）。`rivers` より**後に**順序付けた弧を足す作用の弧には
  課金しない。
- 規則：各弧の線分を中心線の `eps` 帯で切り、水の区間（stretch）を得る（近傍が重なる交点は、同じ線でも別の線でも一つの区間。
  合流点や複数の辺が共有する節点は 1 回）。
  - 水の中にある弧の**端点**を含む区間：その端点での幅の渡河の**半分** × **その端点の**地形費用。川の節点に着く弧が半分、出る弧が半分を
    払い、別々の線の川の節点どうしを結ぶ弧は両方の半分を払う。
  - 弧の**内部**の区間：渡河 **1 回分** × 区間の中点で弧に沿って線形補間した地形費用。
  - 全長が水の中の弧（線に沿う弧、例えばタグの辺）：0。
  よってどの経路でも 1 回の渡河はちょうど `crossing_distance` 1 回分で、岸に沿って乾いた節点を歩けば 0。
  タグの節点は `eps` 以内に中心線がなければ `ValueError`。中心線がタグの辺の `eps` 以内に（長さの 0.1% を除いて）収まる河川の辺を
  「埋め込み済み」とみなす（船の置き方だけに使う）。
- 船（P4.1 で物理に変更）：連続する川の点の間に、ラベル `"rivers"` の有向の弧。費用は**旅の時間**：静水での船の速さ `u_b`、
  両端の平均流速 v、曳航の速さ `u_tow`、陸の費用単位（1 m あたり 1）が表す荷を負った徒歩の速さ `u_walk`、荷を船で運ぶ労力の
  駄獣に対する比 φ（`freight`）として、下り `長さ × φ u_walk / (u_b + v)`、上り `長さ × φ u_walk / max(u_b − v, u_tow)`。
  岸の地形費用は使わない（費用の単位は陸と同じ「平地を歩く m 相当」。換算は `u_walk` と φ）。`Boats(draft=1.0, boat_speed=1.0,
  tow_speed=0.4, walk_speed=1.1, freight=0.2)`（m、m/s）：v = 0.5 m/s なら下り 0.147、上り 0.44（旧定数 0.1 / 0.4 と同程度。
  ディオクレティアヌスの価格令で陸 : 川 : 海の運賃はおよそ 30 : 5 : 1）。埋め込んだ本流ではタグの辺の両端の節点の間（向きはその辺の
  中点での中心線の下流方向で決める。節点の水深と流速は `eps` 以内の最も深い線のもの）。地物だけの区間では、中心線を `access_spacing`（既定はメッシュ辺長の
  中央値）以下の間隔に標本化した点（網の節点は共有）を足し、各点を最寄りのメッシュ節点と両向きの乗り場の弧 `"rivers.access"` で結ぶ。
  乗り場の弧は渡河の半分を含む（水に入る。最寄りの節点が水の中なら水から水なので 0）。よって船旅は乗り降りで渡河 1 回分と移動の費用。
  区間のどちらかの端の**水深**が船の喫水 `Boats.draft`（1 m）未満なら船の弧を置かない（渡る費用はかかる。P4.1 で幅 50 m の規則から変更）。
  渡河の費用は幅で決める（変えていない。浅瀬か渡し船かの違いは渡河の基本費用 1000 m に含まれるとみなす）。
- 橋：道路の作用の名前のラベル（`"roads"`）の弧は渡河費用が `BRIDGE_FACTOR`（0.1）倍（`"roads.access"` は橋ではない）。道路が川を横切る
  点に最も近い水の中のメッシュ節点（メッシュ辺長の中央値以内）を橋の節点とし、その節点で課す半分の費用は、どの弧でも
  `BRIDGE_FACTOR` 倍にする（道路を外れた旅人も橋を使う）。`rivers` は `after=("roads",)`（任意の制約）を宣言するので、道路があれば
  その後に走り、なくても動く。
- ラベル：船の弧 `"rivers"`、乗り場 `"rivers.access"`。重みを上げた地形の弧は `"rivers.crossing"`、道路の弧は `"rivers.bridge"` に
  付け替える（`arc_mesh` は保つ）。他の作用の弧はラベルを保つ。道路だけを通す城壁の門は `gate_labels=("roads", "rivers.bridge")` とする。
- 埋め込んだ本流と地物だけの区間の継ぎ目で船を乗り継ぐには、継ぎ目の河川の節点をメッシュの節点（制約曲線の頂点）に置く。

### `eranshahr.space.routing`（P2d で有向に変更）
- `RoutingGraph(coords, n_mesh_nodes, arcs, weights, *, node_costs, arc_mesh=None, arc_label=None, labels=("mesh",))`：
  **有向グラフ**。弧 `(tail, head)` ごとに重みを持つので、向きで費用が違ってよい（川の上り下り、一方通行、片道の通行料）。
  節点 0..n_mesh_nodes−1 はメッシュの節点（同じ番号・座標）、それ以降は道路・河川などの追加節点。
  `node_costs` は節点ごとの地形コスト（1 m あたり、正で有限。`layers.names.MOVEMENT_COST`）。重みは正で有限（csgraph では重み 0 と弧なしが
  区別できないため。通行不能は弧の削除で表す）。平行弧は可で、経路では最小を使う。
- 弧の記録：`arc_mesh[k]` は弧が沿う `mesh.edges` の添字（どちら向きでも。メッシュの辺でなければ −1）。`from_mesh` ではメッシュの辺 e が
  弧 2e（`i → j`、`i < j`）と 2e+1（`j → i`）になる。弧を消しても対応は保たれ、`arcs_of_mesh_edges(mesh.tag_edge_ids("river"))` で
  両向きの弧を引ける。`arc_label[k]` は `labels` への添字で、弧を足したもの（`"mesh"`、`"roads"`、`"roads.access"`、作用の名前）。
  `arcs_labelled(label)`、`label_of(k)`。
- 構築と変換：`from_mesh(cost: MeshField, *, rings=1)`（重み＝辺長 × 両端のコストの平均、両向き同じ重み。`rings ≥ 2` なら
  **長い弧**も足す：メッシュの辺で 2..rings 歩離れた節点の組 `i < k` のうち、線分が領域内（`mesh.locate_tol` まで）にあるものを
  両向き（(順, 逆) の組、`(i, k)` の順、辺の弧の後）、重みは線分に沿った P1 のコストの厳密な積分、ラベル `LONG_LABEL = "mesh.long"`、
  `arc_mesh = −1`。P4 で追加）、`with_nodes(coords, costs=None)`、
  `with_arcs(arcs, weights, *, label)`（一方向）、`with_edges(edges, weights, *, label, reverse_weights=None)`（両向き。(順, 逆) の組で
  続けて足す。逆向きの重みの既定は同じ重み）、`without_arcs(indices)`、`with_weights(weights)`、
  `with_access(nodes, *, label, extra=0.0)`（節点を最寄りのメッシュ節点 m と両向きの弧で結ぶ。重みは
  `max(距離, MIN_ACCESS_REL × L) × node_costs[m] + extra`。`extra` は乗り降りの割増、例えば渡河の半分）、
  `arcs_crossing(polyline, *, closed=False)`（城壁用。接触も交差。両向きの弧を返す）、`arc_tree`（弧の線分の STRtree）。
- `with_network(network, *, access_spacing=None, label="roads", access="points")`：道路を自身の `tol` で折れ線化し、`access_spacing` が
  あればその間隔以下に節点化（`densify`）。区間ごとに重み「長さ × `cost_factor`」の弧を両向き（(順, 逆) の組）、辺の `one_way` が 0 でなければ
  `start` から `end` への向きだけ。節点の乗り降りは `with_access` でラベル `f"{label}.access"`。`access="points"`（道路。`access_spacing` 必須）は
  全節点を、`access="nodes"`（水路・鉄道など乗り場でだけ乗り降りする網）は網の節点だけをつなぐ。
- 問い合わせ：`to_csgraph(*, long_arcs=True)`（行＝始点、列＝終点。平行弧は**最小**。対称とは限らない。`long_arcs=False` は
  `"mesh.long"` の弧を除く（局所交換のような最近傍の過程用）。キャッシュ）、`nearest_nodes`、
  `shortest_path(start, end) -> Route`（start から end へ、弧の向きに沿って）、`costs(sources, targets) -> (S, T)`（各出発点から各目的点へ）。
- `densify(points, spacing)`：各区間に等間隔の点を挿入し、隣り合う点を `spacing` 以下にする（元の頂点は厳密に保つ）。
- 実装での決定：`with_network` の追加節点は、道路網の節点（ID 昇順、孤立した節点も含む）の後に各辺の内部点
  （`ids` 順、辺に沿った順）。メッシュ辺長の中央値 L は `arc_mesh >= 0` の弧から（なければメッシュ節点どうしの弧、
  それもなければ 1 m）。長さ 0 の道路区間も `MIN_ACCESS_REL`（1e-9）× L を下限にする。`costs` は同じ出発点を 1 回だけ Dijkstra で解く。
- `Route(cost, nodes, coords)`：到達不能なら `cost == inf` で空。`reachable`、`length`。
- 精度：メッシュの辺だけに沿った最短経路は直線より最大約 15%（正三角形に近いメッシュで 2/√3）長く、向きにも依る。平らな地形では
  最短経路が真っすぐな辺の列（領域の境界、粗密のあるメッシュの揃った辺）に引き寄せられる。`rings=2` の長い弧で、サーサーン朝の
  メッシュ（一様なコスト、200 km 以上の組）の比は中央値 1.052 → 1.010、p90 1.110 → 1.025、最大 1.160 → 1.036（弧は 3 倍）。
  経路の比較は余裕を持って行う。
- 長い弧と作用：作用は弧を幾何（線分）で扱うので、長い弧にも辺の弧と同じに効く（城壁は線分が交われば切る・割増、河川は線分の
  水の区間ごとに渡河費用）。河川の作用は長い弧のラベルを `"mesh.long"` のまま保つ（渡河費用は払う）。`gate_labels` で門を通す
  ラベルを限るときは `"mesh"` と同じく `"mesh.long"` も挙げる。

## 3. 担当の分担（ファイルは重ならない）

| 担当 | 本体（骨格を埋める） | テスト（新規ファイル） |
|---|---|---|
| impl-mesh | `mesh/builtin.py`、`mesh/io.py`、`mesh/backend.py`（拡張のみ）、`plugins/eranshahr-gmsh/**` | `tests/mesh/test_backends.py`（全 backend で回す）、`tests/mesh/test_backends_builtin.py`、`tests/mesh/test_io.py`、`plugins/eranshahr-gmsh/tests/**` |
| impl-fields | `mesh/fields.py`、`mesh/assembly.py`、`mesh/project.py` | `tests/mesh/test_fields.py`、`tests/mesh/test_assembly.py`、`tests/mesh/test_project.py`、`tests/layers/test_mesh_field_layer.py` |
| impl-partition | `features/cut.py`、`features/topology.py`、`features/partition.py` | `tests/features/test_cut.py`、`tests/features/test_topology.py`、`tests/features/test_partition.py`、`tests/features/test_partition_edits.py` |
| impl-areanet | `features/area.py`、`features/network.py`、`space/routing.py`、`features/base.py` の `apply_effects`/`apply_routing_effects` | `tests/features/test_area.py`、`tests/features/test_network.py`、`tests/space/test_routing.py`、`tests/features/test_effects.py` |
| 統合 | （モジュールをまたぐ検査のみ） | `tests/integration/test_p2_end_to_end.py`（gmsh が要る。無ければ skip） |
| P2c（後段） | `examples/walls.py`、`examples/dams.py`、`examples/canals.py`（コアを変更しない。`examples` はリポジトリ直下のパッケージで、pytest の `pythonpath` と mypy・ruff の対象に入れてある） | `tests/examples/test_*.py`（`import examples.walls` のように読む） |

契約担当の持ち物（実装済。変更は本書の改訂を伴う）：`plugins.py`、`space/projection.py`、`mesh/spec.py`、
`features/spline.py`、`features/ids.py`、`features/base.py`（作用の適用 2 関数を除く）、`layers/base.py` の
`Layer.mesh`/`Layer.integrate`、`layers/override.py` の `OverriddenLayer.mesh`、`space/routing.py` の構造部分、
各 `__init__.py`、`tests/conftest.py`、`*_contract.py` のテスト、`tests/test_plugins.py`、
`tests/test_license_boundary.py`、`tests/features/test_spline.py`、`tests/features/test_ids.py`、`tests/mesh/test_spec.py`。

並行作業の注意：
- impl-fields は builtin backend の完成を待たずに `rectangle_mesh` で開発し、仕上げで `make_square_mesh` フィクスチャ
  （全 backend）に切り替える。
- impl-partition と impl-areanet はどちらも `MeshField.integrate` を待たずに `features.cut` の重みで検証できる。
  impl-areanet の `AreaLayer.overlap_fractions` は `PartitionLayer.geometry` に依存するので、それまでは
  `FeatureLayer` を満たす簡単な代役（テスト内のクラス）で開発する。
- `RoutingGraph.from_mesh` は `MeshField` の値を読むだけなので、impl-fields の骨格の完成を待たない。

## 4. テストの方針

- 置き場所は `tests/<パッケージ>/`。`__init__.py` は置かない（`--import-mode=importlib`）。
  共有のヘルパーは `tests/conftest.py` のフィクスチャにする（テストファイル間で import しない）。
- hypothesis：プロファイル `default`（200 例、期限なし）と `thorough`（5000 例）。テストに `max_examples` を書かない。
  座標は整数格子から作る（`st.integers(-1000, 1000).map(float)` など）と、非正規化数による偽の失敗を避けられる。
- backend に依存しないテスト：`mesh_backend_name`（発見できる全 backend でパラメータ化）か
  `make_square_mesh`（一辺 100 km の正方形を `h` で張る）を使う。gmsh が入っていれば自動で gmsh でも回る。
- 完了条件とテストの対応：

| 完了条件 | 担当 | テストの書き方 |
|---|---|---|
| 解析関数の積分誤差が O(h²) で減る | impl-fields | 全 backend で h を 1/2 ずつ 3〜4 段。滑らかな関数の節点補間の積分、または**整合質量**の L2 射影の誤差の log–log 傾きが 1.8 以上（集中質量は非構造メッシュで O(h) なので使わない） |
| 拡散だけなら総量を保存 | impl-fields | ランダムな非負の初期値で `diffusion_step` を数十回（全 backend）。`∫u` の相対変化 < 1e-10。非負性は `rectangle_mesh` でだけ検査する |
| 核関数の射影で総量を保存 | impl-fields | `project_kernels` の 3 分類それぞれ：内部の核は相対 1e-12、境界をまたぐ核（σ ≥ h）は erf で求めた割合と `1e-4 × mass`、細い核は中心が内なら全量・外なら 0 |
| 同じ場のテストが builtin と gmsh で通る | impl-fields / impl-mesh | 上の 3 つを `make_square_mesh` で書く |
| 全面の積分の和＝全体の積分 | impl-partition | `from_mesh` に `split_face` を何度か適用した分割で、`sum(integrate) == field.integrate()`（相対 1e-10） |
| 制御点を動かしても総面積と総積分が不変 | impl-partition | hypothesis で内部制御点をランダムに動かす（不正なら `TopologyError` を期待）。成功時は総和が不変 |
| 自己交差・市域の重なりを検出して拒否 | impl-partition / impl-areanet | 交差させる移動、重なる追加・変形が `TopologyError` になり、元のレイヤが不変 |
| 道路を足すと沿線の経路コストが下がる | impl-areanet | 一様コストのメッシュで A→B の費用を測り、A–B を結ぶ `cost_factor` が地形の半分以下の道路を足すと下がる（メッシュ経路の 15% の過大評価より大きな差で比べる）。離れた 2 点の費用は不変 |
| 曲線が全制御点を通り、区間内に尖点・自己ループがない | 契約（済） | `tests/features/test_spline.py`（hypothesis） |
| 城壁・ダム・水路がコアに手を入れずに動く | P2c | `examples/` から公開 API だけを使う（`tests/examples/test_public_api.py` が `ast` で検査する：`eranshahr` からの import は各モジュールの `__all__`（なければ `_` で始まらない名前）か公開のサブモジュールに限り、`eranshahr` 由来の名前の `_` 属性を読まない。`src/eranshahr` と `plugins/` は `examples` を import しない）。`plugins.registered` で作用と地物の種類を登録し、**名前で**コアから使う（`apply_routing_effects(["roads", "walls"], ...)`、`apply_effects(["dams"], ctx)`、`feature_kind("wall")`） |
| （backend の品質） | impl-mesh | backend のテスト群で全 backend の最小角が 10° 以上 |
| 有向経路（P2d） | P2d | `tests/space/test_routing_graph_contract.py`・`test_routing.py`：弧は向きを持ち（行き 1、帰り 3 の有向 4 角形）、メッシュの辺は等しい重みの両向き、`one_way` の道路は片道だけ安い |
| 下りは上りより安い（P2d） | P2d | `tests/features/test_river_effect.py`：埋め込んだ本流では下り 0.1×L、上り 0.4×L ちょうど。地物だけの区間でも下り < 上り < 徒歩 |
| 渡河はちょうど 1 回分（P2d） | P2d | 埋め込み・地物だけの両方、幅 30/200/1000 m、往復とも、徒歩の経路との差が `crossing_distance(w)` と相対 1e-9 で一致。局所の幅（線形の縦断）で決まる |
| 一つの規則（P2d、レビューの指摘 1〜7） | P2d | `tests/features/test_river_effect.py`：道路の乗り場の弧も払い橋ではない（`test_road_access_arcs_pay_the_crossing_and_are_no_bridges`）、平行な 2 本の本流は 2 回（`test_two_parallel_stems_cost_two_crossings`）、合流点は最も広い線の幅（`test_a_confluence_node_has_the_widest_lines_width`、支流が広い場合も）、共有節点は 1 回（`test_a_node_shared_by_several_edges_counts_once`）、メッシュ節点の近く（±5e-6〜40 m）でも両向き 1 回（`test_a_line_near_a_mesh_node_costs_one_crossing_both_ways`）、線に沿えば 0（`test_walking_along_a_line_costs_nothing`）、本流の節点に触れる弧も地物だけの区間を払う（`test_arcs_touching_a_stem_node_pay_for_feature_only_reaches`）、水の中かは距離で決める（`test_wetness_is_decided_by_distance_not_by_the_buffer_polygon`）、水の中の節点からの乗船は割増なし（`test_boarding_from_a_wet_mesh_node_pays_no_second_half`）。水路の乗り場：`tests/examples/test_canals.py::test_a_canal_landing_in_the_river_pays_the_whole_crossing` |
| 一様でない地形費用（P2d） | P2d | `test_halves_use_their_own_ends_cost_and_interior_crossings_interpolate`（半分はその端点の費用、内部は補間）、`test_boat_arcs_cost_the_mean_of_their_ends`（最大ではなく平均） |
| 本流・支流・合流・水路の組み合わせ（P2d） | P2d | `tests/examples/test_canals.py::test_one_rule_for_stems_reaches_confluences_and_landings_in_any_input_order`（全順列で同じグラフ、各渡河が 1 回分）、`test_canal_arcs_pay_river_crossings_when_ordered_before_rivers`（後に順序付けた水路は課金されない） |
| 下流順の同順位（P2d） | P2d | `tests/features/test_river.py::test_downstream_order_breaks_ties_by_smallest_ready_id`（ヒープの順。ID 順・FIFO・LIFO と異なる例） |
| 岸に沿って歩けば 0（P2d） | P2d | 航行できない幅では両向き、航行できる幅でも短い移動は徒歩と一致し、長い移動は徒歩より高くならない |
| 橋で渡河が下がる（P2d） | P2d | 道路に沿った費用の差が `BRIDGE_FACTOR × crossing_distance(w)`。埋め込んだ本流では橋の節点に入る弧・出る弧の半分 × `BRIDGE_FACTOR` |
| 細い区間に船がない（P2d） | P2d | 幅 25 m で `"rivers"` の弧も乗り場もなく、渡る費用はかかる。細→太の縦断では 50 m を超えた下流にだけ船の弧 |
| 河川の巡回の拒否・幅・帯（P2d） | P2d | `tests/features/test_river.py`：巡回を作る `add_edge` と構築が `TopologyError` で元は不変。幅は弧長で線形、分割で連続。一定幅 w・長さ L の直線の帯の面積が w·L（相対 1e-9） |
| 作用の順序（P2d） | P2d | `tests/features/test_effects.py`：全順列で同じ順、依存する作用は依存先の上書きを見て依存しない作用は見えない（値と出所の連鎖の順）、巡回・欠けた依存・同名・自己依存の `EffectOrderError` |
| `after`/`before`（P2d） | P2d | `test_after_and_before_order_present_effects_and_ignore_absent_ones`（相手があれば順序、なければ無視、`effect_order_graph` の辺と出所・祖先）、`test_a_mixed_cycle_error_spells_out_the_path_and_its_declarations`（`depends_on`/`after`/`before` の混じった巡回で、巡回路と各辺の宣言の種類・宣言した作用、全順列で同じ文）、`test_soft_ordering_errors` |
| 祖先だけが見える（P2d） | P2d | `test_overrides_hooks_see_their_ancestors_through_soft_edges_and_nothing_else`（`after`、相手側の `before`、混じった辺の推移。先に適用されても祖先でない作用は見えない）、`test_routing_hooks_see_their_ancestors_overrides`（経路のフックの `ctx.layers`。文脈にない層への上書きは除く）、`test_routing_hooks_see_every_earlier_effects_arcs_ordered_by_name`（弧は無関係な先行作用のものも見え、順は名前か宣言で決まる） |
| 埋め込んだ川（P2d、統合） | 統合 | `tests/integration/test_p2_end_to_end.py`：gmsh の川の制約に沿う `RiverLayer` で、全てのタグの辺に両向きの船、渡河 1 回分、下り < 上り/2、王の道に橋 |
| モジュールをまたいで動く | 統合 | `tests/integration/test_p2_end_to_end.py`：海岸と川を制約にした gmsh メッシュ（架空のメソポタミア、200×150 km）に、ラスタと 3 分類のガウス核を射影し、3 面の分割（境界を海岸と川に吸着）、川をまたぐ市域、道路網を作る。面ごとの積分の和＝全体（相対 1e-10）、市域の面割合の和＝1、`"roads"` 作用で道路沿いの費用が半分未満、上書きの作用の名前が `Sample` の出所に出る |

## 5. 要件・方針からの判断と逸脱

- **メッシュは海を含む**（ブリーフどおり）。当初の `requirements.md`/`plan.md` の「内蔵の生成器は海陸で切り分ける」とは異なる
  （両文書は P2 の完了時に直した）。海陸は場として持ち、海上の経路を扱えるようにする。
- builtin backend はサイズ関数を受け付けない（`UnsupportedSpec`）。暗黙に一様化せず、利用者に
  `spec.with_uniform_size(h)` を明示させる。制約についても同様に `spec.without_constraints()` を使わせる。
- 例外名：`UnsupportedSpec` はブリーフの名前を保った（ruff N818 を行単位で抑止）。他は `...Error`
  （`NonConformingMeshError`、`TopologyError`、`PluginError`）。
- `SourceKind.MODEL` を追加した（系による変更の出所。P1 の振る舞いは変えない）。
- `Layer.integrate` にキーワード引数 `tol` を足した（曲線領域の折れ線化の細かさ）。
- 曲線の大域パラメータは区間ごとに一様（u = 区間番号 + 局所パラメータ）。C¹ は節点パラメータについて成り立ち、
  u については接線の向きの連続（G¹）になる。
- 分割の辺の番号は `int`（ブリーフの「符号付き辺番号」のため）。ラベルを付ける対象である面・市域・道路は `FeatureId`。
- 道路の `cost_factor` はブリーフどおり「重み＝長さ × cost_factor」とし、単位を「1 m あたりのコスト」（コスト場と同じ）と定めた。
- 経路グラフは当初は無向としたが、P2d で有向にした（川の上り下り、一方通行）。メッシュの辺は等しい重みの両向きの弧、道路は既定で両向き。
- 河川（P2d）：**安定した本流だけをメッシュに埋め込み、流路が動く区間は地物だけにする**。川幅はメッシュより細かいので、渡河は
  場ではなく河川レイヤの幅から費用を課す。規則は一つ（水の中の端点で半分ずつ、内部の交差で 1 回分、全ての線をまとめて `eps` で判定）で、
  埋め込みか地物だけかは費用に効かない（当初は両者で別の規則だったが、継ぎ目で無料・半額・二重の渡河が生じたので統一した）。
  川は線で、メッシュより広い水域は `AreaLayer`。重みを上げた弧はラベルを `"rivers.crossing"`/`"rivers.bridge"` に付け替える
  （弧ごとのラベルは 1 つなので、元のラベルは失われる。メッシュの辺との対応 `arc_mesh` は残る）。
- 作用の順序（P2d）：呼び出し側の並べ方ではなく宣言で決め、同順位は名前順。必須の `depends_on`（集合になければエラー）と、
  任意の `after`/`before`（あれば従う）から一つの順序グラフを作る。フックが見る上書きは順序グラフの祖先のものだけ。
  経路のフックは逐次なので先行する作用の弧は全て見え、無関係な作用の順は名前で決まる（必要なら宣言する）。
  城壁の例は既定で `after=("canals", "rivers", "roads")`、水路は `before=("rivers",)`、河川は `after=("roads",)`。
  上書きフックが見る層は依存先（推移的）の上書きだけを重ねたもの（全ての先行作用ではない）。
- 座標系 `crs` は `Mesh` と `MeshSpec` のメタデータとして持ち、生成と入出力で保たれることを検査する。
- 地物レイヤは自身の `tol` でだけ幾何を返す（`geometry(fid)` に `tol` 引数はない）。別の `tol` での折れ線化は
  交差・重なり・自己交差を生みうるため（レビューで実例を確認）。
- スプラインの分割は形を変えない：制御点での分割と開きは仮想点で厳密、任意の点での分割は `HermiteCurve` で厳密。
  分割の面の分割が隣の面を変えず、道路網の交差の分割が新たな交差を生まないため。
- 拡散の非負性は契約にしない（制約付きメッシュでは成り立たない）。保存則だけを全 backend で保証する。
- `.msh` は gmsh 2.2 形式（meshio の 4.1 形式は混在セルのタグを往復できない）。
- `Mesh` は連結でくびれのないものに限り、`MeshSpec` は接するリングと `1e-3 × min_size` 未満の特徴を拒む。
  実データ（P3）は読み込み側で吸着・単純化してから渡す。
- 経路グラフは弧ごとにメッシュの辺との対応とラベルを持つ（作用がタグの辺を探し、追加した弧を説明できるように）。
- 作用はプラグイン名で読み込める（`load_effects`）。地物の種類のプラグインは `FeatureKind` を返す（空のレイヤは作れないため）。

## 6. 未決事項（実装中に決めてよい。決めたら本書に書く）
- ~~`mesh/io` で crs を保存する具体的な方法~~ → 決定：`.msh` の物理名（次元 2・番号 0）にパーセント符号化して保存（§2 `mesh.io`）。
- `PartitionLayer` で次数 2 の頂点を併合（辺をつなぐ）するかどうか。現状は残す。
- 経路の「アクセス辺」の重みの付け方の妥当性（P4 の交易モデルで見直す）。
- **作用ごとの設定**（引数なしのプラグインのファクトリにコンストラクタ引数を渡す口。§7 の書きにくさ 1）は、具体的な必要が出るまで
  意図して保留する。それまでは設定を地物の属性に置くか、モジュールの定数（河川の費用モデル）にするか、作用を直接作って渡す。
- 河川の費用モデルの定数（`crossing_distance` の 1000 m と 20 倍、橋 0.1、下り 0.1・上り 0.4、航行 50 m）は目安。P3/P4 で史料と照らして見直す。

## 7. P2c の結果：拡張 API の検証（`examples/`）

コア（`src/eranshahr/`、`plugins/`）を一切変更せずに 3 つの例を書き、`tests/examples/` のテストが通った。
その後のレビューで、書きにくさ 4（乗り場だけの網）をコアの追加 API で解消し、水路はそれを使うように書き換えた（下の 4 と 10 を参照）。
ダムは軸がメッシュの節点を通るとき（軸上の節点を 1 節点の「水域」と数えて拒んでいた）を直し、軸上の節点はダムの一部として
どちらの成分にも入れないことにした。
各例はサードパーティのパッケージと同じ形をとる：モジュールの `ENTRY_POINTS`（`{グループ: {名前: "module:attr"}}`）が
そのまま `pyproject.toml` の `[project.entry-points."eranshahr.features"]`／`."eranshahr.effects"` になる（docstring に例）。
`tests/examples/test_compose.py` は一時ディレクトリに `eranshahr_examples-0.0.0.dist-info`（`METADATA` と `entry_points.txt`）を
書いて `sys.path` に載せ、コアが **entry point の経路で**名前を解決することを確かめる（`describe` の出所が `"entry point"`、
配布物が `eranshahr-examples`）。各例のテストはプロセス内登録（`plugins.registered`）で同じことを名前で行う。

| 例 | 地物の種類（`eranshahr.features`） | 作用（`eranshahr.effects`） | 内容 |
|---|---|---|---|
| `examples/walls.py` | `wall` → `WallLayer`（開曲線・閉曲線の壁と門 `Gate(xy, width)`。`geometry` は門を除いた固い部分） | `walls` → `WallEffect(layer="walls", *, penalty=None, gate_labels=None, after=CUT_AFTER, depends_on=())` | 固い部分を横切る弧（両向き）を削除（`penalty` か壁の属性 `penalty` があれば重みを倍）。門は全通過か、`gate_labels` のラベルの弧（例 `("roads",)`）だけ通す。切るべき網の作用の後に走る：既定 `CUT_AFTER = ("canals", "rivers", "roads")`（任意の制約。P2d） |
| `examples/dams.py` | `dam` → `DamLayer`（ダム軸の開曲線。属性 `height` 必須） | `dams` → `DamEffect(...)` | `ctx.layers["elevation"]`（`ELEVATION`）を節点で読み、軸上の最低点＋高さ＝堤頂より低い節点を軸で切った連結成分に分け、最低点が高い方を貯水池、低い方を下流とする。`water_availability`（`WATER_AVAILABILITY`。P2d まで `water`）を貯水池で×`reservoir_factor`、下流 `downstream_reach` 内で×`downstream_factor`。出所は `dams.<ID>.reservoir`／`.downstream`。回り込み・解像不足・複数の谷は `ValueError` |
| `examples/canals.py` | `canal` → `CanalLayer`（`NetworkLayer` を包む） | `canals` → `CanalEffect(...)` | 水路の折れ線を `cost_factor` の両向きの弧（ラベル `canals`）として足し、乗り場（網の節点）だけを最寄りのメッシュ節点へつなぐ（`with_network(..., access="nodes")`、ラベル `canals.access`）。`before=("rivers",)` なので、川を横切る水路の弧と乗り場の弧も渡河を払う。`crop_yield` 層（`CROP_YIELD`。P2d まで `yield`）を水路から `irrigation_reach` 内で×`yield_factor`（重なりは最大値。積にしない） |

`test_compose.py` は `["roads", "canals", "walls", "dams"]` を名前だけで 1 つの世界に適用する（道路は門を通り、水門がなければ壁が水路を切る）。
P2d 以降、並べ方は意味を持たず `order_effects` が決める。引数なしの `walls` は `after=("canals", "rivers", "roads")` を宣言するので、
名前順の偶然ではなく宣言によって城壁が網の作用の後になる。

### P2c で見つかった書きにくさ（P4 の前に API へ反映を検討する）
コアを変えずに回避できたが、回避の仕方が不自然だった点。

1. **名前で引いた作用に設定を渡せない**（P2d：具体的な必要が出るまで**意図して保留**。§6）（`plugins.py:64` の `Factory = Callable[[], object]`、`features/base.py:441` の
   `load_effects`）。シナリオが `"walls"` を「`penalty=50`、門は道路だけ」で使うには、クラスを import して
   インスタンスを渡すか、`functools.partial` をプロセス内登録するしかない（entry point による分離が崩れる）。
   回避：設定を地物の属性に置く（壁ごとの `penalty`、ダムごとの `reservoir_factor` など）。案：`load_effects` に
   `(名前, kwargs)` を許す、または作用の設定をシナリオのパラメータとして渡す口を P4 で作る。
2. ~~**入力の層・地物レイヤの名前に規約がない**~~ → **解消**（P2d）：標準の層名と単位の表 `eranshahr.layers.names` を置き、
   ダムと水路の例の既定をその定数にした（§2 `layers.names`）。地物レイヤの名前（`"roads"`、`"walls"`）の規約はまだない。
3. **`NetworkLayer` を特殊化できない**：`kind: Final = NETWORK`（`features/network.py:120`）なので種類名を変えた子クラスが
   型検査を通らず、編集は `NetworkLayer.__new__(NetworkLayer)`（`network.py:203`）で基底クラスを返す。水路は包む形
   （`CanalLayer`）にして編集メソッドを 1 つずつ包み直した。さらに `RoutingGraph.with_network` は具象の `NetworkLayer` を取る
   （`space/routing.py:310`）ので、包んだレイヤは `.network` で剥がして渡す。案：`type(self)` で派生させる、
   `kind` を Final にしない、`with_network` を最小のプロトコル（`nodes`、`edges`、`ids`、`geometry`、`properties`）で受ける。
4. ~~**`with_network` のアクセス辺は全標本点に付く**~~ → **解消**：`RoutingGraph.with_network(..., access="nodes")` を追加した
   （網の節点だけを最寄りのメッシュ節点へつなぐ。`access_spacing` は省略可）。当初、水路は `with_nodes`／`with_edges` で
   約 30 行の重ね合わせを書き直し、非公開の下限 `_MIN_ACCESS_REL` の値を複製していたが、今は
   `graph.with_network(network, label="canals", access="nodes")` の 1 行で、乗り場の辺のラベルは `canals.access` になった。
5. **独立した線・点の地物の汎用レイヤがない**。壁とダムはそれぞれ `ids`／`geometry`／`properties`／検証／不変性を
   ほぼ同じ形で 100 行ほど書いた（`FeatureLayer` プロトコルは小さく満たしやすいが、土台がない）。
   案：位相の制約を持たない `LineLayer`／`PointLayer`（曲線＋属性、`kind` は引数）をコアに置き、プラグインが使い回す。
6. **`FeatureKind.layer_type` が `type[Any]`**（`features/base.py:198`）。`feature_kind("wall").layer_type(...)` は型が
   `Any` になり、構築の引数もレイヤごとに違うので、種類名だけからレイヤを作る汎用コード（シナリオのローダなど）は書けない。
   P2 の判断（空のレイヤを作らない）どおりだが、P3/P4 で地物をデータから読むときに構築のプロトコルが要る。
7. ~~**作用の順序を作用の側から宣言できない**~~ → **解消**（P2d）：`Effect.depends_on`（必須）・`after`/`before`（任意）と
   `effect_order_graph`/`order_effects`（§2 `features.base`）。
8. **メッシュの節点集合・等値線から領域を作る道具がない**。ダムは貯水池の節点集合を「3 節点とも入る三角形の和」の多角形に
   して `region_mask(PolygonRegion(...))` に渡し、連結成分も `mesh.edges` から scipy で自前で組んだ。境界は要素の解像度で
   ギザギザになる（P1 の等値線 `{z < 堤頂}` で三角形を切れば厳密）。案：`MeshField` の等値線領域・節点マスクから `Region` を作る補助。
9. 小さな点：属性は有限の `float` だけ（`features/base.py:70`）なので「通行不能」を `penalty=inf` で書けず、属性なし＝通行不能
   とした。~~経路グラフは無向なので、水路の上り・下りや一方通行の門の費用差は書けない~~ → **解消**（P2d：有向の経路グラフ）。`EffectContext` に異なる
   レイヤのクラスを混ぜた辞書リテラルを渡すと mypy が `dict[str, object]` と推論するので、`dict[str, FeatureLayer]` の注釈が要る。
10. リポジトリの設定：~~ruff の isort は `examples` を第一者と見なさない~~ → **解消**：`[tool.ruff.lint.isort]
    known-first-party = ["eranshahr", "eranshahr_gmsh", "examples"]` を足した。
    未解決：mypy は `tests/` の下に 2 つ目の `conftest.py` を置くと「Duplicate module named conftest」で止まるので、
    ディレクトリ単位のフィクスチャは置けない（entry point の導入フィクスチャは `test_compose.py` の中に置いた）。
