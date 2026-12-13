# P3 史実データ：API と決定事項

史実データを取得し、切り出し、メッシュ上の層と地物にするまでの仕様。コードは `src/eranshahr/data/`（MIT、gmsh を import しない）、
サーサーン朝の設定は `scenarios/sasanian.py`、概観の図は `scripts/p3_overview.py`。データの一覧とライセンスは
`docs/requirements.md` §6。

## 1. 使い方

```python
from scenarios.sasanian import Baseline, build

area = build()  # 初回は数十秒（gmsh のメッシュと射影）。以後はキャッシュから
run = Baseline().realize(area.layers, seed=0)
xy = area.projection.forward([(44.58, 33.09)])  # クテシフォン
run.layers["precipitation"].sample(300.0, xy)  # 300 年の降水量 mm/yr と出所
```

```sh
uv run python scripts/p3_overview.py --download   # 取得できるものを取得してから、図を data/cache/figures/ に書く
uv run pytest -m data                             # 実データの検査（既定では外す）
```

## 2. データの置き場所（`DataPaths`）

- `DataPaths(raw, cache)`。`DataPaths.default()` は環境変数 `ERANSHAHR_DATA_DIR` があればその下の `raw/`・`cache/`、
  なければ `./data/raw`・`./data/cache`。どちらも git の管理外。
- `raw/<source id>/`：取得したままのファイル（消してもよい。消すと再取得が要る）。`raw/hyde35/<variant>/` は手動で置く。
- `cache/<source id>/<variable>-<key>.npz` と同名の `.json`：切り出した製品。`cache/meshes/`：メッシュ（`.msh` + `.json`）。
  `cache/fields/`：メッシュへ射影した層。`cache/figures/`：概観の図。キャッシュは残す（raw を消しても読める）。

## 3. 出典（`DataSource`、プラグイン群 `eranshahr.datasources`）

`DataSource` はプロトコル（`eranshahr.data.source`）：`id`・`version`・`title`・`licence`・`variables`・`manual`
（`ManualDownload | None`）と、`remote_files(variable, times)`・`fetch(paths, variable, times)`・
`extract(paths, variable, bbox, times) -> Product`。組み込みの 6 つは `plugins.py` の `_BUILTINS` に登録し、
`get_source(name)`・`available_sources()` で引く。外部のパッケージは entry point で足せる。

| id | クラス | 変数 | 時刻 |
|---|---|---|---|
| `etopo` | `Etopo2022` | `elevation`（m） | なし（静的） |
| `chelsa` | `ChelsaTrace21k` | `bio01`（°C）、`bio12`（kg m⁻² yr⁻¹） | timeID の世紀の中央 |
| `hyde35` | `Hyde35(variant)` | `population_density`（m⁻²）、`cropland`・`total_irrigated`（割合 1） | HYDE の刻みそのまま |
| `hydrorivers` | `HydroRivers(region="eu")` | `reaches`（線と属性） | なし |
| `grwl` | `Grwl` | `centrelines`（点：lon, lat, width_m, lakeFlag, nchannels） | なし |
| `naturalearth` | `NaturalEarth` | `coastline`、`land` | なし |

- **取得**：`download(RemoteFile, dest)` は `.part` に書き、HTTP Range で再開する（206 なら続きを、200 なら最初から）。
  大きさと sha256 が分かっていれば確かめ、合わなければ消して `IntegrityError`。存在して大きさが合うファイルは取得しない。
- **手動取得**：HYDE は自動取得できない（ボット避け）。ファイルがなければ `ManualDownloadRequired`（`FileNotFoundError` の子）を投げ、
  メッセージに取得先（DOI）、置く場所、ファイル名、手順を書く。`fetch` も同じ例外で、揃っているかを確かめるだけ。
- **GRWL**：zip（約 1 GB）は落とさない。中央ディレクトリだけを Range で読み、範囲にかかる IMW タイル（`NH38` など：半球、
  4° ごとの帯の文字、UTM ゾーン）を `/vsizip/{/vsicurl/...}` で遠隔に読み、`raw/grwl/tiles/<tile>.npz` に保存する
  （zip にないタイルは空として保存）。Zenodo の 429 に備え、GDAL の再試行とこちらの指数バックオフを使う。
- **切り出し**：`extract` は bbox（lon/lat 度）で切り出し、`Product`（`.npz` と JSON の sidecar）を返す。キャッシュの鍵は
  `{source, version, variable, bbox, times, options}` の正規化 JSON の sha256（20 桁）。sidecar には鍵の元、ライセンス、出所の文、
  元ファイルの名前・大きさ・sha256、配列の sha256、属性（格子、単位、時刻）を書く。npz は無圧縮で zip の時刻を固定し、
  同じ入力からはバイト単位で同じファイルになる。`verify_product` で配列のハッシュを確かめられる。
- **時刻**：CHELSA の timeID は `time_id(Y) = floor(Y/100) + 1`（n は 100(n−1)〜100(n−1)+99 年、ID 20 は 1900–1990 年）、
  値の時刻は `snapshot_year(n) = 100(n−1) + 50`（ID 20 は 1945）。期間 [a, b] は ID `time_id(a)..time_id(b)` を読む。HYDE は
  期間の内側の刻みと、その外側で期間を挟む刻みを読む（時刻の単位 `years since ...`・`days since ...` を解釈する）。
  HYDE の層は範囲外の時刻で例外（`extrapolate="error"`）、気候と標高は端の値を保つ（`"clamp"`）。

## 4. ライセンス（`eranshahr.data.licence`）

- `Licence(spdx, attribution, citation, redistribution, url, notes)`。`redistribution` は `Redistribution` の
  `free`・`attribution`・`share-alike`・`restricted`（この順に厳しい）。
- 各出典の `licence` は製品の sidecar に書かれ、層（`HistoricalLayer`）と地物（`RiverData`）の `licences` に引き継がれる。
  層の出所 `Source(kind=HISTORICAL, name=<source id>, detail=...)` の `detail` の末尾に `licence <SPDX> (<区分>)` が入るので、
  標本ごとの出所からも分かる。
- `licences_of(obj)` は `Licensed`（`licences` を持つもの）、上書きの `base` の連鎖、`LayerSet` などの写像と列をたどって集め、
  厳しい順に返す。`licence_report(items)` は名前ごとの一覧と全体の区分、`check_export(items, strict=False)` は restricted を含めば
  `RestrictedDataWarning`（`strict=True` なら `RestrictedDataError`）。
- 決定：CHELSA-TraCE21k は配布元の表記が CC BY 4.0 と CC BY-SA 4.0 で揺れているため **CC-BY-SA-4.0 として扱う**（注記あり）。
  HydroRIVERS（HydroSHEDS v1 の独自ライセンス）は **restricted**：派生物の一部としての再配布だけが許され、データ単体の再配布はできない。
  河川の地物と、それから作った制約曲線を含むメッシュは、これを継ぐ。

## 5. 格子からメッシュへ（`eranshahr.data.grid`）

- `GridSpec(west, south, dlon, dlat, nx, ny)`：行は南から北。`GeoRaster(grid, values (T, ny, nx), times, units)` は
  `crop`・`aggregate(factor)`（NaN を除いた平均）・`sample` を持つ。
- `GridProjector.build(mesh, projection, grid, method)`：各セルを**投影した**四辺形として扱う（度をメートルとして扱わない）。
  - `"exact"`：セルの境界を密にして投影し、P1 の基底関数とセルの交わりを厳密に積分する（`cut_matrix`）。
  - `"centres"`：セル中心の重心座標と投影後の面積。セルがメッシュより十分小さいときの近似。
  - `"auto"`：交わるセルが 25 万以下なら `"exact"`。
- `project(values, density=..., fill=...)`：
  - 密度（人口など）：`u_i = Σ_c ρ_c · A_c^true · w_ic / A_c^proj / M_i`（`M` は集中質量）。セルの真の（楕円体上の）面積を
    使うので、領域内の総量（人数）が保存される。データのない所は `fill`（既定はエラー）。
  - 示強量（気温・降水量・標高）：重み付き平均 `Σ_c v_c w_ic / Σ_c w_ic`。全くデータのない節点は `fill` か例外。
- `HistoricalLayer(MeshFieldLayer)`：出所の種類は `HISTORICAL`、`licences` と `unit` を持つ。`blend_layers(name, lower, upper, q)`
  は `(1 − q)·lower + q·upper`（HYDE の不確実性。`q` はシナリオで `Uniform(0, 1)` などにできる）。

## 6. 河川（`eranshahr.data.rivers`）

`build_river_network(reaches, projection, bbox=..., options=RiverOptions(...), widths=GRWL の表, licences=...)` → `RiverData`
（`layer: RiverLayer`、`licences`、`provenance`、`reaches`（辺ごとの HYRIV_ID の列）、`width_from_grwl`（制御点ごと）、
`outlets`、`control_points`、`capped`（流量を抑えた辺、P4.1））。

1. 上流面積 `UPLAND_SKM >= min_upland_km2`（既定 10,000 km²）の区間を残し、bbox で切り、最長の部分を残す。
2. `NEXT_DOWN` と端点の一致から下流向きの DAG を作る。上流が 1 本だけの区間は前の区間に続け、合流から合流（または源流・出口）
   までを 1 本の辺にする。節点の ID は `rivernode:<源流の区間>`、出口は `rivernode:out.<区間>`、辺は `river:<最下流の区間>`。
3. 投影し、位相を保つ Douglas–Peucker（既定 2 km）で制御点にする。中心線は制御点を通る Catmull–Rom（交差するときは折れ線）。
4. 流量は各制御点が乗る区間の `DIS_AV_CMS`。川幅は GRWL の点（`lakeFlag` が 0 か 2）のうち半径 `grwl_radius`（既定 1 km）以内の
   中央値、なければ水理幾何 `w = a·Q^b`（`a = 7.2`、`b = 0.5`、最小 5 m。Moody & Troutman 2002、Andreadis et al. 2013）。
   どちらを使ったかを `width_from_grwl`、属性 `grwl_fraction`、出所の文に残す。
   **水深と流速**（P4.1）：連続式 `w d v = Q` を保ち、水理幾何の指数の比で `Q/w` を分ける（`d = c (a Q/w)^{f/(f+m)}`、
   `c = 0.27`、`f = 0.39`、`m = 0.11`、Moody & Troutman 2002。幅が水理幾何のものなら `d = 0.27 Q^0.39`、`v = 0.514 Q^0.11`）。
   **観測されない河道**（P4.1）：GRWL が制御点の `min_observed_fraction`（20%）未満でしか川を見ない辺で、水理幾何の幅の中央値が
   `unobserved_factor × grwl_min_width`（30 m、GRWL の検出の下限）を超えるものは、流量を幅 30 m の流量（17 m³/s）に抑える
   （属性 `discharge_capped`）。幅は自然流量（または GRWL）の幅のまま（灌漑と渡河が使う河道）で、抑えた流量から水深と流速だけを求める。HydroRIVERS（WaterGAP の自然流量）が乾燥した内陸流域で砂漠へ流す数百 m³/s（テジェン–ムルガーブ、
   ヘルマンドの末端、アラビアのワジ）を、航行できない浅い河道にするため。実データで 49 辺。GRWL は現代の観測なので、ダムや取水で
   細った川も抑えてしまいうる（`docs/p4-engine.md` §3.10）。GRWL がなければ何も抑えない。
5. **流路は現代のもの**（HydroRIVERS は 2000 年代の DEM から作られている）。古代の流路（ティグリス・ユーフラテス下流、カールーン
   など）が違う所は、シナリオが `RiverLayer` の履歴や上書きで直す。

## 7. 海岸と制約（`eranshahr.data.coast`）

- 陸（Natural Earth `land`）を投影し、開閉の形態演算（`clean` m）で細い岬・海峡・湾を取り除いてから、境界を領域の内側
  （`margin`）で切り、位相を保って単純化する。短い片と小さな島・湖は落とす。
- 河川の制約は本流（既定で上流面積 100,000 km² 以上）の制御多角形を、陸と領域の内側で切ったもの。
- `sanitize_constraints` は `MeshSpec` が拒む曲線（近すぎる頂点、短い辺、共有点以外での交差）を落とし、理由を `notes` に残す。
  衝突する 2 本では後の方（海岸を先に、川を後に並べる）を落とす。
- `land_fraction_field(mesh, land)`：節点ごとの陸の割合 `∫_land φ_i / ∫ φ_i`（厳密な切断積分）。積分は陸の面積。

## 8. 研究領域（`eranshahr.data.study_area`）

`build_study_area(config: StudyAreaConfig, paths, download=False, missing="raise"|"skip")` → `StudyArea`
（`mesh`、`spec`、`layers: LayerSet`、`features: {"rivers": RiverLayer}`、`feature_data`、`coastline`、`land`、`notes`、
`missing`、`mesh_path`、`products`、`licences`）。

- 外周は bbox を投影した多角形（辺ごとに `boundary_points_per_side` 点）。ベクタは bbox より 0.5° 広く読み、投影後に領域で切る
  （lon/lat で切ると、投影後の縁が外周の弦と合わず、境界の節点で陸の割合が欠けるため）。
- メッシュ：gmsh があれば海岸と本流を埋め込み、大きさは制約の近くで `fine_size`（5 km）、`transition`（60 km）かけて
  `coarse_size`（25 km）まで線形に増える。組み込みの backend（大きさ関数と制約を扱えない）では制約を**落とし**、一様な
  `builtin_size`（15 km）にして、そのことを `notes` に書く。メッシュは `mesh.io` で `cache/meshes/<name>-<key>.msh` に保存し、
  鍵は外周・制約・大きさ・backend・CRS のハッシュ。
- 層：`elevation`（ETOPO、15″ を 4×4 で平均）、`temperature`・`precipitation`（CHELSA、30″ を 2×2 で平均）、
  `population_density` と `population_density_lower`・`_upper`、`cropland_fraction`、`irrigated_fraction`（HYDE、密度として
  保存的に射影、データなしは 0）、`land_fraction`（Natural Earth）。射影した層は `cache/fields/` に保存する。
- **水域と水位**（P4.1、`eranshahr.data.water`）：`StudyAreaConfig.water_bodies`（`WaterBody`：名前、種の lon/lat、水位の層の名前、
  平らな湖面なら `surface` と `mean_depth`）と `water_levels`（水位の層）を与えると、`land_fraction` は Natural Earth ではなく
  水位と ETOPO の底から作る派生層になり、`water_depth`（水の部分の平均水深）と水位の層が層の集合に加わる。水位の層を上書きすれば
  海岸が動く。水域の状態（節点の水の割合、水深、水域の番号）は水位の組ごとに `cache/fields/water-<key>.npz`（鍵はメッシュ、
  ETOPO の製品、水域、水位）。**ETOPO 2022 の水域の表し方**（1′ に平均した値で確認）：海とカスピ海は水深（カスピ海の南の箱で
  −1046〜−32 m、海面基準。湖面 −28 m・最大水深 1025 m と整合）、ペルシア湾は −97 m まで。ウルミア湖（1268 m、北部は 1266 m）・
  ヴァン湖（1647.5 m）・バフテガーン（1558 m）は**平らな湖面**で底を持たない。ハームーンは干上がった底（470.5 m）。現代のダム湖
  （サルサール 44 m、アサド 299.5 m）も平らな湖面。平らな湖面の湖は岸からの距離に比例する合成の底を文献の平均水深に合わせて置く。
  水域を与えなければ P3 と同じ（NE の陸の割合）。
- `missing="skip"` なら、raw がない層を飛ばして `missing` に理由を書く（HYDE のない状態でも標高と河川で動く）。

## 9. サーサーン朝の設定（`scenarios/sasanian.py`）

`SASANIAN = StudyAreaConfig(name="sasanian", bbox=(38, 25, 62, 40), projection=sasanian_laea(), period=(200, 700))`、
`water_bodies=WATER_BODIES`（海、カスピ海、ウルミア、ヴァン、ハームーン）、`water_levels=WATER_LEVELS`（海 0 m、カスピ海は
Leroy et al. 2022 による時間の関数 −32 → −29 m、ウルミア 1274、ヴァン 1647.5、ハームーン 474。根拠と不確かさは
`docs/p4-engine.md` §3.11）、`build(paths, download, missing)`、`Baseline`（層をそのまま使い、`fish_productivity` を足す）、`PopulationEnvelope`（`hyde_q ~ Uniform(0, 1)` で
HYDE の lower と upper の間の人口）。地点の定数 `CTESIPHON`・`PERSEPOLIS`。

## 10. テスト

- 既定の `make check` は合成データだけで全ての読み手と変換を確かめる（`eranshahr.data.synthetic` が各形式の小さなファイルを書く。
  テストどうしで補助モジュールを共有できないため、コアに置いた）。`tests/data/`、`tests/scenarios/`、`tests/test_viz.py`。
- 実データの検査は `tests/data/test_real_data.py`（マーカー `data`、既定で外す）。raw がなければ理由付きで skip する。

## 11. 未決・既知の制約

- HYDE 3.5 のファイル名・変数名・単位・時刻の符号化は実ファイルで未確認（合成データで想定した形：変数ごとに 1 つの netCDF、
  `inhabitants/km2` か `km2`）。違えば `hyde.py` の `_FILES`・`convert_units` を直す。年は天文年として扱う（HYDE の「0 AD」は 0）。
- ~~埋め込んだ本流は制御多角形（折れ線）で、地物の中心線は Catmull–Rom なので、両者は制御点でだけ一致する。~~
  **P4 で解決**：実データで `rivers` 作用が「`river` の札のノードがどの中心線からも 1387 m 離れている」で落ちた。原因は、
  埋め込んだ本流（制御多角形）と地物の中心線（Catmull–Rom）のずれ。`RiverOptions.straight_min_upland_km2` を足し、
  研究領域では埋め込む本流（`river_constraint_upland_km2` 以上）の中心線を制御点を結ぶ折れ線（`Polyline`）にした。
  メッシュと HYDE のキャッシュの鍵は変わらない（河川の地物は毎回キャッシュから組み立てる）。同時に、長さの違う中心線を
  一度に扱えなかった `_water_stretches`（`shapely.multilinestrings` に不揃いの配列を渡していた）も直した。
  回帰テストは `test_large_rivers_can_be_straight_polylines` と `test_rivers_with_centrelines_of_different_lengths`。
- 実データのメッシュは境界の弦と HydroRIVERS の流路の交差などで落ちる制約がありうる（`StudyArea.notes` に出る）。

## 12. 実データでの検証で分かったこと（2026-12-13）

- **キャッシュだけで動く**：生データ（`data/raw/`、約 7.9 GB）は、切り出しと検証の後に削除した。全ての出典は、要求の内容だけからキャッシュの鍵を作り、生データを開く前にキャッシュを探す。HYDE は当初、生ファイルの時間軸から鍵を作っていたため、生データなしでは動かなかった。回帰テストは `test_hyde_extract_is_served_from_the_cache_after_the_raw_files_are_deleted`。
- **処理の版をキャッシュの鍵に含める**：`cache.PROCESSING_VERSION` をすべての鍵に含める。抽出処理を変えたらこの値を上げ、古いキャッシュを誤って再利用しないようにする。現在の値は 2。
- **細片セルを除外する**：HYDE の netCDF は経緯度を float32 で保存しているため、格子の原点が約 1e-3 セル（8e-5°）ずれている（例：38° が 37.99991 になる）。そのままでは、切り出しが範囲外の 1 列と 1 行を拾ってしまい、人口の総量が 0.66% 過大になっていた。`GridSpec.window` は、重なりが 0.5% セル未満のセルを除外する。
- **HYDE の時間軸**：年のラベル Y を、`days since 1-5-1`・暦 `365_day` で (Y−1)×365 日として格納している。暦を無視して 365.25 日で割ると、1 万年で約 7 年ずれる。`decode_times` は CF の暦を読む。BCE のラベルは天文年に直す（−1000 は −999）。これは `hyde_year` が担う。
- **HYDE 3.5 ファイルの実際の値**：
  - 単位は `capita_per_km**2`（人口密度）と `km**2`（耕地・灌漑）。
  - 属性 `version` は `HYDE3.4`、`description` は "HYDE3.4 test netCDF"、`license` は CC BY 3.0。Yoda のデータ記録（3.5、CC BY 4.0）とは食い違う。ライセンスの扱いは、データ記録の CC BY 4.0 に合わせる。
  - lower と upper の推計は、ファイル名が同じで中身では区別できない。ブラウザで取得したら、`NC_GLOBAL#source` に含まれる `gbc2025_7apr_{base,lower,upper}` で、どの推計かを確かめてから配置する。
- **西暦 300 年の値**（メッシュ上の値。`scripts/p3_overview.py` の出力）：

  | 地点 | 降水量 | 気温 | 人口密度 | 標高 |
  |---|---|---|---|---|
  | クテシフォン | 205.7 mm/yr | 24.6 °C | 16.1 人/km² | 30 m |
  | ペルセポリス | 485.8 mm/yr | 16.0 °C | 1.4 人/km² | 1773 m |

  研究領域（38–62E, 25–40N）の人口は、HYDE base で 845 万人。

