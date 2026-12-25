# P7 の任意の実行の backend：Modal（p7-modal）

所有者の指示（2026-12-20）：CPU の仕事は modal.com で回してよい。きっかけは手元の macOS が記憶の圧迫で落ちたこと（16 GB の
M2 Pro、P7 の窓 1 本が約 2 GB、漂流の段階 1 のプロセスが約 5 GB）。この段 `p7-modal`（ブランチ `p7-modal`、main 9e84c8c から）は
P7 の窓と漂流の表を Modal で回せる任意の実行の backend を作る。設計は `docs/global.md` §5.5 と決定の行（L36）・項目 16（L1411）。

- **凡例**（`docs/p7-fix.md` と同じ）：**観測事実**・**実装の性質**・**検証済み**・**仮説**・【仮置】・**要確認**・**要所有者確認**。
- **既定は切**：シミュレーションは実行器を使わない。今までどおり台本を直接回すと、計算は何も変わらない。既定の実行器は手元の
  `local`。Modal の SDK は本体の依存に入れない（プラグインの任意の extra、`uv` の群 `modal`）。

## 1. 要約

1. **作ったもの**：本体に小さな実行器のインターフェース（`eranshahr.executors`：`ScriptJob`・`Executor`・`LocalExecutor`、
   プラグインの群 `eranshahr.executors`、組み込みは `local`）。別パッケージのプラグイン `plugins/eranshahr-modal`（MIT、
   入口 `modal`）。仕事は「ある commit の台本の `main()` を引数つきで 1 回呼ぶ」。イメージは**その commit の追跡されたファイルと
   その `uv.lock`** から作るので、p7-burn・p7-drift の commit をそのまま回せる。結果は `data/cache/runs/` の**新しい**場所に戻り、
   `meta.json` に backend・イメージ・commit・機械を書く（§2）。
2. **上げたもの**（§3）：仕事が読むファイルだけ、私的な Volume `eranshahr-inputs` に **899 ファイル、3.29 GiB**。Reba は上げて
   いない（P7 の窓は Reba と HydroRIVERS が無くても**値が全く同じ**と手元で確かめた）。`cache/hyde35` は読みも触りもしない。
   最初は条件のはっきりしない入力（Spratt 2016）で止まったが、所有者の決定（2026-12-20：自分の私的な Volume は再配布ではない、
   監査は不要、止まるのは約 50 GB）で上げた。
3. **決定性**（§4、許容は事前登録）：
   - (i) Modal で同じ仕事を 2 回：P7 の窓（300 年）と smoke は**ビット同一**（P7 は片方がプリエンプトされて再実行された後でも）。
   - (ii) 手元の macOS（arm64）対 Modal（x86_64）：smoke は**通る**（合計の相対差 ≤ 1e-15）。P7 の窓は**落ちる**：世界の人口の
     相対差は最大 **1.6e-6**（許容 1e-9）。最初の記録（25 年後）から違い、ノードでは最大 28 %（人の少ないノード）。作物を知る
     ノードは同じ。
   - 漂流の小さな束は Modal で**動かない**：p7-drift の `window_flow` の検査（窓の成分の面積がキャッシュの全球の系と**ビット
     単位で同じ**こと）が x86 で落ちる。キャッシュは arm64 で作られた（§4.4）。
4. **費用と時間**（§5）：Modal の 1 コアは手元の M2 Pro の約 1.7 倍遅い（P7 の窓）。smoke の全費用は数セント。見積もり：p7-burn
   の 8 窓は 8 並列で約 4 時間・約 3 ドル（プリエンプトの再実行で最大その 2 倍）。漂流の段階 1 は 12 か月並列で約 3 時間・約 4 ドル、
   段階 2 は約 10 ドル（どちらも漂流の検査の扱いを決めた後）。
5. **所有者に決めてほしいこと**は §7（推奨を先に）。本番の実行はまだしていない。

## 2. 作ったもの（実装の性質）

### 2.1 本体：`eranshahr.executors`（MIT、新しい依存なし）

- `ScriptJob(script, argv, outputs, overrides=())`：`script`（リポジトリからの相対、例 `scripts/p7_burn.py`）を名前で import し、
  `sys.argv = [script, *argv]` で `main()` を呼ぶ。`outputs` は仕事が書くキャッシュからの相対の場所（例 `runs/<名>`）で、
  戻すもの。`overrides` は import した組の値の差し替え（smoke の仕事だけ。本番の仕事は空：台本そのまま）。
- 実行器（`Executor`）：`run(job, source, run_dir)`。`source` は commit・ブランチ・worktree の道（その `HEAD`。追跡された
  ファイルに未 commit の変更があれば断る）。worktree は**読むだけ**（`git rev-parse`・`git status`・`git archive`）。
- **私的なデータの場所**：仕事は `ERANSHAHR_DATA_DIR` の私的な場所で回る。`cache/` と `raw/` の各項目は本物への記号リンクで、
  `cache/runs` だけが空の新しい場所。固定の名前に書く台本（`p7_sea.py stage1` は `runs/p7-drift-stage1-r2` に書く）も、本物の
  走っている場所には書かない。終わった後で出力を新しい run の場所の `out/` に移す。
- **固定の環境**（どの backend でも）：`PYTHONHASHSEED=0`、BLAS/OpenMP のスレッド 1（`run_ensemble` と同じ変数）。
- **読んだファイルの記録**：仕事の中で、データの場所の下で読むために開いたファイルを記録する（Python の audit hook の `open`。
  GDAL は C で開くので `rasterio.open` と `pyogrio.raw.read` に渡された道も記録）。`reads.json`（相対の道 → 本物の道）。上げる
  ものの一覧はこれから作る（§3）。
- 実行の部分（`run_script_job` と下回り）は標準ライブラリだけ：このファイルをそのまま Modal のイメージに置いて走らせるので、
  この module の無い古い commit（p7-burn・p7-drift）も変えずに回る。
- `local` 実行器：commit を `build/executors/src/<commit>/`（gitignore）に `git archive` で出し、その `uv.lock` から
  `uv sync --frozen --no-dev` で環境を作り、子プロセスで回す。`GIT_CEILING_DIRECTORIES` で、そこから上の checkout の commit を
  拾わない。
- `plugins.py` に群 `eranshahr.executors` を足した（`GROUPS` の試験も）。

### 2.2 プラグイン：`plugins/eranshahr-modal`（MIT）

- 入口：`[project.entry-points."eranshahr.executors"] modal = "eranshahr_modal:ModalExecutor"`。Modal の SDK（Apache-2.0）は
  extra `modal`。本体の `pyproject.toml` の群 `modal = ["eranshahr-modal[modal]"]`。`dev` はプラグインを（SDK なしで）入れて試験する。
  mypy は `modal` を常に Any として読む（群が入っていてもいなくても `make check` が同じ）。
- `jobs.py`：二つの仕事の種類。
  - **P7 の窓**：`scripts/p7_burn.py window <名> --variant <v> --seed 0 --t0 -7200 --t1 0`（`docs/p7-burn.md` §4 の台本と引数。
    p7-burn の commit で回す）。出力 `runs/<名>`。
  - **漂流の段階 1**：`scripts/p7_sea.py stage1 --months <月…>`（`docs/p7-seafaring.md` §17・§17.7。p7-drift の commit）。出力
    `runs/p7-drift-stage1-r2`（私的な場所の中）。smoke だけ `--share`（台本の `STAGE1_SHARE` を小さく：組の引き方は台本の
    `stage1_pairs` のまま）。段階 2 はまだ台本が無いので、一般の `script` の仕事で回す。
- `backend.py`：`ModalExecutor`。
  - イメージ：`modal.Image.debian_slim(python_version="3.12")` → `uv==0.6.0` → commit の木を `/repo` に → `uv sync --frozen
    --no-dev` → 固定の環境 → 実行のファイル。イメージの作りの版は `2025.06` に固定（Modal の求め：2024.10 は断られた）。
  - 入力：Volume `eranshahr-inputs` を `/inputs` に**読むだけ**で付ける（足りない入力を計算してキャッシュに書こうとする仕事は
    失敗する：上げ忘れが黙って別の計算にならない）。
  - 出力：Volume `eranshahr-results` の `<仕事の ID>/` に書き、手元へ落とし、容器の SHA-256 と照らす。
  - `run`（待つ）、`spawn`＋`collect`（本番向け：手元が眠っても続く）、`probe`（容器の機械と数値の庫）。
  - 1 仕事 = 1 容器（1 関数の呼び出し）。CPU 1 物理コア、メモリ 4 GiB で試した（P7 の窓の Modal での最大 RSS は 4.6 GB：
  本番は 6 GiB を勧める。漂流は 6–8 GiB）。
- `--no-inputs`：データを読まない仕事（入力の Volume を付けない）。`--exclude`（手元）：データの項目を除いて回す。
- `volume.py`：上げる計画。`reads.json` の和集合（と、読まれた付属の JSON の `.npz`、§3.1）を、大きさとライセンス（付属の
  JSON の `licence`、無ければ監査の表、記録のため）つきで並べる。Reba・`cache/hyde35` があれば**上げない**。合計が上限（既定
  50 GB、所有者の止まる線）を越えても上げない。同じ大きさで既にあるファイルは送り直さない。
- `compare.py`：二つの run の出力を**値で**比べる（`.npy`・`.npz`・Parquet の配列、JSON の数と文字。時間・メモリ・コードの版・
  データの道の記録は飛ばす）。事前登録の判定（§4.2）。
- 命令：`uv run --group modal python -m eranshahr_modal {run,spawn,collect,probe,plan-upload,compare}`（§6）。

### 2.3 §5.5 の設計との違い

- §5.5 は `run_ensemble` のメンバーの実行器（`MemberExecutor`）を想定した。今要る仕事は台本（P7 の窓、漂流の表）で、
  アンサンブルのメンバーではない。だから台本の仕事の実行器を先に作った。`run_ensemble` は変えていない（メンバーの実行器と、
  同一性からデータの絶対の道を外すことは、アンサンブルを Modal で回すときに）。
- §5.5 の「コードは `uv.lock` から作ったイメージ」は、**その commit の** `uv.lock`（ブランチのコードをそのまま回すため）。

## 3. 入力と licence の監査

### 3.1 一覧の作り方

手元で同じ仕事を回し（`local` 実行器、読んだファイルの記録つき）、`reads.json` を集めた：

- P7 の窓：`data/cache/runs/p7modal-local-win300b/reads.json`（p7-burn e62fe13、`both`、−7,200 → −6,900、種 0）。
- Reba・HydroRIVERS 抜き：`data/cache/runs/p7modal-local-win300-noreba2/`（`--exclude cache/reba2016 raw/reba2016
  cache/hydrorivers raw/hydrorivers`）。**出力の値は全て `p7modal-local-win300b` と同じ**（`meta.json` の `inputs` の鍵も同じ）。
  `build_global_products(..., missing="skip")` が二つの製品を飛ばすだけで、P7 の窓はそれを使わない（**検証済み**、300 年）。
  - 途中の試み `p7modal-local-win300-noreba`（`raw/` を残した）は、Reba と HydroRIVERS の製品を生のファイルから作り直した
    （私的な場所の中、本物のキャッシュには書いていない）。値は同じだった。run の場所の `work/` に作り直した製品が残っている
    （手元だけ、コミットしない、消していない）。
- 漂流：`data/cache/runs/p7modal-local-drift10/reads.json`（p7-drift 6d7043a、段階 1、7 月、10 組）。外の固定の道
  `/Volumes/Transcend/eranshahr-data/work/ocean6-global`（`scripts/ocean7_global.py` の `WORK`）も読む：記録は `abs:` で残し、
  Volume では `abs/<道>` に置き、容器の中で同じ絶対の道に記号リンクを張る。
- 記録は `open` を見る。キャッシュは付属の JSON を読むとき製品の `.npz` が**あるか**を `stat` で確かめる（記録に残らない）：
  1 回目の Modal の実行が Natural Earth の製品が無いと落ちた（`p7modal-modal-win300-{a,b}`、`p7modal-modal-drift10-{a,b}`）。
  そこで、読まれた付属の JSON の `.npz` も上げる（`ocean-global` を除く：索引として読むだけ）。

（`data/cache/runs/p7modal-local-win300/` は道の誤りで台本が起動しなかった最初の試み。`p7modal-local-drift-m07/` は §4.2 の
訂正の前の漂流の試み。どちらも消していない。）

### 3.2 P7 の窓が読むもの（観測事実、278 項目、データの本体 1.19 GiB）

| 場所 | 大きさ | 出典とライセンス（リポジトリの記載） | 判定 |
|---|---|---|---|
| `cache/sealevel/crossings-e611…npz` | 809 MiB | 付属の JSON なし。配列の `spec`：ETOPO 60″（CC0）の海面の段と、`ocean-global` の海流の解（GLORYS12、Copernicus Marine、帰属のみ）からの渡海の弧（`time` は渡る時間の秒、暦の時ではない） | 可（帰属） |
| `cache/sealevel/walk-650d…npz` | 119 MiB | ETOPO 15″（CC0）の海峡の歩く表（`docs/p7-fix.md`） | 可 |
| `cache/etopo/subgrid_terrain-f6bc…npz` | 89 MiB | ETOPO 2022（CC0）＋ Natural Earth の陸（public domain） | 可 |
| `cache/sealevel/table-686f…npz` | 71 MiB | ETOPO 60″（CC0）の海面の表（`spec` の `bed`） | 可 |
| `cache/etopo/elevation-f6e9…npz` | 36 MiB | ETOPO（CC0） | 可 |
| `cache/sealevel/fishing-5ad0…npz` | 29 MiB | ETOPO（CC0） | 可 |
| `cache/fields/palaeo-*`（5 枚） | 68 MiB | CHELSA-TraCE21k（CC BY-SA 4.0 として扱う、記載が曖昧）＋ Beyer et al. 2020（CC BY 4.0、DataCite。「再配布の前に要確認」） | 条件つき可（帰属・SA） |
| `cache/meshes/p7-638f…npz`、`cache/fields/elevation-5990…npz` | 2 MiB | メッシュ・ETOPO | 可 |
| `cache/spratt2016/stack-5705…npz`、`raw/spratt2016/spratt2016-noaa.txt` | 0.1 MiB | Spratt & Lisiecki 2016（NOAA/NCEI）：**ライセンスの記載なし（要確認）。確かめるまで制限つき、手元だけ**（`data/sources/spratt.py`） | 記載なし。最初はここで止まった（§1 の 2）。所有者の決定で上げた |
| 付属の JSON（`beyer2020`・`chelsa`・`etopo`・`hydrorivers`・`naturalearth`・`ocean-global` 約 250・`spratt2016`・**`reba2016`**） | 各 < 0.1 MiB | 出所の記録（ライセンス・出所の文・元のファイルの名と SHA-256）。データの値は無い | Reba は**上げない**。他は可 |

- `cache/hyde35` は読まない（P7 は `GlobalDataConfig(hyde_layers=())`）。`cache/hyde35_global` も読まない。
- Reba の付属の JSON を読むのは `build_global_products(..., missing="skip")` が `cities`（city seeds）の製品を引くため。無ければ
  その製品は飛ばされ、P7 の窓の値は同じ（§3.1、検証済み）。Reba は上げていない。
- HydroRIVERS（HydroSHEDS v1、制限つき）は付属の JSON だけを読む。無くても値は同じ（§3.1）なので上げていない。

### 3.3 漂流の段階 1 が読むもの（観測事実、10 組・7 月）

| 場所 | 大きさ | 出典 |
|---|---|---|
| `cache/sealevel/crossings-e611…npz`・`table-686f…npz` | 881 MiB | P7 と同じ |
| `raw/glorys12/glorys12-clim_202311_uo-vo_global_15.8m.nc` | 404 MiB | GLORYS12（Copernicus Marine） |
| `cache/p7-sea/era5-wind-clim-07c4…npz`・`mask-0-7fea…npz` | 123 MiB | ERA5（Copernicus C3S）・ETOPO 60″ |
| `cache/ocean-global/` の系 1 つ・解 1 つと付属の JSON 245 | 68 MiB | GLORYS12 からの海流の解 |
| `abs:/Volumes/Transcend/eranshahr-data/work/ocean6-global/parts_f60/sea_0/`（576） | 744 MiB | ETOPO 15″ の粗い系 |
| `abs:…/ocean6-global/sea_0/r??c??.npy`（28 区画） | 42 MiB | ETOPO 15″ の海の mask |
| メッシュ・Natural Earth・ETOPO の付属の JSON | 2 MiB | |

本番の段階 1（12 か月、5,138 組）は `sea_0/` の区画をもっと読む（全部で 446 MiB）。段階 2 は 4 つの海面の `parts_f60/sea_*`・
`sea_*`（合わせて約 4.8 GB）と他の月・海面の解が加わる。

### 3.4 上げたもの（2026-12-20、Volume `eranshahr-inputs`）

899 ファイル、**3.29 GiB**（一覧：`build/logs/upload-plan-final.txt`、コミットしない）。大きいもの：

| 大きさ | 場所 | ライセンス（記録のため） |
|---|---|---|
| 809 MiB | `cache/sealevel/crossings-e611…` | ETOPO CC0 ＋ GLORYS（Copernicus Marine、帰属） |
| 744 MiB | `abs/…/ocean6-global/parts_f60/sea_0/`（576） | ETOPO 15″ CC0 から |
| 413 MiB | `cache/chelsa/bio{01,12,18,19}-…npz`（付属の JSON の相手） | CC BY-SA 4.0 として扱う |
| 404 MiB | `raw/glorys12/…global_15.8m.nc` | Copernicus Marine（帰属） |
| 297 MiB | `cache/beyer2020/{BIO1,BIO12,BIO18,BIO19,land_ice}-…npz` | CC BY 4.0 |
| 192 MiB | `cache/sealevel/{walk,table,fishing}-…` | ETOPO CC0 |
| 125 MiB | `cache/etopo/{elevation,subgrid_terrain}-…` | CC0 |
| 123 MiB | `cache/p7-sea/{era5-wind-clim,mask-0}-…` | Copernicus C3S（帰属）・CC0 |
| 68 MiB | `cache/fields/palaeo-*`（5）・`elevation-…` | CHELSA・Beyer・ETOPO から |
| 68 MiB | `cache/ocean-global/` の系・解（2）と付属の JSON（245） | Copernicus Marine（帰属） |
| 50 MiB | `cache/naturalearth/*.npz`（4）と付属の JSON | public domain |
| 42 MiB | `abs/…/ocean6-global/sea_0/`（28 区画） | ETOPO 15″ CC0 から |
| 0.1 MiB | `cache/spratt2016/stack-…`・`raw/spratt2016/spratt2016-noaa.txt` | 記載なし（所有者の決定で上げた） |
| 2 MiB | メッシュ | |

- 上げていない：Reba（`cache/reba2016`・`raw/reba2016`）、HydroRIVERS、`cache/hyde35`・`cache/hyde35_global`、他の全て。
- 結果の Volume `eranshahr-results` には仕事の出力だけ（smoke・P7 の 300 年・漂流の失敗のログ）。

### 3.5 Modal の作業場

- 観測事実：プロファイル `live` の作業場には、所有者（owner）の他に 2 人の member がいる（`modal workspace members list`。
  名前と連絡先はここに書かない）。Modal の Volume は作業場の member から読める。公開の URL・共有は作っていない。
- `~/.modal.toml` の権限が他の利用者に読める、と Modal の SDK が警告する（中身は読んでいない、変えていない）。

### 3.6 環境 `staging` への移動（所有者の決定 2026-12-20）

- 所有者の決定：作業場 `live` の環境（environment）`staging` を使う。プラグインは環境を設定で受ける：
  `ModalExecutor(environment=...)`、CLI の `--environment`、環境変数 `ERANSHAHR_MODAL_ENVIRONMENT`、既定は `staging`
  （`backend.DEFAULT_ENVIRONMENT`）。アプリ（`app.run(environment_name=...)`）と 2 つの Volume（`environment_name=...`）が
  その環境に作られる。`meta.json`・`pending.json` に `environment` を記録し、`collect` はそれを使う。
- 上げ直し：§3.4 と同じ計画（`p7modal-local-win300-noreba2` と `p7modal-local-drift10` の `reads.json`）を `staging` の
  `eranshahr-inputs` に上げた。**899 ファイル、3,529,096,832 バイト（3.29 GiB）**。確かめ（`plan-upload ... --verify`、
  Volume の再帰の一覧と計画の突き合わせ）：Volume に 899 ファイル・同じバイト数、欠け 0、大きさ違い 0
  （ログ：`build/logs/upload-staging.txt`）。
- `main` 環境で消したもの（どちらもこの段が 2026-12-20 に作った物、`modal volume delete --env main`）：
  - Volume `eranshahr-inputs`（899 ファイル、3,529,096,832 バイト、`staging` の写しと同じ）。
  - Volume `eranshahr-results`（78 ファイル、10,272,170 バイト：11 の仕事の出力とログ）。消す前に、67 ファイルが手元の
    run の場所に同じ大きさであることを確かめ、残りの 11 個（各仕事の `remote.json`）を各 run の場所の `remote.json` に
    落とした（以後 `_finish` が常に `remote.json` を残す）。記録：`build/logs/main-volumes-before-delete.txt`。
- `main` に残るもの：`eranshahr-jobs` の止まった一時アプリ 13 件（実行の履歴、Modal では消せない、資源も費用もない）。
  他のアプリ・Volume・環境（`payblis-relay` を含む）には触れていない。

## 4. 決定性の試験

### 4.1 何を比べるか

- 出力のファイルごとに**値**で比べる（`compare.py`）。zip の時刻・Parquet の書き手の記録などのバイトは比べない。時間・RSS・
  コードの版（`code`）・データの道（`inputs`：手元と Modal で道が違う）・指紋の記録は飛ばす。
- (i) Modal で同じ仕事を 2 回：全ての値がビット単位で同じこと。
- (ii) 手元の macOS（arm64、Accelerate／macOS の libm）と Modal（x86_64、OpenBLAS／glibc）：§4.2 の許容の中。

### 4.2 事前登録（2026-12-20、Modal の結果を見る前に commit）

| 仕事 | (i) Modal × 2 | (ii) 手元 vs Modal：通る条件 | 報告だけ |
|---|---|---|---|
| P7 の窓（p7-burn e62fe13、`both`、−7,200 → −6,900、種 0） | 全ての値がビット同一 | 世界の人口（`trace.npz` の 25 年ごと、ノードの和）の相対差が**全ての時点で ≤ 1e-9**（§5.5 の値） | ノードの人口の最大の相対差、最後の時点で違うノードの数、作物を知るノード×作物の違いの数、作物の労働の割合の最大の差 |
| 漂流の段階 1 の小さな束（p7-drift 6d7043a、7 月、`STAGE1_SHARE` 0.0002 = 10 組、`STAGE1_CHUNK` 10、9 設定。下の訂正） | 全ての値がビット同一 | 設定ごとに、着岸の数（組・月・ノード × 0–2・2–4・4–7 日）の差の絶対値の和 / 放った粒子の数が **≤ 0.01**（§17.3 の全ての割合の差はこれ以下） | 設定ごとの値 |
| データを読まない smoke（`scripts/modal_smoke.py`、9,801 ノード、400 年、種 0） | 全ての値がビット同一 | 合計の相対差が**全ての年で ≤ 1e-9** | 「定住」したノードの数の違い、最後の場の最大の相対差 |

- 結果を見た後で許容は変えない。落ちたら、落ちたと報告する。
- **訂正（2026-12-20、どの結果も比べる前）**：漂流の小さな束は最初 組の 0.1 %（51 組、束の分け目 100 組）にした。手元の 1 回目は
  20 分たっても 7 月の束が終わらず、止めた（世界に散った 51 組が 1 つの分け目で 80 より多い区画を通り、区画を作り直し続けた：
  `docs/p7-seafaring.md` §17.6 と同じ現象）。何も比べていない（`data/cache/runs/p7modal-local-drift-m07/`、読んだファイルの一覧
  だけ使う）。10 組・分け目 10 組にした。分け目は表を変えない（同 §17.6 の試験）。
- 背景（実装の性質と仮説）：乱数は鍵つきの流れなので、同じ数値の環境なら同じ。違う CPU の型では `exp`・`log`・BLAS の
  最後のビットが違いうる。閾値のある系では、それが離散の違いに育ちうる（§5.5）。Modal の容器は x86_64・AVX2・FMA（AVX-512
  なし、`probe` で観測）、Python 3.12.10、numpy 2.5.5、scipy 1.18.1、scipy-openblas 0.3.34（手元と同じ版の wheel）。

### 4.3 データを読まない smoke の仕事

`scripts/modal_smoke.py`（この段で足した、データを読まない）：鍵つきの乱数、場の `exp`・`log1p`、三角形の網のラプラシアンの
陰的な拡散（`scipy.sparse.linalg.factorized`）、ノードごとに引いた閾値を越えると「定住」して速く増える。P7 の模型の計算の
種類（乱数の流れ・超越関数・疎な解き・閾値）を小さくまねる。入力を上げなくても Modal で回せる。

### 4.4 結果（2026-12-20、観測事実）

容器：x86_64、gVisor、AVX2・FMA（AVX-512 なし）、Python 3.12.10、numpy 2.5.5、scipy 1.18.1、scipy-openblas 0.3.34。
同じイメージ（P7：`im-HnRvypW6KWv94UhaBdIHkQ`、smoke：`im-v2FtcVCTmifCa8w6XcCpQL`）。手元：M2 Pro、macOS、Python 3.12.10。

| 仕事 | (i) Modal × 2 | (ii) 手元 vs Modal | 判定 |
|---|---|---|---|
| smoke（`p7modal-modal-smoke-{a,b}`、`p7modal-local-smoke`） | **ビット同一** | 合計の相対差 最大 3.8e-16（7 年目から）。「定住」の年は全ノードで同じ。最後の場のノードの相対差 最大 4.3e-15 | (i) 通る、(ii) **通る** |
| smoke の大（38,881 ノード、1,500 年、時間を測るため、事前登録の外） | — | 合計 最大 1.0e-15、定住は同じ | （報告だけ） |
| P7 の窓 300 年（`p7modal-modal-win300-{c,d}`、`p7modal-local-win300b`） | **ビット同一**（c は途中でプリエンプトされ、Modal が入力を回し直した） | 世界の人口の相対差 最大 **1.57e-6**（最初の 25 年の記録から 1.6e-6、後は 5e-8〜1.3e-6）。最後の時点で 24,756 ノードのうち 18,687 が違う。ノードの相対差 最大 0.28（人の少ないノード）、99 % 点 1.7e-4。作物を知るノード×作物は全て同じ。作物の労働の割合の差 最大 0.0013。`mass.npy`（ノードの面積）が既に 3.9e-15 違う | (i) 通る、(ii) **落ちる**（許容 1e-9） |
| 漂流の小さな束（`p7modal-modal-drift10-{c,d}`、`p7modal-local-drift10`） | — | — | **動かない**（下） |

- P7 の (ii)：違いは面積（三角関数）の最後のビットから始まり、移住・飢饉・閾値で 25 年で 1e-6 に育つ。表では `migration` の
  `migrants` が年によって 0 と非 0 で分かれ、`famine_deaths` が 6.5 % 違う年がある。**仮説**：1e-6 の世界の差は、同じ backend の
  中の種の間の差よりずっと小さい（種の間の差は測っていない）。
- 漂流：両方の容器が最初の区画で `ValueError: the window's component areas differ from the global system's`（p7-drift の
  `src/eranshahr/ocean/globalfield.py` の `window_flow`、`np.array_equal(system.area[...], g_all.area[...])`）で止まった。手元では
  同じコード・同じ入力で通る。キャッシュの全球の系（`ocean-global-system-*`）は手元（arm64）で作られ、窓の面積は容器（x86_64）で
  計算し直される。**仮説**（強い）：面積の最後のビットが CPU で違い、ビットの等しさを求める検査が落ちる。P7 の `mass.npy` が
  3.9e-15 違うのと同じ種類。直すには p7-drift の側の変更が要る（§7 の 2）。この段では p7-drift の木を変えない。
- 時間：漂流の入力の読み込みは手元 37 秒、Modal 158 秒（Volume の最初の読み）。

## 5. 費用と時間

### 5.1 Modal の価格（modal.com/pricing、2026-12-20 に読んだ）

- CPU：1 物理コア（= 2 vCPU）あたり **$0.0000131/秒**（$0.0472/時）。最小 0.125 コア。
- メモリ：1 GiB あたり **$0.00000222/秒**（$0.0080/時）。
- 地域を選ぶと 1.15–1.75 倍、プリエンプトされない実行は 3 倍（使わない）。
- Volume：1 GiB・月 $0.09（月 1 TiB まで無料）。Starter は月 $30 の無料枠（この作業場の契約は見ていない）。
- 課金は要求と使用の大きい方。容器の起動から終わりまで。

### 5.2 実測（smoke）

| 仕事 | 手元（M2 Pro、混んだ機械） | Modal（1 コア） | Modal の費用（要求の大きさ × 容器の時間） |
|---|---|---|---|
| smoke 9,801 ノード 400 年 | 2.5 秒 | 3.5–4.3 秒 | 1 回 $0.00006 |
| smoke 大 | 8.3 秒 | 15.3 秒（1.85 倍） | $0.0002 |
| P7 の窓 300 年 | 274 秒（組み立て 40 秒、100 年ごと 83・73・74 秒）、最大 RSS 3.0 GB | 493 秒（組み立て 73 秒、100 年ごと 141・119・129 秒：**約 1.7 倍**）、最大 RSS 4.6 GB | 1 回 $0.011（4 GiB） |
| 漂流 10 組（失敗まで） | 64 秒、2.4 GB | 164 秒、3.9 GB | $0.004 |

- この段の Modal の費用（`modal billing report`、2026-12-20 の時間ごと、eranshahr のアプリ）：記録に出た分で **$0.03**、
  遅れて出る分を含めても $0.1 未満。Volume 3.3 GiB は無料枠（1 TiB）の中。
- プリエンプト：P7 の 8 分の仕事のうち 1 つが 1 回プリエンプトされた（Modal が回し直し、結果は同じ）。P7 の窓の台本は途中から
  再開できないので、長い仕事では回し直しの分だけ時間と費用が増える。プリエンプトされない実行は 3 倍の価格。

### 5.3 本番の見積もり（まだ回していない）

前提：1 コア、P7 は 6 GiB（$0.0952/時）、漂流は 8 GiB（$0.111/時）。Modal は手元の約 1.7 倍の時間。

| 仕事 | 手元（今の割り当て） | Modal | Modal の費用 |
|---|---|---|---|
| p7-burn の 8 窓（−7,200 → 0） | 1 本 約 2.1–2.2 時間（今の r2 の 100 年 105–111 秒）。2 本ずつ 4 回で約 9 時間 | 1 本 約 3.5–4 時間、**8 並列で約 4 時間** | 8 × 3.7 時 × $0.095 ≈ **$2.8**（プリエンプトの回し直しで最大約 $5.6。プリエンプトなしにすると約 $8.5） |
| 漂流の段階 1（12 か月、§17） | 1 プロセスで 18–24 時間 | 月ごとに 12 並列、1 か月 約 3 時間 → **約 3 時間** | 12 × 3 時 × $0.111 ≈ **$4** |
| 漂流の段階 2（§16.4：8 枚＋場） | 1 プロセスで約 55 時間 | 海面 × 月で 48 並列 → 約 3 時間 | 約 95 時 × $0.111 ≈ **$10.5**。入力は約 6–8 GB 増える（50 GB の線の中） |

- 漂流は §4.4 の検査を直すまで Modal で回らない。
- 同じ比べの中の実行は同じ backend で回すこと（(ii) が落ちたので、手元と Modal の結果を混ぜた比べは 1e-6 の雑音を含む）。

## 6. 使い方

```sh
uv sync --group modal            # Modal の SDK（任意）
# 手元（記録つき）：p7-burn の worktree の HEAD を、新しい run の場所に
uv run python -m eranshahr_modal run --backend local --source ../eranshahr-burn \
    --name p7modal-local-win300b p7-window --variant both --out p7modal-win300 --t0 -7200 --t1 -6900
# 上げる計画（大きさとライセンス、問題があれば上げない）
uv run python -m eranshahr_modal plan-upload data/cache/runs/<run>/reads.json
# Modal（待つ／切り離す）
uv run python -m eranshahr_modal run --backend modal --source ../eranshahr-burn --name <新しい名> p7-window --variant both
uv run python -m eranshahr_modal spawn --backend modal ... ; uv run python -m eranshahr_modal collect data/cache/runs/<名>
uv run python -m eranshahr_modal compare data/cache/runs/<a> data/cache/runs/<b>
```

run の場所：`meta.json`（backend、`source` の commit・ブランチ・worktree、イメージ（版・`uv.lock` の SHA-256・実行のファイルの
SHA-256・Modal のイメージ ID）、機械、時間、RSS、出力のファイルの SHA-256、Modal では費用の下限）、`job.json`、`log.txt`、
`reads.json`、`out/<出力>`。

### 6.1 p7-burn の窓を Modal で回す（p7-burn の段への引き継ぎ）

この worktree（`/Users/csakai/repos/eranshahr-modal`、プラグインがここにある）から回す。`data/cache` は主の checkout への
symlink なので、run の場所は `/Users/csakai/repos/eranshahr/data/cache/runs/<名>` にできる。既定：環境 `staging`、1 物理コア、
6,144 MiB、12 時間で打ち切り、プリエンプトあり、`--seed 0 --t0 -7200 --t1 0`。

```sh
cd /Users/csakai/repos/eranshahr-modal
R=/Users/csakai/repos/eranshahr/data/cache/runs
# 切り離して始める（数十秒で戻る；手元のプロセスは終わってよい）。C は commit（短くてよい）か、きれいな worktree の場所
uv run --group modal python -m eranshahr_modal spawn --backend modal --source C \
    --name p7burn-modal-<v> p7-window --variant <v> --out p7burn-modal-<v>
# 終わったか（"still running" か、出力を落として meta.json を書く）。--wait 秒で待つ
uv run --group modal python -m eranshahr_modal collect $R/p7burn-modal-<v> [--wait 3600]
# 待つ形（同じ引数で run）
uv run --group modal python -m eranshahr_modal run --backend modal --source C --name ... p7-window --variant <v> --out ...
```

Python から：

```python
from pathlib import Path
from eranshahr_modal import ModalExecutor, jobs

ex = ModalExecutor()  # environment="staging", memory_mib=6144, timeout_s=43200
run_dir = Path("/Users/csakai/repos/eranshahr/data/cache/runs/p7burn-modal-both")
job = jobs.p7_window("p7burn-modal-both", "both")  # seed=0, t0=-7200.0, t1=0.0
ex.spawn(job, "C", run_dir)  # pending.json（call_id・環境・commit）
ex.collect(run_dir, timeout=0)  # 走っている間は None；終われば meta.json の中身
```

- **失敗の知らせ**（p7-swidA、`docs/p7-sea.md` §7.5 の 2 の直し）：`get` が時間切れのとき、`collect` は呼び出しの状態（call graph）を見る。`FAILURE`・`INIT_FAILURE`・`TERMINATED`・`TIMEOUT` なら run dir に新しい名の `failed.json`（既にあれば `failed-2.json` …）を書き、`JobFailedError` を出す（CLI は `failed: …` を出して終了コード 3）。`get` 自身が例外を出したときも同じ。call graph は Modal の言うとおり最善の努力なので、読めなければ「まだ走っている」と扱う。
  - **訂正（p7-fix1、2026-12-24）**：上の直しは、プリエンプトされた入力を失敗と誤って読んだ。プリエンプトされた入力は、Modal が
    同じ入力で回し直す間も call graph で `FAILURE` を返し、`get` は時間切れを返す。回し直しが終わると `get` は結果を返す
    （p7-swidA の swV・swA：`failed.json` が書かれた後、`recollect.py` の `call.get` で集めた。今の call graph は両方 `SUCCESS`）。
    回し直されない入力は `FAILURE` のまま `get` が時間切れを返し続ける（p7-sea の `L-100-m04`：今も `FAILURE`・時間切れ）。
    一度の観察では二つを分けられない。直し（`backend.poll_call`、`RESTART_GRACE_S`、最初は 6 時間、p7-fix1 の結果で 18 時間に直した）：
    - `get` が結果を返せば集める（run の場所に古い `failed.json` があっても。`recollect.py` の役を取り込んだ）。
    - `get` 自身が例外を出せば（容器の時間切れ・取り消しなど）**終わりの失敗**：新しい名の `failed.json`、終了コード 3。
      ただし手元の接続の誤り（`OSError`、Modal の `ConnectionError` など `TRANSIENT_ERRORS`）は呼び出しについて何も言わない
      ので待つ。`watch` は他の例外も次の回に試し直す（上限は残る）。仕事が 0 でない終了コードで終われば失敗。
    - `get` が時間切れで call graph が `FAILURE` 等なら、プリエンプトの区切り `preempt.json`（新しい名）を開いて待つ。
      後で走っている状態に戻れば `resumed.json` で閉じる。区切りが猶予（f584756 までは 6 時間（swA の回し直しは 2.5 時間、p7-sea の遅れは最大
      3.5 時間）。**直し（p7-fix1 §7）**：回し直された容器が走っている間も graph は `FAILURE` のままだった（acct-h：15:19 に
      回し直しが始まり、15:26 から終わりの 20:03 UTC まで `FAILURE`）。6 時間では一回の試み（最大 12 時間）より短く、長い窓を
      誤って失敗にしうるので、猶予を `TIMEOUT_S` + 6 時間 = 18 時間にした）開いたままなら終わりの失敗とする。`--grace` で
      変えられる。
    - run の場所は足すだけ：`meta.json` があれば何もせずそれを返す。落とすファイルが既にあれば、同じバイトなら残し、違えば
      止まる。`meta.json` に見たプリエンプトの記録の名（`preemptions_seen`）を書く。
    - **訂正（2026-12-25、p7-fix2、`docs/p7-fix2.md` §2・§3）**：`_finish` は受け取りの前に `remote.json` を書き、出力先に
      直接書いていたので、受け取りが途中で切れると集め直せなかった（`remote.json` の `FileExistsError`、途中のファイルが残る）。
      今は、既にある `remote.json` が今の記録と同じか・既にあるファイルが記録の SHA-256 と同じかを先に確かめ（違えば
      `FileExistsError`、何も書かない）、足りないファイルを `.incoming-<id>/` に受け取って確かめ、全て確かめた後で本来の名へ
      移し、最後に `remote.json`・`meta.json` を書く。また `meta.json` があっても、仕事の終了コードが 0 でなければ `collect` は
      `JobExitError` を出し（初回も再開も）、`watch` は `failed`、CLI の `collect` は終了コード 3。
    - `python -m eranshahr_modal watch <run の場所>… [--every 600] [--cap-hours 30] [--grace 秒]`：`collect.sh`・`recollect.py`
      の代わりの自己終了する集め役（全てが done/failed になるか上限で止まる。終了コード 0 全て done、3 失敗あり、4 上限で
      走っているものあり）。

- 台本の出力は `<run の場所>/out/runs/<--out の名>/`（`p7_burn.py metrics` にはこの場所を渡す）。`meta.json` に backend・環境・
  commit・イメージ・機械・時間・RSS・費用の下限・出力の SHA-256。`log.txt`・`reads.json`・`remote.json` も残る。
- run の場所が既にあれば止まる（新しい名を使う）。8 本は同時に spawn してよい（イメージは commit ごとに 1 回作られる）。
- 比べは一つの backend の中だけ（§7 の 1）。手元の `p7burn-r2-*` と Modal の結果を一つの比べに混ぜない。
- 確かめ（2026-12-20、`staging`）：`spawn` → `collect`（`p7modal-staging-win300-spawn`、e62fe13、`both`、−7,200 → −6,900）は
  `main` 環境での `p7modal-modal-win300-c`・`-d` と**ビット同一**（15 のデータのファイルの SHA-256 が同じ；違う 3 つの JSON は
  時間の鍵だけ、`compare` は identical）。527 秒、RSS 4.6 GB、$0.012。
- 入力が足りるか（2026-12-20、`staging`）：窓の終わり `p7modal-staging-late400`（`both-h`、−400 → 0、6,144 MiB）は通った
  （708 秒、RSS 4.5 GB、$0.019）。読んだ入力は 276 項目で、−7,200 → −6,900 の窓と**全く同じ集合**（入力は始めに全て読む；
  変種は模型の設定だけを変える）。よって 8 変種の −7,200 → 0 の窓に上げ足すものはない。

## 7. 所有者に決めてほしいこと（推奨を先に）

**決定（2026-12-20）**：1・2・3・5 は推奨どおり（2 は p7-burn の段が §6.1 で回す）。4 は環境 `staging` に移した（§3.6）。

1. **backend をまたいだ比べ**：P7 の窓は手元と Modal で世界の人口が 1.6e-6 違う（事前登録の 1e-9 を越えて落ちた。許容は変えない）。
   **推奨**：§5.5 の決定（「ビット同一は同じ CPU アーキテクチャの中だけ」）どおり、一つの比べ（例：p7-burn の 8 変種）は全てを
   同じ backend で回す。手元と Modal の結果は混ぜない。
2. **p7-burn の 8 窓を Modal で回すか**：**推奨**：はい、8 本とも Modal（6 GiB、8 並列、約 4 時間、約 $3、最悪 $6）。手元で今走って
   いる r2 の `base`・`fallow` はそのまま終わらせ、同じ変種の Modal の結果との差を backend の雑音の目安として報告する（比べには
   使わない）。手元の記憶が空く。**本番を始める前に所有者の「進めて」を待つ**。
3. **漂流を Modal で回すには p7-drift の変更が要る**：`window_flow` の面積のビットの等しさの検査が x86 で落ちる。案：
   (a) p7-drift で検査を相対の許容（例 1e-12）に変える（手元の計算は変わらない：今はビットが等しいので）。(b) 全球の系の
   キャッシュを Modal（x86）で作り直して上げる（新しい鍵の製品、重い）。(c) 漂流は手元のまま。**推奨**：(c) を今（段階 1 の r2 が
   走っている）、段階 2 の前に (a) を p7-drift の段で入れて小さな束で Modal の 2 回のビット同一を確かめる。
4. **作業場**：Volume は作業場の他の 2 人の member から読める。**推奨**：このままでよいか確認。気になるなら個人の作業場の
   プロファイルを作り、Volume を移す（上げ直しは 3.3 GiB、数分）。
5. **長い仕事のプリエンプト**：**推奨**：プリエンプトありのまま（安い）。回し直しの分を見込む。窓が回し直しで 2 倍以上かかるなら
   プリエンプトなし（3 倍の価格）に変える。

## 8. 同一性と検査

- `make check`（ca3065e）：1,492 passed（42 deselected）。ruff・mypy も通る。Modal の SDK の有無に依らない（mypy は `modal` を Any）。
- 地域の 4 つ（`PYTHONHASHSEED=0 scripts/g4_identity.py run data/cache/runs/p7modal-id-regional`）：`p7m-id-merged` と **IDENTICAL**。
- 全球の種 0（`PYTHONHASHSEED=0 scripts/g6_run.py --variant default --n 1 --workers 1 --no-figures --out
  data/cache/runs/p7modal-id-world`）：`p7fix-id2-world` と `members/seed-0`・`aggregate` とも **IDENTICAL**。
- `cache.PROCESSING_VERSION` は変えていない。`data/` はコミットしていない。キャッシュの項目と run の場所は何も消していない
  （失敗した試みの場所も残した：`p7modal-local-win300`、`p7modal-local-drift-m07`、`p7modal-modal-win300-{a,b}`、
  `p7modal-modal-drift10-{a,b,c,d}`）。p7-burn・p7-drift の worktree は読むだけ（`git rev-parse`・`git status`・`git archive`）。
- 記録とログ：`build/logs/`（gitignore、この worktree の中）と各 run の場所。
