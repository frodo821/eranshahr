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
2. **入力の監査で止まった**（§3）：P7 の窓は出典の条件が**はっきりしない**入力を読む（Spratt & Lisiecki 2016 の海面の積み重ね：
   リポジトリでは「ライセンスの記載なし、確かめるまで制限つき、手元だけ」）。指示どおり**何も上げていない**。さらに P7 の窓は
   Reba et al. 2016 の city seeds の**付属の JSON**（データではなく出所の記録）を読む。Reba は上げない。Modal の作業場は所有者の
   他に 2 人の member がいる（Volume は作業場の全員から見える）。
3. **決定性の試験**（§4）：許容は事前に登録した（§4.2）。P7 の窓と漂流の小さな束は入力を上げられないので**手元だけ**回した
   （Modal の側は所有者の決定の後）。データを読まない smoke の仕事（`scripts/modal_smoke.py`）で、Modal の 2 回のビット同一と
   手元との差を測った（§4.4）。
4. **費用と時間**（§5）：Modal の価格は modal.com/pricing から読んだ（2026-12-20）。smoke の実測と、p7-burn の 8 窓と漂流の
   段階 1・2 の見積もり。
5. **所有者に決めてほしいこと**は §7（推奨を先に）。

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
  - 1 仕事 = 1 容器（1 関数の呼び出し）。CPU 1 物理コア、メモリ 4 GiB（P7 の窓。漂流は 6–8 GiB を見込む）。
- `volume.py`：上げる計画。`reads.json` の和集合を、大きさとライセンス（付属の JSON の `licence`、無ければ監査の表）つきで
  並べ、Reba・`cache/hyde35`・ライセンス不明・制限つき／記載なし（所有者の決定が無いもの）があれば**上げない**。合計の上限
  （既定 5 GB）を越えても上げない。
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
- 漂流：`data/cache/runs/p7modal-local-drift-m07/reads.json`（p7-drift 6d7043a、段階 1、7 月、組の 0.1 %）。

（`data/cache/runs/p7modal-local-win300/` は道の誤りで台本が起動しなかった最初の試み。消していない。）

### 3.2 P7 の窓が読むもの（観測事実、278 項目、データの本体 1.19 GiB）

| 場所 | 大きさ | 出典とライセンス（リポジトリの記載） | 判定 |
|---|---|---|---|
| `cache/sealevel/crossings-e611…npz` | 809 MiB | 付属の JSON なし。配列に `time`・`era`・`month`・`speeds`：ETOPO（CC0）の海面の段、GLORYS12（Copernicus Marine、帰属のみ）の海流、Spratt & Lisiecki 2016 の時刻からの派生と読める（**要確認**：作りのコードまでは追っていない） | 下の Spratt 次第 |
| `cache/sealevel/walk-650d…npz` | 119 MiB | ETOPO 15″（CC0）の海峡の歩く表（`docs/p7-fix.md`） | 可 |
| `cache/etopo/subgrid_terrain-f6bc…npz` | 89 MiB | ETOPO 2022（CC0）＋ Natural Earth の陸（public domain） | 可 |
| `cache/sealevel/table-686f…npz` | 71 MiB | ETOPO（CC0） | 可 |
| `cache/etopo/elevation-f6e9…npz` | 36 MiB | ETOPO（CC0） | 可 |
| `cache/sealevel/fishing-5ad0…npz` | 29 MiB | ETOPO（CC0） | 可 |
| `cache/fields/palaeo-*`（5 枚） | 68 MiB | CHELSA-TraCE21k（CC BY-SA 4.0 として扱う、記載が曖昧）＋ Beyer et al. 2020（CC BY 4.0、DataCite。「再配布の前に要確認」） | 条件つき可（帰属・SA） |
| `cache/meshes/p7-638f…npz`、`cache/fields/elevation-5990…npz` | 2 MiB | メッシュ・ETOPO | 可 |
| `cache/spratt2016/stack-5705…npz`、`raw/spratt2016/spratt2016-noaa.txt` | 0.1 MiB | Spratt & Lisiecki 2016（NOAA/NCEI）：**ライセンスの記載なし（要確認）。確かめるまで制限つき、手元だけ**（`data/sources/spratt.py`） | **不明 → 止まる** |
| 付属の JSON（`beyer2020`・`chelsa`・`etopo`・`hydrorivers`・`naturalearth`・`ocean-global` 約 250・`spratt2016`・**`reba2016`**） | 各 < 0.1 MiB | 出所の記録（ライセンス・出所の文・元のファイルの名と SHA-256）。データの値は無い | Reba は**上げない**。他は可 |

- `cache/hyde35` は読まない（P7 は `GlobalDataConfig(hyde_layers=())`）。`cache/hyde35_global` も読まない。
- Reba の付属の JSON を読むのは `build_global_products(..., missing="skip")` が `cities`（city seeds）の製品を引くため。無ければ
  その製品は飛ばされる（`missing="skip"`）。P7 の窓の結果がそれで変わらないか（`meta.json` の `inputs` の鍵の他）は**未検証**：
  Reba を除いた手元の実行と比べれば分かる（§7 の 3）。
- HydroRIVERS（HydroSHEDS v1、制限つき：単体での再配布は不可）は付属の JSON だけを読む（川の製品の本体は P7 の窓では読まない）。

### 3.3 漂流の段階 1 が読むもの

（漂流の手元の実行の後に記入）

### 3.4 Modal の作業場

- 観測事実：設定されたプロファイル `live` の作業場には、所有者（owner）の他に 2 人の member がいる（`modal workspace members
  list`、名前と連絡先はここに書かない）。Volume は作業場の全員から読める。§5.5 の「Volume を他人と共有しない、公開しない」は
  この作業場ではそのままは成り立たない。
- 可の入力（CC0・public domain・CC BY・Copernicus）は帰属つきで共有してよい種類なので問題は小さいと考える（**仮説**）。
  CC BY-SA（CHELSA）の派生物は同じライセンスで共有する必要がある。Spratt（記載なし）と HydroSHEDS（制限つき）は共有の判断が要る。

### 3.5 判定

指示（「条件がはっきりしない入力があれば止まって報告」）どおり、**何も上げていない**（Volume も作っていない）。所有者の
決定は §7。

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
| 漂流の段階 1 の小さな束（p7-drift 6d7043a、7 月、組の 0.1 % = 51 組、9 設定） | 全ての値がビット同一 | 設定ごとに、着岸の数（組・月・ノード × 0–2・2–4・4–7 日）の差の絶対値の和 / 放った粒子の数が **≤ 0.01**（§17.3 の全ての割合の差はこれ以下） | 設定ごとの値 |
| データを読まない smoke（`scripts/modal_smoke.py`、9,801 ノード、400 年、種 0） | 全ての値がビット同一 | 合計の相対差が**全ての年で ≤ 1e-9** | 「定住」したノードの数の違い、最後の場の最大の相対差 |

- 結果を見た後で許容は変えない。落ちたら、落ちたと報告する。
- 背景（実装の性質と仮説）：乱数は鍵つきの流れなので、同じ数値の環境なら同じ。違う CPU の型では `exp`・`log`・BLAS の
  最後のビットが違いうる。閾値のある系では、それが離散の違いに育ちうる（§5.5）。Modal の容器は x86_64・AVX2・FMA（AVX-512
  なし、`probe` で観測）、Python 3.12.10、numpy 2.5.5、scipy 1.18.1、scipy-openblas 0.3.34（手元と同じ版の wheel）。

### 4.3 データを読まない smoke の仕事

`scripts/modal_smoke.py`（この段で足した、データを読まない）：鍵つきの乱数、場の `exp`・`log1p`、三角形の網のラプラシアンの
陰的な拡散（`scipy.sparse.linalg.factorized`）、ノードごとに引いた閾値を越えると「定住」して速く増える。P7 の模型の計算の
種類（乱数の流れ・超越関数・疎な解き・閾値）を小さくまねる。入力を上げなくても Modal で回せる。

### 4.4 結果

（Modal の実行の後に記入）

## 5. 費用と時間

### 5.1 Modal の価格（modal.com/pricing、2026-12-20 に読んだ）

- CPU：1 物理コア（= 2 vCPU）あたり **$0.0000131/秒**（$0.0472/時）。最小 0.125 コア。
- メモリ：1 GiB あたり **$0.00000222/秒**（$0.0080/時）。
- 地域を選ぶと 1.15–1.75 倍、プリエンプトされない実行は 3 倍（使わない）。
- Volume：1 GiB・月 $0.09（月 1 TiB まで無料）。Starter は月 $30 の無料枠（この作業場の契約は見ていない）。
- 課金は要求と使用の大きい方。容器の起動から終わりまで。

### 5.2 実測と見積もり

（Modal の実行の後に記入）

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

## 7. 所有者に決めてほしいこと

（後で記入）

## 8. 同一性と検査

（後で記入）
