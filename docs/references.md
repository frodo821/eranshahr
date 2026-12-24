# 参考文献とデータの出典

リポジトリ（`docs/*.md`、`src/**/*.py`、`scenarios/*.py`、`scripts/*.py`、`examples/`、`plugins/`、`pyproject.toml`、`uv.lock`）で
引用・言及されている文献、データセット、史料、主要なソフトウェアの一覧。各項目の「引用箇所」は代表的な数か所だけを挙げる
（`ファイル:行` または `ファイル §節`。行番号は 2026-12-14 時点）。

## 確かめ方

- **DOI**：Crossref API（`api.crossref.org/works/<doi>`）で著者・年・題・誌名を照合した。データセットの DOI（Zenodo、
  EnviDat、Utrecht Yoda、NOAA NCEI）は DataCite API（`api.datacite.org/dois/<doi>`）で照合した。DOI が無いものは
  Crossref の書誌検索（`query.bibliographic`）で探し、見つからなければ出版社・データの配布元のページ、Open Library の
  work ページ、archive.org、LacusCurtius / The Latin Library の URL を挙げた（URL は 2026-12-14 に応答を確認。
  一部はボット避けで 403 を返すが、検索結果で存在を確かめた）。
- 書籍の DOI が後の再刊・電子版のものしか無い場合は、原著の年で項目を立て、DOI の版を注に書いた。
- **要確認**：リポジトリの引用だけではどの著作か決まらないもの（年が無い、題と年が食い違う、著者が違う可能性がある）、
  または DOI・URL を確定できなかったもの。候補を挙げたものも、候補の DOI は存在を確かめただけで、引用の意図に合うかは
  確かめていない。**DOI は作っていない。**
- データセットの版・ライセンス・固定（commit、sha256）はリポジトリに記録されたもの（主に `src/eranshahr/data/sources/*.py` と
  `docs/requirements.md` §6）をそのまま写した。

### 要確認の一覧

| 項目 | 何が問題か |
|---|---|
| Bosworth「Lakhmids」EI2 | EI2 の「Lakhmids」の項の著者は I. Shahîd と見られる。著者・項目名・DOI を未確定 |
| Delbrück | 年・巻の指定なし（*Geschichte der Kriegskunst* / 英訳 *History of the Art of War* のどの巻か） |
| Garsoïan 1997 | 引用の頁（92–95）は同書の Garsoïan の 2 章（アルシャク朝の章と「The Marzpanate (428–652)」）の境にあたる。どちらの章か |
| Gyselen | 年の指定なし。行政地理の基準として 1989 年の *La géographie administrative de l'empire sassanide* と推定 |
| Hopkins | 年・題の指定なし（ローマ期パレスティナの播種収量比の出典） |
| Copernicus Marine のクレジットの文言 | 「Generated using E.U. Copernicus Marine Service Information」「Contains modified Copernicus Marine Service information」の正確な文言。利用条件のページを読めず、ファイルのメタデータには `credit = E.U. Copernicus Marine Service Information (CMEMS)` だけがある（利用の制限が無いことは所有者が 2026-12-18 に確認） |
| Hughes 1995 | Lanchester の法則の前近代の会戦への適用。同定できない（W. P. Hughes 1995 は艦隊のサルヴォ・モデルで別物） |
| Kempe & Degens | 年の指定なし（ヴァン湖の完新世の水位）。候補は Landmann, Reimer & Kempe 1996 または Degens & Kurtman (eds.) 1978 |
| Lee 1987 | Lee (1987) *Demography* 24 と推定。前近代イングランドの実質賃金弾力性の推定は Lee (1981, Wrigley & Schofield 所収) の可能性もある |
| Maekawa | 年・題の指定なし（ウル第三王朝の播種収量比） |
| Powell | 年・題の指定なし（メソポタミアの収量を低く見る）。候補 Powell 1985 |
| al-Tabari, *Ta'rīkh* | 引用の頁（I 2431–2881）は de Goeje 版の頁。版の安定な URL を確定できていない |
| Taylor & Leventhal | 同定できない（関与の深まり／埋没費用の文献として） |
| Walter 2006 | 本文は「Walter 2006, *Reputation and Civil War*」と書くが、その題の本は 2009 年。2006 年の論文は 2 本（AJPS 50 と IO 60）ある |
| Zohary & Hopf | 年・版の指定なし。第 4 版（2012、Weiss と共著）を挙げた |
| G4 の範囲の閾値・出典（2026-12-17 に照合） | 書誌はすべて Crossref・FAO で確かめ、DOI のあるものは付けた（Bellwood 2005、Bray 1984、Ford 1971 は DOI なし、書評で存在を確認）。値の出典として本文で確かめたのは Pollock 1982（ツェツェ）、Zaid & de Wet 2002（ナツメヤシ）、Lightfoot 1996（カナート）。**本文を見られず値の頁が未確定**：Binford 2001、Bray 1984、Ford 1971、Flannery et al. 1989、Phillipson 2005、Fuller 2011（本文はボット避け）。ラクダ科の標高の規則（2000→3500 m）は出典が数を与えず【仮置】 |

**リポジトリの記載と照合が食い違ったもの**（要確認とはしないが、`src` の引用文字列の修正を検討すべきもの）：

- **Cliopatria の論文**：Crossref の著者は 13 人で、先頭は Bennett, J. S.（以下 Mutch, Tollefson, Chalstrey, Benam, Cioni, Reddish,
  Zsambok, Levine, Cook, Francois, Hoyer, Turchin）。`src/eranshahr/data/sources/cliopatria.py:72` と `docs/p6-borders.md:249` は
  Cioni から始まる 8 人だけを挙げている。また Zenodo 13363121 は **v0.0.1** の版の DOI（概念 DOI は 10.5281/zenodo.13363120）で、
  リポジトリが固定している v0.2.2 のものではない。
- **CHELSA-TraCE21k の論文**：`chelsa.py:54` は年を 2023 としつつ討議論文の DOI（10.5194/cp-2021-30、2021）を挙げる。
  2023 年の確定版は 10.5194/cp-19-439-2023（*Climate of the Past* 19, 439–456）。
- **HYDE 3.5**：DOI 10.24416/UU01-F45D44 の DataCite の題は「HYDE data for the Global Carbon Budget (2025)」、年 2025、v1.0
  （説明文に「HYDE version 3.5 replaces former HYDE 3.4」）。`hyde.py:71` は年を 2024 とする。

---

## データ（データセット）

取り込んで使っているもの（版を固定）と、候補として言及しただけのもの（末尾）。

- Allen, G. H., & Pavelsky, T. M. (2018). Global extent of rivers and streams. *Science*, 361(6402), 585–588.
  https://doi.org/10.1126/science.aat0636 。データ：Allen, G. H., & Pavelsky, T. M. (2018). Global River Widths from Landsat
  (GRWL) Database, V01.01. Zenodo. https://doi.org/10.5281/zenodo.1297434
  — 版 v01.01、CC-BY-4.0（attribution）。Zenodo の zip を HTTP Range で部分的に読む。
  — 引用箇所: `src/eranshahr/data/sources/grwl.py:1, 54–68`; `src/eranshahr/data/rivers.py:131`; `docs/requirements.md:190`.
- Bennett, J. S., Mutch, E., Tollefson, A., Chalstrey, E., Benam, M., Cioni, E., Reddish, J., Zsambok, J., Levine, J., Cook, C. J.,
  Francois, P., Hoyer, D., & Turchin, P. (2025). Cliopatria – A geospatial database of world-wide political entities from 3400BCE
  to 2024CE. *Scientific Data*, 12, 247. https://doi.org/10.1038/s41597-025-04516-9 。データ：Seshat Global History Databank,
  Cliopatria, https://github.com/Seshat-Global-History-Databank/cliopatria （Zenodo 概念 DOI https://doi.org/10.5281/zenodo.13363120 ）
  — 版 **v0.2.2**、commit `04b4e06bb4cce4f4834a057efbd23d4453619256`、`cliopatria.geojson.zip` 47,151,553 バイト、
  sha256 `20d8e38baf8ea958d149883bc9b8e10f72c703bfdc79cb655b4fe16534c2f003`。**CC BY 4.0**（帰属と「changed」の明示）。
  注：リポジトリの引用文字列は著者のうち後ろの 8 人だけを挙げる（上の「食い違い」）。
  — 引用箇所: `src/eranshahr/data/sources/cliopatria.py:5–80`; `docs/p6-borders.md` §3.4（:243–262）, §12.7（:724）.
- Karger, D. N., Nobis, M. P., Normand, S., Graham, C. H., & Zimmermann, N. E. (2023). CHELSA-TraCE21k – high-resolution (1 km)
  downscaled transient temperature and precipitation data since the Last Glacial Maximum. *Climate of the Past*, 19, 439–456.
  https://doi.org/10.5194/cp-19-439-2023 （討議論文 https://doi.org/10.5194/cp-2021-30 ）。データ：CHELSA-TraCE21k v1.0, EnviDat.
  https://doi.org/10.16904/envidat.211
  — 版 v1.0、30″、bio01・bio12。**CC-BY-SA-4.0 として扱う**（配布元の表記が CC BY 2.0 / CC BY-SA 4.0 で揺れるため厳しい方）。
  — 引用箇所: `src/eranshahr/data/sources/chelsa.py:47–66`; `docs/requirements.md:187`; `docs/p3-data.md:58`.
- Klein Goldewijk, K., Beusen, A., Doelman, J., & Stehfest, E. (2017). Anthropogenic land use estimates for the Holocene –
  HYDE 3.2. *Earth System Science Data*, 9, 927–953. https://doi.org/10.5194/essd-9-927-2017
  — 引用箇所: `src/eranshahr/data/sources/hyde.py:72–74`; `docs/requirements.md:188`.
- Klein Goldewijk, K., et al. (2025). HYDE data for the Global Carbon Budget (2025) [HYDE 3.5], v1.0. Utrecht University – Yoda.
  https://doi.org/10.24416/UU01-F45D44
  — 版 3.5、5′、base / lower / upper。CC-BY-4.0（attribution）。ボット避けのため手動で取得。注：リポジトリは年を 2024 とする。
  — 引用箇所: `src/eranshahr/data/sources/hyde.py:4, 64–78`; `docs/requirements.md:177, 188`.
- Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the
  world's large river systems. *Hydrological Processes*, 27(15), 2171–2186. https://doi.org/10.1002/hyp.9740 。データ：HydroRIVERS
  v1.0, https://www.hydrosheds.org/products/hydrorivers
  — 版 v1.0、eu 地域。HydroSHEDS v1 License Agreement（**restricted**：派生物の一部としてのみ再配布、帰属）。
  https://www.hydrosheds.org/terms-of-use
  — 引用箇所: `src/eranshahr/data/sources/hydrorivers.py:34–65`; `docs/requirements.md:189`.
- Lellouche, J.-M., et al. (2021). The Copernicus Global 1/12° Oceanic and Sea Ice GLORYS12 Reanalysis. *Frontiers in Earth
  Science*, 9, 698876. https://doi.org/10.3389/feart.2021.698876 。データ：E.U. Copernicus Marine Service Information (CMEMS).
  Global Ocean Physics Reanalysis (GLOBAL_MULTIYEAR_PHY_001_030). Mercator Ocean International. https://doi.org/10.48670/moi-00021
  — データセット `cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m`、版 202311（月別気候値、1993–2016 年）。バブ・エル・マンデブの
  切り出し（東経 41–45°、北緯 11–15°、0–30 m）1,756,352 バイト、sha256 `fbe82b189aa033f551b45eef2a4b369ba1d1d739ae13b1593b6d806fea078969`。
  Copernicus Marine Licence Agreement：クレジットの表記のほかに利用の制限は無い（attribution。所有者が 2026-12-18 に確認）。
  引用は 3 つ：(1) 利用条件のクレジット「Generated using E.U. Copernicus Marine Service Information」（補正した流れなどの派生物は
  「Contains modified Copernicus Marine Service information」。文言は**要確認**）、(2) 製品の DOI 10.48670/moi-00021、
  (3) 製品文書の挙げる論文 Lellouche et al. (2021)。データはリポジトリの規則によりコミットしない。
  DOI は Crossref・DataCite で照合（2026-12-18）。
  — 切り出し（東経 39.5–48.5°、北緯 9.5–18.5°、15.81 m の 1 層）597,928 バイト、sha256
  `ef4bc99e588dcb2e02c700d089afaad1ed92492081d5fec691d23d0302c99382`。
  — 切り出し（紅海全体とアデン湾、東経 32–52°、北緯 8–30°、15.81 m の 1 層）3,095,208 バイト、sha256
  `dd0eeec4a3e37c1356668341dc3f6747798978375d5d393dfd616f302b9c814e`。
  — 全球（15.81 m の 1 層、12 か月、4320 × 2041 セル）423,274,498 バイト、sha256
  `3ba6c35202c53bbaab3b639b5db4f50928420731070868aa9610357aaa171bc9`（2026-12-18 取得、所有者承認済み）。
  — 引用箇所: `src/eranshahr/data/sources/glorys.py`; `docs/ocean-currents.md` §5.
- Natural Earth (2022). 1:10m Physical Vectors (coastline, land), version 5.1.1. https://www.naturalearthdata.com/
  — パブリックドメイン。
  — 引用箇所: `src/eranshahr/data/sources/naturalearth.py:3, 26–34`; `docs/requirements.md:191`.
- NOAA National Centers for Environmental Information (2022). ETOPO 2022 15 Arc-Second Global Relief Model.
  https://doi.org/10.25921/fd45-gt74 （https://www.ncei.noaa.gov/products/etopo-global-relief-model ）
  — 版 2022 v1、15″ surface、15° タイル。CC0-1.0。
  — 引用箇所: `src/eranshahr/data/sources/etopo.py:31–46`; `docs/requirements.md:186`; `docs/p4-engine.md` §3（湖面）.
- Pavlis, N. K., Holmes, S. A., Kenyon, S. C., & Factor, J. K. (2012). The development and evaluation of the Earth Gravitational
  Model 2008 (EGM2008). *Journal of Geophysical Research: Solid Earth*, 117, B04406. https://doi.org/10.1029/2011JB008916
  — ETOPO 2022 の高さの基準（EPSG:9518）。
  — 引用箇所: `docs/requirements.md:186`.
- Pleiades: A Gazetteer of Past Places. Bagnall, R., Talbert, R., Elliott, T., Gillies, S., et al. (eds.). Ancient World Mapping
  Center and Institute for the Study of the Ancient World. https://pleiades.stoa.org/
  — places の日次ダンプ `20261212`、6,854,815 バイト、sha256 `af448c0df3525e8cacf295b77430e078a5f5be477b4db7c22086172de840308a`。
  CC-BY-3.0（attribution）。
  — 引用箇所: `src/eranshahr/data/sources/pleiades.py:52–72`; `docs/requirements.md:192`; `docs/p6-borders.md:644`; `scenarios/world_model.py`（`WORLD_CAPITALS` の点、Pleiades の id）.

- Spratt, R. M., & Lisiecki, L. E. (2016). A Late Pleistocene sea level stack. *Climate of the Past*, 12, 1079–1092.
  https://doi.org/10.5194/cp-12-1079-2016 （Crossref で照合、論文は CC BY 3.0）。データ：NOAA/WDS Paleoclimatology, Global Sea
  Level Reconstruction using Stacked Records from 0-800 ka, https://doi.org/10.25921/rd66-5820 （DataCite で照合、NCEI study
  19982）。
  — 版 `ncei-2024-08-16`、`spratt2016-noaa.txt` 51,519 バイト、sha256
  `02f56f02f709b70ac70fe5e403326272e19b42bf34ee9b1bba3b8322e1375dc1`（2026-12-18 取得）。**ライセンスは要確認**（NCEI・DataCite
  とも記載なし、引用の依頼だけ）：確認まで `restricted` として手元だけで使う。
  — 引用箇所: `src/eranshahr/data/sources/spratt.py`; `src/eranshahr/sealevel/curve.py`; `docs/sea-level.md` §1.
- Beyer, R. (2021). Late Quaternary climate, bioclimate and vegetation（v4）. figshare.
  https://doi.org/10.6084/m9.figshare.12293345.v4 （DataCite で照合：題・年・figshare。論文は Beyer, Krapp & Manica 2020、下の
  「気候・地形・水文」）。
  — 版 `figshare-v4`、`LateQuaternary_Environment.nc` 1,333,236,636 バイト、sha256
  `7312280854bab9e95f8721c80050c0889b29ad3087a00bd264e7500d33d19857`；`LateQuaternary_MonthlyNPP.nc` 103,117,712 バイト、sha256
  `b0b9498b26ceee5f08ed6654e47da401eb9b9228d9e6520c8a0b93ca566d020f`（2026-12-18 取得、MD5 は記録と一致）。
  **CC BY 4.0**（DataCite の rightsList、v1〜v4 と concept DOI。figshare の API の license は空：再配布の前に要確認）。
  — 引用箇所: `src/eranshahr/data/sources/beyer.py`; `src/eranshahr/data/palaeoclimate.py`; `docs/palaeoclimate.md`.
- Krapp, M. (2021). Terrestrial climate of the last 800,000 years. OSF. https://doi.org/10.17605/OSF.IO/8N43X （DataCite で照合、
  CC BY 4.0：DataCite と OSF の node license）。**取得していない**（`data/` は 114 ファイル 11.5 GB。年の bio01・bio12・bio18・bio19、
  氷床、BIOME4 の年の出力だけなら約 1.0 GB）。`docs/palaeoclimate.md` §1.3。

候補として言及（取り込んでいない）：

- DARMC: Digital Atlas of Roman and Medieval Civilizations. Harvard University. https://darmc.harvard.edu/
  — ライセンスはリポジトリで要確認とされている。 — 引用箇所: `docs/requirements.md:179`.
- Euratlas. Periodis historical maps. https://www.euratlas.com/
  — 商用、ライセンスはリポジトリで要確認とされている。 — 引用箇所: `docs/requirements.md:180`; `docs/p6-borders.md:258`.
- Fordham, D. A., Saltré, F., Haythorne, S., Wigley, T. M. L., et al. (2017). PaleoView: a tool for generating continuous climate
  projections spanning the last 21 000 years at regional and global scales. *Ecography*, 40, 1348–1358.
  https://doi.org/10.1111/ecog.03031 — 引用箇所: `docs/requirements.md:176`.
- Ourednik, A. historical-basemaps. GitHub. https://github.com/aourednik/historical-basemaps
  — GPL-3.0 と見られる（リポジトリで要確認とされている）。 — 引用箇所: `docs/p6-borders.md:258–259`.
- Schvitz, G., Girardin, L., Rüegger, S., Weidmann, N. B., Cederman, L.-E., & Gleditsch, K. S. (2022). Mapping the International
  System, 1886–2019: The CShapes 2.0 Dataset. *Journal of Conflict Resolution*, 66(1), 144–161.
  https://doi.org/10.1177/00220027211013563 — 引用箇所: `docs/requirements.md:180`; `docs/p6-borders.md:258`.

## 気候・地形・水文

- Andreadis, K. M., Schumann, G. J.-P., & Pavelsky, T. (2013). A simple global river bankfull width and depth database.
  *Water Resources Research*, 49, 7164–7168. https://doi.org/10.1002/wrcr.20440
  — 引用箇所: `docs/p3-data.md:103`; `src/eranshahr/data/rivers.py:25–26`.
- Beyer, R. M., Krapp, M., & Manica, A. (2020). High-resolution terrestrial climate, bioclimate and vegetation for the last
  120,000 years. *Scientific Data*, 7, 236. https://doi.org/10.1038/s41597-020-0552-1
  — 引用箇所: `docs/plan.md:279`; `docs/p7-design.md` §3; `src/eranshahr/data/sources/beyer.py`（データは「データ」の項）.
- Degens, E. T., Wong, H. K., Kempe, S., & Kurtman, F. (1984). A geological study of Lake Van, eastern Turkey.
  *Geologische Rundschau*, 73, 701–734. https://doi.org/10.1007/BF01824978
  — 引用箇所: `scenarios/sasanian.py:175`; `docs/p4-engine.md:615`.
- Hoogendoorn, R. M., Boels, J. F., Kroonenberg, S. B., Simmons, M. D., et al. (2005). Development of the Kura delta, Azerbaijan;
  a record of Holocene Caspian sea-level changes. *Marine Geology*, 222–223, 359–380. https://doi.org/10.1016/j.margeo.2005.06.007
  — 引用箇所: `scenarios/sasanian.py:159`; `docs/p4-engine.md:622`.
- Kelts, K., & Shahrabi, M. (1986). Holocene sedimentology of hypersaline Lake Urmia, northwestern Iran. *Palaeogeography,
  Palaeoclimatology, Palaeoecology*, 54, 105–130. https://doi.org/10.1016/0031-0182(86)90120-3
  — 引用箇所: `scenarios/sasanian.py:170`; `docs/p4-engine.md:614–615`.
- **要確認** Kempe & Degens（年なし）。ヴァン湖の完新世の水位（今日の ±10 m）。候補：Landmann, G., Reimer, A., & Kempe, S. (1996).
  Climatically induced lake level changes at Lake Van, Turkey, during the Pleistocene/Holocene transition. *Global
  Biogeochemical Cycles*, 10(4), 797–808. https://doi.org/10.1029/96GB02347 、または Degens, E. T., & Kurtman, F. (eds.) (1978).
  *The Geology of Lake Van*. MTA Press 所収の論文。
  — 引用箇所: `scenarios/sasanian.py:172–173`.
- Krapp, M., Beyer, R. M., Edmundson, S. L., Valdes, P. J., & Manica, A. (2021). A statistics-based reconstruction of
  high-resolution global terrestrial climate for the last 800,000 years. *Scientific Data*, 8, 228.
  https://doi.org/10.1038/s41597-021-01009-3 — 引用箇所: `docs/plan.md:279`.
- Lambeck, K., Rouby, H., Purcell, A., Sun, Y., & Sambridge, M. (2014). Sea level and global ice volumes from the Last Glacial
  Maximum to the Holocene. *Proceedings of the National Academy of Sciences*, 111, 15296–15303.
  https://doi.org/10.1073/pnas.1411762111 （Crossref で照合）。補足資料のデータは自動で取得できず（PNAS が 403）、読み手は未実装。
  — 引用箇所: `docs/sea-level.md` §1.3; `docs/p7-design.md` §4.1.
- Leopold, L. B., & Maddock, T., Jr. (1953). The hydraulic geometry of stream channels and some physiographic implications.
  U.S. Geological Survey Professional Paper 252. https://doi.org/10.3133/pp252
  — 引用箇所: `src/eranshahr/features/river.py:190`; `src/eranshahr/data/rivers.py:92`; `docs/p4-engine.md:565`.
- Leroy, S. A. G., Reimer, P. J., Lahijani, H. A. K., Naderi Beni, A., et al. (2022). Caspian Sea levels over the last 2200 years,
  with new data from the S-E corner. *Geomorphology*, 403, 108136. https://doi.org/10.1016/j.geomorph.2022.108136
  — 引用箇所: `scenarios/sasanian.py:155, 220`; `docs/p4-engine.md:622`; `docs/plan.md:197`; `docs/p3-data.md:154`.
- Moody, J. A., & Troutman, B. M. (2002). Characterization of the spatial variability of channel morphology. *Earth Surface
  Processes and Landforms*, 27, 1251–1266. https://doi.org/10.1002/esp.403
  — 引用箇所: `src/eranshahr/data/rivers.py:25, 90, 127`; `src/eranshahr/features/river.py:193, 252`; `docs/p2-contracts.md:507`;
  `docs/p3-data.md:103, 106`.
- Timmermann, A., & Friedrich, T. (2016). Late Pleistocene climate drivers of early human migration. *Nature*, 538, 92–95.
  https://doi.org/10.1038/nature19365 — 引用箇所: `docs/plan.md:284`.
- Tobler, W. (1993). *Three Presentations on Geographical Analysis and Modeling*. NCGIA Technical Report 93-1. National Center
  for Geographic Information and Analysis, Santa Barbara. https://escholarship.org/uc/item/05r820mz
  — 歩行関数（勾配の費用）。 — 引用箇所: `src/eranshahr/space/cost.py:9`; `docs/p4-engine.md:529`.

## 人口・農業・経済

- Adams, R. McC. (1981). *Heartland of Cities: Surveys of Ancient Settlement and Land Use on the Central Floodplain of the
  Euphrates*. University of Chicago Press. https://openlibrary.org/works/OL3258508W
  — 引用箇所: `docs/p4-engine.md:293, 1305`.
- APHLIS: African Postharvest Losses Information System. https://www.aphlis.net/
  — リポジトリで要確認とされている（数値の出典として）。 — 引用箇所: `docs/p4-engine.md:234`.
- Bellwood, P. (2005). *First Farmers: The Origins of Agricultural Societies*. Blackwell. （DOI なし。Crossref に書評
  10.1017/S0003598X00115157 など）— 作物の広がり。2026-12-17 の照合の後は箱の旧版（`CROPS_1CE_BOXES`）だけが引く。
  — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Binford, L. R. (2001). *Constructing Frames of Reference: An Analytical Method for Archaeological Theory Building
  Using Ethnographic and Environmental Data Sets*. University of California Press. https://doi.org/10.1525/9780520925069
  （Crossref の年は 2002）— 狩猟採集民の人口密度（砂漠・北方林 0.005–0.05、温帯・熱帯 0.1–0.5 人/km²。値の頁は未照合）。
  — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`; `docs/global.md` §6 G4.
- Boserup, E. (1965). *The Conditions of Agricultural Growth: The Economics of Agrarian Change under Population Pressure*.
  George Allen & Unwin. https://doi.org/10.4324/9781315016320 （DOI は Routledge 2013 年の再刊）
  — 引用箇所: `docs/p4-engine.md:196`.
- Bray, F. (1984). *Science and Civilisation in China*, Vol. 6, Part 2: *Agriculture*. Cambridge University Press.
  （DOI なし。Crossref に書評 10.2307/2596188 など）— 華北の粟・黍の収量（値の頁は未照合）。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`.
- Bray, F. (1986). *The Rice Economies: Technology and Development in Asian Societies*. Basil Blackwell / University of
  California Press. https://doi.org/10.1525/9780520914933 — 引用箇所: `docs/p4-engine.md:187`.
- Dahl, G., & Hjort, A. (1976). *Having Herds: Pastoral Herd Growth and Household Economy*. Stockholm Studies in Social
  Anthropology 2. Department of Social Anthropology, University of Stockholm. https://openlibrary.org/works/OL5554845W
  — 引用箇所: `docs/p4-engine.md:203, 298, 1307`.
- Dewar, R. E., & Wright, H. T. (1993). The culture history of Madagascar. *Journal of World Prehistory*, 7(4), 417–466.
  https://doi.org/10.1007/BF00997802 — マダガスカルの定住（紀元 1 年には無人とした）。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- English, P. W. (1966). *City and Village in Iran: Settlement and Economy in the Kirman Basin*. University of Wisconsin Press.
  https://openlibrary.org/works/OL2459259W — 引用箇所: `docs/p4-engine.md:295, 1306`.
- Flannery, K. V., Marcus, J., & Reynolds, R. G. (1989). *The Flocks of the Wamani: A Study of Llama Herders on the Punas
  of Ayacucho, Peru*. Academic Press. https://doi.org/10.4324/9781315418537 （DOI は Routledge 2016 年の再刊）
  — プーナの牧畜。本文は未見で、ラクダ科の標高の規則（2000→3500 m）の数は**この本からではない**（【仮置】のまま）。
  — 引用箇所: `src/eranshahr/data/crop_ranges.py`; `src/eranshahr/systems/livelihoods_world.py`.
- Ford, J. (1971). *The Role of the Trypanosomiases in African Ecology: A Study of the Tsetse Fly Problem*. Clarendon Press.
  （DOI なし。Crossref に書評 10.2307/2402701 など）— ツェツェの古典的な総説。本文は未見で、閾値は Pollock (1982) から取った。
  — 引用箇所: `src/eranshahr/data/crop_ranges.py`; `src/eranshahr/systems/livelihoods_world.py`.
- FAO (2011). Gustavsson, J., Cederberg, C., Sonesson, U., van Otterdijk, R., & Meybeck, A. *Global Food Losses and Food Waste:
  Extent, Causes and Prevention*. Food and Agriculture Organization of the United Nations, Rome.
  https://www.fao.org/4/mb060e/mb060e00.htm — 引用箇所: `docs/p4-engine.md:234`.
- Fuller, D. Q. (2011). Pathways to Asian civilizations: tracing the origins and spread of rice and rice cultures. *Rice*,
  4(3–4), 78–92. https://doi.org/10.1007/s12284-011-9078-7 — 稲の広がり（本文はボット避けで未見。1 年の範囲は
  Spengler et al. 2021、Deng et al. 2020 で確かめた）。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Gifford-Gonzalez, D. (2000). Animal disease challenges to the emergence of pastoralism in sub-Saharan Africa. *African
  Archaeological Review*, 17(3), 95–139. https://doi.org/10.1023/A:1006601020217 — 家畜の病（ツェツェ）と牧畜の広がり。
  — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Halstead, P. (2014). *Two Oxen Ahead: Pre-Mechanized Farming in the Mediterranean*. Wiley-Blackwell.
  https://doi.org/10.1002/9781118819333 — 引用箇所: `docs/p4-engine.md:184, 225, 233`.
- **要確認** Hopkins（年・題なし）。ローマ期パレスティナの播種収量比 1:5 前後。 — 引用箇所: `docs/p4-engine.md:225`.
- Jursa, M. (2010). *Aspects of the Economic History of Babylonia in the First Millennium BC: Economic Geography, Economic
  Mentalities, Agriculture, the Use of Money and the Problem of Economic Growth*. Alter Orient und Altes Testament 377.
  Ugarit-Verlag. https://openlibrary.org/works/OL19099337W — 引用箇所: `docs/p4-engine.md:226`.
- Kelly, R. L. (2013). *The Lifeways of Hunter-Gatherers: The Foraging Spectrum* (2nd ed.). Cambridge University Press.
  https://doi.org/10.1017/CBO9781139176132 — 狩猟採集民の人口密度。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`.
- Kirch, P. V. (2000). *On the Road of the Winds: An Archaeological History of the Pacific Islands before European
  Contact*. University of California Press. （DOI は 2017 年の改訂増補版 10.1525/9780520968899）— 遠オセアニアの定住の年代。
  — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Larson, G., Piperno, D. R., Allaby, R. G., Purugganan, M. D., Andersson, L., Arroyo-Kalin, M., et al. (2014). Current
  perspectives and the future of domestication studies. *PNAS*, 111(17), 6139–6146. https://doi.org/10.1073/pnas.1323964111
  — 栽培化と家畜化の**中心**（Fig. 1）。1 年の広がりの地図は無く、範囲の多角形の出典にはならない（2026-12-17 に
  各多角形の出典を個別の文献に替えた。箱の旧版だけが引く）。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`; `docs/global.md` §6 G4.
- **要確認** Lee, R. D. (1987). Population dynamics of humans and other animals. *Demography*, 24(4), 443–465.
  https://doi.org/10.2307/2061385 （同定は推定。前近代イングランドの死亡・出生の実質賃金弾力性の推定）
  — 引用箇所: `docs/p4-engine.md:407`.
- Lieth, H. (1975). Modeling the primary productivity of the world. In H. Lieth & R. H. Whittaker (eds.), *Primary
  Productivity of the Biosphere* (Ecological Studies 14, pp. 237–263). Springer. https://doi.org/10.1007/978-3-642-80913-2_12
  — マイアミ・モデル。 — 引用箇所: `src/eranshahr/systems/production.py:82, 1010`; `docs/p4-engine.md:199`.
- **要確認** Maekawa（年・題なし）。ウル第三王朝の播種収量比 1:20–1:30。 — 引用箇所: `docs/p4-engine.md:226`.
- Phillipson, D. W. (2005). *African Archaeology* (3rd ed.). Cambridge University Press.
  https://doi.org/10.1017/CBO9780511800313 — アフリカの作物と牧畜の広がり（頁は未照合。1 年の前線は Seidensticker et al.
  2021、Russell et al. 2014、Lander & Russell 2018 で確かめた）。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Piperno, D. R. (2011). The origins of plant cultivation and domestication in the New World tropics: patterns, process,
  and new developments. *Current Anthropology*, 52(S4), S453–S470. https://doi.org/10.1086/659998
  — 新大陸の作物（トウモロコシ、マニオク）。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- **要確認** Powell（年・題なし）。メソポタミアの収量を低く見る説。候補：Powell, M. A. (1985). Salt, seed, and yields in
  Sumerian agriculture: a critique of the theory of progressive salinization. *Zeitschrift für Assyriologie*, 75, 7–38.
  https://doi.org/10.1515/zava.1985.75.1.7 — 引用箇所: `docs/p4-engine.md:226`.
- Rogers, D. J., & Randolph, S. E. (1993). Distribution of tsetse and ticks in Africa: past, present and future.
  *Parasitology Today*, 9(7), 266–271. https://doi.org/10.1016/0169-4758(93)90074-P — 衛星の気候変数の判別分析で
  分布を表す。**閾値は与えない**ので、ツェツェの規則の数の出典からは外した（本文は未見）。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`.
- Slicher van Bath, B. H. (1963). *The Agrarian History of Western Europe, A.D. 500–1850*. Edward Arnold.
  https://openlibrary.org/works/OL769197W — 引用箇所: `docs/p4-engine.md:225`.
- Staver, A. C., Archibald, S., & Levin, S. A. (2011). The global extent and determinants of savanna and forest as
  alternative biome states. *Science*, 334(6053), 230–232. https://doi.org/10.1126/science.1210465
  — 熱帯の閉じた森の降水（放牧の飼料を 0 に）。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`.
- Tallavaara, M., Eronen, J. T., & Luoto, M. (2018). Productivity, biodiversity, and pathogens influence the global
  hunter-gatherer population density. *PNAS*, 115(6), 1232–1237. https://doi.org/10.1073/pnas.1715638115
  — 狩猟採集民の密度の形（生産力で上がり、病原体で下がる）。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`; `docs/global.md` §6 G4.
- Wilmshurst, J. M., Hunt, T. L., Lipo, C. P., & Anderson, A. J. (2011). High-precision radiocarbon dating shows recent
  and rapid initial human colonization of East Polynesia. *PNAS*, 108(5), 1815–1820. https://doi.org/10.1073/pnas.1015876108
  — 東ポリネシアの定住の年代。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Wrigley, E. A., & Schofield, R. S. (1981). *The Population History of England, 1541–1871: A Reconstruction*. Edward Arnold /
  Harvard University Press. https://openlibrary.org/works/OL4639840W
  — リポジトリで要確認とされている（粗出生率の目安）。 — 引用箇所: `docs/p4-engine.md:406`.
- Wilson, A. (2006). The spread of foggara-based irrigation in the ancient Sahara. In D. Mattingly, S. McLaren, E. Savage,
  Y. al-Fasatwi & K. Gadgood (eds.), *The Libyan Desert: Natural Resources and Cultural Heritage* (pp. 205–216). Society
  for Libyan Studies. https://doi.org/10.2307/jj.14962424.22 — ガラマンテスのフォガラ。 — 引用箇所: `src/eranshahr/data/crop_ranges.py`.
- Wulff, H. E. (1966). *The Traditional Crafts of Persia*. MIT Press. https://openlibrary.org/works/OL183076W
  — カナート。 — 引用箇所: `docs/p4-engine.md:295, 1306`; `src/eranshahr/data/crop_ranges.py`（カナートの範囲、乾燥の規則）.
- Zaid, A., & de Wet, P. F. (2002). Climatic requirements of date palm (ch. IV). In A. Zaid (ed.), *Date Palm Cultivation*
  (FAO Plant Production and Protection Paper 156, Rev. 1). FAO. https://www.fao.org/4/Y4360E/y4360e08.htm
  — 雨は量より時（受粉と熟す時）。8〜10 月の各月 50 mm 未満で「良〜並」、三か月とも 50 mm 超で「とても悪い」。
  年や季節の降水の限界の数は**与えない**（ナツメヤシの規則の 100→300 mm は【仮置】のまま）。 — 引用箇所: `src/eranshahr/systems/livelihoods_world.py`.
- Zohary, D., Hopf, M., & Weiss, E. (2012). *Domestication of Plants in the Old World* (4th ed.). Oxford University
  Press. https://doi.org/10.1093/acprof:osobl/9780199549061.001.0001 （`docs/p4-engine.md` は年・版を書いていない）
  — 引用箇所: `docs/p4-engine.md:297, 1307`; `src/eranshahr/data/crop_ranges.py`.

### 1 年の作物・家畜・技術の範囲（G4、2026-12-17 に照合して足したもの）

`src/eranshahr/data/crop_ranges.py` の多角形と `src/eranshahr/systems/livelihoods_world.py` の閾値の出典。DOI はすべて
Crossref で著者・年・題・誌名を照合した。「本文」と書いたものは本文で値を確かめた。ほかは要旨・図・二次の要約による。

- Champion, L., & Fuller, D. Q. (2018). New evidence on the development of millet and rice economies in the Niger River
  Basin. In *Plants and People in the African Past* (pp. 529–547). Springer. https://doi.org/10.1007/978-3-319-89839-1_23
- Cubry, P., et al. (2018). The rise and fall of African rice cultivation revealed by analysis of 246 new genomes. *Current
  Biology*, 28, 2274–2282.e6. https://doi.org/10.1016/j.cub.2018.05.066 — アフリカ稲（内ニジェール・デルタ）。
- Deng, Z., Hung, H.-c., Carson, M. T., et al. (2020). Validating earliest rice farming in the Indonesian Archipelago.
  *Scientific Reports*, 10, 10984. https://doi.org/10.1038/s41598-020-67747-3
- Emerson, T. E., Hedman, K. M., Simon, M. L., et al. (2020). Isotopic confirmation of the timing and intensity of maize
  consumption in greater Cahokia. *American Antiquity*, 85(2), 241–262. https://doi.org/10.1017/aaq.2020.7
- Filipović, D., Meadows, J., Dal Corso, M., et al. (2020). New AMS ¹⁴C dates track the arrival and spread of broomcorn
  millet cultivation and agricultural change in prehistoric Europe. *Scientific Reports*, 10, 13698.
  https://doi.org/10.1038/s41598-020-70495-z
- Grillo, K. M., Prendergast, M. E., Contreras, D. A., et al. (2018). Pastoral Neolithic settlement at Luxmanda, Tanzania.
  *Journal of Field Archaeology*, 43(2), 102–120. https://doi.org/10.1080/00934690.2018.1431476
- Grollemund, R., Branford, S., Bostoen, K., et al. (2015). Bantu expansion shows that habitat alters the route and pace of
  human dispersals. *PNAS*, 112(43), 13296–13301. https://doi.org/10.1073/pnas.1503793112 （経路。1 年の線は与えない）
- Hart, J. P., & Lovis, W. A. (2013). Reevaluating what we know about the histories of maize in northeastern North America.
  *Journal of Archaeological Research*, 21, 175–216. https://doi.org/10.1007/s10814-012-9062-9
- Iriarte, J., Holst, I., Marozzi, O., et al. (2004). Evidence for cultivar adoption and emerging complexity during the
  mid-Holocene in the La Plata basin. *Nature*, 432, 614–617. https://doi.org/10.1038/nature02983
- Kistler, L., Maezumi, S. Y., Gregorio de Souza, J., et al. (2018). Multiproxy evidence highlights a complex evolutionary
  legacy of maize in South America. *Science*, 362, 1309–1313. https://doi.org/10.1126/science.aav0207
- Lander, F., & Russell, T. (2018). The archaeological evidence for the appearance of pastoralism and farming in southern
  Africa. *PLoS ONE*, 13(6), e0198941. https://doi.org/10.1371/journal.pone.0198941
- Leipe, C., Sergusheva, E. A., Müller, S., et al. (2017). Barley (*Hordeum vulgare*) in the Okhotsk culture (5th–10th
  century AD) of northern Japan. *PLoS ONE*, 12(3), e0174397. https://doi.org/10.1371/journal.pone.0174397
- Lightfoot, D. R. (1996). Syrian qanat Romani: history, ecology, abandonment. *Journal of Arid Environments*, 33, 321–336.
  https://doi.org/10.1006/jare.1996.0068 — 本文 p. 328：シリアのカナートの 75 % は年降水 100–300 mm、すべて 500 mm の
  等雨量線以下。イランの主な系も 100–300 mm（Beaumont 1989, p. 27 を引く）。カナートの乾燥の規則 300→500 mm の出典。
- Lightfoot, D. R. (2000). The origin and diffusion of qanats in Arabia: new evidence from the northern and southern
  peninsula. *The Geographical Journal*, 166(3), 215–226. https://doi.org/10.1111/j.1475-4959.2000.tb00021.x
- Linares, O. F. (2002). African rice (*Oryza glaberrima*): history and future potential. *PNAS*, 99(25), 16360–16365.
  https://doi.org/10.1073/pnas.252604599
- Liu, X., Lister, D. L., Zhao, Z., et al. (2017). Journey to the east: diverse routes and variable flowering times for
  wheat and barley en route to prehistoric China. *PLoS ONE*, 12(11), e0187405. https://doi.org/10.1371/journal.pone.0187405
- Losey, R. J., Nomokonova, T., Arzyutov, D. V., et al. (2021). Domestication as enskilment: harnessing reindeer in Arctic
  Siberia. *Journal of Archaeological Method and Theory*, 28, 197–231. https://doi.org/10.1007/s10816-020-09455-w
- Magee, P. (2005). The chronology and environmental background of Iron Age settlement in southeastern Iran and the question
  of the origin of the qanat. *Iranica Antiqua*, 40, 217–231. https://doi.org/10.2143/IA.40.0.583210
- Merrill, W. L., Hard, R. J., Mabry, J. B., et al. (2009). The diffusion of maize to the southwestern United States and its
  impact. *PNAS*, 106(50), 21019–21026. https://doi.org/10.1073/pnas.0906075106
- Miller, G. R., & Gill, A. L. (1990). Zooarchaeology at Pirincay, a Formative period site in highland Ecuador. *Journal of
  Field Archaeology*, 17(1), 49–68. https://doi.org/10.1179/009346990791548510
- Pagán-Jiménez, J. R., Rodríguez-Ramos, R., Reid, B. A., et al. (2015). Early dispersals of maize and other food plants
  into the Southern Caribbean and Northeastern South America. *Quaternary Science Reviews*, 123, 231–246.
  https://doi.org/10.1016/j.quascirev.2015.07.005
- Planella, M. T., Falabella, F., Belmar, C., et al. (2014[2015]). Huertos, chacras y sementeras. *Revista Española de
  Antropología Americana*, 44(2), 495–522. https://doi.org/10.5209/rev_REAA.2014.v44.n2.50727
- Pleurdeau, D., Imalwa, E., Détroit, F., et al. (2012). "Of sheep and men": earliest direct evidence of caprine
  domestication in southern Africa at Leopard Cave (Erongo, Namibia). *PLoS ONE*, 7(7), e40340.
  https://doi.org/10.1371/journal.pone.0040340
- Pollock, J. N. (ed.) (1982). *Training Manual for Tsetse Control Personnel*, Vol. 2: *Ecology and Behaviour of Tsetse*.
  FAO, Rome. https://openknowledge.fao.org/ （DOI なし）— 本文：17 °C 未満で成虫は普通に活動できない（p. 4）、スーダン帯
  （500–1000 mm）では *G. morsitans* が斑に（p. 9）、*G. morsitans* は年平均 19–28 °C（p. 25）、*G. pallidipes* は 2000 m
  より上にいない（p. 40）、*G. p. gambiensis* の北限は 1000 mm の線（p. 46）。頁は PDF の頁。ツェツェの規則の出典。
- Prendergast, M. E., Lipson, M., Sawchuk, E. A., et al. (2019). Ancient DNA reveals a multistep spread of the first herders
  into sub-Saharan Africa. *Science*, 365, eaaw6275. https://doi.org/10.1126/science.aaw6275
- Robbins, L. H., Campbell, A. C., Murphy, M. L., et al. (2005). The advent of herding in southern Africa: early AMS dates on
  domestic livestock from the Kalahari Desert. *Current Anthropology*, 46(4), 671–677. https://doi.org/10.1086/432748
- Russell, T., Silva, F., & Steele, J. (2014). Modelling the spread of farming in the Bantu-speaking regions of Africa: an
  archaeology-based phylogeography. *PLoS ONE*, 9(1), e87854. https://doi.org/10.1371/journal.pone.0087854
- Sadr, K. (2015). Livestock first reached southern Africa in two separate events. *PLoS ONE*, 10(8), e0134215.
  https://doi.org/10.1371/journal.pone.0134215
- Sealy, J., & Yates, R. (1994). The chronology of the introduction of pastoralism to the Cape, South Africa. *Antiquity*,
  68, 58–67. https://doi.org/10.1017/S0003598X00046196
- Seidensticker, D., Hubau, W., Verschuren, D., et al. (2021). Population collapse in Congo rainforest from 400 CE urges
  reassessment of the Bantu Expansion. *Science Advances*, 7(7), eabd8352. https://doi.org/10.1126/sciadv.abd8352
- Shimada, M., & Shimada, I. (1985). Prehistoric llama breeding and herding on the north coast of Peru. *American
  Antiquity*, 50(1), 3–26. https://doi.org/10.2307/280631
- Simon, M. L. (2017). Reevaluating the evidence for Middle Woodland maize from the Holding site. *American Antiquity*,
  82(1), 140–150. https://doi.org/10.1017/aaq.2016.2
- Smith, B. D., & Yarnell, R. A. (2009). Initial formation of an indigenous crop complex in eastern North America at
  3800 B.P. *PNAS*, 106(16), 6561–6566. https://doi.org/10.1073/pnas.0901846106
- Spengler, R. N., Stark, S., Zhou, X., et al. (2021). A journey to the west: the ancient dispersal of rice out of East
  Asia. *Rice*, 14, 83. https://doi.org/10.1186/s12284-021-00518-4
- Spooner, D. M., McLean, K., Ramsay, G., et al. (2005). A single domestication for potato based on multilocus amplified
  fragment length polymorphism genotyping. *PNAS*, 102(41), 14694–14699. https://doi.org/10.1073/pnas.0507400102
- Wheeler, J. C. (1995). Evolution and present situation of the South American Camelidae. *Biological Journal of the
  Linnean Society*, 54, 271–295. https://doi.org/10.1016/0024-4066(95)90021-7
- Wilson, A., Mattingly, D., & Sterry, M. (2020). The diffusion of irrigation technologies in the Sahara in antiquity. In
  *Mobile Technologies in the Ancient Sahara and Beyond* (pp. 68–114). Cambridge University Press.
  https://doi.org/10.1017/9781108908047.004


## 戦争・交渉・国家（政治学・軍事史）

- Bennett, D. S., & Stam, A. C., III (1996). The duration of interstate wars, 1816–1985. *American Political Science Review*,
  90(2), 239–257. https://doi.org/10.2307/2082882
  — 引用箇所: `docs/p6-borders.md` §13.1（:1020, 1062）, §13.8（:1477）; `src/eranshahr/systems/border_model.py:260`.
- Bennett, D. S., & Stam, A. C. (1998). The declining advantages of democracy: a combined model of war outcomes and duration.
  *Journal of Conflict Resolution*, 42(3), 344–366. https://doi.org/10.1177/0022002798042003007
  — 引用箇所: `docs/war-weariness-survey.md`.
- Blainey, G. (1973). *The Causes of War*. Macmillan. https://doi.org/10.1007/978-1-349-01690-7
  — リポジトリで要確認とされている（楽観の偏り）。 — 引用箇所: `docs/p6-borders.md:1491`; `border_model.py:341–342`.
- Bodart, G. (1916). *Losses of Life in Modern Wars: Austria-Hungary; France*. Clarendon Press (Carnegie Endowment).
  https://archive.org/details/lossesoflifeinmo00bodauoft — 引用箇所: `docs/p6-borders.md:1444`; `border_model.py:321`.
- Boulding, K. E. (1962). *Conflict and Defense: A General Theory*. Harper & Brothers. https://openlibrary.org/works/OL1423812W
  — 力の距離による減衰（loss-of-strength gradient）。 — 引用箇所: `docs/p6-borders.md:316`; `docs/g6-expansion-diagnosis.md` §11.
- Clodfelter, M. (2017). *Warfare and Armed Conflicts: A Statistical Encyclopedia of Casualty and Other Figures, 1492–2015*
  (4th ed.). McFarland. https://openlibrary.org/works/OL2725142W — 引用箇所: `docs/p6-borders.md:1444`; `border_model.py:321`.
- Croco, S. E. (2011). The decider's dilemma: leader culpability, war outcomes, and domestic punishment. *American Political
  Science Review*, 105(3), 457–477. https://doi.org/10.1017/S0003055411000219
  — 引用箇所: `docs/p6-borders.md:1344`; `border_model.py:358`.
- **要確認** Delbrück, H.（年・巻なし）. *Geschichte der Kriegskunst im Rahmen der politischen Geschichte*（英訳 *History of the Art of
  War within the Framework of Political History*, trans. W. J. Renfroe, Greenwood / University of Nebraska Press, 1975–1985）.
  https://openlibrary.org/works/OL1104599W — 敗走で散った兵の帰還。 — 引用箇所: `docs/p6-borders.md:1445`; `border_model.py:327`.
- Davis, D. R., & Weinstein, D. E. (2002). Bones, bombs, and break points: the geography of economic activity. *American Economic
  Review*, 92(5), 1269–1289. https://doi.org/10.1257/000282802762024502 — 引用箇所: `docs/war-weariness-survey.md`.
- Engels, D. W. (1978). *Alexander the Great and the Logistics of the Macedonian Army*. University of California Press.
  https://doi.org/10.1525/9780520352162 — 引用箇所: `docs/p6-borders.md:1136, 1146`; `border_model.py:317`;
  `docs/g6-expansion-diagnosis.md` §11.
- Fearon, J. D. (1994). Domestic political audiences and the escalation of international disputes. *American Political Science
  Review*, 88(3), 577–592. https://doi.org/10.2307/2944796 — 引用箇所: `docs/p6-borders.md:1343`; `border_model.py:356`.
- Fearon, J. D. (1995). Rationalist explanations for war. *International Organization*, 49(3), 379–414.
  https://doi.org/10.1017/S0020818300033324
  — 引用箇所: `docs/p6-borders.md` §13.2（:1076）, §13.12（:1341, 1380）, §13.13（:1397）; `border_model.py:192, 350, 1510`.
- Filson, D., & Werner, S. (2002). A bargaining model of war and peace: anticipating the onset, duration, and outcome of war.
  *American Journal of Political Science*, 46(4), 819–837. https://doi.org/10.2307/3088436 — 引用箇所: `docs/p6-borders.md:1486`.
- Fortna, V. P. (2003). Scraps of paper? Agreements and the durability of peace. *International Organization*, 57(2), 337–372.
  https://doi.org/10.1017/S0020818303572046 — 引用箇所: `docs/war-weariness-survey.md`.
- Fortna, V. P. (2004). *Peace Time: Cease-Fire Agreements and the Durability of Peace*. Princeton University Press.
  https://doi.org/10.1515/9780691187952 — 引用箇所: `docs/p6-borders.md:1480`; `border_model.py:374, 384, 387`.
- Garnham, D. (1986). War-proneness, war-weariness, and regime type: 1816–1980. *Journal of Peace Research*, 23(3), 279–289.
  https://doi.org/10.1177/002234338602300306 — 引用箇所: `docs/war-weariness-survey.md`.
- Gartner, S. S., & Segura, G. M. (1998). War, casualties, and public opinion. *Journal of Conflict Resolution*, 42(3), 278–300.
  https://doi.org/10.1177/0022002798042003004 — 引用箇所: `docs/war-weariness-survey.md`.
- Goemans, H. E. (2000). Fighting for survival: the fate of leaders and the duration of war. *Journal of Conflict Resolution*,
  44(5), 555–579. https://doi.org/10.1177/0022002700044005001 — 引用箇所: `docs/war-weariness-survey.md`.
- Goemans, H. E. (2000). *War and Punishment: The Causes of War Termination and the First World War*. Princeton University
  Press. https://doi.org/10.1515/9781400823956
  — 引用箇所: `docs/p6-borders.md:1021, 1060, 1342–1344`; `border_model.py:196, 356–358`.
- Goertz, G., & Diehl, P. F. (1992). *Territorial Changes and International Conflict*. Routledge.
  https://doi.org/10.4324/9780203207420 （DOI は Routledge の電子版） — 引用箇所: `docs/p6-borders.md:1077`.
- Goldstone, J. A. (1991). *Revolution and Rebellion in the Early Modern World*. University of California Press.
  https://doi.org/10.4324/9781315408620 （DOI は Routledge 2016 年の 25 周年版） — 引用箇所: `docs/p6-borders.md:1105`.
- **要確認** Hughes 1995（同定できない）。Lanchester の法則の前近代の会戦への適用として。 — 引用箇所: `docs/p6-borders.md:1138`.
- Iklé, F. C. (1971). *Every War Must End*. Columbia University Press. https://openlibrary.org/works/OL4087146W
  — 引用箇所: `docs/p6-borders.md:1342`; `border_model.py:356`.
- Johnson, D. D. P. (2004). *Overconfidence and War: The Havoc and Glory of Positive Illusions*. Harvard University Press.
  https://doi.org/10.4159/9780674039162 — 引用箇所: `docs/p6-borders.md:1491`; `border_model.py:342`.
- Kokkonen, A., & Sundell, A. (2014). Delivering stability—primogeniture and autocratic survival in European monarchies
  1000–1800. *American Political Science Review*, 108(2), 438–453. https://doi.org/10.1017/S000305541400015X
  — 引用箇所: `docs/p6-borders.md:1105, 1116`; `border_model.py:299`.
- Lanchester, F. W. (1916). *Aircraft in Warfare: The Dawn of the Fourth Arm*. Constable.
  https://archive.org/details/aircraftinwarfar00lancrich — 引用箇所: `docs/p6-borders.md:1033, 1137–1138`.
- Landers, J. (2003). *The Field and the Forge: Population, Production, and Power in the Pre-industrial West*. Oxford University
  Press. https://doi.org/10.1093/acprof:oso/9780199279579.001.0001
  — リポジトリで要確認とされている（ch. 13、損耗と攻囲の病の率）。
  — 引用箇所: `docs/p6-borders.md:1021, 1049, 1446`; `border_model.py:263, 336`.
- Levy, J. S., & Morgan, T. C. (1986). The war-weariness hypothesis: an empirical test. *American Journal of Political Science*,
  30(1), 26–49. https://doi.org/10.2307/2111293 — `docs/p6-borders.md` §13.17 は要確認とする。 — 引用箇所: `docs/war-weariness-survey.md`.
- Mueller, J. E. (1971). Trends in popular support for the wars in Korea and Vietnam. *American Political Science Review*, 65(2),
  358–375. https://doi.org/10.2307/1954454 — 引用箇所: `docs/war-weariness-survey.md`.
- Mueller, J. E. (1973). *War, Presidents and Public Opinion*. Wiley. https://openlibrary.org/works/OL3455278W
  — 引用箇所: `docs/p6-borders.md:1019, 1059`; `border_model.py:265`.
- Organski, A. F. K., & Kugler, J. (1977). The costs of major wars: the phoenix factor. *American Political Science Review*,
  71(4), 1347–1366. https://doi.org/10.2307/1961484 — 引用箇所: `docs/war-weariness-survey.md`.
- Pickering, J. (2002). War-weariness and cumulative effects: victors, vanquished, and subsequent interstate intervention.
  *Journal of Peace Research*, 39(3), 313–337. https://doi.org/10.1177/0022343302039003004 — 引用箇所: `docs/war-weariness-survey.md`.
- Powell, R. (2004). Bargaining and learning while fighting. *American Journal of Political Science*, 48(2), 344–361.
  https://doi.org/10.1111/j.0092-5853.2004.00074.x — 引用箇所: `docs/p6-borders.md:1341`; `border_model.py:192, 350–351`.
- Powell, R. (2006). War as a commitment problem. *International Organization*, 60(1), 169–203.
  https://doi.org/10.1017/S0020818306060061 — 引用箇所: `docs/p6-borders.md:1380, 1397`; `border_model.py:1510`.
- Sabin, P. (2000). The face of Roman battle. *Journal of Roman Studies*, 90, 1–17. https://doi.org/10.2307/300198
  — 引用箇所: `docs/p6-borders.md:1443–1444`; `border_model.py:320, 323`.
- Slantchev, B. L. (2003). The principle of convergence in wartime negotiations. *American Political Science Review*, 97(4),
  621–632. https://doi.org/10.1017/S0003055403000911 — 引用箇所: `docs/p6-borders.md:1076, 1483, 1486, 1341`; `border_model.py:192`.
- Slantchev, B. L. (2004). How initiators end their wars: the duration of warfare and the terms of peace. *American Journal of
  Political Science*, 48(4), 813–829. https://doi.org/10.1111/j.0092-5853.2004.00103.x — 引用箇所: `docs/p6-borders.md:1477`.
- Smith, A., & Stam, A. C. (2004). Bargaining and the nature of war. *Journal of Conflict Resolution*, 48(6), 783–813.
  https://doi.org/10.1177/0022002704268026 — 引用箇所: `docs/p6-borders.md:1486, 1469`; `border_model.py:347`.
- Staw, B. M. (1976). Knee-deep in the big muddy: a study of escalating commitment to a chosen course of action.
  *Organizational Behavior and Human Performance*, 16(1), 27–44. https://doi.org/10.1016/0030-5073(76)90005-2
  — 引用箇所: `docs/p6-borders.md:1343`; `border_model.py:356`.
- **要確認** Taylor & Leventhal（年・題なし、同定できない）。関与の深まりの文献として Staw 1976 と並べて挙げられている。
  — 引用箇所: `docs/p6-borders.md:1343`.
- Tullock, G. (1980). Efficient rent seeking. In J. M. Buchanan, R. D. Tollison & G. Tullock (eds.), *Toward a Theory of the
  Rent-Seeking Society* (pp. 97–112). Texas A&M University Press. https://doi.org/10.1007/978-1-4757-5055-3_2 （DOI は
  Lockard & Tullock (eds.) *Efficient Rent-Seeking*, Springer 2001 の再録）
  — 競争関数。 — 引用箇所: `docs/p6-borders.md:23, 390`; `border_model.py:229`.
- Turchin, P., & Nefedov, S. A. (2009). *Secular Cycles*. Princeton University Press. https://doi.org/10.1515/9781400830688
  — 引用箇所: `docs/p6-borders.md:1104`.
- van Creveld, M. (1977). *Supplying War: Logistics from Wallenstein to Patton*. Cambridge University Press.
  https://doi.org/10.1017/9780511816215 （DOI は 2004 年の第 2 版） — 引用箇所: `docs/p6-borders.md:1136`.
- Vuchinich, S., & Teachman, J. (1993). Influences on the duration of wars, strikes, riots, and family arguments. *Journal of
  Conflict Resolution*, 37(3), 544–568. https://doi.org/10.1177/0022002793037003007 — 引用箇所: `docs/war-weariness-survey.md`.
- Wagner, R. H. (2000). Bargaining and war. *American Journal of Political Science*, 44(3), 469–484.
  https://doi.org/10.2307/2669259 — 引用箇所: `docs/p6-borders.md:1076, 1091, 1486`.
- **要確認** Walter, B. F. (2006)。本文は *Reputation and Civil War* の題で引く（その本は 2009 年、次項）。主張（政府は他の
  離反を抑えるため小さな分離とも戦う）に最も合う 2006 年の論文：Walter, B. F. (2006). Building reputation: why governments fight
  some separatists but not others. *American Journal of Political Science*, 50(2), 313–330.
  https://doi.org/10.1111/j.1540-5907.2006.00186.x 。もう一本：Walter, B. F. (2006). Information, uncertainty, and the decision to
  secede. *International Organization*, 60(1), 105–135. https://doi.org/10.1017/S0020818306060048
  — 引用箇所: `docs/p6-borders.md:1384, 1394`; `border_model.py:362, 1505`; `tests/systems/test_border_model.py:1217`.
- Walter, B. F. (2009). *Reputation and Civil War: Why Separatist Conflicts Are So Violent*. Cambridge University Press.
  https://doi.org/10.1017/CBO9780511642012 — 引用箇所: `docs/p6-borders.md:1394`; `border_model.py:1505`.
- Weisiger, A., & Yarhi-Milo, K. (2015). Revisiting reputation: how past actions matter in international politics.
  *International Organization*, 69(2), 473–495. https://doi.org/10.1017/S0020818314000393
  — 引用箇所: `docs/p6-borders.md:1397`; `border_model.py:363, 1510`.
- Weisiger, A. (2016). Learning from the battlefield: information, domestic politics, and interstate war duration.
  *International Organization*, 70(2), 347–375. https://doi.org/10.1017/S0020818316000059 — 引用箇所: `docs/war-weariness-survey.md`.
- Werner, S. (1999). The precarious nature of peace: resolving the issues, enforcing the settlement, and renegotiating the
  terms. *American Journal of Political Science*, 43(3), 912–934. https://doi.org/10.2307/2991840
  — 引用箇所: `docs/p6-borders.md:1480`; `border_model.py:378, 384`.
- Werner, S., & Yuen, A. (2005). Making and keeping peace. *International Organization*, 59(2), 261–292.
  https://doi.org/10.1017/S0020818305050095 — 引用箇所: `border_model.py:378, 387`.

### G6 の時代の基準の率（2026-12-17 に Crossref で照合して足したもの）

`docs/global.md` §6 G6 のもっともらしさの検査表で桁を比べる率。合わせ込みには使わない。

- Arbesman, S. (2011). The life-spans of empires. *Historical Methods*, 44(3), 127–129.
  https://doi.org/10.1080/01615440.2011.577733 — 帝国の寿命は指数分布、λ = 0.46/世紀（平均約 220 年）。 — 引用箇所:
  `docs/global.md` §6 G6; `scripts/g6_run.py`.
- Bremer, S. A. (1992). Dangerous dyads: conditions affecting the likelihood of interstate war, 1816–1965. *Journal of Conflict
  Resolution*, 36(2), 309–341. https://doi.org/10.1177/0022002792036002005 — 隣接する対の戦争の始まり 0.0045/年。 — 引用箇所:
  `docs/war-onset-survey.md` §2.6; `docs/global.md` §6 G6.
- Ciliberti, L. (2025). On the life cycle of empires. *Cliodynamics*, 16(2). https://doi.org/10.21237/C7clio.53812
  — 帝国の寿命の平均 298 年、中央値 210 年。 — 引用箇所: `docs/global.md` §6 G6.
- Cioffi-Revilla, C., & Lai, D. (1995). War and politics in ancient China, 2700 B.C. to 722 B.C.: measurement and comparative
  analysis. *Journal of Conflict Resolution*, 39(3), 467–494. https://doi.org/10.1177/0022002795039003004
  — 古代中国の戦争の始まりの率は近代の約 1 割。 — 引用箇所: `docs/global.md` §6 G6.
- Hoffman, P. T. (2012). Why was it Europeans who conquered the world? *Journal of Economic History*, 72(3), 601–633.
  https://doi.org/10.1017/S0022050712000319 — 列強の戦争の年の割合（表 1・2：1550–1900 年に 23–71 %、中国 56 %）。 — 引用箇所:
  `docs/global.md` §6 G6.
- Levy, J. S. (1983). *War in the Modern Great Power System, 1495–1975*. University Press of Kentucky.
  https://doi.org/10.2307/j.ctt130jjmm（DOI は 2014 年の電子版） — 引用箇所: `docs/global.md` §6 G6.
- Sarkees, M. R., & Wayman, F. W. (2010). *Resort to War, 1816–2007*. CQ Press. https://doi.org/10.4135/9781608718276
  — Correlates of War の国家間戦争 v4.0（95 の戦争。長さの中央値 5.3 か月、平均 13.7 か月：データ
  `Inter-StateWarData_v4.0.csv` から 2026-12-17 に計算）。 — 引用箇所: `docs/global.md` §6 G6.
- Taagepera, R. (1978). Size and duration of empires: growth-decline curves, 3000 to 600 B.C. *Social Science Research*, 7(2),
  180–196. https://doi.org/10.1016/0049-089X(78)90010-8 — 引用箇所: `docs/global.md` §6 G6.
- Taagepera, R. (1979). Size and duration of empires: growth-decline curves, 600 B.C. to 600 A.D. *Social Science History*,
  3(3/4), 115–138. https://doi.org/10.2307/1170959 — 引用箇所: `docs/global.md` §6 G6.
- Tir, J., Schafer, P., Diehl, P. F., & Goertz, G. (1998). Territorial changes, 1816–1996: procedures and data. *Conflict
  Management and Peace Science*, 16(1), 89–97. https://doi.org/10.1177/073889429801600105 — 領土の移転 817 件（年に約 4.5）。
  — 引用箇所: `docs/global.md` §6 G6.

### G6 の距離の直し（2026-12-17 に Crossref で照合して足したもの）

`docs/g6-expansion-diagnosis.md` §11（講和の見込みを前線の力で、補給の基地が保持の年数で育つ）の形と値の目安。合わせ込みには
使わない。Boulding 1962 と Engels 1978 は上の項。

- Bueno de Mesquita, B. (1981). *The War Trap*. Yale University Press. https://openlibrary.org/search?q=the+war+trap+bueno+de+mesquita
  （DOI なし。Crossref には書評だけ） — 戦争の期待効用で能力を距離で割り引く。**要確認**：割引の式（章・頁）を本で確かめていない。
  — 引用箇所: `docs/g6-expansion-diagnosis.md` §11.1; `border_model.py`（`front_balance`）.
- Dyson, S. L. (1971). Native revolts in the Roman Empire. *Historia*, 20(2/3), 239–274. https://zenon.dainst.org/Record/000466648
  （DOI なし。DAI Zenon の目録。JSTOR の安定な URL は未確定） — 属州の反乱は征服から一世代ほど後（征服の次の世代）に起きる
  （要約は二次の紹介から。本文の頁は**要確認**）。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §11.1; `border_model.py`（`integration_years`）.
- Erdkamp, P. (1998). *Hunger and the Sword: Warfare and Food Supply in Roman Republican Wars (264–30 B.C.)*. Gieben.
  https://doi.org/10.1163/9789004525818（DOI は Brill の電子版） — 引用箇所: `docs/g6-expansion-diagnosis.md` §11.1;
  `border_model.py`（`supply_integration`）.
- Lemke, D. (1995). The tyranny of distance: redefining relevant dyads. *International Interactions*, 21(1), 23–38.
  https://doi.org/10.1080/03050629508434858 — 引用箇所: `docs/g6-expansion-diagnosis.md` §11.1; `border_model.py`（`front_balance`）.
- Roth, J. P. (1999). *The Logistics of the Roman Army at War (264 B.C.–A.D. 235)*. Brill (Columbia Studies in the Classical
  Tradition 23). https://doi.org/10.1163/9789004236325（DOI は Brill の電子版） — 引用箇所: `docs/g6-expansion-diagnosis.md` §11.1;
  `border_model.py`（`supply_integration`）.
- Webb, K. (2007). The continued importance of geographic distance and Boulding's loss of strength gradient. *Comparative
  Strategy*, 26(4), 295–310. https://doi.org/10.1080/01495930701598607 — 引用箇所: `docs/g6-expansion-diagnosis.md` §11.1.

### G6 の遊牧の動員（2026-12-17。書籍に DOI は無く、Crossref には書評だけ：照合した）

`docs/g6-expansion-diagnosis.md` §14（牧民の兵は家畜で養われ、動員の割合は牧民の人口から）の形と値の目安。合わせ込みには
使わない。史料（『史記』巻 110、『漢書』巻 48）は下の「史料」の項。Di Cosmo 2002 は下の「二次文献」の項。

- Barfield, T. J. (1989). *The Perilous Frontier: Nomadic Empires and China*. Basil Blackwell. DOI なし（Crossref には書評だけ：
  10.2307/2076180 ほか） — 外の辺境の戦略（襲撃と脅しで贈与・交易を引き出し、中国を保持しない）。頁と匈奴の人口・兵の数は
  **要確認**。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §14.1, §14.4.
- Khazanov, A. M. (1984). *Nomads and the Outside World*. Cambridge University Press（2nd ed. 1994, University of Wisconsin Press）。
  DOI なし（Crossref には書評だけ：10.2307/2802414 ほか） — 遊牧の定義（移動する粗放な牧畜が主）、牧民の軍。頁は**要確認**。
  — 引用箇所: `docs/g6-expansion-diagnosis.md` §14.1, §14.3; `polity.py`（`herder_threshold`）.
- May, T. (2007). *The Mongol Art of War: Chinggis Khan and the Mongol Military System*. Westholme. DOI なし（Crossref には書評
  だけ：10.4000/emscat.1916 ほか） — 1206 年の 95 の千戸（約 9.5 万）が信頼できる唯一の兵の数（二次の紹介から。**要確認**）。
  — 引用箇所: `docs/g6-expansion-diagnosis.md` §14.1; `polity.py`・`world_model.py`（`herder_mobilization` 0.1）.
- Sinor, D. (1972). Horse and pasture in Inner Asian history. *Oriens Extremus*, 19, 171–183（頁は**要確認**）。Sinor, *Inner Asia
  and its Contacts with Medieval Europe*（Variorum, 1977）II に再録。DOI なし。 — 牧草が草原の軍の大きさと農耕地での作戦を
  限る。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §14.1, §14.4.

### G6 の直し方 3：一つの講和が移す量と、征服と保持（2026-12-18 に Crossref で照合して足したもの）

`docs/g6-expansion-diagnosis.md` §16（面積の上限、動員力の上限、保持の能力）の形と値の目安。合わせ込みには使わない。Tir et al.
1998、Goertz & Diehl 1992、Taagepera 1978・1979、Boulding 1962、Dyson 1971、Fearon 1995、Powell 2006、Wagner 2000、
Slantchev 2003、Werner 1999、Barfield 1989、Di Cosmo 2002、Hulsewé & Loewe 1979 は他の項。頁は特に断らないかぎり**要確認**。

- Alesina, A., & Spolaore, E. (1997). On the number and size of nations. *Quarterly Journal of Economics*, 112(4), 1027–1056.
  https://doi.org/10.1162/003355300555411 — 国の大きさは規模の利得と住民の異質さの費用の釣り合い。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §16.1.
- Collins, R. (1995). Prediction in macrosociology: the case of the Soviet collapse. *American Journal of Sociology*, 100(6),
  1552–1593. https://doi.org/10.1086/230672 — 地政学の原理（過剰な拡大、前線の数）。1978 年の初出（*Research in Social
  Movements, Conflicts and Change* 1）は DOI なしで未照合（**要確認**）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Correlates of War Project. *Territorial Change*（v6, 1816–2018）. https://correlatesofwar.org/data-sets/territorial-change（DOI
  なし） — 一つの移転の面積の分位は文献の調べの作業で v6 から数え直した値（§16.1。**要確認**：数え直しの手順はリポジトリに
  無い）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1, §16.3.
- Fazal, T. M. (2004). State death in the international system. *International Organization*, 58(2), 311–344.
  https://doi.org/10.1017/S0020818304582048 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Fazal, T. M. (2007). *State Death: The Politics and Geography of Conquest, Occupation, and Annexation*. Princeton University
  Press. https://doi.org/10.1515/9781400841448（Crossref の日付は電子版の 2011 年） — 1816–2000 年に国家の 1/4 超が死ぬ（出版社の
  紹介。正確な数は**要確認**）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Gilpin, R. (1981). *War and Change in World Politics*. Cambridge University Press. https://doi.org/10.1017/CBO9780511664267 —
  拡大の限界の利得の逓減。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Hechter, M. (2000). *Containing Nationalism*. Oxford University Press. https://doi.org/10.1093/019924751X.001.0001（Crossref は
  オンライン版の 2001 年） — 直接の支配と間接の支配の費用。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Hopkins, K. (1980). Taxes and trade in the Roman Empire (200 B.C.–A.D. 400). *Journal of Roman Studies*, 70, 101–125.
  https://doi.org/10.2307/299558 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- MacMullen, R. (1980). How big was the Roman imperial army? *Klio*, 62, 451–460. https://doi.org/10.1524/klio.1980.62.62.451
  — 帝政ローマの軍の大きさ（43.8 万という引用は**要確認**）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1;
  `border_model.py`（`holding_people_per_soldier`）.
- Perdue, P. C. (2005). *China Marches West: The Qing Conquest of Central Eurasia*. Harvard University Press.
  https://doi.org/10.4159/9780674042025 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1; `docs/evaluation-criteria.md` §6 の 5.
- Quinlivan, J. T. (1995). Force requirements in stability operations. *Parameters*, 25(4), 59–69.
  https://doi.org/10.55540/0031-1723.1751（Crossref は 25(1)、RAND の再録は vol. XXV no. 4, Winter 1995–96。号は**要確認**）
  — 住民 1,000 人に 20 人（争われる土地）、2.2 人（戦後ドイツ）。本文の頁は**要確認**（二次の記事で確かめた）。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §16.1, §16.3; `border_model.py`（`holding_people_per_soldier`）.
- Taagepera, R. (1997). Expansion and contraction patterns of large polities: context for Russia. *International Studies
  Quarterly*, 41(3), 475–504. https://doi.org/10.1111/0020-8833.00053 — 78 の大きな政体で、最大の 1/2 超を保つ期間の中央値
  130 年、D ≈ 25·R^0.5（頁は**要確認**：pp. 479–481、489–491 と推定）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.
- Turchin, P. (2003). *Historical Dynamics: Why States Rise and Fall*. Princeton University Press. DOI は未確定（**要確認**）。
  — 引用箇所: `docs/g6-expansion-diagnosis.md` §16.1.

### G6 の候補 4 の後半：保持の費用（2026-12-18 に Crossref で照合して足したもの）

`docs/g6-expansion-diagnosis.md` §20（新しい土地の徴税の効率、守りの兵）の形の根拠。値は取っていない（新しい係数は無い）。
Gilpin 1981、Alesina & Spolaore 1997、Quinlivan 1995 は上の項。頁は特に断らないかぎり**要確認**。

- Bean, R. (1973). War and the birth of the nation state. *Journal of Economic History*, 33(1), 203–221.
  https://doi.org/10.1017/S0022050700076531 — 国の大きさは軍事の利得と支配の費用の限界の釣り合い。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §20.1.
- Kiser, E. (1994). Markets and hierarchies in early modern tax systems: a principal-agent analysis. *Politics & Society*,
  22(3), 284–315. https://doi.org/10.1177/0032329294022003003 — 徴税の代理人を見張る費用。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §20.1; `polity.py`（`integrated_taxation`）.
- Liberman, P. (1996). *Does Conquest Pay? The Exploitation of Occupied Industrial Societies*. Princeton University Press.
  https://doi.org/10.2307/j.ctt7t7jh（Crossref の日付は 1998 年の版） — 征服が引き合うかは占領の抑えの費用で決まる（近代の
  工業国）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §20.1; `border_model.py`（`holding_garrison`）.
- Ma, D., & Rubin, J. (2019). The paradox of power: principal-agent problems and administrative capacity in Imperial China
  (and other absolutist regimes). *Journal of Comparative Economics*, 47(2), 277–294. https://doi.org/10.1016/j.jce.2019.03.002
  — 引用箇所: `docs/g6-expansion-diagnosis.md` §20.1.
- Monson, A., & Scheidel, W. (eds.) (2015). *Fiscal Regimes and the Political Economy of Premodern States*. Cambridge
  University Press. https://doi.org/10.1017/CBO9781316105436 — 前近代の国の財政の体制の比べ。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §20.1.
- Stasavage, D. (2010). When distance mattered: geographic scale and the development of European representative assemblies.
  *American Political Science Review*, 104(4), 625–643. https://doi.org/10.1017/S0003055410000444 — 距離が統治と監督の費用を
  上げた。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §20.1; `polity.py`（`integrated_taxation`）.

### P7 の設計（2026-12-18 に Crossref で照合して足したもの）

著者・年・題・誌・巻・頁を Crossref の API で照合した。値の頁は本文で確かめていないものがある（`docs/p7-design.md` §13 の要確認）。
引用箇所はすべて `docs/p7-design.md`。

- Spratt & Lisiecki 2016：上の「データの出典」の項（データの版と sha256 もそこ）。海面の曲線（Beyer 2020・Krapp 2021 の海陸もこれ）。§4.1。
- Lambeck, K., Rouby, H., Purcell, A., Sun, Y., & Sambridge, M. (2014). Sea level and global ice volumes from the Last Glacial
  Maximum to the Holocene. *PNAS*, 111, 15296–15303. https://doi.org/10.1073/pnas.1411762111 — §4.1。
- Waelbroeck, C., et al. (2002). Sea-level and deep water temperature changes derived from benthic foraminifera isotopic records.
  *Quaternary Science Reviews*, 21, 295–305. https://doi.org/10.1016/S0277-3791(01)00101-9 — §4.1。
- Peltier, W. R., Argus, D. F., & Drummond, R. (2015). Space geodesy constrains ice age terminal deglaciation: The global
  ICE-6G_C (VM5a) model. *JGR Solid Earth*, 120, 450–487. https://doi.org/10.1002/2014JB011176 — 氷床・GIA。§4.1。
- Hublin, J.-J., et al. (2020). Initial Upper Palaeolithic *Homo sapiens* from Bacho Kiro Cave, Bulgaria. *Nature*, 581,
  299–302. https://doi.org/10.1038/s41586-020-2259-z — ヨーロッパの到達（P7-E1）。
- Slimak, L., et al. (2022). Modern human incursion into Neanderthal territories 54,000 years ago at Mandrin, France.
  *Science Advances*, 8, eabj9496. https://doi.org/10.1126/sciadv.abj9496 — P7-E1。
- Clarkson, C., et al. (2017). Human occupation of northern Australia by 65,000 years ago. *Nature*, 547, 306–310.
  https://doi.org/10.1038/nature22968 — サフル（P7-E2）。
- O'Connell, J. F., et al. (2018). When did *Homo sapiens* first reach Southeast Asia and Sahul? *PNAS*, 115, 8482–8490.
  https://doi.org/10.1073/pnas.1808385115 — P7-E2。
- Bennett, M. R., et al. (2021). Evidence of humans in North America during the Last Glacial Maximum. *Science*, 373,
  1528–1531. https://doi.org/10.1126/science.abg7586 — アメリカ（P7-E3）。
- Waters, M. R. (2019). Late Pleistocene exploration and settlement of the Americas by modern humans. *Science*, 365,
  eaat5447. https://doi.org/10.1126/science.aat5447 — P7-E3。
- Bergström, A., Stringer, C., Hajdinjak, M., Scerri, E. M. L., & Skoglund, P. (2021). Origins of modern human ancestry.
  *Nature*, 590, 229–237. https://doi.org/10.1038/s41586-021-03244-5 — §1。
- Groucutt, H. S., et al. (2015). Rethinking the dispersal of *Homo sapiens* out of Africa. *Evolutionary Anthropology*, 24,
  149–164. https://doi.org/10.1002/evan.21455 — §1。
- Hoffecker, J. F., Elias, S. A., & O'Rourke, D. H. (2014). Out of Beringia? *Science*, 343, 979–980.
  https://doi.org/10.1126/science.1250768 — §4.2。
- Bird, M. I., et al. (2019). Early human settlement of Sahul was not an accident. *Scientific Reports*, 9, 8220.
  https://doi.org/10.1038/s41598-019-42946-9 — 渡海（§5.3）。
- Timmermann, A., et al. (2022). Climate effects on archaic human habitats and species successions. *Nature*, 604, 495–501.
  https://doi.org/10.1038/s41586-022-04600-9 — 他の人類（範囲の外、§1）。
- Li, H., & Durbin, R. (2011). Inference of human population history from individual whole-genome sequences. *Nature*, 475,
  493–496. https://doi.org/10.1038/nature10231 — 有効集団の大きさ（§6）。
- Scerri, E. M. L., et al. (2018). Did our species evolve in subdivided populations across Africa, and why does it matter?
  *Trends in Ecology & Evolution*, 33, 582–594. https://doi.org/10.1016/j.tree.2018.05.005 — §6。
- Tallavaara, M., Luoto, M., Korhonen, N., Järvinen, H., & Seppä, H. (2015). Human population dynamics in Europe over the Last
  Glacial Maximum. *PNAS*, 112, 8232–8237. https://doi.org/10.1073/pnas.1503784112 — P7-R3 の D。
- Hamilton, M. J., Milne, B. T., Walker, R. S., Burger, O., & Brown, J. H. (2007). The complex structure of hunter–gatherer
  social networks. *Proc. R. Soc. B*, 274, 2195–2203. https://doi.org/10.1098/rspb.2007.0564 — L（§8.11）。
- Marlowe, F. W. (2005). Hunter-gatherers and human evolution. *Evolutionary Anthropology*, 14, 54–67.
  https://doi.org/10.1002/evan.20046 — §8.11。
- Dunbar, R. I. M. (1992). Neocortex size as a constraint on group size in primates. *Journal of Human Evolution*, 22,
  469–493. https://doi.org/10.1016/0047-2484(92)90081-J — λ（§8.11）。
- Zeder, M. A. (2011). The origins of agriculture in the Near East. *Current Anthropology*, 52, S221–S235.
  https://doi.org/10.1086/659307 — §7.1。
- Purugganan, M. D., & Fuller, D. Q. (2009). The nature of selection during plant domestication. *Nature*, 457, 843–848.
  https://doi.org/10.1038/nature07895 — §7.1。
- Pinhasi, R., Fort, J., & Ammerman, A. J. (2005). Tracing the origin and spread of agriculture in Europe. *PLoS Biology*, 3,
  e410. https://doi.org/10.1371/journal.pbio.0030410 — 前線の速さ（P7-R4）。
- Richerson, P. J., Boyd, R., & Bettinger, R. L. (2001). Was agriculture impossible during the Pleistocene but mandatory during
  the Holocene? *American Antiquity*, 66, 387–411. https://doi.org/10.2307/2694241 — §7.1。
- Borcan, O., Olsson, O., & Putterman, L. (2021). Transition to agriculture and first state presence: A global analysis.
  *Explorations in Economic History*, 82, 101404. https://doi.org/10.1016/j.eeh.2021.101404 — 遅れ 約 3.1 千年（内生）・
  2.7 千年（外から）は要旨から（本文の表は**要確認**）。P7-R5。
- Mayshar, J., Moav, O., & Pascali, L. (2022). The origin of the state: Land productivity or appropriability? *Journal of
  Political Economy*, 130, 1091–1144. https://doi.org/10.1086/718372 — S の取り立てやすさ（§8.3）。
- Turchin, P. (2009). A theory for formation of large empires. *Journal of Global History*, 4, 191–217.
  https://doi.org/10.1017/S174002280900312X — §9.3。
- Turchin, P., Currie, T. E., Turner, E. A. L., & Gavrilets, S. (2013). War, space, and the evolution of Old World complex
  societies. *PNAS*, 110, 16384–16389. https://doi.org/10.1073/pnas.1308825110 — §9.3。

### P7-4 栽培化・家畜化の中心と年代（2026-12-18 に Crossref で照合して足したもの）

値をどこで読んだか（要旨・本文・図）は `src/eranshahr/data/domestication.py` の各行と `docs/p7-agri.md` §1。既存の項目
（Larson et al. 2014、Fuller 2011、Spooner et al. 2005、Wheeler 1995、Zeder 2011、Cubry et al. 2018、Pinhasi et al. 2005）は
上の節のまま。

- Fuller, D. Q., Denham, T., Arroyo-Kalin, M., Lucas, L., Stevens, C. J., Qin, L., Allaby, R. G., & Purugganan, M. D.
  (2014). Convergent evolution and parallelism in plant domestication revealed by an expanding archaeological record.
  *PNAS*, 111, 6147–6152. https://doi.org/10.1073/pnas.1308937110 — Fig. 2 と本文（脱粒しない型の割合の時間）。
- Tanno, K., & Willcox, G. (2006). How fast was wild wheat domesticated? *Science*, 311, 1886.
  https://doi.org/10.1126/science.1124635
- Fuller, D. Q. (2007). Contrasting patterns in crop domestication and domestication rates. *Annals of Botany*, 100,
  903–924. https://doi.org/10.1093/aob/mcm048
- Fuller, D. Q., Qin, L., Zheng, Y., Zhao, Z., Chen, X., Hosoya, L. A., & Sun, G.-P. (2009). The domestication process
  and domestication rate in rice: spikelet bases from the Lower Yangtze. *Science*, 323, 1607–1610.
  https://doi.org/10.1126/science.1166605
- Zeder, M. A. (2008). Domestication and early agriculture in the Mediterranean Basin: origins, diffusion, and impact.
  *PNAS*, 105, 11597–11604. https://doi.org/10.1073/pnas.0801317105
- Zeder, M. A., & Hesse, B. (2000). The initial domestication of goats (*Capra hircus*) in the Zagros Mountains 10,000
  years ago. *Science*, 287, 2254–2257. https://doi.org/10.1126/science.287.5461.2254
- Lu, H., Zhang, J., Liu, K., et al. (2009). Earliest domestication of common millet (*Panicum miliaceum*) in East Asia
  extended to 10,000 years ago. *PNAS*, 106, 7367–7372. https://doi.org/10.1073/pnas.0900158106
- Yang, X., Wan, Z., Perry, L., et al. (2012). Early millet use in northern China. *PNAS*, 109, 3726–3730.
  https://doi.org/10.1073/pnas.1115430109
- Winchell, F., Stevens, C. J., Murphy, C., Champion, L., & Fuller, D. Q. (2017). Evidence for sorghum domestication in
  fourth millennium BC eastern Sudan. *Current Anthropology*, 58, 673–683. https://doi.org/10.1086/693898 — pp. 674–675。
- Manning, K., Pelling, R., Higham, T., Schwenniger, J.-L., & Fuller, D. Q. (2011). 4500-year old domesticated pearl
  millet (*Pennisetum glaucum*) from the Tilemsi Valley, Mali. *Journal of Archaeological Science*, 38, 312–322.
  https://doi.org/10.1016/j.jas.2010.09.007 — 題だけ（本文・要旨は読めず、要確認）。
- Denham, T. P., Haberle, S. G., Lentfer, C., et al. (2003). Origins of agriculture at Kuk Swamp in the highlands of New
  Guinea. *Science*, 301, 189–193. https://doi.org/10.1126/science.1085255
- Lombardo, U., Iriarte, J., Hilbert, L., et al. (2020). Early Holocene crop cultivation and landscape modification in
  Amazonia. *Nature*, 581, 190–193. https://doi.org/10.1038/s41586-020-2162-7
- Piperno, D. R. (2011). The origins of plant cultivation and domestication in the New World tropics. *Current
  Anthropology*, 52, S453–S470. https://doi.org/10.1086/659998（既存の Piperno 2011 と同じ。DOI を足した）
- Scarcelli, N., Cubry, P., Akakpo, R., et al. (2019). Yam genomics supports West Africa as a major cradle of crop
  domestication. *Science Advances*, 5, eaaw1947. https://doi.org/10.1126/sciadv.aaw1947
- Piperno, D. R., Ranere, A. J., Holst, I., Iriarte, J., & Dickau, R. (2009). Starch grain and phytolith evidence for
  early ninth millennium B.P. maize from the Central Balsas River Valley, Mexico. *PNAS*, 106, 5019–5024.
  https://doi.org/10.1073/pnas.0812525106
- Piperno, D. R., & Flannery, K. V. (2001). The earliest archaeological maize (*Zea mays* L.) from highland Mexico.
  *PNAS*, 98, 2101–2103. https://doi.org/10.1073/pnas.98.4.2101
- Kennett, D. J., Prufer, K. M., Culleton, B. J., et al. (2020). Early isotopic evidence for maize as a staple grain in
  the Americas. *Science Advances*, 6, eaba3245. https://doi.org/10.1126/sciadv.aba3245 — ベリーズのマヤ低地（バルサスではない）。
- Tengberg, M. (2012). Beginnings and early history of date palm garden cultivation in the Middle East. *Journal of Arid
  Environments*, 86, 139–147. https://doi.org/10.1016/j.jaridenv.2011.11.022 — 本文は読めず（要確認）。
- Librado, P., Khan, N., Fages, A., et al. (2021). The origins and spread of domestic horses from the Western Eurasian
  steppes. *Nature*, 598, 634–640. https://doi.org/10.1038/s41586-021-04018-9
- Outram, A. K., Stear, N. A., Bendrey, R., et al. (2009). The earliest horse harnessing and milking. *Science*, 323,
  1332–1335. https://doi.org/10.1126/science.1168594
- Gaunitz, C., Fages, A., Hanghøj, K., et al. (2018). Ancient genomes revisit the ancestry of domestic and Przewalski's
  horses. *Science*, 360, 111–114. https://doi.org/10.1126/science.aao3297
- Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number generators. In *Proceedings of the
  2014 ACM International Conference on Object Oriented Programming Systems Languages & Applications* (OOPSLA), 453–472.
  https://doi.org/10.1145/2660193.2660195 — splitmix64（`systems/agriculture.py` の `node_uniforms`）。
- **仕組みの文献の裏付け（`docs/p7-agri.md` §8）**：
  Fort, J. (2012). Synthesis between demic and cultural diffusion in the Neolithic transition in Europe. *PNAS*, 109,
  18669–18673. https://doi.org/10.1073/pnas.1200662109 — 要旨、Fig. 1（C = 1.0–10.9）、Methods 式 7–8。
  Fort, J. (2015). Demic and cultural diffusion propagated the Neolithic transition across different regions of Europe.
  *Journal of the Royal Society Interface*, 12, 20150166. https://doi.org/10.1098/rsif.2015.0166 — 要旨、式 2.3。
  Ammerman, A. J., & Cavalli-Sforza, L. L. (1971). Measuring the rate of spread of early farming in Europe. *Man*, 6, 674.
  https://doi.org/10.2307/2799190 ；(1984). *The Neolithic Transition and the Genetics of Populations in Europe*. Princeton
  University Press. https://doi.org/10.1515/9781400853113 （どちらも DOI だけ）。
  Skoglund, P., et al. (2012). *Science*, 336, 466–469. https://doi.org/10.1126/science.1216304 ；Haak, W., et al. (2015).
  *Nature*, 522, 207–211. https://doi.org/10.1038/nature14317 ；Mathieson, I., et al. (2015). *Nature*, 528, 499–503.
  https://doi.org/10.1038/nature16152 ；Lazaridis, I., et al. (2016). *Nature*, 536, 419–424.
  https://doi.org/10.1038/nature19310 ；Olalde, I., et al. (2018). *Nature*, 555, 190–196. https://doi.org/10.1038/nature25738 。
  Dickau, R., Ranere, A. J., & Cooke, R. G. (2007). Starch grain evidence for the preceramic dispersals of maize and root
  crops into tropical dry and humid forests of Panama. *PNAS*, 104, 3651–3656. https://doi.org/10.1073/pnas.0611605104
  Bass, F. M. (1969). A new product growth for model consumer durables. *Management Science*, 15, 215–227.
  https://doi.org/10.1287/mnsc.15.5.215 ；Granovetter, M. (1978). Threshold models of collective behavior. *American Journal
  of Sociology*, 83, 1420–1443. https://doi.org/10.1086/226707 ；Henrich, J. (2001). Cultural transmission and the diffusion
  of innovations. *American Anthropologist*, 103, 992–1013. https://doi.org/10.1525/aa.2001.103.4.992 ；Cavalli-Sforza, L. L.,
  & Feldman, M. W. (1981). *Cultural Transmission and Evolution*. Princeton University Press.
  https://doi.org/10.1515/9780691209357 （この 4 つは DOI だけ）。Anthony, D. W. (2007). *The Horse, the Wheel, and Language*.
  Princeton University Press. https://doi.org/10.1515/9781400831104 （Crossref の年は 2008、DOI だけ）。
- **要確認の年代の裏付け（同 §8）**：Fuller, D. Q., et al. (2021). Transition from wild to domesticated pearl millet
  (*Pennisetum glaucum*) revealed in ceramic temper at three Middle Holocene sites in northern Mali. *African Archaeological
  Review*, 38, 211–230. https://doi.org/10.1007/s10437-021-09428-8 ；Yacobaccio, H. D. (2021). The domestication of South
  American camelids: a review. *Animal Frontiers*, 11, 43–51. https://doi.org/10.1093/af/vfaa065 ；Mengoni Goñalons, G. L.
  (2008). Camelids in ancient Andean societies. *Quaternary International*, 185, 59–68.
  https://doi.org/10.1016/j.quaint.2007.05.022 （DOI だけ）；Isendahl, C. (2011). The domestication and early spread of manioc
  (*Manihot esculenta* Crantz). *Latin American Antiquity*, 22, 452–468. https://doi.org/10.7183/1045-6635.22.4.452 。
- 照合したが値を読めなかったもの：Fuller, Asouti & Purugganan (2012). *Vegetation History and Archaeobotany*, 21, 131–145.
  https://doi.org/10.1007/s00334-011-0329-8（要確認）。Champion, L., & Fuller, D. Q. (2018). In *Plants and People in the
  African Past* (pp. 529–547). https://doi.org/10.1007/978-3-319-89839-1_23（既存、本文は要確認）。

### P7 の耕地（2026-12-18 に Crossref で照合して足したもの）

値をどこで読んだか（本文・要旨・図・二次の引用）は `docs/p7-crop.md` §1.6。既存の項目（Klein Goldewijk et al. 2017（HYDE
3.2：§2.3.1・§4.2・§5・Table 6 を本文で読んだ）、Boserup 1965）は上の節のまま。

- Kaplan, J. O., Krumhardt, K. M., Ellis, E. C., Ruddiman, W. F., Lemmen, C., & Klein Goldewijk, K. (2011). Holocene carbon
  emissions as a result of anthropogenic land cover change. *The Holocene*, 21, 775–791. https://doi.org/10.1177/0959683610386983
  — 本文 pp. 2–6、Table 1、Fig. 2（1 人あたりの ALCC、図から ±0.2 ha で読んだ）。
- Kaplan, J. O., Krumhardt, K. M., & Zimmermann, N. (2009). The prehistoric and preindustrial deforestation of Europe.
  *Quaternary Science Reviews*, 28, 3016–3034. https://doi.org/10.1016/j.quascirev.2009.09.028 （DOI だけ。本文は読めず、
  Kaplan et al. 2011・2017 の要約で読んだ）
- Kaplan, J. O., Krumhardt, K. M., Gaillard, M.-J., et al. (2017). Constraining the deforestation history of Europe:
  evaluation of historical land use scenarios with pollen-based land cover reconstructions. *Land*, 6(4), 91.
  https://doi.org/10.3390/land6040091 — §2.2（KK10 の関数の要約）。
- Ruddiman, W. F., & Ellis, E. C. (2009). Effect of per-capita land use changes on Holocene forest clearance and CO2
  emissions. *Quaternary Science Reviews*, 28, 3011–3015. https://doi.org/10.1016/j.quascirev.2009.05.022 （DOI だけ。値は
  Kaplan et al. 2011 の引用と図で読んだ）
- Ellis, E. C., Kaplan, J. O., Fuller, D. Q., Vavrus, S., Klein Goldewijk, K., & Verburg, P. H. (2013). Used planet: a global
  history. *PNAS*, 110, 7978–7985. https://doi.org/10.1073/pnas.1217241110 — 本文（系ごとの ha/人の数は無い）。
- Padoch, C. (1982). *Migration and Its Alternatives among the Iban of Sarawak*. Brill. https://doi.org/10.26530/oapen_613337
  — 本文 p. 61、p. 71、Table 5・7（Freeman 1970 の労働日を引く）。
- Carneiro, R. L. (1961). Slash-and-burn cultivation among the Kuikuru and its implications for cultural development in the
  Amazon Basin. *Antropológica*, Suppl. 2, 47–65（DOI 無し、題は要確認。再録（Lyon ed., *Native South Americans*）の本文で
  読んだ）。Carneiro, R. L. (1983). The cultivation of
  manioc among the Kuikuru of the Upper Xingú. In *Adaptive Responses of Native Amazonians* (pp. 65–111). Academic Press.
  https://doi.org/10.1016/b978-0-12-321250-4.50007-5 （断片だけ）
- FAO (1974). *Shifting Cultivation and Soil Conservation in Africa*. FAO Soils Bulletin 24（DOI 無し）— 本文：Ruthenberg の章
  pp. 99–102（R の定義、伐開の 179–450 時間/ha）、p. 82（Conklin 1957 の引用）、p. 83（Ozbilen 1971 の引用）、Table 6。
  Conklin, H. C. (1957). *Hanunóo Agriculture*. FAO Forestry Development Paper 12（DOI 無し、原本は読めず）。Ruthenberg, H.
  (1980). *Farming Systems in the Tropics* (3rd ed.). Clarendon（DOI 無し、FAO Forestry Paper 50（1984）p. 5 の引用で読んだ）。
- Denevan, W. M. (1992). 石斧と金属の斧の焼畑についての論文（原文の書誌は**要確認**、DOI 無し）。ポルトガル語訳
  *Amazônica* 2(2), 2010, pp. 361–365 で Carneiro 1979b の石斧の数を読んだ（二次）。Saraydar, S., & Shimada, I. (1971). A quantitative comparison of efficiency between a stone axe and a
  steel axe. *American Antiquity*, 36, 216–217. https://doi.org/10.2307/278680 （DOI だけ）
- Poorter, L., et al. (2016). Biomass resilience of Neotropical secondary forests. *Nature*, 530, 211–214.
  https://doi.org/10.1038/nature16512 — 要旨（90 % の回復まで中央値 66 年）。
- FAO & IIASA (2021). *Global Agro-Ecological Zones version 4 (GAEZ v4): Model documentation*. FAO.
  https://doi.org/10.4060/cb4744en — 本文 p. 17、pp. 108–109、Table 6-14、付表 A6-8.1（勾配の階級と低投入の適否）。
- 照合したが本文を読めなかったもの（労働日の値は要確認）：Halstead, P. (2014). *Two Oxen Ahead*. Wiley.
  https://doi.org/10.1002/9781118819333 ；Bogaard, A. (2004). *Neolithic Farming in Central Europe*. Routledge.
  https://doi.org/10.4324/9780203358009 ；Bray, F. (1986). *The Rice Economies*. University of California Press.
  https://doi.org/10.1525/9780520914933 ；Boserup, E. (2014 再刊). *The Conditions of Agricultural Growth*. Routledge.
  https://doi.org/10.4324/9781315070360 （休閑の段 pp. 15–16 は Kumar 1973 の引用で読んだ）。

### P7 の環境収容力（2026-12-19 に Crossref で照合して足したもの）

値と読んだ所は `docs/p7-cap.md` §4・§5。「二次」は引いた文献を名指しで読んだもの。既存の項目（Boserup 1965、Halstead 2014、
Bogaard 2004、Clark & Haswell 1970、Ruthenberg 1980、FAO SB24、Kennett・Piperno など）は上の節のまま。

- Piperno, D. R., & Flannery, K. V. (2001). The earliest archaeological maize (*Zea mays* L.) from highland Mexico. *PNAS*, 98,
  2101–2103. https://doi.org/10.1073/pnas.98.4.2101 — Fig. 2 の説明・本文。
- Benz, B. F. (2001). Archaeological evidence of teosinte domestication from Guilá Naquitz, Oaxaca. *PNAS*, 98, 2104–2106.
  https://doi.org/10.1073/pnas.98.4.2104 — Fig. 2・Discussion。
- Kennett, D. J., et al. (2017). High-precision chronology for Central American maize diversification from El Gigante rockshelter,
  Honduras. *PNAS*, 114, 9026–9031. https://doi.org/10.1073/pnas.1705052114 — 本文。
- Kennett, D. J., et al. (2020). Early isotopic evidence for maize as a staple grain in the Americas. *Science Advances*, 6,
  eaba3245. https://doi.org/10.1126/sciadv.aba3245 — 要旨・Results。
- Turchin, P., et al. (2021). An integrative approach to estimating productivity in past societies using Seshat: Global History
  Databank. *The Holocene*, 31, 1055–1065. https://doi.org/10.1177/0959683621994644 — OSF の前刷の Fig. 1・2 と本文（Kirkby 1973
  の穂軸長と収量のフィット）。Kirkby, A. V. T. (1973). *The Use of Land and Water Resources in the Past and Present Valley of
  Oaxaca*. https://doi.org/10.3998/mpub.11396189 （DOI だけ、本文は読めず：Turchin の二次）
- Araus, J. L., et al. (2014). Agronomic conditions and crop evolution in ancient Near East agriculture. *Nature Communications*,
  5, 3953. https://doi.org/10.1038/ncomms4953 — Results・Discussion。
- Preece, C., et al. (2017). How did the domestication of Fertile Crescent grain crops increase their yields? *Functional
  Ecology*, 31, 387–397. https://doi.org/10.1111/1365-2435.12760 — 本文（PMC）。
- Styring, A. K., et al. (2017). Isotope evidence for agricultural extensification reveals how the world's first cities were fed.
  *Nature Plants*, 3, 17076. https://doi.org/10.1038/nplants.2017.76 — 本文。
- Zheng, Y., et al. (2009). Events of reclaiming marshes for rice fields between 7000BP and 4500BP. *Nature Precedings*.
  https://doi.org/10.1038/npre.2009.2853.1 — 本文（単位は要確認）。Qin, L., & Fuller, D. Q. (2019). Why rice farmers don't sail.
  In *Prehistoric Maritime Cultures and Seafaring in East Asia*. Springer. https://doi.org/10.1007/978-981-32-9256-7_9 —
  pp. 173–177、Table 9.2。
- Halstead, P. (2018). Forage and fodder, cattle and draught… *Quaternary International*, 496, 42–50（題は要確認）.
  https://doi.org/10.1016/j.quaint.2017.04.010 — §2・§3・§5（受理稿）。
- Shukurov, A., et al. (2015). A physical model of the Neolithic spread… *Human Biology*, 87, 235（題は要確認）.
  https://doi.org/10.13110/humanbiology.87.3.0235 — arXiv 1505.05121 の §8.1（労働の値は二次）。
- Bogaard, A. (2004b). The nature of early farming in Central and South-east Europe. *Documenta Praehistorica*, 31, 49–58.
  https://doi.org/10.4312/dp.31.4 — p. 50。Bogaard 2002 学位論文（Sheffield、DOI 無し）pp. 25–26・Table 1.3。
- Pingali, P., Bigot, Y., & Binswanger, H. P. (1987). *Agricultural Mechanization and the Evolution of Farming Systems in
  Sub-Saharan Africa*. Johns Hopkins / World Bank（DOI 無し）— Table 2-1 p. 27、Table 2-2 p. 30、Table 7-4 p. 107。
- Hoki, M. (1977). 東南アジア研究 15, 457–471. https://doi.org/10.20495/tak.15.3_457 — Table 2・3。
- Fonteyne, S., et al. (2023). *Frontiers in Agronomy*, 5, 1115490. https://doi.org/10.3389/fagro.2023.1115490 — Table 1（表の
  出典は二次）。Nakano, K. (2012). *South Pacific Studies*, 32(2), 71–103（DOI 無し）— Table 2 p. 94。Powell 1986・Phillip &
  Ogunbile 1993（ILCA の論集、DOI 無し）。
- Fischer, G., van Velthuizen, H., Shah, M., & Nachtergaele, F. (2002). *Global Agro-ecological Assessment for Agriculture in the
  21st Century*. IIASA RR-02-02（DOI 無し）— Table 5.1 p. 66、5.2、5.13、5.15、Summary p. 108。
- Zabel, F., Putzenlechner, B., & Mauser, W. (2014). Global agricultural land resources… *PLoS ONE*, 9, e107522.
  https://doi.org/10.1371/journal.pone.0107522 — Results・Table 3–6。
- Ramankutty, N., Foley, J. A., Norman, J., & McSweeney, K. (2002). The global distribution of cultivable lands. *Global Ecology
  and Biogeography*, 11, 377–392. https://doi.org/10.1046/j.1466-822x.2002.00294.x — 要旨。Galor, O., & Özak, Ö. (2015). SSRN.
  https://doi.org/10.2139/ssrn.2625180 — §4.2（二次）。Eitelberg, D. A., et al. (2015). *Global Change Biology*, 21, 1236.
  https://doi.org/10.1111/gcb.12733 — 要旨。
- Rappaport, R. A. (1968/1984). *Pigs for the Ancestors*. Yale UP（DOI 無し）— p. 33、Table 10、付録 10。Sahlins, M. (1972).
  *Stone Age Economics*, ch. 2. https://doi.org/10.4324/9781003058762-2 — 表 2.1・2.2（Carneiro、Conklin、Allan、Freeman、
  Brookfield & Brown の二次）。Geertz, C. (1963). *Agricultural Involution*. https://doi.org/10.1525/9780520341821 — pp. 12–13、
  26、33。
- Zimmermann, A., Wendt, K. P., Frank, T., & Hilpert, J. (2009). Landscape archaeology in Central Europe. *Proceedings of the
  Prehistoric Society*, 75, 1–53. https://doi.org/10.1017/S0079497X00000281 — p. 13、p. 42 注 4。Zimmermann, Hilpert & Wendt
  (2009). *Human Biology*, 81, 357. https://doi.org/10.3378/027.081.0313 — 要旨。

#### 維持・放棄・遷移と飢饉の頻度（p7-cap §4.6・§5、2026-12-19 に Crossref で照合）

- Roder, W., Phengchanh, S., Keoboualapha, B., & Maniphone, S. (1995). Chromolaena odorata in slash-and-burn rice systems of
  Northern Laos. *Agroforestry Systems*, 31, 79–92. https://doi.org/10.1007/bf00712056 — 序論・Table 2（本文）。
- Roder, W., Phengchanh, S., & Keobulapha, B. (1997). Weeds in slash-and-burn rice fields in northern Laos. *Weed Research*, 37,
  111–119. https://doi.org/10.1046/j.1365-3180.1996.d01-6.x — 要旨（除草 140–190 人日/ha）。
- Roder, W. (1997). Slash-and-burn rice systems in transition: challenges for agricultural
  development in the hills of northern Laos. *Mountain Research and Development*, 17(1). https://doi.org/10.2307/3673908 — 要旨。
- Seidenberg, C., Mertz, O., & Kias, M. B. (2003). Fallow, labour and livelihood in shifting cultivation: implications for
  deforestation in northern Lao PDR. *Geografisk Tidsskrift*, 103, 71–80. https://doi.org/10.1080/00167223.2003.10649493 — 要旨（食い違い）。
- Saito, K., Linquist, B., Johnson, D. E., et al. (2008). Planted legume fallows reduce weeds and increase soil N and P
  contents but not upland rice yields. *Agroforestry Systems*, 74, 63–72. https://doi.org/10.1007/s10457-008-9149-y — Table 3・4（本文）。
- Rozendaal, D. M. A., et al. (2019). Biodiversity recovery of Neotropical secondary forests. *Science Advances*, 5, eaau3114.
  https://doi.org/10.1126/sciadv.aau3114 — 要旨。
- Fridley, J. D., & Wright, J. P. (2018). Temperature accelerates the rate fields become forests. *PNAS*, 115, 4702–4706.
  https://doi.org/10.1073/pnas.1716665115 — 本文（序論は二次）。
- Debussche, M., Lepart, J., & Dervieux, A. (1999). Mediterranean landscape changes: evidence from old postcards. *Global Ecology and
  Biogeography*, 8, 3–15.
  https://doi.org/10.1046/j.1365-2699.1999.00316.x — 要旨。
- Bonet, A., & Pausas, J. G. (2004). Species richness and cover along a 60-year chronosequence in old-fields of southeastern
  Spain. *Plant Ecology*, 174, 257–270. https://doi.org/10.1023/b:vege.0000049106.96330.9c — 本文。
- Donfack, P., Floret, C., & Pontanier, R. (1995). Secondary succession in abandoned fields of dry tropical northern Cameroon.
  *Journal of Vegetation Science*, 6, 499–508. https://doi.org/10.2307/3236348 — 要旨。
- Cramer, V. A., Hobbs, R. J., & Standish, R. J. (2008). What's new about old fields? Land abandonment and ecosystem
  assembly. *Trends in Ecology & Evolution*, 23, 104–112.
  https://doi.org/10.1016/j.tree.2007.10.005 — 要旨。
- Puleston, C. O., & Tuljapurkar, S. (2008). Population and prehistory II: Space-limited human populations in constant
  environments. *Theoretical Population Biology*, 74, 147–160. https://doi.org/10.1016/j.tpb.2008.05.007 — 本文。Lemmen, C., Gronenborn, D., & Wirtz, K. W. (2011). A simulation of the Neolithic
  transition in Western Eurasia. *Journal of Archaeological Science*, 38, 3459–3470. https://doi.org/10.1016/j.jas.2011.08.008 — §2.1–2.2。Dvořák, K. A. (1992). Resource management
  by West African farmers and the economics of shifting cultivation. *American Journal of Agricultural Economics*, 74, 809–815.
  https://doi.org/10.2307/1242600 — 冒頭だけ。
- WOCAT 1411（シリアの石積みの段々畑、DOI 無し）— 本文、1 例。Conklin, H. C. (1957). Shifting cultivation. *Unasylva*, 11(4)
  （DOI 無し）— 本文。
- Sacks, W. J., Deryng, D., Foley, J. A., & Ramankutty, N. (2010). Crop planting dates: an analysis of global patterns.
  *Global Ecology and Biogeography*, 19, 607–620. https://doi.org/10.1111/j.1466-8238.2010.00551.x — 要旨（作物暦、季節の労働）。
- Portmann, F. T., Siebert, S., & Döll, P. (2010). MIRCA2000—Global monthly irrigated and rainfed crop areas around the year 2000.
  *Global Biogeochemical Cycles*, 24. https://doi.org/10.1029/2008GB003435 — 要旨。
- FAO (2019). *Soil erosion: the greatest challenge for sustainable soil management* (D. Pennock). FAO, Rome. ISBN
  978-92-5-131426-5（DOI 無し）— 本文 p. 11 §1.4.1、p. 16 Table 4（Stocking 2003 の二次）、p. 65 §6.4。Stocking, M. A. (2003).
  Tropical soils and food security: the next 50 years. *Science*, 302, 1356–1359. https://doi.org/10.1126/science.1088579 — DOI だけ。
- Montgomery, D. R. (2007). Soil erosion and agricultural sustainability. *PNAS*, 104, 13268–13272.
  https://doi.org/10.1073/pnas.0611508104 — 本文 Table 1、Fig. 3。
- Wischmeier, W. H., & Smith, D. D. (1978). *Predicting Rainfall Erosion Losses*. USDA Agriculture Handbook 537（DOI 無し）— 本文
  pp. 12–14、式 5。
- FAO & IIASA (2012). *GAEZ v3.0 Model Documentation*（DOI 無し）— 本文 §6.5、Table 6-11 p. 79。
- Pimentel, D., et al. (1995). *Science*, 267, 1117–1123. https://doi.org/10.1126/science.267.5201.1117 — 要旨。Pimentel, D., &
  Burgess, M. (2013). Soil erosion threatens food production. *Agriculture*, 3, 443–463. https://doi.org/10.3390/agriculture3030443 —
  本文 pp. 446、448（食い違い）。
- den Biggelaar, C., Lal, R., Wiebe, K., & Breneman, V. (2003). *Advances in Agronomy*, 81, 1–48.
  https://doi.org/10.1016/S0065-2113(03)81001-5 ；同 Part II https://doi.org/10.1016/S0065-2113(03)81002-7 — 要旨。
- Bakker, M. M., Govers, G., Kosmas, C., et al. (2005). Soil erosion as a driver of land-use change. *Agriculture, Ecosystems &
  Environment*, 105, 467–481. https://doi.org/10.1016/j.agee.2004.07.009 — 要旨。
- Valentin, C., et al. (2008). Runoff and sediment losses from 27 upland catchments in Southeast Asia. *Agriculture, Ecosystems &
  Environment*, 128, 225–238. https://doi.org/10.1016/j.agee.2008.06.004 — 要旨。Ribolzi, O., et al. (2017). *Scientific Reports*, 7,
  3987. https://doi.org/10.1038/s41598-017-04385-2 — 本文 Results・Fig. 2e。
- Hudson, N. W. (1987). *Soil and Water Conservation in Semi-arid Areas*. FAO Soils Bulletin 64（DOI 無し）— 本文 §4.3.2、§4.3.4。
- Mallory, W. H. (1926). *China: Land of Famine*. American Geographical Society（DOI 無し）— p. 1。
- Alfani, G., & Ó Gráda, C. (Eds.) (2017). *Famine in European History*. Cambridge UP. https://doi.org/10.1017/9781316841235 —
  第 1 章・Table 1.1、p. 8。
- Ó Gráda, C. (2007). Making famine history. *Journal of Economic Literature*, 45, 5–38. https://doi.org/10.1257/jel.45.1.5 —
  Table 1（本文）。Campbell, B. M. S., & Ó Gráda, C. (2011). Harvest shortfalls, grain prices, and famines in preindustrial England.
  *Journal of Economic History*, 71, 859–886.
  https://doi.org/10.1017/S0022050711002178 — 要旨。
- Chen, Su, Chen, Yang, et al. (2024). The spatio-temporal evolution of the Chongzhen drought (1627–1644) in China…
  *Climate of the Past*, 20, 2287–2307. https://doi.org/10.5194/cp-20-2287-2024 — §2.3、要旨。Yan, Tian, Wan, He, et al. (2021).
  Climate change affected the spatio-temporal occurrence of disasters in China… *Royal Society Open Science*, 8.
  https://doi.org/10.1098/rsos.200731 — 本文（明代より前のデータの少なさ）。
- Berbesque, J. C., Marlowe, F. W., Shaw, P., & Thompson, P. (2014). Hunter–gatherers have less famine than agriculturalists.
  *Biology Letters*, 10, 20130853. https://doi.org/10.1098/rsbl.2013.0853 — 本文。Benyshek, D. C., & Watson, J. T. (2006).
  Exploring the thrifty genotype's food-shortage assumptions. *American Journal of Physical
  Anthropology*, 131, 120–126. https://doi.org/10.1002/ajpa.20334 — 要旨。Ember, C. R., & Ember, M. (1992)
  の SCCS の変数（D-PLACE で数えた、二次）。Slicher van Bath（1977、Alfani & Ó Gráda の引用、二次）。
- Shennan, S., et al. (2013). Regional population collapse followed initial agriculture booms in mid-Holocene Europe. *Nature
  Communications*, 4, 2486. https://doi.org/10.1038/ncomms3486 — Table 1。Downey, S. S., Haas, W. R., & Shennan, S. J. (2016).
  European Neolithic societies showed early warning signals of population collapse. *PNAS*, 113, 9751–9756.
  https://doi.org/10.1073/pnas.1602504113 — 本文・Table S2。

### P7 の環境収容力：集落からの距離と維持の費用（`docs/p7-cap.md` §2n・§5.6、2026-12-19 に Crossref で照合して足したもの）

読み方は §2n.1 の表（本文・要旨・二次・読めず）。

- Zimmermann, A., Wendt, K. P., Frank, T., & Hilpert, J. (2009). Landscape archaeology in Central Europe. *Proceedings of the
  Prehistoric Society*, 75, 1–53. https://doi.org/10.1017/S0079497X00000281 — 本文 p. 4（Vita-Finzi & Higgs の農 5 km・1 時間、
  狩猟採集 10 km・2 時間の二次、中欧の 750 m）、p. 7・13（LBK の集落群に 7.25 世帯、1 家 8.5 人）。
- Vita-Finzi, C., & Higgs, E. S. (1970). Prehistoric economy in the Mount Carmel area of Palestine: site catchment analysis.
  *Proceedings of the Prehistoric Society*, 36, 1–37. https://doi.org/10.1017/S0079497X00013074 — 要旨だけ（数は Zimmermann et al.
  2009 の二次）。
- Shukurov, A., et al. (2015). Productivity of premodern agriculture in the Cucuteni–Trypillia area. *Human Biology*, 87(3),
  235–282. https://doi.org/10.13110/humanbiology.87.3.0235 — arXiv:1505.05121 の版の p. 20（Chisholm 1979 p. 72 と Jarman et al.
  1982 p. 30 の二次：畑は 5 km 以内、多くは 1–2 km）、p. 30。
- Bogaard, A. (2004). The nature of early farming in Central and South-east Europe. *Documenta Praehistorica*, 31, 49–58.
  https://doi.org/10.4312/dp.31.4 — 本文 p. 50–54（世帯あたり 1–2 ha の小さな集約の畑、肥料 30–100 t/ha、強度は家から離れると
  落ちる：数なし）。Bogaard, A. (2002). 博士論文（Sheffield）p. 39–40・198（Assiros で厩肥を運ぶのは村から約 500 m、Halstead の
  野外の記録の二次）。
- Pingali, P. L., & Binswanger, H. P. (1983). *Population density, farming intensity, patterns of labor use and mechanization.*
  World Bank Discussion Paper ARU 1（DOI なし）— 本文 Table II p. 5（鍬の農の労働：森の休閑 770 時間/ha → 毎年の耕作 3,300 時間/ha、
  距離の関数ではない）。
- Stone, G. D. (1991). Settlement ethnoarchaeology: changing patterns among the Kofyar of Nigeria. *Expedition*, 33(1)（DOI なし）
  — 本文（共同の労働の多くは歩いて 15 分以内）。
- Birch-Chapman, S., Jenkins, E., Coward, F., & Maltby, M. (2017). Estimating population size, density and dynamics of
  Pre-Pottery Neolithic villages in the central and southern Levant: an analysis of Beidha, southern Jordan. *Levant*, 49, 1–23.
  https://doi.org/10.1080/00758914.2017.1287813 — 本文 p. 1（PPN の村 500〜4,000 人、信頼できないとされる）、p. 19（Beidha 約 50–235 人）。
- 読めなかったもの（値に使わない）：Chisholm (1962/1968) *Rural Settlement and Land Use*（Routledge 2017 版
  https://doi.org/10.4324/9781315128832）、Stone (1996) *Settlement Ecology*、Stone (1991) *Current Anthropology*
  https://doi.org/10.1086/203967、Netting (1993) *Smallholders, Householders* https://doi.org/10.1515/9781503622067、Bogaard
  (2005) *World Archaeology* https://doi.org/10.1080/00438240500094572、Kuijt (2000) https://doi.org/10.1006/jaar.1999.0352。

### P7 の生存曲線（2026-12-19 に Crossref で照合して足したもの）

値をどこで読んだか（本文・要旨・二次）は `docs/p7-surv.md` §3。DOI の無いものはそう書く。既存の項目の Lee 1987（上の節で
**要確認**）は同定が正しい（Crossref で題・巻・頁が一致）が、本文は読めず（要旨だけ）、前近代イングランドの弾力性の数は
Lee & Anderson 2002 の本文で読んだ。Wrigley & Schofield 1981 は本を読めず、Wrigley 1985 の要約で読んだ。

- Gurven, M., & Kaplan, H. (2007). Longevity among hunter-gatherers: a cross-cultural examination. *Population and
  Development Review*, 33(2), 321–365. https://doi.org/10.1111/j.1728-4457.2007.00171.x — 本文（著者の PDF）：式 1（p. 325）、
  Table 2（p. 327）、pp. 326・330–331・334・347、Table 5（pp. 340–341）。
- Siler, W. (1979). A competing-risk model for animal mortality. *Ecology*, 60(4), 750–757. https://doi.org/10.2307/1936612
  — 要旨だけ（式は Gurven & Kaplan 2007 で読んだ）。
- Coale, A. J., & Demeny, P. (1983). "West" model life tables and stable populations. In *Regional Model Life Tables and
  Stable Populations* (2nd ed., with B. Vaughan, pp. 41–154). Academic Press. https://doi.org/10.1016/b978-0-12-177080-8.50009-3
  — 本は読めず、United Nations (1983) *Manual X: Indirect Techniques for Demographic Estimation*（Sales No. E.83.XIII.2）の
  Table 236（p. 269）で読んだ（二次）。
- Volk, A. A., & Atkinson, J. A. (2013). Infant and child death in the human environment of evolutionary adaptation.
  *Evolution and Human Behavior*, 34(3), 182–192. https://doi.org/10.1016/j.evolhumbehav.2012.11.007 — 本文 pp. 182–184、Table 1・3。
- Gage, T. B. (1988). Mathematical hazard models of mortality: an alternative to model life tables. *American Journal of
  Physical Anthropology*, 76(4), 429–441. https://doi.org/10.1002/ajpa.1330760403 — 要旨だけ。
- Gage, T. B., & Dyke, B. (1986). Parameterizing abridged mortality tables: the Siler three-component hazard model.
  *Human Biology*, 58(2). （DOI なし）— 要旨だけ。
- Bocquet-Appel, J.-P. (2002). Paleoanthropological traces of a Neolithic demographic transition. *Current Anthropology*,
  43(4), 637–650. https://doi.org/10.1086/342429 — 本文は読めず、Bocquet-Appel & Dubouloz 2004 の再述で読んだ（二次）。
- Bocquet-Appel, J.-P., & Dubouloz, J. (2004). Expected palaeoanthropological and archaeological signal from a Neolithic
  demographic transition on a worldwide scale. *Documenta Praehistorica*, 31, 25–33. https://doi.org/10.4312/dp.31.2
  — 本文：要旨、pp. 28–30、Fig. 4。
- Bocquet-Appel, J.-P. (2008). Explaining the Neolithic demographic transition. In J.-P. Bocquet-Appel & O. Bar-Yosef
  (eds.), *The Neolithic Demographic Transition and its Consequences* (pp. 35–55). Springer.
  https://doi.org/10.1007/978-1-4020-8539-0_3 — 本文：p. 37、Table 1（p. 39）、Table 5（p. 48）、pp. 48–49・51。
- Bocquet-Appel, J.-P. (2011). When the world's population took off: the springboard of the Neolithic demographic
  transition. *Science*, 333(6042), 560–561. https://doi.org/10.1126/science.1208880 — 要旨だけ。
- Bentley, G. R., Jasienska, G., & Goldberg, T. (1993). Is the fertility of agriculturalists higher than that of
  nonagriculturalists? *Current Anthropology*, 34(5), 778–785. https://doi.org/10.1086/204223 — 本文（スキャン）：Table 1・2、pp. 779–780。
- Sellen, D. W., & Mace, R. (1997). Fertility and mode of subsistence: a phylogenetic analysis. *Current Anthropology*,
  38(5), 878–889. https://doi.org/10.1086/204677 — HRAF の仮説の記録で読んだ（二次）。
- Page, A. E., Viguier, S., Dyble, M., Smith, D., Chaudhary, N., Salali, G. D., et al. (2016). Reproductive trade-offs in
  extant hunter-gatherers suggest adaptive mechanism for the Neolithic expansion. *PNAS*, 113(17), 4694–4699.
  https://doi.org/10.1073/pnas.1524031113 — 本文（PMC）：Results。
- Kaplan, H., Hill, K., Lancaster, J., & Hurtado, A. M. (2000). A theory of human life history evolution: diet,
  intelligence, and longevity. *Evolutionary Anthropology*, 9(4), 156–185.
  https://doi.org/10.1002/1520-6505(2000)9:4<156::AID-EVAN5>3.0.CO;2-7 — 本文：Table 1（p. 158）。
- Marlowe, F. W. (2005). Hunter-gatherers and human evolution. *Evolutionary Anthropology*, 14(2), 54–67.
  https://doi.org/10.1002/evan.20046 — 読めず。値は Smith, E. A., Hill, K., Marlowe, F. W., et al. (2010). Wealth
  transmission and inequality among hunter-gatherers. *Current Anthropology*, 51(1), 19–34. https://doi.org/10.1086/648530
  の Table 1（PMC）で読んだ（二次）。
- Zahid, H. J., Robinson, E., & Kelly, R. L. (2016). Agriculture, population growth, and statistical analysis of the
  radiocarbon record. *PNAS*, 113(4), 931–935. https://doi.org/10.1073/pnas.1517650112 — 本文（PMC）：要旨、Results、
  Discussion、Materials & Methods（訂正 10.1073/pnas.1605181113 は書誌だけ見た）。
- Gignoux, C. R., Henn, B. M., & Mountain, J. L. (2011). Rapid, global demographic expansions after the origins of
  agriculture. *PNAS*, 108(15), 6044–6049. https://doi.org/10.1073/pnas.0914274108 — 本文（PMC）：Table 1。
- Downey, S. S., Bocaege, E., Kerig, T., Edinborough, K., & Shennan, S. (2014). The Neolithic demographic transition in
  Europe: correlation with juvenility index supports interpretation of the summed calibrated radiocarbon date probability
  distribution (SCDPD) as a valid demographic proxy. *PLoS ONE*, 9(8), e105730. https://doi.org/10.1371/journal.pone.0105730
  — 本文（PMC）：Results。
- Shennan, S., Downey, S. S., Timpson, A., Edinborough, K., Colledge, S., Kerig, T., Manning, K., & Thomas, M. G. (2013).
  Regional population collapse followed initial agriculture booms in mid-Holocene Europe. *Nature Communications*, 4, 2486.
  https://doi.org/10.1038/ncomms3486 — 本文（PMC）：Table 1、Discussion。
- Galloway, P. R. (1988). Basic patterns in annual variations in fertility, nuptiality, mortality, and prices in
  pre-industrial Europe. *Population Studies*, 42(2), 275–303. https://doi.org/10.1080/0032472031000143366 — 著者のスキャン
  （OCR）：pp. 283–293、Table 2、p. 298。
- Lee, R. D. (1993). Accidental and systematic change in population history: homeostasis in a stochastic setting.
  *Explorations in Economic History*, 30(1), 1–30. https://doi.org/10.1006/exeh.1993.1001 — 読めず（Lee & Anderson 2002 の引用で二次）。
- Lee, R. D., & Anderson, M. (2002). Malthus in state space: macro economic-demographic relations in English history,
  1540 to 1870. *Journal of Population Economics*, 15(2), 195–220. https://doi.org/10.1007/s001480100091 — 著者の
  プレプリントの本文：Table II、§9。
- Lee, R. D. (1981). Short-term variation: vital rates, prices and weather. In E. A. Wrigley & R. S. Schofield, *The
  Population History of England 1541–1871* (ch. 9, pp. 356–401). Edward Arnold. （DOI なし）— 読めず（Galloway 1988 の注 37、
  Lee & Anderson 2002 の Table II で二次）。
- Wrigley, E. A. (1985). Population growth: England, 1680–1820. *ReFRESH* (Economic History Society), 1. （DOI なし、
  https://files.ehs.org.uk/wp-content/uploads/2020/07/29061004/Wrigley1a.pdf ）— 本文。Wrigley & Schofield 1981 の二次。
- Charbonneau, H., Desjardins, B., Légaré, J., & Denis, H. (1997). La population française de la vallée du Saint-Laurent
  avant 1760. In *Atlas historique du Québec: Population et territoire*. Presses de l'Université Laval. （DOI なし）— 本文 p. 32。
- Laing, L. M. (1980). Declining fertility in a religious isolate: the Hutterite population of Alberta, Canada, 1951–1971.
  *Human Biology*, 52(2). （DOI なし）— 要旨だけ。

- Ó Gráda, C. (2007). Making famine history. *Journal of Economic Literature*, 45(1), 5–38. https://doi.org/10.1257/jel.45.1.5
  — 本文（UCD のリポジトリ）：p. 8、p. 19、Table 3（p. 20）、Table 4・注 21（p. 21）、pp. 22–23。
- Mokyr, J., & Ó Gráda, C. (2002). What do people die of during famines: the Great Irish Famine in comparative perspective.
  *European Review of Economic History*, 6(3), 339–363. https://doi.org/10.1017/S1361491602000163 — 本文（数字は頁の画像）：
  p. 339・351・359、Table 5（p. 352）・6（p. 353）・7（p. 358）。
- Watkins, S. C., & Menken, J. (1985). Famines in historical perspective. *Population and Development Review*, 11(4), 647–675.
  https://doi.org/10.2307/1973458 — 読めず。Chamberlain 2006 pp. 73–74 と Our World in Data「Famines」の引用で（二次）。
- Chamberlain, A. T. (2006). *Demography in Archaeology*. Cambridge University Press. https://doi.org/10.1017/CBO9780511607165
  — 本文 pp. 71–74（Watkins & Menken 1985、Maharatna 1996 の要約）。

### P7 の組み合わせの窓：焼畑の密度・収量・初期のトウモロコシ（`docs/p7-win.md` §8、2026-12-19 に Crossref で照合して足したもの）

読んだ所は `docs/p7-win.md` §8.2・§8.5。値はどれもモデルに入れていない（比べるためだけ）。

- Pingali, P., Bigot, Y., & Binswanger, H. P. (1987). *Agricultural Mechanization and the Evolution of Farming Systems in
  Sub-Saharan Africa*. Johns Hopkins University Press for the World Bank. （DOI なし。世界銀行の文書 487111468202161680）
  — 本文：Table 2-1（p. 27）。森の休閑 0–4、藪の休閑 4–64、短い休閑 16–64、毎年の耕作 64–256 人/km²。≥ 256 の行（多毛作）は
  読めていない。
- Boserup, E. (1981). *Population and Technology*. Blackwell. （DOI なし）— 読めず。密度の区分は Nakano 1985 の再述で（二次）。
  なお『農業成長の諸条件』（1965）の再版の DOI は 10.4324/9781315070360（Crossref で一致）。10.4324/9781315016375 は別の本。
- Ruthenberg, H. (1980). *Farming Systems in the Tropics* (3rd ed.). Clarendon Press. （DOI なし）— 読めず。p. 62 の
  「移動耕作は ≤ 56 人/km²」を FAO (1985) *Unasylva* 150 の引用で読んだ（二次）。同じ所に Lassailly-Jacob の 83–123（二次）。
- Johnston, K. J. (2003). The intensification of pre-industrial cereal agriculture in the tropics: Boserup, cultivation
  lengthening, and the Classic Maya. *Journal of Anthropological Archaeology*, 22(2), 126–161.
  https://doi.org/10.1016/s0278-4165(03)00013-8 — 本文：Sanders の藪の休閑 約 50–100、草の休閑 約 75–154 人/km²、Turner の
  25–75（二次）；マヤ後古典期の農村 約 180（集約を含む）；Table 3（p. 144）の Steggerda のチチェン・イツァのトウモロコシの
  1–4 年目 約 794・683・402・168 kg/ha（4 年目は 1 年目の約 20 %、一つの場所、二次）。
- Lambert, J. D. H., & Arnason, J. T. (1986). Nutrient dynamics in milpa agriculture and the role of weeds in initial
  stages of secondary succession in Belize, C.A. *Plant and Soil*, 93(3), 303–322. https://doi.org/10.1007/bf02374282
  — 読めず。3 年目の収量 約 25 % を Johnston 2003 の引用で（二次）。
- Piperno, D. R., & Flannery, K. V. (2001). The earliest archaeological maize (*Zea mays* L.) from highland Mexico: new
  accelerator dates and their implications. *PNAS*, 98(4), 2101–2103. https://doi.org/10.1073/pnas.98.4.2101
  — 本文：ギラ・ナキッツの穂軸 約 6,250 cal BP、長さ 約 2.5 cm。
- Benz, B. F. (2001). Archaeological evidence of teosinte domestication from Guilá Naquitz, Oaxaca. *PNAS*, 98(4),
  2104–2106. https://doi.org/10.1073/pnas.98.4.2104 — 本文：穂軸は 2–4 列。
- Kennett, D. J., Prufer, K. M., Culleton, B. J., et al. (2020). Early isotopic evidence for maize as a staple grain in
  the Americas. *Science Advances*, 6(23), eaba3245. https://doi.org/10.1126/sciadv.aba3245 — 本文：4,700 cal BP より前は
  食べ物にトウモロコシが見えない；4,000 cal BP より後に主食；多列の穂軸 約 4,300 cal BP。初期の kg/ha は無い。

### P7 の休閑と焼畑（`docs/p7-burn.md` §3、2026-12-19 に Crossref で照合して足したもの）

読んだ所は `docs/p7-burn.md` §3。DOI の無いものはそう書く。

- Bourke, R. M., & Harwood, T. (eds.) (2009). *Food and Agriculture in Papua New Guinea*. ANU E Press.
  https://doi.org/10.22459/FAPNG.08.2009 — 本文 §3.8「Fallowing」pp. 234–237（Bourke & Allen の章）。
- Cuanalo de la Cerda, H. E., & Uicab-Covoh, R. A. (2005). Investigación participativa en la milpa sin quema. *Terra
  Latinoamericana*, 23(4), 587–597. （DOI は照合していない、Redalyc）— 本文 pp. 587–588。
- Cuanalo de la Cerda, H. E., & Uicab-Covoh, R. A. (2006). Resultados de la investigación participativa en la Milpa Sin Quema.
  *Terra Latinoamericana*, 24(3), 401–408. （DOI は照合していない、Redalyc）— 本文 p. 401。
- Poorter, L., Bongers, F., Aide, T. M., et al. (2016). Biomass resilience of Neotropical secondary forests. *Nature*, 530,
  211–214. https://doi.org/10.1038/nature16512 — 要旨と Fig. 3・Extended Data Fig. 1 の凡例だけ（二次）。
- Chazdon, R. L., Broadbent, E. N., Rozendaal, D. M. A., et al. (2016). Carbon sequestration potential of second-growth forest
  regeneration in the Latin American tropics. *Science Advances*, 2(5), e1501639. https://doi.org/10.1126/sciadv.1501639
  — 本文 Methods 式 1–5（PMC）。
- Requena Suarez, D., Rozendaal, D. M. A., De Sy, V., et al. (2019). Estimating aboveground net biomass change for tropical
  and subtropical forests: refinement of IPCC default rates using forest plot data. *Global Change Biology*, 25(11), 3609–3624. https://doi.org/10.1111/gcb.14767 — Table 1、Methods。
- Borah, J. R., Evans, K. L., & Edwards, D. P. (2018). Quantifying carbon stocks in shifting cultivation landscapes under
  divergent management scenarios relevant to REDD+. *Ecological Applications*, 28(6), 1581–1593 (Crossref の年 2018).
  https://doi.org/10.1002/eap.1764 — 本文 Results・Methods（畑 / 古い森の比はこちらの係数の読み）。
- Mukul, S. A., Herbohn, J., & Firn, J. (2016). Tropical secondary forests regenerating after shifting cultivation in the
  Philippines uplands are important carbon sinks. *Scientific Reports*, 6, 22483. https://doi.org/10.1038/srep22483
  — 本文 Results「Recovery of biomass carbon」。
- Thong, P., Sahoo, U. K., Thangjam, U., & Pebam, R. (2020). Pattern of forest recovery and carbon stock following shifting
  cultivation in Manipur, North-East India. *PLoS ONE*, 15(10), e0239906. https://doi.org/10.1371/journal.pone.0239906 — 要旨と
  Results（Table 8 のあたり。5 年と 20 年の数が内側で食い違う）。
- Ladha, J. K., Peoples, M. B., Reddy, P. M., et al. (2022). Biological nitrogen fixation and prospects for ecological
  intensification in cereal-based cropping systems. *Field Crops Research*, 283, 108541.
  https://doi.org/10.1016/j.fcr.2022.108541 — 本文（PMC）Table 8 の前、Table 8・10・11。
- Roger, P. A., & Ladha, J. K. (1992). Biological N2 fixation in wetland rice fields: estimation and contribution to
  nitrogen balance. *Plant and Soil*, 141, 41–55. https://doi.org/10.1007/BF00011309 — 要旨だけ（二次）。
- Norgrove, L., & Hauser, S. (2015; Crossref は 2014 年 12 月のオンライン). Estimating the consequences of fire exclusion for food crop production, soil fertility,
  and fallow recovery in shifting cultivation landscapes in the humid tropics. *Environmental Management*, 55(3), 536–549.
  https://doi.org/10.1007/s00267-014-0431-7 — 序論（Hölscher et al. の引用で、二次）。
- FAO (1985). Changes in shifting cultivation in Africa. *Unasylva*, 150. （DOI なし）— 本文。
- 読めなかったもの（照合だけ）：Boserup 1965（再版 10.4324/9781315070360）、Ruthenberg 1980、Nye & Greenland 1960（DOI なし）、
  Juo & Manu 1996（10.1016/0167-8809(95)00656-7）、Kleinman et al. 1995（10.1016/0167-8809(94)00531-i）、Read & Lawrence 2003
  （10.1890/1051-0761(2003)013[0085:ROBFSC]2.0.CO;2）、Lawrence 2005（10.1890/03-0564）、Bray 1984（DOI なし）。

### P7 の次の段の文献の一覧（`docs/p7-burn.md` §9.5、2026-12-20 に Crossref で照合して足したもの）

一覧だけ。値はまだ取っていない（読む所は次の段で確かめる）。Araus 2014・Preece 2017・Styring 2017・Turchin 2021 は p7-win の節、
Roder et al. 1995 *Agrofor. Syst.*・1997 *Weed Res.* は p7-cap の節にある。

- 収量の時の傾き `y_i(t)`（p7-yield）：
  - Fuller, D. Q. (2020). Transitions in productivity: rice intensification from domestication to urbanisation. *Archaeology
    International*, 23. https://doi.org/10.14324/111.444.ai.2020.08
  - Fuller, D. Q., & Qin, L. (2010). Declining oaks, increasing artistry, and cultivating rice: the environmental and social
    context of the emergence of farming in the Lower Yangtze Region. *Environmental Archaeology*, 15, 139–159.
    https://doi.org/10.1179/146141010x12640787648531
  - Fuller, D. Q., Harvey, E., & Qin, L. (2007). Presumed domestication? Evidence for wild rice cultivation and domestication in
    the fifth millennium BC of the Lower Yangtze region. *Antiquity*, 81, 316–331. https://doi.org/10.1017/s0003598x0009520x
  - Stevens, C. J., & Fuller, D. Q. (2018). Sorghum and pearl millet. In *The Encyclopedia of Archaeological Sciences*, 1–4.
    Wiley. https://doi.org/10.1002/9781119188230.saseas0542
- 環境に依る `δ`（雑草の圧）：
  - de Rouw, A. (1995). The fallow period as a weed-break in shifting cultivation (tropical wet forests). *Agriculture,
    Ecosystems & Environment*, 54, 31–43. https://doi.org/10.1016/0167-8809(95)00590-o
  - Roder, W., Phengchanh, S., & Keoboulapha, B. (1995). Relationships between soil, fallow period, weeds and rice yield in
    slash-and-burn systems of Laos. *Plant and Soil*, 176, 27–36. https://doi.org/10.1007/bf00017672
  - Lawrence, D., D'Odorico, P., Diekmann, L., DeLonge, M., et al. (2007). Ecological feedbacks following deforestation create the
    potential for a catastrophic ecosystem shift in tropical dry forest. *PNAS*, 104, 20696–20701.
    https://doi.org/10.1073/pnas.0705005104

### P7 yield：収量の立ち上がり `y_i(t)`（`docs/p7-yield.md` §2、2026-12-21 に Crossref で照合して読んだもの）

上の節にある文献（Araus 2014、Preece 2017、Styring 2017、Fuller 2020、Zheng 2009、Qin & Fuller 2019、Turchin 2021、Fuller 2007、
Fuller et al. 2009・2014・2021、Kennett 2017・2020、Benz 2001、Winchell 2017）から、この段で値を取った。読んだ所は
`docs/p7-yield.md` §2.1。新しく足したもの：

- Stevens, C. J., Zhuang, Y., & Fuller, D. Q. (2024). Millets, dogs, pigs and permanent settlement: productivity transitions in
  Neolithic northern China. *Evolutionary Human Sciences*, 6, e44. https://doi.org/10.1017/ehs.2024.31 — pp. 4・8・13、Table 1
  （UCL の PDF）。
- Denham, T., Barton, H., Castillo, C., Crowther, A., Dotte-Sarout, E., Florin, S. A., et al. (2020). The domestication syndrome
  in vegetatively propagated field crops. *Annals of Botany*, 125, 581–597. https://doi.org/10.1093/aob/mcz212 —
  「Yield of the edible portion」（UCL の受理稿）。
- Gros-Balthazard, M., Newton, C., Ivorra, S., Pierre, M.-H., Pintaud, J.-C., & Terral, J.-F. (2016). The domestication syndrome
  in *Phoenix dactylifera* seeds: toward the identification of wild date palm populations. *PLOS ONE*, 11, e0152394.
  https://doi.org/10.1371/journal.pone.0152394 — 考察（時の収量は無い）。
- 読めなかったもの（数は使わない）：Fuller & Qin 2010、Fuller, Harvey & Qin 2007、Stevens & Fuller 2018、Kirkby 1973（Turchin を
  通してだけ）、Tengberg 2012、Bray 1984・1986。

### P7 width：roots の成熟の収量と湿った熱帯の焼畑の密度（`docs/p7-width.md` §4、2026-12-22 に Crossref で照合して読んだもの）

上の節にある文献（Rappaport 1968/1984、Carneiro 1961・1983、Sahlins 1972、Geertz 1963、FAO SB24、Pingali et al. 1987、Bogaard
2004b）も使った。読んだ所は `docs/p7-width.md` §4.2・§4.4。下請けの調査が本文を読み、DOI は全て Crossref で題・第一著者・年を
照合した。新しく足したもの：

- **収量**：Hunt, R. C. (2000). Labor productivity and agricultural development: Boserup revisited. *Human Ecology*, 28,
  251–277. https://doi.org/10.1023/A:1007072120891 — pp. 255–256（Carneiro 1961 の数の二次）。Posey, D. A., Frechione, J.,
  et al. (1984). Ethnoecology as applied anthropology in Amazonian development. *Human Organization*, 43, 95–107.
  https://doi.org/10.17730/humo.43.2.908kp82611x0w860 — pp. 102–103（Frechione 1981・Smole 1976 の二次）。Fraser, J. A.,
  Alves-Pereira, A., Junqueira, A. B., Peroni, N., & Clement, C. R. (2012). Convergent adaptations: bitter manioc cultivation
  systems in fertile anthropogenic dark earths and floodplain soils in Central Amazonia. *PLOS ONE*, 7, e43636.
  https://doi.org/10.1371/journal.pone.0043636 — Table 1・Methods。Abrell, T., Naudin, K., Bianchi, F. J. J. A., Aragão, D. V.,
  Tittonell, P., & Corbeels, M. (2024). Shifting cultivation in decline. *Agriculture, Ecosystems & Environment*, 360, 108793.
  https://doi.org/10.1016/j.agee.2023.108793 — §2.6・§3.7。Bourke, R. M., & Harwood, T. (eds.) (2009). *Food and Agriculture in
  Papua New Guinea*. ANU E Press. https://doi.org/10.22459/FAPNG.08.2009 — §2.4（Tables 2.4.1–2.4.3）、Tables 1.10.2・1.11.1、
  p. 43。Frossard, E., et al. (2017). The challenge of improving soil fertility in yam cropping systems of West Africa.
  *Frontiers in Plant Science*, 8, 1953. https://doi.org/10.3389/fpls.2017.01953 — 本文（PMC）。Fresco, L. O. (1986).
  *Cassava in Shifting Cultivation*. 学位論文、Wageningen / Royal Tropical Institute（DOI 無し）— Table 9.1 pp. 181–182、
  pp. 185–186。Carneiro, R. L.「Kuikuru」. *Encyclopedia of World Cultures*（encyclopedia.com、DOI 無し、巻・年は見えない）。
  FAO (1990). *Roots, Tubers, Plantains and Bananas in Human Nutrition*. Food and Nutrition Series 24（DOI 無し）— Tables 4.1・
  4.4。USDA ARS (2016). *National Nutrient Database for Standard Reference*, Release 28（DOI 無し）— ABBREV。Tondeur, G. (1955).
  Shifting cultivation in the Belgian Congo. *Unasylva*, 9(2)（DOI 無し）。
- **密度**：Denevan, W. M. (1976). The aboriginal population of Amazonia. In *The Native Population of the Americas in 1492*
  (pp. 205–234). University of Wisconsin Press（DOI 無し）；スペイン語訳 (1980). La población aborigen de la Amazonía en 1492.
  *Amazonía Peruana*, 3(5), 3–41. https://doi.org/10.52980/revistaamazonaperuana.vi5.228 — Tables 7.1–7.3、pp. 12–25。
  Denevan, W. M. (1992). The pristine myth. *Annals of the AAG*, 82, 369–385. https://doi.org/10.1111/j.1467-8306.1992.tb01965.x
  — p. 370。Denevan, W. M. (2003). The native population of Amazonia in 1492 reconsidered. *Revista de Indias*, 63, 175–188.
  https://doi.org/10.3989/revindias.2003.i227.557 — pp. 181–182、注 64・74。Denevan, W. M. (2014). Estimating Amazonian Indian
  numbers in 1492. *Journal of Latin American Geography*, 13, 207–221. https://doi.org/10.1353/lag.2014.0036 （要旨だけ）。
  Clement, C. R., Denevan, W. M., Heckenberger, M. J., et al. (2015). The domestication of Amazonia before European conquest.
  *Proc. R. Soc. B*, 282, 20150813. https://doi.org/10.1098/rspb.2015.0813 — §4。Koch, A., Brierley, C., Maslin, M. M., &
  Lewis, S. L. (2019). Earth system impacts of the European arrival and Great Dying in the Americas after 1492. *Quaternary
  Science Reviews*, 207, 13–36. https://doi.org/10.1016/j.quascirev.2018.12.004 — p. 19、Table 2。McKey, D., Rostain, S.,
  Iriarte, J., Glaser, B., et al. (2010). Pre-Columbian agricultural landscapes… *PNAS*, 107, 7823–7828.
  https://doi.org/10.1073/pnas.0908925107 — 本文（PMC）。Meggers, B. J. (2008). Suposiciones de grandes y densas poblaciones
  prehistóricas en la Amazonía… *Amazonía Peruana*, 15(31), 23–58. https://doi.org/10.52980/revistaamazonaperuana.vi31.48 —
  pp. 43–44、Tabla 1。Arroyo-Kalin, M., & Riris, P. (2021). Did pre-Columbian populations of the Amazonian biome reach carrying
  capacity during the Late Holocene? *Phil. Trans. R. Soc. B*, 376, 20190715. https://doi.org/10.1098/rstb.2019.0715 （Crossref
  の年は 2020）— 本文（数は無い）。Johnston, K. J. (2003). The intensification of pre-industrial cereal agriculture in the
  tropics. *Journal of Anthropological Archaeology*, 22, 126–161. https://doi.org/10.1016/s0278-4165(03)00013-8 — p. 135・138、
  Table 2（二次）。FAO (1984). *Changes in Shifting Cultivation in Africa*. FAO Forestry Paper 50（DOI 無し）— pp. 10–15・37–39、
  Tables 2・3。
- 照合したが読めなかったもの（数は使わない）：Wilson, W. M., & Dufour, D. L. (2002). Why "bitter" cassava? *Economic Botany*,
  56, 49–57. https://doi.org/10.1663/0013-0001(2002)056[0049:WBCPOB]2.0.CO;2 ；Nye, M. M. (1991). The mis-measure of manioc.
  *Economic Botany*, 45, 47–57. https://doi.org/10.1007/BF02860049 ；Gross, D. R. (1975). *American Anthropologist*, 77,
  526–549. https://doi.org/10.1525/aa.1975.77.3.02a00040 ；Mertz, O., et al. (2009). *Human Ecology*, 37, 281–289.
  https://doi.org/10.1007/s10745-009-9249-y 。読めなかったもの：Waddell 1972、Ruthenberg 1980、Coursey 1967、Nye & Greenland
  1960、Beckerman 1987、Hames & Vickers 1983、Conklin 1957 の原本、Koch の補足 Table S1。

### P7 swid：湿った熱帯の焼畑の広がりを限ったもの（`docs/p7-swid.md` §4、2026-12-22 に Crossref で照合して読んだもの）

上の節にある文献（Denevan 2003、Clement et al. 2015、Gross 1975、Saraydar & Shimada 1971）もこの段で読み直した（読んだ所は
`docs/p7-swid.md` §4.1）。下請けの調査が本文を読み、DOI は全て Crossref で第一著者・年・題・誌名を照合した。新しく足したもの：

- Carneiro, R. L. (1979). Forest clearance among the Yanomamö: observations and implications. *Antropológica*, 52, 39–76
  （DOI 無し）。https://biblat.unam.mx/hevila/AntropologicaCaracas/1979/no52/2.pdf — pp. 41・59・68–72 頃（OCR の本文）。上の節の
  「Carneiro 1979b」（Denevan の訳の二次）の原典。
- Denevan, W. M. (2010 [1992]). Machados de pedra versus machados de metal: a ambiguidade da agricultura de coivara na Amazônia
  pré-histórica (trad. D. P. Schaan & A. P. Schaan). *Amazônica – Revista de Antropologia*, 2(2), 358–370.
  https://doi.org/10.18542/amazonica.v2i2.403 — pp. 361–367（Crossref の初めの頁は 314、PDF の刷りは 358–370：**食い違い**）。原文は
  *Journal of the Steward Anthropological Society*, 20, 153–165 (1992)（読めず）。上の節の「Denevan 1992（書誌は要確認）」の書誌。
- Halstead, P. (2018). Forest clearance and land use by early farmers in Europe: insights from north Greek oral history.
  *Quaternary International*, 496, 42–50. https://doi.org/10.1016/j.quaint.2017.04.010 — §1–2（受理稿）。上の節の「Halstead 2018
  （題は要確認）」の題はこれ（Crossref で照合）。
- McMichael, C. H., Palace, M. W., Bush, M. B., et al. (2014). Predicting pre-Columbian anthropogenic soils in Amazonia.
  *Proceedings of the Royal Society B*, 281, 20132475. https://doi.org/10.1098/rspb.2013.2475 — 要旨・Results（PMC）。
- McMichael, C. H., Piperno, D. R., & Bush, M. B. (2015). Comment on Clement et al. 2015 'The domestication of Amazonia before
  European conquest'. *Proceedings of the Royal Society B*, 282, 20151837. https://doi.org/10.1098/rspb.2015.1837 — 本文（PMC）。
- Bush, M. B., Silman, M. R., de Toledo, M. B., et al. (2007). Holocene fire and occupation in Amazonia: records from two lake
  districts. *Philosophical Transactions of the Royal Society B*, 362, 209–218. https://doi.org/10.1098/rstb.2006.1980 — 考察（PMC）。
- Bush, M. B., Silman, M. R., McMichael, C., & Saatchi, S. (2008). Fire, climate change and biodiversity in Amazonia: a
  Late-Holocene perspective. *Philosophical Transactions of the Royal Society B*, 363, 1795–1802.
  https://doi.org/10.1098/rstb.2007.0014 — §2a、Fig. 1（PMC）。
- Piperno, D. R., McMichael, C. N. H., Pitman, N. C. A., et al. (2021). A 5,000-year vegetation and fire history for tierra
  firme forests in the Medio Putumayo-Algodón watersheds, northeastern Peru. *PNAS*, 118, e2022213118.
  https://doi.org/10.1073/pnas.2022213118 — 序論・考察（PMC）。
- Watling, J., Iriarte, J., Mayle, F. E., et al. (2017). Impact of pre-Columbian "geoglyph" builders on Amazonian forests. *PNAS*,
  114, 1868–1873. https://doi.org/10.1073/pnas.1614359114 — 要旨・考察（PMC）。
- Putz, F. E., et al. (2023). Tree felling with stone axes: pre-bending matters but feller sex does not. *Forests*, 14, 202.
  https://doi.org/10.3390/f14020202 — Methods・Results。
- Carneiro, R. L. (1970). A theory of the origin of the state. *Science*, 169, 733–738.
  https://doi.org/10.1126/science.169.3947.733 — pp. 734–736、注 19。
- Seidensticker, D., Hubau, W., Verschuren, D., et al. (2021). Population collapse in Congo rainforest from 400 CE urges
  reassessment of the Bantu Expansion. *Science Advances*, 7, eabd8352. https://doi.org/10.1126/sciadv.abd8352 — 要旨・考察。
- Garcin, Y., Deschamps, P., Ménot, G., et al. (2018). Early anthropogenic impact on Western Central African rainforests 2,600 y
  ago. *PNAS*, 115, 3261–3266. https://doi.org/10.1073/pnas.1715336115 — 要旨・考察（PMC）。
- 要旨だけ：DeBoer, W. R. (1981). Buffer zones in the cultural ecology of aboriginal Amazonia: an ethnohistorical approach.
  *American Antiquity*, 46, 364–377. https://doi.org/10.2307/280216 （10.2307/280589 は別の書評）；Beckerman, S. (1979). The
  abundance of protein in Amazonia: a reply to Gross. *American Anthropologist*, 81, 533–560.
  https://doi.org/10.1525/aa.1979.81.3.02a00020 ；Chagnon, N. A., & Hames, R. B. (1979). Protein deficiency and tribal warfare in
  Amazonia: new data. *Science*, 203, 910–913. https://doi.org/10.1126/science.570302 ；McMichael, C. H., et al. (2012). Sparse
  pre-Columbian human habitation in western Amazonia. *Science*, 336, 1429–1431. https://doi.org/10.1126/science.1219982 ；
  Piperno, D. R., McMichael, C., & Bush, M. B. (2015). *The Holocene*, 25, 1588. https://doi.org/10.1177/0959683615588374 。
- 二次だけ（引いた文献の名指しで読んだ）：Townsend, W. H. (1969). Stone and steel tool use in a New Guinea society. *Ethnology*,
  8, 199. https://doi.org/10.2307/3772981 （Carneiro 1979 の引用）；Denevan, W. M. (1996). A bluff model of riverine settlement in
  prehistoric Amazonia. *Annals of the AAG*, 86, 654–681. https://doi.org/10.1111/j.1467-8306.1996.tb01771.x （Denevan 2003 の
  要約）；Carneiro, R. L. (1960). In *Men and Cultures*. https://doi.org/10.9783/9781512819526-037 （Denevan 2003 の引用）；
  Colchester 1984（10.1007/bf01540593、Denevan 2010 の引用）。
- 照合したが読めなかったもの：Meggers, B. J. (1954). *American Anthropologist*, 56. https://doi.org/10.1525/aa.1954.56.5.02a00060 ；
  Levis et al. 2018（10.3389/fevo.2017.00171）；Mathieu & Meyer 1997（10.1179/009346997792208122）；Saraydar & Shimada 1973
  （10.2307/279722）；Sombroek et al. 2001 *Ambio* 30（10.1579/0044-7447-30.7.388）；Piperno et al. 2019 *Anthropocene*
  （10.1016/j.ancene.2019.100211）；Piperno et al. 2024 *Quat. Int.* 691（10.1016/j.quaint.2024.01.011）。DOI 無し・読めず：
  Beckerman 1987、Carneiro 1979a（Kramer 編）、Denevan 2001 の本、Hill & Kaplan 1989、Salisbury 1962、Arellano（*Indiana*、
  要旨だけ：北エクアドルの川の間 500–1500 年 ≤ 1.71 人/km²、書誌は要確認）。

### P7 know：金属の道具の中心と年、知識を失うこと（`docs/p7-know.md` §4・§5、2026-12-22 に Crossref で照合して読んだもの）

下請けの調査が本文（または要旨：各項に記す）を読み、DOI は全て Crossref で第一著者・年・題・誌名・巻・頁を照合した。

金属の道具（§4）：

- Radivojević, M., & Roberts, B. W. (2021). Early Balkan metallurgy: origins, evolution and society, 6200–3700 BC. *Journal of
  World Prehistory*, 34, 195–278. https://doi.org/10.1007/s10963-021-09155-7 — pp. 213・218・222・248。
- Radivojević, M., Rehren, Th., Pernicka, E., et al. (2010). On the origins of extractive metallurgy: new evidence from Europe.
  *Journal of Archaeological Science*, 37, 2775–2787. https://doi.org/10.1016/j.jas.2010.06.012 — 照合だけ（読まず）。
- Radivojević, M., Rehren, Th., Kuzmanović-Cvetković, J., et al. (2013). Tainted ores and the rise of tin bronzes in Eurasia,
  c. 6500 years ago. *Antiquity*, 87, 1030–1045. https://doi.org/10.1017/s0003598x0004984x — 要旨。
- Roberts, B. W., Thornton, C. P., & Pigott, V. C. (2009). Development of metallurgy in Eurasia. *Antiquity*, 83, 1012–1022.
  https://doi.org/10.1017/s0003598x00099312 — 要旨。
- Garfinkel, Y., Klimscha, F., Shalev, S., et al. (2014). The beginning of metallurgy in the southern Levant: a late 6th
  millennium CalBC copper awl from Tel Tsaf, Israel. *PLoS ONE*, 9, e92591. https://doi.org/10.1371/journal.pone.0092591 — 本文。
- Pompeani, D. P., Steinman, B. A., Abbott, M. B., et al. (2021). On the timing of the Old Copper Complex in North America.
  *Radiocarbon*, 63, 513–531. https://doi.org/10.1017/rdc.2021.7 — 要旨。
- Bebber, M. R., & Key, A. J. M. (2022). Optimal linear estimation (OLE) modeling supports early Holocene (9000–8000 RCYBP)
  copper tool production in North America. *American Antiquity*, 87, 267–283. https://doi.org/10.1017/aaq.2021.121 — 要旨・本文の一部。
- Bebber, M. R., Key, A. J. M., Fisch, M., et al. (2019). The exceptional abandonment of metal tools by North American
  hunter-gatherers, 3000 B.P. *Scientific Reports*, 9, 5756. https://doi.org/10.1038/s41598-019-42185-y — 本文。
- Erb-Satullo, N. L. (2019). The innovation and adoption of iron in the ancient Near East. *Journal of Archaeological Research*,
  27, 557–607. https://doi.org/10.1007/s10814-019-09129-6 — pp. 558・564・566–569。
- Tewari, R. (2003). The origins of iron working in India: new evidence from the Central Ganga Plain and the Eastern Vindhyas.
  *Antiquity*, 77, 536–544. https://doi.org/10.1017/s0003598x00092590 — 本文・表 1–2。
- Liu, Y., & Wood, J. (2025). Questioning diversity (of iron) in the workplace: bloomery iron, cast iron, China and the …
  *Internet Archaeology*, 69. https://doi.org/10.11141/ia.69.14 — 本文（題の後半は照合の切れ）。
- Junius, H. *Nok Eisen: zentralnigerianische Eisenverhüttung in der Mitte des ersten Jahrtausends vor Christus*（博士論文、
  Frankfurt）. https://doi.org/10.21248/gups.73974 — 要旨（年は Crossref に無い）。
- Fagg Rackham, A., Franke, G., Junius, H., et al. (2017). Early West African iron smelting: the legacy of Taruga in light of
  recent Nok research. *African Archaeological Review*, 34, 321–343. https://doi.org/10.1007/s10437-017-9262-2 — 要旨。
- Clist, B. (2021). West-Central African diversity from the Stone Age to the Iron Age, continuities and transitions … In
  *Africa, the Cradle of Human Diversity* (pp. 63–110). Brill. https://doi.org/10.1163/9789004500228_005 — pp. 75–77・96。
- Clist, B. (2012). Vers une réduction des préjugés et la fonte des antagonismes: un bilan de l'expansion de la métallurgie du
  fer … *Journal of African Archaeology*, 10, 71–84. https://doi.org/10.3213/2191-5784-10205 — 要旨。
- Clist, B., Kaumba, M., et al. (2019). Kitala ware … Lower Congo. *African Archaeological Review*, 36, 455–477.
  https://doi.org/10.1007/s10437-019-09356-8 ；Clist, B., Doucet, …, et al. (2025). The Sangha River interval … *African
  Archaeological Review*, 42, 173–209. https://doi.org/10.1007/s10437-025-09626-8 — 要旨。
- Alpern, S. B. (2005). Did they or didn't they invent it? Iron in sub-Saharan Africa. *History in Africa*, 32, 41–94.
  https://doi.org/10.1353/hia.2005.0003 — 初めの頁だけ。
- Humphris, J., & Scheibner, T. (2017). A new radiocarbon chronology for ancient iron production in the Meroe region of Sudan.
  *African Archaeological Review*, 34, 377–413. https://doi.org/10.1007/s10437-017-9267-x — 要旨。
- Eze-Uzomaka, P., Ngonadi, C., et al. (2024). Lejja archaeological site, southeastern Nigeria … *Heritage Science*, 12, 285.
  https://doi.org/10.1186/s40494-024-01383-2 — 本文。
- Van Grunderbeek, M.-C., Roche, E., et al. (1982). L'Âge du Fer ancien au Rwanda et au Burundi. *Journal des Africanistes*,
  52, 5–58. https://doi.org/10.3406/jafr.1982.2122 — 要旨。
- Lander, F., & Russell, T. (2018). The archaeological evidence for the appearance of pastoralism and farming in southern
  Africa. *PLoS ONE*, 13, e0198941. https://doi.org/10.1371/journal.pone.0198941 — 本文・図 4。
- Killick, D., van der Merwe, N. J., et al. (1988). Reassessment of the evidence for early metallurgy in Niger, West Africa.
  *Journal of Archaeological Science*, 15, 367–394. https://doi.org/10.1016/0305-4403(88)90036-2 — 要旨。
- Higham, C. F. W., Douka, K., & Higham, T. F. G. (2015). A new chronology for the Bronze Age of northeastern Thailand and its
  implications for Southeast Asian prehistory. *PLoS ONE*, 10, e0137542. https://doi.org/10.1371/journal.pone.0137542 — 本文。
- Shoda, S. (2010). Radiocarbon and archaeology in Japan and Korea … *Radiocarbon*, 52, 421–427.
  https://doi.org/10.1017/s0033822200045471 — 本文。
- Marchenko, Z. V., Svyatko, S. V., et al. (2017). Radiocarbon chronology of complexes with Seima-Turbino type objects …
  *Radiocarbon*, 59, 1381–1397. https://doi.org/10.1017/rdc.2017.24 — 要旨。
- Mei, J. (2003). Cultural interaction between China and Central Asia during the Bronze Age. *Proceedings of the British
  Academy*, 121. https://doi.org/10.5871/bacad/9780197263037.003.0001 — 本文。
- Eichler, A., Gramlich, G., et al. (2017). Ice-core evidence of earliest extensive copper metallurgy in the Andes 2700 years
  ago. *Scientific Reports*, 7, 41855. https://doi.org/10.1038/srep41855 — 本文。
- Aldenderfer, M., Craig, N. M., et al. (2008). Four-thousand-year-old gold artifacts from the Lake Titicaca basin, southern
  Peru. *PNAS*, 105, 5002–5005. https://doi.org/10.1073/pnas.0710937105 — 要旨。
- Mathieu, J. R., & Meyer, D. A. (1997). Comparing axe heads of stone, bronze, and steel: studies in experimental archaeology.
  *Journal of Field Archaeology*, 24, 333–351. https://doi.org/10.1179/009346997792208122 — 要旨だけ（上の節では読めず）。
  Mathieu, J. R. (2000). *Expedition*, 42(2)（Penn Museum、DOI 無し）— 本文（数なし）。
- DOI 無し・本文：Kenoyer, J. M., & Miller, H. M.-L. (1999). Metal technologies of the Indus valley tradition in Pakistan and
  western India. In V. C. Pigott (ed.), *The Archaeometallurgy of the Asian Old World*（書誌の細部は要確認）。Quéchon（c. 1995、
  テルミット、版は要確認）p. 311。

知識を失うこと（§5）：

- Henrich, J. (2004). Demography and cultural evolution: how adaptive cultural processes can produce maladaptive losses—the
  Tasmanian case. *American Antiquity*, 69, 197–214. https://doi.org/10.2307/4128416 — 本文（p. 203・205・付録）。
- Vaesen, K., Collard, M., Cosgrove, R., & Roebroeks, W. (2016). Population size does not explain past changes in cultural
  complexity. *PNAS*, 113, E2241. https://doi.org/10.1073/pnas.1520288113 — 本文・SI。返答 Henrich et al. (2016)
  https://doi.org/10.1073/pnas.1610005113 、再返答 https://doi.org/10.1073/pnas.1613074113 — 本文。
- Vaesen, K. (2012). *PLoS ONE*, 7, e40989. https://doi.org/10.1371/journal.pone.0040989 — 要旨・本文。
- Aoki, K. (2018). On the absence of a correlation between population size and 'toolkit size' in ethnographic hunter-gatherers.
  *Philosophical Transactions of the Royal Society B*, 373, 20170061. https://doi.org/10.1098/rstb.2017.0061 — 本文 §2–8。
- Kline, M. A., & Boyd, R. (2010). Population size predicts technological complexity in Oceania. *Proceedings of the Royal
  Society B*, 277, 2559–2564. https://doi.org/10.1098/rspb.2010.0452 — 本文・表 1。
- Collard, M., Ruttle, A., Buchanan, B., & O'Brien, M. J. (2013). *PLoS ONE*, 8, e72628.
  https://doi.org/10.1371/journal.pone.0072628 — 要旨（標本 40；Vaesen 2016 は 45：食い違い）。
- Enquist, M., Strimling, P., Eriksson, K., et al. (2010). One cultural parent makes no culture. *Animal Behaviour*, 79,
  1353–1362. https://doi.org/10.1016/j.anbehav.2010.03.009 — 本文。
- Kolodny, O., Creanza, N., & Feldman, M. W. (2015). *PNAS*, 112, E6762. https://doi.org/10.1073/pnas.1520492112 — 要旨。
- Boyd, R., Richerson, P. J., & Henrich, J. (2011). The cultural niche. *PNAS*, 108, 10918–10925.
  https://doi.org/10.1073/pnas.1100290108 — 本文（極地のイヌイット）。
- Arthur, W., Bennett, W., Stanush, P. L., & McNelly, T. L. (1998). Factors that influence skill decay and retention.
  *Human Performance*, 11, 57–101. https://doi.org/10.1207/s15327043hup1101_3 — 要旨。
- Rivers, W. H. R. (1912). The disappearance of useful arts. In *Festskrift tillegnad Edvard Westermarck* (pp. 109–130).
  Helsingfors（DOI 無し）— 本文（Wikisource の写し）。
- 照合だけ・要旨だけ：Wobst 1974 *Am. Antiq.* 39:147（10.2307/279579）；Marlowe 2005 *Evol. Anthropol.* 14:54
  （10.1002/evan.20046）；Hamilton et al. 2007 *Proc. R. Soc. B* 274:2195（10.1098/rspb.2007.0564）；Powell, Shennan & Thomas
  2009 *Science* 324:1298（10.1126/science.1170165）；Derex et al. 2013 *Nature* 503:389（10.1038/nature12774）；Lehmann, Aoki &
  Feldman 2011（10.1098/rstb.2010.0313）；Fogarty et al. 2017 *Hum. Nat.* 28:39（10.1007/s12110-016-9275-6）；Mesoudi 2011
  （10.1371/journal.pone.0018239）；Oota et al. 2005 *PLoS Biol.* 3:e71（10.1371/journal.pbio.0030071）；Collard, Buchanan &
  O'Brien 2013 *Curr. Anthropol.* 54:S388（10.1086/673881）。

### P7 swidA：伐採の労働・土地の仕事の割合・非農用地・狩りの土地（`docs/p7-swidA.md` §2、2026-12-23 に Crossref・JaLC で照合して読んだもの）

上の節にある文献（Carneiro 1979、Townsend 1969（二次）、Mathieu & Meyer 1997（照合だけ）、Bush 2007、McMichael 2014、
Denevan 1992/2010、Watling 2017、Beyer et al. 2020、Pingali et al. 1987、Chamberlain 2006）もこの段で使った（使った所は
`docs/p7-swidA.md` §2 の表）。新しく足したもの：

- Nakano, K. (2014). An essay on the Boserupian model with particular emphasis on labour input and productivity in upland rice
  swiddens in Southeast Asia. *Tropics*, 23(1), 1–14. https://doi.org/10.3759/tropics.23.1 — Table 1（12 の一次資料の伐採・
  火入れ・除草の割合。藪の休閑 9–42 %、古い森の休閑 22–46 %）。
- Cramb, R. A. (1989). The use and productivity of labour in shifting cultivation: an East Malaysian case study.
  *Agricultural Systems*, 29(2), 97–115. https://doi.org/10.1016/0308-521x(89)90057-7 — **照合だけ（本文は読めず）**。イバンの
  15.1 % は 1988 年の学会版 Table 3 で読んだ（DOI 無し）。
- Kameda, C., & Nawata, E. (2015). Factors influencing recent transformation and future development of swidden agriculture
  in northern Laos. *Japanese Journal of Tropical Agriculture and Development*, 59(2), 101–.
  https://doi.org/10.11248/jsta.59.101 （JaLC で照合）— Table 5（伐採 14 %・最大 22 %、除草 46 %）。
- Barker, R., Herdt, R. W., & Rose, B. (1985). *The Rice Economy of Asia*. Resources for the Future（Routledge 2014 の再刊）.
  https://doi.org/10.4324/9781315060521 — Tables 3.3–3.5・9.2–9.3（耕起の労働の割合 13–27 %）。
- Storey, G. R. (1997). The population of ancient Rome. *Antiquity*, 71(274), 966–978.
  https://doi.org/10.1017/S0003598X00085859 — 産業化前の都市の密度（中央値 129・平均 167 人/ha）。
- Ortman, S. G., Cabaniss, A. H. F., Sturm, J. O., & Bettencourt, L. M. A. (2014). The pre-history of urban scaling.
  *PLoS ONE*, 9(2), e87902. https://doi.org/10.1371/journal.pone.0087902 — メキシコ盆地の集落の密度（25–50 人/ha の密な村）。
- Parry, L., Barlow, J., & Peres, C. A. (2009). Hunting for sustainability in tropical secondary forests. *Conservation
  Biology*, 23(5), 1270–1280. https://doi.org/10.1111/j.1523-1739.2009.01224.x — 本文（二次林の獲物の生物量 0.62 倍、持続できる
  狩りの量 0.58 倍、獣の数 1.04 倍）。
- Sato, H., Kawamura, K., Hayashi, K., Inai, H., et al. (2012). Addressing the wild yam question. *Anthropological
  Science*, 120(2), 129–149. https://doi.org/10.1537/ase.110913 — Table 17（休閑地の野生の芋 約 2.2 倍）。
- Naughton-Treves, L., Mena, J. L., Treves, A., Alvarez, N., et al. (2003). Wildlife survival beyond park
  boundaries: the impact of slash-and-burn agriculture and hunting on mammals in Tambopata, Peru. *Conservation Biology*,
  17(4), 1106–1117. https://doi.org/10.1046/j.1523-1739.2003.02045.x — 本文（畑の狩り 1.24、有意でない）。
- Jorgenson, J. P. (1995). Maya subsistence hunters in Quintana Roo, Mexico. *Oryx*, 29(1), 49–57.
  https://doi.org/10.1017/S0030605300020871 — 本文（狩る場所の畑への偏り）。
- Linares, O. F. (1976). "Garden hunting" in the American tropics. *Human Ecology*, 4(4), 331–349.
  https://doi.org/10.1007/BF01557917 — **照合だけ（本文は読めず）**。
- Lehner, B., Anand, M., Fluet-Chouinard, E., Tan, F., et al. (2025). Mapping the world's inland surface waters: an upgrade to
  the Global Lakes and Wetlands Database (GLWD v2). *Earth System Science Data*, 17(6), 2277–2329.
  https://doi.org/10.5194/essd-17-2277-2025 ；データ https://doi.org/10.6084/m9.figshare.28519994 （`area_by_class_pct`、
  CC BY 4.0）— 類の定義（TechDoc）。手元の置き場は `/Volumes/Transcend/eranshahr-data/raw/glwd2/`（commit しない）。

## 史料と歴史研究（古典・二次文献）

### 史料（古典・一次史料）

- Ammianus Marcellinus. *Res Gestae* 25.7.9–11（ヨウィアヌスの和約）, 25.9（ニシビスの退去）. Latin text and trans. J. C. Rolfe
  (Loeb, 1940), LacusCurtius: https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Ammian/25*.html ; Latin: The Latin Library,
  https://www.thelatinlibrary.com/ammianus/25.shtml
  — 引用箇所: `scenarios/sasanian_borders.py:251`; `docs/p6-borders.md:291, 490, 764`.
- *Chronicon Paschale*, a. 628. Whitby, M., & Whitby, M. (trans.) (1989). *Chronicon Paschale 284–628 AD*. Translated Texts for
  Historians 7. Liverpool University Press. https://doi.org/10.3828/978-0-85323-096-0
  — 引用箇所: `scenarios/sasanian_borders.py:314–315`.
- *Codex Iustinianus* 4.32.26（528 年。通常の法定利率 6 %）. Blume, F. H. (trans.), *Annotated Justinian Code* (ed. T. Kearley),
  University of Wyoming. https://www.uwyo.edu/lawlib/blume-justinian/
  — リポジトリはサーサーン朝への適用を要確認とする。 — 引用箇所: `src/eranshahr/systems/border_model.py:351–352`.
- 班固『漢書』（*Hanshu*）巻 28 地理志（2 年の戸口）、巻 99 王莽伝；范曄『後漢書』（*Hou Hanshu*）巻 1 光武帝紀、巻 24 馬援伝、
  巻 47 班勇伝、巻 86 南蛮伝、巻 88 西域伝。中華書局の標点本（1962、1965）。版の安定な URL は未確定（**要確認**）。
  — 引用箇所: `scenarios/world_borders.py`（`CURATED`）; `scripts/g5_run.py`.
- Cassius Dio. *Roman History* 73.14（189 年のローマの疫病）. Cary, E. (trans.), Loeb, LacusCurtius:
  https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Cassius_Dio/home.html — G5 では含めない再発として言及。
  — 引用箇所: `scenarios/world_borders.py`（`ANTONINE_SPAN`）.
- Joshua the Stylite. *Chronicle*. Wright, W. (trans.) (1882). *The Chronicle of Joshua the Stylite, Composed in Syriac A.D. 507*.
  Cambridge University Press. https://archive.org/details/chronicleofjoshu00josh — 502–506 年の税の免除、冬営。 — 引用箇所: `docs/war-weariness-survey.md`.
- Maurice. *Strategikon* VIII. Dennis, G. T. (trans.) (1984). *Maurice's Strategikon: Handbook of Byzantine Military Strategy*.
  University of Pennsylvania Press. https://doi.org/10.9783/9781512828375 （DOI は同出版社の再刊）
  — 引用箇所: `docs/p6-borders.md:1438`; `border_model.py:331`.
- Nöldeke, Th. (1879). *Geschichte der Perser und Araber zur Zeit der Sasaniden. Aus der arabischen Chronik des Tabari
  übersetzt*. Brill. https://archive.org/details/GeschichteDerPerserUndAraber — 引用箇所: `docs/p4-engine.md:334`.
- Petrus Patricius, fr. 14（299 年のニシビスの和約）. Banchich, T. M. (trans.) (2015). *The Lost History of Peter the Patrician*.
  Routledge. https://doi.org/10.4324/9781315714585 （リポジトリは Dodgeon & Lieu 1991 の訳で引く）
  — 引用箇所: `scenarios/sasanian_borders.py:237`; `docs/p6-borders.md:763`.
- **要確認** al-Ṭabarī. *Ta'rīkh al-rusul wa-l-mulūk*, ed. M. J. de Goeje et al., *Annales quos scripsit Abu Djafar Mohammed ibn
  Djarir at-Tabari*, Brill, 1879–1901（Prima series I 2431–2445, 2596–2632, 2872–2881）。英訳 *The History of al-Ṭabarī*
  (SUNY Press) vols. 12–15。版の安定な URL を未確定（archive.org に複数の巻のスキャンがある）。
  — 引用箇所: `scenarios/sasanian_borders.py:328, 342, 370, 855`; `docs/p4-engine.md:334`.
- Procopius. *Wars* 1.7–1.9, 1.13, 1.18, 1.22, 2.5–2.10, 2.23, 2.28–2.29, 8.15; *Anecdota* 19.7–8. Dewing, H. B. (trans.), Loeb,
  LacusCurtius: https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Procopius/home.html
  — 引用箇所: `docs/p6-borders.md` §13.17（1.13、1.18）; `docs/war-weariness-survey.md`.
- Theophylact Simocatta. *Historiae* 4.13–5.15. Whitby, M., & Whitby, M. (trans.) (1986). *The History of Theophylact
  Simocatta*. Clarendon Press. https://openlibrary.org/works/OL4896601W
  — 引用箇所: `scenarios/sasanian_borders.py:289`; `docs/p6-borders.md:767`.
- Vegetius. *Epitoma rei militaris* III.9, III.26. Latin: The Latin Library, https://www.thelatinlibrary.com/vegetius3.html ;
  Milner, N. P. (trans.) (1993). *Vegetius: Epitome of Military Science*. Liverpool University Press.
  https://doi.org/10.3828/978-0-85323-910-9 — 引用箇所: `docs/p6-borders.md:1437`; `border_model.py:331`.

#### G6 の首都の史料（2026-12-17 に足したもの。版の安定な URL は未確定、節の番号は**要確認**のものがある）

- 司馬遷『史記』（*Shiji*）巻 110 匈奴列伝；班固『漢書』巻 28 地理志（京兆尹、長安）、巻 94 匈奴伝、巻 96 西域伝（大月氏の監氏城、
  烏孫の赤谷城）。中華書局の標点本。 — 引用箇所: `scenarios/world_model.py`（`WORLD_CAPITALS`）.
  巻 110 の「士力能毌弓，盡爲甲騎」「控弦之士三十餘萬」「匈奴人眾不能當漢之一郡」「秋，馬肥」、前 119 年の「粟馬發十萬騎…糧重不與焉」と、
  『漢書』巻 48 賈誼伝の「竊料匈奴之衆不過漢一大縣」は 2026-12-17 に維基文庫（點校本）で照合した。 — 引用箇所:
  `docs/g6-expansion-diagnosis.md` §14.1–14.2; `polity.py`（herder mobilisation）.
- 金富軾『三国史記』（*Samguk sagi*）巻 13 高句麗本紀（卒本、3 年の国内への遷都）。 — 引用箇所: 同上.
- *Mahāvaṃsa* 10（アヌラーダプラの建設）. Geiger, W. (trans.) (1912). *The Mahāvaṃsa or the Great Chronicle of Ceylon*. Pali
  Text Society. — 引用箇所: 同上.
- *Milindapañha*（メナンドロスの都サーガラ）. — 引用箇所: 同上.
- *Periplus Maris Erythraei* 4（アクスム）, 23（サファル、ヒムヤルの都）, 27（シャブワ）。訳と注は下の Casson 1989.
  — 引用箇所: 同上.
- Pliny the Elder. *Naturalis Historia* 6.29（カバラカ、カフカスのアルバニア）, 6.155（サボタ、ハドラマウト）. Rackham, H.
  (trans.), Loeb. — 引用箇所: 同上.
- Ptolemy. *Geographia* 7.1（バイタナ、オルトゥーラ、モドゥーラ：インドの王の座。節の番号は**要確認**）. — 引用箇所: 同上.
- Strabo. *Geographica* 7.4.4（パンティカパイオン）, 7 fr. 48（ビジエ、**要確認**）, 11.14.6（アルタクサタ）, 12.2.7–9（マザカ）,
  12.3.31（ピュトドリスのカベイラ＝セバステ）, 16.1.16（クテシフォン、パルティアの王の冬の居所）. Jones, H. L. (trans.), Loeb,
  LacusCurtius: https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Strabo/home.html — 引用箇所: 同上.
- Josephus. *Antiquitates Iudaicae* 17（アルケラオスのエルサレム）. — 引用箇所: 同上.

### 二次文献

- **要確認** Bosworth, C. E.（とリポジトリは書く）. "Lakhmids". *Encyclopaedia of Islam, Second Edition*. Brill. EI2 の
  「Lakhmids」の著者は I. Shahîd と見られる。DOI 未確定。 — 引用箇所: `scenarios/sasanian_borders.py:301`; `docs/p6-borders.md:768`.
- Bielenstein, H. (1947). The census of China during the period 2–742 A.D. *Bulletin of the Museum of Far Eastern
  Antiquities*, 19, 125–163. DOI なし（Crossref の書誌検索で見つからない）。**要確認**（ページ）。2 年の戸口調査
  （『漢書』地理志の 59,594,978 人）の読み。 — 引用箇所: `scripts/g5_run.py`（`LITERATURE`）; `docs/global.md` §6 G5.
- Bielenstein, H. (1986). Wang Mang, the restoration of the Han dynasty, and Later Han. In D. Twitchett & M. Loewe (eds.),
  *The Cambridge History of China*, vol. 1 (pp. 223–290). Cambridge University Press.
  https://doi.org/10.1017/CHOL9780521243278.005 （2026-12-17 に Crossref で照合）。新の始まり（9 年）と終わり（23 年）。
  — 引用箇所: `scenarios/world_borders.py`（`CURATED`）; `docs/global.md` §6 G5.
- Duncan-Jones, R. P. (1996). The impact of the Antonine plague. *Journal of Roman Archaeology*, 9, 108–136.
  https://doi.org/10.1017/S1047759400016524 （2026-12-17 に Crossref で照合）。帝国全体の死亡率の一つの値は出さない
  （影響の証拠の整理。**要確認**）。続編 Duncan-Jones, "The Antonine Plague Revisited", *Arctos* 52 (2018; Crossref の発行日は 2019), 41–72,
  https://doi.org/10.71390/arctos.84955 。 — 引用箇所: `scenarios/world_borders.py`（`ANTONINE_MORTALITY`）.
- Dignas, B., & Winter, E. (2007). *Rome and Persia in Late Antiquity: Neighbours and Rivals*. Cambridge University Press.
  https://doi.org/10.1017/CBO9780511619182 — 引用箇所: `scenarios/sasanian_borders.py:657, 683`.
- Dodgeon, M. H., & Lieu, S. N. C. (eds.) (1991). *The Roman Eastern Frontier and the Persian Wars AD 226–363: A Documentary
  History*. Routledge. https://doi.org/10.4324/9780203425343
  — 引用箇所: `scenarios/sasanian.py:290`; `scenarios/sasanian_borders.py:237`; `docs/p4-engine.md:639`; `docs/p6-borders.md:260, 763`.
- Donner, F. M. (1981). *The Early Islamic Conquests*. Princeton University Press. https://doi.org/10.1515/9781400847877
  — 引用箇所: `scenarios/sasanian_borders.py:301, 328`; `docs/p6-borders.md:768`.
- Frier, B. W. (2000). Demography. In A. K. Bowman, P. Garnsey & D. Rathbone (eds.), *The Cambridge Ancient History*, vol. XI,
  2nd ed. (pp. 787–816). Cambridge University Press. https://doi.org/10.1017/CHOL9780521263351.028 （2026-12-17 に Crossref
  で照合）。ローマ帝国の 14 年の人口 45.5 M。 — 引用箇所: `scripts/g5_run.py`; `docs/global.md` §1.2、§6 G5.
- Harper, K. (2017). *The Fate of Rome: Climate, Disease, and the End of an Empire*. Princeton University Press.
  https://doi.org/10.2307/j.ctv9b2txr （2026-12-17 に Crossref で照合）。第 3 章、アントニヌスの疫病で「ある地域で 10 %、
  別の地域ではおそらく 20 %」（BMCR 2019.10.21 の書評の引用で確かめた。本文の頁は**要確認**）。
  — 引用箇所: `scenarios/world_borders.py`（`ANTONINE_MORTALITY`、`ANTONINE_SPAN`）.
- **要確認** Garsoïan, N. G. (1997). In R. G. Hovannisian (ed.), *The Armenian People from Ancient to Modern Times*, vol. I: *The
  Dynastic Periods* (pp. 92–95). St. Martin's Press. https://openlibrary.org/works/OL16982337W （章の特定が必要。上の一覧）
  — 引用箇所: `scenarios/sasanian_borders.py:276`; `docs/p6-borders.md:766`.
- Greatrex, G., & Lieu, S. N. C. (eds.) (2002). *The Roman Eastern Frontier and the Persian Wars, Part II: AD 363–630*.
  Routledge. https://doi.org/10.4324/9780203994542
  — 引用箇所: `scenarios/sasanian_borders.py:263, 658`; `docs/p6-borders.md:260, 765`.
- **要確認** Gyselen, R. (1989). *La géographie administrative de l'empire sassanide: les témoignages sigillographiques*. Res
  Orientales 1. Groupe pour l'Étude de la Civilisation du Moyen-Orient. https://openlibrary.org/works/OL2874478W （年は推定）
  — 引用箇所: `docs/p6-borders.md:261`.
- Howard-Johnston, J. (1999). Heraclius' Persian campaigns and the revival of the East Roman Empire, 622–630. *War in History*,
  6(1), 1–44. https://doi.org/10.1177/096834459900600101 — 引用箇所: `scenarios/sasanian_borders.py:314`; `docs/p6-borders.md:769`.
- Kennedy, H. (2007). *The Great Arab Conquests: How the Spread of Islam Changed the World We Live In*. Weidenfeld & Nicolson /
  Da Capo. https://openlibrary.org/works/OL3275651W
  — 引用箇所: `scenarios/sasanian_borders.py:342, 357, 370`; `docs/p6-borders.md:772`.
- Littman, R. J., & Littman, M. L. (1973). Galen and the Antonine plague. *The American Journal of Philology*, 94(3),
  243–255. https://doi.org/10.2307/293979 （2026-12-17 に Crossref で照合）。帝国の 7–10 %（pp. 253–254。二次の引用で
  確かめた、**要確認**）。 — 引用箇所: `scenarios/world_borders.py`（`ANTONINE_MORTALITY`）.
- Pourshariati, P. (2008). *Decline and Fall of the Sasanian Empire: The Sasanian-Parthian Confederacy and the Arab Conquest of
  Iran*. I.B. Tauris. https://doi.org/10.5040/9780755695270
  — 引用箇所: `scenarios/sasanian_borders.py:357, 856`; `docs/p6-borders.md:772, 950, 1103`.
- Rubin, Z. (1995). The reforms of Khusro Anūshirwān. In Av. Cameron (ed.), *The Byzantine and Early Islamic Near East III:
  States, Resources and Armies* (pp. 227–297). Darwin Press. https://doi.org/10.2307/j.ctv1b9f5rq.11 （DOI は Gerlach Press 2021
  年の再刊）。リポジトリで要確認とされている（税率）。 — 引用箇所: `docs/p4-engine.md:334`.
- Scheidel, W. (2007). Demography. In W. Scheidel, I. Morris & R. Saller (eds.), *The Cambridge Economic History of the
  Greco-Roman World* (pp. 38–86). Cambridge University Press. https://doi.org/10.1017/CHOL9780521780537.004 （2026-12-17 に
  Crossref で照合）。 — 引用箇所: `scripts/g5_run.py`; `docs/global.md` §1.2、§6 G5.
- Taylor, K. W. (1983). *The Birth of Vietnam*. University of California Press. https://doi.org/10.1525/9780520343108
  （2026-12-17 に Crossref で照合。ページ 37–41 は**要確認**）。徴姉妹の反乱（40–43 年）。
  — 引用箇所: `scenarios/world_borders.py`（`CURATED`）.
- Scheidel, W. (2002). A model of demographic and economic change in Roman Egypt after the Antonine plague. *Journal of
  Roman Archaeology*, 15, 97–114. https://doi.org/10.1017/S1047759400013854 （2026-12-17 に Crossref で照合。エジプトの
  死亡率の値は**要確認**）。 — 引用箇所: `scenarios/world_borders.py`（`ANTONINE_MORTALITY`）.
- Talbert, R. J. A. (ed.) (2000). *Barrington Atlas of the Greek and Roman World*. Princeton University Press.
  https://openlibrary.org/works/OL5608156W — 地図 67、89–91。
  — 引用箇所: `scenarios/sasanian.py:290`; `docs/p4-engine.md:639`; `docs/p6-borders.md:259`.
- Treadgold, W. (1995). *Byzantium and Its Army, 284–1081*. Stanford University Press. https://doi.org/10.1515/9780804779302
  — リポジトリで要確認とされている（東方野戦軍の兵力）。 — 引用箇所: `scenarios/sasanian_borders.py:164`.
- Yü, Y.-s. (1986). Han foreign relations. In D. Twitchett & M. Loewe (eds.), *The Cambridge History of China*, vol. 1
  (pp. 377–462). Cambridge University Press. https://doi.org/10.1017/CHOL9780521243278.008 （2026-12-17 に Crossref で照合。
  該当の頁は**要確認**）。西域長史（123 年）と後漢の西域。 — 引用箇所: `scenarios/world_borders.py`（`CURATED_RELATIONS`）.
- Whitby, M. (1988). *The Emperor Maurice and his Historian: Theophylact Simocatta on Persian and Balkan Warfare*. Clarendon
  Press. https://openlibrary.org/works/OL4982094W — 引用箇所: `scenarios/sasanian_borders.py:289`; `docs/p6-borders.md:767`.

#### G6 の首都の二次文献（2026-12-17 に Crossref で照合して足したもの）

首都の表（`scenarios/world_model.py` の `WORLD_CAPITALS`）の出典。点の経緯度は Pleiades（上のデータの項）の代表点を、
Pleiades に無いもの・位置の無いものは遺跡の位置を使った。どれも首都の**位置**の出典で、値を合わせるものではない。

- Barnes, G. L. (2001). *State Formation in Korea: Historical and Archaeological Perspectives*. Curzon.
  https://doi.org/10.4324/9781315028392 （DOI は Routledge 2013 年の再刊）。卒本と国内（**要確認**：頁）。
- Bielenstein, H. (1980). *The Bureaucracy of Han Times*. Cambridge University Press. https://doi.org/10.1017/CBO9780511759727
  — 長安（前漢の都）。
- Bivar, A. D. H. (1983). The political history of Iran under the Arsacids. In E. Yarshater (ed.), *The Cambridge History of
  Iran*, vol. 3(1) (pp. 21–99). Cambridge University Press. https://doi.org/10.1017/CHOL9780521200929.004 （頁は**要確認**）
  — アルサケス朝の居所（クテシフォン、エクバタナ、ヘカトンピュロス）。
- Casson, L. (1989). *The Periplus Maris Erythraei: Text with Introduction, Translation, and Commentary*. Princeton University
  Press. https://doi.org/10.1515/9781400843206 （DOI は 2012 年の電子版）。
- Coningham, R. A. E. (1999). *Anuradhapura: The British-Sri Lankan Excavations at Anuradhapura Salgaha Watta 2*, vol. I. BAR
  International Series. https://doi.org/10.30861/9781841710365 （**要確認**：首都の記述の頁）。
- Di Cosmo, N. (2002). *Ancient China and Its Enemies: The Rise of Nomadic Power in East Asian History*. Cambridge University
  Press. https://doi.org/10.1017/CBO9780511511967 — 匈奴の単于の庭と龍城の集会（位置は不明）。5 章 "Those who draw the bow"
  （pp. 161–205）：匈奴の国の軍の組織（論旨。数の扱いは**要確認**）。 — 引用箇所: `docs/g6-expansion-diagnosis.md` §14.1.
- Edwards, D. N. (2004). *The Nubian Past: An Archaeology of the Sudan*. Routledge. https://doi.org/10.4324/9780203482766
  — メロエ。
- Hulsewé, A. F. P., & Loewe, M. A. N. (1979). *China in Central Asia: The Early Stage, 125 B.C.–A.D. 23*. Brill.
  https://doi.org/10.1163/9789004482876 — 『漢書』西域伝の訳と注（大月氏の監氏城、烏孫の赤谷城）。
- Marcus, J., & Flannery, K. V. (1996). *Zapotec Civilization: How Urban Society Evolved in Mexico's Oaxaca Valley*. Thames &
  Hudson. DOI なし（*Antiquity* 等の書評で存在を確認）。 — モンテ・アルバン。
- Marshall, J. (1951). *Taxila: An Illustrated Account of Archaeological Excavations*. 3 vols. Cambridge University Press. DOI なし
  （*Artibus Asiae*、*AJA* 1953 の書評で存在を確認）。 — タキシラ（シルカップ）。
- Narain, A. K. (1957). *The Indo-Greeks*. Clarendon Press. DOI なし（*Classical Review*、*BSOAS* 1959 の書評で存在を確認）。
  — 最後のインド・ギリシアの王とサーガラ（**要確認**）。
- Phillipson, D. W. (1998). *Ancient Ethiopia: Aksum, its Antecedents and Successors*. British Museum Press. DOI なし（書評で存在を
  確認）。 — アクスム。
- Roller, D. W. (2003). *The World of Juba II and Kleopatra Selene*. Routledge. https://doi.org/10.4324/9780203321928 （Crossref
  の年は電子版の 2004）。 — イオル・カエサレア。
- Sullivan, R. D. (1990). *Near Eastern Royalty and Rome, 100–30 BC*. University of Toronto Press.
  https://doi.org/10.3138/9781442677593 — トラキアの王国の座（ビジエ、**要確認**）。
- Thapar, R. (2002). *Early India: From the Origins to AD 1300*. Allen Lane / University of California Press. DOI なし（書評で存在を
  確認）。 — サータヴァーハナ、インド・スキタイ、インド・パルティア。
- Twitchett, D., & Loewe, M. (eds.) (1986). *The Cambridge History of China*, vol. 1: *The Ch'in and Han Empires, 221 B.C.–A.D.
  220*. Cambridge University Press. https://doi.org/10.1017/CHOL9780521243278 — 長安と洛陽。
- 上のほか、既出の Garsoïan 1997（アルタクサタ。章は**要確認**）と Talbert (ed.) 2000 の *Barrington Atlas*（ローマ）。

## 海の粒子の追跡（P7 渡海の random flight、`p7-drift`）

DOI は全て Crossref で著者・年・題・誌を確かめた（2026-12-19）。読んだ範囲を各項に記す。

- Andres, M., Jan, S., Sanford, T. B., Mensah, V., Centurioni, L. R., & Book, J. W. (2015). Mean structure and variability of
  the Kuroshio from northeastern Taiwan to southwestern Japan. *Oceanography*, 28(4), 84–95.
  https://doi.org/10.5670/oceanog.2015.84 — 全文。 — 引用箇所: `docs/p7-seafaring.md` §12.2・§12.4・§12.5.
- Berloff, P. S., & McWilliams, J. C. (2002). Material transport in oceanic gyres. Part II: Hierarchy of stochastic models.
  *Journal of Physical Oceanography*, 32(3), 797–830. https://doi.org/10.1175/1520-0485(2002)032<0797:MTIOGP>2.0.CO;2 —
  書誌のみ。 — 引用箇所: `docs/p7-seafaring.md` §12.2.
- Bridson, R., Hourihan, J., & Nordenstam, M. (2007). Curl-noise for procedural fluid flow. *ACM Transactions on Graphics*,
  26(3), 46. https://doi.org/10.1145/1276377.1276435 （Crossref の著者名は "Houriham"、論文の表記は Hourihan。同じ論文の
  SIGGRAPH 2007 papers 版は 10.1145/1275808.1276435）— 全文（著者の公開 PDF）、§2.1 式 2、§2.2、§2.4 式 3・4。 — 引用箇所:
  `docs/p7-seafaring.md` §15; `src/eranshahr/ocean/curlnoise.py`.
- Gillespie, D. T. (1996). Exact numerical simulation of the Ornstein-Uhlenbeck process and its integral. *Physical Review E*,
  54(2), 2084–2091. https://doi.org/10.1103/PhysRevE.54.2084 — 全文（Zenodo 1233795）、Eq. 3.5。 — 引用箇所:
  `docs/p7-seafaring.md` §12.3; `src/eranshahr/ocean/drift.py`（`OUStep`）.
- Griffa, A. (1996). Applications of stochastic particle models to oceanographic problems. In R. J. Adler, P. Müller &
  B. L. Rozovskii (eds.), *Stochastic Modelling in Physical Oceanography* (pp. 113–140). Birkhäuser.
  https://doi.org/10.1007/978-1-4612-2430-3_5 — 書誌のみ。 — 引用箇所: `docs/p7-seafaring.md` §12.2.
- LaCasce, J. H. (2008). Statistics from Lagrangian observations. *Progress in Oceanography*, 77(1), 1–29.
  https://doi.org/10.1016/j.pocean.2008.02.002 — 書誌のみ。 — 引用箇所: `docs/p7-seafaring.md` §12.2.
- Oh, I. S., Zhurbas, V., & Park, W. (2000). Estimating horizontal diffusivity in the East Sea (Sea of Japan) and the
  northwest Pacific from satellite-tracked drifter data. *Journal of Geophysical Research: Oceans*, 105(C3), 6483–6492.
  https://doi.org/10.1029/2000JC900002 — 要旨（全文は読めない）。 — 引用箇所: `docs/p7-seafaring.md` §10.2・§12.2・§12.5・§15.
- Perlin, K. (2002). Improving noise. *ACM Transactions on Graphics*, 21(3), 681–682. https://doi.org/10.1145/566654.566636
  （SIGGRAPH 2002 の号）— 全文（著者の公開 PDF、2 頁）、§2・§3。 — 引用箇所: `docs/p7-seafaring.md` §15;
  `src/eranshahr/ocean/curlnoise.py`.
- Taylor, G. I. (1922). Diffusion by continuous movements. *Proceedings of the London Mathematical Society*, s2-20(1),
  196–212. https://doi.org/10.1112/plms/s2-20.1.196 （Crossref の発行年は 1922、通称 Taylor 1921）— 書誌のみ。 — 引用箇所:
  `docs/p7-seafaring.md` §12.2・§12.3; `src/eranshahr/ocean/drift.py`.
- Thomson, D. J. (1987). Criteria for the selection of stochastic models of particle trajectories in turbulent flows.
  *Journal of Fluid Mechanics*, 180, 529–556. https://doi.org/10.1017/S0022112087001940 — 書誌のみ（**要確認**）。 — 引用箇所:
  `docs/p7-seafaring.md` §12.2; `src/eranshahr/ocean/drift.py`.
- Yang, Y. J., Jan, S., Chang, M.-H., Wang, J., Mensah, V., Kuo, T.-H., et al. (2015). Mean structure and fluctuations of the
  Kuroshio east of Taiwan from in situ and remote observations. *Oceanography*, 28(4), 74–83.
  https://doi.org/10.5670/oceanog.2015.83 — 全文。 — 引用箇所: `docs/p7-seafaring.md` §12.2・§12.4・§12.5.
- Zhurbas, V., & Oh, I. S. (2003). Lateral diffusivity and Lagrangian scales in the Pacific Ocean as derived from drifter
  data. *Journal of Geophysical Research: Oceans*, 108(C5). https://doi.org/10.1029/2002JC001596 — 要旨。 — 引用箇所:
  `docs/p7-seafaring.md` §12.2・§12.5.

## ソフトウェア（主要ライブラリ）

ライセンスの区分が設計に関わるもの（`docs/requirements.md` §7、`docs/plan.md:33, 43`）。本体は MIT、`plugins/eranshahr-gmsh` は
GPL-3.0-or-later（`README.md:20`、`plugins/eranshahr-gmsh/pyproject.toml`）。版は `uv.lock` のもの。

- Geuzaine, C., & Remacle, J.-F. (2009). Gmsh: a 3-D finite element mesh generator with built-in pre- and post-processing
  facilities. *International Journal for Numerical Methods in Engineering*, 79(11), 1309–1331. https://doi.org/10.1002/nme.2579
  （https://gmsh.info/ ）— gmsh ≥ 4.13（lock 4.15.2）、**GPL**。本体は import しない（`tests/test_license_boundary.py`）。
  — 引用箇所: `docs/requirements.md:202`; `docs/p2-contracts.md:193–218`; `plugins/eranshahr-gmsh/pyproject.toml`.
- Gillies, S., van der Wel, C., Van den Bossche, J., Taves, M. W., Arnott, J., Ward, B. C., et al. Shapely. Zenodo.
  https://doi.org/10.5281/zenodo.5597138 （概念 DOI。lock 2.2.0）— BSD-3-Clause。
  — 引用箇所: `pyproject.toml`; `docs/p2-contracts.md:173, 578`; `docs/requirements.md:148`.
- Gustafsson, T., & McBain, G. D. (2020). scikit-fem: A Python package for finite element assembly. *Journal of Open Source
  Software*, 5(52), 2369. https://doi.org/10.21105/joss.02369 — lock 12.0.2、BSD。
  — 引用箇所: `src/eranshahr/mesh/assembly.py:1`; `docs/requirements.md:148, 198`; `docs/p2-contracts.md:242`.
- Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., et al. (2020). Array programming with NumPy. *Nature*, 585,
  357–362. https://doi.org/10.1038/s41586-020-2649-2 — lock 2.5.5。 — 引用箇所: `pyproject.toml`.
- Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
  https://doi.org/10.1109/MCSE.2007.55 — 任意の依存（viz）、lock 3.11.2。 — 引用箇所: `pyproject.toml`; `scripts/p3_overview.py`.
- JAX. https://github.com/jax-ml/jax — 任意の依存グループ（jax）、lock 0.12.1。 — 引用箇所: `pyproject.toml`; `experiments/jax_production/`.
- pyarrow (Apache Arrow). https://arrow.apache.org/ — lock 26.0.1。 — 引用箇所: `pyproject.toml`; `docs/requirements.md:148`.
- pyogrio. https://pyogrio.readthedocs.io/ — lock 0.13.0。 — 引用箇所: `pyproject.toml`; `src/eranshahr/data/sources/grwl.py:40`.
- pyproj. https://pyproj4.github.io/pyproj/ — lock 3.8.0。 — 引用箇所: `pyproject.toml`; `docs/requirements.md:148`.
- rasterio. https://rasterio.readthedocs.io/ — lock 1.5.2。 — 引用箇所: `pyproject.toml`.
- Schlömer, N. meshio: Tools for mesh files. Zenodo. https://doi.org/10.5281/zenodo.1173115 （DataCite の版 v5.3.5 は lock と一致）
  — MIT。gmsh 2.2 形式の読み書き。 — 引用箇所: `src/eranshahr/mesh/io.py:27–35`; `docs/requirements.md:148, 205`.
- Shewchuk, J. R. (1996). Triangle: engineering a 2D quality mesh generator and Delaunay triangulator. In *Applied
  Computational Geometry: Towards Geometric Engineering* (LNCS 1148, pp. 203–222). Springer. https://doi.org/10.1007/BFb0014497
  （https://www.cs.cmu.edu/~quake/triangle.html ）— 自由ソフトウェアのライセンスではない（任意のプラグイン候補）。
  — 引用箇所: `docs/requirements.md:203`; `docs/p2-contracts.md:193`.
- Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., et al. (2020). SciPy 1.0: fundamental algorithms for scientific
  computing in Python. *Nature Methods*, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2 — lock 1.18.1、BSD。
  — 引用箇所: `pyproject.toml`; `docs/requirements.md:148`.

### アルゴリズム

- Barry, P. J., & Goldman, R. N. (1988). A recursive evaluation algorithm for a class of Catmull-Rom splines. *ACM SIGGRAPH
  Computer Graphics*, 22(4), 199–204. https://doi.org/10.1145/378456.378511 — 引用箇所: `src/eranshahr/features/spline.py:11`.
- Catmull, E., & Rom, R. (1974). A class of local interpolating splines. In R. E. Barnhill & R. F. Riesenfeld (eds.), *Computer
  Aided Geometric Design* (pp. 317–326). Academic Press. https://doi.org/10.1016/B978-0-12-079050-0.50020-5
  — 引用箇所: `docs/requirements.md:47, 168`; `docs/p2-contracts.md:273`; `src/eranshahr/features/spline.py:1`.
- Douglas, D. H., & Peucker, T. K. (1973). Algorithms for the reduction of the number of points required to represent a
  digitized line or its caricature. *Cartographica*, 10(2), 112–122. https://doi.org/10.3138/FM57-6770-U75U-7727
  — 引用箇所: `docs/p3-data.md:101`; `docs/p6-borders.md:582, 633`.
- Kahn, A. B. (1962). Topological sorting of large networks. *Communications of the ACM*, 5(11), 558–562.
  https://doi.org/10.1145/368996.369025 — 引用箇所: `docs/p2-contracts.md:359`.
- Yuksel, C., Schaefer, S., & Keyser, J. (2011). Parameterization and applications of Catmull–Rom curves. *Computer-Aided
  Design*, 43(7), 747–755. https://doi.org/10.1016/j.cad.2010.08.008 — 引用箇所: `src/eranshahr/features/spline.py:15`.
