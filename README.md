# Backtest Lab

アルゴリズム（Python の `.py`）と OHLCV の CSV を使って、売買戦略を**過去データで**検証するデスクトップツールです。

![見本データで回した結果](docs/screenshot.png)

*付属の見本アルゴ（SMA交差）を、人工の値動き・手数料込みで検証した結果の例。勝てる戦略の例ではありません。*

> **注意**　過去データでの検証用です。将来の成績を保証しません。投資助言ではありません。
> このツールには**実際の売買・APIキー入力・口座連携の機能はありません**。

## できること

- アルゴ `.py` を読み込み、`# PARAM` を付けた変数から入力欄を自動で作る
- BTC の値動きを条件に使うアルゴ（売買する銘柄の CSV ＋ BTC の CSV）
- 先物（レバレッジ）での検証：分離マージン・クロスマージン、倍率、ロスカット、一律の資金調達率
- 単発のバックテスト（成績の指標・資産曲線・最大ドローダウン・売買ポイント・持ちっぱなしとの比較）
- グリッド / ランダムでのパラメータ最適化と、結果の CSV 保存
- チャートの PNG 保存
- AI に渡すための戦略仕様書（Markdown）の作成
- 取引所の**公開API**（APIキー不要）からローソク足を取得して CSV に保存
  （Bybit・Hyperliquid・Gate.io）

## できないこと

- 注文・自動売買・残高の取得・ウォレット接続（そのためのコードは入っていません）
- 取引所データの同梱（データは各自が公開APIから取得するか、手持ちの CSV を使います）

## 必要なもの

- Python 3.10 以上（tkinter 入り。Windows・macOS の公式版には入っています。Linux は `python3-tk` が必要な場合があります）

## インストールと起動

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m app.market.bot_engine_desktop
```

## 使い方

1. 「1. アルゴ選択」で `examples/` の見本（`sma_cross_example.py` など）を選ぶ
2. 「公開データ取得」で取引所・シンボル・足・期間を選んで CSV を保存する（保存するとそのまま読み込まれます）。
   手持ちの CSV があれば「2. CSV選択」でも構いません
3. 左側でパラメータと手数料・利確・損切りなどを調整し、「3. バックテスト実行」
4. 最適化するパラメータにチェックを入れて「4. 最適化実行」

### BTC を条件に使うアルゴ

「SOL を売買するが、BTC が上げているときだけ」のように、BTC の値動きを条件に使うアルゴは、
CSV を2つ読み込みます。

1. 「CSV」に売買する銘柄（例：SOL）の CSV
2. 「BTC（条件用）」に BTC の CSV（足の長さと期間を上の CSV とそろえる）

読み込むと、アルゴに渡る `df` の `open`〜`volume` は売買する銘柄のまま、`btc_open`〜`btc_volume` の列が足されます。
両方の CSV にある時刻の足だけが使われます。売買するのは上の CSV の銘柄だけです。
見本は `examples/btc_filter_example.py` です。
アルゴの先頭に `REQUIRED_DATA_MODE = "dual_csv"` か、`REQUIRED_COLUMNS` に `"btc_close"` があるのに BTC の CSV を読み込んでいないと、実行の前に止まります。
BTC の条件を外すときは「外す」を押します。

### レバレッジ（先物）

左の「STEP 2 バックテスト設定」の「マージン」で、現物か先物（分離マージン・クロスマージン）を選びます。
先物では「レバレッジ倍率」と「資金調達率 (%/8h)」も使われ、ロスカットも計算します（バックテストと最適化の両方）。
アルゴの `algo_info` に `"recommended_backtest_mode": "leveraged"` があると、読み込んだときに
`recommended_margin_mode`・`recommended_leverage` の値へ合わせます。その後に手で変えた値は、次にアルゴを読み込むまで残ります。
資金調達料は入力した一律の率で計算します（取引所の実際の履歴は使いません）。

### CSV の形

`time, open, high, low, close, volume` の列を持つ CSV です（`time` は足の開始時刻）。
公開データ取得で保存した CSV は日本時間（JST）のタイムゾーンなしで書かれます。

### アルゴの書き方

`examples/` を見本にしてください。最低限必要なのは次の1つだけです。

```python
def generate_signals(df, params):
    # df: 時系列昇順の OHLCV（pandas.DataFrame）
    # 戻り値: 1=買い / -1=売り / 0=なし の pandas.Series
    ...
```

画面に入力欄を出したい変数には、行末に `# PARAM` を付けます。

```python
FAST_PERIOD = 20   # PARAM int min=5 max=100 step=1 label=短期SMA期間
DIRECTION = "long" # PARAM options=long,short,both label=売買方向
```

## 安全上の注意

- **読み込んだアルゴ `.py` は Python のコードとしてそのまま実行されます。**
  他人から受け取った `.py` は、中身を読んで理解してから読み込んでください。
- 公開APIは国や地域によって届かない場合があります。届かない時は別の取引所を選ぶか、手持ちの CSV を使ってください。
- 公開APIには取得の回数制限があります。短い足で長い期間を取ると時間がかかります。

## 設定ファイル

チャートの保存先などの設定はホームフォルダの `.backtest_lab/config.json` に保存されます。

## 検証の限界

- OHLCV だけでは足の中の値動きの順番が分からないため、同じ足で利確と損切りの両方に届いた場合などは近似になります。
- 最適化で一番良かった設定は、過去に合わせすぎている（過学習）ことがよくあります。
  期間を分けて確かめる、手数料を厳しめにする、などをしてから判断してください。

## テスト

利確・損切りの約定値、手数料、売りの扱い、期間終了時の決済、過学習の指標、BTC の CSV の重ね方、レバレッジの倍率とロスカットを、手で計算できる小さなデータで確かめています。

```powershell
python -m unittest discover -s tests -v
```

## ライセンス

MIT License（`LICENSE` を参照）
