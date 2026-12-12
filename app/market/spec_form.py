"""アルゴ仕様書フォームの定義とプロンプト生成（GUI非依存）。

Streamlit 版（bot_lab_ui.py の STEP1「仕様書フォームでAIに作ってもらう」）
と同じ項目・同じ選択肢を、データとして持つ。UIの組み立ては desktop 側、
「何を聞くか」と「どう文章にするか」はここ、という分担にしている。

Streamlit 側は 1,000 行超の st.* 呼び出しで同じことをしているが、
`import streamlit` を含むためデスクトップからは読めない。項目を足すときは
両方を揃えること。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from app.market.bot_engine_contract import (
    BOT_ENGINE_CONTRACT_VERSION,
    prompt_contract_lines,
)

SPEC_UI_VERSION = "desktop-2026-08-12-r5"

# 「AIに判定してもらう」を選んだ項目は、値を埋めずAIへ委ねる。
AI_DECIDE = "AIに判定してもらう"

# 仕様書全体の埋め方。項目ごとの AI_DECIDE より上位の設定。
FILL_MANUAL = "手動で入力"
FILL_PER_FIELD = "項目ごとにAIに判定してもらう"
FILL_ALL_AI = "すべてAIに判定してもらう"
FILL_MODES = [FILL_MANUAL, FILL_PER_FIELD, FILL_ALL_AI]

FieldKind = Literal["text", "multiline", "choice", "number", "bool"]


@dataclass
class SpecField:
    """仕様書の1項目。"""

    key: str
    label: str
    kind: FieldKind = "text"
    options: list[str] = field(default_factory=list)
    default: str = ""
    placeholder: str = ""
    hint: str = ""
    # この項目を出す条件。{他キー: [その値のときだけ表示]}
    show_when: dict[str, list[str]] = field(default_factory=dict)
    required: bool = False

    def visible(self, values: dict[str, Any]) -> bool:
        for other, allowed in self.show_when.items():
            if _effective(values, other) not in allowed:
                return False
        return True


@dataclass
class SpecSection:
    key: str
    number: str
    title: str
    fields: list[SpecField]

    def visible_fields(self, values: dict[str, Any]) -> list[SpecField]:
        return [f for f in self.fields if f.visible(values)]

    def is_done(self, values: dict[str, Any]) -> bool:
        """必須が埋まっていれば完了。必須が無い節は何か入っていれば完了。"""
        shown = self.visible_fields(values)
        required = [f for f in shown if f.required]
        if required:
            return all(str(values.get(f.key, "")).strip() for f in required)
        return any(str(values.get(f.key, "")).strip() for f in shown)


# ──────────────────────────────────────────────────────────
#  選択肢（Streamlit 側と同じ並び・同じ文言）
# ──────────────────────────────────────────────────────────
FILENAME_MODES = ["手動入力", "戦略名からAIが自動生成", AI_DECIDE]
NAME_MODES = ["手動入力", AI_DECIDE]

# 「決め方」でAIに委ねたとき、AIへ渡す一覧に出す名前。
# 「ファイル名の決め方」ではなく「ファイル名」と書きたいので対応表を持つ。
MODE_DELEGATES = {
    "filename_mode": ("① ファイル名", "手動入力"),
    "strategy_name_mode": ("① 戦略名", "手動入力"),
}

TRADE_FORMS = [AI_DECIDE, "現物", "先物", "現物ペア運用"]
SIDE_MODES = [
    AI_DECIDE,
    "現物の買いエントリーのみ（決済売りあり）",
    "現物の買い/売り（空売りなし）",
    "ロングのみ",
    "ショートのみ",
    "ロング・ショート両方",
]
POSITION_STRUCTURES = [AI_DECIDE, "単一ポジション"]
RUN_CONTEXTS = [AI_DECIDE, "CSVバックテスト", "リアルタイム検証", "両対応"]
LEVERAGES = ["1x", "2x", "3x", "5x", "7x", "10x", "15x", "20x", "25x"]
MARGIN_MODES = ["分離マージン", "クロスマージン"]
TIMEFRAMES = [AI_DECIDE, "1分", "5分", "15分", "30分", "1時間", "4時間", "日足"]
STRATEGY_TYPES = [
    AI_DECIDE, "トレンドフォロー", "平均回帰", "ブレイクアウト", "モメンタム",
    "押し目買い・戻り売り", "スキャルピング", "スイング", "グリッド",
    "マーケットメイク", "アービトラージ", "ペアトレード", "ファンディング活用",
    "資産ローテーション", "イベントドリブン", "ボラティリティ活用",
    "その他",
]
EXIT_MODES = [
    "TP/SL のみ",
    "シグナル決済のみ",
    "TP/SL OR シグナル（先に来た方）",
    "TP/SL AND シグナル（両方満たして決済）",
    "段階利確（複数TPで分割決済）",
]
GOAL_KINDS = ["設定しない", "期間×リターン", "期間×最終資産額", "枚数目標", "自由記述"]
DATA_PROFILES = [
    AI_DECIDE,
    "標準OHLCV",
    "OHLCV＋売買代金・約定数",
    "価格＋デリバティブ履歴（OI・Funding・LS比）",
    "取引所間比較",
    "カスタムCSV列",
]
EXECUTION_MODES = [
    AI_DECIDE,
    "通常（単一資産）",
    "先物レバレッジ",
    "ペアトレード（2資産）",
    "マルチ資産循環（N資産）",
    "ポートフォリオ",
]
ALGO_ENTRYPOINTS = [AI_DECIDE, "generate_signals", "generate_portfolio"]
MISSING_DATA_POLICIES = [
    "必須列がなければ停止（推奨）",
    "代替列グループから選ぶ",
    "任意列だけフォールバックを使う",
]

_PAIR = ["現物ペア運用"]
_LEVERAGED = ["先物"]
_STAGED = ["段階利確（複数TPで分割決済）"]
_HAS_TPSL = [
    "TP/SL のみ",
    "TP/SL OR シグナル（先に来た方）",
    "TP/SL AND シグナル（両方満たして決済）",
]
_HAS_SIGNAL = [
    "シグナル決済のみ",
    "TP/SL OR シグナル（先に来た方）",
    "TP/SL AND シグナル（両方満たして決済）",
]


def _exit_fields(
    prefix: str,
    label_prefix: str,
    mode_key: str,
    structure_values: list[str],
) -> list[SpecField]:
    """ポジション構造と決済方式に応じて出す出口項目。

    mode_key 自体が別のポジション構造では非表示になるため、子項目にも
    構造条件を引き継ぐ。隠れた親の既定値だけで別構造の TP/SL が表示・
    プロンプト出力されることを防ぐ。
    """

    def shown_for(modes: list[str]) -> dict[str, list[str]]:
        return {
            "position_structure": structure_values,
            mode_key: modes,
        }

    return [
        SpecField(f"{prefix}_tp", f"{label_prefix}利確 (%)", "text", default="3.0",
                  show_when=shown_for(_HAS_TPSL)),
        SpecField(f"{prefix}_sl", f"{label_prefix}損切り (%)", "text", default="2.0",
                  show_when=shown_for(_HAS_TPSL)),
        SpecField(f"{prefix}_signal", f"{label_prefix}シグナル決済条件", "multiline",
                  placeholder="例: RSIが70を超えたら決済",
                  show_when=shown_for(_HAS_SIGNAL)),
        SpecField(f"{prefix}_tp1", "TP1 (%)", "text", default="2.0",
                  show_when=shown_for(_STAGED)),
        SpecField(f"{prefix}_ratio1", "TP1で決済する比率 (%)", "text", default="50",
                  show_when=shown_for(_STAGED)),
        SpecField(f"{prefix}_tp2", "TP2 (%)", "text", default="4.0",
                  show_when=shown_for(_STAGED)),
        SpecField(f"{prefix}_ratio2", "TP2で決済する比率 (%)", "text", default="30",
                  show_when=shown_for(_STAGED)),
        SpecField(f"{prefix}_tp3", "TP3 (%)", "text", default="6.0",
                  show_when=shown_for(_STAGED)),
        SpecField(f"{prefix}_staged_sl", "SL (%)", "text", default="2.0",
                  show_when=shown_for(_STAGED)),
    ]


SPEC_SECTIONS: list[SpecSection] = [
    SpecSection("basic", "①", "基本設定（ファイル名・戦略名・取引の前提）", [
        # 「決め方」は AI に委ねる選択肢そのものなので、手動で埋めるときは出さない。
        SpecField("filename_mode", "ファイル名の決め方", "choice",
                  FILENAME_MODES, FILENAME_MODES[0],
                  show_when={"fill_mode": [FILL_PER_FIELD]}),
        SpecField("filename", "ファイル名", "text", default="new_strategy.py",
                  placeholder="my_strategy.py", required=True,
                  show_when={"filename_mode": ["手動入力"]}),
        SpecField("strategy_name_mode", "戦略名の決め方", "choice",
                  NAME_MODES, NAME_MODES[0],
                  show_when={"fill_mode": [FILL_PER_FIELD]}),
        SpecField("strategy_name", "戦略名", "text", required=True,
                  placeholder="例: RSI逆張り + トレンドフィルタ",
                  show_when={"strategy_name_mode": ["手動入力"]}),
        SpecField("strategy_type", "戦略タイプ", "choice", STRATEGY_TYPES, AI_DECIDE),
        SpecField("trade_form", "取引形態", "choice", TRADE_FORMS, AI_DECIDE),
        SpecField("side_mode", "売買モード", "choice", SIDE_MODES, AI_DECIDE),
        SpecField("position_structure", "ポジション構造", "choice",
                  POSITION_STRUCTURES, AI_DECIDE),
        SpecField("run_context", "実行・検証コンテキスト", "choice", RUN_CONTEXTS, AI_DECIDE),
        SpecField("use_leverage", "レバレッジを使用する（先物）", "bool",
                  show_when={"trade_form": _LEVERAGED}),
        SpecField("leverage", "レバレッジ倍率", "choice", LEVERAGES, "3x",
                  show_when={"trade_form": _LEVERAGED}),
        SpecField("margin_mode", "マージンモード", "choice", MARGIN_MODES, "分離マージン",
                  show_when={"trade_form": _LEVERAGED}),
        SpecField("fee_rate", "手数料率（テイカー %）", "text", default="0.055"),
        SpecField("funding_rate", "想定FR（%/8h）", "text", default="0.01",
                  show_when={"trade_form": _LEVERAGED}),
    ]),

    SpecSection("overview", "②", "戦略概要・対象銘柄・推奨足", [
        SpecField("overview", "戦略概要", "multiline", required=True,
                  placeholder="この戦略が何を狙うのかを2〜3行で",
                  hint="AIはここを最も参考にします。狙いを具体的に書くほど精度が上がります。"),
        SpecField("symbols", "対象銘柄", "text", default="BTCUSDT",
                  placeholder="BTCUSDT / 複数ならカンマ区切り",
                  show_when={"position_structure": [AI_DECIDE, "単一ポジション"]}),
        SpecField("timeframe", "推奨足", "choice", TIMEFRAMES, AI_DECIDE),
    ]),

    SpecSection("data", "③", "BOT Engine実行モード・入力CSV列契約", [
        SpecField("engine_mode", "PC実行モード", "choice", EXECUTION_MODES, AI_DECIDE),
        SpecField("algo_entrypoint", "アルゴの入口関数", "choice", ALGO_ENTRYPOINTS,
                  "generate_signals"),
        SpecField("data_profile", "データプロファイル", "choice", DATA_PROFILES, AI_DECIDE),
        SpecField("required_columns", "必須列（カンマ区切り）", "text",
                  default="open, high, low, close, volume", required=True,
                  hint="完全一致で必要な列。無ければ実行前に停止します。"),
        SpecField("required_column_groups", "代替可能な必須列グループ", "multiline",
                  placeholder=(
                      "例: open_interest: open_interest | open_interest_base | open_interest_quote\n"
                      "turnover: turnover | turnover_quote"
                  ),
                  hint="各行は『用途: 候補A | 候補B』。候補のどれか1列があれば利用できます。"),
        SpecField("optional_columns", "任意列（カンマ区切り）", "multiline",
                  placeholder="turnover, trade_count, funding_rate, long_short_ratio"),
        SpecField("missing_data_policy", "列不足・NaN時の方針", "choice",
                  MISSING_DATA_POLICIES, MISSING_DATA_POLICIES[0]),
    ]),

    SpecSection("entry", "④", "エントリー条件", [
        SpecField("entry", "エントリー条件", "multiline", required=True,
                  placeholder="例: RSI(14)が30を下回り、直近20本の安値を更新していないとき",
                  hint="使う指標・期間・しきい値まで書くと、そのまま実装されます。",
                  show_when={"position_structure": [AI_DECIDE, "単一ポジション"]}),
    ]),

    SpecSection("exit", "⑤", "出口条件", [
        SpecField("exit_mode", "決済方式", "choice", EXIT_MODES, EXIT_MODES[0],
                  show_when={"position_structure": [AI_DECIDE, "単一ポジション"]}),
        *[f for f in _exit_fields(
            "solo",
            "",
            "exit_mode",
            [AI_DECIDE, "単一ポジション"],
        )],
    ]),

    SpecSection("money", "⑥", "資金管理", [
        SpecField("position_size", "ポジションサイズ（資産の %）", "text", default="10"),
        SpecField("initial_capital", "初期資産（USDT）", "text", default="10000"),
        SpecField("goal_kind", "目標の種類", "choice", GOAL_KINDS, "設定しない"),
        SpecField("goal_period", "運用期間", "text", placeholder="例: 6か月",
                  show_when={"goal_kind": ["期間×リターン", "期間×最終資産額"]}),
        SpecField("goal_return", "目標リターン", "text", placeholder="例: +30%",
                  show_when={"goal_kind": ["期間×リターン"]}),
        SpecField("goal_final", "目標最終資産", "text", placeholder="例: 15000 USDT",
                  show_when={"goal_kind": ["期間×最終資産額"]}),
        SpecField("goal_symbol", "対象銘柄", "text", placeholder="例: BTC",
                  show_when={"goal_kind": ["枚数目標"]}),
        SpecField("goal_now_qty", "現在枚数", "text",
                  show_when={"goal_kind": ["枚数目標"]}),
        SpecField("goal_target_qty", "目標枚数", "text",
                  show_when={"goal_kind": ["枚数目標"]}),
        SpecField("goal_free", "目標を自由に記述", "multiline",
                  show_when={"goal_kind": ["自由記述"]}),
    ]),

    SpecSection("extra", "⑦", "補足・追加指示（任意）", [
        SpecField("extra", "追加で伝えたいこと", "multiline",
                  placeholder="使ってほしくないもの、守ってほしい形式など"),
    ]),
]


# ──────────────────────────────────────────────────────────
#  節より上に置く、仕様書全体の設定
# ──────────────────────────────────────────────────────────
TOP_FIELDS: list[SpecField] = [
    SpecField("fill_mode", "仕様書の埋め方", "choice", FILL_MODES, FILL_PER_FIELD),
    SpecField("overall_image", "全体のイメージ", "multiline", required=True,
              show_when={"fill_mode": [FILL_ALL_AI]},
              placeholder=(
                  "やりたいことを普通の文章で書いてください。\n"
                  "例）BTCの4時間足で、下げ切ったところを拾って戻りで利確したい。"
                  "含み損は引きずりたくないので損切りは浅め。レバは2倍まで。"),
              hint="ここに書いた内容をAIが読み解いて、各項目をすべて決めます。"),
]


def all_fields() -> list[SpecField]:
    return list(TOP_FIELDS) + [f for s in SPEC_SECTIONS for f in s.fields]


def is_all_ai(values: dict[str, Any]) -> bool:
    """「すべてAIに判定してもらう」か。節の入力は使わない。"""
    return _effective(values, "fill_mode") == FILL_ALL_AI


def is_manual(values: dict[str, Any]) -> bool:
    """「手動で入力」か。項目ごとの「AIに判定してもらう」は出さない。"""
    return _effective(values, "fill_mode") == FILL_MANUAL


def options_for(spec_field: SpecField, values: dict[str, Any]) -> list[str]:
    """今の埋め方で選べる選択肢。手動のときは AI 委任を伏せる。"""
    if not spec_field.options:
        return []
    if is_manual(values):
        return [o for o in spec_field.options if o != AI_DECIDE] or list(spec_field.options)
    return list(spec_field.options)


_FIELD_CACHE: dict[str, SpecField] | None = None


def _effective(values: dict[str, Any], key: str) -> str:
    """表示条件の判定に使う値。

    空のとき、および欄自体が隠れているときは既定値として扱う。
    - 空を偽扱いにすると、値が欠けた古い保存データで必須の欄が黙って隠れ、
      「入力できないのに未入力」という詰みが起きる。
    - 隠れた欄の値を効かせると、「手動で入力」に切り替えたのに、前に選んだ
      「ファイル名の決め方: AIに判定してもらう」が残ってファイル名欄が
      出てこない、といった取り残しが起きる。
    """
    global _FIELD_CACHE
    if _FIELD_CACHE is None:
        _FIELD_CACHE = {f.key: f for f in all_fields()}
    spec_field = _FIELD_CACHE.get(key)
    if spec_field is None:
        return str(values.get(key, "")).strip()
    if not spec_field.visible(values):
        return spec_field.default
    return str(values.get(key, "")).strip() or spec_field.default


def section_progress(values: dict[str, Any]) -> tuple[int, int]:
    total = len(SPEC_SECTIONS)
    if is_all_ai(values):
        # 節は使わない。埋めるものは「全体のイメージ」ひとつだけ。
        return (total if str(values.get("overall_image", "")).strip() else 0), total
    done = sum(1 for s in SPEC_SECTIONS if s.is_done(values))
    return done, total


def default_values() -> dict[str, str]:
    return {f.key: f.default for f in all_fields()}


def missing_required(values: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for f in TOP_FIELDS:
        if f.required and f.visible(values) and not str(values.get(f.key, "")).strip():
            out.append(f.label)
    if is_all_ai(values):
        return out
    for section in SPEC_SECTIONS:
        for f in section.visible_fields(values):
            if f.required and not str(values.get(f.key, "")).strip():
                out.append(f"{section.number} {f.label}")
    return out


# ──────────────────────────────────────────────────────────
#  分類（ツリーマップ用）
# ──────────────────────────────────────────────────────────
def classify(values: dict[str, Any]) -> dict[str, str]:
    """入力から現在位置を推定する。未入力・AI判定は「未定」。"""
    def pick(key: str, fallback: str = "未定") -> str:
        raw = str(values.get(key, "")).strip()
        return fallback if not raw or raw == AI_DECIDE else raw

    structure = pick("position_structure")
    trade = pick("trade_form")
    side = pick("side_mode")
    context = pick("run_context", "CSVバックテスト")

    if structure == "単一ポジション":
        position = "単一資産"
    else:
        position = "未定"

    if "両方" in side:
        direction = "Long / Short"
    elif "ショート" in side:
        direction = "Short"
    elif side == "未定":
        direction = "未定"
    else:
        direction = "Long"

    return {
        "実行軸": context,
        "市場": trade,
        "ポジション": position,
        "方向": direction,
        "戦略タイプ": pick("strategy_type"),
        "推奨足": pick("timeframe"),
    }


def breadcrumb(values: dict[str, Any]) -> str:
    tags = classify(values)
    return " > ".join([tags["実行軸"], tags["ポジション"], tags["方向"]])


# ──────────────────────────────────────────────────────────
#  プロンプト生成
# ──────────────────────────────────────────────────────────
def _all_ai_body(values: dict[str, Any]) -> list[str]:
    """「すべてAIに判定してもらう」ときの本文。

    項目を並べる代わりに、書いてもらったイメージを渡して仕様から起こさせる。
    何を決めるべきかは列挙しておく。列挙しないと、TP/SL や資金管理のような
    書き忘れやすいところが素通りする。
    """
    image = str(values.get("overall_image", "")).strip()
    lines = ["## やりたいこと（利用者の言葉のまま）"]
    lines.extend(image.splitlines() if image else ["（未記入）"])
    lines += [
        "",
        "## お願い",
        "上の文章を読み解いて、仕様を組み立てるところからやってください。",
        "少なくとも次は決めて、決めた内容と理由をコード冒頭のコメントに残してください。",
    ]
    for section in SPEC_SECTIONS:
        lines.append(f"- {section.number} {section.title}")
    lines += [
        "",
        "書かれていないことは、狙いに合う無難な値で補ってください。"
        "読み取れない前提を勝手に足した場合は、その旨もコメントに残してください。",
        "",
        "## 出力",
        "- 戦略名: 内容に合うものを付けてください",
        "- ファイル名: 戦略名に合わせてください（snake_case + .py）",
        "- コード全文を1つのコードブロックで出してください。",
    ]
    return lines


def market_history_usage_lines() -> list[str]:
    """AI仕様書へ共通で差し込む市場履歴列の利用ルール。"""
    return [
        "## 価格・デリバティブ履歴カラム",
        "- 通常の価格列は `open`, `high`, `low`, `close`, `volume` です。",
        "- 選択CSVに含まれる追加列は削除せずアルゴへ渡します。単一資産では元の小文字列名、"
        "複数資産では `<symbol>_<column>` で全列を参照でき、基準・売買対象資産は接頭辞なしでも参照できます。",
        "- 価格CSVで利用例の多い追加列は `turnover`, `turnover_quote`, `volume_base`, "
        "`volume_native`, `trade_count`, `mark_price`, `interval_hours` です。実CSVに存在する列だけを使ってください。",
        "- 対応する履歴CSVがある場合、ローダーが `open_interest`, "
        "`open_interest_change_pct`, `funding_rate`, `funding_rate_pct`, "
        "`long_ratio`, `short_ratio`, `long_short_ratio` を自動追加します。",
        "- OIの詳細単位が必要なら `open_interest_base`, `open_interest_quote`, "
        "`open_interest_native` を使用してください。",
        "- 補助履歴CSVの生列は衝突を避けて `oi_*`, `funding_*`, `ratio_*`, "
        "`candle_*` として全列を渡します。`source_symbol`, `open_interest_unit`, "
        "`scope`, `mark_price`, `interval_hours`, `trade_count`, `turnover_quote` も利用できます。",
        "- 参照取引所の生列は `bybit_oi_*`, `bybit_funding_*`, `bybit_ratio_*`, "
        "`bybit_candle_*` と `hyperliquid_*` の同形式で利用できます。",
        "- 複数資産では `<symbol>_open_interest` のような接頭辞付き履歴列も使えます。",
        "- `funding_rate` は小数率（0.0001 = 0.01%）、`funding_rate_pct` は%値です。",
        "- 履歴がない取引所・期間では列または値が欠けるため、列の存在確認とNaN処理を入れてください。",
        "- 取引所間比較ではない通常アルゴリズムでは、未接頭辞の履歴列はBybitを主、"
        "Hyperliquidを欠損時の補助として自動選択します。",
        "- 両市場を明示的に確認する場合は `bybit_open_interest`, `bybit_funding_rate`, "
        "`bybit_long_short_ratio`, `bybit_close`, `bybit_volume` と "
        "`hyperliquid_open_interest`, `hyperliquid_funding_rate`, "
        "`hyperliquid_close`, `hyperliquid_volume` を使用できます。",
        "- 先読み禁止: `shift(-1)`, 後方からの `bfill`, centered window は使わず、現在足までに確定した値だけでシグナルを作ってください。",
        f"- 列要件はBOT Engine契約 `{BOT_ENGINE_CONTRACT_VERSION}` の `REQUIRED_COLUMNS` / "
        "`REQUIRED_COLUMN_GROUPS` / `OPTIONAL_COLUMNS` とコード中の実参照を一致させてください。",
        "",
    ]

def build_prompt(values: dict[str, Any]) -> str:
    """AIに渡す仕様書を組み立てる。

    「AIに判定してもらう」の項目は値を書かず、判定を委ねる旨だけ残す。
    空欄で埋めるとAIが「指定なし＝不要」と受け取ってしまうため。
    """
    lines: list[str] = [
        "以下の仕様で、BOT Engine Desktop から読める取引アルゴリズムの .py を書いてください。",
        "",
        "## 守ってほしい形式",
        "- 調整したい値は `# PARAM <型> min=... max=... step=...` を付けて外出しする",
        "- BOT Engine Desktop / Bot Lab がそのまま読み込める形にする",
        "- 不要な外部依存や複雑な副作用は避ける",
        "- 可読性と保守性を重視する",
        "",
    ]

    lines.extend(prompt_contract_lines(
        str(values.get("algo_entrypoint", "generate_signals"))
    ))
    lines.extend(market_history_usage_lines())

    if is_all_ai(values):
        return "\n".join(lines + _all_ai_body(values))

    manual = is_manual(values)
    ai_items: list[str] = []
    for section in SPEC_SECTIONS:
        shown = section.visible_fields(values)
        rows: list[str] = []
        for f in shown:
            raw = str(values.get(f.key, "")).strip()
            # 「〜の決め方」は、手動以外ならその対象そのものをAIへ委ねる。
            # 「ファイル名の決め方: AIに判定してもらう」と書くより、
            # 「ファイル名」を委任一覧へ入れた方がAIに伝わる。
            if f.key in MODE_DELEGATES:
                label, manual_choice = MODE_DELEGATES[f.key]
                if raw and raw != manual_choice:
                    note = f"{label}（{raw}）" if raw != AI_DECIDE else label
                    ai_items.append(note)
                continue
            if f.kind == "bool":
                if raw in ("1", "True", "true"):
                    rows.append(f"- {f.label}: はい")
                continue
            if not raw:
                continue
            if raw == AI_DECIDE:
                # 手動で埋める設定なら委任しない。選択肢から外した後も残る
                # 古い値を、指定として書き出さないための保険。
                if not manual:
                    ai_items.append(f"{section.number} {f.label}")
                continue
            if "\n" in raw:
                body = "\n".join(f"    {ln}" for ln in raw.splitlines())
                rows.append(f"- {f.label}:\n{body}")
            else:
                rows.append(f"- {f.label}: {raw}")
        if rows:
            lines.append(f"## {section.number} {section.title}")
            lines.extend(rows)
            lines.append("")

    tags = classify(values)
    lines.append("## 分類（入力からの推定）")
    lines.append("- " + " / ".join(f"{k}: {v}" for k, v in tags.items()))
    lines.append("")

    if ai_items:
        lines.append("## あなた（AI）に判断を任せる項目")
        lines.append("以下は指定していません。戦略の狙いに合うものを選び、"
                     "選んだ理由をコード冒頭のコメントに残してください。")
        lines.extend(f"- {item}" for item in ai_items)
        lines.append("")

    lines.append("## 出力")
    mode = _effective(values, "filename_mode")
    filename = str(values.get("filename", "")).strip()
    if mode == "戦略名からAIが自動生成":
        lines.append("- ファイル名: 戦略名から適切なものを付けてください（snake_case + .py）")
    elif mode == AI_DECIDE or not filename:
        lines.append("- ファイル名: 内容に合うものを付けてください（snake_case + .py）")
    else:
        lines.append(f"- ファイル名: `{filename}`")
    lines.append("- コード全文を1つのコードブロックで出してください。")
    return "\n".join(lines)
