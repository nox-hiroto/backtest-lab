"""BOT Engine と生成アルゴの共有データ契約。

プロンプト、静的メタデータ検出、実行直前検証が同じ列ルールを使うための
GUI 非依存モジュール。既存アルゴは宣言なしでも動作し、新しく生成する
アルゴは REQUIRED_COLUMNS / REQUIRED_COLUMN_GROUPS で前提を明示できる。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Mapping


BOT_ENGINE_CONTRACT_VERSION = "2026.08"
BASE_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
MARKET_HISTORY_COLUMNS = (
    "open_interest",
    "open_interest_base",
    "open_interest_quote",
    "open_interest_native",
    "open_interest_change_pct",
    "funding_rate",
    "funding_rate_pct",
    "long_ratio",
    "short_ratio",
    "long_short_ratio",
)


_EXECUTION_CONTRACT_NAMES = {
    "REQUIRED_EXECUTION_ENGINE",
    "REQUIRED_ENTRY_ORDER_TYPE",
}
_SUPPORTED_REQUIRED_EXECUTION_ENGINES = {"order_engine_v2", "group_execution"}
_SUPPORTED_REQUIRED_ENTRY_ORDER_TYPES = {
    "market", "limit", "stop_market", "stop_limit",
    "take_market", "take_limit", "scale",
}


def parse_algo_execution_contract(code: str) -> dict[str, str]:
    """Read opt-in execution declarations without executing strategy code.

    Contracts deliberately accept only one top-level literal string assignment
    per declaration.  Dynamic or duplicate declarations are ambiguous at load
    time, so accepting them would make the UI and worker disagree.
    """
    try:
        tree = ast.parse(str(code or "").lstrip("\ufeff"), mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"アルゴのPython構文を解析できません: {exc.msg} (line {exc.lineno})") from exc

    declared: dict[str, str] = {}
    for node in tree.body:
        name = ""
        value_node = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                name = target.id
                value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            value_node = node.value
        if name not in _EXECUTION_CONTRACT_NAMES:
            continue
        if name in declared:
            raise ValueError(f"{name} はトップレベルで1回だけ宣言してください。")
        try:
            value = ast.literal_eval(value_node) if value_node is not None else None
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} は固定の文字列リテラルで宣言してください。") from exc
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} は空でない文字列リテラルで宣言してください。")
        declared[name] = value.strip().lower()

    engine = declared.get("REQUIRED_EXECUTION_ENGINE", "")
    if engine and engine not in _SUPPORTED_REQUIRED_EXECUTION_ENGINES:
        raise ValueError(
            f"未対応の REQUIRED_EXECUTION_ENGINE={engine!r} です。"
            "'order_engine_v2' または 'group_execution' を指定してください。"
        )
    order_type = declared.get("REQUIRED_ENTRY_ORDER_TYPE", "")
    if order_type and order_type not in _SUPPORTED_REQUIRED_ENTRY_ORDER_TYPES:
        raise ValueError(
            f"未対応の REQUIRED_ENTRY_ORDER_TYPE={order_type!r} です。"
        )
    return {
        "execution_engine": engine,
        "entry_order_type": order_type,
    }


def validate_algo_execution_contract(algo_code: str, settings: dict) -> dict[str, str]:
    """Fail closed when the selected executor disagrees with the strategy."""
    contract = parse_algo_execution_contract(algo_code)
    config = dict(settings.get("order_engine_v2_config") or {})
    actual_engine = "order_engine_v2" if bool(config.get("enabled")) else "legacy"
    if config.get("group_enabled"):
        if config.get("enabled"):
            raise ValueError("グループ建玉管理と注文エンジンv2は同時に選択できません。")
        actual_engine = "group_execution"
    required_engine = contract["execution_engine"]
    if required_engine and actual_engine != required_engine:
        raise ValueError(
            "アルゴ実行契約違反: "
            f"REQUIRED_EXECUTION_ENGINE={required_engine!r} ですが、"
            f"現在の実行エンジンは {actual_engine!r} です。"
        )
    actual_order = str(config.get("order_type") or "market").strip().lower()
    if actual_engine == "group_execution" and actual_order != "market":
        raise ValueError("グループ建玉管理の初回注文には market を指定してください。")
    required_order = contract["entry_order_type"]
    if required_order and actual_order != required_order:
        raise ValueError(
            "アルゴ実行契約違反: "
            f"REQUIRED_ENTRY_ORDER_TYPE={required_order!r} ですが、"
            f"現在のEntry注文は {actual_order!r} です。"
        )
    return contract


def defines_entrypoint(code: str, function_name: str) -> bool:
    """コメントやdocstringではなく、module直下の関数定義だけを検出する。"""
    try:
        tree = ast.parse(str(code or "").lstrip("\ufeff"))
    except (SyntaxError, ValueError, TypeError):
        return False
    return any(
        isinstance(node, ast.FunctionDef)
        and node.name == function_name
        for node in tree.body
    )


def _column_list(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        source = value.replace("\n", ",").split(",")
    elif isinstance(value, (list, tuple, set)):
        source = value
    else:
        return ()
    result: list[str] = []
    for item in source:
        name = str(item).strip()
        if name and name not in result:
            result.append(name)
    return tuple(result)


def _column_groups(value: object) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, tuple[str, ...]] = {}
    for raw_label, raw_candidates in value.items():
        label = str(raw_label).strip()
        candidates = _column_list(raw_candidates)
        if label and candidates:
            result[label] = candidates
    return result


@dataclass(frozen=True)
class DataColumnRequirements:
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    groups: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class DataColumnValidation:
    available: tuple[str, ...]
    missing: tuple[str, ...]
    missing_groups: dict[str, tuple[str, ...]]
    optional_missing: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.missing_groups


def requirements_from_mapping(namespace: Mapping[str, Any]) -> DataColumnRequirements:
    """実行namespaceまたは静的に復元したmodule定数から列要件を読む。"""
    algo_info = namespace.get("algo_info")
    info = algo_info if isinstance(algo_info, Mapping) else {}
    required = _column_list(
        namespace.get("REQUIRED_COLUMNS", info.get("required_columns"))
    )
    optional = _column_list(
        namespace.get("OPTIONAL_COLUMNS", info.get("optional_columns"))
    )
    groups = _column_groups(
        namespace.get(
            "REQUIRED_COLUMN_GROUPS",
            info.get("required_column_groups", info.get("column_groups")),
        )
    )
    return DataColumnRequirements(required=required, optional=optional, groups=groups)


def validate_dataframe_columns(
    dataframe: object,
    requirements: DataColumnRequirements,
) -> DataColumnValidation:
    """列名を大文字小文字非依存で照合し、欠落内容を返す。"""
    raw_columns = getattr(dataframe, "columns", ())
    available = tuple(str(column) for column in raw_columns)
    lookup = {name.casefold(): name for name in available}
    missing = tuple(
        name for name in requirements.required if name.casefold() not in lookup
    )
    missing_groups: dict[str, tuple[str, ...]] = {}
    for label, candidates in requirements.groups.items():
        if not any(candidate.casefold() in lookup for candidate in candidates):
            missing_groups[label] = candidates
    optional_missing = tuple(
        name for name in requirements.optional if name.casefold() not in lookup
    )
    return DataColumnValidation(
        available=available,
        missing=missing,
        missing_groups=missing_groups,
        optional_missing=optional_missing,
    )


def require_dataframe_columns(
    dataframe: object,
    namespace: Mapping[str, Any],
) -> DataColumnValidation:
    """宣言済み必須列を検証し、不足時は実行前に分かりやすく停止する。"""
    requirements = requirements_from_mapping(namespace)
    report = validate_dataframe_columns(dataframe, requirements)
    if report.ok:
        return report

    details: list[str] = []
    if report.missing:
        details.append("不足列: " + ", ".join(report.missing))
    for label, candidates in report.missing_groups.items():
        details.append(
            f"代替列グループ `{label}`: " + " / ".join(candidates)
        )
    available = ", ".join(report.available) if report.available else "（列なし）"
    raise ValueError(
        f"BOT Engine CSV列契約 {BOT_ENGINE_CONTRACT_VERSION} を満たしていません。\n"
        + "\n".join(details)
        + f"\n利用可能列: {available}"
    )


def prompt_contract_lines(entrypoint: str = "generate_signals") -> list[str]:
    """PCの仕様書プロンプトへ差し込む実行可能ファイルの共通契約。"""
    requested = str(entrypoint or "generate_signals").strip()
    if requested == "generate_portfolio":
        entrypoint_lines = [
            "- 主入口として `generate_portfolio(df: pd.DataFrame, params: dict) -> dict` を実装する。",
            "- `equity` と `trades` を返す。",
            "- `generate_signals` は補助として必要な場合だけ実装し、portfolioを主処理にする。",
        ]
    elif requested == "AIに判定してもらう":
        entrypoint_lines = [
            "- 実行モードに合わせ、通常型の `generate_signals` またはポートフォリオ型の "
            "`generate_portfolio` のどちらを主入口にするか決め、理由をコメントへ残す。",
        ]
    else:
        entrypoint_lines = [
            "- `generate_signals(df: pd.DataFrame, params: dict) -> pd.Series` を実装し、"
            "indexをdf.indexへ合わせ、値は厳密に `-1 / 0 / 1` だけにする。",
            "- 単一資産のグループ建玉を前提にする戦略は REQUIRED_EXECUTION_ENGINE = 'group_execution' を宣言する。"
            "同方向追加・ナンピン・両建て・分割決済の条件はSTEP 2で設定でき、"
            "戦略からは GROUP_DCA_PCT、GROUP_MAX_ADDS などの # PARAM で上書きできる。",
        ]
    return [
        f"## BOT Engine Desktop互換契約（{BOT_ENGINE_CONTRACT_VERSION}）",
        *entrypoint_lines,
        "- `generate_signals` の `0` は待機であり決済ではない。保有ロングをシグナルで"
        "決済するときは `-1`、保有ショートをシグナルで決済するときは `+1` を返す。"
        "グループ建玉の両建て有効時は逆シグナルも独立グループの新規建てに使う。",
        "- エントリー価格を基準にするストップは、未来参照を使わず、バー順にポジションと"
        "エントリー価格を追跡する状態管理として実装する。",
        "- 関数内では各設定を `params.get(\"NAME\", NAME)` で読み、"
        "トップレベル定数だけを直接参照しない。",
        "- `RECOMMENDED_TIMEFRAME` と `REQUIRED_TIMEFRAME` を同値で定義し、"
        "`REQUIRED_SYMBOLS`, `REQUIRED_DATA_MODE`, `algo_info` も定義する。",
        "- `algo_info` には name/version/author/type/strategy_type/timeframe/"
        "description/overview を含める。",
        "- 必須の完全一致列は `REQUIRED_COLUMNS = [...]`、代替可能な列は "
        "`REQUIRED_COLUMN_GROUPS = {\"用途\": [\"候補A\", \"候補B\"]}`、"
        "任意列は `OPTIONAL_COLUMNS = [...]` として宣言する。",
        "- 必須列がない場合は推測で別列を使わず、エンジンの列契約エラーで停止させる。"
        "任意列だけは列存在確認・NaN処理・明示したフォールバックを実装する。",
        "- 未来参照は禁止。`shift(-1)`, centered rolling, 未来値を現在へ戻すbfillを使わない。",
        "- 調整値は `NAME = value  # PARAM int|float|bool|options ... label=日本語名` "
        "形式でモジュール直下へ置く。",
        "",
    ]
