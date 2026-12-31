"""Deterministic, per-value availability checks. Heuristics never certify a value."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

VERDICTS = {"polluted": "确认污染", "legal": "已验证可用", "review": "待补证或人工复核"}
TIME_COLUMNS = {"report_time", "decision_time", "close_time", "snapshot_date", "label_available_at"}
HEURISTIC_TERMS = ("assess", "survey", "reject", "paid", "incl_current", "global", "定损", "查勘", "核赔", "结案", "全期", "含本次")


def parse_csv(text: str, *, max_rows: int = 80000) -> pd.DataFrame:
    if not text or not text.strip():
        raise ValueError("CSV 不能为空")
    header = next(csv.reader(io.StringIO(text.lstrip("\ufeff"))), [])
    if not header or any(not h.strip() for h in header) or len(set(header)) != len(header):
        raise ValueError("CSV 列名不能为空或重复")
    if len(header) > 300:
        raise ValueError("CSV 最多支持 300 列")
    table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, nrows=max_rows + 1)
    if len(table) > max_rows:
        raise ValueError(f"CSV 超过 {max_rows} 行，请分批审计；系统不会静默截断")
    if table.empty:
        raise ValueError("CSV 没有数据行")
    return table


def blank(value: Any) -> bool:
    return value is None or str(value).strip() == "" or (not isinstance(value, (list, dict)) and bool(pd.isna(value)))


def value_key(value: Any) -> str:
    if blank(value):
        return "<NA>"
    text = str(value).strip()
    try:
        number = Decimal(text)
        return str(number.normalize()) if number.is_finite() else text
    except InvalidOperation:
        return text


def timestamp(value: Any) -> pd.Timestamp | None:
    if blank(value):
        return None
    try:
        parsed = pd.Timestamp(str(value))
        if pd.isna(parsed):
            raise ValueError("时间值为空")
        return parsed.tz_localize("Asia/Shanghai").tz_convert("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"无法解析时间 {str(value)[:60]}，请使用 ISO 8601 格式") from exc


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "是"}


@dataclass
class AuditData:
    table: pd.DataFrame
    features: list[str] = field(default_factory=list)
    id_col: str = "claim_id"
    time_col: str = "report_time"
    label: str | None = None
    dictionary: pd.DataFrame | None = None
    logs: pd.DataFrame | None = None
    title: str = "上传数据"

    def __post_init__(self):
        self.table = self.table.copy().reset_index(drop=True)
        if self.table.empty:
            raise ValueError("审计表没有数据")
        if self.id_col not in self.table:
            raise ValueError(f"请指定案件标识列，当前设置为 {self.id_col}")
        ids = self.table[self.id_col].map(lambda x: str(x).strip() if not blank(x) else "")
        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError("案件标识必须非空且唯一，避免时间与日志错配")
        self.table[self.id_col] = ids
        if self.label is None:
            candidates = [c for c in self.table if c.lower() in {"label", "target", "y", "is_fraud", "fraud"}]
            if len(candidates) > 1:
                raise ValueError("检测到多个候选标签列，请明确指定目标标签")
            self.label = candidates[0] if candidates else None
        if self.label and self.label not in self.table:
            raise ValueError("选择的标签列不存在")
        if self.time_col in self.table:
            for value in self.table[self.time_col]:
                timestamp(value)
        metadata_cols: set[str] = set()
        if self.dictionary is not None:
            if "field" not in self.dictionary:
                raise ValueError("字段字典需要 field 列")
            if "kind" in self.dictionary:
                kinds = {str(v).strip().lower() for v in self.dictionary["kind"] if not blank(v)}
                if not kinds.issubset({"raw", "aggregate"}):
                    raise ValueError("字典 kind 只支持 raw 或 aggregate")
            for key in ("available_at_column", "dependency_available_at_column", "version_column"):
                if key in self.dictionary:
                    metadata_cols.update(str(v) for v in self.dictionary[key] if not blank(v))
        if not self.features:
            excluded = TIME_COLUMNS | {self.id_col, self.time_col, self.label} | metadata_cols
            self.features = [str(c) for c in self.table if c not in excluded and not c.endswith(("_available_at", "_event_time"))]
        if not self.features or len(self.features) != len(set(self.features)):
            raise ValueError("请选择至少一个且不重复的特征列")
        if any(c not in self.table for c in self.features):
            raise ValueError("选择的特征列不存在")
        if any(c in {self.id_col, self.time_col, self.label} for c in self.features):
            raise ValueError("标识、决策时间和目标标签不能同时作为特征列")
        if self.logs is not None:
            required = {"claim_id", "field", "value", "available_at", "evidence_ref"}
            if not required.issubset(self.logs.columns):
                raise ValueError("写入日志缺少列：" + ", ".join(sorted(required - set(self.logs.columns))))
            self.logs = self.logs.copy().reset_index(drop=True)
            self.logs["claim_id"] = self.logs["claim_id"].astype(str).str.strip()
            if not set(self.logs["claim_id"]).issubset(set(ids)):
                raise ValueError("写入日志包含审计表中不存在的案件标识")
            if not set(self.logs["field"]).issubset(set(self.features)):
                raise ValueError("写入日志包含未选择的特征，请先确认特征映射")
            for column in ("available_at", "event_time", "dependencies_available_at", "window_end_at"):
                if column in self.logs:
                    for value in self.logs[column]:
                        timestamp(value)

    def fingerprint(self) -> str:
        parts = [self.table.to_csv(index=False), json.dumps([self.features, self.id_col, self.time_col, self.label])]
        parts += [frame.to_csv(index=False) if frame is not None else "" for frame in (self.dictionary, self.logs)]
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def dictionary_for(data: AuditData, name: str) -> tuple[dict, bool]:
    if data.dictionary is None:
        return {}, False
    found = data.dictionary[data.dictionary["field"] == name].drop_duplicates()
    if found.empty:
        return {}, False
    return found.iloc[0].to_dict(), len(found) > 1


def effective_time(record: dict, kind: str) -> tuple[pd.Timestamp | None, bool]:
    available = timestamp(record.get("available_at"))
    dependency = timestamp(record.get("dependencies_available_at"))
    window = timestamp(record.get("window_end_at"))
    complete = truthy(record.get("dependencies_complete"))
    if kind == "aggregate" and (dependency is None or window is None):
        complete = False
    times = [t for t in (available, dependency, window) if t is not None]
    return (max(times) if times and available is not None else None), complete


def prepared_logs(data: AuditData) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    if data.logs is not None:
        for rownum, row in enumerate(data.logs.to_dict("records"), 2):
            row = dict(row, location=f"value_log.csv:{rownum}")
            grouped.setdefault((str(row["claim_id"]), str(row["field"])), []).append(row)
    # A dictionary may identify actual per-row timestamp columns; a stage name alone is not proof.
    for name in data.features:
        meta, conflict = dictionary_for(data, name)
        col = meta.get("available_at_column")
        if blank(col) or conflict:
            continue
        if col not in data.table:
            raise ValueError(f"字典指定的时间列 {col} 不存在")
        dep_col = meta.get("dependency_available_at_column")
        if not blank(dep_col) and dep_col not in data.table:
            raise ValueError(f"字典指定的依赖时间列 {dep_col} 不存在")
        for rownum, row in enumerate(data.table.to_dict("records"), 2):
            evidence = dict(claim_id=row[data.id_col], field=name, value=row[name], available_at=row[col],
                            dependencies_available_at=row.get(dep_col), dependencies_complete=meta.get("dependencies_complete", False),
                            evidence_ref=meta.get("evidence_ref", ""), location=f"table.csv:{rownum}/{col}", version="column")
            grouped.setdefault((row[data.id_col], name), []).append(evidence)
    return grouped


def classify_value(records: list[dict], value: Any, t0: pd.Timestamp | None, kind: str, version: str = "") -> tuple[str, list[dict]]:
    if t0 is None:
        return "unknown", []
    matched = [r for r in records if value_key(r.get("value")) == value_key(value)
               and (not version or str(r.get("version", "")) == version)]
    if not matched:
        return "unknown", []
    # Different statements about the same source version require reconciliation.
    by_version: dict[str, set[tuple]] = {}
    matched_versions = {str(r.get("version") or "unspecified") for r in matched}
    for r in records:
        key = str(r.get("version") or "unspecified")
        if key not in matched_versions:
            continue
        signature = (value_key(r.get("value")),) + tuple(str(r.get(k, "")) for k in ("available_at", "dependencies_available_at", "dependencies_complete", "window_end_at"))
        by_version.setdefault(key, set()).add(signature)
    if any(len(v) > 1 for v in by_version.values()):
        return "conflict", matched[:5]
    known, bad, insufficient = [], [], []
    for r in matched:
        effective, complete = effective_time(r, kind)
        if blank(r.get("evidence_ref")) or effective is None:
            insufficient.append(r)
        elif effective > t0:
            bad.append(r)
        elif complete:
            known.append(r)
        else:
            insufficient.append(r)
    if known:
        return "verified", [min(known, key=lambda r: effective_time(r, kind)[0])]
    # A missing-time or incompletely described version could have existed before t0.
    if insufficient:
        return "unknown", insufficient[:5]
    if bad:
        return "violation", bad[:5]
    return "unknown", []


def inspect_field(data: AuditData, name: str, index: dict) -> dict:
    meta, meta_conflict = dictionary_for(data, name)
    stats = {"rows": len(data.table), "missing": int(data.table[name].map(blank).sum()),
             "unique": int(data.table[name].nunique(dropna=False))}
    hints = []
    if stats["unique"] <= 1:
        hints.append("字段取值恒定；这是数据质量提示，不构成未来信息证据")
    if any(token in (name + " " + str(meta.get("description", ""))).lower() for token in HEURISTIC_TERMS):
        hints.append("名称或说明含阶段/口径词，请检查真实写入时间及依赖")
    counts = dict(verified=0, violation=0, unknown=0, conflict=0)
    examples: list[dict] = []
    if not any((str(case), name) in index for case in data.table[data.id_col]):
        counts["unknown"] = len(data.table)
    else:
        for rownum, row in enumerate(data.table.to_dict("records"), 2):
            version_col = meta.get("version_column")
            version = str(row.get(version_col, "")) if not blank(version_col) else ""
            status, refs = classify_value(index.get((row[data.id_col], name), []), row[name],
                                          timestamp(row.get(data.time_col)), str(meta.get("kind") or "raw").strip().lower(), version)
            if meta_conflict:
                status = "conflict"
            counts[status] += 1
            if len(examples) < 12 and (status != "verified" or not examples):
                examples.append(dict(table_row=rownum, status=status,
                                     references=[dict(location=r["location"], evidence_ref=str(r.get("evidence_ref", "")),
                                                      available_at=str(r.get("available_at", "")),
                                                      dependencies_available_at=str(r.get("dependencies_available_at", "")),
                                                      window_end_at=str(r.get("window_end_at", ""))) for r in refs]))
    if meta_conflict and not counts["conflict"]:
        counts = dict(verified=0, violation=0, unknown=0, conflict=len(data.table))
    verdict = "polluted" if counts["violation"] else ("legal" if counts["verified"] == len(data.table) else "review")
    questions = []
    if counts["unknown"] or counts["conflict"]:
        questions = [f"{name} 的这个值最早何时进入可供模型访问的系统？请提供案件级时间列或写入日志和来源。",
                     f"{name} 的依赖是否全部列明？若为聚合统计，请补统计窗口结束时间与历史标签实际可用时间。"]
    if counts["conflict"]:
        questions.insert(0, f"{name} 的同一版本或字段字典存在冲突，请先核对来源。")
    fix = {"polluted": "剔除当前不可用口径，或根据写入版本按决策时点回放；聚合特征应只用当时已可用的历史标签重算",
           "legal": "在所提供记录覆盖的范围内可保留；记录来源及依赖完整性的真实性仍由资料提供者确认",
           "review": "补齐版本、写入时间、依赖完整性和来源，复核前不视为已通过审计"}[verdict]
    return dict(name=name, description=str(meta.get("description", "")), verdict=verdict, verdict_cn=VERDICTS[verdict],
                counts=counts, affected_ratio=counts["violation"] / len(data.table),
                verified_ratio=counts["verified"] / len(data.table), stats=stats, hints=hints,
                examples=examples, questions=questions, fix=fix)


def audit(data: AuditData) -> dict:
    index = prepared_logs(data)
    fields = [inspect_field(data, name, index) for name in data.features]
    counts = {key: sum(f["verdict"] == key for f in fields) for key in VERDICTS}
    coverage = sum(f["counts"]["verified"] + f["counts"]["violation"] for f in fields) / (len(data.table) * len(fields))
    warnings = ["结论只针对所提供的实际值、时间与来源记录；字段名称、相关性和缺失模式均不单独用于确认裁决。"]
    if data.time_col not in data.table or data.table.get(data.time_col, pd.Series(dtype=str)).map(blank).any():
        warnings.append("部分或全部决策时间缺失，相应案件不能验证。")
    if data.logs is None:
        warnings.append("未提供独立写入日志；仅能利用字典指定的实际时间列，或列出待补证事项。")
    if "close_time" in data.table and not data.table["close_time"].map(blank).any():
        warnings.append("数据中未见未结案样本：请核查取样条件与标签成熟期；这一现象不等于已确认样本选择错误。")
    result = dict(title=data.title, engine_version="2.0.0", input_sha256=data.fingerprint(),
                  n_rows=len(data.table), n_features=len(fields), summary=counts, fields=fields,
                  coverage=coverage, status="complete" if coverage == 1 else ("partial" if coverage else "insufficient"),
                  warnings=warnings, questions=[q for f in fields for q in f["questions"]],
                  policy="availability-v2.0", scope="训练数据特征值时点可得性，不认证模型整体合规性")
    result["report_md"] = render_report(result)
    return result


def render_report(result: dict) -> str:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    lines = ["# ClaimPoint 时点可得性审计报告", "", f"审计对象：{cell(result['title'])}",
             f"数据：{result['n_rows']} 条案件，{result['n_features']} 个特征；可判定值覆盖率 {result['coverage']:.1%}。",
             f"引擎版本：{result['engine_version']}；规则版本：{result['policy']}。", f"输入摘要：{result['input_sha256']}", "",
             "## 审计结论", "", "| 字段 | 裁决 | 违规案件 | 已验证可用 | 待补证或冲突 |", "|---|---|---:|---:|---:|"]
    for f in result["fields"]:
        c = f["counts"]
        lines.append(f"| {cell(f['name'])} | {f['verdict_cn']} | {c['violation']} | {c['verified']} | {c['unknown'] + c['conflict']} |")
    lines += ["", "## 范围与限制", ""] + ["- " + w for w in result["warnings"]]
    for f in result["fields"]:
        lines += ["", f"## 字段 {cell(f['name'])}", "", f["fix"]]
        for example in f["examples"]:
            refs = "; ".join(f"{cell(r['location'])} ({cell(r['evidence_ref'])})" for r in example["references"])
            lines.append(f"- 建模表第 {example['table_row']} 行：{example['status']}；依据：{refs or '尚无匹配记录'}")
        lines += ["- 待补证：" + q for q in f["questions"]]
        lines += ["- 提示：" + h for h in f["hints"]]
    lines += ["", "## 业务与工程背景", "", "字段可得性检查可用于训练数据治理和上线评审。法规、通用流程及字段名称仅提供背景，不能替代本案的写入记录。",
              "此报告不输出法律合规认证；新资料应生成新版本并保留前一版。"]
    return "\n".join(lines) + "\n"


def replay_values(data: AuditData) -> pd.DataFrame:
    if data.logs is None or data.time_col not in data.table:
        raise ValueError("时点回放需要决策时间和写入日志")
    index = prepared_logs(data)
    out = data.table.copy()
    for name in data.features:
        out[name] = out[name].astype(object)
        meta, conflict = dictionary_for(data, name)
        if conflict:
            raise ValueError("字段字典冲突，先补证后回放")
        kind = str(meta.get("kind") or "raw").strip().lower()
        version_col = meta.get("version_column")
        if not blank(version_col):
            if version_col not in out:
                raise ValueError("字典指定的版本列不存在")
            out[version_col] = out[version_col].astype(object)
        for i, row in out.iterrows():
            t0 = timestamp(row.get(data.time_col))
            if t0 is None:
                raise ValueError("存在缺失决策时间，无法回放")
            candidates = []
            records = index.get((row[data.id_col], name), [])
            for record in records:
                available, complete = effective_time(record, kind)
                same_version = [r for r in records if str(r.get("version") or "unspecified") == str(record.get("version") or "unspecified")]
                status, _ = classify_value(same_version, record.get("value"), t0, kind)
                if available is not None and available <= t0 and complete and status == "verified":
                    candidates.append((available, record))
            if candidates:
                latest = max(t for t, _ in candidates)
                latest_records = [r for t, r in candidates if t == latest]
                if len({value_key(r["value"]) for r in latest_records}) != 1:
                    out.at[i, name] = ""
                else:
                    out.at[i, name] = latest_records[0]["value"]
                    if not blank(version_col):
                        out.at[i, version_col] = latest_records[0].get("version", "")
            else:
                out.at[i, name] = ""
    return out


def recompute_history(table: pd.DataFrame, history: pd.DataFrame, *, id_col="claim_id", time_col="report_time", entity_col="entity_id") -> pd.DataFrame:
    needed = {id_col, entity_col, "event_time", "label_available_at", "label"}
    if not needed.issubset(history) or not {id_col, entity_col, time_col}.issubset(table):
        raise ValueError("历史统计需要案件、实体、事件时间、标签实际可用时间和标签列")
    hist = history.copy()
    if hist[id_col].astype(str).duplicated().any():
        raise ValueError("历史案件标识重复，请先核对标签版本")
    for c in ("event_time", "label_available_at"):
        hist[c] = [timestamp(v) for v in hist[c]]
    labels = pd.to_numeric(hist["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("历史标签必须为 0 或 1")
    hist["label"] = labels
    out = table[[id_col]].copy()
    events = []
    for row in hist.to_dict("records"):
        event, known = row["event_time"], row["label_available_at"]
        if not pd.isna(event) and not pd.isna(known):
            events.append((max(event + pd.Timedelta(nanoseconds=1), known), str(row[id_col]), str(row[entity_col]), float(row["label"])))
    events.sort(key=lambda row: row[0])
    targets = []
    for i, row in enumerate(table.to_dict("records")):
        t0 = timestamp(row[time_col])
        if t0 is None:
            raise ValueError("历史重算需要完整决策时间")
        targets.append((t0, i, str(row[id_col]), str(row[entity_col])))
    counts, rates, totals, active = [0] * len(table), [None] * len(table), {}, {}
    cursor = 0
    for t0, i, case, entity in sorted(targets, key=lambda row: row[0]):
        while cursor < len(events) and events[cursor][0] <= t0:
            _, historical_case, historical_entity, value = events[cursor]
            n, total = totals.get(historical_entity, (0, 0.0))
            totals[historical_entity] = (n + 1, total + value)
            active[historical_case] = (historical_entity, value)
            cursor += 1
        n, total = totals.get(entity, (0, 0.0))
        if case in active and active[case][0] == entity:
            n -= 1; total -= active[case][1]
        counts[i], rates[i] = n, total / n if n else None
    out["history_count_pit"] = counts
    out["history_rate_pit"] = rates
    return out
