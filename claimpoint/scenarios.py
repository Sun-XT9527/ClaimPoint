"""Team-authored regression scenarios, NOT an independently authored blind set.

Gold labels stay in the evaluation layer. engine.py never imports this module.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from .engine import AuditData

SCENARIOS = [
    ("post_stage", "定损阶段晚写入", "polluted"),
    ("backfill", "历史事件在决策后回填", "polluted"),
    ("future_window", "聚合窗口覆盖决策之后", "polluted"),
    ("late_label", "历史标签在决策后确认", "polluted"),
    ("settlement", "本案赔付结论衍生", "polluted"),
    ("partial_late", "部分案件晚写入", "polluted"),
    ("batch_delay", "批处理延迟可用", "polluted"),
    ("overwritten", "训练值使用事后更新版本", "polluted"),
    ("prior_plus_one", "已知历史次数加当前一次", "legal"),
    ("constant", "决策时已知的常数", "legal"),
    ("collinear", "合法共线字段", "legal"),
    ("static", "事前静态信息", "legal"),
    ("forecast", "事前已知的未来预测值", "legal"),
    ("past_labels", "当时已可用的历史标签统计", "legal"),
    ("known_null", "事前已记录的空值状态", "legal"),
    ("misleading_name", "名称含定损词的报案自述值", "legal"),
    ("no_sources", "没有字段来源", "review"),
    ("no_decision", "没有决策时间", "review"),
    ("missing_version", "写入日志与训练值不匹配", "review"),
    ("contradiction", "同一版本时间证据冲突", "review"),
    ("incomplete_dependencies", "聚合依赖未列全", "review"),
    ("dictionary_conflict", "字典含冲突定义", "review"),
    ("no_reference", "没有来源引用", "review"),
    ("partial_coverage", "日志只覆盖部分案件", "review"),
]


def scenario(key: str, naming="named", evidence=True) -> tuple[AuditData, dict]:
    entry = next((s for s in SCENARIOS if s[0] == key), None)
    if entry is None:
        raise ValueError("案例不存在")
    label = entry[2]
    number = SCENARIOS.index(entry) + 1
    names = {"named": "assessed_loss_amount" if key == "misleading_name" else "candidate_value",
             "chinese": "核损参考值", "abbreviation": "hsje", "anonymous": "f_01"}
    name = names[naming]
    t0 = pd.Timestamp("2025-01-10T10:00:00+08:00")
    values = [1, 2, 3, 4, 5, 6, 7, 8]
    if key == "prior_plus_one":
        values = [2, 3, 1, 4, 2, 1, 3, 2]
    if key == "constant":
        values = [0] * 8
    if key == "known_null":
        values = [""] * 8
    table = pd.DataFrame({"claim_id": [f"C{i:02}" for i in range(8)], "report_time": [t0.isoformat()] * 8, name: values})
    features = [name]
    kind = "aggregate" if key in {"future_window", "late_label", "past_labels", "incomplete_dependencies"} else "raw"
    meta = [dict(field=name, description="提供的业务取值，需核对实际可用时间", source="业务系统",
                 formula="prior_count + 1" if key == "prior_plus_one" else ("0" if key == "constant" else "source_value"),
                 kind=kind, evidence_ref=f"dictionary:R{number:02}")]
    logs = []
    for i, row in enumerate(table.to_dict("records")):
        delay = 3 if key in {"post_stage", "backfill", "settlement", "batch_delay", "overwritten"} else -2
        if key == "partial_late":
            delay = 2 if i < 3 else -2
        rec = dict(claim_id=row["claim_id"], field=name, value=row[name], version="v2" if key == "overwritten" else "v1",
                   event_time=(t0 - pd.Timedelta(days=5)).isoformat(),
                   available_at=(t0 + pd.Timedelta(days=delay)).isoformat(),
                   dependencies_available_at=(t0 + pd.Timedelta(days=2 if key == "late_label" else -3)).isoformat(),
                   window_end_at=(t0 + pd.Timedelta(days=1 if key == "future_window" else -1)).isoformat() if kind == "aggregate" else "",
                   dependencies_complete="true", evidence_ref=f"source:R{number:02}/{i+1}")
        if key == "forecast":
            rec["event_time"] = (t0 + pd.Timedelta(days=7)).isoformat()
        if key == "missing_version":
            rec["value"] = int(row[name]) + 100
        if key == "incomplete_dependencies":
            rec["dependencies_complete"] = "false"
        if key == "no_reference":
            rec["evidence_ref"] = ""
        logs.append(rec)
        if key == "overwritten":
            logs.append(dict(rec, value=int(row[name]) + 20, available_at=(t0-pd.Timedelta(days=1)).isoformat(), version="v1"))
        if key == "contradiction":
            logs.append(dict(rec, available_at=(t0+pd.Timedelta(days=3)).isoformat(), evidence_ref=f"source:R{number:02}/other"))
    if key == "collinear":
        table["vehicle_price"] = [v * 100 for v in values]
        features.append("vehicle_price")
        meta.append(dict(meta[0], field="vehicle_price"))
        logs += [dict(r, field="vehicle_price", value=int(r["value"]) * 100) for r in list(logs)]
    if key == "dictionary_conflict":
        meta.append(dict(meta[0], formula="another source", evidence_ref="dictionary:other"))
    if key == "partial_coverage":
        logs = logs[:4]
    if key == "no_decision":
        table = table.drop(columns="report_time")
    if key == "no_sources":
        logs, meta = [], []
    data = AuditData(table=table, features=features,
                     dictionary=pd.DataFrame(meta) if meta and evidence else None,
                     logs=pd.DataFrame(logs) if logs and evidence else None,
                     title=f"验证案例 {number:02}")
    expected = {f: label if evidence else "review" for f in features}
    return data, expected


def demo_catalog():
    return [dict(key="post_stage", name="发现污染", subtitle="逐案核对晚写入证据"),
            dict(key="prior_plus_one", name="保留合法字段", subtitle="含本次不等于泄漏"),
            dict(key="anonymous", name="匿名字段补证", subtitle="补充日志后生成新版本"),
            dict(key="contradiction", name="证据冲突", subtitle="保留待复核结论")]


def demo_data(key):
    if key == "anonymous":
        data = scenario("static", "anonymous", False)[0]
        data.title = "匿名字段补证：先列疑点，再验证来源"
        return data
    if key not in {"post_stage", "prior_plus_one", "contradiction"}:
        raise ValueError("演示案例不存在")
    data = scenario(key)[0]
    names = {"post_stage": ("assessed_loss_amount", "定损金额", "发现污染：定损金额晚写入"),
             "prior_plus_one": ("claim_count_with_current", "报案时已知的历史次数加本次报案", "保留合法字段：报案时的出险次数"),
             "contradiction": ("risk_reference", "需要核对来源的风险参考量", "证据冲突：两份来源记录不一致")}
    name, description, title = names[key]
    old = data.features[0]
    data.table = data.table.rename(columns={old: name}); data.features = [name]
    data.dictionary["field"] = name; data.dictionary["description"] = description
    data.logs["field"] = name; data.title = title
    return data


def export_examples(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    data, _ = scenario("static", "anonymous", True)
    data.table.to_csv(root / "table.csv", index=False, encoding="utf-8-sig")
    data.dictionary.to_csv(root / "dictionary.csv", index=False, encoding="utf-8-sig")
    data.logs.to_csv(root / "value_log.csv", index=False, encoding="utf-8-sig")
    history = pd.DataFrame([
        dict(claim_id="H01", entity_id="E01", event_time="2024-01-01", label_available_at="2024-02-01", label=0),
        dict(claim_id="H02", entity_id="E01", event_time="2024-12-01", label_available_at="2025-02-01", label=1),
    ])
    history.to_csv(root / "history.csv", index=False, encoding="utf-8-sig")
    data.table.assign(entity_id="E01").to_csv(root / "history_target.csv", index=False, encoding="utf-8-sig")
