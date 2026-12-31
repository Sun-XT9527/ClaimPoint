"""Reproducible regression and simulated deployment-replay experiments.

All bundled scenarios were available during development. Never label their scores blind validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .engine import AuditData, HEURISTIC_TERMS, audit, parse_csv, replay_values
from .llm import ModelClient, load_env
from .scenarios import SCENARIOS, export_examples, scenario

ROOT = Path(__file__).resolve().parents[1]


def freeze_manifest():
    files = [ROOT / "claimpoint" / n for n in ("engine.py", "llm.py", "scenarios.py", "experiments.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def score(truth, prediction):
    pairs = [(t, prediction.get(k, "review")) for k, t in truth.items()]
    tp = sum(t == p == "polluted" for t, p in pairs)
    fp = sum(t != "polluted" and p == "polluted" for t, p in pairs)
    fn = sum(t == "polluted" and p != "polluted" for t, p in pairs)
    legal = sum(t == "legal" for t, _ in pairs)
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                legal_false_positive_rate=sum(t == "legal" and p == "polluted" for t, p in pairs) / legal if legal else None,
                definitive_coverage=sum(p != "review" for _, p in pairs) / len(pairs),
                state_accuracy=sum(t == p for t, p in pairs) / len(pairs))


def run_regression(output: Path):
    rows, details = [], []
    for key, title, _ in SCENARIOS:
        for naming in ("named", "chinese", "abbreviation", "anonymous"):
            for evidence in (False, True):
                data, expected = scenario(key, naming, evidence)
                started = time.perf_counter(); result = audit(data); elapsed = time.perf_counter() - started
                prediction = {f["name"]: f["verdict"] for f in result["fields"]}
                _, world_truth = scenario(key, naming, True)
                expected_agreement = sum(expected[f] == prediction[f] for f in expected) / len(expected)
                rows.append(dict(case=key, base_case=title, naming=naming, condition="with_evidence" if evidence else "without_evidence",
                                 method="evidence_engine", elapsed_ms=round(elapsed * 1000, 3), expected_state_agreement=expected_agreement,
                                 **score(world_truth, prediction)))
                # A deliberately limited naming-only baseline, recorded separately from evidence checks.
                rule_prediction = {f: "polluted" if any(t in f.lower() for t in HEURISTIC_TERMS) else "review" for f in data.features}
                rows.append(dict(case=key, base_case=title, naming=naming, condition="with_evidence" if evidence else "without_evidence",
                                 method="name_rule_only", elapsed_ms=None, expected_state_agreement=None, **score(world_truth, rule_prediction)))
                details.append(dict(case=key, naming=naming, evidence=evidence, expected=expected, predicted=prediction,
                                    input_sha256=result["input_sha256"]))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "regression_metrics.csv", index=False, encoding="utf-8-sig")
    (output / "regression_detail.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    supplement = []
    for key, _, _ in SCENARIOS:
        before = audit(scenario(key, evidence=False)[0]); after = audit(scenario(key, evidence=True)[0])
        previous = {f["name"]: f["verdict"] for f in before["fields"]}
        n_review = sum(v == "review" for v in previous.values())
        resolved = sum(previous[f["name"]] == "review" and f["verdict"] != "review" for f in after["fields"])
        supplement.append(dict(case=key, review_before=n_review, resolved_after=resolved,
                               resolution_rate=resolved / n_review if n_review else None))
    pd.DataFrame(supplement).to_csv(output / "supplement_metrics.csv", index=False, encoding="utf-8-sig")
    return frame


def run_external_cases(directory: Path, output: Path):
    """Evaluator reads gold separately. AuditData never receives expected.json or case names."""
    rows = []
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir() or not (folder / "expected.json").exists():
            continue
        config = json.loads((folder / "mapping.json").read_text(encoding="utf-8")) if (folder / "mapping.json").exists() else {}
        table = parse_csv((folder / "table.csv").read_text(encoding="utf-8-sig"))
        dictionary = parse_csv((folder / "dictionary.csv").read_text(encoding="utf-8-sig")) if (folder / "dictionary.csv").exists() else None
        logs = parse_csv((folder / "value_log.csv").read_text(encoding="utf-8-sig"), max_rows=200000) if (folder / "value_log.csv").exists() else None
        data = AuditData(table=table, dictionary=dictionary, logs=logs, **config)
        expected = json.loads((folder / "expected.json").read_text(encoding="utf-8-sig"))
        if set(expected) != set(data.features) or any(v not in {"legal", "polluted", "review"} for v in expected.values()):
            raise ValueError("外部测试金标准必须逐项对应所选特征的三态")
        result = audit(data)
        rows.append(dict(case=folder.name, input_sha256=result["input_sha256"], **score(expected, {f["name"]: f["verdict"] for f in result["fields"]})))
    if not rows:
        raise ValueError("外部案例目录没有有效案例")
    pd.DataFrame(rows).to_csv(output / "external_case_metrics.csv", index=False, encoding="utf-8-sig")
    return dict(count=len(rows), independence="未由程序认证；需要团队保存出题者与冻结后首次评测记录")


def simulated_data(seed, n=1200):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-1.8 + 0.9 * x)))
    y = rng.binomial(1, p)
    reported = pd.date_range("2025-01-01T08:00:00+08:00", periods=n, freq="4h")
    label_known = reported + pd.Timedelta(days=5)
    table = pd.DataFrame(dict(claim_id=[f"C{i}" for i in range(n)], report_time=[t.isoformat() for t in reported],
                              label_available_at=[t.isoformat() for t in label_known], x=x,
                              updated_score=y + rng.normal(0, 0.12, n), is_fraud=y))
    early = x + rng.normal(0, 0.7, n)
    rows = []
    for i, record in enumerate(table.to_dict("records")):
        common = dict(claim_id=record["claim_id"], dependencies_complete="true", evidence_ref=f"simulated-log/{seed}/{i}",
                      dependencies_available_at="", window_end_at="")
        rows.append(dict(common, field="x", value=record["x"], version="v1", available_at=(reported[i]-pd.Timedelta(days=1)).isoformat()))
        rows.append(dict(common, field="updated_score", value=float(early[i]), version="v1", available_at=(reported[i]-pd.Timedelta(hours=1)).isoformat()))
        rows.append(dict(common, field="updated_score", value=record["updated_score"], version="v2", available_at=label_known[i].isoformat()))
    return AuditData(table=table, features=["x", "updated_score"], label="is_fraud", logs=pd.DataFrame(rows), title="流程仿真数据")


def run_replay(output: Path):
    rows = []
    for seed in (11, 29, 47):
        data = simulated_data(seed)
        result = audit(data)
        replayed = replay_values(data)
        cutoff = pd.to_datetime(data.table["report_time"], utc=True).iloc[800]
        reports = pd.to_datetime(data.table["report_time"], utc=True)
        labels = pd.to_datetime(data.table["label_available_at"], utc=True)
        train = (reports < cutoff) & (labels <= cutoff)
        test = reports >= cutoff
        dropped = [f["name"] for f in result["fields"] if f["verdict"] == "polluted"]
        for algorithm in ("LR", "HGB"):
            settings = [("retrospective_wide", data.table, data.features),
                        ("decision_time_replay", replayed, data.features),
                        ("repair_drop", data.table, [f for f in data.features if f not in dropped]),
                        ("repair_replay", replayed, data.features)]
            for setting, frame, features in settings:
                estimator = LogisticRegression(max_iter=500, random_state=seed) if algorithm == "LR" else HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=12, random_state=seed)
                model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), estimator)
                with threadpool_limits(limits=1):
                    model.fit(frame.loc[train, features].astype(float), data.table.loc[train, "is_fraud"])
                    probabilities = model.predict_proba(frame.loc[test, features].astype(float))[:, 1]
                y = data.table.loc[test, "is_fraud"]
                rows.append(dict(seed=seed, model=algorithm, condition=setting, n_train=int(train.sum()), n_test=int(test.sum()),
                                 roc_auc=float(roc_auc_score(y, probabilities)), pr_auc=float(average_precision_score(y, probabilities)),
                                 known_late_feature_present=setting == "retrospective_wide", dropped=",".join(dropped),
                                 train_snapshot=cutoff.isoformat()))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "replay_metrics.csv", index=False, encoding="utf-8-sig")
    return frame


def llm_baseline(output: Path, client: ModelClient):
    if not client.configured:
        return dict(status="not_run", reason="尚未配置模型接口，不能产生实测大模型指标")
    records = []
    for key, _, _ in SCENARIOS:
        data, expected = scenario(key)
        inputs = dict(table=data.table.to_dict("records"), dictionary=data.dictionary.to_dict("records") if data.dictionary is not None else [],
                      logs=data.logs.to_dict("records") if data.logs is not None else [])
        for repeat in range(3):
            prompt = "根据相同资料审计字段时点可得性。仅输出 JSON 对象 {字段名: legal|polluted|review}。未知或冲突须 review；不要按名称推定污染。资料：" + json.dumps(inputs, ensure_ascii=False)
            started = time.perf_counter()
            record = dict(case=key, model=client.model, repeat=repeat, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          temperature=0, status="failed")
            try:
                response = client.completion([{"role": "user", "content": prompt}])
                pred = json.loads(response["choices"][0]["message"]["content"])
                if set(pred) != set(expected) or any(v not in {"legal", "polluted", "review"} for v in pred.values()):
                    raise ValueError("输出格式错误")
                record.update(status="ok", prediction=pred, usage=response.get("usage"), **score(expected, pred))
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                record["error"] = "接口失败或输出未通过验证；不计作有效预测"
            record["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            records.append(record)
    (output / "llm_baseline_runs.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(status="completed", valid_runs=sum(r["status"] == "ok" for r in records), total_runs=len(records),
                note="同一组 24 个合成场景、同一完整输入；尚不代表独立盲测。三次调用由 --llm 显式启用。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "verification")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--llm", action="store_true", help="发送合成验证资料给配置的模型，执行 24×3 次计费请求")
    parser.add_argument("--external-cases", type=Path)
    parser.add_argument("--frozen-manifest", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze = freeze_manifest()
    if args.frozen_manifest:
        prior = json.loads(args.frozen_manifest.read_text(encoding="utf-8"))
        if prior != freeze:
            raise ValueError("代码与冻结摘要不一致，请先记录变更并重新冻结，再接受新盲测")
    started = time.perf_counter()
    regression = run_regression(args.output)
    replay = None if args.skip_replay else run_replay(args.output)
    external = run_external_cases(args.external_cases, args.output) if args.external_cases else {"status": "pending_independent_authoring"}
    llm = llm_baseline(args.output, ModelClient()) if args.llm else {"status": "not_run", "reason": "未启用真实接口；模拟接口测试不能替代真实模型实验"}
    (args.output / "frozen_manifest.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    metadata = dict(created_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), pandas=pd.__version__,
                    numpy=np.__version__, sklearn=sklearn.__version__, logical_cases=24, naming_variants=4, evidence_conditions=2,
                    independence="开发回归与队内待复核候选场景；不是独立盲测", external=external, llm=llm,
                    elapsed_seconds=round(time.perf_counter() - started, 3), code_sha256=freeze)
    (args.output / "run_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    selected = regression[regression.method == "evidence_engine"]
    lines = ["# ClaimPoint v2 验证记录", "", "## 结果适用范围", "", "以下为开发期间可见的合成回归场景，不能写成独立盲测、真实企业验证或泛化能力证明。",
             "24 个基础场景包括 8 个污染、8 个可用、8 个待补证/冲突场景；名称和证据变体不是独立样本。", "",
             f"运行了 {len(selected)} 个引擎场景组合；三态结果与当前证据条件下预期行为一致的比例为 {selected.expected_state_agreement.mean():.3f}。",
             "完整指标分别报告精确率、召回率、合法字段误报率和明确裁决覆盖率。无阳性分母的指标为空，不伪填 1。", "",
             "污染召回率使用未随证据可见性改变的场景真值；因此无证据时选择复核不会被记成检出污染。预期行为一致率单独衡量该条件下是否正确弃权。", "",
             "## 补证能力", "", "无日志时保留待补证；补齐真实版本记录后重算。仍缺决策时间、依赖或存在冲突的场景不会强行解决。", "",
             "## 时点回放实验", ""]
    if replay is not None:
        lines += ["2 种模型、3 个随机种子；训练集仅用训练快照时标签已成熟的案件，测试集位于快照之后。", "",
                  "| 模型 | 输入条件 | ROC-AUC 均值 | PR-AUC 均值 |", "|---|---|---:|---:|"]
        for (model, condition), group in replay.groupby(["model", "condition"]):
            lines.append(f"| {model} | {condition} | {group.roc_auc.mean():.4f} | {group.pr_auc.mean():.4f} |")
        lines += ["", "这里验证已知晚写入值被排除、回放与整改条件一致；不能仅凭 AUC 降低宣称修复成功。随机种子间结果不作为独立业务样本置信区间。"]
    else:
        lines.append("本轮未运行。")
    lines += ["", "## 大模型与独立验证", "", f"模型实验状态：{llm['status']}。", f"独立测试状态：{external.get('status', external.get('independence'))}。",
              "真实公开车险数据暂不在新版包中，旧版 Fault 对照只能说明加入字段的性能敏感性，不能证明其泄漏属性。"]
    (args.output / "验证报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "logical_cases": 24, "combinations": len(selected),
                      "expected_state_agreement": float(selected.expected_state_agreement.mean()), "llm": llm["status"], "external": external}, ensure_ascii=False))


if __name__ == "__main__":
    main()
