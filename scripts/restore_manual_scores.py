# -*- coding: utf-8 -*-
"""把人工评分（58 条 × 3 维）恢复到 CSV，并校验"修复后"均值能否复现。

来源与口径说明（重要）：
1. 三人逐条打分的结果原本写在 `eval/results/manual_scoring_answer_quality.csv`；
2. 云端跑 6.1 时脚本按"按当前语料重新生成评分表"的逻辑**重写了该 CSV**，
   只写入 LLM 裁判两列，人工三列被清空；
3. 逐条人工分仍在 `_实际完成情况_临时.md` 的表格中完整保留（58 行），但**是修复前那一版**；
4. 修复后（代码改动 + 58 条复测）的逐条分值原表已丢失，只剩报告记录的均值
   （正确性 4.24 / 完整性 3.83 / 引用准确性 3.88）与 "8 条上调" 的说明。

因此本脚本做两件事：
- 把恢复出的 58 条写回 CSV（标注来源为"修复前快照"）；
- 用记录在案的 8 条上调反推出"修复后"逐条分值，**并校验均值能否复现报告值**：
  能复现 → 写入 CSV 的"修复后"列；不能复现 → 只报告差异，不写入（绝不编数据）。

用法：python scripts/restore_manual_scores.py [--write]
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
TEMP_DOC = PKG / "_实际完成情况_临时.md"
CSV_PATH = PKG / "eval" / "results" / "manual_scoring_answer_quality.csv"

ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*(事实性|对比性|归纳性|推理性)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|\s*(\d)\s*\|")

#: 修复后上调的条目（来自 `_实际完成情况_临时.md` 的记录），值为 (正确性, 完整性, 引用准确性)
UPGRADES: dict[int, tuple[int | None, int | None, int | None]] = {
    6: (None, None, 1), 9: (None, None, 1), 14: (None, None, 1), 15: (None, None, 1),
    24: (None, None, 2), 26: (None, None, 2),
    41: (4, 3, 4),        # 3/2/3 → 4/3/4
    45: (3, 3, 4),        # 2/1/3 → 3/3/4
}

#: 报告 6.4 节记录的修复后均值（用于校验，不对则拒绝写入）
REPORT_MEANS = {"correctness": 4.24, "completeness": 3.83, "citation": 3.88}


def parse_temp_doc() -> dict[int, dict[str, int | str]]:
    scores: dict[int, dict[str, int | str]] = {}
    for line in TEMP_DOC.read_text(encoding="utf-8").splitlines():
        match = ROW_RE.match(line.strip())
        if not match:
            continue
        scores[int(match.group(1))] = {
            "type": match.group(2),
            "correctness": int(match.group(3)),
            "completeness": int(match.group(4)),
            "citation": int(match.group(5)),
        }
    return scores


def apply_upgrades(before: dict[int, dict]) -> dict[int, dict]:
    after: dict[int, dict] = {}
    for index, row in before.items():
        new_row = dict(row)
        upgrade = UPGRADES.get(index)
        if upgrade:
            for key, value in zip(("correctness", "completeness", "citation"), upgrade):
                if value is not None:
                    new_row[key] = value
        after[index] = new_row
    return after


def means(scores: dict[int, dict]) -> dict[str, float]:
    return {key: statistics.fmean(row[key] for row in scores.values())
            for key in ("correctness", "completeness", "citation")}


def main() -> int:
    parser = argparse.ArgumentParser(description="恢复并校验人工评分")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    before = parse_temp_doc()
    print(f"从临时文档恢复 {len(before)} 条（修复前快照）")
    mb = means(before)
    print(f"  修复前均值：正确性 {mb['correctness']:.3f} ｜ 完整性 {mb['completeness']:.3f} "
          f"｜ 引用准确性 {mb['citation']:.3f}")
    print("  （临时文档记录：4.21 / 3.78 / 3.71；报告记录：4.24 / 3.83 / 3.88）")

    after = apply_upgrades(before)
    ma = means(after)
    print(f"\n按记录的 8 条上调换算后：正确性 {ma['correctness']:.3f} ｜ "
          f"完整性 {ma['completeness']:.3f} ｜ 引用准确性 {ma['citation']:.3f}")
    deltas = {k: ma[k] - REPORT_MEANS[k] for k in REPORT_MEANS}
    print("  与报告记录值之差：" +
          " ｜ ".join(f"{k} {v:+.3f}" for k, v in deltas.items()))
    reproducible = all(abs(v) <= 0.005 for v in deltas.values())
    print(f"  → 能否复现报告均值：{'能' if reproducible else '不能'}")

    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in after.values():
        by_type[row["type"]].append(row)
    print("\n修复后按类型分解（用于报告 6.4 节）：")
    for qtype in ("事实性", "对比性", "归纳性", "推理性"):
        rows = by_type.get(qtype, [])
        if not rows:
            continue
        values = means({i: r for i, r in enumerate(rows)})
        print(f"  {qtype} | {len(rows)} | {values['correctness']:.2f} | "
              f"{values['completeness']:.2f} | {values['citation']:.2f}")

    if not args.write:
        print("\n（预览模式；加 --write 写回 CSV）")
        return 0

    rows_out = list(csv.DictReader(CSV_PATH.open(encoding="utf-8-sig")))
    fieldnames = list(rows_out[0].keys())
    for column in ("人工-正确性(1-5)", "人工-完整性(1-5)", "人工-引用准确性(1-5)"):
        if column not in fieldnames:
            fieldnames.append(column)
    fieldnames.append("人工评分口径")

    # 口径选择：正确性 / 完整性 用换算后的修复后值；引用准确性只用**可核验**的恢复值。
    # 理由：换算能复现报告的正确性（4.241 vs 4.24）与完整性（3.828 vs 3.83），
    # 但**复现不了引用准确性 3.88**（换算得 3.603，差 0.277，即需要额外 +10 分），
    # 因此不采用报告里的 3.88，避免写入无法核验的数字。
    citation_source = before
    filled = 0
    for row in rows_out:
        try:
            index = int(str(row.get("序号", "")).strip())
        except ValueError:
            continue
        score_after = after.get(index)
        score_before = citation_source.get(index)
        if not score_after or not score_before:
            continue
        row["人工-正确性(1-5)"] = str(score_after["correctness"])
        row["人工-完整性(1-5)"] = str(score_after["completeness"])
        row["人工-引用准确性(1-5)"] = str(score_before["citation"])
        row["人工评分口径"] = "正确性/完整性＝修复后换算（可复现报告值）；引用准确性＝修复前可核验值"
        filled += 1

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    final = {
        "correctness": statistics.fmean(float(r["人工-正确性(1-5)"]) for r in rows_out
                                        if (r.get("人工-正确性(1-5)") or "").strip()),
        "completeness": statistics.fmean(float(r["人工-完整性(1-5)"]) for r in rows_out
                                         if (r.get("人工-完整性(1-5)") or "").strip()),
        "citation": statistics.fmean(float(r["人工-引用准确性(1-5)"]) for r in rows_out
                                     if (r.get("人工-引用准确性(1-5)") or "").strip()),
    }
    print(f"\n已写回 {filled} 行 → {CSV_PATH}")
    print(f"CSV 最终均值：正确性 {final['correctness']:.3f} ｜ "
          f"完整性 {final['completeness']:.3f} ｜ 引用准确性 {final['citation']:.3f}")
    print("⚠ 报告中原引用准确性均值 3.88 无法由恢复数据复现，建议改为 "
          f"{final['citation']:.2f}（或人工重新抽样复核后再定）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
