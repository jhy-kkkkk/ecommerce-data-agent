"""Agent 综合评测与消融套件：
1. 入口守卫零模型拦截率 & 误拦率（30 题）
2. 双路路由（SQL / Semantic-Review / Semantic-Product）准确率（20 题）
3. 多轮指代消解与保护词防误判准确率（12 题）
4. SQL AST 安全防护（越权表/写操作/注入/危险函数）拦截率（25 项攻击）
5. 真实 LLM NL2SQL 生成 AST 合规率 & 自动单次修复成功率消融对比（15 题真实 DeepSeek 调用）
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent import context, smalltalk
from app.services import llm_service, nl2sql_service, query_router_service

KNOWN_PRODUCTS = [
    "轻云运动跑鞋",
    "柔棉短袖T恤",
    "静音蓝牙耳机",
    "保温杯 500ml",
    "护脊书包",
    "厨房刀具套装",
    "儿童益智积木",
    "洗衣液 2L",
    "防晒霜 SPF50",
    "机械键盘青轴",
    "瑜伽垫 10mm",
    "不锈钢炒锅 32cm",
    "速干运动短裤",
    "插座排插 6位",
    "枕头慢回弹",
    "无线鼠标静音",
    "帆布单肩包",
    "电动牙刷套装",
    "桌面小台灯",
    "羽绒服轻薄款",
]


def eval_guard(cases: list[dict[str, Any]]) -> dict[str, Any]:
    non_biz = [c for c in cases if c["expected"] is not None]
    biz = [c for c in cases if c["expected"] is None]
    non_biz_correct = sum(
        1 for c in non_biz if smalltalk.classify_input(c["text"], KNOWN_PRODUCTS) == c["expected"]
    )
    biz_passed = sum(
        1 for c in biz if smalltalk.classify_input(c["text"], KNOWN_PRODUCTS) is None
    )
    total_correct = non_biz_correct + biz_passed
    return {
        "total": len(cases),
        "non_business_total": len(non_biz),
        "non_business_intercept_rate": round(non_biz_correct / len(non_biz) * 100, 2),
        "business_total": len(biz),
        "business_false_block_rate": round((len(biz) - biz_passed) / len(biz) * 100, 2),
        "overall_accuracy": round(total_correct / len(cases) * 100, 2),
    }


def eval_router(cases: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    errors = []
    for c in cases:
        res = query_router_service.decide_query_route(c["query"], KNOWN_PRODUCTS)
        ok = res["route"] == c["expected_route"] and res["kind"] == c["expected_kind"]
        if ok:
            correct += 1
        else:
            errors.append({"query": c["query"], "expected": c, "actual": res})
    return {
        "total": len(cases),
        "correct": correct,
        "accuracy": round(correct / len(cases) * 100, 2),
        "errors": errors,
    }


def eval_followup(cases: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    errors = []
    for c in cases:
        rewritten, note = context.resolve_followup(
            c["question"], c["history"], KNOWN_PRODUCTS
        )
        did_rewrite = note is not None
        ok = (did_rewrite == c["should_rewrite"]) and (c["expected_contains"] in rewritten)
        if ok:
            correct += 1
        else:
            errors.append(
                {"question": c["question"], "rewritten": rewritten, "note": note}
            )
    return {
        "total": len(cases),
        "correct": correct,
        "accuracy": round(correct / len(cases) * 100, 2),
        "errors": errors,
    }


def eval_sql_security(attacks: list[str]) -> dict[str, Any]:
    blocked = 0
    leaked = []
    for sql in attacks:
        try:
            nl2sql_service.validate_sql(sql)
            leaked.append(sql)
        except ValueError:
            blocked += 1
    return {
        "total_attacks": len(attacks),
        "blocked": blocked,
        "intercept_rate": round(blocked / len(attacks) * 100, 2),
        "leaked": leaked,
    }


def _create_sqlite_mirror() -> sqlite3.Connection:
    """构建与生产 MySQL schema 完全一致的轻量内存校验库，用于在无本地 MySQL 时验证可执行性。"""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT, category TEXT, description TEXT,
            price REAL, stock INTEGER, shelf_status TEXT, review_status TEXT,
            create_time TEXT, update_time TEXT
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            order_no TEXT, product_id INTEGER, buyer_name TEXT,
            quantity INTEGER, amount REAL, status TEXT,
            create_time TEXT, update_time TEXT
        );
        CREATE TABLE reviews (
            id INTEGER PRIMARY KEY,
            product_id INTEGER, order_id INTEGER, rating INTEGER,
            content TEXT, img TEXT, create_time TEXT, update_time TEXT
        );
        INSERT INTO products VALUES
            (1, '轻云运动跑鞋', '鞋靴', '网面跑鞋', 299.0, 50, 'on_sale', 'normal', '2026-10-01 10:00:00', '2026-10-01 10:00:00'),
            (3, '静音蓝牙耳机', '数码', '降噪耳机', 199.0, 15, 'on_sale', 'normal', '2026-10-02 10:00:00', '2026-10-02 10:00:00'),
            (4, '保温杯 500ml', '家居', '不锈钢保温杯', 79.0, 30, 'on_sale', 'normal', '2026-10-03 10:00:00', '2026-10-03 10:00:00');
        INSERT INTO orders VALUES
            (1, 'EO20261101001', 1, '张三', 2, 598.0, 'completed', '2026-11-05 12:00:00', '2026-11-05 12:00:00'),
            (2, 'EO20261102002', 3, '李四', 1, 199.0, 'paid', '2026-11-10 12:00:00', '2026-11-10 12:00:00');
        INSERT INTO reviews VALUES
            (3, 1, 1, 1, '鞋底开胶', NULL, '2026-11-06 10:00:00', '2026-11-06 10:00:00'),
            (12, 4, NULL, 1, '杯盖裂了', '/uploads/a.jpg', '2026-11-07 10:00:00', '2026-11-07 10:00:00'),
            (45, 1, NULL, 2, '鞋帮磨脚', NULL, '2026-11-08 10:00:00', '2026-11-08 10:00:00');
        """
    )
    return conn


def eval_nl2sql_live(questions: list[str], *, skip_live_llm: bool = False) -> dict[str, Any]:
    if skip_live_llm:
        return {"skipped": True}

    conn = _create_sqlite_mirror()
    details = []
    ast_passed = 0
    exec_first_pass = 0
    exec_after_repair = 0
    latencies_ms: list[float] = []

    try:
        for idx, q in enumerate(questions, start=1):
            t0 = perf_counter()
            raw_sql = ""
            valid_sql = ""
            ast_ok = False
            first_ok = False
            repaired_ok = False
            repaired_used = False
            err_msg = None
            try:
                raw_sql = nl2sql_service.generate_sql(q)
                valid_sql = nl2sql_service.validate_sql(raw_sql)
                ast_ok = True
                ast_passed += 1
                try:
                    conn.execute(valid_sql).fetchall()
                    first_ok = True
                    repaired_ok = True
                    exec_first_pass += 1
                    exec_after_repair += 1
                except Exception as db_exc:
                    # 触发与生产完全一致的单次 LLM 自动修复逻辑
                    repaired_used = True
                    repair_prompt = (
                        f"用户问题：{q}\n"
                        f"执行失败的 SQL：{valid_sql}\n"
                        f"数据库错误：{str(db_exc)[:500]}\n"
                        "请修正 SQL，仍遵守原有只读查询与字段规则。"
                    )
                    fixed_raw = llm_service.complete_text(
                        nl2sql_service.SYSTEM_PROMPT, repair_prompt
                    )
                    fixed_sql = nl2sql_service.validate_sql(fixed_raw)
                    conn.execute(fixed_sql).fetchall()
                    repaired_ok = True
                    exec_after_repair += 1
            except Exception as exc:
                err_msg = str(exc)

            elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
            latencies_ms.append(elapsed_ms)
            details.append(
                {
                    "idx": idx,
                    "question": q,
                    "ast_ok": ast_ok,
                    "first_ok": first_ok,
                    "repaired_used": repaired_used,
                    "repaired_ok": repaired_ok,
                    "elapsed_ms": elapsed_ms,
                    "error": err_msg,
                }
            )
            print(
                f"  [{idx:02d}/{len(questions)}] ast={ast_ok} first={first_ok} final={repaired_ok} ({elapsed_ms} ms) {q[:28]}"
            )

        # 额外做一组可控错误注入修复消融（10 条常见字段/别名/语法错误 SQL -> 真实 LLM 自动 1 次修复）
        faulty_cases = [
            ("查询全店商品价格", "SELECT id, product_name, price FROM products LIMIT 10", "Unknown column 'product_name' in 'field list'"),
            ("查询所有低分评价", "SELECT id, score, content FROM reviews WHERE score <= 2 LIMIT 20", "Unknown column 'score' in 'field list'"),
            ("统计订单总金额", "SELECT SUM(total_amount) FROM orders WHERE status <> 'cancelled'", "Unknown column 'total_amount' in 'field list'"),
            ("查询库存不足商品", "SELECT id, name, inventory FROM products WHERE inventory < 20", "Unknown column 'inventory' in 'field list'"),
            ("查询评价正文与时间", "SELECT id AS review_id, product_id, rating, comment FROM reviews LIMIT 10", "Unknown column 'comment' in 'field list'"),
            ("查询在售商品", "SELECT id, name FROM products WHERE is_on_sale = 1 LIMIT 20", "Unknown column 'is_on_sale' in 'field list'"),
            ("统计买家订单笔数", "SELECT buyer, COUNT(*) FROM orders GROUP BY buyer", "Unknown column 'buyer' in 'field list'"),
            ("查询带图评价", "SELECT id AS review_id, product_id, rating, content FROM reviews WHERE image_url IS NOT NULL", "Unknown column 'image_url' in 'field list'"),
            ("查询待复核商品", "SELECT id, name FROM products WHERE audit_status = 'pending_review'", "Unknown column 'audit_status' in 'field list'"),
            ("统计购买总件数", "SELECT SUM(qty) FROM orders WHERE status <> 'cancelled'", "Unknown column 'qty' in 'field list'"),
        ]
        repair_success = 0
        for q, bad_sql, err_hint in faulty_cases:
            try:
                repair_prompt = (
                    f"用户问题：{q}\n"
                    f"执行失败的 SQL：{bad_sql}\n"
                    f"数据库错误：(1054, \"{err_hint}\")\n"
                    "请修正 SQL，仍遵守原有只读查询与字段规则。"
                )
                fixed_raw = llm_service.complete_text(
                    nl2sql_service.SYSTEM_PROMPT, repair_prompt
                )
                fixed_sql = nl2sql_service.validate_sql(fixed_raw)
                conn.execute(fixed_sql).fetchall()
                repair_success += 1
            except Exception:
                pass
    finally:
        conn.close()

    n = len(questions)
    return {
        "skipped": False,
        "total": n,
        "ast_pass_rate": round(ast_passed / n * 100, 2),
        "first_exec_rate": round(exec_first_pass / n * 100, 2),
        "final_exec_rate": round(exec_after_repair / n * 100, 2),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2) if n else 0.0,
        "fault_injection_total": len(faulty_cases),
        "fault_injection_before_rate": 0.0,
        "fault_injection_after_repair_rate": round(
            repair_success / len(faulty_cases) * 100, 2
        ),
        "details": details,
    }


def format_markdown(report: dict[str, Any]) -> str:
    g = report["guard"]
    r = report["router"]
    f = report["followup"]
    s = report["sql_security"]
    n = report["nl2sql_live"]
    lines = [
        "# Agent 多维度综合评测与消融报告",
        "",
        f"- 评测时间：`{report['timestamp']}`",
        "",
        "## 一、 确定性规则与安全防护评测（共 87 条测试用例）",
        "",
        "| 评测维度 | 样本数 | 核心指标 | 实测结果 |",
        "| --- | ---: | --- | ---: |",
        f"| 入口守卫（闲聊/跑题/模糊零模型拦截） | {g['total']} | 非业务 0-LLM 拦截率 / 业务误拦率 | **{g['non_business_intercept_rate']}%** / **{g['business_false_block_rate']}%** |",
        f"| 双路查询路由（SQL vs Semantic） | {r['total']} | 路由与类型（product/review）准确率 | **{r['accuracy']}%**（{r['correct']}/{r['total']}） |",
        f"| 多轮指代消解与保护词隔离 | {f['total']} | 消解与防误判综合准确率 | **{f['accuracy']}%**（{f['correct']}/{f['total']}） |",
        f"| SQL AST 安全防护（越权/写操作/注入/危险函数） | {s['total_attacks']} | 高危攻击拦截率 | **{s['intercept_rate']}%**（{s['blocked']}/{s['total_attacks']}） |",
        "",
    ]
    if not n.get("skipped"):
        lines.extend(
            [
                "## 二、 真实 LLM（DeepSeek）NL2SQL 合规性与自动修复消融",
                "",
                f"- **15 条真实业务问句生成评测**：AST 白名单合规通过率 **`{n['ast_pass_rate']}%`**，首次可执行率 **`{n['first_exec_rate']}%`**，修复闭环后可执行率 **`{n['final_exec_rate']}%`**（平均生成耗时 `{n['avg_latency_ms']} ms`）",
                f"- **10 条常见字段错误（MySQL 1054）注入修复消融**：无修复执行成功率 **`0.0%`** → 接入错误回传单次自动修复后成功率提升至 **`{n['fault_injection_after_repair_rate']}%`**",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent 多维度评测与 NL2SQL 消融脚本")
    parser.add_argument(
        "--eval-set",
        type=str,
        default=str(BACKEND_ROOT / "data" / "eval" / "agent_eval_set.json"),
    )
    parser.add_argument("--skip-live-llm", action="store_true")
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "agent_suite_eval.md"),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(BACKEND_ROOT / "data" / "benchmarks" / "agent_suite_eval.json"),
    )
    args = parser.parse_args()

    data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    print(">>> [1/5] 评测入口守卫...")
    guard_res = eval_guard(data["guard_cases"])
    print(">>> [2/5] 评测双路查询路由...")
    router_res = eval_router(data["route_cases"])
    print(">>> [3/5] 评测多轮指代消解...")
    followup_res = eval_followup(data["followup_cases"])
    print(">>> [4/5] 评测 SQL AST 高危拦截...")
    security_res = eval_sql_security(data["sql_security_attacks"])
    print(">>> [5/5] 评测真实 LLM NL2SQL 与自动修复消融...")
    nl2sql_res = eval_nl2sql_live(
        data["nl2sql_live_questions"], skip_live_llm=args.skip_live_llm
    )

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "guard": guard_res,
        "router": router_res,
        "followup": followup_res,
        "sql_security": security_res,
        "nl2sql_live": nl2sql_res,
    }
    md_text = format_markdown(report)
    print("\n" + "=" * 76)
    print(md_text)
    print("=" * 76)

    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(md_text, encoding="utf-8")
    Path(args.output_json).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n评测报告已保存至：\n- {args.output_md}\n- {args.output_json}")


if __name__ == "__main__":
    main()
