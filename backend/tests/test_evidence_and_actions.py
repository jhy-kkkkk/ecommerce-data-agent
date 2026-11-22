"""证据融合、低分自适应深挖判定、风险分级动作规划与事务原子执行单元测试。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent import nodes
from app.common.exceptions import BusinessException
from app.database import Base
from app.models.alert_notification import AlertNotification
from app.models.diagnosis_report import DiagnosisReport
from app.models.product import Product
from app.models.user import User
from app.services import action_decision, action_service


class TestEvidenceAndActions(unittest.TestCase):
    # --- 1. SQL 评价明细字段识别 ---
    def test_review_fields_detection(self) -> None:
        sql = (
            "SELECT r.id AS review_id, r.product_id, r.rating, r.content "
            "FROM reviews AS r JOIN products AS p ON p.id = r.product_id WHERE r.rating <= 2"
        )
        fields = nodes._review_fields(sql)
        self.assertEqual(
            fields,
            {"id": "review_id", "product_id": "product_id", "rating": "rating", "content": "content"},
        )

        # 聚合或分组查询不能误识别为评价明细。
        agg_sql = "SELECT product_id, COUNT(*) AS cnt FROM reviews GROUP BY product_id"
        self.assertEqual(nodes._review_fields(agg_sql), {})

        # 含子查询时跳过识别，防止混淆内外层字段。
        sub_sql = (
            "SELECT r.id AS review_id, r.product_id, r.rating, r.content FROM reviews AS r "
            "WHERE r.id = (SELECT r2.id FROM reviews AS r2 LIMIT 1)"
        )
        self.assertEqual(nodes._review_fields(sub_sql), {})

    # --- 2. 低分自适应有界深挖判定 ---
    def test_judge_deepen_threshold_and_dedup(self) -> None:
        fields = {"id": "review_id", "product_id": "product_id", "rating": "rating", "content": "content"}
        # 商品 1 虽有 2 行但 review_id 相同（去重后仅 1 条）；商品 2 有 2 条不同低分；商品 3 仅 1 条低分。
        state = {
            "query_failed": False,
            "review_fields": fields,
            "structured_rows": [
                {"review_id": 10, "product_id": 1, "rating": 1, "content": "重复行"},
                {"review_id": 10, "product_id": 1, "rating": 1, "content": "重复行"},
                {"review_id": 21, "product_id": 2, "rating": 2, "content": "低分1"},
                {"review_id": 22, "product_id": 2, "rating": 1, "content": "低分2"},
                {"review_id": 31, "product_id": 3, "rating": 1, "content": "单条低分"},
                {"review_id": 32, "product_id": 3, "rating": 5, "content": "好评"},
            ],
        }
        with patch.object(nodes, "_progress"):
            out = nodes.node_judge_deepen(state)
        self.assertTrue(out["need_deepen"])
        self.assertEqual(out["target_product_ids"], [2])

    def test_judge_deepen_skips_when_query_failed(self) -> None:
        with patch.object(nodes, "_progress"):
            out = nodes.node_judge_deepen({"query_failed": True, "review_fields": {}})
        self.assertFalse(out["need_deepen"])
        self.assertEqual(out["target_product_ids"], [])

    # --- 3. 双来源证据合并、去重与防跨品/低相关性过滤 ---
    def test_prepare_result_merges_dual_sources_and_filters_noise(self) -> None:
        fields = {"id": "review_id", "product_id": "product_id", "rating": "rating", "content": "content"}
        state = {
            "route": "sql",
            "sql": "SELECT r.id AS review_id, r.product_id, r.rating, r.content FROM reviews AS r",
            "truncated": False,
            "review_fields": fields,
            "target_product_ids": [1],
            "structured_rows": [
                {"review_id": 3, "product_id": 1, "rating": 1, "content": "鞋底开胶", "create_time": datetime(2026, 10, 1)},
                {"review_id": 3, "product_id": 1, "rating": 1, "content": "鞋底开胶"},  # SQL 自身重复应去重
            ],
            "semantic_rows": [
                # 同 review_id=3 双来源合并并保留晒图描述
                {"id": 3, "product_id": 1, "rating": 1, "content": "鞋底开胶", "similarity": 0.88, "image_caption": "鞋底脱胶", "img": "/uploads/a.jpg"},
                # 同商品新补充评价 -> 保留
                {"id": 45, "product_id": 1, "rating": 2, "content": "鞋帮磨脚", "similarity": 0.72},
                # 低于 0.35 阈值 -> 过滤
                {"id": 4, "product_id": 1, "rating": 2, "content": "鞋垫偏硬", "similarity": 0.28},
                # 非法 NaN 相似度 -> 过滤
                {"id": 5, "product_id": 1, "rating": 2, "content": "异常分", "similarity": float("nan")},
                # 跨商品 product_id=9 不在 target_product_ids=[1] -> 严格过滤
                {"id": 21, "product_id": 9, "rating": 1, "content": "闷痘", "similarity": 0.91},
            ],
        }
        out = nodes.node_prepare_result(state)
        ev = out["evidence"]
        self.assertEqual(len(ev), 2)
        by_id = {item["review_id"]: item for item in ev}
        self.assertEqual(by_id[3]["sources"], ["sql", "semantic"])
        self.assertEqual(by_id[3]["image_caption"], "鞋底脱胶")
        self.assertEqual(by_id[45]["sources"], ["semantic"])

    # --- 4. 风险分级动作规划 ---
    def test_action_decision_risk_tiers_and_per_product_isolation(self) -> None:
        # 情况 A：跨商品各 1 条低分 -> 仅低风险报告，不触发预警。
        res_low = action_decision.decide_actions(
            {
                "question": "查看差评",
                "query_failed": False,
                "evidence": [
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 1, "review_id": 1, "rating": 1},
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 2, "review_id": 2, "rating": 2},
                ],
            }
        )
        self.assertEqual(res_low["risk_level"], "low")
        self.assertFalse(res_low["need_human_confirm"])
        self.assertEqual([a["type"] for a in res_low["pending_actions"]], ["write_report"])

        # 情况 B：商品 1 有 2 条低分 -> report + send_alert(warning)，高风险需确认。
        res_warn = action_decision.decide_actions(
            {
                "question": "商品1差评",
                "query_failed": False,
                "evidence": [
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 1, "review_id": 1, "rating": 1},
                    {"evidence_type": "review", "sources": ["semantic"], "similarity": 0.7, "product_id": 1, "review_id": 2, "rating": 2},
                ],
            }
        )
        self.assertEqual(res_warn["risk_level"], "high")
        self.assertTrue(res_warn["need_human_confirm"])
        types = [a["type"] for a in res_warn["pending_actions"]]
        self.assertEqual(types, ["write_report", "send_alert"])
        self.assertEqual(res_warn["pending_actions"][1]["level"], "warning")

        # 情况 C：商品 1 有 3 条低分 -> report + send_alert(critical) + mark_pending_review。
        res_crit = action_decision.decide_actions(
            {
                "question": "商品1差评",
                "query_failed": False,
                "evidence": [
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 1, "review_id": 1, "rating": 1},
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 1, "review_id": 2, "rating": 2},
                    {"evidence_type": "review", "sources": ["sql"], "product_id": 1, "review_id": 3, "rating": 1},
                ],
            }
        )
        self.assertEqual(
            [a["type"] for a in res_crit["pending_actions"]],
            ["write_report", "send_alert", "mark_pending_review"],
        )
        self.assertEqual(res_crit["pending_actions"][1]["level"], "critical")

        # 情况 D：SQL 查询失败时不规划任何动作。
        res_fail = action_decision.decide_actions({"query_failed": True, "evidence": []})
        self.assertEqual(res_fail["pending_actions"], [])
        self.assertFalse(res_fail["need_human_confirm"])

    # --- 5. 白名单动作执行器与同组事务原子回滚 ---
    def test_action_executor_whitelist_commit_and_atomic_rollback(self) -> None:
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(
            engine,
            tables=[
                User.__table__,
                Product.__table__,
                DiagnosisReport.__table__,
                AlertNotification.__table__,
            ],
        )
        Session = sessionmaker(bind=engine)
        with Session() as db:
            user = User(username="u1", password="x", name="测试员", role="user", status=1)
            prod = Product(
                name="轻云运动跑鞋",
                category="鞋靴",
                description="测试商品",
                price=Decimal("299.00"),
                stock=50,
                shelf_status="on_sale",
                review_status="normal",
            )
            db.add_all([user, prod])
            db.commit()
            uid, pid = user.id, prod.id

        ctx = {
            "question": "轻云运动跑鞋差评分析",
            "user_id": uid,
            "route": "sql",
            "risk_level": "high",
            "evidence_count": 3,
        }

        # 1) 严格拦截白名单外的高危写操作（改价/下架/改订单）
        with Session() as db:
            for forbidden in ("update_price", "off_shelf", "cancel_order", "update_stock"):
                with self.assertRaises(BusinessException):
                    action_service.execute_actions(db, [{"type": forbidden, "product_id": pid}], ctx)

        # 2) 同组事务中第 3 步失败（商品 ID=999 不存在）必须回滚前两步的报告与预警！
        with Session() as db:
            with self.assertRaises(BusinessException):
                action_service.execute_actions(
                    db,
                    [
                        {"type": "write_report", "product_id": pid, "summary": "应回滚"},
                        {"type": "send_alert", "product_id": pid, "content": "应回滚"},
                        {"type": "mark_pending_review", "product_id": 999},
                    ],
                    ctx,
                )
            self.assertEqual(db.query(DiagnosisReport).count(), 0)
            self.assertEqual(db.query(AlertNotification).count(), 0)

        # 3) 正常三动作同事务原子提交，且只改 review_status，绝不改价格/库存/上下架。
        with Session() as db:
            executed = action_service.execute_actions(
                db,
                [
                    {"type": "write_report", "product_id": pid, "summary": "诊断摘要"},
                    {"type": "send_alert", "product_id": pid, "content": "低分预警", "level": "critical"},
                    {"type": "mark_pending_review", "product_id": pid},
                ],
                ctx,
            )
            self.assertEqual(len(executed), 3)
            self.assertEqual(db.query(DiagnosisReport).count(), 1)
            self.assertEqual(db.query(AlertNotification).count(), 1)
            p = db.query(Product).filter(Product.id == pid).one()
            self.assertEqual(p.review_status, "pending_review")
            self.assertEqual(p.shelf_status, "on_sale")
            self.assertEqual(p.price, Decimal("299.00"))
            self.assertEqual(p.stock, 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
