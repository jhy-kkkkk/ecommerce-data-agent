"""可观测性统计隔离、反馈闭环与 FastAPI 核心接口集成测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.common.exceptions import BusinessException
from app.database import Base
from app.models.user import User
from app.observability import service as obs_service
from app.observability.models import AgentFeedback, AgentRun, AgentRunStep
from app.utils import jwt as jwt_util


class TestObservabilityAndAuth(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(
            self.engine,
            tables=[
                User.__table__,
                AgentRun.__table__,
                AgentRunStep.__table__,
                AgentFeedback.__table__,
            ],
        )
        self.Session = sessionmaker(bind=self.engine)
        with self.Session() as db:
            u1 = User(username="alice", password="x", name="Alice", role="user", status=1)
            u2 = User(username="bob", password="x", name="Bob", role="admin", status=1)
            db.add_all([u1, u2])
            db.commit()
            self.u1_id, self.u2_id = u1.id, u2.id

    def test_run_lifecycle_step_tracking_and_user_isolation(self) -> None:
        with patch.object(obs_service, "SessionLocal", self.Session):
            run_id = obs_service.create_run("a" * 32, "轻云运动跑鞋差评分析", self.u1_id)
            obs_service.record_step(run_id, "route_question", 12, success=True, detail={"route": "sql"})
            obs_service.record_step(run_id, "structured_query", 85, success=True, detail={"sql": "SELECT 1"})
            obs_service.finish_run(
                run_id,
                "success",
                route="sql",
                elapsed_ms=210,
                answer_preview="已整理 2 条低分评价证据。",
            )

        with self.Session() as db:
            # 本人可读运行明细和步骤
            detail = obs_service.get_run_detail(db, run_id, self.u1_id)
            self.assertEqual(detail["status"], "success")
            self.assertEqual(len(detail["steps"]), 2)
            self.assertEqual(detail["steps"][0]["step_name"], "route_question")

            # 管理员或其他用户也无法越权查看他人运行明细
            with self.assertRaises(BusinessException) as ctx:
                obs_service.get_run_detail(db, run_id, self.u2_id)
            self.assertEqual(ctx.exception.code, 404)

    def test_feedback_upsert_and_stats_aggregation(self) -> None:
        with patch.object(obs_service, "SessionLocal", self.Session):
            r1 = obs_service.create_run("1" * 32, "问题1", self.u1_id)
            obs_service.record_step(r1, "structured_query", 100, success=True)
            obs_service.finish_run(r1, "success", route="sql", elapsed_ms=300, answer_preview="回答1")

            r2 = obs_service.create_run("2" * 32, "问题2", self.u1_id)
            obs_service.record_step(r2, "semantic_query", 60, success=True)
            obs_service.finish_run(r2, "error", route="semantic", elapsed_ms=150, error_message="失败")

            r3 = obs_service.create_run("3" * 32, "他人问题", self.u2_id)
            obs_service.finish_run(r3, "success", route="sql", elapsed_ms=50, answer_preview="他人回答")

        with self.Session() as db:
            # 点赞并写备注；后续仅修改评分不传 comment 时应保留原备注
            fb1 = obs_service.submit_feedback(db, r1, self.u1_id, 1, "很准确")
            self.assertEqual(fb1["rating"], 1)
            self.assertEqual(fb1["comment"], "很准确")

            fb2 = obs_service.submit_feedback(db, r1, self.u1_id, -1, None)
            self.assertEqual(fb2["rating"], -1)
            self.assertEqual(fb2["comment"], "很准确")

            # 无回答摘要的失败运行不允许提交反馈
            with self.assertRaises(BusinessException) as ctx:
                obs_service.submit_feedback(db, r2, self.u1_id, 1, "")
            self.assertEqual(ctx.exception.code, 409)

            # 看板统计严格隔离，不混入 u2 的运行记录
            stats = obs_service.get_stats(db, self.u1_id, trend_days=7)
            self.assertEqual(stats["cards"]["total_runs"], 2)
            self.assertEqual(stats["cards"]["success_runs"], 1)
            self.assertEqual(stats["cards"]["failed_runs"], 1)
            self.assertAlmostEqual(stats["cards"]["success_rate"], 0.5)
            self.assertEqual(stats["cards"]["down_count"], 1)
            self.assertEqual(len(stats["run_trend"]), 7)

    def test_jwt_create_and_decode_roundtrip(self) -> None:
        import jwt as pyjwt

        token = jwt_util.create_access_token(1)
        payload = jwt_util.decode_access_token(token)
        self.assertEqual(payload["user_id"], 1)
        with self.assertRaises(pyjwt.PyJWTError):
            jwt_util.decode_access_token("invalid.jwt.token")


if __name__ == "__main__":
    unittest.main(verbosity=2)
