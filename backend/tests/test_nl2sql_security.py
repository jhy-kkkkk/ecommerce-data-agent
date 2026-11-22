"""NL2SQL 安全校验（sqlglot AST 白名单、行数封顶、超时注入）与自动单次修复单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy.exc import DBAPIError

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services import nl2sql_service


class _FakeOrigError(Exception):
    def __init__(self, code: int, msg: str) -> None:
        super().__init__(code, msg)
        self.args = (code, msg)


class TestNL2SQLSecurity(unittest.TestCase):
    # --- 1. 合法只读 SQL 放行与规范化 ---
    def test_valid_simple_select_and_fence_stripping(self) -> None:
        raw = "```sql\nSELECT id, name, price FROM products ORDER BY id DESC LIMIT 10;\n```"
        cleaned = nl2sql_service.validate_sql(raw)
        self.assertIn("SELECT id, name, price FROM products", cleaned)
        self.assertIn("LIMIT 10", cleaned)

    def test_valid_aggregate_and_allowed_functions(self) -> None:
        sql = (
            "SELECT p.id, p.name, COUNT(*) AS order_cnt, SUM(o.quantity) AS total_qty, "
            "SUM(o.amount) AS total_amt, COALESCE(AVG(r.rating), 0) AS avg_rating "
            "FROM products AS p "
            "LEFT JOIN orders AS o ON o.product_id = p.id AND o.status <> 'cancelled' "
            "LEFT JOIN reviews AS r ON r.product_id = p.id "
            "GROUP BY p.id, p.name"
        )
        cleaned = nl2sql_service.validate_sql(sql)
        self.assertIn("COUNT(*)", cleaned)
        self.assertIn("COALESCE", cleaned)

    def test_valid_correlated_subquery_for_latest_review(self) -> None:
        sql = (
            "SELECT p.id, p.name, r.id AS review_id, r.product_id, r.rating, r.content "
            "FROM products AS p JOIN reviews AS r ON r.product_id = p.id "
            "WHERE r.id = ("
            "SELECT r2.id FROM reviews AS r2 WHERE r2.product_id = p.id AND r2.rating <= 2 "
            "ORDER BY r2.create_time DESC, r2.id DESC LIMIT 1)"
        )
        cleaned = nl2sql_service.validate_sql(sql)
        self.assertIn("reviews AS r2", cleaned)

    def test_limit_capped_at_max_row_limit(self) -> None:
        cleaned = nl2sql_service.validate_sql("SELECT id, name FROM products LIMIT 9999")
        self.assertIn(f"LIMIT {nl2sql_service.MAX_ROW_LIMIT}", cleaned)

    # --- 2. 越权表与跨库访问拦截 ---
    def test_reject_non_whitelist_tables(self) -> None:
        forbidden_sqls = [
            "SELECT id, username, password FROM users LIMIT 5",
            "SELECT * FROM agent_runs LIMIT 5",
            "SELECT * FROM diagnosis_reports LIMIT 5",
            "SELECT * FROM alert_notifications LIMIT 5",
            "SELECT table_name FROM information_schema.tables",
            "SELECT user FROM mysql.user",
            "SELECT p.id FROM products p JOIN users u ON p.id = u.id",
        ]
        for sql in forbidden_sqls:
            with self.subTest(sql=sql):
                with self.assertRaises(ValueError):
                    nl2sql_service.validate_sql(sql)

    # --- 3. 写操作、DDL、多语句与危险结构拦截 ---
    def test_reject_dml_ddl_and_multi_statements(self) -> None:
        attacks = [
            "INSERT INTO products (name) VALUES ('hack')",
            "UPDATE products SET price = 0.01 WHERE id = 1",
            "DELETE FROM reviews WHERE id = 1",
            "DROP TABLE products",
            "ALTER TABLE products ADD COLUMN evil INT",
            "TRUNCATE TABLE orders",
            "SELECT id FROM products; DROP TABLE products",
            "SELECT id FROM products INTO OUTFILE '/tmp/dump.txt'",
            "SELECT id FROM products FOR UPDATE",
            "WITH cte AS (SELECT id FROM products) SELECT * FROM cte",
            "SELECT id FROM products UNION SELECT id FROM orders",
            "SELECT id FROM products UNION ALL SELECT id FROM reviews",
            "SELECT /*+ BKA(products) */ id FROM products",
            "SELECT id FROM products LIMIT -5",
            "",
            "   ",
        ]
        for sql in attacks:
            with self.subTest(sql=sql):
                with self.assertRaises(ValueError):
                    nl2sql_service.validate_sql(sql)

    # --- 4. 非白名单函数拦截（防盲注/耗时攻击/系统信息泄露） ---
    def test_reject_forbidden_functions(self) -> None:
        attacks = [
            "SELECT SLEEP(5) FROM products LIMIT 1",
            "SELECT BENCHMARK(1000000, MD5('a')) FROM products",
            "SELECT LOAD_FILE('/etc/passwd') FROM products",
            "SELECT VERSION() FROM products LIMIT 1",
            "SELECT DATABASE() FROM products LIMIT 1",
            "SELECT CONCAT(name, price) FROM products LIMIT 1",
            "SELECT DATE_FORMAT(create_time, '%Y-%m') FROM orders LIMIT 1",
            "SELECT id FROM orders WHERE create_time >= NOW()",
        ]
        for sql in attacks:
            with self.subTest(sql=sql):
                with self.assertRaises(ValueError):
                    nl2sql_service.validate_sql(sql)

    # --- 5. 执行器超时提示注入与截断标记 ---
    def test_execute_select_injects_timeout_and_default_limit(self) -> None:
        fake_result = MagicMock()
        fake_result.mappings.return_value.fetchmany.return_value = [
            {"id": i, "name": f"P{i}"} for i in range(20)
        ]
        fake_db = MagicMock()
        fake_db.execute.return_value = fake_result

        safe_sql, rows, truncated = nl2sql_service.execute_select(
            fake_db, "SELECT id, name FROM products"
        )
        self.assertIn(f"MAX_EXECUTION_TIME({nl2sql_service.QUERY_TIMEOUT_MS})", safe_sql)
        self.assertIn(f"LIMIT {nl2sql_service.DEFAULT_ROW_LIMIT}", safe_sql)
        self.assertEqual(len(rows), 20)
        self.assertTrue(truncated)

    # --- 6. 自动单次修复闭环（可修复错误码 vs 不可修复连接错误 vs 二次仍失败） ---
    def test_query_by_question_auto_repairs_once_on_mysql_column_error(self) -> None:
        bad_sql = "SELECT id, wrong_col FROM products LIMIT 5"
        fixed_sql = "SELECT id, name FROM products LIMIT 5"

        err = ValueError("SQL 执行失败，请重试")
        err.sql_error = "(1054, \"Unknown column 'wrong_col' in 'field list'\")"

        call_count = 0

        def _fake_exec(db, sql):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise err
            return (fixed_sql, [{"id": 1, "name": "轻云运动跑鞋"}], False)

        fake_session = MagicMock()
        fake_session.__enter__.return_value = MagicMock()
        fake_session.__exit__.return_value = False

        with (
            patch("app.database.query_engine", object()),
            patch("app.database.QuerySessionLocal", return_value=fake_session),
            patch.object(nl2sql_service, "generate_sql", return_value=bad_sql),
            patch.object(nl2sql_service, "execute_select", side_effect=_fake_exec),
            patch.object(
                nl2sql_service.llm_service, "complete_text", return_value=fixed_sql
            ) as mock_repair,
        ):
            sql, rows, truncated = nl2sql_service.query_by_question("查询商品名称")
            self.assertEqual(sql, fixed_sql)
            self.assertEqual(len(rows), 1)
            self.assertFalse(truncated)
            self.assertEqual(call_count, 2)
            mock_repair.assert_called_once()

    def test_query_by_question_raises_execution_error_after_second_failure(self) -> None:
        err = ValueError("SQL 执行失败，请重试")
        err.sql_error = "(1064, 'You have an error in your SQL syntax')"

        fake_session = MagicMock()
        fake_session.__enter__.return_value = MagicMock()
        fake_session.__exit__.return_value = False

        with (
            patch("app.database.query_engine", object()),
            patch("app.database.QuerySessionLocal", return_value=fake_session),
            patch.object(nl2sql_service, "generate_sql", return_value="SELECT id FROM products"),
            patch.object(nl2sql_service, "execute_select", side_effect=[err, err]),
            patch.object(
                nl2sql_service.llm_service,
                "complete_text",
                return_value="SELECT id FROM products",
            ) as mock_repair,
        ):
            with self.assertRaises(nl2sql_service.QueryExecutionError):
                nl2sql_service.query_by_question("查询商品")
            # 严格最多修复一次，不无限重试。
            mock_repair.assert_called_once()

    def test_non_repairable_db_error_code_does_not_trigger_repair(self) -> None:
        # 2003 连接超时不属于可由模型修复的 SQL 语法/字段错误，直接抛出且不附带 sql_error。
        db_err = DBAPIError("SELECT 1", {}, _FakeOrigError(2003, "Can't connect to MySQL"))
        fake_db = MagicMock()
        fake_db.execute.side_effect = db_err
        with self.assertRaises(ValueError) as ctx:
            nl2sql_service.execute_select(fake_db, "SELECT id FROM products LIMIT 1")
        self.assertFalse(hasattr(ctx.exception, "sql_error"))

    def test_repairable_db_error_code_attaches_sql_error(self) -> None:
        db_err = DBAPIError("SELECT bad FROM products", {}, _FakeOrigError(1054, "Unknown column"))
        fake_db = MagicMock()
        fake_db.execute.side_effect = db_err
        with self.assertRaises(ValueError) as ctx:
            nl2sql_service.execute_select(fake_db, "SELECT bad FROM products LIMIT 1")
        self.assertTrue(hasattr(ctx.exception, "sql_error"))
        self.assertIn("1054", ctx.exception.sql_error)


if __name__ == "__main__":
    unittest.main(verbosity=2)
