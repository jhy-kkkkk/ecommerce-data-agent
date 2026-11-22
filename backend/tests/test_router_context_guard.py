"""入口守卫、双路路由规则、商品别名展开与两级多轮指代消解单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agent import context, router_rules, smalltalk
from app.services import query_router_service

KNOWN_PRODUCTS = [
    "轻云运动跑鞋",
    "柔棉短袖T恤",
    "静音蓝牙耳机",
    "保温杯 500ml",
    "洗衣液 2L",
    "防晒霜 SPF50",
    "机械键盘青轴",
    "不锈钢炒锅 32cm",
]


class TestRouterContextGuard(unittest.TestCase):
    # --- 1. 入口守卫（smalltalk / off_topic / vague / 业务放行） ---
    def test_smalltalk_greetings_and_meta_intercepted(self) -> None:
        for text in ("你好", "您好！", "hi", "hello~", "谢谢啦", "你是谁", "你能做什么", "拜拜"):
            with self.subTest(text=text):
                self.assertEqual(smalltalk.classify_input(text, KNOWN_PRODUCTS), "smalltalk")

    def test_off_topic_intercepted(self) -> None:
        for text in ("今天北京天气怎么样", "给我写一首古诗", "帮我写代码实现快排", "讲个笑话"):
            with self.subTest(text=text):
                self.assertEqual(smalltalk.classify_input(text, KNOWN_PRODUCTS), "off_topic")

    def test_vague_inputs_intercepted(self) -> None:
        for text in ("商品", "评价", "订单", "价格", "它呢", "这个商品呢"):
            with self.subTest(text=text):
                self.assertEqual(smalltalk.classify_input(text, KNOWN_PRODUCTS), "vague")

    def test_business_queries_never_blocked(self) -> None:
        for text in (
            "你好，查一下轻云运动跑鞋的库存",
            "静音蓝牙耳机听音乐有杂音",
            "脱胶",
            "缩水",
            "开胶",
            "产品ID=8",
            "贵吗",
            "洗衣液",
            "保温杯",
        ):
            with self.subTest(text=text):
                self.assertIsNone(smalltalk.classify_input(text, KNOWN_PRODUCTS))

    # --- 2. 双路查询路由（SQL vs Semantic） ---
    def test_route_structured_queries_to_sql(self) -> None:
        sql_cases = [
            "查询全店所有商品信息",
            "统计本月订单总金额",
            "订单号 EO20260901001 的详情",
            "商品编号 4 的库存还有多少",
            "评分不超过2分的差评有哪些",
            "轻云运动跑鞋最近评价",
            "洗衣液销量怎么样",  # 去规格别名命中
            "保温杯价格是多少",  # 去规格别名命中
            "哪些商品处于待复核状态",
        ]
        for q in sql_cases:
            with self.subTest(q=q):
                decision = query_router_service.decide_query_route(q, KNOWN_PRODUCTS)
                self.assertEqual(decision["route"], "sql")

    def test_route_semantic_queries_by_kind(self) -> None:
        review_cases = [
            "有哪些关于脱胶和开胶的评价",
            "买家反馈耳机隔音不行",
            "鞋底磨脚质量差",
            "杯盖裂了包装压痕",
        ]
        for q in review_cases:
            with self.subTest(q=q):
                decision = query_router_service.decide_query_route(q, KNOWN_PRODUCTS)
                self.assertEqual(decision["route"], "semantic")
                self.assertEqual(decision["kind"], "review")

        product_cases = [
            "有哪些适合学生通勤减压的商品",
            "推荐一款适合油皮防水防汗的产品",
        ]
        for q in product_cases:
            with self.subTest(q=q):
                decision = query_router_service.decide_query_route(q, KNOWN_PRODUCTS)
                self.assertEqual(decision["route"], "semantic")
                self.assertEqual(decision["kind"], "product")

    # --- 3. 商品别名表与展开 ---
    def test_product_aliases_and_expansion(self) -> None:
        aliases = router_rules.product_aliases(KNOWN_PRODUCTS)
        self.assertEqual(aliases["洗衣液"], "洗衣液 2L")
        self.assertEqual(aliases["保温杯"], "保温杯 500ml")
        # 刻意不生成尾词“跑鞋”以免把主题查询误拉入 SQL。
        self.assertNotIn("跑鞋", aliases)

        expanded = query_router_service.expand_product_aliases(
            "查询洗衣液评分低于3分的评价", KNOWN_PRODUCTS
        )
        self.assertEqual(expanded, "查询洗衣液 2L评分低于3分的评价")

        # 已有完整商品名不重复追加规格。
        unchanged = query_router_service.expand_product_aliases(
            "查询洗衣液 2L 的库存", KNOWN_PRODUCTS
        )
        self.assertEqual(unchanged, "查询洗衣液 2L 的库存")

    def test_ambiguous_multi_spec_alias_raises(self) -> None:
        multi_spec = ["保温杯 500ml", "保温杯 750ml"]
        with self.assertRaises(ValueError):
            query_router_service.expand_product_aliases("查询保温杯价格", multi_spec)

    # --- 4. 两级多轮指代消解与保护词段 ---
    def test_explicit_pronoun_followup_resolution(self) -> None:
        history = [
            {"role": "user", "content": "查一下洗衣液的销量"},
            {"role": "assistant", "content": "洗衣液 2L 本月销量共 12 件。"},
        ]
        rewritten, note = context.resolve_followup("它的差评有哪些", history, KNOWN_PRODUCTS)
        self.assertEqual(rewritten, "洗衣液 2L的差评有哪些")
        self.assertIsNotNone(note)

    def test_implicit_short_followup_inheritance(self) -> None:
        history = [
            {"role": "user", "content": "看看保温杯 500ml 的信息"},
            {"role": "assistant", "content": "保温杯 500ml 售价 79 元。"},
        ]
        rewritten, note = context.resolve_followup("有几条差评", history, KNOWN_PRODUCTS)
        self.assertEqual(rewritten, "保温杯 500ml 有几条差评")
        self.assertIsNotNone(note)

    def test_protected_time_and_other_words_not_misreplaced(self) -> None:
        history = [
            {"role": "user", "content": "查一下洗衣液 2L"},
            {"role": "assistant", "content": "洗衣液 2L 库存充足。"},
        ]
        # “这个月”中的“这个”受保护，绝不能误替换为“洗衣液 2L月”。
        q1, note1 = context.resolve_followup("这个月全店销量多少", history, KNOWN_PRODUCTS)
        self.assertEqual(q1, "这个月全店销量多少")
        self.assertIsNone(note1)

        # “其它商品”中的“它”受保护。
        q2, note2 = context.resolve_followup("其它商品评分怎么样", history, KNOWN_PRODUCTS)
        self.assertEqual(q2, "其它商品评分怎么样")
        self.assertIsNone(note2)

    def test_global_scope_does_not_inherit_previous_product(self) -> None:
        history = [
            {"role": "user", "content": "轻云运动跑鞋库存多少"},
            {"role": "assistant", "content": "库存 50 件。"},
        ]
        q, note = context.resolve_followup("哪些商品差评多", history, KNOWN_PRODUCTS)
        self.assertEqual(q, "哪些商品差评多")
        self.assertIsNone(note)

    def test_llm_rewrite_fallback_and_error_resilience(self) -> None:
        history = [
            {"role": "user", "content": "看看洗衣液 2L 的好评"},
            {"role": "assistant", "content": "评价 19 表示洗净效果不错。"},
        ]
        with patch(
            "app.services.llm_service.complete_text",
            return_value="洗衣液 2L 还有别的评价吗",
        ):
            rewritten, note = context.rewrite_followup_with_llm(
                "还有别的吗", history, KNOWN_PRODUCTS
            )
            self.assertEqual(rewritten, "洗衣液 2L 还有别的评价吗")
            self.assertIn("意图改写", note or "")

        # 模型异常时必须静默回退原问题，绝不阻塞主流程。
        with patch(
            "app.services.llm_service.complete_text",
            side_effect=RuntimeError("LLM timeout"),
        ):
            fallback, note2 = context.rewrite_followup_with_llm(
                "还有别的吗", history, KNOWN_PRODUCTS
            )
            self.assertEqual(fallback, "还有别的吗")
            self.assertIsNone(note2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
