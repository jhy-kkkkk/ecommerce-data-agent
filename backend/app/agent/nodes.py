from collections import Counter
from datetime import date, datetime
from decimal import Decimal
import json
import logging
from math import isfinite
import re
from typing import Any
from app.services import action_decision
from langgraph.config import get_stream_writer
from sqlalchemy import bindparam, text
from sqlglot import exp, parse_one
from app.mcp_client import client as mcp_client
from app.agent.state import AgentState
from app.database import QuerySessionLocal
from app.services import nl2sql_service, query_router_service, semantic_service

logger = logging.getLogger(__name__)


# 同一个商品至少出现两条不同的低分评价，才触发语义补充检索。
LOW_RATING_THRESHOLD = 2

# 语义候选低于这个相似度时，不加入最终证据。
# 这个值不代表“35%正确”。
MIN_SIMILARITY = 0.35

# 仅用于 SQL 查询两次都失败后，判断是否应该显示“统计查询失败”。
AGGREGATE_PATTERN = re.compile(
    r"统计|数量|总数|总计|总共|合计|平均|排名|占比|"
    r"多少\s*(?:个|条|笔|件|评价|评论|订单|商品|产品)|"
    r"几\s*[个条笔件]|销量|销售额|趋势"
)


def _progress(node: str, message: str) -> None:
    """向前端发送当前节点的执行进度。"""
    writer = get_stream_writer()
    writer({"node": node, "role": "查询分析 Agent", "message": message})


def node_route(state: AgentState) -> dict[str, Any]:
    """判断本轮问题走 SQL 查询还是语义检索。"""
    decision = query_router_service.decide_query_route(
        state["question"],
        state["product_names"],
    )

    return {
        "route": decision["route"],
        "kind": decision["kind"],
        "route_reason": decision["reason"],
    }


def select_query_branch(state: AgentState) -> str:
    """返回第一层条件边的分支名称。"""
    return state["route"]


def _review_fields(sql: str) -> dict[str, str]:
    """识别 SQL 输出中的评价编号、商品编号、评分和正文。

    返回值示例：

    {
        "id": "review_id",
        "product_id": "product_id",
        "rating": "rating",
        "content": "content"
    }

    左边是 reviews 表的原始字段名；
    右边是 SQL 查询结果中的实际列名。
    """

    query = parse_one(sql, read="mysql")

    # 聚合、分组和 DISTINCT 查询不是逐条评价明细。
    if (
        query.args.get("group")
        or query.args.get("distinct")
        or any(query.find_all(exp.AggFunc))
    ):
        return {}

    # 为避免混淆内外层字段，含子查询时不识别评价身份。
    if any(query.find_all(exp.Subquery)):
        return {}

    # 找到 SQL 中使用的全部表。
    tables = list(query.find_all(exp.Table))

    # 只找到 reviews 表。
    review_tables = [table for table in tables if table.name.lower() == "reviews"]

    # 必须且只能出现一个 reviews 表实例。
    # 没有 reviews 或 reviews 自关联时都跳过识别。
    if len(review_tables) != 1:
        return {}

    # 例如 FROM reviews AS r，会得到 {"r"}。
    aliases = {table.alias_or_name.lower() for table in review_tables}

    fields: dict[str, str] = {}

    # 遍历 SELECT 后面的所有输出项。
    for projection in query.expressions:
        # r.id AS review_id 的外层是 Alias，
        # projection.this 才是真正的 r.id。
        column = projection.this if isinstance(projection, exp.Alias) else projection

        # 只识别直接输出的列，不识别 COUNT、CASE、常量等表达式。
        if not isinstance(column, exp.Column):
            continue

        # 情况一：列写了表别名，例如 r.id。
        # 情况二：列没有表名，但整个查询只有 reviews 一张表。
        from_review = column.table.lower() in aliases or (
            not column.table
            and len(tables) == 1
            and tables[0].name.lower() == "reviews"
        )

        original_name = column.name.lower()

        # 只记录后续处理需要的四个字段。
        if from_review and original_name in {
            "id",
            "product_id",
            "rating",
            "content",
        }:
            fields[original_name] = projection.alias_or_name

    # 四个字段缺少任意一个，都不进行后续评价补充。
    return fields if len(fields) == 4 else {}


def _fill_review_create_time(
    rows: list[dict[str, Any]],
    fields: dict[str, str],
) -> list[dict[str, Any]]:
    """为评价明细补齐创建时间。

    模型生成的 SQL 有时只选择 rating/content 等必要字段，导致目标结果表的
    “创建时间”列出现空值。这里只按评价编号回查创建时间，不修改原始评价内容。
    """
    if not rows or not fields:
        return rows

    id_key = fields["id"]
    missing_ids = [
        row.get(id_key)
        for row in rows
        if row.get(id_key) is not None and row.get("create_time") is None
    ]
    if not missing_ids:
        return rows

    try:
        statement = text(
            "SELECT id, create_time FROM reviews WHERE id IN :ids"
        ).bindparams(bindparam("ids", expanding=True))
        with QuerySessionLocal() as db:
            times = {
                row["id"]: row["create_time"]
                for row in db.execute(
                    statement,
                    {"ids": missing_ids},
                ).mappings()
            }
        for row in rows:
            review_id = row.get(id_key)
            if row.get("create_time") is None and review_id in times:
                row["create_time"] = times[review_id]
    except Exception:
        # 补齐失败不应影响原本已经成功的 SQL 查询结果。
        logger.exception("补齐评价创建时间失败")

    return rows


def node_structured_query(state: AgentState) -> dict[str, Any]:
    _progress("structured_query", "正在通过 MCP 生成、校验并执行 SQL…")
    aggregate_intent = bool(AGGREGATE_PATTERN.search(state["question"]))
    try:
        # 仅向SQL工具传入补全规格的问句；状态和运行记录继续保留原问题。
        sql_question = query_router_service.expand_product_aliases(
            state["question"], state["product_names"]
        )
        logger.info(
            "SQL工具输入：图中问题=%r，补全后问题=%r",
            state["question"],
            sql_question,
        )
        sql, rows, truncated = mcp_client.query_mysql(sql_question)
    except nl2sql_service.QueryExecutionError:
        # 两次 SQL 执行均失败时返回失败状态；配置、校验和模型调用异常继续向外抛出。
        logger.exception("SQL 修复后仍失败")
        return {
            "sql": "",
            "structured_rows": [],
            "semantic_rows": [],
            "truncated": False,
            "query_failed": True,
            "aggregate_intent": aggregate_intent,
            "review_fields": {},
        }
    return {
        "sql": sql,
        "structured_rows": rows,
        "semantic_rows": [],
        "truncated": truncated,
        "query_failed": False,
        "aggregate_intent": aggregate_intent,
        "review_fields": _review_fields(sql),
    }


def node_semantic_query(
    state: AgentState,
) -> dict[str, Any]:
    """直接语义查询分支。

    这条路径是路由节点直接选择的语义检索，
    不需要先执行 SQL，也不需要判断是否补充。
    """

    kind = state["kind"]

    kind_label = {
        "product": "商品",
        "review": "评价",
    }.get(kind, "数据")

    _progress(
        "semantic_query",
        f"正在进行{kind_label}语义检索并回查原文…",
    )

    rows = mcp_client.query_chroma(state["question"], state["kind"])
    return {
        "sql": "",
        "structured_rows": [],
        "semantic_rows": rows,
        "truncated": False,
        "query_failed": False,
        "aggregate_intent": False,
        "review_fields": {},
        "target_product_ids": [],
        "need_deepen": False,
    }


def node_judge_deepen(
    state: AgentState,
) -> dict[str, Any]:
    """判断 SQL 查询后是否需要补充语义检索。

    规则：
    1. 按评价编号去重；
    2. 评分不超过 2 分算低分；
    3. 按商品分别统计；
    4. 同一商品至少两条不同低分评价才触发补充。
    """

    fields = state.get("review_fields", {})

    # SQL执行失败，或者无法确认结果是评价明细时，不做补充。
    if state.get("query_failed") or not fields:
        # 仍然给出 0 个目标商品，便于过程区直接核对本轮不会触发补充检索。
        _progress("judge_deepen", "满足补充条件的商品数：0")
        return {
            "need_deepen": False,
            "target_product_ids": [],
        }

    # 取得 SQL 查询结果中对应的实际列名。
    id_field = fields["id"]
    product_id_field = fields["product_id"]
    rating_field = fields["rating"]

    # 按评价编号去重。
    #
    # 示例：
    # 两行 review_id 都是 45，字典中最终只保留一个 45。
    reviews = {
        row[id_field]: row
        for row in state.get("structured_rows", [])
        if row.get(id_field) is not None
    }

    # 统计每个商品分别有多少条低分评价。
    #
    # 例如商品编号序列 [1, 1, 3] 会得到：
    # Counter({1: 2, 3: 1})
    counts = Counter(
        int(row[product_id_field])
        for row in reviews.values()
        if row.get(product_id_field) is not None
        and row.get(rating_field) is not None
        and int(row[rating_field]) <= 2
    )

    # 只保留低分评价条数达到阈值的商品。
    targets = sorted(
        product_id
        for product_id, count in counts.items()
        if count >= LOW_RATING_THRESHOLD
    )

    _progress(
        "judge_deepen",
        f"满足补充条件的商品数：{len(targets)}",
    )

    return {
        "need_deepen": bool(targets),
        "target_product_ids": targets,
    }


def select_after_judge(state: AgentState) -> str:
    """决定进入补充检索还是直接整理结果。"""

    if state.get("need_deepen"):
        return "deepen"

    return "prepare"


def node_deepen_semantic(
    state: AgentState,
) -> dict[str, Any]:
    """只针对目标商品补充检索相关评价。"""

    targets = state.get("target_product_ids", [])

    # 空列表表示没有允许检索的商品。
    # 不能把空列表改成 None，否则会变成全库检索。
    if not targets:
        return {"semantic_rows": []}

    _progress(
        "deepen_semantic",
        "正在检索相关商品的补充评价…",
    )

    rows = mcp_client.query_chroma(state["question"], "review", product_ids=targets)

    return {
        "semantic_rows": rows,
    }


def _json_value(value: Any) -> str:
    """把数据库特殊类型转换为 JSON 可以传输的值。"""

    if isinstance(value, Decimal):
        return str(value)

    # datetime 是 date 的子类，所以必须先判断 datetime。
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")

    if isinstance(value, date):
        return value.isoformat()

    raise TypeError(f"不支持的查询结果类型：{type(value).__name__}")


def node_prepare_result(
    state: AgentState,
) -> dict[str, Any]:
    """合并 SQL 结果和语义候选，生成统一证据和前端表格。"""

    evidence: list[dict[str, Any]] = []

    # 用评价编号保存已经加入的评价，
    # 用于 SQL 评价之间、SQL与语义评价之间的去重。
    reviews: dict[Any, dict[str, Any]] = {}

    fields = state.get("review_fields", {})

    # =========================================================
    # 第一步：先加入全部 SQL 结果
    # =========================================================
    for row in state.get("structured_rows", []):
        # 除了常规的 fields 识别外，带 review_id/rating 的 SQL 行也可能
        # 是评价明细（例如跨商品子查询没有进入 fields 识别）。
        is_review_row = bool(fields) or (
            row.get("review_id") is not None and row.get("rating") is not None
        )
        item = {
            **row,
            "sources": ["sql"],
            "evidence_type": "review" if is_review_row else "sql_result",
        }

        # 只有已经确认是评价明细的 SQL 结果，才按评价ID去重。
        if fields:
            review_id = row.get(fields["id"])

            # 外连接没有匹配到评价时，review_id 可能为空。
            if review_id is not None:
                item.update(
                    {
                        "review_id": review_id,
                        "product_id": row.get(fields["product_id"]),
                        "rating": row.get(fields["rating"]),
                        "content": row.get(fields["content"]),
                    }
                )

                # 如果同一评价已经由 SQL 加入，就不重复追加。
                if review_id in reviews:
                    continue

                reviews[review_id] = item

        evidence.append(item)

    # SQL补充语义检索时，候选必须属于这些目标商品。
    target_product_ids = set(state.get("target_product_ids", []))

    # 当前是不是“SQL之后的补充检索”。
    is_semantic_supplement = state.get("route") == "sql" and bool(target_product_ids)

    # =========================================================
    # 第二步：处理语义候选
    # =========================================================
    for row in state.get("semantic_rows", []):
        raw_similarity = row.get("similarity")

        # 没有相似度的候选不能进入证据。
        if raw_similarity is None:
            continue

        try:
            similarity = float(raw_similarity)
        except (TypeError, ValueError):
            continue

        # 排除 NaN、正负无穷以及低于阈值的候选。
        if not isfinite(similarity) or similarity < MIN_SIMILARITY:
            continue

        # 如果这是 SQL 后面的补充检索，
        # 再次检查候选是否属于目标商品。
        if is_semantic_supplement:
            product_id = row.get("product_id")

            if product_id is None:
                continue

            try:
                normalized_product_id = int(product_id)
            except (TypeError, ValueError):
                continue

            if normalized_product_id not in target_product_ids:
                continue

        # 补充检索一定查评价；
        # 直接语义路由只有 kind=review 时才按评价ID去重。
        is_review_candidate = is_semantic_supplement or state.get("kind") == "review"

        item = {
            **row,
            "similarity": similarity,
            "sources": ["semantic"],
            # 动作规划只接受 review 证据；商品语义候选不能被当成评价。
            "evidence_type": "review" if is_review_candidate else "semantic_result",
        }

        if is_review_candidate:
            review_id = row.get("id")

            if review_id is not None:
                item["review_id"] = review_id

                # 如果 SQL 已有这条评价，只合并来源和相似度。
                existing = reviews.get(review_id)

                if existing is not None:
                    existing["sources"] = list(
                        dict.fromkeys(
                            [
                                *existing.get(
                                    "sources",
                                    [],
                                ),
                                "semantic",
                            ]
                        )
                    )
                    existing["similarity"] = similarity
                    # 描述已在回查时核对原图，双来源合并也要保留这一补充证据。
                    if item.get("image_caption"):
                        existing.update(
                            {"image_caption": item["image_caption"], "img": item["img"]}
                        )
                    continue

                # 防止语义候选自身出现重复评价。
                reviews[review_id] = item

        evidence.append(item)

    # =========================================================
    # 第三步：转换为 JSON 可传输结构
    # =========================================================
    json_rows = json.loads(
        json.dumps(
            evidence,
            ensure_ascii=False,
            default=_json_value,
        )
    )

    # 收集所有行的字段并集，同时保持第一次出现的顺序。
    columns = list(dict.fromkeys(key for row in json_rows for key in row.keys()))

    result = {
        "sql": state.get("sql", ""),
        "columns": columns,
        "rows": json_rows,
        "truncated": state.get(
            "truncated",
            False,
        ),
    }

    return {
        "evidence": json_rows,
        "result": result,
    }


def node_decide_actions(state: AgentState) -> dict[str, Any]:
    # 使用整理后的同一份证据，避免直接把未过滤的语义候选送进规则。
    return action_decision.decide_actions(state)


def node_confirm_gate(state: AgentState) -> dict[str, Any]:
    from langgraph.types import interrupt

    # 只有报告或无动作时无需暂停，后续仍使用同一出口接执行节点。
    if not state.get("need_human_confirm"):
        return {"human_approved": True, "status_message": "低风险计划，无需人工确认"}
    # 恢复时节点会从头执行，interrupt之前只组装数据，不能写库或发通知。
    decision = interrupt(
        {
            "message": "请确认是否执行以下动作",
            "risk_level": state["risk_level"],
            "reason": state["decide_reason"],
            "actions": state["pending_actions"],
        }
    )
    approved = isinstance(decision, dict) and decision.get("approved") is True
    return {
        "human_approved": approved,
        "status_message": (
            "计划已确认，尚未写入业务数据" if approved else "用户已取消，跳过动作"
        ),
    }


def node_execute_actions(state: AgentState) -> dict[str, Any]:
    from app.database import SessionLocal
    from app.services import action_service

    actions = state.get("pending_actions", [])
    # 取消时跳过整组动作，包括报告，不能仅跳过其中的预警。
    if not state.get("human_approved") or not actions:
        return {"actions_executed": [], "status_message": "未执行动作"}
    context = {
        "question": state["question"],
        "user_id": state["user_id"],
        "route": state["route"],
        "risk_level": state["risk_level"],
        "evidence_count": len(state["evidence"]),
    }
    # 事务由执行器统一提交/回滚，节点只负责会话的创建与关闭。
    with SessionLocal() as db:
        executed = action_service.execute_actions(db, actions, context)
    return {
        "actions_executed": executed,
        "status_message": f"已执行 {len(executed)} 个动作",
    }


def node_recent_logs(state: AgentState) -> dict[str, Any]:
    # 用户编号来自API认证后写入的状态，不从问题文本中提取。
    rows = mcp_client.query_logs(state["user_id"])
    # 最近摘要可能包含正在执行的本轮，排除后只保留此前运行。
    rows = [row for row in rows if row["run_id"] != state.get("run_id")]
    _progress("recent_logs", f"已读取本人历史运行摘要{len(rows)}条")
    return {
        "recent_logs": rows,
        "current_agent": "analysis",
        "agent_label": "查询分析 Agent",
    }
