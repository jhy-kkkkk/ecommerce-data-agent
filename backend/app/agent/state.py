from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # 用户问题和路由结果
    question: str
    product_names: list[str]
    route: str
    kind: str
    route_reason: str

    # 分开保存查询结果，防止补充检索覆盖 SQL 数据和截断标记。（两种查询的结果）
    sql: str
    structured_rows: list[dict[str, Any]]  # 保存 SQL 查询返回的结构化结果。
    semantic_rows: list[dict[str, Any]]  # 保存向量检索返回的语义候选。
    truncated: bool
    # query_failed 标记两次 SQL 执行均失败；aggregate_intent 只用于选择失败提示。
    query_failed: bool  # 表示原 SQL 和修复后的 SQL 是否都执行失败。
    aggregate_intent: bool  # 表示用户问的是不是统计类问题。

    # 判断是否需要语义补充
    review_fields: dict[str, str]  # 保存“标准评价字段”和“SQL 实际输出列名”的对应关系。
    target_product_ids: list[int]  # 保存需要进行语义补充检索的商品 ID。
    need_deepen: bool  # 表示是否需要进行补充语义检索。
    # 整理节点产出统一证据和前端表格，供模型回答与 SSE 使用。
    evidence: list[dict[str, Any]]  # 保存 SQL 和语义检索合并后的统一证据。
    result: dict[str, Any]  # 保存发送给前端表格组件的数据。

    # 动作只保存计划，低分条数按商品分别记录，不代表全库统计。
    pending_actions: list[dict[str, Any]]
    risk_level: str
    need_human_confirm: bool
    low_rating_counts: dict[str, int]
    decide_reason: str

    # 每次图执行绑定用户；thread_id由调用配置提供，不依靠历史文本鉴权。
    user_id: int
    human_approved: bool
    status_message: str
    # 白名单执行器成功提交后返回的报告/预警编号或复核状态。
    actions_executed: list[dict[str, Any]]
    # 角色标识用于过程展示，不是另一个会话或独立数据库。
    current_agent: str
    agent_label: str
    # 持久化运行编号与线程关联，确认恢复继续追加同一运行的步骤。
    run_id: int
    # 历史摘要只用于过程回看，不混入本轮证据或动作计数。
    recent_logs: list[dict[str, Any]]
