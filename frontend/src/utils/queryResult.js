// 普通结果中隐藏的技术字段和内部证据字段。
export const HIDDEN_RESULT_COLUMNS = new Set([
  'img',
  'update_time',
  'sources',
  'similarity',
  'evidence_type'
])

// 评价明细的固定展示列。顺序与结果页设计一致：
// #、review_id、商品编号、评分、评价内容、创建时间。
const REVIEW_RESULT_COLUMNS = [
  'review_id',
  'product_id',
  'rating',
  'content',
  'create_time'
]

/**
 * 判断当前结果是否为评价明细。
 * 评价明细可能来自 SQL，也可能来自评价语义检索；
 * 用 review_id，或 rating + content 作为识别条件，避免把统计结果当成明细。
 */
function isReviewResult(columns) {
  return (
    columns.includes('review_id') ||
    (columns.includes('rating') &&
      columns.includes('content') &&
      !columns.includes('review_count'))
  )
}

/**
 * 返回结果中需要展示的列。
 * 评价明细只展示固定业务列；其他查询隐藏证据和技术字段。
 * 如果查询只选了被隐藏的技术字段，则原样返回，避免表格没有列。
 */
export function getVisibleColumns(result) {
  const columns = Array.isArray(result?.columns) ? result.columns : []

  if (isReviewResult(columns)) {
    return REVIEW_RESULT_COLUMNS.filter((column) => columns.includes(column))
  }

  const visible = columns.filter((column) => !HIDDEN_RESULT_COLUMNS.has(column))
  return visible.length ? visible : columns
}
