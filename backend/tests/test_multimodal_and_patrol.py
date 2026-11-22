"""多模态晒图安全校验/防篡改缓存 与 SSE 对话入口守卫单元测试。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.multimodal import image_caption
from app.services import chat_service


def _parse_sse(frames: list[str]) -> list[tuple[str, dict]]:
    events = []
    for frame in frames:
        ev_line, data_line = frame.strip().split("\n", 1)
        events.append((ev_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: "))))
    return events


class TestMultimodalAndChatEntry(unittest.TestCase):
    def test_image_path_traversal_and_remote_url_rejected(self) -> None:
        bad_paths = [
            "http://evil.com/a.jpg",
            "https://evil.com/a.png",
            "C:/Windows/System32/drivers/etc/hosts",
            "/uploads/../../backend/.env",
            "/uploads/../config.py",
            "/uploads/nonexistent_file_xyz.jpg",
        ]
        for path in bad_paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    image_caption.image_bytes(path)

    def test_image_caption_cache_hit_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_upload = Path(tmpdir) / "uploads"
            tmp_cache = Path(tmpdir) / "cache"
            tmp_upload.mkdir()
            img_file = tmp_upload / "sample.jpg"
            img_file.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes-v1")

            with (
                patch.object(image_caption, "UPLOAD_DIR", tmp_upload),
                patch.object(image_caption, "CACHE_DIR", tmp_cache),
                patch.object(
                    image_caption, "caption_image", return_value="黑色杯盖有明显裂纹"
                ) as mock_vision,
            ):
                # 首次调用走视觉模型并原子写缓存
                r1 = image_caption.describe_for_index("/uploads/sample.jpg")
                self.assertEqual(r1["image_caption"], "黑色杯盖有明显裂纹")
                self.assertEqual(mock_vision.call_count, 1)

                # 二次调用命中本地 SHA-256 缓存，不重复请求视觉模型
                r2 = image_caption.describe_for_index("/uploads/sample.jpg")
                self.assertEqual(r2, r1)
                self.assertEqual(mock_vision.call_count, 1)

                # 原图未修改 -> verified_caption 校验通过
                verified = image_caption.verified_caption(r1, "/uploads/sample.jpg")
                self.assertEqual(verified["image_caption"], "黑色杯盖有明显裂纹")

                # 模拟原图内容被替换篡改 -> SHA-256 不一致，绝不返回旧图描述！
                img_file.write_bytes(b"\xff\xd8\xff\xe0tampered-jpeg-bytes-v2")
                self.assertNotEqual(
                    hashlib.sha256(img_file.read_bytes()).hexdigest(),
                    r1["image_sha256"],
                )
                self.assertEqual(image_caption.verified_caption(r1, "/uploads/sample.jpg"), {})

    def test_chat_stream_blocks_empty_and_smalltalk_with_zero_llm_calls(self) -> None:
        # 1) 空白输入直接报错不创建运行
        empty_events = _parse_sse(list(chat_service.stream_chat("   ", user_id=1)))
        self.assertEqual(empty_events[0][0], "error")

        # 2) 寒暄输入在入口零模型拦截，不创建 AgentRun
        with (
            patch("app.services.query_router_service.load_product_names", return_value=["轻云运动跑鞋"]),
            patch("app.observability.service.create_run") as mock_create_run,
            patch("app.services.llm_service.stream_text") as mock_llm,
        ):
            frames = list(chat_service.stream_chat("你好呀", user_id=1))
            events = _parse_sse(frames)
            self.assertEqual([e[0] for e in events], ["status", "token", "done"])
            self.assertTrue(events[-1][1]["handled_at_entry"])
            mock_create_run.assert_not_called()
            mock_llm.assert_not_called()

    def test_chat_stream_clarifies_ambiguous_other_products(self) -> None:
        with (
            patch("app.services.query_router_service.load_product_names", return_value=["轻云运动跑鞋"]),
            patch("app.observability.service.create_run", return_value=99),
            patch("app.observability.service.finish_run"),
        ):
            frames = list(chat_service.stream_chat("看看其它商品的评价", user_id=1))
            events = _parse_sse(frames)
            token_text = "".join(d.get("content", "") for ev, d in events if ev == "token")
            self.assertIn("请明确查询范围", token_text)
            self.assertEqual(events[-1][0], "done")
            self.assertIsNone(events[-1][1]["result"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
