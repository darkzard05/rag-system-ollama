import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from src.common.utils import run_in_background_worker


class TestRunInBackgroundWorker:
    def test_submits_coroutine_to_async_worker(self):
        mock_ctx = MagicMock()
        mock_ctx.session_id = "test_sid"
        mock_coro = AsyncMock()
        mock_future = MagicMock()

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(mock_coro(), "test_session")

            # submit은 세션 전파 래퍼 코루틴을 제출해야 한다
            mock_worker.submit.assert_called_once()
            mock_future.add_done_callback.assert_called_once()

            submitted = mock_worker.submit.call_args[0][0]
            assert asyncio.iscoroutine(submitted)
            asyncio.run(submitted)
            mock_coro.assert_awaited_once()

    def test_callback_triggers_rerun_on_success(self):
        mock_ctx = MagicMock()
        mock_ctx.session_id = "test_sid"
        mock_runtime = MagicMock()
        mock_session_info = MagicMock()
        mock_runtime._session_mgr.get_session_info.return_value = mock_session_info
        mock_future = MagicMock()

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")

            callback = mock_future.add_done_callback.call_args[0][0]

            with patch("streamlit.runtime.get_instance", return_value=mock_runtime):
                callback(mock_future)

            mock_session_info.session.request_rerun.assert_called_once_with(None)

    def test_callback_handles_no_ctx(self):
        mock_future = MagicMock()

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=None,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")

            callback = mock_future.add_done_callback.call_args[0][0]
            callback(mock_future)

    def test_callback_handles_none_session_id(self):
        mock_ctx = MagicMock()
        mock_ctx.session_id = None
        mock_future = MagicMock()

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
            patch("common.async_worker.request_session_rerun") as mock_rerun,
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")

            callback = mock_future.add_done_callback.call_args[0][0]
            callback(mock_future)

            # session_id가 없으면 rerun 요청 자체를 시도하지 않아야 한다.
            mock_rerun.assert_not_called()

    def test_callback_handles_error_without_raising(self):
        mock_ctx = MagicMock()
        mock_ctx.session_id = "test_sid"
        mock_future = MagicMock()
        error = RuntimeError("async task failed")
        mock_future.result.side_effect = error

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
            patch("streamlit.runtime.get_instance", return_value=None),
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")

            callback = mock_future.add_done_callback.call_args[0][0]

            callback(mock_future)

    def test_callback_surfaces_worker_body_error_as_build_error(self):
        # D4: status_logs는 UI가 렌더링하지 않으므로, 워커 본체 실패는
        # build_error 타임라인 메시지로 표면화되어야 한다.
        mock_ctx = MagicMock()
        mock_ctx.session_id = "test_sid"
        mock_future = MagicMock()
        mock_future.result.side_effect = RuntimeError("async task failed")

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
            patch("common.async_worker.request_session_rerun", return_value=True),
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")
            callback = mock_future.add_done_callback.call_args[0][0]

            from core.session import SessionManager

            SessionManager.reset()
            callback(mock_future)

            messages = SessionManager.get_messages("test_sid")
            build_errors = [m for m in messages if m.get("msg_type") == "build_error"]
            assert len(build_errors) == 1
            assert (
                "백그라운드 작업 중 오류가 발생했습니다" in build_errors[0]["content"]
            )

    def test_callback_surfaces_rerun_failure_as_build_error(self):
        # D4: rerun 요청 실패(세션 미발견)도 build_error 메시지로 표면화된다.
        mock_ctx = MagicMock()
        mock_ctx.session_id = "test_sid"
        mock_future = MagicMock()

        with (
            patch(
                "streamlit.runtime.scriptrunner.get_script_run_ctx",
                return_value=mock_ctx,
            ),
            patch("common.async_worker.AsyncWorker") as mock_worker_cls,
            patch("common.async_worker.request_session_rerun", return_value=False),
        ):
            mock_worker = MagicMock()
            mock_worker.submit.return_value = mock_future
            mock_worker_cls.return_value = mock_worker

            run_in_background_worker(AsyncMock(), "test_sid")
            callback = mock_future.add_done_callback.call_args[0][0]

            from core.session import SessionManager

            SessionManager.reset()
            callback(mock_future)

            messages = SessionManager.get_messages("test_sid")
            build_errors = [m for m in messages if m.get("msg_type") == "build_error"]
            assert len(build_errors) == 1
            assert "페이지를 새로고침해 주세요" in build_errors[0]["content"]
