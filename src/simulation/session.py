"""管理自建或借用的 Habitat Simulator 与附属清理动作。"""


class SimulatorSession:
    """明确仿真器的所有权，并保证关闭动作只执行一次。"""

    def __init__(self, *, external=None, factory=None, cleanup_callbacks=()):
        """优先借用外部对象；需要自建时立即调用 factory。"""
        self._callbacks = list(cleanup_callbacks)
        self._owned = external is None
        self._closed = False
        if self._owned and factory is None:
            raise ValueError("缺少 simulator factory")
        self.simulator = external if external is not None else factory()

    def __enter__(self):
        """返回可用的仿真器对象。"""
        return self.simulator

    def register_cleanup(self, callback):
        """添加本次会话拥有的资源清理回调。"""
        if self._closed:
            raise RuntimeError("仿真会话已关闭")
        self._callbacks.append(callback)

    def close(self):
        """逆序执行清理，并仅关闭自建的仿真器。"""
        if self._closed:
            return
        self._closed = True
        failure = None
        for callback in reversed(self._callbacks):
            try:
                callback()
            except Exception as error:
                if failure is None:
                    failure = error
        if self._owned:
            try:
                self.simulator.close()
            except Exception as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure

    def __exit__(self, exc_type, exc, tb):
        """保留业务异常并在退出时清理本次会话。"""
        if exc is not None:
            try:
                self.close()
            except Exception:
                pass
        else:
            self.close()
        return False
