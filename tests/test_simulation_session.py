"""验证仿真器自建、借用与异常清理契约。"""

import unittest

from src.simulation.session import SimulatorSession


class SimulatorSessionTest(unittest.TestCase):
    """隔离仿真运行时检查所有权与清理顺序。"""

    def test_external_takes_precedence_over_factory(self):
        """借用外部对象时不调用 factory，也不关闭外部对象。"""
        events = []
        simulator = type("Simulator", (), {"close": lambda self: events.append("close")})()
        with SimulatorSession(external=simulator,
                              factory=lambda: events.append("factory")) as borrowed:
            self.assertIs(borrowed, simulator)
        self.assertEqual(events, [])

    def test_owned_simulator_closes_once_and_reverses_cleanup(self):
        """自建对象只关闭一次，回调按资源创建顺序的逆序运行。"""
        events = []
        simulator = type("Simulator", (), {"close": lambda self: events.append("close")})()
        session = SimulatorSession(factory=lambda: simulator)
        session.register_cleanup(lambda: events.append("first"))
        session.register_cleanup(lambda: events.append("second"))
        session.close()
        session.close()
        self.assertEqual(events, ["second", "first", "close"])

    def test_original_failure_survives_cleanup_failure(self):
        """退出时清理失败不得掩盖原有的业务错误。"""
        def fail_close(_):
            """模拟关闭异常。"""
            raise RuntimeError("cleanup")

        simulator = type("Simulator", (), {"close": fail_close})()
        with self.assertRaisesRegex(ValueError, "original"):
            with SimulatorSession(factory=lambda: simulator) as _:
                raise ValueError("original")


if __name__ == "__main__":
    unittest.main()
