import os
import json
import socket
import threading

from benchmarks import PROBLEMS, problem_shift, problem_value, problem_regret
import cbfun


class Oracle:
    """Evaluation service. Runs outside the sandbox, so the function never enters it.
    Handles the single-objective problems as before, plus the multi-metric cbfun problems."""

    def __init__(self, name, seed, sock_path, budget=None):
        self.name = name
        self.dim = PROBLEMS[name]["dim"]
        self.names = [f"x{i}" for i in range(self.dim)]
        self.cb = cbfun.Problem(name, seed) if name in cbfun.NAMES else None
        self.shift = None if self.cb else problem_shift(name, seed)
        self.budget = budget or PROBLEMS[name]["budget"]
        self.count = 0
        self.best = float("inf")
        self.curve = []
        if os.path.exists(sock_path):
            os.remove(sock_path)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(sock_path)
        os.chmod(sock_path, 0o600)
        self.srv.listen(1)
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def _reply(self, conn, obj):
        conn.sendall((json.dumps(obj) + "\n").encode())

    def _loop(self):
        while True:
            conn, _ = self.srv.accept()
            try:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                self._handle(conn, data.decode())
            except Exception as e:
                self._reply(conn, {"ok": False, "command": "evaluate", "error": str(e)})
            finally:
                conn.close()

    def _handle(self, conn, line):
        cfg = json.loads(line)
        if set(cfg) != set(self.names):
            raise ValueError(f"config must have exactly the parameters {self.names}")
        for k in self.names:
            if not (0.0 <= float(cfg[k]) <= 1.0):
                raise ValueError(f"{k} must be in [0, 1]")
        if self.count >= self.budget:
            self._reply(conn, {"ok": False, "command": "evaluate",
                               "error": "evaluation budget exhausted",
                               "n_evaluations": self.count, "budget": self.budget})
            return
        x = [float(cfg[k]) for k in self.names]
        if self.cb:
            metrics, cv = self.cb.evaluate(x)
            self.curve.append(cv)
        else:
            value = problem_value(self.name, x, self.shift)
            self.best = min(self.best, value)
            self.curve.append(problem_regret(self.name, self.best))
            metrics = {"f": value}
        self.count += 1
        self._reply(conn, {"ok": True, "command": "evaluate", "result": {
            "metrics": metrics, "n_evaluations": self.count,
            "budget": self.budget, "remaining": self.budget - self.count}})
