import sys
import json
import socket

SOCK = "/work/.oracle.sock"


def fail(msg):
    print(json.dumps({"ok": False, "command": "evaluate", "error": msg}))
    sys.exit(1)


if len(sys.argv) != 2:
    fail("usage: evaluate '{\"x0\": 0.5, \"x1\": 0.5}'")
try:
    config = json.loads(sys.argv[1])
except Exception as e:
    fail(f"config is not valid JSON: {e}")
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(SOCK)
except Exception as e:
    fail(f"cannot reach the evaluator: {e}")
s.sendall((json.dumps(config) + "\n").encode())
data = b""
while not data.endswith(b"\n"):
    chunk = s.recv(4096)
    if not chunk:
        break
    data += chunk
print(data.decode().strip())
