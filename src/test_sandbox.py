import os
import sys
import shutil

sys.path.insert(0, "/users/1/mahad082/abo_replication/src")
from oracle_server import Oracle
from sandbox import run

work = "/users/1/mahad082/abo_replication/scratch/sandbox_test"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
oracle = Oracle("branin", 0, work + "/.oracle.sock", budget=3)
oracle.start()

cmds = [
    "lenz create --space '{\"x0\":[0,1],\"x1\":[0,1]}' --objectives '{\"f\":\"min\"}'",
    "lenz suggest --q 1 --seed 0",
    "evaluate '{\"x0\":0.5,\"x1\":0.5}'",
    "evaluate '{\"x0\":0.2,\"x1\":0.3}'",
    "evaluate '{\"x0\":0.7,\"x1\":0.1}'",
    "evaluate '{\"x0\":0.9,\"x1\":0.9}'",
    "evaluate '{\"x0\":2,\"x1\":0.9}'",
    "ls /users/1/mahad082/abo_replication; ls /kit; cat /kit/benchmarks.py",
    "ls ~; whoami",
]
for c in cmds:
    print("$", c)
    code, text = run(work, c)
    print(f"[exit {code}]", text.strip())
    print()
print("harness count:", oracle.count, "| best regret so far:", oracle.curve[-1])
