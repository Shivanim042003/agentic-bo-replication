import shutil
import subprocess

BASE = "/users/1/mahad082/abo_replication"
ENV = f"{BASE}/env"
KIT = f"{BASE}/kit_prior"
SIF = f"{BASE}/containers/ubuntu.sif"
MAX_OUT = 4000


def run(workdir, command, timeout=180):
    """Run a shell command inside the sealed container. Returns (exit_code, output)."""
    apptainer = shutil.which("apptainer")
    if apptainer is None:
        raise RuntimeError("apptainer not found: run 'module load apptainer/current' first")
    cmd = [apptainer, "exec", "--net", "--network", "none", "--containall", "--cleanenv", "--no-home",
           "--bind", f"{ENV}:{ENV}:ro", "--bind", f"{KIT}:/kit:ro",
           "--bind", f"{workdir}:/work", "--pwd", "/work",
           "--env", "PATH=/kit/bin:/usr/local/bin:/usr/bin:/bin",
           "--env", "LENZ_STATE=/work/state.json",
           "--env", "OMP_NUM_THREADS=1", "--env", "MKL_NUM_THREADS=1",
           SIF, "bash", "-c", command]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        text = r.stdout + r.stderr
        code = r.returncode
    except subprocess.TimeoutExpired:
        text, code = "command timed out", 124
    if len(text) > MAX_OUT:
        text = text[:MAX_OUT] + "\n...[output truncated]"
    return code, text
