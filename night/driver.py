# Runs on the GPU server, read from stdin (never a file there). Settings are prepended by night.sh: KEY, SMOKE, HOURS.
# Jobs: "idle" ones run only while no other process uses the GPU and are stopped and retried if one appears; "share" ones
# may run beside others with a memory cap, and are stopped if others run short. Nothing else on the machine is touched.
import json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time
HOME = os.path.expanduser("~"); D = HOME + "/kalpit/gdn_night"; PY = HOME + "/kalpit/gdn_env/bin/python"; KIT = HOME + "/kalpit/gdn_kit/gdn_kernel_challenge"
if os.fork(): os._exit(0)
os.setsid()
if os.fork(): os._exit(0)
os.umask(0o077); os.chdir("/")
fd = os.open(D + "/driver.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND); nul = os.open("/dev/null", os.O_RDONLY); os.dup2(nul, 0); os.dup2(fd, 1); os.dup2(fd, 2)
T0 = time.time(); END = T0 + HOURS * 3600; FALLBACK = END - 2.5 * 3600
KEEP = re.compile(r"^(B1|RECUR|TUNE|FUZZ|QUANT|KERNELS|PREFILL|\[e2e\]|\[\w+\] +(correctness|[0-9x]+:)|\w+ +correct +|\w+ +FAILED|end-to-end)")
open(D + "/pid", "w").write(str(os.getpid()))
def log(*a): print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)
def q(*a): return subprocess.run(["nvidia-smi", *a, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
def others(mine=()): return [int(p) for p in q("--query-compute-apps=pid") if p.strip().isdigit() and int(p) not in mine]
def gpu(): f, u = q("--query-gpu=memory.free,utilization.gpu")[0].split(","); return int(f), int(u)
def idle(): return not others() and gpu()[1] <= 5
def group(pg):
    out = subprocess.run(["ps", "-o", "pid=", "-g", str(pg)], capture_output=True, text=True).stdout.split(); return {int(p) for p in out}
def crypt(args, data): 
    r, w = os.pipe(); os.write(w, KEY.encode() + b"\n"); os.close(w)
    try: return subprocess.run(["openssl", "enc", "-aes-256-cbc", "-pbkdf2", *args, "-pass", f"fd:{r}"], input=data, capture_output=True, pass_fds=(r,), check=True).stdout
    finally: os.close(r)
LIVE = {}
def clean():
    p = LIVE.pop("p", None)
    if p and p.poll() is None:
        try: os.killpg(p.pid, signal.SIGKILL); p.wait(20)
        except Exception: pass
    w = LIVE.pop("w", None)
    if w: shutil.rmtree(w, ignore_errors=True)
def bye(*_): log("stopped"); clean(); os._exit(0)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(s, bye)
def run(name, mode, cmd, limit, shared):
    """returns done | busy | failed"""
    W = LIVE["w"] = tempfile.mkdtemp(prefix=".k.", dir="/dev/shm")
    try:
        os.mkdir(W + "/sub"); os.mkdir(W + "/c")
        subprocess.run(["tar", "-xzf", "-", "-C", W + "/sub"], input=crypt(["-d"], open(D + "/bundle.enc", "rb").read()), check=True, stderr=subprocess.DEVNULL)
        env = dict(os.environ, TRITON_CACHE_DIR=W + "/c/t", TORCHINDUCTOR_CACHE_DIR=W + "/c/i", CUDA_CACHE_PATH=W + "/c/n", XDG_CACHE_HOME=W + "/c", TMPDIR=W + "/c", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=KIT + ":" + W + "/sub", GDN_MODEL_PATH=HOME + "/kalpit/models/Qwen3.5-0.8B", GDNK_MEMFRAC="0.40" if shared else "0.80")
        ev = cmd[0] == "evaluate"; full = [PY, KIT + "/evaluate.py", W + "/sub", "--out", W + "/score.json", *cmd[1:]] if ev else [PY, *cmd]
        out = open(W + "/out", "wb"); t = time.time()
        p = LIVE["p"] = subprocess.Popen(full, cwd=KIT if ev else W + "/sub", env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); why = None
        while p.poll() is None:
            time.sleep(4)
            if mode == "idle" and not shared and others(group(p.pid)): why = "busy"
            elif shared and gpu()[0] < 1500: why = "busy"
            elif time.time() - t > limit: why = "timeout"
            elif time.time() > END: why = "deadline"
            if why: os.killpg(p.pid, signal.SIGKILL); p.wait(); break
        text = open(W + "/out", "rb").read(); lines = [l[:400] for l in text.decode(errors="replace").splitlines() if KEEP.match(l)]
        open(f"{D}/logs/{name}.{int(t)}.enc", "wb").write(crypt(["-e"], text))           # full output may quote source lines
        tag = "shared-GPU" if shared else "idle-GPU"; note = f"{why or 'exit ' + str(p.returncode)}, {time.time() - t:.0f} s, {tag}"
        with open(D + "/results.txt", "a") as f: f.write(f"### {name} ({note}) {time.strftime('%m-%d %H:%M')}\n" + "\n".join(lines) + "\n")
        if ev and os.path.exists(W + "/score.json"): shutil.copy(W + "/score.json", f"{D}/{name}.{tag}.json")
        log(name, note); return "busy" if why == "busy" else "done" if p.returncode == 0 or why in ("timeout", "deadline") else "failed"
    finally: clean()
S = SMOKE; J = [
    ("eval_1", "idle", ["evaluate"] + ["--quick"] * S, 900), ("tune_decode1", "idle", ["tools/night_tune.py", "decode1"] + ["quick"] * S, 1900), ("tune_decode32", "idle", ["tools/night_tune.py", "decode32"] + ["quick"] * S, 1900),
    ("tune_prefill", "idle", ["tools/night_tune.py", "prefill"] + ["quick"] * S, 1900), ("tune_slots", "idle", ["tools/night_tune.py", "slots"] + ["quick"] * S, 1900), ("eval_2", "idle", ["evaluate"], 900), ("eval_3", "idle", ["evaluate"], 900),
    ("acc_wiki", "share", ["tools/quant_study.py", "n=" + ("1" if S else "22"), "src=wiki", "real"], 1800), ("fuzz_1", "share", ["tools/night_fuzz.py", "20" if S else "2400", "11"], 3000),
    ("acc_eval", "share", ["tools/quant_study.py", "n=22", "src=eval", "real"], 1800), ("acc_halfscale", "share", ["tools/quant_study.py", "n=22", "src=wiki", "realhs"], 1800), ("acc_code", "share", ["tools/quant_study.py", "n=22", "src=code", "real"], 1800),
    ("fuzz_2", "share", ["tools/night_fuzz.py", "3600", "22"], 4200)]
if S: J = [j for j in J if j[0] in ("tune_slots", "acc_wiki")]
if FINAL is True: J = [("facts", "idle", ["tools/facts.py"], 300)] + [(f"final_{i}", "idle", ["evaluate"], 900) for i in (1, 2, 3)]
if FINAL == "b1": J = [(f"b1_{m}", "idle", ["tools/b1_test.py", "1500", m], 1900) for m in ("gdn", "norm", "all")] + [("tune_decode1", "idle", ["tools/night_tune.py", "decode1"], 1900), ("tune_decode32", "idle", ["tools/night_tune.py", "decode32"], 1900),
    ("tune_prefill", "idle", ["tools/night_tune.py", "prefill"], 1900), ("eval_1", "idle", ["evaluate"], 900), ("fuzz", "share", ["tools/night_fuzz.py", "2400", "55"], 3000)]
todo = [list(j) + [0] for j in J]; log("start", [j[0] for j in todo], f"until {time.strftime('%m-%d %H:%M', time.localtime(END))}")
def status(x): open(D + "/STATUS", "w").write(f"{time.strftime('%m-%d %H:%M:%S')} {x}\nleft: {', '.join(j[0] for j in todo) or 'nothing'}\n")
while todo and time.time() < END - 60 and not os.path.exists(D + "/STOP"):
    try:
        late = time.time() > FALLBACK or S; pick = None; shared = False
        if any(j[1] == "idle" for j in todo) and idle():
            time.sleep(2 if S else 20)
            if idle(): pick = next(j for j in todo if j[1] == "idle")
        if not pick and gpu()[0] > 10000:
            pick = next((j for j in todo if j[1] == "share" or late), None); shared = pick is not None
        if not pick: status("waiting for the GPU"); time.sleep(5 if S else 60); continue
        status("running " + pick[0]); r = run(*pick[:4], shared); pick[4] += 1; todo.remove(pick)
        if r == "busy" and pick[4] < 8 or r == "failed" and pick[4] < 2: todo.append(pick)
        time.sleep(3 if S else 90)                                                      # leave the GPU free for others in between
    except Exception as e: log("driver error", type(e).__name__, str(e)[:200]); clean(); time.sleep(30)
status("FINISHED" if not todo else "stopped at the deadline" if time.time() > END - 90 else "stopped"); log("finished; not run:", [j[0] for j in todo]); clean()
