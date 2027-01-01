"""Scheduling only: at most two run.py processes score at the same time (memory). It pauses and resumes my own run.py processes; no calculation is changed."""
import os,signal,subprocess,time
held=set()
while not os.path.exists('/root/rt/ALLDONE2'):
    P=[]
    for l in subprocess.run(['pgrep','-af','repeat_training/run.py'],capture_output=True,text=True).stdout.splitlines():
        a=l.split()
        if a[1]=='python3' and a[2].endswith('repeat_training/run.py'):
            f=a[-1].replace('.npz','.log'); t=open(f).read() if os.path.exists(f) else ''
            if 'shuffled' in t and 'done' not in t: P.append((os.path.getmtime(f),int(a[0])))
    run=[p for _,p in sorted(P)]; act=[p for p in run if p not in held]
    for p in act[2:]: os.kill(p,signal.SIGSTOP); held.add(p)
    for p in [p for p in run if p in held][:max(0,2-len(act))]: os.kill(p,signal.SIGCONT); held.discard(p)
    held&=set(run); time.sleep(.5)
