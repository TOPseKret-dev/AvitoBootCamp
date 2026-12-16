"""Kill our own job early on pressure. Run in an isolated transient user unit."""
import os,signal,sys,subprocess,time,json
from pathlib import Path

def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20

def pressure(resource):
    return float(Path('/proc/pressure/'+resource).read_text().split('avg10=')[1].split()[0])

if available()<16 or pressure('memory')>1:
    sys.exit('Insufficient headroom for an isolated job')
t=time.monotonic()
job=subprocess.Popen(sys.argv[1:],start_new_session=True)
group=Path('/sys/fs/cgroup'+Path('/proc/self/cgroup').read_text().strip().split('::')[1])
low=available()
peak=0
while job.poll() is None:
    low=min(low,available())
    peak=max(peak,pressure('memory'))
    if low<10 or peak>3 or pressure('io')>55:
        print('stop at pressure threshold',low,peak,pressure('io'),flush=True)
        os.killpg(job.pid,signal.SIGTERM)
        try:job.wait(timeout=4)
        except subprocess.TimeoutExpired:os.killpg(job.pid,signal.SIGKILL)
        break
    time.sleep(.7)
print(json.dumps(dict(seconds=round(time.monotonic()-t,2),min_free_gib=round(low,2),
                      peak_psi=peak,cgroup_peak=int((group/'memory.peak').read_text()),exit=job.wait())),flush=True)
sys.exit(job.returncode)
