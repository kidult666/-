"""Wait for the local sequential job; keep Windows awake only while monitoring."""
import ctypes,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    previous=None
    for _ in range(360):
        p=ROOT/'artifacts/progress.json'
        state=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
        signature=(state.get('stage'),state.get('status'))
        if signature!=previous:
            print(time.strftime('%Y-%m-%d %H:%M:%S'),state,flush=True); previous=signature
        if state.get('status')=='completed': break
        if state.get('status')=='failed': sys.exit(1)
        time.sleep(20)
    else: sys.exit('Monitoring timeout; original job was NOT killed. Check progress/logs.')
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
