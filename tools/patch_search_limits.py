from pathlib import Path
import sys
sys.path.insert(0, 'tools')

p = Path('cpp/wasm_bridge.cpp')
s = p.read_text()
old = '    TimeControls tc = TimeControls::absoluteTime(seconds > 0 ? seconds : 3.0);'
new = '''    Search* searchLimits = const_cast<Search*>(g_bot->getSearch());
    if(searchLimits != nullptr) {
      searchLimits->searchParams.maxTime = seconds > 0 ? seconds : 3.0;
      searchLimits->searchParams.maxVisits = ((int64_t)1) << 50;
      searchLimits->searchParams.maxPlayouts = ((int64_t)1) << 50;
    }
    TimeControls tc;'''
if old not in s:
    raise SystemExit('time-control anchor not found')
p.write_text(s.replace(old, new, 1))
print('patched search limits')

import patch_wasm_batch
