import io
for p in ['docs/wasm/dist/gtp-wasm-nn.cfg','docs/wasm/dist/gtp-wasm.cfg']:
    with io.open(p,encoding='utf-8') as f: s=f.read()
    if 'chosenMoveTemperatureEarly = 0.0' not in s:
        s += '\n# deterministic best move for gomoku\nchosenMoveTemperatureEarly = 0.0\nchosenMoveTemperature = 0.0\nchosenMoveTemperatureHalflife = 1\n'
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
print('cfg ok')
