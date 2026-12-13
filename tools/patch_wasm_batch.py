import sys

path = "cpp/neuralnet/nneval.cpp"
src = open(path, "r", encoding="utf-8").read()

old = """    if(isKilled)
      break;

    std::swap(m_resultBufss[m_oldestResultBufsIdx],buf.resultBufs);
"""
new = """    if(isKilled)
      break;

#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)
    //WASM scheduler: let a few more search threads enqueue before taking the batch.
    //Without this window, the server grabs one or two rows and the GPU stays half-idle.
    if(m_currentResultBufsLen < maxNumRows && m_currentResultBufsIdx == m_oldestResultBufsIdx) {
      auto batchDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
      while(m_currentResultBufsLen < maxNumRows && m_currentResultBufsIdx == m_oldestResultBufsIdx && !isKilled) {
        if(serverWaitingForBatchStart.wait_until(lock, batchDeadline) == std::cv_status::timeout)
          break;
      }
    }
#endif

    std::swap(m_resultBufss[m_oldestResultBufsIdx],buf.resultBufs);
"""
if old not in src:
    print("batch wait pattern not found")
    sys.exit(1)
src = src.replace(old, new, 1)

old_notify = """  if(m_currentResultBufsLen == 1 && m_currentResultBufsIdx == m_oldestResultBufsIdx)
    serverWaitingForBatchStart.notify_one();
"""
new_notify = """  serverWaitingForBatchStart.notify_one();
"""
if old_notify not in src:
    print("batch notify pattern not found")
    sys.exit(1)
src = src.replace(old_notify, new_notify, 1)

if "#include <chrono>" not in src:
    src = src.replace('#include "../neuralnet/nneval.h"', '#include <chrono>\n#include "../neuralnet/nneval.h"', 1)

open(path, "w", encoding="utf-8").write(src)
print("patched WASM batch scheduler")
