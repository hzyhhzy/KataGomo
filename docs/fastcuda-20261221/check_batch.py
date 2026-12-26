"""Run FastCUDA GTP and benchmark config regressions with a matching model."""
import argparse
import hashlib
import struct
from pathlib import Path
import re
import subprocess
import tempfile


def check(engine, model, work, verbose, raw):
    board = 19
    rule = "basicRule = FREESTYLE"
    cfg = work / "test.cfg"
    sgf = work / "test.sgf"
    moves = ";B[jj];W[jk];W[kj];B[ji];B[ij]"
    sgf.write_text(f"(;GM[1]FF[4]SZ[{board}]{moves})\n")
    base = dict(defaultBoardSize=board, fastcudaTuneMode=1, nnCacheSizePowerOfTwo=14,
                nnMutexPoolSizePowerOfTwo=10, maxVisits=24, logToStderr="true",
                logAllGTPCommunication="false", logSearchInfo="false", ponderingEnabled="false", nnRandomize="false",
                homeDataDir=work.as_posix(), cudaDeviceToUseThread0=0)

    def run(mode, settings, *args):
        cfg.write_text(rule + "\n" + "".join(f"{k} = {v}\n" for k, v in {**base, **settings}.items()))
        cmd = [engine, mode, "-config", str(cfg), "-model", model, *args]
        p = subprocess.run(cmd, input="play b H8\ngenmove w\nquit\n" if mode == "gtp" else "",
                           capture_output=True, text=True, errors="replace", timeout=240)
        log = p.stdout + "\n" + p.stderr
        if verbose or p.returncode or re.search(r"^\?", p.stdout, re.M):
            print(log[-2400:])
        assert p.returncode == 0 and not re.search(r"^\?", p.stdout, re.M), (mode, settings)
        assert "Unused key 'fastcudaNumStreams'" not in log
        return log

    def gtp(t, b, workers=2, **settings):
        log = run("gtp", settings)
        if "stream" in settings:
            assert "Unused key 'stream'" in log, log[-1800:]
        assert f"Using {t} CPU thread(s) for search" in log, log[-1800:]
        lines = [x for x in log.splitlines() if "FastCUDA SM" in x and "initialized:" in x]
        assert len(lines) == workers, lines
        graphs = "true" if settings.get("cudaUseCudaGraphs") == "true" else "false"
        assert all(f"cudaUseCudaGraphs={graphs} " in x for x in lines), lines
        assert all(f"streams={workers} " in x and re.search(rf"\b(?:max)?B={b}\b", x) for x in lines), lines
        print("GTP", settings, "=>", t, b, workers, "OK", flush=True)

    gtp(52, 16)
    gtp(76, 24, nnMaxBatchSize=24, cudaUseCudaGraphs="true")
    gtp(64, 20, numSearchThreads=64, cudaUseCudaGraphs="false")
    gtp(20, 4, numSearchThreads=20, cudaUseCudaGraphs="auto")
    gtp(20, 32, 1, fastcudaNumStreams=1, numSearchThreads=20, nnMaxBatchSize=32)
    gtp(48, 8, 4, fastcudaNumStreams=2, numNNServerThreadsPerModel=2, cudaDeviceToUseThread1=0, nnMaxBatchSize=8)
    gtp(29, 6, 3, fastcudaNumStreams=3, numSearchThreads0=29)
    gtp(52, 16, stream=1)  # The retired key must leave the default unchanged.

    def bench(settings, batches, *flags):
        log = run("benchmark", settings, "-t", "12,34,64", "-v", "48", "-n", "1" if flags else "10", *flags)
        pairs = re.findall(r"FastCUDA numSearchThreads=(\d+) nnMaxBatchSize=(\d+)", log)
        assert [(int(t), int(b)) for t, b in pairs] == list(zip([12, 34, 64], batches)), log[-2000:]
        print("benchmark", settings, flags, "=>", pairs, "OK", flush=True)

    bench({}, [4, 10, 20])
    bench({"fastcudaNumStreams": 1}, [4, 14, 30], "-sgf", str(sgf))
    bench({"nnMaxBatchSize": 8}, [8, 8, 8], "-sgf", str(sgf))

    if raw:
        corpus = work / "batch.raw"
        schedule = [64, 1, 63, 2, 7, 64] + list(range(1, 65)) + [1, 33, 32, 63, 64]
        with open(model, "rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        run("nnrawgate", {"nnMaxBatchSize": 64, "numSearchThreads": 12},
            "-expected-model-sha256", digest.hexdigest(), "-board", str(board),
            "-batch-size", "64", "-same-gpu-concurrency", "2", "-synthetic-rows", "131",
            "-batch-schedule", ",".join(map(str, schedule)), "-output", str(corpus))
        with corpus.open("rb") as f:
            def integers(n=1):
                return struct.unpack(f"<{n}I", f.read(4 * n))

            assert f.read(8) == b"NNRAWG1\0"
            header = integers(19)
            assert header[1:4] == (board, 131, 64)
            f.read(32 + 64)  # Corpus identity and model digest.
            f.read(integers()[0])  # Revision.
            assert integers(header[14]) == (64, 64, 3)
            assert list(integers(header[13])) == schedule
            widths = [4 * dim for dim in header[6:10]]
            reference = [f.read(header[2] * width) for width in widths]
            for rows in schedule:
                assert integers()[0] == rows
                for head, (width, expected) in enumerate(zip(widths, reference)):
                    size = rows * width
                    assert f.read(size) == expected[:size], (rows, head)
            assert not f.read(1)
        print("Raw outputs match at all 64 batch sizes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Also check nnrawgate output for a v102 model")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        check(args.engine, args.model, Path(tmp), args.verbose, args.raw)
