"""按外部源码记录的提交补齐 Habitat-GS 子模块。"""

import concurrent.futures
from pathlib import Path
import subprocess


def main():
    """读取本地 .gitmodules 与 Git tree，并并发获取缺失的子模块提交。"""
    root = Path(__file__).resolve().parents[2] / "third_party/habitat-gs"
    text = subprocess.check_output(
        ["git", "config", "--file", ".gitmodules", "--get-regexp", "submodule.*.url"],
        cwd=root, text=True)
    urls = {line.split()[0].removeprefix("submodule.").removesuffix(".url"):
            line.split()[1] for line in text.splitlines()}
    links = subprocess.check_output(
        ["git", "ls-tree", "HEAD", "src/deps/"], cwd=root, text=True)
    jobs = []
    for line in links.splitlines():
        mode, kind, sha, path = line.split()
        if mode == "160000" and path not in (
                "src/deps/bullet3", "src/deps/rlr-audio-propagation"):
            jobs.append((path, sha, urls[path]))

    def run(job):
        """在目标子目录拉取固定提交并写出该子模块的诊断日志。"""
        path, sha, url = job
        target = root / path
        target.mkdir(exist_ok=True)
        log_dir = root.parent / "data/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / f"fetch-{target.name}.log").open("w") as log:
            def cmd(*args):
                """将 Git 输出写入本子模块的诊断日志。"""
                return subprocess.run(args, cwd=target, stdout=log, stderr=log).returncode

            if not (target / ".git").exists():
                cmd("git", "init")
                cmd("git", "remote", "add", "origin", url)
            for _ in range(3):
                if (cmd("git", "cat-file", "-e", sha)
                        and cmd("git", "-c", "http.version=HTTP/1.1",
                                "fetch", "--depth", "1", "origin", sha)):
                    continue
                if not cmd("git", "checkout", "--detach", sha):
                    print(path, "OK", flush=True)
                    return
            raise RuntimeError(path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for _ in executor.map(run, jobs):
            pass


if __name__ == "__main__":
    main()
