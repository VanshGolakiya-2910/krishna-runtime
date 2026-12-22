"""run_python — execute Python in a throwaway, network-less Docker container.

Threat model: the code is written by a model that may have read attacker-controlled web
pages, so treat it as hostile. Every run is a fresh container with:

  --network none            no exfiltration, no reaching Ollama / LAN / metadata
  --read-only + tmpfs /tmp  nothing persists; no host mounts at all
  --cap-drop ALL, no-new-privileges, user 65534 (nobody)
  memory (no swap), cpus, pids, nofile, fsize limits
  wall-clock timeout → docker kill

The code goes in on stdin, so nothing is written to the host. The caller needs access to
the Docker daemon, which is root-equivalent: run this service on a trusted host only,
never expose it publicly, and never mount the Docker socket into a container that runs
untrusted code.
"""
from __future__ import annotations

import asyncio
import shutil
import uuid

from pydantic import BaseModel, Field

from tool_service.config import settings
from tool_service.contract import ToolError, ToolResult, tool

MAX_CODE_CHARS = 20_000
MAX_CAPTURE_BYTES = 1_000_000          # per stream; beyond this the container is killed


def docker_args(name: str) -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--memory", settings.SANDBOX_MEMORY, "--memory-swap", settings.SANDBOX_MEMORY,
        "--cpus", settings.SANDBOX_CPUS, "--pids-limit", "64",
        "--ulimit", "nofile=256:256", "--ulimit", "fsize=33554432:33554432",
        "--ipc", "none", "--log-driver", "none",
        "--label", "krishna.sandbox=1",
        settings.SANDBOX_IMAGE,
    ]


def _clip(s: str, n: int) -> tuple[str, bool]:
    if len(s) <= n:
        return s, False
    head, tail = s[: n * 2 // 3], s[-n // 3:]
    return f"{head}\n… [{len(s) - n} chars cut] …\n{tail}", True


async def _kill(name: str) -> None:
    p = await asyncio.create_subprocess_exec("docker", "kill", name,
                                             stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await p.wait()


class RunPythonArgs(BaseModel):
    code: str = Field(description="Complete Python 3.11 program. Print what you want to see — only stdout/stderr "
                                  "are returned. numpy, pandas and sympy are installed. No internet, no files persist.")


@tool("run_python",
      "Run Python code in an isolated sandbox and get its printed output. Use it for data processing, "
      "simulations, checking code, or maths too complex for the calculator. No network access.",
      RunPythonArgs, timeout_s=settings.SANDBOX_TIMEOUT_S + 15)
async def run_python(args: RunPythonArgs) -> ToolResult:
    if len(args.code) > MAX_CODE_CHARS:
        raise ToolError(f"Code too long (max {MAX_CODE_CHARS} characters).")
    if shutil.which("docker") is None:
        raise ToolError("Code execution is not available on this machine (no Docker).")

    name = f"krishna-sbx-{uuid.uuid4().hex[:12]}"
    proc = await asyncio.create_subprocess_exec(
        *docker_args(name), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    # Pumps drain stdout/stderr for the container's whole life. They must keep reading
    # even while it is being killed: if the pipe stops being read, `docker run` blocks on
    # its write, the daemon's attach stream backs up, and `docker kill` hangs.
    out, err = bytearray(), bytearray()
    flooded = timed_out = False
    killer: asyncio.Task | None = None

    def kill_soon() -> None:
        nonlocal killer
        if killer is None:
            killer = asyncio.create_task(_kill(name))

    async def pump(stream, buf: bytearray) -> None:
        nonlocal flooded
        while chunk := await stream.read(65536):
            if len(buf) < MAX_CAPTURE_BYTES:
                buf.extend(chunk[: MAX_CAPTURE_BYTES - len(buf)])
            elif not flooded:                 # output flood: stop the program, keep discarding
                flooded = True
                kill_soon()

    async def feed() -> None:
        try:
            proc.stdin.write(args.code.encode())
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            proc.stdin.close()

    pumps = [asyncio.create_task(pump(proc.stdout, out)), asyncio.create_task(pump(proc.stderr, err))]
    feeder = asyncio.create_task(feed())
    try:
        try:
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=settings.SANDBOX_TIMEOUT_S)
        except asyncio.TimeoutError:
            timed_out = True
            kill_soon()
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        await asyncio.wait(pumps, timeout=5)
    finally:
        if proc.returncode is None:           # cancelled or crashed: never leave a container behind
            kill_soon()
        for t in (*pumps, feeder):
            t.cancel()
        if killer is not None:
            await asyncio.shield(killer)
    out, err = bytes(out), bytes(err)

    code = proc.returncode
    stdout = out.decode(errors="replace")
    stderr = err.decode(errors="replace")
    if code == 125 or "Unable to find image" in stderr or "permission denied" in stderr.lower() and "docker" in stderr.lower():
        raise ToolError("The code sandbox isn't set up (build tool-service/sandbox) or Docker isn't accessible.")

    budget = settings.SANDBOX_MAX_OUTPUT_CHARS
    so, t1 = _clip(stdout, budget)
    se, t2 = _clip(stderr, budget // 2)
    if flooded:
        status = "Stopped: the program printed more than 1 MB. Print a summary instead."
    elif timed_out:
        status = f"Stopped: exceeded the {settings.SANDBOX_TIMEOUT_S:.0f}s time limit."
    elif code == 137:
        status = f"Killed: exceeded the {settings.SANDBOX_MEMORY} memory limit (or was stopped)."
    elif code == 0:
        status = "Exit code 0."
    else:
        status = f"Exit code {code} (the program raised an error — see stderr)."
    parts = [status]
    parts.append(f"stdout:\n{so}" if so.strip() else "stdout: (empty — did you forget to print?)")
    if se.strip():
        parts.append(f"stderr:\n{se}")
    return ToolResult(ok=(code == 0 and not timed_out and not flooded), tool="run_python", content="\n\n".join(parts),
                      truncated=t1 or t2, error=None if code == 0 and not timed_out and not flooded else status,
                      data={"exit_code": code, "timed_out": timed_out})
