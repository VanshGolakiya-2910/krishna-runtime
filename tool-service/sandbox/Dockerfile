# Code-execution sandbox for run_python. Built once; every run is a fresh container:
#   --network none --read-only --cap-drop ALL --no-new-privileges --user 65534
#   memory/cpu/pids limits, tmpfs /tmp, hard wall-clock kill.
# See tool_service/tools/sandbox.py for the exact flags.
FROM python:3.11-slim

RUN pip install --no-cache-dir numpy==2.3.5 pandas==2.3.3 sympy==1.14.0 python-dateutil \
 && rm -rf /root/.cache \
 && find / -xdev -perm /6000 -type f -exec chmod a-s {} + 2>/dev/null || true

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp HOME=/tmp
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["python", "-I", "-"]
