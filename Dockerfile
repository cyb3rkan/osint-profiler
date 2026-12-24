# OSINT Profiler — self-hosted image (§62).
#
# Two stages: the first builds a wheel, the second installs it into a clean
# runtime. The build tools, the source tree and the test suite stay behind in
# the builder, so what ships is the package and its dependencies.
#
# The security decisions here are the same ones §55 and §56 settled, carried
# into a container:
#
#   * It runs as a non-root user. A container holding one person's
#     investigation of another should not be able to write outside the paths
#     it was given, and root inside a container is one misconfiguration away
#     from root over the mount.
#   * The database lives on a volume, not in the image layer. Data that is
#     part of the image travels with every copy of it.
#   * It binds to 0.0.0.0 *inside the container only*, because that is the
#     only way the port can be published at all. `docker-compose.yml` maps it
#     to 127.0.0.1 on the host, which is where the loopback promise is kept.

FROM python:3.13-slim AS builder

WORKDIR /build

# Copy only what the build needs. The source tree changes on every edit; the
# metadata rarely does, so this ordering keeps the dependency layer cached.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir build \
    && python -m build --wheel --outdir /dist


FROM python:3.13-slim AS runtime

# Not root. Created before the install so the ownership below is a no-op
# rather than a recursive chown of site-packages.
RUN useradd --create-home --uid 10001 osint

# `api` brings FastAPI and uvicorn. The `ai` extra is deliberately absent:
# §5 is BYOK, and an operator who wants a model can supply one — baking a
# vendor SDK into every image serves the minority who use it.
COPY --from=builder /dist/*.whl /tmp/
# The wildcard is expanded before `[api]` is attached: to the shell the two
# together are one pattern, in which `[api]` means "a, p or i".
RUN python -m pip install --no-cache-dir "$(echo /tmp/*.whl)[api]" \
    && rm -rf /tmp/*.whl

# Where the SQLite file lives. Declared as a volume so a `docker run` that
# forgets to mount one still keeps its data out of the image layer.
ENV OSINT_DATABASE_URL=sqlite:////data/osint_profiler.db
RUN mkdir -p /data && chown osint:osint /data
VOLUME ["/data"]

USER osint
WORKDIR /home/osint

EXPOSE 8000

# The container has no shell session to read a warning, so the health of the
# process is reported the way an orchestrator can act on.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# 0.0.0.0 is required for the port to be publishable from a container at all.
# It is not an exposure decision — docker-compose.yml binds the published port
# to 127.0.0.1 on the host, and the README says what to do if that is changed.
CMD ["osint-profiler", "serve", "--host", "0.0.0.0", "--port", "8000"]
