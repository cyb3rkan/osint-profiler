# OSINT Profiler

**Advanced OSINT and Human Attack Surface Intelligence Platform**

Open-source, self-hosted, local-first.

## Overview

OSINT Profiler is an advanced intelligence platform that systematically collects, correlates, and analyzes publicly available information about a target within an authorized engagement or self-assessment.

This is **not** a username checker. It is an evidence-based intelligence system featuring:

- **Identity Resolution** — Cross-source entity matching with confidence scoring
- **Knowledge Graph** — Evidence-backed relationship mapping
- **Adaptive Expansion** — Intelligent investigation branching with budget controls
- **Visual Intelligence** — Image metadata and clue extraction
- **Temporal Analysis** — Timeline reconstruction and contradiction detection
- **AI-Assisted Reasoning** — Structured analysis with critic verification
- **Attack Surface Scoring** — Explainable human exposure assessment

## Principles

| Principle | Description |
|-----------|-------------|
| **Local-First** | No telemetry, no phone-home, no central database |
| **BYOK** | Bring Your Own Keys — you supply API keys for AI/search providers |
| **Evidence-First** | AI is not a source. Every finding links to verifiable evidence |
| **Console-First** | CLI before Web. All logic lives in the core engine |
| **Self-Hosted** | Runs entirely on your machine, against a local SQLite file |

## Quick Start

```bash
# Clone
git clone https://github.com/your-org/osint-profiler.git
cd osint-profiler

# Install (development)
pip install -e ".[dev]"

# Verify
osint-profiler --version

# Run tests (~90s)
pytest

# With branch coverage, checked against the 90% floor in pyproject.toml
pytest --cov
```

## A First Investigation

Every command is a thin adapter over the core engine. Nothing here needs an
API key — without one the platform collects less and says so, rather than
failing.

```bash
# 1. Authorization comes first: an engagement records who you may look into.
osint-profiler engagement create --name "Self assessment"

# 2. An investigation lives inside that engagement.
osint-profiler investigation create --engagement <ENGAGEMENT_ID> --title "Case"

# 3. Seeds are what you start from. Strength matters more than count.
osint-profiler seed add -i <INVESTIGATION_ID> -t full_name -v "Ada Lovelace"
osint-profiler seed add -i <INVESTIGATION_ID> -t username -v "adalovelace99"
osint-profiler seed add -i <INVESTIGATION_ID> -t email -v "ada@example.org"

# 4. Check whether those seeds are distinctive enough to search on.
osint-profiler gate check -i <INVESTIGATION_ID>

#    A name or a city does not count towards that (see below).

# 5. Run the pipeline.
osint-profiler investigate -i <INVESTIGATION_ID>

# 6. Read what it found — and what it could not support.
osint-profiler report -i <INVESTIGATION_ID>
osint-profiler gaps   -i <INVESTIGATION_ID>   # exits 2 when gaps are material

# 7. See where data went, and remove it when you are done.
osint-profiler privacy disclosures
osint-profiler privacy delete -i <INVESTIGATION_ID> --purge
```

`osint-profiler --help` lists all command groups.

### What opens the gate

The gate asks for two independent seeds, at least one of them an identifier such as
a username, an email address or a domain. The second has to say something about whose
the first one is.

- **A name does not**, however rare it looks. A handle plus any full name stays closed,
  and so does an email address or a domain plus a name. Add the name anyway: it tells
  the run who is meant. A city, a country or an image does not count either.
- **An email address, a domain, a school or an employer can.** For a short or plain
  handle a school or employer may not be enough.
- **A username and the profile URL it appears in are one seed**, not two.

`gate check` prints the reasons, and which seeds would help.

## Web Interface

The same core engine, in a browser. Install the extra and start it:

```bash
pip install -e ".[api]"
osint-profiler serve            # http://127.0.0.1:8000
```

Open <http://127.0.0.1:8000> for the interface, `/docs` for the API reference.

The frontend has **no build step and no dependencies** — three plain files
(HTML, CSS, JavaScript) served from the same origin as the API. No npm, no
bundler, no CDN, no web font: nothing is fetched from anyone else, so opening
a case tells no third party that you did. The source is short enough to read.

The page can run agent mode (below), show its trace and take your decisions on
the leads it left. The full seven-phase pipeline stays a console operation
(`osint-profiler investigate`), and the page says so.

It answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, so a
web page cannot reach it by pointing its own domain here. To use another name or
address, list its origin in `OSINT_API_ALLOWED_ORIGINS`.

**The server has no authentication.** It binds to loopback by default, and
anyone who can reach the port can read every investigation in the configured
database. Binding elsewhere prints a warning; put it behind an authenticating
reverse proxy, or use an SSH tunnel.

The API is a thin adapter, not a second implementation — `GET
/investigations/{id}/export` returns the same document `osint-profiler export`
writes, from the same core code. A test asserts they are byte-identical.

## Agent Mode

A model chooses what to look at next, one round at a time, instead of the fixed
pipeline running every phase:

```bash
osint-profiler investigate --agent -i <INVESTIGATION_ID> --provider mock
```

`--provider` is `anthropic`, `groq`, or `mock`, which calls no model and is for
trying the flow. The first two are cloud services and are refused unless
`OSINT_PRIVACY_MODE=cloud_assisted`. `--max-cost`, `--max-rounds` and `--depth`
set the limits. Only public GitHub accounts can be read so far.

The model may only read the subjects you supplied. Anyone else it comes across
is recorded as a lead, the run pauses, and you decide:

```bash
osint-profiler investigate --agent --resume <INVESTIGATION_ID> --approve <LEAD_ID>
```

Approving a lead allows that one lookup. It does not make the lead a seed, count
towards the gate, or say the account is the subject's.

A critic then reads each claim against the evidence it cites. It never removes one.
It marks it and names the part nothing supports, such as `no cited evidence for:
open-source projects`, or says that the model gave no reason. `report` and `export`
show these too.

The cost ceiling covers a run and everything that resumes it. A resume uses the
ceiling in force now: `OSINT_MAX_COST`, or the lower `--max-cost` the run was
started with. Once it is spent, the case stays paused until you pass a higher
`--max-cost` with `--resume`.

A model that stops without reporting is reminded once. If it still reports nothing, the
run ends as `no_conclusion` and the case stays paused, so you can resume it. What it
wrote instead is not kept.

## Docker

```bash
docker compose up --build      # http://127.0.0.1:8000
```

The published port is bound to `127.0.0.1` deliberately. `"8000:8000"` would
publish on every interface, and Docker's port publishing bypasses the host
firewall on most setups — so the usual "my firewall blocks it" assumption does
not hold. **This server has no authentication**; anyone who could reach the
port could read every investigation.

The container runs as a non-root user with all capabilities dropped and a
read-only filesystem apart from `/tmp`. The investigation database lives on a
named volume, never in an image layer, so it does not travel with a copy of
the image. Provider keys are read from your own `.env` at run time and are
never baked in — and every key is optional, so the container starts and runs
with none set.

The `ai` extra is deliberately absent from the image: §5 is BYOK, and baking a
vendor SDK into every copy serves the minority who configure one.

## Continuous Integration

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | What it establishes |
|-----|--------------------|
| **test** | The suite on Linux and Windows, Python 3.12 and 3.13 — plus coverage against the 90% floor. The symlink-escape containment test skips on Windows for lack of privilege, so Linux is the only place it actually runs. |
| **lint and types** | `ruff check` and `mypy` on `src`. |
| **works without the optional extras** | A bare `pip install .` with no `ai` and no `api`. §5's BYOK promise and §1's console-first rule are both easy to break with a module-scope import, and neither breaks in a dev environment where every extra is installed. A full investigation is driven with no providers configured. |
| **wheel installs and serves its frontend** | The built wheel is installed and queried. The frontend has no build step, so if packaging ever dropped it the only symptom would be `/` returning 404 on an installed copy. |
| **image builds, runs as non-root, and serves** | The container is built and probed: not root, console works, API and frontend answer, healthcheck reports healthy, and no database was baked into a layer. |

## Configuration

```bash
cp .env.example .env
# Edit .env with your API keys
```

All keys are optional. `osint-profiler status` reports what is configured, and
`osint-profiler privacy disclosures` reports which third parties your current
configuration will expose the subject's data to.

The default privacy mode is `strict_local`. In it, cloud models (Anthropic,
Groq), the search provider, and an Ollama server on any host other than
`localhost`, `127.0.0.1` or `[::1]` are refused before anything is sent, even
when a key is set. From a container, `host.docker.internal` counts as another
host. Set `OSINT_PRIVACY_MODE=cloud_assisted` to allow them.

The mode does not stop collection: collectors still request public pages and
look up domains, so those sites and the DNS resolver see the requests.

## Status

🚧 **Pre-alpha** — The console platform is complete and reviewed as of Phase 55;
the HTTP API and web interface landed in Phases 56–57, and Docker in Phase 62.
A v1.0 review audited the platform against every constraint it set itself.
2817 tests pass; 93% branch coverage.

Known limitations, stated because the platform's own rule is not to overstate:

- Perceptual image hashing covers BMP and uncompressed TIFF only. Reaching
  JPEG/PNG/WebP pixels would mean running a decoder over hostile input.
- Deep mode is a single pass; adaptive re-expansion is not implemented.
- `Engagement.retention_policy` is a declared field with no automatic
  enforcement — deletion is manual, via `privacy delete`.
- Seed distinctiveness is scored in a few coarse bands by seed type. Except for
  usernames, it does not look at how rare a value is.
- On Windows, piping a command into a reader that closes early (`| head`) can
  return a non-zero exit code from Rich's broken-pipe handling. The output and
  any stored data are correct and complete; only the exit status is affected.
  Redirecting to a file (`> out.txt`) is unaffected.
- The Docker image has not been built on the author's machine — Docker Desktop
  was not running — so its configuration is verified by tests that read the
  files, and the build itself is verified by CI rather than locally.

## License

MIT
