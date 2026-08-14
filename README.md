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

# 4. Check whether those seeds are distinctive enough to search on.
osint-profiler gate check -i <INVESTIGATION_ID>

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

Running an investigation stays a console operation
(`osint-profiler investigate`); the page reads what a run produced, and says
so rather than offering a button that quietly does less.

**The server has no authentication.** It binds to loopback by default, and
anyone who can reach the port can read every investigation in the configured
database. Binding elsewhere prints a warning; put it behind an authenticating
reverse proxy, or use an SSH tunnel.

The API is a thin adapter, not a second implementation — `GET
/investigations/{id}/export` returns the same document `osint-profiler export`
writes, from the same core code. A test asserts they are byte-identical.

## Configuration

```bash
cp .env.example .env
# Edit .env with your API keys
```

All keys are optional. `osint-profiler status` reports what is configured, and
`osint-profiler privacy disclosures` reports which third parties your current
configuration will expose the subject's data to.

## Status

🚧 **Pre-alpha** — The console platform is complete and reviewed as of Phase 55;
the HTTP API and web interface landed in Phases 56–57. 2786 tests pass; 93%
branch coverage.

Known limitations, stated because the platform's own rule is not to overstate:

- Perceptual image hashing covers BMP and uncompressed TIFF only. Reaching
  JPEG/PNG/WebP pixels would mean running a decoder over hostile input.
- Deep mode is a single pass; adaptive re-expansion is not implemented.
- `Engagement.retention_policy` is a declared field with no automatic
  enforcement — deletion is manual, via `privacy delete`.
- Common-name frequency data is illustrative, not a census. Seed distinctiveness
  scoring is coarser than a real deployment would want.
- On Windows, piping a command into a reader that closes early (`| head`) can
  return a non-zero exit code from Rich's broken-pipe handling. The output and
  any stored data are correct and complete; only the exit status is affected.
  Redirecting to a file (`> out.txt`) is unaffected.

## License

MIT
