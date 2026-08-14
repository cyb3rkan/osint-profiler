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
| **Self-Hosted** | `git clone && docker compose up` — runs on your machine |

## Quick Start

```bash
# Clone
git clone https://github.com/your-org/osint-profiler.git
cd osint-profiler

# Install (development)
pip install -e ".[dev]"

# Verify
osint-profiler --version

# Run tests
pytest
```

## Configuration

```bash
cp .env.example .env
# Edit .env with your API keys
```

## Status

🚧 **Pre-alpha** — Active development. Phase 1 (Project Bootstrap) complete.

## License

MIT
