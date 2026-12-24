"""Start the HTTP API (§56).

The binding default is the security decision in this file. This process holds
one person's investigation of another person and has no authentication of its
own, so it listens on loopback unless an operator overrides it — and when they
do, it says plainly what they have just done rather than starting quietly.
"""

from __future__ import annotations

import typer

from osint_profiler.cli._context import make_console

console = make_console()

#: Loopback. Reachable from the operator's own machine and from nowhere else.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

#: Addresses that accept connections from any interface. Naming them is what
#: lets the warning below fire on the actual condition rather than on a string
#: match against one spelling of it.
_EXPOSED = frozenset({"0.0.0.0", "::", "*"})  # noqa: S104

#: Addresses the API answers to without being told. Repeated from its host
#: guard because that module needs the api extra, and this one must not.
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


def serve(
    host: str = typer.Option(
        DEFAULT_HOST, "--host", help="Address to bind. Loopback by default."
    ),
    port: int = typer.Option(DEFAULT_PORT, "--port", "-p", help="Port to bind."),
    reload: bool = typer.Option(
        False, "--reload", help="Restart on code changes (development only)."
    ),
) -> None:
    """Run the HTTP API on this machine.

    The server exposes the same core engine the CLI uses. It has no login, no
    accounts and no authorization of its own: anyone who can reach the port
    can read every investigation in the configured database.
    """
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - depends on the extra
        console.print(
            "[red]The API extra is not installed.[/red]\n"
            "[dim]Install it with: pip install -e \".[api]\"[/dim]"
        )
        raise typer.Exit(code=1) from exc

    if host in _EXPOSED:
        # Not a refusal — an operator may have a reason, and a tool that
        # second-guesses a deliberate flag becomes one people work around.
        # But it must not happen quietly.
        console.print(
            "[red]Warning:[/red] binding to "
            f"[bold]{host}[/bold] accepts connections from any interface.\n"
            "[dim]This server has no authentication. Anyone who can reach "
            f"port {port} can read every investigation in this database, "
            "including the subject's data. Put it behind a reverse proxy that "
            "authenticates, or bind to 127.0.0.1 and use an SSH tunnel.[/dim]\n"
        )

    if host not in _LOOPBACK:
        console.print(
            "[dim]Requests are answered only when addressed to localhost, 127.0.0.1 "
            "or [::1]. To use another name or address, add its origin to "
            f"OSINT_API_ALLOWED_ORIGINS, for example http://192.168.1.5:{port}[/dim]\n"
        )

    console.print(
        f"[green]OSINT Profiler API[/green] on [bold]http://{host}:{port}[/bold]\n"
        f"[dim]Interactive documentation at http://{host}:{port}/docs[/dim]"
    )

    uvicorn.run(
        "osint_profiler.api:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )
