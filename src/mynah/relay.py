"""Tiny transparent TCP relay placed in front of an engine port.

Why this exists:
    Some macOS HTTP clients (notably MacWhisper, via CFNetwork/URLSession) hang when
    POSTing directly to uvicorn on a loopback port — the request never completes at
    the server and the client reports "The request timed out". The exact low-level
    cause (a CFNetwork <-> uvicorn/h11 interaction) could not be reproduced with curl,
    but routing the connection through a plain byte-for-byte TCP relay reliably fixes
    it (the relay re-originates a clean connection to the engine). This adds <1ms on
    loopback.

Run:  python -m mynah.relay --listen 8766 --upstream 18766
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import threading
import time


def _watch_parent() -> None:
    """Self-exit if orphaned (supervisor died) so we don't hold the public port."""
    while True:
        time.sleep(3)
        if os.getppid() == 1:
            os._exit(0)


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


def _make_handler(up_host: str, up_port: int):
    async def handle(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        try:
            ur, uw = await asyncio.open_connection(up_host, up_port)
        except Exception:
            try:
                cw.close()
            except Exception:
                pass
            return
        await asyncio.gather(_pipe(cr, uw), _pipe(ur, cw))
    return handle


async def _serve(listen_host: str, listen_port: int, up_host: str, up_port: int) -> None:
    server = await asyncio.start_server(_make_handler(up_host, up_port), listen_host, listen_port)
    print(f"[mynah.relay] {listen_host}:{listen_port} -> {up_host}:{up_port}", flush=True)
    async with server:
        await server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah.relay")
    p.add_argument("--listen-host", default="127.0.0.1")
    p.add_argument("--listen", type=int, required=True)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream", type=int, required=True)
    args = p.parse_args(argv)
    threading.Thread(target=_watch_parent, daemon=True).start()
    try:
        asyncio.run(_serve(args.listen_host, args.listen, args.upstream_host, args.upstream))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
