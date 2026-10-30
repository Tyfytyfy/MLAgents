"""Brama do zdalnego modelu: przekazuje polaczenia TCP z jednego portu do jednego hosta.

Na VM model dziala na innym serwerze (llama.cpp na GPU prz_learning). Runner musi go
widziec, ale kod generowany przez model nie moze miec internetu. Dlatego runner zostaje
w sieci wewnetrznej `sandbox`, a ta brama, jako jedyna w obu sieciach, przepuszcza ruch
WYLACZNIE do REMOTE_LLM_HOST:REMOTE_LLM_PORT. Nic innego z sandboxa nie wyjdzie.

Uzycie: python deploy/tcp_forward.py <port_lokalny> <host_zdalny> <port_zdalny>
"""

import asyncio
import sys


async def _pompa(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def _obsluz(cr, cw, host: str, port: int) -> None:
    try:
        sr, sw = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=10)
    except (OSError, asyncio.TimeoutError) as e:
        print(f"brak polaczenia z {host}:{port}: {e}", file=sys.stderr, flush=True)
        cw.close()
        return
    await asyncio.gather(_pompa(cr, sw), _pompa(sr, cw))


async def serve(local_port: int, host: str, port: int, ready: asyncio.Event | None = None):
    srv = await asyncio.start_server(lambda r, w: _obsluz(r, w, host, port), "0.0.0.0", local_port)
    print(f"brama :{local_port} -> {host}:{port}", flush=True)
    if ready:
        ready.set()
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    asyncio.run(serve(int(sys.argv[1]), sys.argv[2], int(sys.argv[3])))
