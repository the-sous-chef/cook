"""Run inside Halogen's isolated network namespace. Expose only Cook's socket."""

import asyncio
import os
import signal


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def relay(client, downstream):
    try:
        # The upstream entrypoint starts the API after loading the checkpoint.
        api, upstream = await asyncio.open_connection("127.0.0.1", 8731)
    except OSError:
        downstream.close()
        return
    streams = [
        asyncio.create_task(copy(client, upstream)),
        asyncio.create_task(copy(api, downstream)),
    ]
    try:
        await asyncio.wait(streams, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # A dropped client must also cancel generation in the HTTP server.
        for stream in streams:
            stream.cancel()
        upstream.close()
        downstream.close()
        await asyncio.gather(*streams, return_exceptions=True)


async def main():
    os.umask(0o077)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    server = await asyncio.start_unix_server(relay, "/run/cook/s")
    async with server:
        worker = await asyncio.create_subprocess_exec(
            "/usr/local/bin/entrypoint.sh", "all"
        )
        exited = asyncio.create_task(worker.wait())
        stopped = asyncio.create_task(stop.wait())
        await asyncio.wait([exited, stopped], return_when=asyncio.FIRST_COMPLETED)
        if worker.returncode is None:
            worker.terminate()
            # Leave time for Podman to remove the container before Cook's
            # ten-second shutdown deadline.
            try:
                await asyncio.wait_for(asyncio.shield(exited), timeout=5)
            except asyncio.TimeoutError:
                worker.kill()
        return await exited


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
