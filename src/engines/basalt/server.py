"""Run Basalt 0.10.0's Python API on Cook's private Unix socket."""

import os
import socket
import sys
import threading

# The working directory is the verified release. Python runs with -I.
sys.path.insert(0, os.getcwd())
from serve import handler, server

socket_path = sys.argv.pop(1)
# Basalt accepts a key via argparse. Keep it out of the OS command line and
# remove it from the environment before the native engine is spawned.
sys.argv.extend(["--api-key", os.environ.pop("COOK_ENGINE_KEY"), "--port", "0"])


class UnixServer(handler.Server):
    address_family = socket.AF_UNIX

    def server_bind(self):
        self.socket.bind(socket_path)

    def get_request(self):
        connection, _ = self.socket.accept()
        # BaseHTTPRequestHandler expects a (name, port) pair.
        return connection, ("engine", 0)


def serve_unix(router, **settings):
    if settings["web_port"] is not None or settings["port"] != 0:
        raise ValueError("Cook requires a single Unix socket")

    class Handler(handler.make_handler(router, surface="api")):
        disable_nagle_algorithm = False  # TCP_NODELAY is invalid on AF_UNIX.

        def do_GET(self):
            # Basalt's /health can return 200 before the engine has loaded.
            if self.path == "/ready":
                model = router.shown() if router.services else None
                ready = model is not None and not model.loading and model.loaded()
                return self._json(200 if ready else 503, {"loaded": ready})
            return super().do_GET()

    httpd = UnixServer(("engine", 0), Handler)
    httpd.router = router
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


# Replace both the TCP availability probe and the TCP listener.
server.check_listener = lambda host, port, flag: None
server.serve = serve_unix
sys.exit(server.main())
