"""Entry point of the single-file `forgelm` binary (tools/build_binary.sh).

    forgelm                  start engine + firewall on http://127.0.0.1:8080
    forgelm serve [opts]     same, with forge-firewall options
    forgelm redact [opts]    stdin -> stdout filter (forge-redact)
"""

import sys

from proxy.cli import main_redact, main_serve

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "redact":
        sys.exit(main_redact(args[1:]))
    if args and args[0] == "serve":
        args = args[1:]
    sys.exit(main_serve(args))
