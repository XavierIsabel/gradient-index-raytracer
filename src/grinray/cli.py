"""Command line: run saved simulations without the app.

grinray presets                       list the built-in example simulations
grinray new NAME [--preset KEY]       write simulations/NAME.json to edit
grinray run SPEC.json [--runs DIR]    run a spec, print its validity report, save the run
grinray runs [NAME]                   list saved runs
grinray serve [--port 8000]           start the scene editor (web app)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from grinray.runner import run
from grinray.spec import SimulationSpec, load_preset, preset_names
from grinray.store import DEFAULT_RUN_DIR, list_runs, save_run, save_spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grinray", description="Ray-optics simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("presets", help="list built-in example simulations")
    p_new = sub.add_parser("new", help="create a simulation file from a preset")
    p_new.add_argument("name")
    p_new.add_argument("--preset", default="ray_bending_bump")
    p_run = sub.add_parser("run", help="run a simulation file (or a preset key)")
    p_run.add_argument("spec")
    p_run.add_argument("--runs", default=str(DEFAULT_RUN_DIR), help="where to save the run")
    p_runs = sub.add_parser("runs", help="list saved runs")
    p_runs.add_argument("name", nargs="?")
    p_serve = sub.add_parser("serve", help="start the scene editor in the browser")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)

    if args.command == "presets":
        for key in preset_names():
            spec = load_preset(key)
            print(f"{key:28s} {spec.name}")
    elif args.command == "new":
        spec = load_preset(args.preset)
        spec.name = args.name
        print(save_spec(spec))
    elif args.command == "run":
        path = Path(args.spec)
        spec = SimulationSpec.load(path) if path.exists() else load_preset(args.spec)
        base = path.parent if path.exists() else Path(".")
        print(f"running '{spec.name}'…", flush=True)
        result = run(spec, base_dir=base)
        for w in result.warnings:
            print(f"warning: {w}")
        for line in result.lines:
            if len(result.lines) > 1:
                print(f"\nλ = {line.lam * 1e9:.1f} nm")
            print(line.result.report)
        print(f"saved to {save_run(result, args.runs)}  ({result.runtime:.1f} s)")
    elif args.command == "runs":
        for folder in list_runs(DEFAULT_RUN_DIR, args.name):
            print(folder)
    elif args.command == "serve":
        try:
            import uvicorn

            from grinray.server.app import STATIC, create_app, find_root
        except ImportError:
            print("the editor needs the server extra: uv sync --extra server")
            return 1
        root = find_root()
        if not STATIC.is_dir():
            print("frontend not built: cd web && npm install && npm run build")
        print(f"n editor on http://{args.host}:{args.port}  (project root {root})")
        uvicorn.run(create_app(root), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
