from pathlib import Path
import sys, json, argparse, platform, hashlib, statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from simulator import LocalSimulator
from planner import Planner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--start-seed", type=int, default=20260910)
    p.add_argument("--policies", nargs="+", default=["adaptive", "batch"])
    p.add_argument("--modes", nargs="+", default=["omni", "mixed"])
    p.add_argument("--error-mode", default="smooth")
    p.add_argument("--name", default="development")
    a = p.parse_args()
    out = ROOT / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in a.modes:
        for seed in range(a.start_seed, a.start_seed + a.count):
            for policy in a.policies:
                sim = LocalSimulator(seed, mode=mode, error_mode=a.error_mode)
                robot = Planner(sim.call, mode=mode, policy=policy)
                try:
                    r = robot.run()
                    r["error"] = None
                except Exception as e:
                    r = {
                        **robot.stats,
                        "cleared": len(robot.cleared),
                        "virtual_time_s": robot.virtual_time,
                        "error": str(e),
                        "program_time_s": None,
                        "average_time_s": None,
                    }
                truth = sim.truth()
                n = truth["n_sources"]
                r.update(
                    seed=seed,
                    mode=mode,
                    policy=policy,
                    n_sources=n,
                    clearance_ratio=r["cleared"] / n,
                    error_mode=a.error_mode,
                    source="self-built simulation",
                )
                rows.append(r)
                if seed == a.start_seed or r["error"]:
                    (out / f"case_{mode}_{seed}_{policy}.json").write_text(
                        json.dumps(
                            {
                                "result": r,
                                "truth": truth,
                                "planner_actions": robot.actions,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                (out / "cases.json").write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    json.dumps(
                        {
                            k: r.get(k)
                            for k in [
                                "mode",
                                "seed",
                                "policy",
                                "cleared",
                                "n_sources",
                                "average_time_s",
                                "program_time_s",
                                "error",
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    summary = []
    for mode in a.modes:
        for policy in a.policies:
            rr = [r for r in rows if r["mode"] == mode and r["policy"] == policy]
            good = [r for r in rr if not r["error"]]
            times = [r["average_time_s"] for r in good]
            summary.append(
                {
                    "mode": mode,
                    "policy": policy,
                    "runs": len(rr),
                    "complete_runs": sum(
                        r["cleared"] == r["n_sources"] and not r["error"] for r in rr
                    ),
                    "cleared_total": sum(r["cleared"] for r in rr),
                    "sources_total": sum(r["n_sources"] for r in rr),
                    "mean_average_time_s": statistics.mean(times) if times else None,
                    "sd_average_time_s": statistics.stdev(times)
                    if len(times) > 1
                    else None,
                    "pooled_average_time_s": sum(r["virtual_time_s"] for r in rr)
                    / max(1, sum(r["cleared"] for r in rr)),
                    "mean_program_time_s": statistics.mean(
                        r["program_time_s"] for r in good
                    )
                    if good
                    else None,
                    "fallback_sources": sum(r["fallback_sources"] for r in rr),
                    "certified_clear_failures": sum(
                        r["certified_clear_failures"] for r in rr
                    ),
                }
            )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (ROOT / "src").glob("*.py")
    }
    (out / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "arguments": vars(a),
                "code_sha256": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
