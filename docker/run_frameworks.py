"""Run the unchanged upstream frameworks (CMAS, HMAS-2, HMAS-1, DMAS) without a paid API.

  python docker/run_frameworks.py                  scripted planner: self-test of the frameworks, PASS/FAIL
  python docker/run_frameworks.py --llm URL        a local OpenAI-compatible server answers instead (BoxNet1)
      --size 2,2 --trials 0,1,2       grid and trials
      --minutes 50 --trial-minutes 4.5   time limits of the session and of each trial

The upstream scripts are configured by editing them, so they are copied to $DEMO_OUT (default: a temporary
directory) and only the lines that the README tells the user to edit are changed in the copy.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import scripted_llm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FOLDERS = {1: "Env1_BoxNet1", 2: "Env2_BoxNet2", 3: "Env3_BoxLift", 4: "Env4_Warehouse"}
NAMES = {1: "BoxNet1", 2: "BoxNet2", 3: "BoxLift", 4: "Warehouse"}
SIZES = {1: "[(2,2), (2,4), (4,4), (4,8)]", 2: "[(2,2), (2,4), (4,4), (4,8)]", 3: "[4,6,8,10]",
         4: "[(3, 5, 0.5, 4)]"}
FRAMEWORKS = ("CMAS", "HMAS-2", "HMAS-1", "DMAS")
HISTORY = {"": "_w_only_state_action_history", "none": "_wo_any_dialogue_history", "all": "_w_all_dialogue_history"}
VARIANTS = FRAMEWORKS + ("HMAS-2 none", "HMAS-2 all")  # the last two: ablation of the step history
BROKEN = {(3, "DMAS"), (4, "DMAS"), (4, "HMAS-1"), (3, "HMAS-2 none"), (4, "HMAS-2 none"),
          (3, "HMAS-2 all"), (4, "HMAS-2 all")}  # stop with a NameError in the released code
# Table I of the paper: success (%), steps, API calls, tokens (the last three normalised)
PAPER = {(1, "DMAS"): (25.0, 2.25, 16.00, 48.56), (1, "HMAS-1"): (52.5, 1.58, 5.06, 13.80),
         (1, "CMAS"): (75.0, 1.92, 1.89, 4.09), (1, "HMAS-2"): (82.5, 1.33, 4.62, 9.00),
         (2, "DMAS"): (0.0, None, None, None), (2, "HMAS-1"): (7.5, 1.38, 8.24, 9.32),
         (2, "CMAS"): (27.5, 1.22, 1.00, 1.00), (2, "HMAS-2"): (57.5, 1.21, 3.35, 5.22),
         (3, "DMAS"): (52.5, 1.42, 37.13, 50.34), (3, "HMAS-1"): (67.5, 1.33, 18.99, 24.54),
         (3, "CMAS"): (90.0, 1.99, 1.00, 1.00), (3, "HMAS-2"): (100.0, 1.11, 14.90, 21.52),
         (4, "DMAS"): (0.0, None, None, None), (4, "HMAS-1"): (5.0, 1.62, 8.52, 14.02),
         (4, "CMAS"): (15.0, 1.73, 1.00, 1.00), (4, "HMAS-2"): (62.5, 1.16, 5.48, 9.21),
         (1, "HMAS-2 none"): (77.5, 1.45, 4.61, 4.18), (1, "HMAS-2 all"): (75.0, 1.34, 4.41, 8.95),
         (2, "HMAS-2 none"): (27.5, 1.69, 4.20, 3.89), (2, "HMAS-2 all"): (32.5, 1.24, 2.39, 3.16),
         (3, "HMAS-2 none"): (0.0, None, None, None), (3, "HMAS-2 all"): (90.0, 1.17, 15.21, 28.02),
         (4, "HMAS-2 none"): (45.0, 1.23, 5.62, 9.98), (4, "HMAS-2 all"): (52.5, 1.34, 5.71, 10.56)}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"{text.count(old)} times in the upstream script, expected once: {old}")
    return text.replace(old, new)


def python(folder, seed, script, url, timeout, name):
    """Run an upstream script in the folder; return its exit code (124: out of time) and the last error line."""
    environ = dict(os.environ, OPENAI_API_BASE=url, PYTHONPATH="", PYTHONUNBUFFERED="1")
    log = folder / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("w") as output:
        try:
            code = subprocess.run([sys.executable, str(HERE / "launch.py"), str(seed), script], cwd=folder,
                                  env=environ, stdout=output, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
    errors = [line for line in log.read_text().splitlines()[-30:] if re.match(r"[\w.]+(Error|error)\b.*:", line)]
    return code, errors[-1] if errors else ""


def prepare(folder, seed, url="http://127.0.0.1:9/v1"):
    """Copy the upstream scripts, set the paths and create the test environments with the upstream code."""
    folder.mkdir(parents=True)
    for source in ROOT.glob("*.py"):
        shutil.copy(source, folder)
    for env in FOLDERS:
        for script in (f"env{env}_create.py", f"env{env}-box-arrange.py"):
            path = folder / script
            path.write_text(replace_once(path.read_text(), "'path_to_multi-agent-framework/multi-agent-framework/'",
                                         repr(f"{folder}/")))
        code, error = python(folder, seed, f"env{env}_create.py", url, 120, f"create{env}")
        if code:
            raise RuntimeError(f"env{env}_create.py: {error}")
        # "The first time to create the environment, after that you can comment it" (it deletes the results)
        path = folder / f"env{env}_create.py"
        path.write_text(replace_once(path.read_text(), f"\ncreate_env{env}(", f"\n#create_env{env}("))


def run(folder, env, variant, url, timeout=600, sizes=None, trials="range(10)"):
    framework, _, history = variant.partition(" ")
    text = (ROOT / f"env{env}-box-arrange.py").read_text()
    text = replace_once(text, "'path_to_multi-agent-framework/multi-agent-framework/'", repr(f"{folder}/"))
    text = replace_once(text, "cen_decen_framework='HMAS-2'", f"cen_decen_framework='{framework}'")
    text = replace_once(text, "dialogue_history_method='_w_only_state_action_history'",
                        f"dialogue_history_method='{HISTORY[history]}'")
    text = replace_once(text, f" in {SIZES[env]}:", f" in {sizes or SIZES[env]}:")
    text = replace_once(text, "for iteration_num in range(10):", f"for iteration_num in {trials}:")
    script = folder / f"env{env}-box-arrange.py"
    script.write_text(text)
    return python(folder, 0, str(script), url, timeout, f"env{env}_{variant}_{sizes or 'all'}_{trials}")


def results(folder, env, variant):
    """Return {(size, trial): (outcome, steps, API calls, tokens)} from the files that the upstream code writes."""
    found = {}
    framework, _, history = variant.partition(" ")
    for path in (folder / FOLDERS[env]).glob(
            f"env_pg_state_*/pg_state*/{framework}{HISTORY[history]}*/success_failure.txt"):
        size, trial = path.parts[-4].removeprefix("env_pg_state_"), int(path.parts[-3].removeprefix("pg_state"))
        tokens = [int(line) for line in (path.parent / "token_num_count.txt").read_text().split()]
        found[size, trial] = (path.read_text(), int((path.parent / "env_action_times.txt").read_text()),
                              len(tokens), sum(tokens))
    return found


def outcomes(found):
    counts = {}
    for outcome, *_ in found.values():
        counts[outcome] = counts.get(outcome, 0) + 1
    return ", ".join(f"{outcome}: {count}" for outcome, count in sorted(counts.items())) or "no result"


def normalised(table):
    """Paper, section IV-B: value / best value of the same trial, averaged over the successful trials."""
    best, rows = {}, {}
    for found in table.values():
        for key, (outcome, *values) in found.items():
            if outcome == "success":
                best[key] = [min(pair) for pair in zip(best.get(key, values), values)]
    for framework, found in table.items():
        ratios = [[value / low for value, low in zip(values, best[key])]
                  for key, (outcome, *values) in found.items() if outcome == "success"]
        rows[framework] = [sum(column) / len(ratios) for column in zip(*ratios)] if ratios else [None] * 3
    return rows


def show(values):
    return " ".join("     -" if value is None else f"{value:6.2f}" for value in values)


def self_test(out):
    state = {"mode": "good"}
    url = scripted_llm.serve(state)
    good = out / "good"
    prepare(good, 0)
    failed = []
    print("[demo] Scripted planner, no language model: this tests the frameworks, it does not give the paper's success rates.")
    for env in FOLDERS:
        table = {}
        for framework in VARIANTS:
            start = time.time()
            code, error = run(good, env, framework, url)
            table[framework] = found = results(good, env, framework)
            expected = 10 if env == 4 else 40
            if (env, framework) in BROKEN:
                print(f"[demo] {NAMES[env]:9} {framework:11} cannot run in the released code: {error}")
                continue
            wins = sum(value[0] == "success" for value in found.values())
            print(f"[demo] {NAMES[env]:9} {framework:11} success {wins}/{expected}  {time.time() - start:5.1f} s  {error}")
            if code or wins != expected:
                failed.append(f"{NAMES[env]}/{framework}")
        print("[demo]   normalised as in Table I   steps  calls tokens |  paper: steps  calls tokens")
        for framework, row in normalised(table).items():
            print(f"[demo]   {framework:24} {show(row)} |        {show(PAPER[env, framework][1:])}")
    small = {1: "[(2,2)]", 2: "[(2,2)]", 3: "[4]", 4: SIZES[4]}
    controls = [("idle", env, "CMAS", "failure over query time limit") for env in FOLDERS]
    controls += [("impossible", env, "CMAS", "Syntactic Error") for env in FOLDERS]
    controls += [("context", env, "CMAS", "failure over token length limit") for env in FOLDERS]
    controls += [("collide", env, "CMAS", "Collision") for env in (2, 4)]
    controls += [("flawed", env, "CMAS", "Collision") for env in (2, 4)]
    controls += [("flawed", env, "HMAS-2", "success") for env in (2, 4)]
    for number, (mode, env, framework, expected) in enumerate(controls):
        folder = out / f"control{number}_{mode}"
        prepare(folder, 0)
        state.update(mode="good" if mode == "context" else mode, context=300 if mode == "context" else 8192)
        _, error = run(folder, env, framework, url, sizes=small[env])
        found = results(folder, env, framework)
        passed = len(found) == 10 and all(value[0] == expected for value in found.values())
        print(f"[demo] control {mode:10} {NAMES[env]:9} {framework:6} {outcomes(found)}  {error} {'ok' if passed else 'UNEXPECTED'}")
        if not passed:
            failed.append(f"{mode}/{NAMES[env]}/{framework}")
    print(f"[demo] RESULT: {'FAIL ' + ', '.join(failed) if failed else 'PASS (framework self-test with a scripted planner)'}")
    return 1 if failed else 0


def progress(folder, framework, size, trial):
    """Steps, API calls and tokens of a trial that did not finish, from its log and state files."""
    log = folder / "logs" / f"env1_{framework}_[({size})]_[{trial}].log"
    tokens = [int(value) for value in re.findall(r"^Token_num_count: (\d+)$", log.read_text(), re.M)]
    states = folder.glob(f"{FOLDERS[1]}/env_pg_state_{size.replace(',', '_')}/pg_state{trial}/{framework}_*/pg_state/*")
    return max(len(list(states)) - 1, 0), len(tokens), sum(tokens)


def with_model(out, args):
    """One process per trial, because an answer that is not JSON stops the upstream script."""
    folder, end, totals = out / "llm", time.time() + 60 * args.minutes, {}
    if not folder.exists():
        prepare(folder, 0)
    for trial in map(int, args.trials.split(",")):
        for framework in args.frameworks.split(","):
            left = min(end - time.time(), 60 * args.trial_minutes)
            if left < 30:
                print("[demo] time limit of the session reached")
                break
            start = time.time()
            code, error = run(folder, 1, framework, args.llm, left, f"[({args.size})]", f"[{trial}]")
            steps, calls, tokens = progress(folder, framework, args.size, trial)
            outcome = "out of time" if code == 124 else f"stopped ({error[:70]})"
            if code == 0:
                outcome = results(folder, 1, framework)[args.size.replace(",", "_"), trial][0]
            print(f"[demo] BoxNet1 {args.size} trial {trial} {framework:6} {outcome}: {steps} steps, {calls} calls, "
                  f"{tokens} tokens, {time.time() - start:.0f} s", flush=True)
            row = totals.setdefault(framework, [0, 0, 0, 0, 0])
            for index, value in enumerate((1, outcome == "success", steps, calls, tokens)):
                row[index] += value
    for framework, (trials, wins, steps, calls, tokens) in totals.items():
        if steps:
            print(f"[demo] {framework:6} success {wins}/{trials}, {steps} steps; per step {calls / steps:.1f} calls, "
                  f"{tokens / steps:.0f} tokens")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm")
    parser.add_argument("--size", default="2,2")
    parser.add_argument("--trials", default="0,1,2")
    parser.add_argument("--frameworks", default=",".join(FRAMEWORKS))
    parser.add_argument("--minutes", type=float, default=50)
    parser.add_argument("--trial-minutes", type=float, default=4.5)
    args = parser.parse_args()
    out = Path(os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="frameworks_"))
    return with_model(out, args) if args.llm else self_test(out)


if __name__ == "__main__":
    sys.exit(main())
