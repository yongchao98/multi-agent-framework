---
venue: ICRA
year: 2024
repo: yongchao98__multi-agent-framework
url: https://github.com/yongchao98/multi-agent-framework
commit: 024221d
paper: "Scalable Multi-Robot Collaboration with Large Language Models: Centralized or Decentralized Systems?"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_frameworks.py, docker/launch.py, docker/scripted_llm.py, docker/planners.py, docker/run_llm.sh
base_image: python:3.11-slim-bookworm
gpu_required: "no (optional: Vulkan GPU for the local language model)"
data: "test trials created by the upstream scripts (fixed seed); optional stand-in model Qwen2.5-Coder-7B-Instruct Q4_K_M (4.7 GB)"
demo: "Self-test of the four dialogue frameworks on BoxNet1, BoxNet2, BoxLift and Warehouse: unchanged upstream loops, a hand-written planner in place of GPT-4, negative controls"
run_command: "docker build -t osrr/yongchao98__multi-agent-framework:demo . && docker run --rm --network none osrr/yongchao98__multi-agent-framework:demo"
result: partial
result_detail: "No GPT-4 (paid), so no success rate of the paper was reproduced. Framework self-test with a hand-written planner: 13 runnable framework/task pairs solve 460/460 trials, but the demo prints FAIL because 5 of 18 controls do not get the failure label of the paper (released code). With a local 7B stand-in: 0/8 solved"
fixes: "openai 0.28.0, numpy 1.26.0, tiktoken 0.5.1 (no versions upstream); local server instead of api.openai.com; tokenizer cached; fixed random seed; paths and framework set in a copy of the scripts; trials created once instead of at every run"
image_size: 340 MB
build_minutes: 1
work_minutes: 91
date: "2026-12-23"
---

## Summary

The paper compares four ways to organise language models that plan for many robots: one central planner (CMAS), a
dialogue among the robots (DMAS), and two hybrids (HMAS-1, HMAS-2). It uses GPT-4 and GPT-3.5, both paid. The
repository has the code of the four 2D tasks, but **no test trials, recorded dialogues or results** that could be
scored again.

No success rate of the paper was reproduced. What was done:

- **A. Framework self-test, no language model.** A planner **written by hand** for this replication answers every role.
  The upstream loops, checks and simulators run unchanged. Every framework gets the same plans and the shortest possible
  dialogue, so the test measures what each framework costs in API calls and tokens before any model makes a mistake.
- **B. Stand-in model.** A free 7B model played all roles in two BoxNet1 trials with 4 robots. No framework solved a trial (0 of 8
  runs). It says nothing about the paper's claim.

Self-test: all 13 framework/task pairs that the released code can run solve all their trials (460 of 460). The demo still
prints **FAIL**, because 5 of the 18 controls do not end with the failure label that the paper describes. The
cause is in the released code: it does not recognise a refused request when it is the first one of a step, and BoxNet2 accepts
actions for boxes that are not there. The refusal in this control is artificial (a limit of 300 tokens).

Reading the code also showed differences between CMAS and HMAS-2 other than the framework (last section).

## Repository

- `envN_create.py` (state to text, checks, simulator, random trials), `envN-box-arrange.py` (loop of the frameworks),
  `prompt_envN.py`, `LLM.py` (API). N: 1 BoxNet1, 2 BoxNet2, 3 BoxLift, 4 Warehouse. `data_visua.py`: table of results.
- Missing: the trials and dialogues of the paper, the PyBullet experiments (Table II), Warehouse with 6, 8 and 10 robots.
- MIT licence. No tests, no package versions, no Docker files.

## Steps

1. **Paper.** arXiv 2309.15943v2. Target: Table I. Success rates need GPT-4, so the target is the cost (API calls and
   tokens per framework).
2. **Criterion, written before the first run**. All runnable pairs solve all trials; negative
   controls get the failure label of the paper; a colliding first plan fails with CMAS and is corrected by HMAS-2.
3. **Image.** The `pip install` line of the README fails (`No matching distribution found for random`: `re`, `random`,
   `time` and `copy` are part of Python). The code needs openai < 1.0, so versions of September 2023 are used. The build
   worked the first time.
4. **Configuration.** The upstream scripts are configured by editing them. The demo copies them and changes only the
   lines that the README names: path, framework, history method, and which trials run. Importing `envN_create.py`
   deletes the results and makes new random trials, so its last line is commented out after the first run, as its comment suggests.
5. **Run 1**: FAIL in 6 controls. One was a fault of the scripted answers: the "colliding" plan for the
   Warehouse often did not collide, so nobody objected. It was corrected. The other 5 come from the released code. The
   criterion was not changed.
6. **Runs 2 and 3**: same numbers, FAIL in the 5 controls. The two other history methods of
   HMAS-2 were added; they are not part of the criterion. In run 2 they were also listed as failures on BoxLift and Warehouse,
   where the released code stops with a `NameError`; run 3 reports them as not runnable.
7. **Part B.** Local Qwen2.5-Coder-7B on a small GPU (4.6 GB used, about 21 tokens/s; first computer only). Session 1 was stopped after 3 min:
   my limit of 1024 tokens per answer cut the plans. Session 2 (28 min, 2048 tokens) ran two trials with at most 6.8 min for
   each framework.
8. **Checks of the upstream code**, described at the end. They were repeated with new tests on the second computer.
9. **Second computer.** Part A was repeated with an image built from a fresh clone of the pull request branch (below). Part B was not.

## Result

Part A, run 3 on the first computer (it was shared, so the times are not a benchmark):

```
[demo] Scripted planner, no language model: this tests the frameworks, it does not give the paper's success rates.
[demo] BoxNet1   CMAS        success 40/40    5.9 s
[demo] BoxNet1   HMAS-2      success 40/40   27.9 s
[demo] BoxNet1   HMAS-1      success 40/40   32.0 s
[demo] BoxNet1   DMAS        success 40/40  108.3 s
[demo] BoxNet1   HMAS-2 none success 40/40   19.5 s
[demo] BoxNet1   HMAS-2 all  success 40/40   31.4 s
[demo]   normalised as in Table I   steps  calls tokens |  paper: steps  calls tokens
[demo]   CMAS                       1.00   1.00   1.00 |          1.92   1.89   4.09
[demo]   HMAS-2                     1.00   5.51   7.37 |          1.33   4.62   9.00
[demo]   HMAS-1                     1.00   5.51   8.57 |          1.58   5.06  13.80
[demo]   DMAS                       1.00  15.00  21.53 |          2.25  16.00  48.56
[demo]   HMAS-2 none                1.00   5.51   5.09 |          1.45   4.61   4.18
[demo]   HMAS-2 all                 1.00   5.51   7.97 |          1.34   4.41   8.95
[demo] BoxNet2   CMAS        success 40/40    5.4 s
[demo] BoxNet2   HMAS-2      success 40/40   19.4 s
[demo] BoxNet2   HMAS-1      success 40/40   21.7 s
[demo] BoxNet2   DMAS        success 40/40  107.1 s
[demo] BoxNet2   HMAS-2 none success 40/40   17.8 s
[demo] BoxNet2   HMAS-2 all  success 40/40   18.3 s
[demo]   normalised as in Table I   steps  calls tokens |  paper: steps  calls tokens
[demo]   CMAS                       1.00   1.00   1.00 |          1.22   1.00   1.00
[demo]   HMAS-2                     1.00   3.62   4.57 |          1.21   3.35   5.22
[demo]   HMAS-1                     1.00   3.62   4.66 |          1.38   8.24   9.32
[demo]   DMAS                       1.00  15.00  17.87 |             -      -      -
[demo]   HMAS-2 none                1.00   3.62   3.73 |          1.69   4.20   3.89
[demo]   HMAS-2 all                 1.00   3.62   4.71 |          1.24   2.39   3.16
[demo] BoxLift   CMAS        success 40/40    3.6 s
[demo] BoxLift   HMAS-2      success 40/40   14.5 s
[demo] BoxLift   HMAS-1      success 40/40   63.1 s
[demo] BoxLift   DMAS        NameError: name 'state_update_func_local_agent' is not defined.
[demo] BoxLift   HMAS-2 none NameError: name 'cen_decen_framework' is not defined
[demo] BoxLift   HMAS-2 all  NameError: name 'cen_decen_framework' is not defined
[demo]   normalised as in Table I   steps  calls tokens |  paper: steps  calls tokens
[demo]   CMAS                       1.00   1.00   1.00 |          1.99   1.00   1.00
[demo]   HMAS-2                     1.00   6.94   7.85 |          1.11  14.90  21.52
[demo]   HMAS-1                     1.00  29.00  34.11 |          1.33  18.99  24.54
[demo]   DMAS                          -      -      - |          1.42  37.13  50.34
[demo]   HMAS-2 none                   -      -      - |             -      -      -
[demo]   HMAS-2 all                    -      -      - |          1.17  15.21  28.02
[demo] Warehouse CMAS        success 10/10    4.1 s
[demo] Warehouse HMAS-2      success 10/10    9.1 s
[demo] Warehouse HMAS-1      NameError: name 'lifter_weight_list' is not defined.
[demo] Warehouse DMAS        NameError: name 'state_update_func_local_agent' is not defined.
[demo] Warehouse HMAS-2 none NameError: name 'cen_decen_framework' is not defined
[demo] Warehouse HMAS-2 all  NameError: name 'cen_decen_framework' is not defined
[demo]   normalised as in Table I   steps  calls tokens |  paper: steps  calls tokens
[demo]   CMAS                       1.00   1.00   1.00 |          1.73   1.00   1.00
[demo]   HMAS-2                     1.00   3.29   3.28 |          1.16   5.48   9.21
[demo]   HMAS-1                        -      -      - |          1.62   8.52  14.02
[demo]   DMAS                          -      -      - |             -      -      -
[demo]   HMAS-2 none                   -      -      - |          1.23   5.62   9.98
[demo]   HMAS-2 all                    -      -      - |          1.34   5.71  10.56
[demo] control idle       BoxNet1   CMAS   failure over query time limit: 10   ok
[demo] control idle       BoxNet2   CMAS   failure over query time limit: 10   ok
[demo] control idle       BoxLift   CMAS   failure over query time limit: 10   ok
[demo] control idle       Warehouse CMAS   failure over query time limit: 10   ok
[demo] control impossible BoxNet1   CMAS   Syntactic Error: 10   ok
[demo] control impossible BoxNet2   CMAS   failure over query time limit: 10   UNEXPECTED
[demo] control impossible BoxLift   CMAS   Syntactic Error: 10   ok
[demo] control impossible Warehouse CMAS   Syntactic Error: 10   ok
[demo] control context    BoxNet1   CMAS   no result  UnboundLocalError ('response') UNEXPECTED
[demo] control context    BoxNet2   CMAS   no result  UnboundLocalError ('response') UNEXPECTED
[demo] control context    BoxLift   CMAS   no result  UnboundLocalError ('response') UNEXPECTED
[demo] control context    Warehouse CMAS   no result  UnboundLocalError ('response') UNEXPECTED
[demo] control collide    BoxNet2   CMAS   Collision: 10   ok
[demo] control collide    Warehouse CMAS   Collision: 10   ok
[demo] control flawed     BoxNet2   CMAS   Collision: 10   ok
[demo] control flawed     Warehouse CMAS   Collision: 10   ok
[demo] control flawed     BoxNet2   HMAS-2 success: 10   ok
[demo] control flawed     Warehouse HMAS-2 success: 10   ok
[demo] RESULT: FAIL impossible/BoxNet2/CMAS, context/BoxNet1/CMAS, context/BoxNet2/CMAS, context/BoxLift/CMAS, context/Warehouse/CMAS
```

`HMAS-2` uses the state-action history, as in the paper. `none` and `all` are the paper's two other history methods.

**Success** (paper: Table I, GPT-4, 40 runs; here: hand-written planner). The last columns are not a success rate of the method.
They show that the trials can be solved within the step limits.

| Task | Paper: DMAS | HMAS-1 | CMAS | HMAS-2 | Self-test: DMAS | HMAS-1 | CMAS | HMAS-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BoxNet1 | 25.0 % | 52.5 % | 75.0 % | 82.5 % | 40/40 | 40/40 | 40/40 | 40/40 |
| BoxNet2 | 0.0 % | 7.5 % | 27.5 % | 57.5 % | 40/40 | 40/40 | 40/40 | 40/40 |
| Warehouse | 0.0 % | 5.0 % | 15.0 % | 62.5 % | NameError | NameError | 10/10 | 10/10 |
| BoxLift | 52.5 % | 67.5 % | 90.0 % | 100.0 % | NameError | 40/40 | 40/40 | 40/40 |

**Cost per step, relative to CMAS.** The paper normalises per plan, and its frameworks need different numbers of steps. To
compare, its calls and tokens are divided here by its steps, and then by the value of CMAS. This is a derived number,
from averages over different trials.

| Task, framework | Paper: calls | Self-test: calls | Paper: tokens | Self-test: tokens |
| --- | --- | --- | --- | --- |
| BoxNet1, HMAS-2 | 3.5 | 5.5 | 3.2 | 7.4 |
| BoxNet1, HMAS-1 | 3.3 | 5.5 | 4.1 | 8.6 |
| BoxNet1, DMAS | 7.2 | 15.0 | 10.1 | 21.5 |
| BoxNet2, HMAS-2 | 3.4 | 3.6 | 5.3 | 4.6 |
| BoxNet2, HMAS-1 | 7.3 | 3.6 | 8.2 | 4.7 |
| Warehouse, HMAS-2 (here only 4 robots) | 8.2 | 3.3 | 13.7 | 3.3 |
| BoxLift, HMAS-2 | 26.7 | 6.9 | 38.6 | 7.9 |
| BoxLift, HMAS-1 | 28.4 | 29.0 | 36.7 | 34.1 |

What this shows:

- On BoxNet1 the order of the paper, CMAS < HMAS-2 < HMAS-1 < DMAS in tokens, already follows from the protocols. No
  model errors are needed to explain it.
- The paper's costs are not the protocol alone. GPT-4 needed more calls than the minimum with HMAS-1 on BoxNet2 and
  HMAS-2 on BoxLift. On Warehouse the values cannot be compared, because the paper averages 4 to 10 robots. In DMAS on BoxNet1 the paper has fewer calls than the self-test, which averages all
  robot numbers. Did only the small grids succeed there? The paper does not say.
- For HMAS-1 on BoxLift the two numbers agree closely. In the released code this is a fixed cost: the robots get
  the HMAS-2 prompt, which never asks for the word `EXECUTE` that ends the dialogue, so all robots are asked four times
  (1 + 4N calls per step, 17 to 41).
- DMAS grows fastest: from 4 to 32 robots on BoxNet1 it goes from 6900 to 89800 tokens per step, CMAS from 940 to 2200 and HMAS-2
  from 5500 to 15700 (first computer).

**Part B**, session 2 (first computer only, shared):

```
[demo] BoxNet1 2,2 trial 0 CMAS   out of time: 10 steps, 18 calls, 28369 tokens, 408 s
[demo] BoxNet1 2,2 trial 0 HMAS-2 Syntactic Error: 0 steps, 7 calls, 13286 tokens, 100 s
[demo] BoxNet1 2,2 trial 0 HMAS-1 Syntactic Error: 1 steps, 11 calls, 18656 tokens, 152 s
[demo] BoxNet1 2,2 trial 0 DMAS   stopped (re.error: The response in wrong json format: EXECUTE): 0 steps, 3 calls, 4006 tokens, 24 s
[demo] BoxNet1 2,2 trial 1 CMAS   out of time: 9 steps, 12 calls, 21202 tokens, 408 s
[demo] BoxNet1 2,2 trial 1 HMAS-2 out of time: 5 steps, 20 calls, 35895 tokens, 408 s
[demo] BoxNet1 2,2 trial 1 HMAS-1 stopped (re.error: The response in wrong json format: EXECUTE): 1 steps, 6 calls, 9396 tokens, 105 s
[demo] BoxNet1 2,2 trial 1 DMAS   stopped (re.error: The response in wrong json format: EXECUTE): 2 steps, 6 calls, 8440 tokens, 49 s
```

The model proposes impossible moves until the check gives up, or runs out of time. The frameworks completed 19 (CMAS), 5, 2 and 2 steps, too few to
compare their costs. Longer sessions were not run for this reason. The three `EXECUTE` stops are a defect of the
released code, see below.

**Second check** (2026-12-23, another computer, CPU only, no network, 2 CPUs; image built from a fresh clone of the branch): Part A took
6.5 min. All 460 trials are solved again, all normalised steps, calls and tokens are identical to the ones above, and the same 5 controls
fail. (The error lines above are shortened.) Part B was not repeated: its result is from the first computer only.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/yongchao98__multi-agent-framework.git
cd yongchao98__multi-agent-framework
docker build -t osrr/yongchao98__multi-agent-framework:demo .

# Part A: 6 to 12 min, no GPU, no network. It ends with FAIL and exit code 1 (see the summary).
docker run --rm --network none osrr/yongchao98__multi-agent-framework:demo

# Part B: model of 4.7 GB; one session of 55 min
mkdir -p models out
curl -fL -C - -o models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf
docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models:ro" -v "$PWD/out:/out" -e DEMO_OUT=/out \
  osrr/yongchao98__multi-agent-framework:demo docker/run_llm.sh --trials 0,1 --minutes 55 --trial-minutes 6.8
```

## Limitations / notes

- GPT-4 and GPT-3.5 were not used. A user with a key can put it in `LLM.py` and follow the README.
- The scripted dialogues are my assumption of the shortest exchange that the prompts allow: one proposal per robot, then
  `EXECUTE`; "I Agree" in HMAS-2. The trials are new random ones, not those of the paper.
- The scripted Warehouse planner lets two robots swap places on a track, which the simulator accepts.
- **The released code gives HMAS-2 information that CMAS does not get.** Does this explain part of the advantage of
  HMAS-2 in Table I? Not known, because it is not stated that the released code produced the table.
  - BoxNet1 and BoxNet2: CMAS never gets the step history (`prompt_env1.py:105`, `prompt_env2.py:106`), whatever method is chosen. HMAS-1 and HMAS-2 do.
    On BoxLift and Warehouse CMAS gets it too. `data_visua.py` lists CMAS with and without history, so another version may have had both.
    The paper says that all other experiments use the state-action history.
  - BoxLift: the prompt of the robots in HMAS-2 (used by HMAS-1 too) has the state as `{volume: weight}`, without naming the numbers
    (`prompt_env3.py:373`, `:432`). The central planner sees only volumes, in all steps. The paper says that the agents can only observe the size.
- **Refused requests.** After three failed requests, for any reason, `GPT_response` returns the text "Out of tokens". In the first
  request of a step this text has no JSON, so it is not recognised: on the first step the script stops with an `UnboundLocalError`,
  and later it silently executes the previous plan again (20 trials on the first computer ended as "query time limit" or
  "Collision"). In the new requests of the syntactic check it is recognised, with the right label. The history is limited to 3000 or
  4000 tokens and the largest saved prompt of the self-test has 3728, so the first request should rarely reach the limit of 8192.
  The practical effect is another one: without a network or a valid key the user sees the `UnboundLocalError`, not the cause.
  The same happens with a current openai package (3.76.1 tested), because `openai.ChatCompletion` was removed in 1.0.
- **BoxNet2.**
  - An action for a box that is not there passes the check (`env2_create.py:37` returns no message; BoxNet1 asks for a new plan).
    The simulator then changes nothing, and the message is only printed. In plans with several actions, only
    the feedback of the last one is kept.
  - The prompt line of a robot about its own cell shows the targets of another cell: wrong in 313 of 600 cells of the initial
    states. In 34 of the 41 cells where a box could be delivered, its list of possible actions does not say so
    (`env2_create.py:87` and `:95` use the variables of the loop over the other cells). The HMAS-2 prompt also has the full state; the DMAS and
    HMAS-1 prompts do not.
  - With 32 robots, HMAS-2 gets no history, because the prompt leaves no room below the limit of 3000 tokens (paper: 3500).
- **BoxLift.**
  - The state is a dictionary with the volume as key, and the prompts name the boxes by volume, so boxes of equal volume become one
    (there are only 19 possible volumes): of 10, 14, 18 and 24 boxes, on average
    8.0, 10.0, 12.2 and 14.2 are left.
  - A plan may use the same robot for several boxes, or a robot that does not exist. The simulator lifts the boxes.
- **Warehouse.** `move to track_0` is offered to the robots and then rejected (`env4_create.py:98`). One token count is
  dropped (`env4-box-arrange.py:176`), so HMAS-2 is undercounted when a corrected plan is checked again.
- **DMAS and HMAS-1.** `break; break` leaves only the inner loop. After a robot says `EXECUTE`, at least one robot of each
  remaining row is still asked: with a dialogue that ends at the first answer, DMAS makes 2 calls per step in grids of two rows and 4 in grids of four.
- These stop with a `NameError`: DMAS on BoxLift and Warehouse, HMAS-1 on Warehouse, HMAS-2 without history or with all history on
  BoxLift and Warehouse, and `data_visua.py`. These runs cannot be made with the code as released, so the values in Table I
  probably come from another version. With the name in `data_visua.py` corrected, it does not find the results, because the
  folder names now end with the name of the model.
- An answer that is not valid JSON stops the script on BoxNet1, BoxLift and Warehouse. With DMAS and HMAS-1 on BoxNet1 this
  happens to correct answers too: after a rejected plan the robot is asked again, answers `EXECUTE` and the plan, as its prompt demands, and the
  whole text is read as JSON (`env1_create.py:81`, `:114`). A success on the last allowed step is counted as a failure.

## Reviewer note (2026-12-23)

- The branch of the pull request was built from a fresh clone, and Part A gives the same numbers as on the first computer.
- The remarks on the step history, the weights and equal volumes in BoxLift, the `NameError`s, the refused requests and the missing boxes in
  BoxNet2 were tested again, one by one, on the unchanged functions. The one on the token limit was too strong and was corrected.
