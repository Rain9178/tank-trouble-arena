# Killfield opponents for the headless league

`killfield-hybrid` runs Cichlider’s exported Hybrid PPO policy. `killfield-planner` runs the upstream Killfield planner with 512 rays and its L1 opponent model. Both use the upstream Rust observation or planning code through the project’s local bridge. [Pinned source](https://github.com/Cichlider/killfield/tree/8577ce03532377d649412205de42f8c5f1c65564)

## Local setup

From the Tank Trouble Arena directory, run the setup and readback checks below. Setup uses the project-local Rust toolchain when available and otherwise looks for Cargo on the machine. The download is about 1.8 MB across the source code, checkpoint and verification assets. The browser parity check uses Node.js.

```powershell
python -B tools/fetch_killfield.py
python -B tools/fetch_killfield.py --verify
python -B tools/check_killfield_runtime.py
python -B -m unittest discover -s tests -p test_external_league.py -v
```

The league evaluator accepts either name as an actor or opponent. `--rule-period 1` runs a fresh decision every FastArena tick. Cargo builds from the local verified files without fetching Rust dependencies. The setup records the compiler and SHA-256 hashes of the pinned source manifest, local bridge inputs and built library.

## Identity and scope

The upstream source is pinned to commit `8577ce03532377d649412205de42f8c5f1c65564`. The Hybrid export identifies its training checkpoint as `v17b_gs_league_u352.pt`. The published float32 weights have 1,046,004 bytes and SHA-256 `96d48cdfcd9a86e6cdcb841af5f6da173f47aa7e26a7fd167b80292a11bad83c`. Killfield’s MIT license covers its source code and reserves the rights in the original Tank Trouble game. The checkpoint is fetched into the local cache from its pinned public URL. [Upstream license](https://github.com/Cichlider/killfield/blob/8577ce03532377d649412205de42f8c5f1c65564/LICENSE), [checkpoint manifest](https://github.com/Cichlider/killfield/blob/8577ce03532377d649412205de42f8c5f1c65564/viewer/assets/hybrid.json)

FastArena settles all league results and still controls tank contacts, shell flight, trigger handling and round timing. The bridge maps its wall rectangles and cell edges, tank poses, active shells and action history to Killfield’s reference units and 18 discrete actions. Killfield’s prediction code keeps its original 40 ms internal dynamics. The local referee advances in 50 ms ticks. The L1 opponent model uses the last controls where the referee supplies them and estimates them from motion and the trigger latch otherwise. The projection leaves upstream wall-contact flags unset because FastArena does not expose corresponding contact states. Results represent local standard-shell play under those approximations. Official Tank Trouble and upstream Killfield have their own referees.

The original PyTorch export fixture matched the local action and had a maximum absolute logit error of `3.815e-6`. The published Killfield WASM engine supplied 12 additional observations across both seats, 10 with live shells. All 12 local actions matched the upstream browser policy, with a maximum absolute logit error of `9.537e-6`. These checks exercise inference on identical inputs. [Upstream test fixture](https://github.com/Cichlider/killfield/blob/8577ce03532377d649412205de42f8c5f1c65564/viewer/assets/hybrid-parity.json)

The paired local smoke used one generated maze and a one-second limit per seat. Both opponents made 20 decisions in each seat with zero fallback decisions. Both rounds reached the simulation limit, so this run does not estimate win rates.
