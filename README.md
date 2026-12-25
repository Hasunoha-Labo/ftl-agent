# FTL-Agent

English · [日本語](README.ja.md)

How can an agent win a fight and still have enough resources for the next one? We study this question with reinforcement learning in *FTL: Faster Than Light*. The project is in development. Our long-term goal is a full run on Hard with the Kestrel A and Advanced Edition enabled.

## Run the learning code without the game

Install Git and uv. From a clean clone, run the following commands. The first run downloads Python and the locked dependencies, including PyTorch.

```sh
git clone https://github.com/Hasunoha-Labo/ftl-agent.git
cd ftl-agent
uv run --locked --group train python -m pytest -q tests_train/test_model.py tests_train/test_ppo.py tests_train/test_layout.py tests_train/test_time_step_gae.py
```

These tests exercise the network, policy updates and reward calculations on controlled inputs. For the broader training suite, run `uv run --locked --group train python -m pytest -q tests_train`. Some tests need Git metadata. A ZIP download omits it.

## How the agent learns

1. [The encoder](learn/encode.py) turns an observation and possible actions into a frame. [The network](learn/model.py) scores each action using only what a player can see.
2. During training a separate value estimator can use extra state to assess decisions. Its gradients stop at the shared representation. The policy can play without this estimator.
3. [Proximal Policy Optimization (PPO)](learn/ppo.py) updates the policy. The [timing tests](tests_train/test_time_step_gae.py) show how the algorithm assigns credit when several actions occur while the game clock is paused.

## Single-battle experiment

In experiment `c2-prod8`, the agent won **15 of 400 battles before training and 252 of 400 after training**. We sampled actions from the policy. Each evaluation combined ten training runs, twenty held-out starting states and two branches per state. Trials share starting states. This experiment measures one battle at a time. A whole game requires many more decisions.

See the [evaluation code](learn/check2.py), [full-game scoring](learn/fullgame_score.py) and [published counts](https://github.com/Hasunoha-Labo/research/tree/main/ftl-agent).

This snapshot comes from commit `3194e476` of 25 December 2026. It includes the Python environment interfaces, learning code and tests. Running live battles requires a separate game installation and native integration. Neither is included. The snapshot also omits game assets, recorded runs and trained weights, so the tests cannot reproduce the historical win rates.
