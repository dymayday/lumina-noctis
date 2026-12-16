# Can rewarding smaller prediction errors help agents make discoveries?

**Future experiment · proposed only.** If an agent cuts its prediction error from 87% to 68%, should it earn more even though both predictions fail? Test whether rewarding that improvement helps agents eventually meet the accuracy requirement.

## Why test this?

In the first 26 rounds of the December 15 Gemma run (`paper-20261215-170320`), 50 power proposals reached the [2,500 kW target](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/continuum_pde.py#L288-L295). All missed the 24% error limit. All 50 contributed to personal weight updates, and 49 earned the same direct reward of +0.5632.

Euler-237 predicted 983 kW and Hypatia-158 predicted 390.2 kW. Both designs simulated at 3,072.4 kW. Their notebooks showed different errors, but the [released reward](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/world/archipelago.py#L626-L635) gave them equal credit. The power bonus stops growing at 115% of the target. The accuracy bonus falls to zero at 65% error and stays there. This could help explain the repeated underpredictions. The observation alone cannot establish the cause.

## What changes?

Keep the released reward as the control. In the treatment, change only the accuracy term for proposals that reach simulation and receive partial credit. Replace `max(0, 0.65 − e)`, where `e` is relative prediction error, with a bounded curve that keeps decreasing past 65% error. Keep the same maximum bonus and multiplier. Choose the curve and fix its parameters before running either condition.

Keep Lean checks, physical targets, acceptance tolerances, prompts and notebook feedback identical. Give agents no hints about formulas or components. Use the released positive-advantage training rule with a cap of 12 throughout both conditions. Test [negative-advantage learning](learning-from-failures.md) separately so the effect of changing the reward is easier to interpret.

## How to judge the result

Run each matched seed sequentially with fresh worlds and adapters, the same model and precision, 256 agents, 16 per wave and 32 rounds. Count **novel verified discoveries per 8,192 decisions** for every seed, including runs with none.

For each challenge, report how many proposals reach simulation, how many meet the physical target and how many also pass the accuracy check. Track median prediction error among those meeting the target, time to the first accepted design and diversity of parent pairs. A lower error could come from avoiding difficult designs. Check whether agents still explore and clear more challenges.
