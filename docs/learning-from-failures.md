# Can agents learn from failed experiments without human hints?

**Future experiment · proposed only.** If agents learn to avoid responses that scored poorly relative to their peers, will they discover more or explore less?

In the optical challenge, many agents reused a successful bridge. Lean could reject the equation even if a different equation would make the same components useful. Penalizing the entire response risks teaching an agent to abandon a promising idea. The agents must decide what to change. We give them no new hints, labels or forbidden combinations.

## What changes

- **Control.** Keep the [released GRPO trainer](https://github.com/lamm-mit/Principia/blob/ab1cecc16d91a40d0a2abc9fcae251f1ae9e65db/principia/evolution/real_gemma4_runner.py#L426-L449). Each round it selects up to 12 valid JSON responses with standardized advantage above 0.05 and direct reward above −0.05. A Lean rejection earns exactly −0.05. Agents still see compiler feedback in their notebooks.
- **Treatment.** Keep the same positive selection rule. Also use a small sample of valid responses with negative advantage to reduce the probability of those responses in similar situations. Use the existing round rewards, including royalties. Cap the magnitude of the negative advantage. A failed design can still outperform its peers, so failure alone never triggers a penalty in training.

Before launching, fix the negative sample count, selection rule, cutoff and cap. Report actual update counts and compute costs. Adding examples changes the amount of training, so this comparison tests the combined effect of the new rule and the extra updates.

## What would count as progress?

Run the two conditions sequentially with fresh worlds and adapters for each matched seed. Hold the model, precision, [paper rules](reproduction.md#paper-rules-comparison), prompts, notebook feedback, mentorship and shared training fixed. Give each population 256 agents and 32 rounds of 16-agent waves.

The primary outcome is **novel verified discoveries per 8,192 decisions**. Report each seed pair, including zero-discovery runs.

Also track how often an agent repeats a rejected proposal, how many designs reach simulation and pass, and prediction error by challenge. Track proposal volume, distinct parent pairs and variation across agents. Fewer rejections mean little if agents simply stop trying unfamiliar combinations.
