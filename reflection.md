# Individual AI Project - Personal Reflection

**Michele Landra**

## 1. What went wrong?

For this project, I used AI coding agents to investigate whether information from previous marketing campaigns could improve the prediction of bank term-deposit subscriptions. I organised the work into Guided and Autonomous analyses and approached both with a critical attitude, deliberately looking for mistakes rather than accepting the agents’ outputs without questioning them. The most significant error emerged during the Guided random-split sensitivity analysis, where the agent implemented a train-first procedure instead of the test-first procedure specified in the original plan. By independently checking the indices and comparing the two workflows, I identified the discrepancy. Even the agent’s first proposed correction contained another error.

## 2. Why did it go wrong?

What I found particularly interesting was that the incorrect procedure had initially passed the agent’s own verification checks. The sample sizes were correct and the results were reproducible, but the actual observations assigned to each subset did not match the intended methodology. The checks confirmed internal consistency without verifying compliance with the original instructions. I also realised that not every limitation could be attributed to the agent: some originated from my own experimental design, including the lack of a common hyperparameter-search grid for Model C. This highlighted how both implementation errors and incomplete specifications can affect an analysis.

## 3. What did I learn?

The main lesson I learned is that reproducibility does not necessarily imply correctness. Before this project, I was already sceptical about relying entirely on AI-generated analyses, but this experience gave me a concrete example of why independent verification matters. I also learned to distinguish statistical performance from practical usefulness. Although Model B achieved a statistically significant improvement in predictive discrimination, the models remained poorly calibrated. This showed me that obtaining a positive statistical result is not enough: its interpretation and limitations are equally important.

## 4. What does this imply for relying on AI agents in the future?

I would continue using AI agents for analytical tasks because they can significantly accelerate coding, data processing and model evaluation. However, I would place greater emphasis on designing verification procedures before the analysis begins, rather than checking only the final outputs. In particular, I would independently verify critical intermediate steps, compare results against clearly defined reference procedures and question the agent’s explanations when the evidence is insufficient. Ultimately, I would treat an AI agent as a useful analytical collaborator, but not as an authority whose conclusions can be trusted simply because its code runs successfully.
