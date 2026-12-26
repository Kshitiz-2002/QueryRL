# Decisions

| Choice | Alternative | Reason |
|---|---|---|
| Remove test rows that overlap with **all** 100,000 original train rows | Only with the rows we train on | Stricter, and enough test rows remain (1,684 before taking 500) |
| "Same table definitions" compares the CREATE statements only | Compare the whole context | The same tables with other rows are still the same tables |
| Train, GRPO and validation rows never share a question or table definitions | Only separate test | Validation would otherwise look better than it is |
| Trivial queries: `SELECT *`, `SELECT COUNT(*)` and each single column, for every table | Only `SELECT *` | All of these can be written without understanding the question |
| Prompt has the full context, with the INSERT rows | Table definitions only | It is how the dataset is made, and the rows show how values are written. The cost: a model could copy an answer from the rows, so the reward gives 0 to queries that read no column |
| Second database = the original plus UPDATE and INSERT statements, built from the row id | Random new tables | Keeps names, types and links between tables. Ids are copied, never altered, so joins still work |
| Take the second database where the correct answer changes, if one is found | First attempt | A changed copy with the same answer catches nothing |
| Second database is not used in the reward | Use it in training too | The spec keeps it for the final test. It then also shows whether training learned to be right by luck |
| The answer is the first code block, or else the whole text | Search the text for SELECT | Several blocks would let the model hedge |
| SFT and GRPO get ready-made prompt text | Let TRL apply the chat template | Training and evaluation then use exactly the same text |
| GRPO after SFT keeps training the same adapter | Merge it and add a new one | One adapter to save and load |
| No KL term (`beta` 0) | A small `beta` | TRL's default. It saves the memory and time of a reference pass. The learning rate and step count limit the drift |
| Ordered comparison is strict, including ties | Accept any order among ties | Simpler. A correct query can lose if ties come out in another order |
