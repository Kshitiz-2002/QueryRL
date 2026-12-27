# 30 failures of the best system

SFT has the highest average on the test set, so this sample comes from its seed 0 run: 30 of its 209 wrong answers, drawn with a fixed random seed (`sample_failures` in `src/queryrl/compare.py`). Claude (the AI assistant that helped build this project) read and grouped them. Another reader could place a few differently. The ids are the dataset's own.

| Group | Count | Question ids |
|---|---|---|
| Bad data in the example | 14 | 5061, 1044, 2106, 1968, 3238, 5570, 849, 47, 3451, 2025, 5473, 1594, 3369, 2506 |
| Wrong column | 6 | 643, 3303, 5000, 4844, 473, 2183 |
| Wrong join | 4 | 894, 1892, 2243, 1886 |
| Wrong aggregation | 3 | 2446, 237, 3255 |
| Misread question | 3 | 3394, 2740, 1633 |

## Bad data is the largest group

In 12 of these 14, the model's answer looks right, or at least as reasonable as the reference. Examples:

- **5061:** "How many public schools are there in California, and what is the average enrollment per school?" The reference returns only the average. The model returned both.
- **849:** "What is the total number of public hospitals in cities with a population greater than 1 million?" The reference lists one number per city. The model returned the total.
- **2025:** "What is the average home run distance for each player ...?" The reference groups by team. The model grouped by player.

In the other two (2106, 1594), the reference is wrong and so is the model.

So the scores in this project are too low for every system. This sample doesn't say by how much: it only covers wrong answers of one system, and bad references could also turn wrong answers into matches.

## The model's own mistakes

- **Wrong column:** an extra or missing column (643, 3303, 4844), an id where a name was wanted (473), or a misspelt name (5000, 2183: `acommodation_cost`).
- **Wrong join:** three times it used a column from a table it never joined. Once it gave two tables the same alias.
- **Wrong aggregation:** for example `AVG(price)` where the question asks for price per square foot (237).
- **Misread question:** for example "more than 30 minutes" became `Duration > 180` (2740), and only home games were counted (1633).
