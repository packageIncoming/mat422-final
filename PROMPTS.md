# Prompt log

The AI agent for this project is Claude (Anthropic). This file logs every prompt that changed the pipeline, what the agent did, and what it got wrong.

## October 25, 2026. Data collection

Prompts were given in a chat session while picking the data source.

- I asked for a way to get grocery prices for the ProteinPerDollar items. The agent wrote `fetch_prices.py` against the Kroger Products API.
- Agent error. The first ID lookup returned 0 products. Kroger's product ID is the UPC without its check digit, padded to 13 digits, and the agent had sent the raw UPC. It fixed the conversion and the lookup worked.
- Agent error. The first full run hung with no error. Kroger slows down fast clients without sending a 429. The agent added a persistent session, a 20 second timeout, retries and a slower request rate, then the run finished.
- Result. 408,859 UPCs queried, 69,815 found in Kroger's catalog, 21,519 with a price at the store.

## November 25, 2026. Join and cleaning

Prompt: "here's the repo https://github.com/packageIncoming/mat422-final put whatever you need, and get to merging."

The agent wrote `src/build_dataset.py`. It took three runs to get right.

- Run 1 took package weight from Kroger's net weight field first. That field is rounded to 0.01 lb, which is about 4.5 g and too coarse for small packages. A 10.2 oz pizza came out as 285.8 g when it should be 289.2 g. The agent switched to parsing the printed size field first and only using net weight when the size is not a plain weight or volume.
- Run 1 also used the USDA label (serving size times servings per package) as a last fallback for package weight. Checking it against Kroger showed the label weight is far too small for about 40% of products because servings per package is often just 1 in the export. The agent removed the fallback and dropped the 58 products with no usable Kroger weight.
- Run 2 showed some UPCs point to different products in the two sources. One UPC was a brownie in the USDA data and cat food at Kroger. The agent added a filter that drops a product when the two names share no words. This removes 49 rows. About half of those were real mismatches and the rest were abbreviated Kroger names, so some mismatches with one shared word are still in the data.
- Run 3 is the current version. 20,950 products, row counts per filter in `data/filter_log.csv`.

Filters the agent added that were not in my plan.

- Drop products sold by weight (7 rows) since their price is per pound and not per package.
- Drop serving sizes not in g or ml (178 rows, mostly supplements).
- Drop rows with more than 100 g of fat or carbs per 100 g, or more than 900 kcal per 100 g, along with the protein check from the plan.
- The name overlap filter above.
