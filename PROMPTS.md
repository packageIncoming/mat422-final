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
- Run 3 gave 20,950 products. Row counts per filter are in `data/filter_log.csv`.

Filters the agent added that were not in my plan.

- Drop products sold by weight (7 rows) since their price is per pound and not per package.
- Drop serving sizes not in g or ml (178 rows, mostly supplements).
- Drop rows with more than 100 g of fat or carbs per 100 g, or more than 900 kcal per 100 g, along with the protein check from the plan.
- The name overlap filter above.

## November 25, 2026. H1 baseline and OLS

Prompt: "now perform the cateogry-mean baseline and OLS for H1, come back to me with any issues or new interesting findings"

The agent wrote `src/h1_baseline_ols.py`. It fits a category-mean baseline and four OLS models with a QR decomposition, on an 80/20 split stratified by category.

- Agent error. The first run crashed in cross-validation because the baseline was scored on the training fold and not the validation fold. The agent fixed it and reran.
- The agent merged the 30 categories with fewer than 10 products into "Other" (128 rows) so the split could be stratified. This was not in my plan.
- The agent added `is_liquid` as a feature since liquids are measured per 100 ml.
- The agent flagged that package size alone gives a test R² of 0.62, because package weight is the denominator of the target. The same full model scores 0.42 when judged on shelf price.

## November 25, 2026. H1 rescored

Prompt: "My intuition tells me this is a fault in how things are being scored rather than a finding. Putting that much emphasis on package weight seems wrong"

- I caught that the 0.74 was inflated. The agent had reported H1 as passing even though package size alone scored 0.62.
- The agent agreed the score was the problem. The target is price divided by package weight and package weight is also a feature, so the model is graded partly on something it was given.
- Fix. The baseline is now category plus package size. Every model also gets an R² on plain shelf price, and the gain from adding the nutrients has a bootstrap confidence interval (1,000 resamples).
- The model itself did not change. Its predictions and errors are the same as before.

## November 25, 2026. Within-category check

Prompt: "what if we control for category/size?"

The agent wrote `src/h1_within_category.py`. It fits size only and size plus nutrients inside each category with at least 150 products, scored out of fold.

- Agent error. The first run gave Candy an R² of -1.46 once nutrients were added. The cause was a cleaning gap from the earlier step. The agent had checked protein, fat, carbs and calories for impossible values but not sodium, fiber or sugars. One candy bar had 200,000 mg of sodium per 100 g, which is more than pure salt.
- Fix. `build_dataset.py` now also drops rows with sodium above 40,000 mg per 100 g or fiber or sugars above 100 g per 100 g. The dataset went from 20,950 to 20,941 products and every H1 result was rerun.

## November 25, 2026. Bug audit

Prompt: "any other bugs?"

The agent audited the dataset and found two more problems in its own cleaning code.

- Agent error. For sizes like "6 ct / 9.5 oz" the agent multiplied the count by the weight. Kroger uses that format both ways. Sometimes the weight is per item and sometimes it is the whole package. About 380 products had a package weight several times too large, which made them look several times too cheap per 100 g.
- Agent error. Products sold by volume but labeled per gram (ice cream, dressings, olives) had their price computed per 100 ml and their nutrients per 100 g.
- Fix. Package weight now has to be consistent between Kroger's size field and its net weight field. Multipacks use whichever reading of the size matches the net weight. Products where the two fields disagree are dropped. Volume sizes use the net weight when the label is in grams.
- The agent also added label checks. It drops rows where sugar or fiber is more than total carbs, where protein, fat and carbs add up to more than 105 g per 100 g, or where calories are 0 but the macros say at least 50 kcal.
- The dataset went from 20,941 to 19,935 products. All H1 results were rerun.
- Known leftover. A few multipacks are still wrong when Kroger's net weight is itself per item.

## November 25, 2026. Dataset validation

Prompt: "you have been bumped to "extra". Validate and certify the dataset is as clean and usable as possible before we move fowrard."

The agent audited both raw sources, the join, the package weights and the nutrition labels, then rewrote `src/build_dataset.py` and added `src/validate_dataset.py`. It found the problems below. Most were in the data. Some were gaps in the cleaning code the agent had written earlier the same day.

- Agent error. When two USDA items mapped to the same Kroger ID the agent kept whichever came first in the file. One of each pair has an invalid UPC check digit. In at least one case the wrong one was kept. UPCs with a bad check digit are now dropped before the join (706 in the USDA file, 14 that had matched a Kroger product).
- Agent error. The name filter counted the brand as a shared word. For Kroger's own brands that let a potato salad match aluminum foil, because both said "Kroger". The filter now ignores brand words and is stricter for store brands.
- Agent error. The multipack fix from the bug audit trusted Kroger's net weight too much. Kroger sometimes gives the weight of one item for a whole multipack, so a 6 pack of soda was kept at the weight of one can. Package weight is now resolved from three sources (Kroger size, Kroger net weight, USDA label) and a product is dropped when they contradict each other.
- Data problem. USDA labels with a serving under 5 g are mostly rounded to zero. 88% of labels with a serving of 1 g or less list 0 calories. These 897 products were removed.
- Data problem. Kroger's API returns its own nutrition label for 90% of the priced products. Comparing it to the USDA label showed 532 products where the USDA values are scaled wrong by a factor of serving size / 100. Most of them are in the USDA category "Milk/Milk Substitutes", where 87% of the labels that could be checked were wrong. Another 1,121 products had labels that contradict each other in some other way, including calories stored in kJ and nutrients stored as 0 when they were missing.
- The agent checked 15 well known products against their real labels (Coca-Cola, Honey Nut Cheerios, Barilla spaghetti, Lay's, Oreo and others). All matched except one hand-entered Jif row that was missing sugar and sodium, which the new label check now removes.
- The agent read a random sample of 100 final rows by hand and found no clear errors.
- The dataset went from 19,935 to 17,611 products. 14,293 of them have both weight and label confirmed by a second source. `python src/validate_dataset.py` passes all 30 checks and the build is byte-identical when rerun.
- H1 was rerun. Nutrients alone now reach a test R² of 0.44, up from 0.31, because the removed rows were mostly noise in the nutrient columns. The full model is at 0.72, or 0.50 on shelf price. The numbers are about the same on the verified rows only.

## November 25, 2026. H2 gradient boosting

Prompt: "continue to H2"

The agent wrote `src/h2_boosting.py`. It uses the same 80/20 split as H1 and picks hyperparameters by 5-fold cross-validation on the training set.

- Linear side. OLS and ridge with alpha from 0.01 to 1000. Ridge at alpha 1 won, but the two are the same to three decimals.
- Boosting side. scikit-learn HistGradientBoosting with learning rate 0.05 or 0.1 and 15, 31 or 63 leaves. The best was 0.1 with 63 leaves. All six settings scored between 0.836 and 0.853 in cross-validation, so the result does not depend on the tuning.
- Result. Boosting reaches a test R² of 0.863 against 0.722 for ridge. The gain of 0.141 (95% interval 0.129 to 0.155) is above the 0.05 threshold, so H2 is supported.
- Run note. The full script takes about 3 minutes, which is longer than the agent's shell on my machine allows. The agent ran it in its own cloud environment with the same scikit-learn version (1.7.2), then refit the final ridge and boosting models on my machine and got the same test R² to four decimals.
- Checks the agent added that were not in my plan.
  - It reran the comparison with whole brands held out. 14% of products share a category, package size and identical label with another product, so a random split lets the model see near copies of the test rows. With brands kept together the gain drops from 0.134 to about 0.058. This number was corrected in the verification pass below.
  - It measured what the nutrition label adds inside each model. The label adds 0.021 R² to the linear model and 0.071 to boosting.
  - It bootstrapped the ridge fit 500 times to see which macro has the largest coefficient. On all rows fat was largest 64% of the time and protein 36%. On the verified rows protein was largest 93% of the time.

## November 25, 2026. H3 PCA and k-means

Prompt: "onto h3"

The agent wrote `src/h3_pca_kmeans.py`. It standardizes the seven nutrients on the training set, runs PCA with an SVD, and runs k-means on the first three components for k from 2 to 30. k is picked by silhouette score. The adjusted Rand index is measured on the test set.

- Agent error. The agent told me H3 names a "USDA top-level category" that does not exist, and it tested against the 148 USDA categories and Kroger's 20 departments. My submitted plan says "about a dozen collapsed groups". The agent had worked from draft wording. This was fixed in the verification pass below.
- Part 1. The first three components explain 72.9% of the variance (72.0% on the test set). The threshold was 80%, so this part is not supported. It takes four components to pass 80%.
- Part 2. Silhouette picks k = 4. The adjusted Rand index against the 12 collapsed food groups is 0.135, and the best value over every k from 2 to 30 is 0.218. The threshold was 0.30, so this part is not supported. The first run reported 0.044 against USDA category and 0.106 against Kroger department, which was not the test in my plan.
- The agent checked two other versions of the PCA. With a log transform three components explain 78.7%. Without standardizing they explain 100%, but only because sodium is in mg and swamps everything else, so that version means nothing.
- Check the agent added that was not in my plan. It refit ridge and boosting with the three components in place of the seven nutrients. Three components keep 84% of what the label adds in ridge and 67% of what it adds in boosting.
- The four clusters are readable even though they do not match categories. They are sweets, high-fiber grain products, high-fat foods, and low-calorie foods and drinks.

## November 25, 2026. Verification pass, figures and outline

Prompt: "now go back through and verify data and findings, and produce charts and the outline for the paper to fill in"

The agent reran everything and checked it a second way.

- Dataset. The build was run twice and gave a byte-identical file. The agent also rebuilt price, names, nutrients, package weight and the label check from the raw files with separate code. Everything matched.
- H1 and H3 reruns were byte-identical. A second implementation in scikit-learn gave the same numbers.
- H2 reran identically in the agent's cloud environment and on my machine once the folds were fixed.

Agent errors found in this pass.

- H2 with brands held out did not reproduce. The cloud run gave a gain of 0.057 and my machine gave 0.063. scikit-learn's GroupKFold breaks ties between groups of equal size with a sort that depends on the numpy version. The agent replaced it with folds built by hand in `group_folds` and now repeats the brand split three times. The gains are 0.060, 0.053 and 0.060, with a mean of 0.058. The lower end of each interval is under 0.05, so for brands the model has not seen the result is borderline.
- H3 was tested against the wrong grouping, as noted above. The agent wrote `data/category_groups.csv`, which maps the 181 USDA categories to 12 food groups, and rescored. The verdict did not change. The agent made the 12 groups from the category names after the data had been seen, and I need to review them.
- The dataset the agent had called clean still has 7 multipack drinks listed with the size of one can or bottle. The agent found them by reading the largest test errors. They are in `data/known_errors.csv`. They were left in, since no rule finds all of them without looking at the price. Taking them out of the test set moves ridge from 0.722 to 0.723 and boosting from 0.863 to 0.865.

Work from my plan that had not been done.

- `src/secondary_protein.py` runs price per gram of protein as a second target, a logistic regression, and the list of categories priced above or below what their label predicts.
- New finding. In boosting, the label and package size with no category (0.841) beat category and package size (0.792). In the linear model it is the other way around (0.651 against 0.701).

Other changes.

- `src/make_figures.py` draws the 14 paper figures from the saved results.
- `src/h1_baseline_ols.py` now saves the protein minus fat test, the size elasticity and the diagnostics to `results/h1_tests.csv`.
- `src/sensitivity_known_errors.py` writes the comparison with and without the 7 known errors.
- The agent wrote an outline for the paper with every number traced to a result file. The writing of the paper is left to me.
