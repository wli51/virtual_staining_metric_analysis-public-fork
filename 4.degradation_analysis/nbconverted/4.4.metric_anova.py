#!/usr/bin/env python
# coding: utf-8

# # How much metric variation is associated with blur and biology?
# Use all sampled production IQA nuclei without profile filtering or channel averaging.
# For each metric and degradation family, fit the Type II model from 1.5 with categorical cell line, seeding density and channel, a continuous degradation parameter (blur σ in pixels), and all pairwise interactions.
# Exclude nonfinite values per metric.
# Count-weighted group means and within-group sums of squares reproduce the individual-observation fit.

# In[1]:


import sys
from pathlib import Path

from IPython.display import display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.anova import metric_anova

results = project / '4.degradation_analysis/results/4.4.metric_anova'
results.mkdir(parents=True, exist_ok=True)
anova = metric_anova()
anova.to_parquet(results / 'variance_partition_results.parquet', index=False)
display(anova.groupby(['transform_name', 'metric_name']).n_obs.first())


# ## Effect sizes by metric
# Each entry is a term’s Type II sum of squares divided by the corrected total (η²).
# The design is unbalanced, so columns need not sum to one.
# Nuclei share fields and wells and recur across channels and blur levels; interpret effects descriptively, not as independent tests.

# In[2]:


for family, table in anova.groupby('transform_name'):
    print(family)
    effects = table.pivot(index='term', columns='metric_name', values='eta2')
    ordered = effects.loc[table.term.unique()]
    display(ordered.style.format('{:.3f}').background_gradient(cmap='Blues', axis=None))
