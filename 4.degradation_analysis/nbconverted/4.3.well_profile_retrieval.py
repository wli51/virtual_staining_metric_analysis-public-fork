#!/usr/bin/env python
# coding: utf-8

# # Well-level CP and MorphEm retrieval across blur
# Use the 4.1 sample of up to 500 nuclei per cell line retained by both backends, matching by `fov_id` and `object_id` and aligning levels by `source_id`.
# Average nuclei within each FOV, then average FOVs equally within each physical well (plate, well).
# Use reference-standardized, pruned CP features and unscaled MorphEm embeddings.
# L2-normalize each well vector per CP compartment–channel group or MorphEm channel, then concatenate and normalize again so groups contribute equally within each backend.

# In[1]:


import sys
from pathlib import Path

from IPython.display import display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.retrieval import plot_retrieval, retrieval_map, well_profiles

output_dir = project / '4.degradation_analysis/results/4.3.well_profile_retrieval'
output_dir.mkdir(parents=True, exist_ok=True)

wells, sigma, profiles = well_profiles(per_line=500)
print(f'{wells.nuclei.sum():,} nuclei · {wells.fovs.sum():,} FOVs · {len(wells)} wells · '
      f'{wells.Metadata_Plate.nunique()} plates · {wells.cell_line.nunique()} cell lines')
print('Levels × wells × features:', {k: v.shape for k, v in profiles.items()})


# ## Directed neighborhood retrieval
# For each query, rank all **other wells on the same plate** by decreasing cosine similarity, excluding the same well even across levels.
# A fixed shuffle breaks ties consistently.
# Average precision (AP) is the mean precision at all ranks matching the query's cell line, seeding density, or both, evaluated separately.
# Mean AP (mAP) weights query wells equally and excludes queries with no positives for that target.
# The diagonal measures within-level retrieval; off-diagonal cells test retrieval across levels, keeping both directions and including the reference.

# In[2]:


scores = retrieval_map(wells, sigma, profiles)
assert len(scores) == len(profiles) * 3 * len(sigma)**2
heatmaps = plot_retrieval(scores)
heatmaps.savefig(output_dir / 'retrieval_map_query_vs_gallery_blur_heatmaps.png', dpi=200)


# ## Same versus different blur levels
# Within each category, CP circles appear on the left and MorphEm triangles on the right.
# Each point represents one directed level pair, colored by absolute blur difference.
# Diamonds and bars show each backend's median and interquartile range across pairs, not confidence intervals: pairs share wells.
# Dashed lines show expected random-ranking mAP based on each eligible query's gallery size and positive count.
# Compare backends within each target because the relevance sets and baselines differ.

# In[3]:


scores['gap'] = (scores.query_sigma - scores.gallery_sigma).abs()
scores['comparison'] = scores.gap.eq(0).map({True: 'Same level', False: 'Different levels'})
summary = scores.groupby(['target', 'comparison', 'backend']).agg(
    pairs=('mAP', 'size'), eligible=('eligible', 'first'), random_mAP=('random_mAP', 'first'),
    median=('mAP', 'median'), q25=('mAP', lambda x: x.quantile(.25)), q75=('mAP', lambda x: x.quantile(.75)),
)
display(summary.round(3))
jitter = plot_retrieval(scores, jitter=True)
jitter.savefig(output_dir / 'retrieval_map_same_vs_different_blur_all_targets.png', dpi=200)


# In[4]:


# Standalone scatter figures in the same order as the combined plot.
from utils.analysis.retrieval import TARGETS

panels = {}
for target in TARGETS:
    panels[target] = plot_retrieval(scores.loc[scores.target == target], jitter=True)
    slug = target.lower().replace(' + ', '_and_').replace(' ', '_')
    panels[target].savefig(output_dir / f'retrieval_map_same_vs_different_blur_{slug}.png', dpi=200)
