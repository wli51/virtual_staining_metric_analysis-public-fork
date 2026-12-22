#!/usr/bin/env python
# coding: utf-8

# # Paired CP and MorphEm profile distortion
# Sample nuclei once across production sources and post-QC CP groups, visiting distinct physical wells before repeating any.
# A matched cell can contribute multiple nuclei.
# Match MorphEm by FOV and nucleus ID, then compare each nucleus with its undegraded reference at each blur level before averaging.
# The small sample keeps pairwise clustering tractable.

# In[1]:


import sys
from pathlib import Path

from IPython.display import Image, display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.cp import WELL, sample_cp, single_cell_cp
from utils.analysis.morphem import single_cell_morphem
from utils.analysis.profile_plots import profile_maps

results = project / '4.degradation_analysis/results/4.1.profile_distortion'
sample, positions = sample_cp(per_line=12, seed=42)
print(f'{len(sample)} nuclei · {sample.cell_line.nunique()} cell lines · {sample.groupby(WELL).ngroups} wells')


# ## Paired distances and heatmaps
# Compute cosine distance ($1-\cos$) for each CP compartment–channel group and its feature families after reference imputation, scaling and correlation pruning.
# Use unscaled MorphEm vectors per channel; zero norms give undefined distances in either backend.
# Average distances, not profiles, within each blur level and cell line.
# Rank rows globally and cell lines within each blur block by decreasing mean distance, or cluster both axes across all groups without gaps (Euclidean distance, complete linkage).
# Colors saturate at the backend’s 99th percentile for bulk distances; grey marks undefined values.
# 
# The exported fine maps retain individual nuclei and show absolute changes in reference SD units, with a separate color scale.
# MorphEm uses the full retained reference cohort for each channel dimension and excludes nonfinite or nonpositive scales.

# In[2]:


cp = single_cell_cp(sample, positions)
morph = single_cell_morphem(sample)

cp_paths, cp_orders = profile_maps(cp, project, results / 'cp', morphem=morph[1])
morph_paths, morph_orders = profile_maps(morph, project, results / 'morphem')

paths = set(cp_paths.values()) | set(morph_paths.values())
assert len(cp_paths) == 9 and len(morph_paths) == 6
assert paths == set(results.rglob('*.png')) and len(paths) == 15
assert all(path.stat().st_size > 0 for path in paths)
print(f'{len(paths)} PNGs: {len(cp_paths)} CP (including stitched), {len(morph_paths)} MorphEm')


# ## CP and MorphEm bulk comparisons
# Each ranked map is followed by its fully clustered counterpart: CP whole groups, CP families, then MorphEm channels.
# `cp_paths` and `morph_paths` locate the exports; `cp_orders` and `morph_orders` record row and column identities in display order.
# 
# The final stitched map uses CP family distances alone to order the columns and CP rows.
# After a gap, it appends five MorphEm channels ranked by decreasing mean distance.
# Both blocks use the same CP bulk color scale, so MorphEm changes neither the CP order nor the color limits.

# In[3]:


family = cp_orders['family']
stitched = cp_orders['stitched']
n_cp = len(family['rows'])
assert stitched['columns'].equals(family['columns'])
assert stitched['rows'].iloc[:n_cp].equals(family['rows'])
assert len(stitched['rows']) == n_cp + 5

for path in (
    cp_paths['whole'], cp_paths['whole_clustered'],
    cp_paths['family'], cp_paths['family_clustered'],
    morph_paths['whole'], morph_paths['whole_clustered'],
    cp_paths['stitched'],
):
    display(Image(filename=str(path), width=1500))
