# Assets and licences

**Short version: HSRLab contains no Toyota assets, and never will.** Everything
derived from them is generated locally and gitignored. Verify with
`git ls-files | grep -iE "third_party|generated|\.usd|\.stl|\.dae"` — it returns
nothing.

## Upstream dependencies

| Package | Contents | Licence |
|---|---|---|
| [`ToyotaResearchInstitute/hsr_description`](https://github.com/ToyotaResearchInstitute/hsr_description) | URDF and xacro | **The Clear BSD License**, © 2017 Toyota Motor Corporation |
| [`ToyotaResearchInstitute/hsr_meshes`](https://github.com/ToyotaResearchInstitute/hsr_meshes) | DAE/STL/OBJ meshes and textures (~16 MB) | **CC BY-NC-ND 4.0** |

Both are cloned on demand into a gitignored `third_party/` by
`scripts/setup_hsr_assets.py`.

## What each licence permits

### hsr_description — Clear BSD (permissive)

Redistribution and modification are allowed with the copyright notice retained
and without implying Toyota's endorsement. Unusually, it also states:

> NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
> THIS LICENSE.

**This is what makes `hsrlab.assets.urdf_patch` legitimate.** HSRLab generates a
modified URDF — fixing a mesh-filename typo, restoring a real mass, correcting
inertia tensors and adding a virtual planar base. All of that is modification of
a permissively-licensed file.

### hsr_meshes — CC BY-NC-ND 4.0 (restrictive)

Three operative restrictions:

1. **NonCommercial.** Any commercial use falls outside the grant.
2. **NoDerivatives.** The licence is explicit: *"For the avoidance of doubt, You
   do not have permission under this Public License to Share Adapted Material."*
3. **Attribution** is required on any sharing.

Section 2(a)(4) does carve out format conversion — "simply making modifications
authorized by this Section 2(a)(4)… never produces Adapted Material" — which
arguably covers a mesh→USD conversion. HSRLab does not lean on that argument. It
simply never distributes the converted asset.

## The boundary in practice

| Artifact | Committed? | Why |
|---|---|---|
| HSRLab source code | **Yes** | Apache-2.0, HSRLab's own work |
| `third_party/hsr_description/` | No | Fetched on demand |
| `third_party/hsr_meshes/` | No | CC BY-NC-ND |
| Patched URDF (`.../generated/*.urdf`) | No | Embeds absolute paths to the meshes |
| Converted USD (`.../generated/*/`) | No | Embeds the mesh geometry itself |
| Screenshots under `outputs/` | No | They depict the meshes |

The `.gitignore` entries carry this reasoning inline so it survives contact with
a future contributor who wonders why the asset directory is excluded.

## Consequences for users of HSRLab

- **Academic and research use is fine.** That is the NonCommercial grant.
- **Commercial use requires permission from Toyota**, separately from anything
  HSRLab grants. HSRLab's own Apache-2.0 licence covers only its source.
- **Do not commit the generated USD**, and do not attach it to any published artifact.
  Ship `scripts/setup_hsr_assets.py` instead; it rebuilds the asset in about a
  minute from the upstream repositories.
- If a genuinely redistributable HSR asset is ever needed — for a public
  benchmark artifact, say — the honest options are Toyota's permission or a
  clean-room collision-primitive model. The predecessor `hsr_sim` project's
  synthetic "substitute" robot is precisely such a model, and is worth keeping
  alive for that reason.

## Attribution

If you publish work using these assets, credit Toyota Motor Corporation and
Toyota Research Institute, link both repositories, state that the meshes are
CC BY-NC-ND 4.0, and note that HSRLab modifies the URDF (not the meshes).
