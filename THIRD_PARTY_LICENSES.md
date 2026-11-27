# Third-party licences

HSRLab's own code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The files below are adapted from
third-party projects and keep their original licence, as stated in their SPDX headers.

## Isaac Lab (BSD-3-Clause)

Adapted from [Isaac Lab](https://github.com/isaac-sim/IsaacLab):
- `scripts/rsl_rl/*`;
- `scripts/skrl/*`;
- `scripts/list_envs.py`, `scripts/random_agent.py` and `scripts/zero_agent.py`;
- `source/hsrlab/setup.py`;
- `pyproject.toml` and `.pre-commit-config.yaml`.

```
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).

All rights reserved.

SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Toyota HSR assets (not included)

The HSR description (`hsr_description`, Clear BSD) and meshes (`hsr_meshes`, CC BY-NC-ND 4.0) are **not** part of
this repository. Users fetch them themselves with `scripts/setup_hsr_assets.py`. See
[docs/assets_and_licenses.md](docs/assets_and_licenses.md).
