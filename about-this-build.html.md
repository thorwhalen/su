# About this build

This documentation was built on **2026-12-24 05:33 UTC** from commit 4dbf9ad on branch main, for **su 0.0.11** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.11) is behind the latest release on PyPI (0.0.12): `pip install su` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4dbf9ad9dee908aceb0fc7e3db741acdf611c43f |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/su         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/su                                                                 |
| Run          | 51518444052                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 4dbf9ad9dee908aceb0fc7e3db741acdf611c43f (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #006c35                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.12, newer than the documented version (0.0.11).

## Reproduce

```bash
git clone https://github.com/thorwhalen/su && cd su
git checkout 4dbf9ad9dee908aceb0fc7e3db741acdf611c43f
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
