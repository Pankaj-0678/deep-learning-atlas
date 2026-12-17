# Source and evidence register

This local development pass used the repository brief, installed Next.js guides, implementation files and reproducible numerical checks. No external paper or documentation link was independently verified in this pass.

| Material | Repository source | Remaining verification |
| --- | --- | --- |
| Curriculum and scope | `docs/brief.txt`, `ROADMAP.md` | Audit each planned topic against full lesson content |
| Training and sequence examples | `docs/benchmarks.md`, lesson-specific scripts and tests | Review derivations and confirm journal or proceedings metadata against primary sources |
| Paper index | `lib/library.ts` and inline lesson links | Verify titles, dates, author lists, identifiers, publication venues and links. The current cards are short reading prompts |
| Digits project | Attribution, DOI, transformations and license in `implementations/projects/read-digits.py` | Reconfirm dataset attribution and license before release. The local split differs from the original benchmark |
| Other projects | Dataset instructions in `scripts/*.mjs` and generator code in `implementations/projects/` | Review dataset provenance and intended use per project |
| Application behavior | Installed Next.js static export, component and Link documentation in `node_modules/next/dist/docs/app/` | Recheck on version change, especially Windows segment filenames |

When adding sources, distinguish an original claim from an illustrative calculation or a local result. Record the data, configuration, evaluation split and exact command for any quoted result. Maintain the evidence in [the implementation record](IMPLEMENTATION_STATUS.md).
