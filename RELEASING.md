# Releasing Skytwin

A version on crates.io or PyPI is permanent. Check the draft GitHub release before approving
either registry deployment.

## Configure trusted publishing

- Protect the GitHub environment `pypi` with a required reviewer and restrict deployments to
  version tags matching `v*`. Both registry jobs use this environment.
- Register `shaneryall/SkyTwin`, workflow `release.yml`, environment `pypi` as a trusted
  publisher on PyPI for `skytwin` and on crates.io for **both** `skytwin-core` and
  `skytwin-cli`. Check all three publisher settings before tagging. The jobs obtain short-lived
  credentials from the registries.
- Connect the repository to Zenodo for a DOI on each published GitHub release.

## Prepare the release

1. Follow the [versioning policy](docs/versioning.md). Set the root Cargo workspace version
   and exact core dependency. Update the version in `tools/calibrate/pyproject.toml` and
   `tools/calibrate/skytwin_calibrate/__init__.py`. Set the version and date in `CITATION.cff`.
   Update the lockfiles, package README tag links and tutorial install pin.
2. Date the changelog entry and update its compare links. Include one runnable example
   and document any changes to pixels, formats or accepted inputs.
3. Run the [contribution checks](CONTRIBUTING.md#checks) and compare the Rust API with the
   last public tag. Install `cargo-semver-checks` 0.51.0, fetch that tag locally and
   replace `PREVIOUS_TAG` with its name.

   ```bash
   cargo semver-checks -p skytwin-core --baseline-rev PREVIOUS_TAG
   ```

4. Check the generated notes with Python 3.11 or later.

   ```bash
   python3 scripts/release/assets.py notes
   ```

5. Once the reviewed candidate branch is available on GitHub, dispatch the release
   workflow there to rehearse assembly without creating a draft or publishing to registries.
   Check the native tests, Linux x86-64 wheel tests, archive renders, checksum list and notes.

## Stage and publish

1. From a clean clone of the public repository, push only the reviewed release commit and
   its annotated `vX.Y.Z` tag. Never push all branches or all tags.
2. Wait for the release workflow to stage a draft and verify the downloaded checksums.
   Review the draft, the five CLI archives with their software inventories, the four
   wheels (including a universal macOS wheel), the Python source archive, and
   `SHA256SUMS`. Check the [attestations](README.md#install) and the full version on
   the documentation site.
3. Approve the Python deployment. After it succeeds, check the pinned notebook install
   from PyPI. Then approve the crates deployment.
   The workflow publishes core first, then the CLI. The Python extension crate stays
   unpublished on crates.io.
4. Check the `installed` job. It verifies the exact wheel from PyPI and installs the
   exact CLI version from crates.io, then renders the quick-start scene through both.
   If a registry upload fails, check the published versions before retrying. Never
   replace an existing version or move its tag.
5. Publish the checked GitHub draft and verify the version DOI on Zenodo.
