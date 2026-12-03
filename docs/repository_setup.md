# Repository Setup Status

Local scaffolding is prepared; remote settings must be verified on GitHub.
Colab, Drive, runtime pins and tracker issues are deferred by the project owner.

## GitHub Settings

Target repository: https://github.com/Brixxel/TUD-HCSD_project

- [ ] Confirm the repository is private (Settings > General > Change visibility).
- [ ] Invite Rebtm with Write access (Settings > Collaborators).
- [ ] Obtain the second teammate's username and invite them with Write access.
- [ ] Protect main with a branch rule/ruleset: require a pull request and at
  least one approval; dismiss stale approvals; block force-push and deletion;
  enforce the rule for administrators and disable bypasses.
- [ ] Require the Repository checks / hygiene status check after its first run.
- [ ] Enable squash merging; disable merge commits and rebase merging so squash
  is the only available merge method.
- [ ] Create labels phase-0, phase-1, phase-2, phase-3, owner-A, owner-B, owner-C,
  prio-high, prio-med, prio-low, blocked and experiment.
- [ ] Create a private GitHub Projects board linked to this repository. Configure
  the Status field as Open, In Progress, Review and Done. Match project access
  to the team; repository privacy alone does not guarantee project privacy.
- [ ] Have each teammate open a test PR and get it reviewed and squash-merged.

Private repository branch protection may require GitHub Pro for a personal
repository or GitHub Team for an organization. A local hook is not a substitute
for server-side protection; verify the plan supports enforcement.

## Local Hooks

Follow the README quickstart in every clone. nbstripout installs a Git clean
filter that removes outputs during staging. The privacy hook rejects notebooks
with outputs when they reach pre-commit/CI; the filter may already have stripped
them before that point. Neither hook can identify whether a results PNG is a
face photo, so that exception always needs reviewer approval. Hooks are not a
general-purpose secret scanner; never place a token in tracked code or documents.

## Deferred Work

- Colab bootstrap and config loader; fresh-runtime package pins, GPU/import
  smoke tests, environment report and under-ten-minute timing.
- Restricted team Drive folder, checkpoint acquisition and actual SHA256 hashes.
- Preregistration and task issues from the Excel tracker (tracker ignored for now).

Do not mark M0 complete until those checks and both teammate test PRs are done.
