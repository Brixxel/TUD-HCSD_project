# Contributing

These are the repository rules from the setup checklist. The Excel tracker was
not supplied; reconcile any additional tracker-specific rules before M0.

- Work on a short-lived branch. Never push directly to main.
- Open a pull request, link the task issue and describe the change and tests.
- Obtain at least one teammate approval before merging. Review your teammates'
  test PRs during M0. Squash-merge approved PRs; do not force-push main.
- Use phase, owner and priority labels consistently. Move work through Open,
  In Progress, Review and Done; mark blocked work explicitly.
- Install the hooks in every clone using the commands in README.md. Run
  `pre-commit run --all-files` and the tests before requesting review. Do not
  bypass hooks. CI checks the committed files independently.
- Clear notebook outputs before committing. The Git filter also strips outputs
  on staging; the privacy hook rejects files that still contain outputs.
- Keep datasets, embeddings, weights, secrets and qualitative face comparisons
  outside Git. Only aggregated PNG plots belong in results/, after human review.
- Real reference images and nearest-neighbour pairs belong only in the team's
  restricted private_qualitative/ storage. Obtain approval before using them in
  slides; never include them in the repository.
- Read docs/LICENSES.md before using third-party code, data or checkpoints.
- When experiment code is added, read settings from the shared YAML config and
  log its hash. Do not introduce experiment parameters as code constants.
