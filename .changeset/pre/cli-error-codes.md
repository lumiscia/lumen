---
"@lumiscia/lumen-cli": minor
---

`LumenCliError` has a `code`, such as `media.not_found`, and the errors behind it in `diagnostics`, so a script can tell failures apart without reading stderr. A missing or unstartable `lumen` binary rejects with one too, as `cli.not_installed` or `cli.not_started`. `--report` holds the errors of a run that fails.

`LumenCliError`'s constructor now takes a message and fields.
