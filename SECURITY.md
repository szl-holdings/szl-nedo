# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch of this repository. Users consuming published artifacts should use the latest available release.

## Reporting a Vulnerability

Use **GitHub private vulnerability reporting** for this repository:

`https://github.com/szl-holdings/szl-nedo/security/advisories/new`

If private vulnerability reporting is unavailable, use the **szl-holdings organization approved private security channel**. Do not use public GitHub issues, discussions, or pull requests for vulnerability reports.

Include a clear description, affected revision or artifact, reproduction steps, impact, and any suggested remediation. Do not include secrets, credentials, personal data, or unnecessary sensitive material. An acknowledgement should be expected within 5 business days; maintainers will coordinate assessment, remediation, disclosure, and credit where appropriate.

## Scope

**In scope:** this repository, including its source, configuration, documentation, CI workflows, release process, and published artifacts.

**Out of scope:** other repositories or services, third-party infrastructure, social engineering, physical attacks, and issues requiring compromised maintainer or reporter accounts. Reports without a credible security impact may be redirected to the normal issue process.

## Secrets and Credentials

Secrets and credentials must never be committed, including tokens, passwords, private keys, connection strings, and production configuration containing sensitive values. Use the approved secret-management and CI secret facilities. If a secret is committed or exposed, revoke and rotate it immediately, then report the exposure through the private reporting process. Do not copy the exposed value into a report.

## Safe Handling

Please avoid accessing, modifying, or destroying data that you do not own, and keep testing limited to what is necessary to demonstrate the issue. Do not publicly disclose a vulnerability before maintainers have had a reasonable opportunity to investigate and remediate it.
