# Security policy

## Reporting

Report vulnerabilities privately through GitHub Security Advisories on this
repository. Do not open public issues for security reports.

## Scope notes specific to this project

The threat model of the protocol itself is documented in spec section 11 and
is not a vulnerability: the protocol certifies cooperative or unaware
endpoints, and probe set recognition by an adversarial provider is a known,
documented limitation. Reports about implementation flaws (evidence
mishandling, verdict manipulation, unsafe deserialization of registry files)
are in scope and welcome.
