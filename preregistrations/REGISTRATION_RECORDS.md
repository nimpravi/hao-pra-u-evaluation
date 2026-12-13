# Registration records

This file records where and when each registration was independently
timestamped. It exists so that no registration document is ever edited after
it has been hashed: the DOI and timestamp of a deposit are written here, not
into the registration's header.

Rules:

* Append only. Add a row when a deposit is made; never change a filled row.
  A correction is a new dated line under "Corrections" below.
* This file is not pinned in `hashes.txt`, so updating it never breaks a pin.
* "SHA-256 as deposited" is the digest of the registration file inside the
  Zenodo deposit. It must equal the registration's line in
  `preregistrations/hashes.txt`. Studies 14 to 16 are the exception, for the
  reason given under their table.
* `created` is the Zenodo record's system-generated `created` timestamp in
  UTC, copied from the record's JSON (`https://zenodo.org/api/records/<id>`).

## Studies 17 to 20

Fill one row per study after its registration-only deposit (runbook step 4 in
`studies/next_runs/README.md`).

| Study | Registration file | SHA-256 as deposited (first 16) | Freeze commit | Zenodo DOI | `created` (UTC) | First registered run started |
|---|---|---|---|---|---|---|
| 17 | `preregistrations/PREREGISTRATION_STUDY17_CONFIRM_CAPPED.md` | | | | | |
| 18 | `preregistrations/PREREGISTRATION_STUDY18_SHIFT_EDGE.md` | | | | | |
| 19 | `preregistrations/PREREGISTRATION_STUDY19_FACTORIAL.md` | | | | | |
| 20 | `preregistrations/PREREGISTRATION_STUDY20_PREDICTABILITY.md` | | | | | |

## Studies 14 to 16 (recorded after the fact)

These deposits are whole-repository GitHub release archives, not
registration-only uploads; amendment A8 documents that. Each registration's
header was edited after its deposit, to add the DOI, so the version in the
deposit differs from the current file by that one line, and
`preregistrations/hashes.txt` pins the current file.

| Study | Registration file | Deposit | Zenodo DOI | Zenodo date | Commit archived |
|---|---|---|---|---|---|
| 14 | `PREREGISTRATION_STATIC_EDGE_CONFIRM.md` | release 2.0.0 | 10.5281/zenodo.23444965 | 2026-10-18 UTC (publication date; `created` not recorded) | `64f4bfe`, 2026-10-17T22:10:37-04:00 |
| 15 | `PREREGISTRATION_SHIFT_SYMMETRIC.md` | release 2.0.0 | 10.5281/zenodo.23444965 | as Study 14 | `64f4bfe` |
| 16 | `PREREGISTRATION_SHIFT_SYMMETRIC_V2.md` | release 2.0.1 | 10.5281/zenodo.23459209 | `created` 2026-10-18T20:46:39Z (see note) | `4bdd815`, 2026-10-18T16:46:39-04:00 |

Digests of each registration as deposited, and now:

```
Study 14  as deposited (2.0.0)  9322dd9f6ff8f9f1443f5a13215d5af30a95650189751e963087b84196c44e54
          now (DOI added, e76258b)  adf9e6030ce91cfdda8af576294e170b6a6b2a4aedc5c8cd898f5a04b86d7396
Study 15  as deposited (2.0.0)  1dc7793873744c55cecf3dd802ba33f3993820421829ba22b976b9bb0d953a9b
          now (DOI added, e76258b)  2c36b6ef95797be71b083b3ff95d8c3eb1082b0c4f4c5d4847b0c0ec1fe9e22b
Study 16  as deposited (2.0.1)  7b5faeb5e20e2ee2b4651a48b186c80404d6019a16ef3939675643bd3428b218
          now (DOI added, 075d6d0)  69000c23c87d107fd6c3804f71a59a79f591617a4e0928e407f18e195a1ac09e
```

Note on Study 16's `created` value: it is the same second as the commit time
of `4bdd815`, the commit the 2.0.1 release archives. Before citing it as the
deposit time, check it against the record's JSON.

## Corrections

_(none)_
