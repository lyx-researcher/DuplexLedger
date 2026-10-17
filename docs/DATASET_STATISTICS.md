# Dataset statistics

The public release contains:

- **1,094 sessions**: 577 Chinese and 517 English.
- **237 development** and **857 test** sessions.
- The method split is session-disjoint: **660 train**, **175 validation**, **40 calibration**, and **219 held-out** sessions.
- **6,564 same-session memory questions and checks**.
- **8,239 audible or silence events** and **3,304 full-duplex challenges**.
- **35.328 hours** of fixed compatibility input audio.
- **24.221 hours** of event-source audio.
- **7,589** MFA-aligned events.
- **3,007** event tails extending beyond 0.5 seconds after the final aligned word.
- **0** missing event-audio assets after validation.

The corpus is synthetic. It contains generated dialogue and speech rather than recordings of human participants or private conversations. The fixed split and all session-level method partitions are preserved in the released manifests.
