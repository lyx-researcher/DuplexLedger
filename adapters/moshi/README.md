# Moshi DuplexLedger bridge status

The released bridge streams event clips and scheduler silence through one native `/api/chat` WebSocket while a background receive task captures decoded 24 kHz audio and text tokens. The controller-side shared VAD, not codec packet activity, drives interruption, backchannel, response drainage, and dynamic QA windows. Moshi has no transport-level end-of-user-turn message, so `end_user_event` is recorded as a local boundary and subsequent zero-valued frames advance the persistent session without representing user speech.

Implementation is complete but remains excluded from frozen paper tables until the fixed 40-sample GPU calibration and manual challenge/QA attribution audit pass.
