# GPU loopback service restart verification

On 2026-07-18 the following sequence completed against `127.0.0.1:8811`:

1. start and health: PID 28525, `model_loaded=true`, pinned BGE-M3 revision;
2. repeated start: returned the existing healthy process;
3. stop and repeated stop: clean stop followed by `already stopped`;
4. restart and health: PID 28664, same pinned local snapshot, no download;
5. final stop: clean, no listener left behind.

The health payload contains model IDs/revisions and booleans only. The start
script refuses public bind addresses, and stop validates the PID command line
before signalling it. Runtime PID/log files live under the ignored
`/root/autodl-tmp/chatpro-runtime/gpu-service` directory.
